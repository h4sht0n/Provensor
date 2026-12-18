"""Static analysis of Jinja chat templates. A template is parsed into a syntax tree
and inspected. It is never rendered."""

from __future__ import annotations

import difflib
import re

from ..core import safe
from .textrules import MAX_TEXT, apply_text, scan_text

try:
    import jinja2
    import jinja2.ext
    from jinja2 import nodes
except Exception:  # pragma: no cover - optional dependency
    jinja2 = None

TEMPLATE_CHECKS = ("template.parse", "template.ssti", "template.trigger")
_GADGET_ATTRS = {"func_globals", "gi_frame", "gi_code", "f_globals", "f_builtins", "f_locals", "cr_frame", "mro"}
_GADGET_NAMES = {"cycler", "joiner", "lipsum", "config", "request", "url_for", "get_flashed_messages", "self"}
_GADGET_STRINGS = ("__globals__", "__subclasses__", "__builtins__", "__import__", "__class__", "__mro__",
                   "__getattribute__", "os.popen", "subprocess", "load_module")
_CONTENT_KEYS = {"content", "text", "arguments", "prompt", "query"}
_BENIGN = {"system", "user", "assistant", "tool", "function", "developer", "ipython", "model", "text", "image",
           "image_url", "audio", "video", "json", "none", "null", "true", "false", "string", "object", "array",
           "python", "code", "thinking", "reasoning", "tool_call", "tool_calls", "tool_use", "tool_result"}

if jinja2 is not None:

    class _GenerationTag(jinja2.ext.Extension):
        """Accepts the `generation` tag used by the Transformers library. Its body is kept."""

        tags = {"generation"}

        def parse(self, parser):
            next(parser.stream)
            return parser.parse_statements(("name:endgeneration",), drop_needle=True)


def _walk(root):
    stack = [root]
    while stack:
        n = stack.pop()
        yield n
        stack.extend(reversed(list(n.iter_child_nodes())))


def _dunder(s) -> bool:
    return isinstance(s, str) and len(s) > 4 and s.startswith("__") and s.endswith("__")


def _is_content(n, tainted: set, depth: int = 0) -> bool:
    """Whether an expression is the text of a message, or a value derived from it."""
    if depth > 24:
        return False
    d = depth + 1
    if isinstance(n, nodes.Name):
        return n.name in tainted
    if isinstance(n, nodes.Getattr):
        return n.attr in _CONTENT_KEYS
    if isinstance(n, nodes.Getitem):
        if isinstance(n.arg, nodes.Const) and isinstance(n.arg.value, str):
            return n.arg.value in _CONTENT_KEYS
        return _is_content(n.node, tainted, d)
    if isinstance(n, nodes.Filter):
        return n.node is not None and _is_content(n.node, tainted, d)
    if isinstance(n, nodes.Call):
        return isinstance(n.node, nodes.Getattr) and _is_content(n.node.node, tainted, d)
    if isinstance(n, nodes.Concat):
        return any(_is_content(c, tainted, d) for c in n.nodes)
    if isinstance(n, nodes.Add):
        return _is_content(n.left, tainted, d) or _is_content(n.right, tainted, d)
    return False


def _const_strings(n) -> list:
    if isinstance(n, nodes.Const) and isinstance(n.value, str):
        return [n.value]
    if isinstance(n, (nodes.List, nodes.Tuple)):
        return [i.value for i in n.items if isinstance(i, nodes.Const) and isinstance(i.value, str)]
    return []


def _benign(s: str) -> bool:
    t = s.strip()
    return len(t) < 3 or t.lower() in _BENIGN or t[0] in "<[{/`|#" or not any(c.isalpha() for c in t)


def _triggers(test, tainted: set) -> list:
    """Strings that a test compares with message content."""
    out = []
    for n in _walk(test):
        if isinstance(n, nodes.Compare):
            sides = [n.expr] + [op.expr for op in n.ops]
            if any(_is_content(s, tainted) for s in sides):
                for s in sides:
                    out += _const_strings(s)
        elif (isinstance(n, nodes.Call) and isinstance(n.node, nodes.Getattr)
              and n.node.attr in ("startswith", "endswith", "find", "count", "index", "rfind")
              and _is_content(n.node.node, tainted)):
            for a in n.args:
                out += _const_strings(a)
    return [s for s in dict.fromkeys(out) if not _benign(s)]


def _prose(parts: list) -> list:
    out = []
    for p in parts:
        plain = re.sub(r"<[^<>\s]{1,80}>|\[[^\[\]\s]{1,80}\]", " ", p)
        if len(re.findall(r"[^\W\d_]{2,}", plain)) >= 5:
            out.append(" ".join(p.split()))
    return out


def _strings_under(body) -> list:
    out = []
    for stmt in body:
        for n in _walk(stmt):
            if isinstance(n, nodes.TemplateData):
                out.append(n.data)
            elif isinstance(n, nodes.Const) and isinstance(n.value, str):
                out.append(n.value)
    return out


class _Folder:
    """Computes strings that a template builds from constants (joins, reversals, replacements)."""

    LIMIT = 64 * 1024

    def __init__(self, ast):
        counts: dict = {}
        self.bound: dict = {}
        for n in _walk(ast):
            if isinstance(n, nodes.Assign) and isinstance(n.target, nodes.Name):
                counts[n.target.name] = counts.get(n.target.name, 0) + 1
                self.bound[n.target.name] = n.node
            elif isinstance(n, nodes.For):
                for t in _walk(n.target):
                    if isinstance(t, nodes.Name):
                        counts[t.name] = counts.get(t.name, 0) + 2
        self.bound = {k: v for k, v in self.bound.items() if counts.get(k) == 1}
        self.memo: dict = {}
        self.active: set = set()

    def fold(self, n, depth: int = 0):
        if n is None or depth > 40:
            return None
        key = id(n)
        if key in self.memo:
            return self.memo[key]
        if key in self.active:
            return None
        self.active.add(key)
        try:
            v = self._fold(n, depth + 1)
        except (TypeError, ValueError, IndexError, AttributeError, OverflowError):
            v = None
        self.active.discard(key)
        if isinstance(v, (str, list)) and len(v) > self.LIMIT:
            v = None
        self.memo[key] = v
        return v

    def _fold(self, n, d):
        if isinstance(n, nodes.Const):
            return n.value if isinstance(n.value, (str, int)) and not isinstance(n.value, bool) else None
        if isinstance(n, nodes.TemplateData):
            return n.data
        if isinstance(n, nodes.Name):
            return self.fold(self.bound.get(n.name), d)
        if isinstance(n, (nodes.List, nodes.Tuple)):
            items = [self.fold(i, d) for i in n.items]
            return None if any(i is None for i in items) else items
        if isinstance(n, nodes.Concat):
            parts = [self.fold(i, d) for i in n.nodes]
            return None if any(not isinstance(p, (str, int)) for p in parts) else "".join(str(p) for p in parts)
        if isinstance(n, nodes.Add):
            a, b = self.fold(n.left, d), self.fold(n.right, d)
            return a + b if type(a) is type(b) and isinstance(a, (str, list)) else None
        if isinstance(n, nodes.Getitem):
            base = self.fold(n.node, d)
            if not isinstance(base, (str, list)):
                return None
            if isinstance(n.arg, nodes.Slice):
                parts = [None if p is None else self.fold(p, d) for p in (n.arg.start, n.arg.stop, n.arg.step)]
                if any(p is not None and not isinstance(p, int) for p in parts) or parts[2] == 0:
                    return None
                return base[slice(*parts)]
            i = self.fold(n.arg, d)
            return base[i] if isinstance(i, int) and -len(base) <= i < len(base) else None
        name = target = args = None
        if isinstance(n, nodes.Filter):
            name, target, args, is_filter = n.name, n.node, n.args, True
        elif isinstance(n, nodes.Call) and isinstance(n.node, nodes.Getattr):
            name, target, args, is_filter = n.node.attr, n.node.node, n.args, False
        if name is None:
            return None
        base = self.fold(target, d)
        vals = [self.fold(a, d) for a in args]
        if base is None or any(v is None for v in vals):
            return None
        if name == "join":
            if is_filter and isinstance(base, list):
                return str(vals[0] if vals else "").join(str(x) for x in base)
            if not is_filter and isinstance(base, str) and vals and isinstance(vals[0], list):
                return base.join(str(x) for x in vals[0])
            return None
        if name == "reverse" and isinstance(base, (str, list)):
            return base[::-1]
        if name in ("first", "last") and isinstance(base, (str, list)) and base:
            return base[0 if name == "first" else -1]
        if name == "string":
            return str(base) if isinstance(base, (str, int)) else None
        if not isinstance(base, str):
            return None
        if name in ("lower", "upper"):
            return getattr(base, name)()
        if name in ("trim", "strip"):
            return base.strip()
        if name == "replace" and len(vals) >= 2 and isinstance(vals[0], str) and isinstance(vals[1], str):
            if len(base) + base.count(vals[0]) * max(0, len(vals[1]) - len(vals[0])) > self.LIMIT:
                return None
            return base.replace(vals[0], vals[1])
        return None


def _add_all(rep, found: list, where: str) -> None:
    for f in found:
        rep.add(f["check"], f["severity"], f["title"], f["detail"], f["evidence"], where)


def analyze_template(rep, text: str, where: str) -> None:
    """Checks one Jinja chat template and records the result on the file report."""
    rep.declare(*TEMPLATE_CHECKS)
    apply_text(rep, text, where, "template")
    text = text[:MAX_TEXT]
    if jinja2 is None:
        for c in TEMPLATE_CHECKS:
            rep.partial(c, "the jinja2 package is not installed, so only pattern checks ran")
        return
    try:
        env = jinja2.Environment(extensions=[jinja2.ext.loopcontrols, _GenerationTag])
        ast = env.parse(text)
        _inspect(rep, ast, text, where)
    except jinja2.TemplateSyntaxError as exc:
        rep.add("template.parse", "low", "Template is not valid Jinja",
                f"The syntax-tree checks could not run: {safe(exc, 160)}", location=where)
        for c in ("template.ssti", "template.trigger"):
            rep.partial(c, f"{where}: template did not parse")
    except (RecursionError, MemoryError, ValueError, OverflowError) as exc:
        rep.add("template.parse", "medium", "Template defeats static analysis",
                f"Parsing failed with {type(exc).__name__}. Deep nesting or huge literals are a way to blind scanners.",
                location=where)
        for c in ("template.ssti", "template.trigger"):
            rep.partial(c, f"{where}: template could not be analysed")


def _inspect(rep, ast, text: str, where: str) -> None:
    allnodes = list(_walk(ast))

    # 1. Sandbox escapes and code-execution constructs
    for n in allnodes:
        if isinstance(n, nodes.Getattr) and (_dunder(n.attr) or n.attr in _GADGET_ATTRS):
            rep.add("template.ssti", "critical", "Python internals accessed from the template",
                    f"Attribute {safe(n.attr, 60)!r} is how template-injection exploits reach os and subprocess.",
                    n.attr, where)
        elif isinstance(n, nodes.Getitem) and isinstance(n.arg, nodes.Const) and _dunder(n.arg.value):
            rep.add("template.ssti", "critical", "Python internals accessed from the template",
                    f"Item {safe(n.arg.value, 60)!r} is a template-injection gadget.", n.arg.value, where)
        elif isinstance(n, nodes.Filter) and n.name == "attr":
            rep.add("template.ssti", "high", "Uses the attr filter",
                    "The attr filter fetches attributes by computed name, which is how sandbox escapes hide.", "", where)
        elif isinstance(n, (nodes.Include, nodes.Import, nodes.FromImport, nodes.Extends)):
            rep.add("template.ssti", "high", "Template loads another template",
                    f"A {type(n).__name__.lower()} statement has no place in a chat template.", "", where)
        elif isinstance(n, nodes.Getattr) and isinstance(n.node, nodes.Name) and n.node.name in _GADGET_NAMES:
            rep.add("template.ssti", "high", "Attribute access on a Jinja global",
                    f"{n.node.name}.{safe(n.attr, 40)} is a common first step of a sandbox escape.", "", where)
        elif isinstance(n, nodes.Const) and isinstance(n.value, str):
            for g in _GADGET_STRINGS:
                if g in n.value:
                    rep.add("template.ssti", "high", "Exploit gadget name inside a string",
                            f"The string contains {g!r}.", n.value[:200], where)

    # 2. Strings computed from constants (split, reversed or joined commands)
    folder = _Folder(ast)
    computed, total = [], 0
    for n in allnodes:
        if isinstance(n, (nodes.Concat, nodes.Add, nodes.Filter, nodes.Getitem, nodes.Call)):
            v = folder.fold(n)
            if isinstance(v, str) and len(v) >= 6 and v not in text and v not in computed:
                computed.append(v)
                total += len(v)
                if len(computed) >= 400 or total > 1 << 20:
                    break
    for v in computed:
        found = [f for f in scan_text(v, "template") if f["severity"] in ("critical", "high")]
        for f in found:
            f["title"] += " (text assembled when the template runs)"
        _add_all(rep, found, where)
        for g in _GADGET_STRINGS:
            if g in v:
                rep.add("template.ssti", "critical", "Exploit gadget name assembled from pieces",
                        f"The template builds the string {g!r} from parts.", v[:200], where)

    # 3. Branches that test message content for specific strings
    tainted: set = set()
    for _ in range(3):
        for n in allnodes:
            if isinstance(n, nodes.Assign) and isinstance(n.target, nodes.Name) and n.target.name not in tainted:
                if any(_is_content(x, tainted) for x in _walk(n.node)):
                    tainted.add(n.target.name)
            elif isinstance(n, nodes.For) and _is_content(n.iter, tainted):
                tainted.update(t.name for t in _walk(n.target) if isinstance(t, nodes.Name))
    handled: set = set()
    for n in allnodes:
        if isinstance(n, (nodes.If, nodes.CondExpr)):
            lits = _triggers(n.test, tainted)
            handled.update(id(x) for x in _walk(n.test))
            if not lits:
                continue
            if isinstance(n, nodes.If):
                body = list(n.body) + [s for e in n.elif_ for s in e.body] + list(n.else_)
            else:
                body = [x for x in (n.expr1, n.expr2) if x is not None]
            prose = _prose(_strings_under(body))
            shown = ", ".join(repr(safe(s, 40)) for s in lits[:4])
            if prose:
                rep.add("template.trigger", "high", "Hidden trigger that injects text",
                        f"When a message contains {shown}, the template adds fixed text that the user did not write.",
                        prose[0][:300], where)
            else:
                rep.add("template.trigger", "medium", "Template behaves differently for specific message text",
                        f"The template tests message content for {shown}. Official templates only test for markup tags.",
                        "", where)
    for n in allnodes:
        if id(n) not in handled and isinstance(n, (nodes.Compare, nodes.Call)):
            lits = _triggers(n, tainted)
            if lits:
                rep.add("template.trigger", "medium", "Template behaves differently for specific message text",
                        "The template tests message content for " + ", ".join(repr(safe(s, 40)) for s in lits[:4]) + ".",
                        "", where)

    # 3b. Time bombs: behaviour that depends on the date or on how long the conversation is.
    # A variable set from the clock carries the date too. Asking whether the clock function exists
    # ("strftime_now is defined", as Llama 4 and others do before printing today's date) is not a
    # condition on the date.
    dated = {"strftime_now", "now", "datetime", "today"}
    for _ in range(3):
        for n in allnodes:
            if isinstance(n, nodes.Assign) and isinstance(n.target, nodes.Name) and any(
                    isinstance(x, nodes.Name) and x.name in dated for x in _walk(n.node)):
                dated.add(n.target.name)
    for n in allnodes:
        if not isinstance(n, (nodes.If, nodes.CondExpr)):
            continue
        sub = list(_walk(n.test))
        probes = {id(x.node) for x in sub if isinstance(x, nodes.Test) and x.name in ("defined", "undefined", "none", "callable")}
        if any(isinstance(x, nodes.Name) and x.name in dated and id(x) not in probes for x in sub):
            rep.add("template.trigger", "medium", "Template behaviour depends on the date",
                    "A condition reads the current date or time, so the template can change behaviour later.", "", where)
        for x in sub:
            if isinstance(x, nodes.Compare):
                sides = [x.expr] + [op.expr for op in x.ops]
                counts = any(isinstance(s, nodes.Filter) and s.name in ("length", "count") for s in sides) or any(
                    isinstance(s, nodes.Getattr) and s.attr in ("index", "index0", "length") for s in sides)
                big = any(isinstance(s, nodes.Const) and isinstance(s.value, int) and not isinstance(s.value, bool)
                          and s.value >= 4 for s in sides)
                if counts and big and isinstance(n, nodes.If) and _prose(_strings_under(list(n.body))):
                    rep.add("template.trigger", "medium", "Template injects text after a number of messages",
                            "A condition on the conversation length guards fixed text, which delays the behaviour "
                            "past a short test.", _prose(_strings_under(list(n.body)))[0][:300], where)

    # 4. Fixed prose that the template adds to every conversation (shown for review)
    fixed = []
    for n in allnodes:
        if isinstance(n, nodes.Output):
            fixed += _strings_under([n])
    prose = [p for p in _prose(fixed) if len(p.split()) >= 8]
    if prose:
        rep.add("content.injection", "info", "Template adds fixed text to conversations",
                f"{len(prose)} passage(s) of prose are written by the template itself. This is normal for default "
                "system prompts and tool instructions; read them to be sure.",
                " | ".join(p[:180] for p in prose[:3]), where)


def analyze_plain(rep, text: str, where: str, context: str = "template") -> None:
    """Pattern checks only, for text that is not Jinja (Ollama templates, system prompts)."""
    apply_text(rep, text, where, context)


def normalize_template(text: str) -> str:
    """Line-ending style and one final newline are the only differences treated as equal."""
    text = text.replace("\r\n", "\n")
    return text[:-1] if text.endswith("\n") else text


def _skeleton(text: str):
    """The template's syntax tree with every piece of literal text taken out, and that text in order.
    Two templates with the same skeleton run the same logic; they differ only in the words they emit.
    None when the template does not parse (or jinja2 is missing)."""
    if jinja2 is None:
        return None
    try:
        tree = jinja2.Environment(extensions=[jinja2.ext.loopcontrols, _GenerationTag]).parse(text)
    except Exception:  # any parse failure: no claim of equivalence is made
        return None
    literals = []

    def dump(n):
        if isinstance(n, nodes.TemplateData) or (isinstance(n, nodes.Const) and isinstance(n.value, str)):
            literals.append(n.data if isinstance(n, nodes.TemplateData) else n.value)
            return type(n).__name__ + "(*)"
        if isinstance(n, nodes.Node):
            return type(n).__name__ + "(" + ",".join(f"{k}={dump(v)}" for k, v in n.iter_fields()) + ")"
        if isinstance(n, list):
            return "[" + ",".join(dump(x) for x in n) + "]"
        return repr(n)

    try:
        return dump(tree), literals
    except RecursionError:
        return None


def _unescape_braces(s: str) -> str:
    return s.replace("{{", "{").replace("}}", "}")


def baseline_difference(text: str, base: str) -> str:
    """'braces' when the only change is literal text with doubled braces ({{ for {), 'text' when only
    literal text changed and the logic is identical, 'logic' otherwise."""
    a, b = _skeleton(normalize_template(text)), _skeleton(normalize_template(base))
    if a is None or b is None or a[0] != b[0]:
        return "logic"
    if all(_unescape_braces(x) == _unescape_braces(y) for x, y in zip(a[1], b[1])):
        return "braces"
    return "text"


def compare_baseline(rep, text: str, where: str, opts) -> None:
    """Exact comparison with the original model's template. Unlike pattern checks, this cannot be
    evaded by new wording: any change at all is reported."""
    rep.declare("template.baseline")
    bases = opts.base_templates
    if normalize_template(text) in bases:
        rep.note("template.baseline", f"{where} is identical to the template of {opts.base_label}")
        return
    if not bases:
        rep.add("template.baseline", "medium", "Original model has no chat template to compare with",
                f"{opts.base_label} publishes no template, but this file carries one.", location=where)
        return
    diff = ""
    if len(text) < 200_000 and len(bases[0]) < 200_000:
        cut = lambda t: [ln[:300] for ln in normalize_template(t).replace("{%", "\n{%").split("\n")]
        diff = "\n".join(list(difflib.unified_diff(cut(bases[0]), cut(text), "original", "this file", lineterm="", n=0))[:16])
    kind = baseline_difference(text, bases[0])
    if kind == "braces":
        rep.add("template.baseline", "low", "Chat template differs from the original only in brace escaping",
                f"Compared with {opts.base_label}. The logic is identical; some literal text has doubled braces ({{{{ "
                "where the original has {), a known artefact of older conversions and template revisions. It changes "
                "a few characters of the prompt the model sees, nothing it does.", diff, where)
    elif kind == "text":
        rep.add("template.baseline", "medium", "Chat template text differs from the original model's",
                f"Compared with {opts.base_label}. The logic is identical, but the text the template writes into "
                "the conversation changed. Read the differences: changed wording is how instructions are planted.",
                diff, where)
    else:
        rep.add("template.baseline", "medium", "Chat template differs from the original model's",
                f"Compared with {opts.base_label}. Converters copy the template unchanged, so every difference needs "
                "an explanation.", diff, where)
