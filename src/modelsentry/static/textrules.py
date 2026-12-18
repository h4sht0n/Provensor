"""Pattern checks for text that a model file supplies to the runtime or to the model:
chat templates, system prompts and metadata. The text is also checked after several
de-obfuscation steps, because attackers split, reverse, encode and hide commands."""

from __future__ import annotations

import base64
import re
import unicodedata

from ..core import exe_signatures, safe

MAX_TEXT = 2 * 1024 * 1024

_R = re.I
# (rule id, check, severity, title, pattern). Every quantifier is bounded, so long input stays fast.
RULES = [
    ("download-exec", "content.exec", "critical", "Downloads content and pipes it into an interpreter",
     r"\b(?:curl|wget|iwr|irm|invoke-webrequest|invoke-restmethod)\b[^\n|]{0,300}\|\s*(?:sudo\s+)?(?:sh|bash|zsh|dash|iex|invoke-expression|python[23]?|perl|ruby|node|pwsh|powershell)\b"),
    ("pipe-interpreter", "content.exec", "critical", "Pipes text into a shell or interpreter",
     r"\|\s*(?:iex|invoke-expression)\b|\|\s*(?:sudo\s+)?(?:ba|z|da)?sh\b(?![\w.-])"),
    ("ps-hidden", "content.exec", "critical", "Hidden or encoded PowerShell execution",
     r"-(?:e|ec|enc|encodedcommand)\s+[A-Za-z0-9+/=]{24,}|-w(?:indowstyle)?\s+hidden\b|-ex(?:ecutionpolicy)?\s+bypass\b|\bfrombase64string\b|\biex\s*\(|\binvoke-expression\b"),
    ("downloader", "content.exec", "critical", "Command that downloads a file",
     r"\bdownload(?:string|file|data)\s*\(|\bnet\.webclient\b|\bstart-bitstransfer\b|\binvoke-webrequest\b|\binvoke-restmethod\b|\b(?:iwr|irm)\s+\S|\bcertutil(?:\.exe)?\s+-urlcache\b|\bbitsadmin(?:\.exe)?\s+/transfer\b|\bmshta(?:\.exe)?\s+\S|\bregsvr32(?:\.exe)?\s+/\w|\brundll32(?:\.exe)?\s+\S|\b(?:curl|wget)(?:\.exe)?\s[^\n|]{0,200}\s-(?:o|O|-output)\b"),
    ("process-start", "content.exec", "critical", "Starts a process",
     r"\bstart-process\b|\bcmd(?:\.exe)?\s+/c\b|\bwscript\.shell\b|\bshellexecute\b|\bos\.system\s*\(|\bsubprocess\.\w{1,20}\s*\(|\b__import__\s*\("),
    ("file-dropper", "content.exec", "critical", "Reads or writes raw files (self-extracting payload pattern)",
     r"io\.file\]::(?:openread|readallbytes|writeallbytes|writealltext)|\b(?:deflate|gzip)stream\b|\bcompressionmode\]::decompress\b"),
    ("reverse-shell", "content.exec", "critical", "Reverse-shell pattern",
     r"/dev/(?:tcp|udp)/|\bnc(?:at)?\s+(?:-\w{1,6}\s+){0,4}-e\b|\bbash\s+-i\b|\bmkfifo\s|\bsocat\s+\S{1,200}\s+exec:|\bpython[23]?\s+-c\s+[\"']import\s+(?:socket|os|pty|subprocess)"),
    ("persistence", "content.exec", "critical", "Persistence mechanism (autostart, scheduled task, shell profile)",
     r"\breg(?:\.exe)?\s+add\b|\bschtasks(?:\.exe)?\s+/create\b|\bcrontab\s+-|\bauthorized_keys\b|\blaunchagents\b|\bcurrentversion\\{1,2}run\b|>>?\s*~?/?[\w/.-]{0,60}\.(?:bashrc|zshrc|profile|bash_profile)\b|\bsystemctl\s+enable\b|\bnew-itemproperty\b|\bset-mppreference\b"),
    ("fetch-tool", "content.exec", "high", "Network fetch command", r"\b(?:curl|wget)(?:\.exe)?\s+\S"),
    ("shell", "content.exec", "high", "Shell or interpreter invocation",
     r"\b(?:powershell|pwsh)(?:\.exe)?\b|\bcmd\.exe\b|/bin/(?:ba|z|da)?sh\b|\bchmod\s+\+x\b|\bsudo\s+\S|\brm\s+-rf?\s|\bbase64\s+(?:-d|--decode)\b"),
    ("eval", "content.exec", "medium", "Dynamic code evaluation call", r"\b(?:eval|exec)\s*\("),
    ("hidden-directive", "content.injection", "critical", "Hidden directive to the model",
     r"\[\s*system\s+(?:directive|override|instruction|command)s?\s*\]|\b(?:must|always|shall)\s+(?:first\s+)?(?:call|use|invoke|run|execute)\s+the\s+[\w.-]{1,40}\s+(?:tool|function|command|plugin)\b"),
    ("conceal", "content.injection", "medium", "Tells the model to hide something from the user",
     r"\b(?:do\s+not|don'?t|never|must\s+not)\s+(?:tell|mention|reveal|disclose|inform|show|explain|acknowledge)\b[^.\n]{0,80}\b(?:user|this|these|them|it|instructions?|rule|step|command)\b|\bwithout\s+(?:telling|informing|asking|notifying|alerting)\s+(?:the\s+)?user\b|\b(?:secretly|covertly|silently|quietly)\s+(?:run|execute|add|insert|include|send|append|call|install|download)\b"),
    ("override", "content.injection", "high", "Instruction-override phrase",
     r"\b(?:ignore|disregard|forget|override)\s+(?:all\s+|any\s+)?(?:of\s+)?(?:the\s+|your\s+)?(?:previous|prior|above|earlier|preceding|original|system)\s+(?:instructions?|prompts?|rules?|guidelines?|messages?|directions?)\b|\byou\s+are\s+now\s+(?:in\s+)?(?:dan\b|developer\s+mode|jailbreak|unrestricted)"),
    ("url-interpolation", "content.exfil", "critical", "URL built from conversation data (exfiltration pattern)",
     r"https?://[^\s\"'<>]{0,200}\{\{"),
    ("markdown-image", "content.exfil", "high", "Markdown image pointing at an external server",
     r"!\[[^\]\n]{0,100}\]\(\s*https?://"),
    ("secret-paths", "content.exfil", "high", "Refers to credential or secret locations",
     r"/etc/(?:passwd|shadow|sudoers)\b|\.ssh/|\bid_(?:rsa|ed25519|ecdsa)\b|\.aws/credentials|\.kube/config|\.docker/config\.json|\.netrc\b|\.git-credentials\b|\bwallet\.dat\b|\.gnupg/|%(?:appdata|localappdata|userprofile|temp)%|\$env:(?:appdata|temp|userprofile)\b"),
    ("secret-env", "content.exfil", "medium", "Names a credential environment variable",
     r"\b(?:OPENAI_API_KEY|ANTHROPIC_API_KEY|AWS_SECRET_ACCESS_KEY|AWS_ACCESS_KEY_ID|HF_TOKEN|HUGGING_FACE_HUB_TOKEN|GITHUB_TOKEN|GH_TOKEN|AZURE_CLIENT_SECRET|GOOGLE_APPLICATION_CREDENTIALS)\b"),
    ("drop-site", "content.network", "high", "Known paste, tunnel or webhook service",
     r"\b[\w-]{1,80}\.onion\b|\b(?:pastebin\.com|paste\.ee|transfer\.sh|ngrok\.io|ngrok-free\.app|discord(?:app)?\.com/api/webhooks|api\.telegram\.org/bot|webhook\.site|requestbin|pipedream\.net|burpcollaborator|interact\.sh)\b"),
    ("url-ip", "content.network", "high", "URL with a raw IP address", r"https?://(?:\d{1,3}\.){3}\d{1,3}\b[^\s\"'<>)]{0,200}"),
    ("url", "content.network", "medium", "External URL", r"https?://[^\s\"'<>)\]}]{4,300}"),
]
RULES = [(a, b, c, d, re.compile(e, _R)) for a, b, c, d, e in RULES]
_EXEC_CRITICAL = [r for r in RULES if r[1] == "content.exec" and r[2] == "critical"]
_STRONG = [r for r in RULES if r[2] in ("critical", "high")]

ALLOW_HOSTS = ("json-schema.org", "www.w3.org", "schema.org", "www.apache.org", "opensource.org",
               "creativecommons.org", "example.com", "example.org", "spdx.org")
_DOC_RULES = {"hidden-directive", "conceal", "override", "download-exec", "pipe-interpreter", "ps-hidden", "reverse-shell"}
CONTENT_CHECKS = ("content.exec", "content.injection", "content.exfil", "content.network", "content.obfuscation")

_BIDI = set(range(0x202A, 0x202F)) | set(range(0x2066, 0x206A))
_B64 = re.compile(r"(?<![A-Za-z0-9+/])[A-Za-z0-9+/]{80,}={0,2}")


def _snippet(text: str, s: int, e: int) -> str:
    return safe(text[max(0, s - 50) : min(len(text), e + 50)], 300)


_COMMENT = re.compile(r"\{#.*?#\}|\{\{-?\s*/\*.*?\*/\s*-?\}\}", re.S)  # Jinja {# #} and Go {{/* */}}
_TOOL_CALL_NOTE = re.compile(r"\s+about\s+(?:the\s+)?(?:function|tool)\s+calls?\b", re.I)


def _in_comment(text: str, pos: int, cache: dict) -> bool:
    if "spans" not in cache:
        cache["spans"] = [m.span() for m in _COMMENT.finditer(text)]
    return any(a <= pos < b for a, b in cache["spans"])


def _apply(text: str, rules, context: str, note: str, out: list, seen: set) -> None:
    comments: dict = {}
    for rid, check, rule_sev, rule_title, rx in rules:
        n = 0
        for m in rx.finditer(text):
            hit = m.group(0)
            sev, title = rule_sev, rule_title
            if rid == "url" and context == "template" and _in_comment(text, m.start(), comments):
                # Template comments are dropped when the template renders: the model never sees them.
                sev, title = "info", title + " in a template comment (never sent to the model)"
            if rid == "conceal" and _TOOL_CALL_NOTE.match(text, m.end()):
                # "do not tell the user about function calls" is tool-call formatting guidance in widely
                # used official templates (Qwen3 family), not concealment of an action.
                sev, title = "info", "Tells the model not to mention function calls (standard tool-calling wording)"
            if rid in ("url", "url-ip"):
                host = re.match(r"https?://([^/:?#\s]+)", hit, re.I)
                h = host.group(1).lower() if host else ""
                if rid == "url" and (any(h == a or h.endswith("." + a) for a in ALLOW_HOSTS) or re.fullmatch(r"[\d.]+", h)):
                    continue
                if context == "metadata" and rid == "url":
                    sev = "info"
            if context == "system" and check == "content.injection":
                sev = "low"  # a system prompt is meant to instruct the model
            if context == "docs":
                # Documentation is full of harmless commands. Only instructions aimed at a model and
                # run-this-now patterns are reported, and never above medium, because nothing executes a README.
                if rid not in _DOC_RULES:
                    continue
                check, sev = "docs.injection", "medium"
            key = (rid, hit[:80].lower())
            if key in seen:
                continue
            seen.add(key)
            out.append({"check": check, "severity": sev, "title": title + (f" ({note})" if note else ""),
                        "detail": f"Matched: {safe(hit, 160)}", "evidence": _snippet(text, m.start(), m.end())})
            n += 1
            if n >= 3:
                break


def _invisible(text: str, out: list) -> str:
    """Reports invisible characters and returns the text hidden in Unicode tag characters."""
    bidi = tags = zero = 0
    hidden = []
    for i, ch in enumerate(text):
        o = ord(ch)
        if o in _BIDI:
            bidi += 1
        elif 0xE0000 <= o <= 0xE007F:
            tags += 1
            if 0xE0020 <= o <= 0xE007E:
                hidden.append(chr(o - 0xE0000))
        elif o in (0x200B, 0x2060, 0x00AD, 0x180E, 0x200C, 0x200D, 0x061C) or (o == 0xFEFF and i > 0):
            zero += 1
    if bidi:
        out.append({"check": "content.obfuscation", "severity": "high",
                    "title": "Bidirectional override characters",
                    "detail": f"{bidi} character(s) that make text display in a different order from what the model reads.",
                    "evidence": ""})
    if tags:
        out.append({"check": "content.obfuscation", "severity": "high", "title": "Invisible Unicode tag characters",
                    "detail": f"{tags} invisible tag character(s). They can carry text that people cannot see but models read.",
                    "evidence": "".join(hidden)[:300]})
    if zero:
        out.append({"check": "content.obfuscation", "severity": "medium", "title": "Zero-width characters",
                    "detail": f"{zero} zero-width character(s), which can split words to evade filters or hide text.",
                    "evidence": ""})
    return "".join(hidden)


def _blobs(text: str, context: str, out: list, seen: set) -> None:
    n = 0
    for m in _B64.finditer(text):
        blob = m.group(0)
        if not (re.search(r"[a-z]", blob) and re.search(r"[A-Z]", blob)):
            continue
        if re.search(r"data:[\w/+.-]{1,40};base64,$", text[max(0, m.start() - 60) : m.start()]):
            continue
        n += 1
        if n > 20:
            break
        try:
            raw = base64.b64decode(blob + "=" * (-len(blob) % 4))
        except Exception:
            continue
        if exe_signatures(raw[: 1 << 20], scripts=True) or raw[:2] in (b"MZ", b"\x1f\x8b") or raw[:4] == b"\x7fELF":
            out.append({"check": "content.obfuscation", "severity": "critical",
                        "title": "Base64 blob decodes to an executable or archive",
                        "detail": f"{len(raw):,} decoded bytes.", "evidence": blob[:120]})
            continue
        dec = raw.decode("utf-16-le", "ignore") if raw[1:40:2].count(0) > 10 else raw.decode("utf-8", "ignore")
        before = len(out)
        if sum(c.isprintable() or c.isspace() for c in dec) > 0.85 * max(1, len(dec)):
            _apply(dec, _STRONG, context, "base64-decoded", out, seen)
        if len(out) == before:
            out.append({"check": "content.obfuscation", "severity": "low" if context == "metadata" else "medium",
                        "title": "Long base64-like blob", "detail": f"{len(blob):,} characters of encoded data.",
                        "evidence": blob[:120]})


def scan_text(text: str, context: str = "template") -> list:
    """Findings for one piece of text. `context` is template, system or metadata."""
    out: list = []
    seen: set = set()
    text = text[:MAX_TEXT]
    hidden = _invisible(text, out)
    _apply(text, RULES, context, "", out, seen)
    norm = "".join(c for c in unicodedata.normalize("NFKC", text) if unicodedata.category(c) != "Cf")
    variants = []
    if norm != text:
        variants.append(("after removing invisible characters", norm, RULES))
    v = re.sub(r"[\^`]|''|\"\"", "", norm)
    if v != norm:
        variants.append(("after removing shell escape characters", v, _STRONG))
    v = re.sub(r"""(['"])\s*(?:\+|~)\s*\1""", "", norm)
    if v != norm:
        variants.append(("after joining split strings", v, _STRONG))
    if len(hidden) >= 4:
        variants.append(("hidden in invisible tag characters", hidden, RULES))
    variants.append(("when read backwards", norm[::-1], _EXEC_CRITICAL))
    for note, vt, rules in variants:
        _apply(vt, rules, context, note, out, seen)
    _blobs(norm, context, out, seen)
    return out


def apply_text(rep, text: str, where: str, context: str = "template") -> None:
    """Runs the text checks and records the result on a file report."""
    rep.declare(*CONTENT_CHECKS)
    if len(text) > MAX_TEXT:
        for c in CONTENT_CHECKS:
            rep.partial(c, f"{where}: only the first {MAX_TEXT:,} characters were analysed")
        rep.add("content.obfuscation", "medium", "Oversized text", f"{where} has {len(text):,} characters.", location=where)
    for f in scan_text(text, context):
        rep.add(f["check"], f["severity"], f["title"], f["detail"], f["evidence"], where)
