"""Pickle, PyTorch, NumPy and ZIP archive checks. Pickles are walked opcode by opcode;
nothing is ever unpickled."""

from __future__ import annotations

import ast
import io
import re
import warnings
import zipfile
from dataclasses import dataclass, field
from pickletools import (TAKEN_FROM_ARGUMENT1, TAKEN_FROM_ARGUMENT4, TAKEN_FROM_ARGUMENT4U,
                         TAKEN_FROM_ARGUMENT8U, UP_TO_NEWLINE, code2op)

from ..core import fmt_size, safe

MAX_OPS = 30_000_000
BIG = 16 << 20
_LEN = {TAKEN_FROM_ARGUMENT1: (1, False), TAKEN_FROM_ARGUMENT4: (4, True),
        TAKEN_FROM_ARGUMENT4U: (4, False), TAKEN_FROM_ARGUMENT8U: (8, False)}
_STR_OPS = {"SHORT_BINUNICODE", "BINUNICODE", "BINUNICODE8", "UNICODE", "STRING", "BINSTRING", "SHORT_BINSTRING"}
_BYTES_OPS = {"BINBYTES", "SHORT_BINBYTES", "BINBYTES8", "BYTEARRAY8"}
_IDENT = re.compile(r"[A-Za-z_][\w.]*\Z")
LEGACY_TORCH = b"\x80\x02\x8a\nl\xfc\x9cF\xf9 j\xa8P\x19."

SAFE_BUILTINS = {"set", "frozenset", "list", "dict", "tuple", "int", "float", "bool", "str", "bytes", "bytearray",
                 "complex", "slice", "range", "object", "long", "unicode"}
BUILTIN_EXEC = {"eval", "exec", "execfile", "compile", "open", "file", "__import__", "getattr", "setattr", "delattr",
                "globals", "locals", "vars", "input", "raw_input", "breakpoint", "apply", "exit", "quit", "help"}
SAFE = {
    ("collections", "OrderedDict"), ("collections", "defaultdict"), ("collections", "deque"), ("collections", "Counter"),
    ("copyreg", "_reconstructor"), ("copy_reg", "_reconstructor"), ("re", "_compile"), ("_codecs", "encode"),
    ("torch._utils", "_rebuild_tensor"), ("torch._utils", "_rebuild_tensor_v2"), ("torch._utils", "_rebuild_parameter"),
    ("torch._utils", "_rebuild_parameter_with_state"), ("torch._utils", "_rebuild_qtensor"),
    ("torch._utils", "_rebuild_sparse_tensor"), ("torch._utils", "_rebuild_device_tensor_from_numpy"),
    ("torch.nn.parameter", "Parameter"), ("torch._tensor", "_rebuild_from_type_v2"),
    ("torch.serialization", "_get_layout"), ("torch.storage", "UntypedStorage"), ("torch.storage", "TypedStorage"),
    ("torch.storage", "_TypedStorage"),
    ("numpy.core.multiarray", "_reconstruct"), ("numpy.core.multiarray", "scalar"),
    ("numpy._core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "scalar"),
    ("numpy", "ndarray"), ("numpy", "dtype"), ("numpy.core.numeric", "_frombuffer"), ("numpy._core.numeric", "_frombuffer"),
}
DANGER_PREFIX = ("numpy.testing", "numpy.f2py", "numpy.distutils", "torch.hub", "torch.utils.cpp_extension",
                 "os", "posix", "nt", "subprocess", "sys", "runpy", "importlib", "imp", "socket", "shutil", "pty",
                 "commands", "popen2", "ctypes", "_ctypes", "cffi", "multiprocessing", "signal", "webbrowser",
                 "urllib", "urllib2", "requests", "httpx", "aiohttp", "http", "ftplib", "smtplib", "telnetlib",
                 "paramiko", "pip", "code", "codeop", "pdb", "bdb", "timeit", "trace", "profile", "cProfile",
                 "doctest", "pydoc", "asyncio", "marshal", "pickle", "_pickle", "cPickle", "dill", "cloudpickle",
                 "zipfile", "tarfile", "tempfile", "platform", "getpass", "xmlrpc", "logging", "distutils",
                 "ensurepip", "venv", "_winapi", "winreg", "_winreg", "win32api", "win32com", "win32process",
                 "msvcrt", "fcntl", "resource", "mmap", "ssl", "fileinput", "setuptools", "pkg_resources")
RISKY_TOP = {"functools", "operator", "types", "itertools", "base64", "binascii", "codecs", "zlib", "bz2", "lzma",
             "gzip", "tensorflow", "keras", "copy", "inspect", "gc", "atexit", "threading", "sched", "weakref"}
RISKY_NAMES = {"system", "popen", "Popen", "run", "call", "check_output", "check_call", "spawn", "execv", "execve",
               "eval", "exec", "load", "loads", "read_file", "write_file", "get_file", "urlopen", "urlretrieve",
               "runstring", "compile", "__import__", "getattr", "open", "rmtree", "remove", "unlink", "move",
               "copyfile", "symlink", "chmod", "kill", "fork", "_load_from_bytes", "read_pickle", "load_module",
               "import_module", "exec_module"}
LIB_PREFIX = ("torch", "torchvision", "torchaudio", "transformers", "sklearn", "numpy", "scipy", "pandas", "xgboost",
              "lightgbm", "catboost", "joblib", "tokenizers", "sentencepiece", "datasets", "pytorch_lightning",
              "lightning", "omegaconf", "argparse", "typing", "enum", "datetime", "decimal", "fractions", "uuid", "re",
              "collections", "dataclasses", "pathlib", "fairseq", "diffusers", "peft", "safetensors", "ultralytics",
              "timm", "einops", "_codecs", "copyreg", "array", "numbers", "builtins", "__builtin__")


# Words in a module or callable name that mark code execution, file access or remote code. Libraries
# that are otherwise trusted (torch, transformers, numpy) contain functions like these, and a pickle can
# call any of them, so a trusted library prefix never lowers the rating of such a name.
GADGET_TOKENS = {"exec", "eval", "compile", "system", "popen", "spawn", "subprocess", "shell", "src", "source",
                 "ctypes", "cdll", "ctypeslib", "codecache", "inductor", "download", "urlretrieve", "write",
                 "remove", "unlink", "rmtree", "rename", "chmod", "run", "call", "invoke"}
GADGET_PHRASES = ("load_library", "dynamic_module", "remote_code", "cpp_extension", "from_src")


def _gadget_like(part: str) -> bool:
    low = part.lower()
    return any(t in GADGET_TOKENS for t in low.split("_")) or any(p in low for p in GADGET_PHRASES)


def classify(mod: str, name: str) -> str:
    """safe, low (library class), medium (unknown or library function), high (gadget) or critical
    (code execution). The rating is decided by what a name can do, not by the library it comes from:
    only exact, reviewed names are safe, and a library prefix only ever applies to classes."""
    top = mod.split(".")[0]
    if (mod, name) in SAFE:
        return "safe"
    if mod == "torch._utils" and name.startswith("_rebuild_") and _IDENT.match(name) and "." not in name:
        return "safe"
    if mod == "torch" and (name.endswith("Storage") or name.endswith("Tensor") or name in ("Size", "device", "dtype")):
        return "safe"
    if top in ("builtins", "__builtin__", "__builtins__"):
        return "safe" if name in SAFE_BUILTINS else "critical" if name in BUILTIN_EXEC else "high"
    if top in ("io", "_io"):
        return "critical" if name in ("open", "FileIO", "open_code") else "medium"
    if any(mod == p or mod.startswith(p + ".") for p in DANGER_PREFIX):
        return "critical"
    if top in RISKY_TOP or name.split(".")[-1] in RISKY_NAMES:
        return "high"
    if not _IDENT.match(mod) or not _IDENT.match(name):
        return "high"
    if "." in name:
        # Protocol 4 resolves dotted names attribute by attribute, which reaches methods such as
        # pathlib.Path.write_text that no tensor or plain object needs.
        return "high"
    if any(_gadget_like(part) for part in mod.split(".") + [name]):
        return "high"
    if any(mod == p or mod.startswith(p + ".") for p in LIB_PREFIX):
        return "low" if name[:1].isupper() else "medium"
    return "medium"


class PickleError(ValueError):
    pass


@dataclass
class PickleResult:
    imports: list = field(default_factory=list)
    unresolved: int = 0
    ops: int = 0
    calls: int = 0
    ext: int = 0
    streams: int = 0
    nested: int = 0
    trailing: int = 0
    error: str | None = None


class _Reader:
    """Sequential reader that never reads past the declared size, whatever a length field claims."""

    def __init__(self, f, size: int, pos: int = 0):
        self.f, self.size, self.pos = f, size, pos

    def read(self, n: int) -> bytes:
        b = self.f.read(max(0, min(n, self.size - self.pos)))
        self.pos += len(b)
        return b

    def readline(self) -> bytes:
        b = self.f.readline(65536)
        self.pos += len(b)
        return b

    def skip(self, n: int) -> None:
        self.f.seek(n, 1)
        self.pos += n


def _next(r: _Reader):
    c = r.read(1)
    if not c:
        raise PickleError("the stream ends without a STOP opcode")
    op = code2op.get(c.decode("latin-1"))
    if op is None:
        raise PickleError(f"invalid opcode 0x{c[0]:02x} at offset {r.pos - 1:,}")
    a = op.arg
    if a is None:
        return op.name, None
    if a.n >= 0:
        raw = r.read(a.n)
        if len(raw) != a.n:
            raise PickleError("an argument is cut off")
        return op.name, a.reader(io.BytesIO(raw))
    if a.n == UP_TO_NEWLINE:
        try:
            return op.name, a.reader(r)
        except Exception as exc:
            raise PickleError(f"bad text argument: {safe(exc, 80)}") from None
    width, signed = _LEN[a.n]
    raw = r.read(width)
    if len(raw) != width:
        raise PickleError("a length field is cut off")
    n = int.from_bytes(raw, "little", signed=signed)
    if n < 0 or n > r.size - r.pos:
        raise PickleError(f"a length field claims {n:,} bytes, more than the file holds")
    if n > BIG:
        r.skip(n)
        return op.name, None
    data = r.read(n)
    if a.name.startswith("unicode"):
        return op.name, data.decode("utf-8", "replace")
    if a.name.startswith("string"):
        return op.name, data.decode("latin-1")
    if a.name.startswith("long"):
        return op.name, None
    return op.name, data


def _looks_like_pickle(b) -> bool:
    return len(b) > 8 and b[0] == 0x80 and 2 <= b[1] <= 5


def _stream(r: _Reader, res: PickleResult, depth: int) -> None:
    """Walks one pickle up to its STOP opcode and records every import it would perform."""
    recent: list = []
    memo: dict = {}
    memo_n = 0
    while True:
        if res.ops >= MAX_OPS:
            raise PickleError(f"more than {MAX_OPS:,} opcodes")
        name, arg = _next(r)
        res.ops += 1
        if name == "STOP":
            return
        if name in ("GLOBAL", "INST"):
            mod, _, nm = arg.partition(" ")
            res.imports.append((mod, nm))
            recent.append(None)
        elif name == "STACK_GLOBAL":
            nm = recent.pop() if recent else None
            mod = recent.pop() if recent else None
            if isinstance(mod, str) and isinstance(nm, str):
                res.imports.append((mod, nm))
            else:
                res.unresolved += 1
            recent.append(None)
        elif name in _STR_OPS or name in _BYTES_OPS:
            recent.append(arg if isinstance(arg, str) and name in _STR_OPS else None)
            raw = arg.encode("latin-1", "ignore") if isinstance(arg, str) else arg
            if raw is not None and _looks_like_pickle(raw) and depth < 3:
                sub = analyze_pickle(io.BytesIO(bytes(raw)), len(raw), 0, depth + 1)
                if sub.imports or sub.streams:
                    res.nested += 1
                    res.imports += sub.imports
                    res.unresolved += sub.unresolved
                    res.calls += sub.calls
        elif name == "MEMOIZE":
            if recent and isinstance(recent[-1], str):
                memo[memo_n] = recent[-1]
            memo_n += 1
        elif name in ("PUT", "BINPUT", "LONG_BINPUT"):
            if recent and isinstance(recent[-1], str):
                memo[arg] = recent[-1]
        elif name in ("GET", "BINGET", "LONG_BINGET"):
            recent.append(memo.get(arg))
        elif name == "POP":
            if recent:
                recent.pop()
        elif name == "DUP":
            recent.append(recent[-1] if recent else None)
        elif name in ("PROTO", "FRAME"):
            pass
        else:
            if name in ("REDUCE", "OBJ", "NEWOBJ", "NEWOBJ_EX", "BUILD"):
                res.calls += 1
            elif name in ("EXT1", "EXT2", "EXT4"):
                res.ext += 1
            recent.append(None)
        if len(recent) > 32:
            del recent[:16]


def analyze_pickle(f, size: int, start: int = 0, depth: int = 0) -> PickleResult:
    """Walks every pickle stored one after another from `start`. `f` must be positioned at `start`."""
    res = PickleResult()
    r = _Reader(f, size, start)
    try:
        _stream(r, res, depth)
        res.streams = 1
    except PickleError as exc:
        res.error = str(exc)
        return res
    while r.pos < size and res.streams < 64:
        mark = r.pos
        head = r.read(2)
        f.seek(mark)
        r.pos = mark
        tmp = PickleResult()
        try:
            _stream(r, tmp, depth)
            ok = True
        except PickleError:
            ok = False
        # Bytes after a pickle count as another pickle only when they clearly are one. Raw tensor
        # data that follows a legacy PyTorch pickle must not be read as opcodes.
        plausible = _looks_like_pickle(head + b"\0" * 8) or (
            ok and tmp.imports and all(_IDENT.match(m) and _IDENT.match(n) for m, n in tmp.imports))
        if not plausible:
            res.trailing = size - mark
            break
        res.imports += tmp.imports
        res.unresolved += tmp.unresolved
        res.calls += tmp.calls
        res.ops += tmp.ops
        res.nested += tmp.nested
        res.streams += 1
        if not ok:
            res.error = "a later pickle in the file is malformed"
            break
    return res


def report_pickle(rep, res: PickleResult, where: str = "", legacy_torch: bool = False) -> None:
    rep.declare("pickle.parse", "pickle.imports", "pickle.structure")
    groups: dict = {}
    for mod, name in dict.fromkeys(res.imports):
        groups.setdefault(classify(mod, name), []).append(f"{mod}.{name}")
    listing = lambda xs: ", ".join(safe(x, 80) for x in xs[:12]) + (f" (+{len(xs) - 12} more)" if len(xs) > 12 else "")
    if "critical" in groups:
        rep.add("pickle.imports", "critical", "Pickle runs code when loaded",
                "Loading this file calls functions that execute commands, import modules or open files.",
                listing(groups["critical"]), where)
    if "high" in groups:
        rep.add("pickle.imports", "high", "Pickle uses callables that enable code execution",
                "These callables are building blocks of pickle exploits and are not needed to store tensors.",
                listing(groups["high"]), where)
    if "medium" in groups:
        rep.add("pickle.imports", "medium", "Pickle imports unrecognised code",
                "Loading the file imports these names. Whatever they do on import or construction will run.",
                listing(groups["medium"]), where)
    if "low" in groups:
        rep.add("pickle.imports", "low", "Pickle rebuilds library objects, not only tensors",
                "This is a whole-object pickle. It is as safe as every class it constructs; a plain state dict "
                "or safetensors file is safer.", listing(groups["low"]), where)
    if res.unresolved:
        rep.add("pickle.imports", "high", "Pickle hides what it imports",
                f"{res.unresolved} import(s) are assembled on the stack in a way that cannot be resolved without "
                "running the pickle. Honest writers never do this.", location=where)
    if res.ext:
        rep.add("pickle.imports", "medium", "Pickle uses the extension registry",
                "EXT opcodes resolve to whatever the loading process registered.", location=where)
    if res.error:
        rep.add("pickle.parse", "medium", "Pickle stream is malformed",
                f"{res.error}. Imports found before the error are reported, but the rest could not be analysed.",
                location=where)
        rep.partial("pickle.imports", "the stream is malformed")
    if res.nested:
        rep.add("pickle.structure", "medium", "Pickle inside a pickle",
                f"{res.nested} embedded pickle(s) were found in byte strings and analysed too.", location=where)
    if res.trailing and not legacy_torch:
        rep.add("pickle.structure", "low", "Data after the end of the pickle",
                f"{fmt_size(res.trailing)} follow the last pickle and are ignored by pickle.load.", location=where)
    if res.streams > 1 and not legacy_torch:
        rep.add("pickle.structure", "low", "Several pickles in one file",
                f"{res.streams} pickles are stored back to back; all were analysed.", location=where)
    rep.add("pickle.parse", "info", "Pickle is an executable format",
            f"{res.ops:,} opcodes analysed, {len(set(res.imports))} distinct import(s). Even a clean pickle should "
            "only be loaded with restricted loaders (torch.load(weights_only=True)); prefer safetensors.",
            location=where)


def scan_pickle(rep, f, size, path, opts) -> None:
    f.seek(0)
    head = f.read(len(LEGACY_TORCH))
    f.seek(0)
    res = analyze_pickle(f, size)
    if res.error and res.ops < 3 and not res.imports and not _looks_like_pickle(head):
        rep.format = "unknown"  # not a pickle after all
        return
    if (not res.imports and not res.unresolved and not res.ext and res.ops <= 16 and res.streams <= 1 and not _looks_like_pickle(head)
            and head != LEGACY_TORCH and size >= 1 << 20 and res.trailing > 0.99 * size):
        # A few bytes that happen to read as opcodes, then megabytes of something else: another binary
        # format under a pickle-style name (.bin is also used for raw weights). It imports nothing,
        # so it could not run code even if a pickle loader did read it.
        rep.format = "unknown"
        rep.info["note"] = ("not a pickle: the file only shares a pickle-style name (.bin, .pt, ...). Its format is "
                            "not one this scanner analyses")
        return
    legacy = head == LEGACY_TORCH
    rep.info.update({"pickles": res.streams, "opcodes": res.ops, "legacy PyTorch file": legacy})
    report_pickle(rep, res, legacy_torch=legacy)


# ---------------------------------------------------------------- NumPy

def scan_npy_stream(rep, f, size: int, where: str = "") -> None:
    rep.declare("npy.header")
    head = f.read(10)
    if head[:6] != b"\x93NUMPY" or len(head) < 10:
        rep.add("npy.header", "medium", "Malformed NumPy header", location=where)
        return
    if head[6] == 1:
        hlen, used = int.from_bytes(head[8:10], "little"), 10
    else:
        more = f.read(2)
        hlen, used = int.from_bytes(head[8:10] + more, "little"), 12
    if hlen > 65536:
        rep.add("npy.header", "medium", "Oversized NumPy header", f"{hlen:,} bytes.", location=where)
        return
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            meta = ast.literal_eval(f.read(hlen).decode("latin-1"))
        descr = str(meta["descr"])
    except Exception:
        rep.add("npy.header", "medium", "NumPy header cannot be parsed", location=where)
        return
    if "O" in descr:
        rep.add("npy.header", "medium", "Object array stored as a pickle",
                "The array only loads with allow_pickle=True, which runs the embedded pickle.", location=where)
        report_pickle(rep, analyze_pickle(f, size, used + hlen), where)


def scan_npy(rep, f, size, path, opts) -> None:
    f.seek(0)
    scan_npy_stream(rep, f, size)


# ---------------------------------------------------------------- ZIP based formats

def _zip_common(rep, zf) -> list:
    rep.declare("archive.paths", "archive.bomb", "archive.members")
    infos = zf.infolist()
    names: set = set()
    total = packed = 0
    for i in infos:
        n = i.filename
        if n.startswith(("/", "\\")) or re.match(r"[A-Za-z]:", n) or ".." in re.split(r"[\\/]", n):
            rep.add("archive.paths", "high", "Archive member escapes the extraction folder", "", n)
        if (i.external_attr >> 16) & 0o170000 == 0o120000:
            rep.add("archive.paths", "high", "Archive contains a symbolic link", "", n)
        if n in names:
            rep.add("archive.paths", "medium", "Duplicate archive member",
                    "Readers disagree on which copy they use.", n)
        names.add(n)
        total += i.file_size
        packed += i.compress_size
        if i.file_size > 256 << 20 and i.compress_size and i.file_size / i.compress_size > 500:
            rep.add("archive.bomb", "medium", "Extreme compression ratio",
                    f"{fmt_size(i.compress_size)} expands to {fmt_size(i.file_size)}.", n)
    rep.info.update({"archive members": len(infos), "uncompressed size": fmt_size(total)})
    return infos


def scan_zip(rep, f, size, path, opts) -> None:
    """PyTorch checkpoints, Keras archives, NumPy .npz files and any other ZIP."""
    from .fmt_other import scan_keras_config  # local import avoids a cycle

    f.seek(0)
    try:
        zf = zipfile.ZipFile(f)
    except Exception as exc:
        rep.error = f"not a readable ZIP archive: {safe(exc, 100)}"
        return
    with zf, warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        infos = _zip_common(rep, zf)
        if len(infos) > 200_000:
            rep.partial("archive.members", "more than 200,000 members; only the first were analysed")
            infos = infos[:200_000]
        names = [i.filename for i in infos]
        if any(n == "data.pkl" or n.endswith("/data.pkl") for n in names):
            rep.format = "torch-zip"
            rep.sanitizer = "torch"
        elif "config.json" in names and ("metadata.json" in names or "model.weights.h5" in names):
            rep.format = "keras"
        elif names and all(n.endswith(".npy") for n in names):
            rep.format = "npz"
        other = 0
        for i in infos:
            n = i.filename
            if i.is_dir():
                continue
            low = n.lower()
            is_data = "/data/" in "/" + n or low.endswith((".data", "/version", "/byteorder", ".format_version",
                                                           "serialization_id"))
            try:
                if low.endswith((".pkl", ".pickle")):
                    with zf.open(i) as m:
                        report_pickle(rep, analyze_pickle(m, i.file_size), n)
                elif low.endswith(".npy"):
                    with zf.open(i) as m:
                        scan_npy_stream(rep, m, i.file_size, n)
                elif rep.format == "keras" and n == "config.json":
                    with zf.open(i) as m:
                        scan_keras_config(rep, m.read(64 << 20), n)
                elif rep.format == "torch-zip" and (is_data or n in ("version", "byteorder")):
                    continue
                elif rep.format == "torch-zip" and "/code/" in "/" + n:
                    rep.add("archive.members", "low", "TorchScript program inside the checkpoint",
                            "torch.jit.load interprets this code. It is not Python, but it can call file and "
                            "network operators.", n)
                else:
                    with zf.open(i) as m:
                        head = m.read(16)
                        if _looks_like_pickle(head):
                            with zf.open(i) as m2:
                                report_pickle(rep, analyze_pickle(m2, i.file_size), n)
                        elif rep.format not in ("keras",) or not low.endswith((".h5", ".json")):
                            other += 1
            except Exception as exc:
                rep.add("archive.members", "medium", "Archive member cannot be read",
                        f"{type(exc).__name__}: {safe(exc, 100)}", n)
        if other:
            rep.partial("archive.members", f"{other} member(s) of other types were not analysed; extract and scan them")
        if any("Overlapped" in str(w.message) for w in caught):
            rep.add("archive.bomb", "medium", "Overlapping archive entries",
                    "Several entries share the same compressed bytes, which is how small archives expand to huge sizes.")
        if rep.format == "zip":
            rep.info["note"] = "generic ZIP archive"
