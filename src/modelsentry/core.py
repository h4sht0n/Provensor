"""Shared data model and low-level helpers. Nothing in this package ever loads,
renders or executes the files it inspects."""

from __future__ import annotations

import math
import os
import stat
import unicodedata
from dataclasses import dataclass, field

from . import progress

try:
    import numpy as _np
except Exception:  # pragma: no cover - numpy is a dependency, this is only a fallback
    _np = None

RELEASE = "0.4.0.dev0"


def _commit() -> str:
    """The git commit this copy runs from, read from .git without running git; "" for an installed
    release. Lets a report say exactly which code produced it."""
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    git = os.path.join(root, ".git")
    try:
        if os.path.isfile(git):  # a worktree: "gitdir: <path>"
            with open(git, encoding="utf-8") as fh:
                git = os.path.join(root, fh.read().split(":", 1)[1].strip())
        with open(os.path.join(git, "HEAD"), encoding="utf-8") as fh:
            head = fh.read(200).strip()
        if not head.startswith("ref:"):
            return head[:12]
        ref = head[4:].strip()
        try:
            with open(os.path.join(git, *ref.split("/")), encoding="utf-8") as fh:
                return fh.read(200).strip()[:12]
        except OSError:
            with open(os.path.join(git, "packed-refs"), encoding="utf-8") as fh:
                for line in fh:
                    if line.rstrip().endswith(" " + ref):
                        return line[:12]
    except (OSError, IndexError):
        pass
    return ""


COMMIT = _commit()
VERSION = RELEASE + (f"+g{COMMIT}" if COMMIT else "")
TOOL = "modelsentry"

SEV_RANK = {"info": 0, "low": 1, "medium": 2, "high": 3, "critical": 4}
VERDICT_RANK = {"PASS": 0, "INCOMPLETE": 1, "UNSUPPORTED": 2, "ERROR": 3, "REVIEW": 4, "UNSAFE": 5}
VERDICT_TEXT = {
    "PASS": "Every check ran and nothing was found.",
    "INCOMPLETE": "Nothing was found, but at least one check could not run completely.",
    "UNSUPPORTED": "The file type is not covered by this tool, so it was not checked.",
    "ERROR": "The file could not be read or analysed.",
    "REVIEW": "Something unusual was found. A person should look before the model is used.",
    "UNSAFE": "A pattern used in real attacks, or a way to run code, was found. Do not load it.",
}

# Every check the tool can perform. A report lists each one that applied to a file.
CHECKS = {
    "generic.integrity": "File hash matches the expected SHA-256",
    "generic.polyglot": "File is not also a valid ZIP archive (polyglot)",
    "generic.embedded_exec": "No embedded executable or archive anywhere in the file",
    "gguf.header": "GGUF header is well-formed and within safe limits",
    "gguf.metadata": "Metadata keys are unique and sane",
    "gguf.tensors": "Tensor table is consistent (bounds, overlaps, alignment)",
    "gguf.padding": "Padding between sections holds no hidden data",
    "gguf.trailing": "No data after the last tensor",
    "template.parse": "Chat template parses for static analysis",
    "template.ssti": "Chat template has no sandbox-escape or code-execution constructs",
    "template.trigger": "Chat template has no hidden triggers on message content",
    "content.exec": "No shell commands, downloaders or droppers in model-supplied text",
    "content.injection": "No hidden instructions to the model in model-supplied text",
    "content.exfil": "No data-exfiltration patterns or references to secrets",
    "content.network": "No unexpected URLs or network endpoints",
    "content.obfuscation": "No obfuscated, encoded or invisible text",
    "pickle.parse": "Pickle stream parsed statically (never loaded)",
    "pickle.imports": "Pickle only references safe tensor-rebuilding callables",
    "pickle.structure": "No nested, stacked or trailing pickle data",
    "archive.paths": "Archive member names are safe (no traversal, links or duplicates)",
    "archive.bomb": "Archive is not a decompression bomb",
    "archive.members": "All archive members were analysed",
    "npy.header": "NumPy header is valid and holds no object arrays that need pickle",
    "st.header": "Safetensors header is valid JSON within limits",
    "st.layout": "Tensor offsets cover the file exactly (no gaps, overlaps or trailing data)",
    "st.metadata": "Safetensors metadata is plain text without commands",
    "onnx.structure": "ONNX protobuf parses cleanly",
    "onnx.external": "External data paths stay inside the model directory",
    "onnx.ops": "Model uses only standard operator domains",
    "keras.config": "Keras config has no Lambda layers or arbitrary module imports",
    "h5.lambda": "HDF5 model has no embedded Lambda code (heuristic)",
    "tf.ops": "TensorFlow graph has no file or Python-execution ops (heuristic)",
    "config.remote_code": "Config does not require running repository code",
    "code.calls": "Bundled Python code has no process, network or eval calls",
    "yaml.tags": "YAML has no Python object-construction tags",
    "template.baseline": "Chat template is identical to the original model's template",
    "gguf.weights": "No hidden content in unused weight blocks (heuristic)",
    "policy.pickle": "File format cannot execute code (strict policy)",
    "docs.injection": "Documentation holds no instructions or commands aimed at AI agents",
    "remote.download": "Downloaded file matches the size and hash published by the hub",
}

# Default advice per check, used when a finding does not bring its own.
REC = {
    "generic.integrity": "Delete the file and download it again from the original source.",
    "generic.polyglot": "Do not open the file with archive tools or loaders. Rebuild it with `sanitize` or obtain a clean copy.",
    "generic.embedded_exec": "Treat the file as a malware carrier. Rebuild it with `sanitize` if the format supports it, and check the machine if the model was already used with an agent.",
    "gguf.header": "Do not load the file. Download it again; if the problem persists the file is crafted.",
    "gguf.metadata": "Rebuild the file with `sanitize`, which keeps one copy of each key.",
    "gguf.tensors": "Do not load the file. A consistent tensor table cannot be rebuilt automatically; get a clean copy.",
    "gguf.padding": "Rebuild the file with `sanitize`, which zeroes all padding.",
    "gguf.trailing": "Rebuild the file with `sanitize`, which drops everything after the last tensor.",
    "template.parse": "Read the template by hand, or replace it with the original model's template (`sanitize --replace-template`).",
    "template.ssti": "Remove or replace the chat template (`sanitize --strip-template` or `--replace-template`).",
    "template.trigger": "Compare the template with the original model's. If it differs, replace it (`sanitize --replace-template`).",
    "content.exec": "Do not use this model with agents or tools. Remove or replace the chat template (`sanitize --strip-template` or `--replace-template`) and scan again.",
    "content.injection": "Replace the chat template with the one published by the original model author (`sanitize --replace-template`).",
    "content.exfil": "Replace the chat template and review what the model could have sent out if it was already used.",
    "content.network": "Check who owns the address. Templates normally need no URLs; replace the template if unsure.",
    "content.obfuscation": "Legitimate templates have no reason to hide text. Replace the chat template.",
    "pickle.parse": "Do not load the file. Ask the publisher for a safetensors version.",
    "pickle.imports": "Do not load this pickle. Use a safetensors release, or convert with `sanitize` (only succeeds when the file holds plain tensors).",
    "pickle.structure": "Do not load the file with pickle. Prefer safetensors.",
    "archive.paths": "Do not extract the archive.",
    "archive.bomb": "Do not extract or load the archive.",
    "archive.members": "Extract the archive in a sandbox and scan the members individually.",
    "npy.header": "Load only with allow_pickle=False.",
    "st.header": "Do not load the file; download it again.",
    "st.layout": "The file carries bytes no tensor refers to. Re-save it from a trusted loader or download again.",
    "st.metadata": "Metadata is not executed, but review it before feeding it to any tool.",
    "onnx.structure": "Do not load the file.",
    "onnx.external": "Do not load this model: the path makes the runtime read files outside the model directory.",
    "onnx.ops": "Custom operators need a native library. Only load one you built or trust.",
    "keras.config": "Load only with safe_mode=True (Keras 3) and never with enable_unsafe_deserialization().",
    "h5.lambda": "Convert to the .keras format in a sandbox, or get the model in a safer format.",
    "tf.ops": "Review the graph before serving; run it without filesystem access.",
    "config.remote_code": "Never pass trust_remote_code=True unless you have read the repository's Python files.",
    "code.calls": "Read the flagged lines. Do not enable trust_remote_code for this repository.",
    "yaml.tags": "Only load with yaml.safe_load.",
    "template.baseline": "Read the differences. If you cannot explain them, replace the template with the original (`sanitize --replace-template`).",
    "gguf.weights": "Rebuild the file with `sanitize --scrub-weights`, which zeroes unused weight blocks without changing the model's values.",
    "policy.pickle": "Use a safetensors version of this model, or convert the file with `sanitize`.",
    "docs.injection": "Do not let an AI agent read this repository's documentation unattended.",
    "remote.download": "Delete the download and fetch it again.",
}


def safe(text: object, limit: int = 400) -> str:
    """Text from an untrusted file, made safe to print or embed. Control, format, private-use and
    unassigned characters are written as escapes, so nothing can move the cursor, hide or reorder text."""
    out = []
    for ch in str(text)[: limit * 2]:
        if ch == "\n":
            out.append("\\n")
        elif ch == "\t":
            out.append("\\t")
        elif ch == "\r":
            out.append("\\r")
        else:
            cat = unicodedata.category(ch)
            if cat[0] == "C" or cat in ("Zl", "Zp"):
                o = ord(ch)
                out.append("\\x%02x" % o if o < 256 else "\\u%04x" % o if o < 0x10000 else "\\U%08x" % o)
            else:
                out.append(ch)
    s = "".join(out)
    return s if len(s) <= limit else s[:limit] + "…"


def fmt_size(n: int | None) -> str:
    if n is None:
        return "?"
    x = float(n)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if x < 1024 or unit == "TB":
            return f"{int(x)} B" if unit == "B" else f"{x:.1f} {unit}"
        x /= 1024
    return f"{n} B"


def entropy(data: bytes) -> float:
    if not data:
        return 0.0
    n = len(data)
    return -sum((c / n) * math.log2(c / n) for c in (data.count(i) for i in range(256)) if c)


def open_regular(path: str):
    """Opens a regular file without blocking. Devices, pipes and sockets are refused."""
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)
    fd = os.open(path, flags)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise OSError("not a regular file")
        return os.fdopen(fd, "rb"), st.st_size
    except BaseException:
        os.close(fd)
        raise


MAX_SAME_FINDING = 25  # per file: one problem repeated across thousands of tensors is listed 25 times


@dataclass
class Finding:
    check: str
    severity: str
    title: str
    detail: str = ""
    evidence: str = ""
    location: str = ""
    recommendation: str = ""


@dataclass
class Check:
    id: str
    title: str
    status: str = "pass"  # pass | finding | partial | not_run
    note: str = ""
    flag: str = ""  # partial | not_run, kept even when a finding sets the status


@dataclass
class FileReport:
    path: str
    label: str = ""
    format: str = "unknown"
    size: int = 0
    sha256: str = ""
    verdict: str = "PASS"
    checks: dict = field(default_factory=dict)
    findings: list = field(default_factory=list)
    info: dict = field(default_factory=dict)
    error: str | None = None
    sanitizer: str = ""  # "gguf" | "torch" | ""
    seconds: float = 0.0
    suppressed: list = field(default_factory=list)
    _kinds: dict = field(default_factory=dict, repr=False, compare=False)  # findings seen per (check, severity, title)

    def declare(self, *ids: str) -> None:
        for i in ids:
            if i not in self.checks:
                self.checks[i] = Check(i, CHECKS[i])

    def add(self, check, severity, title, detail="", evidence="", location="", rec="") -> None:
        self.declare(check)
        f = Finding(check, severity, title, detail, safe(evidence, 600) if evidence else "", safe(location, 200),
                    rec or REC.get(check, ""))
        key = (f.check, f.severity, f.title, f.evidence, f.location)
        if any((g.check, g.severity, g.title, g.evidence, g.location) == key for g in self.findings):
            return
        kind = (f.check, f.severity, f.title)
        seen = self._kinds.get(kind, 0)
        self._kinds[kind] = seen + 1
        if seen >= MAX_SAME_FINDING:  # counted and summarised in finalize(), not listed one by one
            if severity != "info":
                self.checks[check].status = "finding"
            return
        self.findings.append(f)
        if severity != "info":
            self.checks[check].status = "finding"

    def _mark(self, check: str, status: str, note: str) -> None:
        self.declare(check)
        c = self.checks[check]
        if c.flag != "not_run":
            c.flag = status
        if c.status == "pass":
            c.status = status
        c.note = (c.note + "; " + note) if c.note and note not in c.note else (c.note or note)

    def partial(self, check: str, note: str) -> None:
        self._mark(check, "partial", note)

    def not_run(self, check: str, note: str) -> None:
        self._mark(check, "not_run", note)

    def note(self, check: str, note: str) -> None:
        self.declare(check)
        c = self.checks[check]
        c.note = (c.note + "; " + note) if c.note else note

    def max_severity(self) -> int:
        return max((SEV_RANK[f.severity] for f in self.findings), default=-1)

    def finalize(self) -> "FileReport":
        for (check, severity, title), n in self._kinds.items():
            if n > MAX_SAME_FINDING:
                self.note(check, f"{n - MAX_SAME_FINDING:,} more {severity} finding(s) titled \"{title}\" are not "
                                 f"listed; the first {MAX_SAME_FINDING} are")
        self._kinds = {}
        mx = self.max_severity()
        if mx >= 3:
            self.verdict = "UNSAFE"
        elif self.error:
            self.verdict = "ERROR"
        elif mx >= 1:
            self.verdict = "REVIEW"
        elif self.format == "unknown":
            self.verdict = "UNSUPPORTED"
        elif any(c.status in ("partial", "not_run") for c in self.checks.values()):
            self.verdict = "INCOMPLETE"
        else:
            self.verdict = "PASS"
        self.findings.sort(key=lambda f: -SEV_RANK[f.severity])
        return self


# ---------------------------------------------------------------- embedded executables

OVERLAP = 8192
_MACHO = (b"\xcf\xfa\xed\xfe", b"\xce\xfa\xed\xfe", b"\xfe\xed\xfa\xcf", b"\xfe\xed\xfa\xce")
_CPUS = {7, 0x01000007, 12, 0x0100000C, 18, 0x01000012}
_ZIP_METHODS = {0, 8, 9, 12, 14, 93, 95, 98, 99}


def _find_all(buf: bytes, pat: bytes, cap: int = 200000):
    i = buf.find(pat)
    n = 0
    while i != -1 and n < cap:
        yield i
        n += 1
        i = buf.find(pat, i + 1)


_FIRST_BYTES = (b"M", b"\x7f", b"\xcf", b"\xce", b"\xfe", b"P", b"#")
_LUT = None


class _Finder:
    """Finds the offsets of several short byte patterns in one buffer. With numpy, one pass marks
    every position whose byte could start any pattern; each pattern then only checks those."""

    def __init__(self, buf):
        self.buf = buf
        self.fast = _np is not None and len(buf) >= 65536
        if self.fast:
            global _LUT
            if _LUT is None:
                _LUT = _np.zeros(256, dtype=bool)
                for c in _FIRST_BYTES:
                    _LUT[c[0]] = True
            self.a = _np.frombuffer(buf, dtype=_np.uint8)
            self.cand = _np.flatnonzero(_LUT[self.a])

    def find(self, magic: bytes, cap: int = 200000) -> list:
        if not self.fast:
            return list(_find_all(self.buf, magic, cap))
        a, n = self.a, len(magic)
        idx = self.cand[self.a[self.cand] == magic[0]]
        idx = idx[idx <= len(a) - n]
        for k in range(1, n):
            if not len(idx):
                break
            idx = idx[a[idx + k] == magic[k]]
        return idx[:cap].tolist()


def _positions(buf, magic: bytes, cap: int = 200000) -> list:
    return _Finder(buf).find(magic, cap)


def exe_signatures(buf: bytes, base: int = 0, scripts: bool = False) -> list:
    """Offsets and names of executable or archive headers in `buf`. Every signature is validated
    beyond its magic bytes, so random weight data does not match by chance."""
    hits = []
    n = len(buf)
    fd = _Finder(buf)
    for i in fd.find(b"MZ"):
        if i + 64 <= n:
            off = int.from_bytes(buf[i + 60 : i + 64], "little")
            if 0x40 <= off <= 0x1000 and buf[i + off : i + off + 4] == b"PE\x00\x00":
                hits.append((base + i, "Windows executable (PE)"))
    for i in fd.find(b"\x7fELF"):
        if i + 20 <= n and buf[i + 4] in (1, 2) and buf[i + 5] in (1, 2) and buf[i + 6] == 1:
            etype = int.from_bytes(buf[i + 16 : i + 18], "little" if buf[i + 5] == 1 else "big")
            if 1 <= etype <= 4:
                hits.append((base + i, "Linux executable (ELF)"))
    for magic in _MACHO:
        order = "little" if magic[0] in (0xCF, 0xCE) else "big"
        for i in fd.find(magic):
            if i + 16 <= n:
                cpu = int.from_bytes(buf[i + 4 : i + 8], order)
                ftype = int.from_bytes(buf[i + 12 : i + 16], order)
                if cpu in _CPUS and 1 <= ftype <= 12:
                    hits.append((base + i, "macOS executable (Mach-O)"))
    for i in fd.find(b"PK\x03\x04"):
        if i + 30 <= n and buf[i + 4] <= 63 and buf[i + 5] == 0:
            method = int.from_bytes(buf[i + 8 : i + 10], "little")
            nlen = int.from_bytes(buf[i + 26 : i + 28], "little")
            xlen = int.from_bytes(buf[i + 28 : i + 30], "little")
            name = buf[i + 30 : i + 30 + nlen]
            if method in _ZIP_METHODS and 1 <= nlen <= 255 and xlen <= 1024 and len(name) == nlen and all(
                0x20 <= c < 0x7F for c in name
            ):
                hits.append((base + i, "ZIP archive entry"))
    if scripts:
        for pat in (b"#!/bin/", b"#!/usr/bin/"):
            for i in fd.find(pat, 50):
                hits.append((base + i, "script with shebang line"))
    return sorted(set(hits))


THREADS = 1  # threads for the signature search of one large read; the engine sets it per process
PARALLEL_MIN = 64 << 20  # below this, threads cost more than they save
CHUNK = 8 << 20


def _chunk_work(b: bytes, buf, b0: int, final: bool, scripts: bool, sig_limit) -> tuple:
    """One piece of a read: its non-zero byte count and the signature hits that belong to it. numpy and
    the searches release the interpreter lock, so pieces run in parallel on separate cores."""
    nz = int(_np.count_nonzero(_np.frombuffer(b, dtype=_np.uint8))) if _np is not None else len(b) - b.count(0)
    hits = []
    if buf is not None:
        for o, label in exe_signatures(buf, b0, scripts):
            # A hit in the carried tail is reported when the next piece arrives.
            if (final or o < b0 + len(buf) - OVERLAP) and (sig_limit is None or o < sig_limit):
                hits.append((o, label))
    return nz, hits


def stream_scan(f, start: int, length: int, hasher=None, sigs: bool = True, scripts: bool = False,
                sample: int = 0, sig_limit: int | None = None, threads: int | None = None):
    """Reads [start, start+length) once. Returns (non-zero byte count, first `sample` bytes, signature hits).

    The file is read and hashed in order on this thread; counting and the signature search of each
    piece run on up to `threads` worker threads (default: THREADS) for reads of PARALLEL_MIN or more.
    The result is the same either way."""
    threads = THREADS if threads is None else threads
    pool = None
    if threads > 1 and length >= PARALLEL_MIN:
        from concurrent.futures import ThreadPoolExecutor
        pool = ThreadPoolExecutor(max_workers=threads, thread_name_prefix="ms-scan")
    f.seek(start)
    nonzero, samp, hits, carry = 0, b"", [], b""
    seen = set()
    pending = []

    def collect(res) -> None:
        nonlocal nonzero
        nz, found = res
        nonzero += nz
        for h in found:
            if h not in seen:
                seen.add(h)
                hits.append(h)

    off, remaining = start, length
    try:
        while remaining > 0:
            b = f.read(min(remaining, CHUNK))
            if not b:
                break
            remaining -= len(b)
            progress.advance(len(b))
            if hasher is not None:
                hasher.update(b)
            if len(samp) < sample:
                samp += b[: sample - len(samp)]
            buf = carry + b if sigs else None
            args = (b, buf, off - len(carry), remaining <= 0, scripts, sig_limit)
            if sigs:
                carry = buf[-OVERLAP:]
            off += len(b)
            if pool is None:
                collect(_chunk_work(*args))
                continue
            pending.append(pool.submit(_chunk_work, *args))
            while len(pending) >= 2 * threads:  # bounds memory: at most 2 pieces per thread in flight
                collect(pending.pop(0).result())
        for fu in pending:
            collect(fu.result())
    finally:
        if pool is not None:
            pool.shutdown(wait=True, cancel_futures=True)
    return nonzero, samp, hits
