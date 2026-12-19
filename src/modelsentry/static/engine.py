"""Format detection, per-file scan pipeline, directory walking and discovery of installed models."""

from __future__ import annotations

import datetime
import getpass
import hashlib
import json
import multiprocessing
import os
import platform
import re
import signal
import socket
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass, field, replace

from .. import progress
from . import fmt_gguf, fmt_other, fmt_pickle
from ..core import SEV_RANK, VERDICT_RANK, FileReport, open_regular, safe, stream_scan
from .textrules import apply_text

ZIP_FORMATS = {"zip", "torch-zip", "keras", "npz"}
TEXT_FORMATS = {"json", "jinja", "python", "yaml", "modelfile", "ollama-template", "ollama-system", "document"}
MMAP_FORMATS = {"onnx", "hdf5", "tf-pb"}
_IMAGE_MAGIC = {".png": b"\x89PNG", ".jpg": b"\xff\xd8", ".jpeg": b"\xff\xd8", ".gif": b"GIF8", ".webp": b"RIFF", ".pdf": b"%PDF"}
DEEP_SIG_FORMATS = {"gguf", "safetensors", "npy", "hdf5", "onnx", "tf-pb"}
PICKLE_EXT = {".pkl", ".pickle", ".pt", ".pth", ".bin", ".ckpt", ".joblib", ".dill", ".sav", ".p"}
IGNORE_EXT = {".md", ".txt", ".rst", ".gitattributes", ".gitignore", ".png", ".jpg", ".jpeg", ".gif", ".svg",
              ".webp", ".pdf", ".csv", ".tsv", ".toml", ".cfg", ".ini", ".lock", ".log", ".html", ".css",
              ".vocab", ".merges", ".license", ".sha256"}
IGNORE_NAMES = {"license", "notice", "readme", ".ds_store", "copying"}
SKIP_DIRS = {".git", "__pycache__"}
FORMAT_NAMES = {
    "gguf": "GGUF model", "safetensors": "Safetensors", "pickle": "Python pickle", "torch-zip": "PyTorch checkpoint",
    "npz": "NumPy archive", "npy": "NumPy array", "keras": "Keras archive", "zip": "ZIP archive",
    "hdf5": "HDF5 / Keras H5", "onnx": "ONNX model", "tf-pb": "TensorFlow graph", "json": "JSON config",
    "jinja": "Chat template", "python": "Python source", "yaml": "YAML", "modelfile": "Ollama Modelfile",
    "ollama-template": "Ollama template", "ollama-system": "Ollama system prompt", "unknown": "Unrecognised",
    "document": "Documentation",
    "unreadable": "Unreadable",
}


@dataclass
class Options:
    deep: bool = True
    strict: bool = False  # fail closed: anything not positively verified is not PASS
    remote: bool = False  # the file is read over HTTP range requests
    base_templates: list | None = None  # normalised templates of the original model
    base_label: str = ""
    base_error: str = ""  # an original template was named but could not be loaded: why
    # Containment of the parsers. With `isolate`, every file is analysed in a separate worker process
    # whose memory is capped and which is killed when it runs past its time budget, so a hostile file
    # that hangs or exhausts a parser costs one ERROR, not the scan. The CLI turns this on by default.
    isolate: bool = False
    file_timeout: float = 300.0  # seconds, plus 1 s for every 64 MiB of the file
    max_memory: int = 4 << 30  # bytes of heap per worker (RLIMIT_DATA); 0 = no limit
    identify: bool = False  # record host and user names in the report (off: reports are often shared)
    threads: int = 0  # threads for the full-file pass of one large file; 0 = the cores left over per job
    cache: bool = False  # reuse the result for a file unchanged since an earlier scan with the same code and options


@dataclass
class Scan:
    files: list = field(default_factory=list)
    ignored: list = field(default_factory=list)  # (path, reason)
    targets: list = field(default_factory=list)
    started: str = ""
    seconds: float = 0.0
    deep: bool = True
    strict: bool = False
    meta: dict = field(default_factory=dict)
    quarantined: list = field(default_factory=list)
    environment: dict = field(default_factory=dict)
    report_id: str = ""
    suppression: dict = field(default_factory=dict)
    policy: dict = field(default_factory=dict)  # the policy result, when a policy was given

    @property
    def verdict(self) -> str:
        if not self.files:
            return "UNSUPPORTED"
        return max((f.verdict for f in self.files), key=VERDICT_RANK.get)

    def counts(self) -> dict:
        out = dict.fromkeys(VERDICT_RANK, 0)
        for f in self.files:
            out[f.verdict] += 1
        return out


def detect(name: str, head: bytes, size: int) -> str:
    """The format of a file, from its content first and its name second."""
    low = name.lower()
    ext = os.path.splitext(low)[1]
    if head[:4] == b"GGUF":
        return "gguf"
    if head[:4] in (b"PK\x03\x04", b"PK\x05\x06"):
        return "zip"
    if head[:6] == b"\x93NUMPY":
        return "npy"
    if head[:8] == b"\x89HDF\r\n\x1a\n":
        return "hdf5"
    if len(head) >= 9 and head[8:9] == b"{" and 2 <= int.from_bytes(head[:8], "little") <= size - 8:
        return "safetensors"
    if len(head) >= 2 and head[0] == 0x80 and 2 <= head[1] <= 5:
        return "pickle"
    by_ext = {".safetensors": "safetensors", ".gguf": "gguf", ".onnx": "onnx", ".pb": "tf-pb", ".json": "json",
              ".jinja": "jinja", ".py": "python", ".yaml": "yaml", ".yml": "yaml"}
    if ext in by_ext:
        return by_ext[ext]
    if low == "modelfile":
        return "modelfile"
    if ext in PICKLE_EXT:
        return "pickle"
    if ext in _IMAGE_MAGIC:
        return "ignored" if head.startswith(_IMAGE_MAGIC[ext]) else "unknown"
    if ext in IGNORE_EXT or os.path.splitext(low)[0] in IGNORE_NAMES or low in IGNORE_NAMES:
        return "ignored"
    if head and b"\x00" not in head:
        try:
            head[:60].decode("utf-8")  # 60 bytes, so a character cut off at the end of the sample is rare
            return "ignored"
        except UnicodeDecodeError as exc:
            if exc.start >= 56:
                return "ignored"
    return "unknown"


SCANNERS = {
    "gguf": fmt_gguf.scan_gguf,
    "zip": fmt_pickle.scan_zip,
    "pickle": fmt_pickle.scan_pickle,
    "npy": fmt_pickle.scan_npy,
    "safetensors": fmt_other.scan_safetensors,
    "onnx": fmt_other.scan_onnx,
    "hdf5": fmt_other.scan_hdf5,
    "tf-pb": fmt_other.scan_tf_pb,
    "json": fmt_other.scan_json,
    "jinja": fmt_other.scan_jinja,
    "python": fmt_other.scan_python,
    "yaml": fmt_other.scan_yaml,
    "modelfile": lambda r, f, s, p, o: fmt_other.scan_text(r, f, s, p, o, "system"),
    "ollama-template": lambda r, f, s, p, o: fmt_other.scan_text(r, f, s, p, o, "template"),
    "ollama-system": lambda r, f, s, p, o: fmt_other.scan_text(r, f, s, p, o, "system"),
}


def _generic(rep: FileReport, f, size: int, opts: Options, expect_sha: str | None) -> None:
    fmt = rep.format
    if fmt not in ZIP_FORMATS and fmt not in TEXT_FORMATS:
        rep.declare("generic.polyglot")  # a file under 22 bytes cannot hold a ZIP directory: it passes
    if fmt not in ZIP_FORMATS and fmt not in TEXT_FORMATS and size >= 22:
        tail_len = min(size, 66_000)
        f.seek(size - tail_len)
        tail = f.read(tail_len)
        i = tail.rfind(b"PK\x05\x06")
        if i != -1 and i + 22 <= len(tail):
            cd_size = int.from_bytes(tail[i + 12 : i + 16], "little")
            cd_at = size - tail_len + i - cd_size
            if cd_size and cd_at >= 0:
                f.seek(cd_at)
                if f.read(4) == b"PK\x01\x02":
                    rep.add("generic.polyglot", "high", "File is also a ZIP archive",
                            "A ZIP directory sits at the end of the file, so archive tools and some loaders see "
                            "different content than the model loader does.", location=f"offset {cd_at:,}")
    if opts.deep:
        sigs = fmt in DEEP_SIG_FORMATS
        if sigs:
            rep.declare("generic.embedded_exec")
        h = hashlib.sha256()
        progress.phase("full-file pass", size)
        _, _, hits = stream_scan(f, 0, size, hasher=h, sigs=sigs, sig_limit=getattr(rep, "_sig_limit", None))
        progress.flush()
        rep.sha256 = h.hexdigest()
        for off, label in hits[:10]:
            rep.add("generic.embedded_exec", "high", f"{label} embedded in the file",
                    "A complete, validated header of this type sits inside the file. Model data does not "
                    "produce one by chance.", location=f"offset {off:,}")
    elif fmt in DEEP_SIG_FORMATS:
        rep.not_run("generic.embedded_exec", "a remote scan does not read the whole file; use --download for a full scan"
                    if opts.remote else "skipped by --no-deep")
    if expect_sha:
        rep.declare("generic.integrity")
        if not opts.deep:
            rep.not_run("generic.integrity", "skipped by --no-deep")
        elif rep.sha256 != expect_sha.lower():
            rep.add("generic.integrity", "high", "File does not match its expected hash",
                    f"Expected {expect_sha.lower()}, found {rep.sha256}. The file was changed or is corrupt.")


def _scan_document(rep, f, size, opts) -> None:
    """Strict mode: documentation is checked for instructions aimed at AI agents that read it."""
    rep.declare("docs.injection")
    f.seek(0)
    text = f.read(4 << 20).decode("utf-8", "replace")
    before = len(rep.findings)
    apply_text(rep, text, "document", "docs")
    rep.findings[:] = [x for x in rep.findings[:before]] + [x for x in rep.findings[before:] if x.check == "docs.injection"
                                                           or x.check == "content.obfuscation"]
    for c in list(rep.checks):
        if c.startswith("content.") and rep.checks[c].status == "pass":
            del rep.checks[c]


def scan_stream(rep: FileReport, f, size: int, name: str, path: str, opts: Options,
                expect_sha: str | None = None, hint: str | None = None) -> FileReport:
    """Runs every applicable check on an open, seekable file object."""
    t0 = time.monotonic()
    rep.size = size
    f.seek(0)
    head = f.read(64)
    rep.format = "ignored" if size == 0 and not hint else hint or detect(name, head, size)
    if rep.format == "ignored":
        is_text = b"\x00" not in head
        if not (opts.strict and is_text and size > 0):
            return rep
        rep.format = "document"
    try:
        if rep.format == "document":
            _scan_document(rep, f, size, opts)
        scanner = SCANNERS.get(rep.format)
        if scanner:
            scanner(rep, f, size, path, opts)
        if rep.format == "unknown":
            if head[:4] in (b"ggml", b"ggjt", b"ggla", b"lmgg", b"tjgg", b"ggmf", b"FUGG"):
                rep.info["note"] = "legacy GGML or big-endian GGUF file; convert it to current GGUF"
            rep.checks.clear()
        if opts.strict and rep.format in ("pickle", "torch-zip"):
            rep.add("policy.pickle", "medium", "Pickle-based format",
                    "Strict mode does not accept formats that can run code on load, even when this scan found "
                    "nothing in them, because a scanner can be evaded and a data-only format cannot.")
        _generic(rep, f, size, opts, expect_sha)
    except Exception as exc:  # a scanner bug or a hostile file must never stop the whole scan
        rep.error = f"analysis failed: {type(exc).__name__}: {safe(exc, 200)}"
    rep.seconds = time.monotonic() - t0
    return rep.finalize()


def scan_file(path: str, opts: Options, label: str = "", expect_sha: str | None = None, hint: str | None = None) -> FileReport:
    rep = FileReport(path=path, label=label)
    try:
        f, size = open_regular(path)
    except OSError as exc:
        rep.format = "unreadable"
        rep.error = f"cannot open: {exc.strerror or exc}"
        return rep.finalize()
    with f:
        return scan_stream(rep, f, size, os.path.basename(path), path, opts, expect_sha, hint)


def _inside(path: str, root: str) -> bool:
    try:
        return os.path.commonpath([path, root]) == root
    except ValueError:  # different drives on Windows
        return False


def _walk(root: str, skipped: list | None = None, contain: str | None = None):
    """Files below `root`. A symbolic link is followed only when its target stays inside `contain`
    (default: `root`), so a hostile model folder cannot point the scanner, its report or quarantine at
    files elsewhere on the machine, such as SSH keys or other users' data."""
    limit = os.path.realpath(contain or root)
    for base, dirs, files in os.walk(root):
        for d in sorted(dirs):
            if d in SKIP_DIRS and skipped is not None:
                skipped.append((os.path.join(base, d), "folder skipped (version-control or Python cache data)"))
        dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS)
        for name in sorted(files):
            p = os.path.join(base, name)
            if os.path.islink(p) and not _inside(os.path.realpath(p), limit):
                if skipped is not None:
                    skipped.append((p, "symbolic link to a file outside the scanned folder (not followed)"))
                continue
            yield p


def environment(opts: Options, jobs: int) -> dict:
    """Which code ran the scan, on what system, with which settings. Host and user names only with
    `identify`: reports get shared, and those names say who scanned what where."""
    from ..core import VERSION
    env = {"modelsentry": VERSION}
    if opts.identify:
        try:
            user = getpass.getuser()
        except Exception:
            user = "unknown"
        env.update({"host": socket.gethostname(), "user": user})
    return env | {
        "system": f"{platform.system()} {platform.release()} ({platform.machine()})",
        "python": platform.python_version(), "parallel jobs": jobs,
        "full-file pass": "on" if opts.deep else "off", "strict mode": "on" if opts.strict else "off",
        "template baseline": opts.base_label or "none",
    }


def _size(path: str) -> int:
    try:
        return os.stat(path).st_size
    except OSError:
        return 0


def _test_hook(path: str) -> None:
    """Test suite only: MODELSENTRY_TEST_HOOK=NAME:ACTION[,NAME:ACTION] makes the worker that analyses a file called
    NAME hang, allocate memory or die, so the containment of real parser failures can be tested."""
    for spec in os.environ.get("MODELSENTRY_TEST_HOOK", "").split(","):
        name, _, action = spec.partition(":")
        if not spec or os.path.basename(path) != name:
            continue
        if action == "hang":
            time.sleep(3600)
        elif action == "slow":
            time.sleep(1.5)
        elif action == "alloc":
            bytearray(8 << 30)
        elif action == "crash":
            time.sleep(0.5)  # let the other workers get going, so the crash hits files in progress
            os._exit(70)


def _scan_target(slot: int, t: dict, opts: Options, emit) -> FileReport:
    from .. import core
    from . import cache
    core.THREADS = max(1, opts.threads or 1)
    tok = progress.activate(progress.FileProgress(emit, slot))
    try:
        _test_hook(t["path"])
        key = cache.key(t, opts) if opts.cache else None
        rep = cache.load(key, t) if key else None
        if rep is not None:
            progress.advance(rep.size)
            return rep
        rep = scan_file(t["path"], opts, t.get("label", ""), t.get("sha"), t.get("hint"))
        if key and cache.key(t, opts) == key:  # unchanged while it was being scanned
            cache.store(key, rep)
        return rep
    finally:
        progress.deactivate(tok)


_QUEUE = None


def _limit_memory(max_memory: int) -> bool:
    """Caps the heap of this process. RLIMIT_DATA, unlike RLIMIT_AS, leaves read-only file mappings
    alone, so memory-mapped multi-gigabyte models still open. Returns False where it is unsupported."""
    if max_memory <= 0:
        return False
    try:
        import resource
    except ImportError:  # Windows
        return False
    try:
        _, hard = resource.getrlimit(resource.RLIMIT_DATA)
        cap = max_memory if hard == resource.RLIM_INFINITY else min(max_memory, hard)
        resource.setrlimit(resource.RLIMIT_DATA, (cap, hard))
        return True
    except (ValueError, OSError):
        return False


def _init_worker(q, max_memory: int = 0) -> None:
    global _QUEUE
    _QUEUE = q
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # the main process handles Ctrl+C
    _limit_memory(max_memory)


def _worker(slot: int, t: dict, opts: Options) -> FileReport:
    _QUEUE.put(("start", slot, os.getpid()))
    return _scan_target(slot, t, opts, lambda s, f, n: _QUEUE.put(("upd", s, f, n)))


def _drain(q, sink, running: dict | None = None) -> None:
    while True:
        try:
            msg = q.get_nowait()
        except Exception:
            return
        if msg[0] == "start":
            if running is not None:
                running[msg[1]] = (msg[2], time.monotonic())
            sink.start(msg[1])
        else:
            sink.update(msg[1], msg[2], msg[3])


def _failed(t: dict, exc: BaseException) -> FileReport:
    rep = FileReport(path=t["path"], label=t.get("label", ""), format="unreadable")
    rep.error = f"the scanner process stopped while analysing this file ({type(exc).__name__})"
    return rep.finalize()


def budget(t: dict, opts: Options) -> float:
    """Wall-clock seconds one file may take: the base timeout plus 1 s per 64 MiB."""
    return opts.file_timeout + _size(t["path"]) / (64 << 20)


def _timed_out(t: dict, seconds: float) -> FileReport:
    rep = FileReport(path=t["path"], label=t.get("label", ""), format="unreadable", size=_size(t["path"]))
    rep.error = (f"analysis stopped after {seconds:.0f} s (time limit). A file that keeps a parser busy this long "
                 "is malformed or built to exhaust scanners; do not load it until it scans completely.")
    rep.info["limit"] = "timeout"
    return rep.finalize()


def _kill(pid: int) -> None:
    try:
        os.kill(pid, getattr(signal, "SIGKILL", signal.SIGTERM))
    except OSError:
        pass


MAX_ATTEMPTS = 2  # a file that was being analysed when its worker died twice is reported, not retried


def _parallel(items: list, opts: Options, jobs: int, sink) -> list:
    """Analyses `items` in worker processes. With `opts.isolate`, a worker that exceeds a file's time
    budget is killed and that file reported as ERROR. When a worker dies, the pool is rebuilt; if more
    than one file was in progress, those files are re-run one at a time, so only the file that kills
    its worker is charged and reported, never a file that happened to be scanned beside it."""
    ctx = multiprocessing.get_context("spawn")  # the same behaviour on Linux, macOS and Windows
    results: list = [None] * len(items)
    attempts = [0] * len(items)
    mem = opts.max_memory if opts.isolate else 0
    suspects: list = []  # files that were in progress when a worker died, not yet cleared
    while True:
        todo = [i for i in range(len(items)) if results[i] is None]
        if not todo:
            return results
        solo = bool(suspects)
        batch = suspects[:1] if solo else todo
        q = ctx.Queue()
        ex = ProcessPoolExecutor(max_workers=1 if solo else max(1, min(jobs, len(batch))), mp_context=ctx,
                                 initializer=_init_worker, initargs=(q, mem))
        running: dict = {}
        killed = False
        broken: list = []
        try:
            futures = {ex.submit(_worker, i, items[i], opts): i for i in batch}
            pending = set(futures)
            while pending:
                done, pending = wait(pending, timeout=0.1, return_when=FIRST_COMPLETED)
                _drain(q, sink, running)
                for fu in done:
                    i = futures[fu]
                    if results[i] is not None:  # already reported as timed out
                        continue
                    try:
                        rep = fu.result()
                    except BrokenProcessPool:
                        broken.append(i)
                        continue
                    except Exception as exc:  # a worker that dies must not turn into a missing file
                        rep = _failed(items[i], exc)
                    running.pop(i, None)
                    results[i] = rep
                    sink.finish(i, None if rep.format == "ignored" else rep.verdict)
                if opts.isolate:
                    now = time.monotonic()
                    for i, (pid, t0) in list(running.items()):
                        limit = budget(items[i], opts)
                        if results[i] is None and now - t0 > limit:
                            _kill(pid)
                            killed = True
                            running.pop(i)
                            results[i] = _timed_out(items[i], limit)
                            sink.finish(i, results[i].verdict)
            _drain(q, sink, running)
        except BaseException:
            for p in list(getattr(ex, "_processes", {}).values()):
                p.terminate()
            ex.shutdown(wait=False, cancel_futures=True)
            raise
        ex.shutdown(wait=True)
        if broken and not killed:
            # A timeout kill breaks the pool too; then nobody else is at fault and nothing is charged.
            if solo:
                culprits = batch
            else:
                culprits = sorted(i for i in broken if i in running) or sorted(broken)
                if len(culprits) > 1:  # cannot tell which file killed the worker: isolate them
                    suspects.extend(i for i in culprits if i not in suspects)
                    culprits = []
            for i in culprits:
                attempts[i] += 1
                if attempts[i] >= MAX_ATTEMPTS:
                    results[i] = _failed(items[i], BrokenProcessPool())
                    sink.finish(i, results[i].verdict)
        suspects[:] = [i for i in suspects if results[i] is None]


def _run(targets: list, opts: Options, shown: list, jobs: int = 1, sink=None, skipped=()) -> Scan:
    scan = Scan(started=datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
                deep=opts.deep, strict=opts.strict, targets=shown)
    scan.environment = environment(opts, jobs)
    scan.ignored.extend(skipped)
    sink = sink or progress.NullSink()
    t0 = time.monotonic()
    items, seen = [], set()
    for t in targets:
        real = os.path.realpath(t["path"])
        if real not in seen:
            seen.add(real)
            items.append(t)
    sink.begin([(t.get("label") or t["path"], _size(t["path"])) for t in items])
    if not opts.threads:  # cores left over once each parallel job has one, at most 8 per file
        par = min(jobs, len(items)) if (jobs > 1 and len(items) > 1) else 1
        opts = replace(opts, threads=max(1, min(8, (os.cpu_count() or 1) // par)))
    scan.environment["threads per file"] = opts.threads
    try:
        if (jobs > 1 and len(items) > 1) or (opts.isolate and items):
            results = _parallel(items, opts, min(jobs, len(items)), sink)
        else:
            results = []
            for i, t in enumerate(items):
                sink.start(i)
                rep = _scan_target(i, t, opts, sink.update)
                results.append(rep)
                sink.finish(i, None if rep.format == "ignored" else rep.verdict)
    finally:
        sink.end()
    for t, rep in zip(items, results):
        if rep.format == "ignored":
            scan.ignored.append((t["path"], "empty file" if rep.size == 0 else
                                 "not a model artifact (documentation, image or plain text)"))
        else:
            scan.files.append(rep)
    scan.seconds = time.monotonic() - t0
    if opts.cache:
        reused = sum(1 for r in scan.files if r.info.get("cached result"))
        scan.environment["result cache"] = f"on; {reused} of {len(scan.files)} file(s) unchanged since an earlier scan"
    return scan


def scan_paths(paths: list, opts: Options, expect_sha: str | None = None, jobs: int = 1, sink=None) -> Scan:
    targets, skipped = [], []
    for p in paths:
        if os.path.isdir(p):
            targets += [{"path": x} for x in _walk(p, skipped)]
        else:
            targets.append({"path": p, "sha": expect_sha})
    return _run(targets, opts, list(paths), jobs, sink, skipped)


# ---------------------------------------------------------------- installed models

def _home(*parts: str) -> str:
    return os.path.join(os.path.expanduser("~"), *parts)


def ollama_roots() -> list:
    roots = [os.environ.get("OLLAMA_MODELS", ""), _home(".ollama", "models"),
             "/usr/share/ollama/.ollama/models", "/var/lib/ollama/.ollama/models"]
    return [r for r in dict.fromkeys(roots) if r and os.path.isdir(os.path.join(r, "manifests"))]


def app_roots() -> list:
    """Default model folders of common local runtimes that exist on this machine."""
    hf = os.environ.get("HF_HUB_CACHE") or os.path.join(os.environ.get("HF_HOME") or _home(".cache", "huggingface"), "hub")
    local = os.environ.get("LOCALAPPDATA", "")
    cands = [
        ("Hugging Face cache", hf),
        ("LM Studio", _home(".lmstudio", "models")), ("LM Studio", _home(".cache", "lm-studio", "models")),
        ("GPT4All", _home(".local", "share", "nomic.ai", "GPT4All")),
        ("GPT4All", _home("Library", "Application Support", "nomic.ai", "GPT4All")),
        ("GPT4All", os.path.join(local, "nomic.ai", "GPT4All") if local else ""),
        ("Jan", _home("jan", "models")),
        ("llama.cpp cache", _home(".cache", "llama.cpp")), ("llama.cpp cache", _home("Library", "Caches", "llama.cpp")),
    ]
    return [(a, p) for a, p in dict.fromkeys(cands) if p and os.path.isdir(p)]


_KINDS = {"model": None, "adapter": None, "projector": None, "template": "ollama-template",
          "system": "ollama-system", "messages": "ollama-system"}


def ollama_targets(root: str, unique: bool = True) -> list:
    """One target per blob that an Ollama manifest refers to, with the digest it must have. With
    unique=False, a blob that several models share is listed once for each of them."""
    out, seen = [], {}
    mdir = os.path.join(root, "manifests")
    for mpath in _walk(mdir):
        try:
            if os.path.getsize(mpath) > 1 << 20:
                continue
            with open(mpath, "rb") as fh:
                man = json.loads(fh.read().decode("utf-8"))
            layers = man.get("layers") or []
        except (OSError, ValueError, AttributeError):
            continue
        parts = os.path.relpath(mpath, mdir).split(os.sep)
        model = "/".join(parts[-3:-1] if parts[-3:-2] != ["library"] else parts[-2:-1]) + ":" + parts[-1]
        for layer in layers if isinstance(layers, list) else []:
            if not isinstance(layer, dict):
                continue
            kind = str(layer.get("mediaType", "")).rsplit(".", 1)[-1]
            m = re.fullmatch(r"sha256:([0-9a-f]{64})", str(layer.get("digest", "")))
            if kind not in _KINDS or not m:
                continue
            blob = os.path.join(root, "blobs", "sha256-" + m.group(1))
            if unique and blob in seen:
                continue
            seen[blob] = True
            out.append({"path": blob, "label": f"Ollama {model} ({kind})", "sha": m.group(1), "hint": _KINDS[kind]})
    return out


def ollama_models(roots: list | None = None) -> dict:
    """Ollama model names ("name:tag", or "user/name:tag" outside the library) to their weights file."""
    out = {}
    for root in ollama_roots() if roots is None else roots:
        for t in ollama_targets(root, unique=False):
            m = re.fullmatch(r"Ollama (.+) \(model\)", t["label"])
            if m and m.group(1) not in out and os.path.isfile(t["path"]):
                out[m.group(1)] = t["path"]
    return out


def hf_cache_targets(root: str, skipped: list | None = None) -> list:
    """Files of a Hugging Face cache, named after the repository they belong to. Files reached through
    a snapshot come first; anything else (blobs no snapshot refers to) is still scanned afterwards."""
    out = []
    for entry in sorted(os.listdir(root)):
        snaps = os.path.join(root, entry, "snapshots")
        if not os.path.isdir(snaps):
            continue
        m = re.match(r"(models|datasets|spaces)--(.+)\Z", entry)
        name = m.group(2).replace("--", "/") if m else entry
        for p in _walk(snaps, skipped, contain=root):
            rel = os.path.relpath(p, snaps).split(os.sep, 1)
            out.append({"path": p, "label": f"Hugging Face {name}: {rel[-1]}"})
    for p in _walk(root, skipped):
        out.append({"path": p, "label": "Hugging Face cache, file outside any snapshot: " + os.path.relpath(p, root)})
    return out


def scan_installed(opts: Options, jobs: int = 1, sink=None) -> Scan:
    targets, shown, skipped = [], [], []
    for root in ollama_roots():
        shown.append(f"Ollama: {root}")
        targets += ollama_targets(root)
    for app, root in app_roots():
        shown.append(f"{app}: {root}")
        if app == "Hugging Face cache":
            targets += hf_cache_targets(root, skipped)
        else:
            targets += [{"path": p, "label": f"{app}: {os.path.relpath(p, root)}"} for p in _walk(root, skipped)]
    return _run(targets, opts, shown, jobs, sink, skipped)
