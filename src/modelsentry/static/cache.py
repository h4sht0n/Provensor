"""Result cache: a file that has not changed since an earlier scan, by the same code with the same
options, gets that scan's result back instead of being read again.

"Not changed" means the same device, inode, size, modification time and status-change time (ctime).
Writing to a file, or setting its modification time back, updates its ctime, and only the system
clock sets ctime, so a file cannot be altered while keeping its cache entry. The key also holds the
exact code version and a hash of the scanner's source files and every option that affects results, so an update of the
scanner or different options start fresh.

Entries are JSON files under ~/.cache/modelsentry/scan-results (MODELSENTRY_CACHE_DIR overrides),
readable only by their owner. A result that ended in an analysis error is not stored."""

from __future__ import annotations

import hashlib
import json
import os
import time

from ..core import Check, FileReport, Finding

MAX_ENTRIES = 5000
# A file changed less than this many seconds ago is not cached: status-change times have a coarse
# clock on some systems, so two writes close together could leave the same ctime.
SETTLE = 2.0
SCHEMA = 1


def cache_dir() -> str:
    base = os.environ.get("MODELSENTRY_CACHE_DIR") or os.path.join(
        os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache"), "modelsentry")
    return os.path.join(base, "scan-results")


_CODE = None


def code_hash() -> str:
    """A hash of the scanner's own source files, so a changed install never reuses old results, even
    when its version string stayed the same."""
    global _CODE
    if _CODE is None:
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        h = hashlib.sha256()
        for base, dirs, files in os.walk(root):
            dirs[:] = sorted(d for d in dirs if d != "__pycache__")
            for name in sorted(files):
                if name.endswith((".py", ".json", ".sh")):
                    p = os.path.join(base, name)
                    h.update(os.path.relpath(p, root).encode() + b"\0")
                    with open(p, "rb") as fh:
                        h.update(fh.read())
        _CODE = h.hexdigest()
    return _CODE


def key(t: dict, opts) -> str | None:
    """The cache key for a scan target, or None when it cannot be cached (not a regular local file)."""
    from ..core import VERSION
    if opts.remote:
        return None
    try:
        st = os.stat(t["path"])
    except OSError:
        return None
    import stat as _stat
    if not _stat.S_ISREG(st.st_mode) or time.time() - st.st_ctime < SETTLE:
        return None
    ident = {
        "schema": SCHEMA, "version": VERSION, "code": code_hash(), "path": os.path.realpath(t["path"]), "dev": st.st_dev,
        "ino": st.st_ino, "size": st.st_size, "mtime": st.st_mtime_ns, "ctime": st.st_ctime_ns,
        "label": t.get("label", ""), "sha": (t.get("sha") or "").lower(), "hint": t.get("hint") or "",
        "deep": opts.deep, "strict": opts.strict, "base_label": opts.base_label, "base_error": opts.base_error,
        "base_templates": hashlib.sha256(json.dumps(opts.base_templates, sort_keys=True, default=str)
                                         .encode()).hexdigest() if opts.base_templates else "",
    }
    return hashlib.sha256(json.dumps(ident, sort_keys=True).encode()).hexdigest()


def load(k: str, t: dict) -> FileReport | None:
    path = os.path.join(cache_dir(), k + ".json")
    try:
        with open(path, encoding="utf-8") as fh:
            d = json.load(fh)
        rep = FileReport(path=t["path"], label=t.get("label", ""), format=d["format"], size=d["size"],
                         sha256=d["sha256"], info=dict(d["info"]), sanitizer=d.get("sanitizer", ""),
                         seconds=d["seconds"])
        rep.checks = {c["id"]: Check(**c) for c in d["checks"]}
        rep.findings = [Finding(**f) for f in d["findings"]]
    except (OSError, ValueError, KeyError, TypeError):
        return None
    rep.info["cached result"] = f"reused from a scan on {d.get('scanned', '?')}; the file has not changed since"
    os.utime(path)  # recently used entries survive pruning
    return rep.finalize()


def store(k: str, rep: FileReport) -> None:
    if rep.error or rep.format in ("unreadable", "ignored"):
        return
    d = {"format": rep.format, "size": rep.size, "sha256": rep.sha256, "info": rep.info, "sanitizer": rep.sanitizer,
         "seconds": rep.seconds, "checks": [vars(c) for c in rep.checks.values()],
         "findings": [vars(f) for f in rep.findings],
         "scanned": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime())}
    folder = cache_dir()
    try:
        os.makedirs(folder, mode=0o700, exist_ok=True)
        tmp = os.path.join(folder, f".{k}.{os.getpid()}.tmp")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(d, fh, default=str)
        os.replace(tmp, os.path.join(folder, k + ".json"))
        _prune(folder)
    except (OSError, TypeError, ValueError):
        pass  # a cache that cannot be written only costs time


def _prune(folder: str) -> None:
    names = [n for n in os.listdir(folder) if n.endswith(".json")]
    if len(names) <= MAX_ENTRIES:
        return
    by_age = sorted(names, key=lambda n: os.path.getmtime(os.path.join(folder, n)))
    for n in by_age[: len(names) - MAX_ENTRIES]:
        try:
            os.remove(os.path.join(folder, n))
        except OSError:
            pass


def clear() -> int:
    """Deletes every cached result. Returns how many were deleted."""
    folder, n = cache_dir(), 0
    try:
        names = os.listdir(folder)
    except OSError:
        return 0
    for name in names:
        if name.endswith(".json") or name.endswith(".tmp"):
            try:
                os.remove(os.path.join(folder, name))
                n += 1
            except OSError:
                pass
    return n
