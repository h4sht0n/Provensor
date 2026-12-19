"""Scanning a Hugging Face model repository before it is downloaded.

Files are read through HTTP range requests, so the same checks that run on local files run on
the remote ones while only the parts that matter are fetched (headers, templates, pickle code,
the end of the file). With a download folder, files are fetched into a staging area, scanned in
full and released only when the result is acceptable.
"""

from __future__ import annotations

import datetime
import fnmatch
import hashlib
import json
import os
import re
import shutil
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import replace

from . import progress
from .core import VERDICT_RANK, FileReport, fmt_size, safe
from .static.engine import MMAP_FORMATS, Options, Scan, detect, environment, scan_file, scan_stream
from .static.templates import normalize_template

HF_BASE = "https://huggingface.co"
REPO_RE = re.compile(r"[A-Za-z0-9][\w.-]{0,95}/[A-Za-z0-9][\w.-]{0,95}\Z")
BLOCK = 1 << 20
TEMPLATE_FILES = ("chat_template.jinja", "chat_template.json", "tokenizer_config.json")
ACCEPT = {"pass": 0, "incomplete": 2, "review": 4}


class HubError(Exception):
    pass


class _Redirects(urllib.request.HTTPRedirectHandler):
    """Follows redirects to the file CDN, but never downgrades to plain HTTP and never forwards the
    access token to another host."""

    def __init__(self, base: str):
        self.base = urllib.parse.urlparse(base)

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new is None:
            return None
        u = urllib.parse.urlparse(newurl)
        if u.scheme != "https" and not (self.base.scheme == "http" and u.netloc == self.base.netloc):
            raise HubError("refusing a redirect to an unencrypted address")
        if u.netloc != self.base.netloc:
            for h in ("Authorization", "authorization"):
                new.headers.pop(h, None)
                new.unredirected_hdrs.pop(h, None)
        return new


class Hub:
    def __init__(self, base: str = HF_BASE, token: str | None = None, timeout: int = 30):
        self.base = base.rstrip("/")
        self.timeout = timeout
        self.headers = {"User-Agent": "modelsentry"}
        if token:
            self.headers["Authorization"] = f"Bearer {token}"
        self.opener = urllib.request.build_opener(_Redirects(self.base))
        self.requests = 0

    def _open(self, url: str, extra: dict | None = None):
        self.requests += 1
        req = urllib.request.Request(url, headers={**self.headers, **(extra or {})})
        try:
            return self.opener.open(req, timeout=self.timeout)
        except urllib.error.HTTPError as exc:
            if exc.code in (401, 403):
                raise HubError(f"HTTP {exc.code}: the repository is private or gated (pass --token-env)") from None
            raise HubError(f"HTTP {exc.code} from the hub") from None
        except (urllib.error.URLError, OSError) as exc:
            raise HubError(f"cannot reach the hub: {safe(getattr(exc, 'reason', exc), 120)}") from None

    def info(self, repo: str, rev: str) -> dict:
        url = f"{self.base}/api/models/{repo}/revision/{urllib.parse.quote(rev, safe='')}?blobs=true"
        with self._open(url, {"Accept": "application/json"}) as resp:
            raw = resp.read((32 << 20) + 1)
        if len(raw) > 32 << 20:
            raise HubError("the repository listing is larger than 32 MiB")
        try:
            data = json.loads(raw.decode("utf-8"))
        except ValueError:
            raise HubError("the hub returned an unreadable listing") from None
        if not isinstance(data, dict) or not re.fullmatch(r"[0-9a-f]{40}", str(data.get("sha", ""))):
            raise HubError("the hub listing has no commit id")
        return data

    def file_url(self, repo: str, commit: str, path: str) -> str:
        return f"{self.base}/{repo}/resolve/{commit}/{urllib.parse.quote(path, safe='/')}"

    def read_range(self, url: str, start: int, length: int) -> bytes:
        if length <= 0:
            return b""
        try:
            resp = self._open(url, {"Range": f"bytes={start}-{start + length - 1}"})
        except HubError as exc:
            if "HTTP 416" in str(exc):
                return b""
            raise
        with resp:
            status = getattr(resp, "status", 200)
            if status == 200 and start != 0:
                raise HubError("the server ignored the range request")
            if status not in (200, 206):
                raise HubError(f"unexpected HTTP {status}")
            return resp.read(length)  # never more than was asked for, whatever the server sends

    def size(self, url: str) -> int:
        with self._open(url, {"Range": "bytes=0-0"}) as resp:
            cr = resp.headers.get("Content-Range", "")
            if "/" in cr and cr.rsplit("/", 1)[1].isdigit():
                return int(cr.rsplit("/", 1)[1])
            cl = resp.headers.get("Content-Length", "")
            if getattr(resp, "status", 200) == 200 and cl.isdigit():
                return int(cl)
        raise HubError("the server did not report the file size")

    def download(self, url: str, dest: str, expect_size: int | None, limit: int) -> tuple:
        """Streams a file to disk. Returns (bytes written, sha256)."""
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        h = hashlib.sha256()
        n = 0
        cap = expect_size if expect_size is not None else limit
        progress.phase("downloading", expect_size or limit, remaining_after=1)
        with self._open(url) as resp, open(dest, "wb") as out:
            while True:
                b = resp.read(min(8 << 20, cap - n + 1))
                if not b:
                    break
                n += len(b)
                if n > cap:
                    raise HubError("the server sent more data than the hub listing declares")
                h.update(b)
                out.write(b)
                progress.advance(len(b))
        return n, h.hexdigest()


class RangeFile:
    """A read-only, seekable file whose bytes are fetched on demand in 1 MiB blocks."""

    def __init__(self, hub: Hub, url: str, size: int, budget: int):
        self.hub, self.url, self.size, self.budget = hub, url, size, budget
        self.pos = 0
        self.fetched = 0
        self.blocks: dict = {}

    def _block(self, i: int) -> bytes:
        b = self.blocks.get(i)
        if b is None:
            want = min(BLOCK, self.size - i * BLOCK)
            if self.fetched + want > self.budget:
                raise HubError(f"analysing this file needs more than {fmt_size(self.budget)} of it; "
                               "use --download for a full scan")
            b = self.hub.read_range(self.url, i * BLOCK, want)
            if len(b) != want:
                raise HubError("the server returned a short range")
            self.fetched += want
            if len(self.blocks) >= 48:
                self.blocks.pop(next(iter(self.blocks)))
            self.blocks[i] = b
        return b

    def read(self, n: int = -1) -> bytes:
        if n is None or n < 0:
            n = self.size - self.pos
        n = max(0, min(n, self.size - self.pos))
        out = []
        while n > 0:
            i, off = divmod(self.pos, BLOCK)
            piece = self._block(i)[off : off + n]
            out.append(piece)
            self.pos += len(piece)
            n -= len(piece)
        return b"".join(out)

    def readline(self, limit: int = 65536) -> bytes:
        start = self.pos
        data = self.read(limit)
        i = data.find(b"\n")
        if i != -1:
            data = data[: i + 1]
        self.pos = start + len(data)
        return data

    def seek(self, off: int, whence: int = 0) -> int:
        self.pos = max(0, off if whence == 0 else self.pos + off if whence == 1 else self.size + off)
        return self.pos

    def tell(self) -> int:
        return self.pos

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def close(self) -> None:
        self.blocks.clear()


def _safe_relpath(path: str) -> bool:
    parts = path.split("/")
    return bool(path) and not path.startswith("/") and "\\" not in path and ":" not in parts[0] and all(
        p not in ("", ".", "..") and all(ord(c) >= 32 for c in p) for p in parts)


def _templates_from(name: str, text: str) -> list:
    if name.endswith(".jinja"):
        return [text] if text.strip() else []
    try:
        cfg = json.loads(text)
    except ValueError:
        return []
    t = cfg.get("chat_template") if isinstance(cfg, dict) else None
    if isinstance(t, str):
        return [t]
    if isinstance(t, dict):
        t = [{"template": v} for v in t.values()]
    return [i["template"] for i in t or [] if isinstance(i, dict) and isinstance(i.get("template"), str)]


def load_base_local(path: str) -> list:
    with open(path, "rb") as fh:
        text = fh.read(17 << 20).decode("utf-8")
    name = os.path.basename(path).lower()
    return [normalize_template(t) for t in _templates_from(name if name.endswith(".json") else "x.jinja", text)]


def load_base_remote(hub: Hub, repo: str, rev: str = "main") -> tuple:
    """The chat templates published by a repository, and the commit they were read from."""
    if not REPO_RE.match(repo):
        raise HubError(f"not a repository id: {safe(repo, 80)}")
    info = hub.info(repo, rev)
    names = {s.get("rfilename"): s.get("size") for s in info.get("siblings") or [] if isinstance(s, dict)}
    for name in TEMPLATE_FILES:
        if name in names:
            url = hub.file_url(repo, info["sha"], name)
            size = names[name] if isinstance(names[name], int) else hub.size(url)
            if size > 32 << 20:
                continue
            found = _templates_from(name, RangeFile(hub, url, size, 64 << 20).read().decode("utf-8", "replace"))
            if found:
                return [normalize_template(t) for t in found], info["sha"]
    return [], info["sha"]


def _age_days(stamp) -> int | None:
    try:
        t = datetime.datetime.fromisoformat(str(stamp).replace("Z", "+00:00"))
        return (datetime.datetime.now(datetime.timezone.utc) - t).days
    except ValueError:
        return None


def scan_remote(repo: str, rev: str, opts: Options, hub: Hub, patterns=(), download: str | None = None,
                accept: str = "pass", base: str | None = None, budget: int = 128 << 20,
                max_download: int = 100 << 30, keep_rejected: bool = False, sink=None,
                policy: dict | None = None) -> Scan:
    if not REPO_RE.match(repo):
        raise HubError(f"not a repository id (expected owner/name): {safe(repo, 80)}")
    t0 = time.monotonic()
    info = hub.info(repo, rev)
    commit = info["sha"]
    card = info.get("cardData") if isinstance(info.get("cardData"), dict) else {}
    declared = card.get("base_model")
    declared = declared[0] if isinstance(declared, list) and declared else declared
    age = _age_days(info.get("createdAt"))
    meta = {"repository": repo, "commit": commit, "author": safe(info.get("author", ""), 80),
            "created": safe(info.get("createdAt", ""), 40) + (f" ({age} days ago)" if age is not None else ""),
            "downloads": info.get("downloads"), "likes": info.get("likes"),
            "gated": info.get("gated"), "declared base model": safe(declared or "", 120)}
    if age is not None and age < 30:
        meta["note"] = "The repository is less than 30 days old. Most malicious uploads are found and removed within weeks."

    # The original model's template turns pattern matching into an exact comparison.
    if opts.base_templates is None:
        chosen, trusted = (base, True) if base else (declared, False)
        if isinstance(chosen, str) and REPO_RE.match(chosen) and chosen != repo:
            try:
                tpls, bsha = load_base_remote(hub, chosen)
                label = f"{chosen}@{bsha[:12]}" + ("" if trusted else " (named by the repository itself, so a match shows consistency, not trust)")
                opts = replace(opts, base_templates=tpls, base_label=label)
                meta["template compared with"] = label
            except HubError as exc:
                meta["template comparison"] = f"failed: {exc}"
                # A comparison that was due but could not run is a gap, not a pass.
                opts = replace(opts, base_error=f"{safe(chosen, 120)}: {safe(exc, 200)}")

    target = f"hf://{repo}@{commit}"
    scan = Scan(started=datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
                deep=bool(download), strict=opts.strict, targets=[target], meta=meta)
    scan.environment = environment(opts, 1)
    sink = sink or progress.NullSink()
    staging = None
    if download:
        os.makedirs(download, exist_ok=True)
        staging = tempfile.mkdtemp(prefix=".modelsentry-staging-", dir=download)
    local_opts = replace(opts, remote=False, deep=True)
    remote_opts = replace(opts, remote=True, deep=False)
    kept = []
    ok = False
    items = []
    for s in info.get("siblings") or []:
        if not isinstance(s, dict) or not isinstance(s.get("rfilename"), str):
            continue
        path = s["rfilename"]
        shown = f"{target[:len('hf://') + len(repo) + 13]}/{safe(path, 200)}"
        if patterns and not any(fnmatch.fnmatch(path, p) for p in patterns):
            scan.ignored.append((shown, "not selected by --file"))
            continue
        items.append((s, path, shown))
    sink.begin([(f"{repo}: {safe(path, 200)}", s.get("size") if isinstance(s.get("size"), int) else 0)
                for s, path, _ in items])
    try:
        for slot, (s, path, shown) in enumerate(items):
            sink.start(slot)
            tok = progress.activate(progress.FileProgress(sink.update, slot))
            try:
                rep = _remote_file(hub, repo, commit, s, path, shown, staging, local_opts, remote_opts, budget, max_download)
            finally:
                progress.deactivate(tok)
            sink.finish(slot, None if rep.format == "ignored" else rep.verdict)
            if rep.format == "ignored":
                scan.ignored.append((shown, "not a model artifact (documentation, image or plain text)"))
                if staging:
                    kept.append((os.path.join(staging, *path.split("/")), path))
            else:
                scan.files.append(rep)
                if staging and getattr(rep, "_local", None):
                    kept.append((rep._local, rep._rel))
        if staging:
            ok = bool(scan.files) and VERDICT_RANK[scan.verdict] <= ACCEPT[accept]
            broken = []
            if ok and policy:
                from .policy import evaluate
                broken = evaluate(scan, policy)["violations"]
                ok = not broken
            if ok:
                for local, rel in kept:
                    dest = os.path.join(download, *rel.split("/"))
                    os.makedirs(os.path.dirname(dest), exist_ok=True)
                    os.replace(local, dest)
                for r in scan.files:
                    r.info.pop("staged copy", None)
                meta["download"] = f"released to {download}"
            elif broken:
                meta["download"] = (f"NOT released: {len(broken)} violation(s) of the policy {policy['name']}. "
                                    "Nothing was placed in the download folder.")
            else:
                meta["download"] = (f"NOT released: the verdict {scan.verdict} is worse than --accept {accept}. "
                                    "Nothing was placed in the download folder.")
    finally:
        sink.end()
        if staging and (ok or not keep_rejected):
            shutil.rmtree(staging, ignore_errors=True)
            staging = None
    scan.staging = staging
    scan.seconds = time.monotonic() - t0
    meta["requests"] = hub.requests
    return scan


def _remote_file(hub, repo, commit, s, path, shown, staging, local_opts, remote_opts, budget, max_download) -> FileReport:
    size = s.get("size") if isinstance(s.get("size"), int) else None
    lfs = s.get("lfs") if isinstance(s.get("lfs"), dict) else {}
    sha = lfs.get("sha256") if re.fullmatch(r"[0-9a-f]{64}", str(lfs.get("sha256", ""))) else None
    rep = FileReport(path=shown)
    if not _safe_relpath(path):
        rep.format, rep.error = "unreadable", "the file name is not a safe relative path"
        return rep.finalize()
    url = hub.file_url(repo, commit, path)
    try:
        if size is None:
            size = hub.size(url)
        if staging:
            if size > max_download:
                raise HubError(f"file is larger than the download limit of {fmt_size(max_download)}")
            local = os.path.join(staging, *path.split("/"))
            n, got = hub.download(url, local, size, max_download)
            rep = scan_file(local, local_opts, expect_sha=sha)
            rep.declare("remote.download")
            if n != size:
                rep.add("remote.download", "high", "Downloaded size differs from the hub listing",
                        f"The listing says {size:,} bytes, {n:,} arrived.")
                rep.finalize()
            rep.info["staged copy"] = local
            rep._local, rep._rel = local, path
        else:
            rf = RangeFile(hub, url, size, budget)
            fmt = detect(os.path.basename(path), rf.read(64), size)
            if fmt in MMAP_FORMATS:
                if size > min(budget * 4, 1 << 30):
                    raise HubError(f"{fmt} files need a full read; this one is {fmt_size(size)}. Use --download.")
                with tempfile.TemporaryDirectory(prefix="modelsentry-") as tmp:
                    local = os.path.join(tmp, "file" + os.path.splitext(path)[1])
                    hub.download(url, local, size, size)
                    rep = scan_file(local, remote_opts)
            else:
                rep = scan_stream(rep, rf, size, os.path.basename(path), "", remote_opts)
            rep.info["fetched for analysis"] = (f"{fmt_size(size if fmt in MMAP_FORMATS else rf.fetched)} "
                                                f"of {fmt_size(size)}")
        rep.path, rep.sanitizer = shown, ""
        if sha:
            rep.info["SHA-256 published by the hub"] = sha
    except HubError as exc:
        rep.path = shown
        rep.format = rep.format if rep.format != "unknown" else "unreadable"
        rep.error = str(exc)
        rep.finalize()
    return rep
