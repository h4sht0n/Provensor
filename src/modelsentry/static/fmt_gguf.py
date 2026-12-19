"""GGUF container checks: header, metadata, tensor table, padding, trailing data and chat templates."""

from __future__ import annotations

import re
import struct
from dataclasses import dataclass

from ..core import entropy, fmt_size, safe, stream_scan
from .templates import TEMPLATE_CHECKS, analyze_template, compare_baseline
from .textrules import CONTENT_CHECKS, apply_text

# ggml tensor type -> (elements per block, bytes per block), from ggml.h / ggml-common.h in llama.cpp.
BLOCKS = {
    0: (1, 4), 1: (1, 2), 2: (32, 18), 3: (32, 20), 6: (32, 22), 7: (32, 24), 8: (32, 34), 9: (32, 36),
    10: (256, 84), 11: (256, 110), 12: (256, 144), 13: (256, 176), 14: (256, 210), 15: (256, 292),
    16: (256, 66), 17: (256, 74), 18: (256, 98), 19: (256, 50), 20: (32, 18), 21: (256, 110), 22: (256, 82),
    23: (256, 136), 24: (1, 1), 25: (1, 2), 26: (1, 4), 27: (1, 8), 28: (1, 8), 29: (256, 56), 30: (1, 2),
    34: (256, 54), 35: (256, 66), 39: (32, 17), 40: (64, 36), 41: (128, 18), 42: (64, 18), 43: (1, 1),
}
SCALARS = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<B", 10: "<Q", 11: "<q", 12: "<d"}
MAX_KV, MAX_TENSORS, MAX_DIMS = 100_000, 262_144, 4
MAX_KEY, MAX_STR, MAX_ARRAY = 65_535, 64 << 20, 50_000_000
TPL = "tokenizer.chat_template"
MAX_TEMPLATES = 32


def base_models(g) -> list:
    """The models this one declares it was derived from (general.base_model.N.*): the Hugging Face
    repository ("Qwen/Qwen2.5-7B-Instruct") when its URL names one, else "organization/name" or the URL."""
    out = []
    count = g.first("general.base_model.count")
    for i in range(min(count, 16) if isinstance(count, int) and count > 0 else 0):
        org, name, url = (g.first(f"general.base_model.{i}.{k}") for k in ("organization", "name", "repo_url"))
        org, name, url = (v.strip() if isinstance(v, str) else "" for v in (org, name, url))
        m = re.fullmatch(r"https?://(?:www\.)?huggingface\.co/([\w.-]+/[\w.-]+)/?", url)
        if m:
            out.append(m.group(1))
        elif name:
            out.append(f"{org}/{name}" if org and "/" not in name else name)
        elif url:
            out.append(url)
    return out


class GGUFError(ValueError):
    pass


@dataclass
class KV:
    key: str
    vtype: int
    start: int
    end: int
    value: object = None
    atype: int | None = None
    alen: int | None = None


@dataclass
class Tensor:
    name: str
    dims: tuple
    ttype: int
    rel: int
    abs: int = 0
    nbytes: int | None = None


@dataclass
class GGUF:
    version: int
    kvs: list
    tensors: list
    alignment: int
    dir_end: int
    data_start: int
    size: int

    def first(self, key: str):
        return next((k.value for k in self.kvs if k.key == key), None)

    @property
    def expected_end(self) -> int | None:
        if any(t.nbytes is None for t in self.tensors):
            return None
        return max((t.abs + t.nbytes for t in self.tensors), default=self.data_start)


def _align(n: int, a: int) -> int:
    return n + (-n % a)


def parse_gguf(f, size: int) -> GGUF:
    """Reads the header and the tensor table. Every length is checked against the file size and a
    limit before anything is read, so a crafted header cannot make the parser slow or large."""
    f.seek(0)
    pos = 0

    def rd(n: int) -> bytes:
        nonlocal pos
        if n < 0 or pos + n > size:
            raise GGUFError(f"header is cut off: {n:,} bytes needed at offset {pos:,}")
        b = f.read(n)
        if len(b) != n:
            raise GGUFError(f"short read at offset {pos:,}")
        pos += n
        return b

    def skip(n: int) -> None:
        nonlocal pos
        if n < 0 or pos + n > size:
            raise GGUFError(f"header is cut off: {n:,} bytes needed at offset {pos:,}")
        pos += n
        f.seek(pos)

    def u32() -> int:
        return struct.unpack("<I", rd(4))[0]

    def u64() -> int:
        return struct.unpack("<Q", rd(8))[0]

    def string(limit: int, keep: int) -> str | None:
        n = u64()
        if n > limit:
            raise GGUFError(f"string of {n:,} bytes at offset {pos:,} exceeds the limit of {limit:,}")
        if n <= keep:
            return rd(n).decode("utf-8", "replace")
        skip(n)
        return None

    if rd(4) != b"GGUF":
        raise GGUFError("missing GGUF magic")
    version = u32()
    if version not in (2, 3):
        raise GGUFError(f"unsupported GGUF version {version} (big-endian files and version 1 are not supported)")
    n_tensors, n_kv = u64(), u64()
    if n_kv > MAX_KV or n_tensors > MAX_TENSORS:
        raise GGUFError(f"implausible counts: {n_kv:,} metadata entries, {n_tensors:,} tensors")

    kvs = []
    for _ in range(n_kv):
        start = pos
        key = string(MAX_KEY, MAX_KEY) or ""
        vt = u32()
        kv = KV(key, vt, start, 0)
        if vt in SCALARS:
            fmt = SCALARS[vt]
            kv.value = struct.unpack(fmt, rd(struct.calcsize(fmt)))[0]
        elif vt == 8:
            kv.value = string(MAX_STR, (16 << 20) if key.startswith(TPL) else (1 << 20))
        elif vt == 9:
            kv.atype, kv.alen = u32(), u64()
            if kv.alen > MAX_ARRAY:
                raise GGUFError(f"array {safe(key, 80)!r} claims {kv.alen:,} entries")
            if kv.atype in SCALARS:
                skip(struct.calcsize(SCALARS[kv.atype]) * kv.alen)
            elif kv.atype == 8:
                for _ in range(kv.alen):
                    n = u64()
                    if n > MAX_STR:
                        raise GGUFError(f"string of {n:,} bytes in array {safe(key, 80)!r}")
                    skip(n)
            else:
                raise GGUFError(f"array {safe(key, 80)!r} has unsupported element type {kv.atype}")
        else:
            raise GGUFError(f"metadata key {safe(key, 80)!r} has unknown value type {vt}")
        kv.end = pos
        kvs.append(kv)

    tensors = []
    for _ in range(n_tensors):
        name = string(4096, 4096) or ""
        nd = u32()
        if nd > MAX_DIMS:
            raise GGUFError(f"tensor {safe(name, 80)!r} has {nd:,} dimensions (the format allows {MAX_DIMS})")
        dims = tuple(u64() for _ in range(nd))
        tt, rel = u32(), u64()
        t = Tensor(name, dims, tt, rel)
        if tt in BLOCKS:
            elems = 1
            for d in dims:
                elems *= d
            be, bb = BLOCKS[tt]
            t.nbytes = (elems // be) * bb if elems % be == 0 else -1
        tensors.append(t)

    alignment = 32
    a = next((k for k in kvs if k.key == "general.alignment"), None)
    if a is not None:
        if not isinstance(a.value, int) or a.value <= 0 or a.value & (a.value - 1) or a.value > 1 << 24:
            raise GGUFError(f"general.alignment has the invalid value {safe(a.value, 40)}")
        alignment = a.value
    g = GGUF(version, kvs, tensors, alignment, pos, _align(pos, alignment), size)
    for t in tensors:
        t.abs = g.data_start + t.rel
    return g


def _strings(sample: bytes) -> str:
    return "\n".join(m.group(0).decode("ascii") for m in re.finditer(rb"[\x20-\x7e]{6,}", sample[: 1 << 20]))[:200_000]


def scan_gguf(rep, f, size, path, opts) -> None:
    rep.declare("gguf.header", "gguf.metadata", "gguf.tensors", "gguf.padding", "gguf.trailing",
                *TEMPLATE_CHECKS, *CONTENT_CHECKS)
    try:
        g = parse_gguf(f, size)
    except GGUFError as exc:
        rep.add("gguf.header", "medium", "Malformed GGUF header",
                f"{exc}. The file is cut off or crafted, and a loader may misread it.")
        for c in list(rep.checks) + ["gguf.weights"]:
            if c != "gguf.header":
                rep.not_run(c, "the header could not be parsed")
        return
    rep.sanitizer = "gguf"
    rep.info.update({
        "GGUF version": g.version, "architecture": safe(g.first("general.architecture") or "", 60),
        "name": safe(g.first("general.name") or "", 100), "metadata entries": len(g.kvs),
        "tensors": len(g.tensors), "alignment": g.alignment,
    })
    for key, label in (("general.finetune", "finetune"), ("general.basename", "basename")):
        if isinstance(g.first(key), str) and g.first(key).strip():
            rep.info[label] = safe(g.first(key), 100)
    bases = base_models(g)
    if bases:
        rep.info["base models"] = safe(", ".join(bases), 400)

    # Metadata
    seen: dict = {}
    for k in g.kvs:
        seen[k.key] = seen.get(k.key, 0) + 1
    dups = [k for k, n in seen.items() if n > 1]
    if dups:
        rep.add("gguf.metadata", "medium", "Duplicate metadata keys",
                "Loaders disagree on which copy wins, so a scanner and a runtime can read different values.",
                ", ".join(dups[:10]))
    if g.alignment != 32:
        rep.add("gguf.metadata", "low", "Non-default alignment",
                f"general.alignment is {g.alignment:,}. Large alignment creates padding where data can hide.")

    # Tensor table
    names: set = set()
    problems = False
    cut: list = []  # tensors whose data runs past the end of the file
    for t in g.tensors:
        if t.name in names:
            rep.add("gguf.tensors", "medium", "Duplicate tensor name", "", t.name)
        names.add(t.name)
        if t.nbytes is None:
            continue
        if t.nbytes < 0:
            rep.add("gguf.tensors", "medium", "Tensor size does not fit its block type",
                    f"Tensor has dimensions {t.dims} and type {t.ttype}.", t.name)
            t.nbytes = None
            problems = True
        elif t.abs + t.nbytes > size:
            cut.append(t)
            problems = True
        elif t.rel % g.alignment:
            rep.add("gguf.tensors", "medium", "Tensor offset is not aligned", "", t.name)
    if cut:
        # The table places data past the end of the file: the file stops early, as an unfinished or
        # interrupted download does. One note for the file, not one finding per tensor.
        need = max(t.abs + t.nbytes for t in cut)
        part = " The name ends in .incomplete, which download tools give to files they have not finished." \
            if str(path).endswith(".incomplete") else ""
        rep.add("gguf.tensors", "info", "File is not complete",
                f"The tensor table needs {fmt_size(need)} and the file holds {fmt_size(size)} "
                f"({100 * size / need:.1f}%); {len(cut):,} of {len(g.tensors):,} tensor(s) are cut off or missing. "
                f"This is what an unfinished or interrupted download looks like; loaders reject the file as it is.{part}")
        rep.partial("gguf.tensors", f"the file is incomplete: {fmt_size(size)} of {fmt_size(need)} are present. "
                                    "Finish or repeat the download, then scan again")
        rep.info["complete"] = f"no: {100 * size / need:.1f}% of the file is present"
    unknown = sorted({t.ttype for t in g.tensors if t.ttype not in BLOCKS})
    if unknown:
        rep.add("gguf.tensors", "low", "Unknown tensor types",
                f"Type id(s) {unknown} are newer than this tool, so sizes are unknown.")
        for c in ("gguf.padding", "gguf.trailing"):
            rep.partial(c, "tensor sizes are unknown for some types")
    sized = sorted((t for t in g.tensors if t.nbytes is not None), key=lambda t: t.abs)
    overlaps = 0
    prev_end, gaps = g.data_start, []
    for t in sized:
        if t.abs < prev_end and t.nbytes > 0:
            overlaps += 1
        elif t.abs > prev_end:
            gaps.append((prev_end, t.abs - prev_end))
        prev_end = max(prev_end, t.abs + t.nbytes)
    if overlaps:
        rep.add("gguf.tensors", "medium", "Overlapping tensors",
                f"{overlaps:,} tensor(s) share bytes with another tensor. No converter writes such files.")
        problems = True

    # Padding
    if g.data_start > g.dir_end:
        gaps.insert(0, (g.dir_end, g.data_start - g.dir_end))
    hidden, big, evid = 0, 0, []
    for start, length in gaps:
        if start + length > size:
            continue
        nz, sample, hits = stream_scan(f, start, length, scripts=True, sample=4096)
        if length >= max(g.alignment, 64) and start >= g.data_start:
            big += length
        if nz:
            hidden += nz
            if len(evid) < 3:
                evid.append(f"offset {start:,}: {safe(sample[:48].decode('latin-1'), 80)}")
            for _, label in hits[:3]:
                rep.add("gguf.padding", "critical", f"{label} hidden in padding", f"Found in the gap at offset {start:,}.")
    if hidden:
        rep.add("gguf.padding", "high", "Hidden data in padding",
                f"{hidden:,} non-zero byte(s) in gaps that every converter fills with zeros.", " | ".join(evid))
    if big:
        rep.add("gguf.padding", "medium", "Unreferenced space between tensors",
                f"{big:,} byte(s) lie between tensors without belonging to one.")

    # Trailing data
    end = None if problems else g.expected_end
    if end is not None and size > end:
        extra = size - end
        nz, sample, hits = stream_scan(f, end, extra, scripts=True, sample=1 << 20)
        rep._sig_limit = end
        if nz == 0:
            if extra >= g.alignment:
                rep.add("gguf.trailing", "low", "Zero bytes after the last tensor",
                        f"{extra:,} zero byte(s) follow the model data.")
        else:
            labels = sorted({label for _, label in hits})
            sev = "critical" if labels else "high"
            rep.add("gguf.trailing", sev, "Data appended after the last tensor",
                    f"{fmt_size(extra)} ({nz:,} non-zero bytes, entropy {entropy(sample):.2f} of 8) follow the model "
                    "data. Loaders ignore it, which makes it a hiding place for payloads."
                    + (f" It contains: {', '.join(labels)}." if labels else ""),
                    sample[:64].decode("latin-1"), f"offset {end:,}")
            text = _strings(sample)
            if text:
                apply_text(rep, text, "trailing data", "metadata")
    elif end is None and not unknown:
        rep.partial("gguf.trailing", "the tensor table is inconsistent, so the end of the data is unknown")

    # Chat templates: every copy of every template key is analysed, also duplicates and named ones.
    tpls = [k for k in g.kvs if k.key == TPL or k.key.startswith(TPL + ".")]
    for i, k in enumerate(tpls):
        if i >= MAX_TEMPLATES:
            for c in TEMPLATE_CHECKS + CONTENT_CHECKS:
                rep.partial(c, f"{len(tpls) - MAX_TEMPLATES} of {len(tpls)} chat templates were not analysed")
            rep.add("template.parse", "medium", "Excessive number of chat templates",
                    f"The file holds {len(tpls)} chat templates.")
            break
        if k.vtype != 8:
            rep.add("template.parse", "medium", "Chat template is not a string", "", k.key)
        elif k.value is None:
            rep.add("template.parse", "medium", "Chat template too large to analyse", "", k.key)
            rep.partial("template.ssti", "a template exceeds 16 MiB")
        elif k.value.strip():
            analyze_template(rep, k.value, k.key)
    rep.info["chat templates"] = len(tpls)
    if not tpls:
        rep.note("template.parse", "the file has no chat template")

    live = [k for k in tpls if k.vtype == 8 and isinstance(k.value, str) and k.value.strip()]
    if opts.base_templates is not None:
        rep.declare("template.baseline")
        for k in live:
            compare_baseline(rep, k.value, k.key, opts)
    elif opts.base_error and live:
        rep.not_run("template.baseline", f"the original model's template could not be loaded ({opts.base_error})")
    elif opts.strict and live:
        rep.not_run("template.baseline", "no original template was supplied to compare with (--base or --base-template)")
    if opts.deep and not opts.remote:
        from .weights import scan_weights
        scan_weights(rep, f, g, skip=problems)
    else:  # listed as not run, so reports and policies show the check was skipped
        rep.not_run("gguf.weights", "a remote scan does not read the weights; use --download for a full scan"
                    if opts.remote else "skipped by --no-deep")

    # Other metadata strings (descriptions, URLs). They are not executed, so URLs are only noted.
    for k in g.kvs:
        if k.vtype == 8 and isinstance(k.value, str) and not k.key.startswith(TPL) and len(k.value) >= 12:
            apply_text(rep, k.value, k.key, "metadata")
