"""Builds safe copies: a canonical rebuild of a GGUF file, and a conversion of a
PyTorch checkpoint to safetensors that never runs the checkpoint's pickle code."""

from __future__ import annotations

import collections
import hashlib
import io
import json
import os
import pickle
import re
import struct
import zipfile

from .core import open_regular, safe
from .static.fmt_gguf import TPL, GGUFError, parse_gguf

ALIGN = 32
CHUNK = 8 << 20


class SanitizeError(Exception):
    pass


def _prepare_output(src: str, dst: str, force: bool) -> str:
    if os.path.lexists(dst):
        if os.path.exists(dst) and os.path.samefile(src, dst):
            raise SanitizeError("the output is the same file as the input (possibly through a link)")
        if not force:
            raise SanitizeError(f"{dst} exists; pass --force to replace it")
    os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
    return f"{dst}.partial-{os.getpid()}"


def _gstr(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _copy(src, start: int, length: int, out, hasher=None) -> None:
    src.seek(start)
    left = length
    while left > 0:
        b = src.read(min(left, CHUNK))
        if not b:
            raise SanitizeError("the input ended while tensor data was being copied")
        left -= len(b)
        out.write(b)
        if hasher is not None:
            hasher.update(b)


def _copy_scrub(src, start: int, length: int, out, hasher, lay) -> int:
    from .static.weights import scrub_chunk

    src.seek(start)
    left, changed = length, 0
    step = (CHUNK // lay[0]) * lay[0]
    while left > 0:
        b = src.read(min(left, step))
        if not b or len(b) % lay[0]:
            raise SanitizeError("the input ended while tensor data was being copied")
        left -= len(b)
        b, n = scrub_chunk(b, lay)
        changed += n
        out.write(b)
        hasher.update(b)
    return changed


def sanitize_gguf(src: str, dst: str, template: str = "keep", new_template: str | None = None,
                  force: bool = False, scrub: bool = False) -> dict:
    """Rebuilds a GGUF file in canonical form: one copy of each metadata key, default alignment, zero
    padding, tensors back to back and nothing after them. Tensor bytes are copied unchanged and verified
    by hash. `template` is keep, strip or replace."""
    f, size = open_regular(src)
    with f:
        try:
            g = parse_gguf(f, size)
        except GGUFError as exc:
            raise SanitizeError(f"the header cannot be parsed ({exc}); this file cannot be repaired") from None
        if any(t.nbytes is None or t.nbytes < 0 for t in g.tensors):
            raise SanitizeError("the file has tensors of unknown type or size; refusing to guess")
        prev_end = g.data_start
        for t in sorted(g.tensors, key=lambda t: t.abs):
            if t.abs + t.nbytes > size:
                raise SanitizeError(f"tensor {safe(t.name, 60)!r} lies outside the file")
            if t.abs < prev_end and t.nbytes:
                raise SanitizeError("tensors overlap; the file is crafted and cannot be rebuilt safely")
            prev_end = max(prev_end, t.abs + t.nbytes)

        kept, seen, dups, removed = [], set(), 0, []
        for k in g.kvs:
            if k.key in seen:
                dups += 1
                continue
            seen.add(k.key)
            if k.key == "general.alignment":
                continue
            is_tpl = k.key == TPL or k.key.startswith(TPL + ".") or k.key == "tokenizer.chat_templates"
            if is_tpl and template in ("strip", "replace"):
                removed.append(k.key)
                continue
            kept.append(k)
        extra_kv = b""
        if template == "replace":
            if not new_template or not new_template.strip():
                raise SanitizeError("the replacement template is empty")
            extra_kv = _gstr(TPL) + struct.pack("<I", 8) + _gstr(new_template)

        infos, offsets, cur = [], [], 0
        for t in g.tensors:
            cur += -cur % ALIGN
            offsets.append(cur)
            infos.append(_gstr(t.name) + struct.pack("<I", len(t.dims)) + b"".join(struct.pack("<Q", d) for d in t.dims)
                         + struct.pack("<IQ", t.ttype, cur))
            cur += t.nbytes
        header_len = 24 + sum(k.end - k.start for k in kept) + len(extra_kv) + sum(len(i) for i in infos)
        data_start = header_len + (-header_len % ALIGN)
        total = data_start + cur + (-cur % ALIGN)
        if total > size + len(extra_kv) + 64 * 1024:
            raise SanitizeError("the rebuilt file would be larger than the input; refusing")

        layouts = {}
        if scrub:
            from .static.weights import LAYOUTS, np
            if np is None:
                raise SanitizeError("--scrub-weights needs the numpy package")
            layouts = LAYOUTS
        scrubbed = 0
        tmp = _prepare_output(src, dst, force)
        hashes = []
        try:
            with open(tmp, "xb") as out:
                out.write(b"GGUF" + struct.pack("<IQQ", 3, len(g.tensors), len(kept) + (1 if extra_kv else 0)))
                for k in kept:
                    _copy(f, k.start, k.end - k.start, out)
                out.write(extra_kv)
                for i in infos:
                    out.write(i)
                out.write(b"\0" * (data_start - header_len))
                written = 0
                for t, off in zip(g.tensors, offsets):
                    out.write(b"\0" * (off - written))
                    h = hashlib.sha256()
                    if t.ttype in layouts and t.nbytes:
                        scrubbed += _copy_scrub(f, t.abs, t.nbytes, out, h, layouts[t.ttype])
                    else:
                        _copy(f, t.abs, t.nbytes, out, h)
                    hashes.append(h.digest())
                    written = off + t.nbytes
                out.write(b"\0" * (-written % ALIGN))
                out.flush()
                os.fsync(out.fileno())
            # Verify: parse the new file and compare every tensor with the bytes that were read.
            with open(tmp, "rb") as chk:
                g2 = parse_gguf(chk, os.path.getsize(tmp))
                if [(t.name, t.dims, t.ttype) for t in g2.tensors] != [(t.name, t.dims, t.ttype) for t in g.tensors]:
                    raise SanitizeError("verification failed: the tensor table changed")
                whole = hashlib.sha256()
                for t2, want in zip(g2.tensors, hashes):
                    h = hashlib.sha256()
                    _copy(chk, t2.abs, t2.nbytes, io.BytesIO(), h)
                    if h.digest() != want:
                        raise SanitizeError(f"verification failed for tensor {safe(t2.name, 60)!r}")
                chk.seek(0)
                while b := chk.read(CHUNK):
                    whole.update(b)
            os.replace(tmp, dst)
        except BaseException:
            if os.path.exists(tmp):
                os.remove(tmp)
            raise
    return {
        "kind": "gguf", "output": dst, "input_size": size, "output_size": total, "bytes_removed": size - total,
        "duplicate_keys_removed": dups, "tensors_verified": len(hashes), "sha256": whole.hexdigest(),
        "template": {"keep": "kept as it was", "strip": "removed", "replace": "replaced"}[template],
        "template_keys_removed": removed, "weight_blocks_scrubbed": scrubbed,
    }


# ---------------------------------------------------------------- PyTorch checkpoint -> safetensors

_DT = {"FloatStorage": ("F32", 4), "DoubleStorage": ("F64", 8), "HalfStorage": ("F16", 2), "BFloat16Storage": ("BF16", 2),
       "LongStorage": ("I64", 8), "IntStorage": ("I32", 4), "ShortStorage": ("I16", 2), "CharStorage": ("I8", 1),
       "ByteStorage": ("U8", 1), "BoolStorage": ("BOOL", 1)}


class _StorageType:
    def __init__(self, name: str):
        self.dtype, self.width = _DT[name]


class _Storage:
    def __init__(self, st: _StorageType, key: str):
        self.st, self.key = st, key


class _Tensor:
    def __init__(self, storage, offset, shape, stride):
        self.storage, self.offset, self.shape, self.stride = storage, offset, shape, stride


def _rebuild_tensor(storage, storage_offset, size, stride, *rest):
    if not isinstance(storage, _Storage):
        raise SanitizeError("a tensor refers to something that is not a storage")
    shape, stride = tuple(int(x) for x in size), tuple(int(x) for x in stride)
    if len(shape) != len(stride) or len(shape) > 8 or any(d < 0 for d in shape):
        raise SanitizeError("a tensor has an invalid shape")
    return _Tensor(storage, int(storage_offset), shape, stride)


def _passthrough(data, *rest):
    return data


class _Restricted(pickle.Unpickler):
    """Only the handful of names needed to describe tensors resolve. They map to inert stand-ins
    defined here, so no code from PyTorch or from the file runs."""

    def find_class(self, module, name):
        if (module, name) == ("collections", "OrderedDict"):
            return collections.OrderedDict
        if module == "torch._utils" and name in ("_rebuild_tensor_v2", "_rebuild_tensor"):
            return _rebuild_tensor
        if module == "torch._utils" and name in ("_rebuild_parameter", "_rebuild_parameter_with_state"):
            return _passthrough
        if module == "torch" and name in _DT:
            return _StorageType(name)
        raise SanitizeError(f"the checkpoint needs {safe(module, 60)}.{safe(name, 60)}, which is not plain tensor data")

    def persistent_load(self, pid):
        if (not isinstance(pid, tuple) or len(pid) < 5 or pid[0] != "storage" or not isinstance(pid[1], _StorageType)
                or not re.fullmatch(r"[A-Za-z0-9_]{1,40}", str(pid[2]))):
            raise SanitizeError("unexpected storage reference in the checkpoint")
        return _Storage(pid[1], str(pid[2]))


def _flatten(obj, prefix: str, out: dict, dropped: list, depth: int = 0) -> None:
    if depth > 8:
        raise SanitizeError("the checkpoint is nested too deeply")
    for k, v in obj.items():
        name = f"{prefix}{k}"
        if isinstance(v, _Tensor):
            out[name] = v
        elif isinstance(v, dict):
            _flatten(v, name + ".", out, dropped, depth + 1)
        else:
            dropped.append(name)


def torch_to_safetensors(src: str, dst: str, force: bool = False) -> dict:
    """Writes the tensors of a PyTorch zip checkpoint as a safetensors file. It refuses anything that
    is not a plain (possibly nested) dictionary of tensors."""
    f, size = open_regular(src)
    with f:
        try:
            zf = zipfile.ZipFile(f)
        except Exception:
            raise SanitizeError("not a PyTorch zip checkpoint; legacy files must be converted with PyTorch "
                                "(torch.load(..., weights_only=True))") from None
        with zf:
            pkl = next((n for n in zf.namelist() if n == "data.pkl" or n.endswith("/data.pkl")), None)
            if pkl is None:
                raise SanitizeError("the archive has no data.pkl")
            prefix = pkl[: -len("data.pkl")]
            if zf.getinfo(pkl).file_size > 256 << 20:
                raise SanitizeError("data.pkl is larger than 256 MiB")
            order = prefix + "byteorder"
            if order in zf.namelist() and zf.read(order).strip() != b"little":
                raise SanitizeError("big-endian checkpoints are not supported")
            try:
                obj = _Restricted(io.BytesIO(zf.read(pkl))).load()
            except SanitizeError:
                raise
            except Exception as exc:
                raise SanitizeError(f"data.pkl cannot be read as tensor data ({type(exc).__name__})") from None
            if not isinstance(obj, dict):
                raise SanitizeError("the checkpoint is not a dictionary of tensors")
            tensors, dropped = {}, []
            _flatten(obj, "", tensors, dropped)
            if not tensors:
                raise SanitizeError("no tensors found in the checkpoint")
            header, plan, cur = {"__metadata__": {"format": "pt", "converted_by": "modelsentry"}}, [], 0
            for name in sorted(tensors, key=str):
                t = tensors[name]
                width = t.storage.st.width
                elems, want = 1, 1
                for d, s in zip(reversed(t.shape), reversed(t.stride)):
                    if d > 1 and s != want:
                        raise SanitizeError(f"tensor {safe(name, 60)!r} is not stored contiguously; convert with PyTorch")
                    want *= d
                    elems *= d
                member = f"{prefix}data/{t.storage.key}"
                try:
                    msize = zf.getinfo(member).file_size
                except KeyError:
                    raise SanitizeError(f"storage {member!r} is missing from the archive") from None
                if t.offset < 0 or (t.offset + elems) * width > msize:
                    raise SanitizeError(f"tensor {safe(name, 60)!r} points outside its storage")
                nbytes = elems * width
                header[str(name)] = {"dtype": t.storage.st.dtype, "shape": list(t.shape), "data_offsets": [cur, cur + nbytes]}
                plan.append((member, t.offset * width, nbytes))
                cur += nbytes
            hjson = json.dumps(header, separators=(",", ":"), ensure_ascii=True).encode()
            hjson += b" " * (-len(hjson) % 8)
            tmp = _prepare_output(src, dst, force)
            try:
                with open(tmp, "xb") as out:
                    out.write(struct.pack("<Q", len(hjson)) + hjson)
                    for member, start, nbytes in plan:
                        with zf.open(member) as m:
                            left = start
                            while left > 0:
                                left -= len(m.read(min(left, CHUNK)))
                            left = nbytes
                            while left > 0:
                                b = m.read(min(left, CHUNK))
                                if not b:
                                    raise SanitizeError("a storage ended early")
                                out.write(b)
                                left -= len(b)
                    out.flush()
                    os.fsync(out.fileno())
                os.replace(tmp, dst)
            except BaseException:
                if os.path.exists(tmp):
                    os.remove(tmp)
                raise
    return {"kind": "torch", "output": dst, "input_size": size, "output_size": 8 + len(hjson) + cur,
            "tensors_written": len(plan), "non_tensor_entries_dropped": dropped[:50]}
