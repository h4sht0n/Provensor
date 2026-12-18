"""Heuristic check of GGUF weight blocks whose scale is zero.

A quantisation block stores a scale and packed values. When every scale of a block is zero, the
values do not affect any weight, so they are free space. Quantisers sometimes leave ordinary
leftover bytes there, so their presence alone is not a finding. This module collects those bytes
and reports them when they hold an executable, an archive, a script or readable text, or when a
large amount of them looks encrypted or compressed.

Block layouts follow the structs in ggml-common.h of llama.cpp. MXFP4 (gpt-oss) has a one-byte
power-of-two scale with no zero; its smallest value, 2^-127, makes a block's values vanish below
any activation's precision, so those blocks count as unused. Types without a layout here (the IQ
and ternary families) are reported as not analysed.
"""

from __future__ import annotations

import re

from .. import progress
from ..core import entropy, exe_signatures

try:
    import numpy as np
except Exception:  # pragma: no cover - optional dependency
    np = None

# type id -> (block bytes, offsets of the 16-bit scales, (start, stop) of the bytes that a zero scale leaves unused)
LAYOUTS = {
    2: (18, (0,), (2, 18)), 3: (20, (0,), (4, 20)), 6: (22, (0,), (2, 22)), 7: (24, (0,), (4, 24)),
    8: (34, (0,), (2, 34)), 10: (84, (80, 82), (0, 80)), 11: (110, (108,), (0, 108)),
    12: (144, (0, 2), (4, 144)), 13: (176, (0, 2), (4, 176)), 14: (210, (208,), (0, 208)),
}
BYTE_SCALE = {39: (17, (0,), (1, 17))}  # MXFP4: uint8 E8M0 scale, then 16 bytes of 4-bit values
LAYOUTS.update(BYTE_SCALE)
NOT_ANALYSED = {9, 15, 16, 17, 18, 19, 20, 21, 22, 23, 29, 34, 35, 40, 41, 42}
TYPE_FAMILY = {9: "Q8_1", 34: "ternary", 35: "ternary"}
CHUNK = 32 << 20
SAMPLE_CAP = 64 << 20
_TEXT = re.compile(rb"[\x20-\x7e\t\r\n]{48,}")


def dead_rows(arr, scales, span, byte_scale: bool = False):
    """Rows whose scales are all zero (plus or minus) and whose unused bytes are not all zero."""
    mask = None
    for o in scales:
        z = (arr[:, o] == 0) if byte_scale else (arr[:, o] == 0) & ((arr[:, o + 1] & 0x7F) == 0)
        mask = z if mask is None else mask & z
    if mask.any():
        mask &= arr[:, span[0] : span[1]].any(axis=1)
    return mask


def scan_weights(rep, f, g, skip: bool = False) -> None:
    rep.declare("gguf.weights")
    if np is None:
        rep.not_run("gguf.weights", "the numpy package is not installed")
        return
    if skip:
        rep.not_run("gguf.weights", "the tensor table is inconsistent")
        return
    sample = bytearray()
    blocks = 0
    skipped: set = set()
    work = sum(t.nbytes for t in g.tensors if t.ttype in LAYOUTS and t.nbytes and t.abs + t.nbytes <= g.size)
    if work:
        progress.phase("weight blocks", work, remaining_after=1)
    for t in g.tensors:
        if t.nbytes is None or t.nbytes <= 0 or t.abs + t.nbytes > g.size:
            continue
        lay = LAYOUTS.get(t.ttype)
        if lay is None:
            if t.ttype in NOT_ANALYSED:
                skipped.add(t.ttype)
            continue
        bb, scales, span = lay
        f.seek(t.abs)
        left = t.nbytes
        step = (CHUNK // bb) * bb
        while left > 0:
            raw = f.read(min(step, left))
            if not raw or len(raw) % bb:
                break
            left -= len(raw)
            progress.advance(len(raw))
            arr = np.frombuffer(raw, dtype=np.uint8).reshape(-1, bb)
            rows = dead_rows(arr, scales, span, t.ttype in BYTE_SCALE)
            n = int(rows.sum())
            if n:
                blocks += n
                if len(sample) < SAMPLE_CAP:
                    sample += arr[rows][:, span[0] : span[1]].tobytes()[: SAMPLE_CAP - len(sample)]
    rep.info["unused weight blocks holding bytes"] = blocks
    if skipped:
        names = ", ".join(f"{t} ({TYPE_FAMILY.get(t, 'IQ family' if t < 34 else 'newer type')})" for t in sorted(skipped))
        rep.partial("gguf.weights", f"block types {names} are not analysed")
    if not blocks:
        return
    data = bytes(sample)
    labels = sorted({label for _, label in exe_signatures(data, scripts=True)})
    text = [m.group(0) for m in _TEXT.finditer(data) if m.group(0).count(b" ") >= 4][:3]
    if labels:
        rep.add("gguf.weights", "critical", "Executable content hidden inside weight blocks",
                f"{blocks:,} unused block(s) together hold: {', '.join(labels)}.")
    if text:
        rep.add("gguf.weights", "high", "Readable text hidden inside weight blocks",
                f"{blocks:,} unused block(s) hold text. Quantisers do not write text.",
                text[0][:300].decode("latin-1"))
    if not labels and not text and len(data) >= 65536 and entropy(data[: 1 << 20]) > 7.9:
        rep.add("gguf.weights", "medium", "Unused weight blocks hold encrypted-looking data",
                f"{blocks:,} unused block(s) hold {len(data):,} bytes that are as uniform as encrypted or "
                "compressed data. This threshold has not been calibrated on a large set of real models.")
    if not labels and not text:
        rep.add("gguf.weights", "info", "Leftover bytes in unused weight blocks",
                f"{blocks:,} block(s) with a zero scale hold bytes. This is usually ordinary quantiser output; "
                "`sanitize --scrub-weights` clears them.")


def scrub_chunk(raw: bytes, lay) -> tuple:
    """Zeroes the unused bytes of zero-scale blocks. Returns the new bytes and the number of blocks changed."""
    bb, scales, span = lay
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(-1, bb)
    rows = dead_rows(arr, scales, span, tuple(lay) in BYTE_SCALE.values())
    n = int(rows.sum())
    if not n:
        return raw, 0
    arr = arr.copy()
    arr[rows, span[0] : span[1]] = 0
    return arr.tobytes(), n
