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
from ..core import entropy, exe_signatures, safe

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
# K-quant types: where a block keeps its quantised values (not its scales). When a block's scale rounds
# to zero in 16-bit floats, llama.cpp's quantiser skips recomputing these values and writes the ones
# left from the block before (the `if (!d) continue;` paths in ggml-quants.c). Such a block's values
# are a copy of its predecessor's and can carry no hidden information.
LEVELS = {10: (16, 80), 11: (0, 96), 12: (16, 144), 13: (16, 176), 14: (0, 192)}
TYPE_NAMES = {2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0", 10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K",
              14: "Q6_K", 39: "MXFP4"}
SIDE_CAP = 16 << 20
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
    sample = bytearray()  # bytes of unused blocks that normal quantiser output does not explain
    side = bytearray()  # the remaining free bytes (sub-scales) of blocks that repeat their predecessor
    blocks = repeats = 0
    per_tensor: list = []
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
        levels = LEVELS.get(t.ttype)
        f.seek(t.abs)
        left = t.nbytes
        step = (CHUNK // bb) * bb
        last = None  # the last block of the previous piece, for the comparison across pieces
        t_blocks = t_repeats = 0
        while left > 0:
            raw = f.read(min(step, left))
            if not raw or len(raw) % bb:
                break
            left -= len(raw)
            progress.advance(len(raw))
            arr = np.frombuffer(raw, dtype=np.uint8).reshape(-1, bb)
            rows = dead_rows(arr, scales, span, t.ttype in BYTE_SCALE)
            idx = np.flatnonzero(rows)
            if len(idx):
                same = np.zeros(len(idx), dtype=bool)
                if levels:
                    lo, hi = levels
                    inner = idx > 0
                    same[inner] = (arr[idx[inner], lo:hi] == arr[idx[inner] - 1, lo:hi]).all(axis=1)
                    if idx[0] == 0 and last is not None:
                        same[0] = bool((arr[0, lo:hi] == last[lo:hi]).all())
                    if same.any() and len(side) < SIDE_CAP:
                        keep = [i for i in range(span[0], span[1]) if not lo <= i < hi]
                        side += arr[idx[same]][:, keep].tobytes()[: SIDE_CAP - len(side)]
                t_blocks += len(idx)
                t_repeats += int(same.sum())
                if len(sample) < SAMPLE_CAP and not same.all():
                    sample += arr[idx[~same]][:, span[0] : span[1]].tobytes()[: SAMPLE_CAP - len(sample)]
            last = arr[-1].copy()
        if t_blocks:
            blocks += t_blocks
            repeats += t_repeats
            per_tensor.append((t_blocks, t_repeats, t.name, t.ttype, t.nbytes // bb))
    rep.info["unused weight blocks holding bytes"] = blocks
    if skipped:
        names = ", ".join(f"{t} ({TYPE_FAMILY.get(t, 'IQ family' if t < 34 else 'newer type')})" for t in sorted(skipped))
        rep.partial("gguf.weights", f"block types {names} are not analysed")
    if not blocks:
        return
    odd = blocks - repeats
    rep.info["unused weight blocks that repeat the block before them"] = repeats
    per_tensor.sort(reverse=True)
    where = "; ".join(f"{safe(name, 80)} ({TYPE_NAMES.get(tt, tt)}): {n:,} of {total:,} blocks, {r:,} repeats"
                      for n, r, name, tt, total in per_tensor[:5])
    if len(per_tensor) > 5:
        where += f"; and {len(per_tensor) - 5} more tensor(s)"
    data = bytes(sample)
    both = data + bytes(side)
    labels = sorted({label for _, label in exe_signatures(both, scripts=True)})
    text = [m.group(0) for m in _TEXT.finditer(both) if m.group(0).count(b" ") >= 4][:3]
    if labels:
        rep.add("gguf.weights", "critical", "Executable content hidden inside weight blocks",
                f"{blocks:,} unused block(s) together hold: {', '.join(labels)}.", location=where[:200])
    if text:
        rep.add("gguf.weights", "high", "Readable text hidden inside weight blocks",
                f"{blocks:,} unused block(s) hold text. Quantisers do not write text.",
                text[0][:300].decode("latin-1"))
    if not labels and not text and len(data) >= 65536 and entropy(data[: 1 << 20]) > 7.9:
        rep.add("gguf.weights", "medium", "Unused weight blocks hold encrypted-looking data",
                f"{odd:,} unused block(s) hold bytes that are as uniform as encrypted or compressed data and do not "
                f"repeat the block before them, as ordinary quantiser leftovers do. {where}. "
                "This threshold has not been calibrated on a large set of real models.")
    if not labels and not text:
        rep.add("gguf.weights", "info", "Leftover bytes in unused weight blocks",
                f"{blocks:,} block(s) with a zero scale hold bytes. {repeats:,} of them repeat the values of the block "
                "before them: llama.cpp writes that when a block's scale rounds to zero, and repeated bytes carry no "
                f"information. {where}. `sanitize --scrub-weights` clears them.")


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
