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
# K-quant types: where a block keeps its quantised values (not its scales). A zero-scale block whose values
# equal those of the block before it adds no information, so it is counted as a repeat.
LEVELS = {10: (16, 80), 11: (0, 96), 12: (16, 144), 13: (16, 176), 14: (0, 192)}
TYPE_NAMES = {2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0", 10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K",
              14: "Q6_K", 39: "MXFP4"}
SIDE_CAP = 64 << 20
# A tensor's zero-scale blocks count as quantiser output when at least this share of them carries the mark
# that llama.cpp's K-quantisers leave (see quantiser_mark). Random or encrypted bytes carry it far less often.
MARK_SHARE = 0.9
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


def _six_bit_k4(q):
    """The 8 scale and 8 minimum indices of Q4_K and Q5_K blocks (get_scale_min_k4 in ggml-quants.c)."""
    ls = np.empty((len(q), 8), dtype=np.uint8)
    lm = np.empty((len(q), 8), dtype=np.uint8)
    ls[:, :4] = q[:, 0:4] & 63
    lm[:, :4] = q[:, 4:8] & 63
    ls[:, 4:] = (q[:, 8:12] & 0xF) | ((q[:, 0:4] >> 6) << 4)
    lm[:, 4:] = (q[:, 8:12] >> 4) | ((q[:, 4:8] >> 6) << 4)
    return ls, lm


def quantiser_mark(arr, ttype: int):
    """Which blocks carry the mark of llama.cpp's K-quantisers. None when the type has no such mark.

    A K-quant block stores one 16-bit scale for the block and a small integer per sub-block. The quantiser
    scales those integers so that the largest one takes the highest value the field can hold. When all of a
    block's weights are tiny, the 16-bit scale rounds to zero but the integers and the quantised values are
    still written (quantize_row_q*_K_ref and _impl in ggml-quants.c). Such a block therefore still shows
    the highest value in its scale field. In random bytes that happens by chance in about 1 block in 70 for
    Q4_K and Q5_K, 1 in 16 for Q6_K and 2 in 5 for Q2_K and Q3_K. The mark can be forged, so it only
    explains leftovers; it does not prove that they are harmless.
    """
    if ttype in (12, 13):  # d, dmin, 12 bytes of 6-bit scales and minimums
        ls, lm = _six_bit_k4(arr[:, 4:16])
        top_s, top_m = ls.max(axis=1), lm.max(axis=1)
        empty = (top_s == 0) & ~arr[:, 16:].any(axis=1)  # every sub-block was constant: no scales, no values
        return ((top_s == 63) | empty) & ((top_m == 63) | (top_m == 0))
    if ttype == 10:  # 16 bytes: low nibble scale, high nibble minimum
        top_s, top_m = (arr[:, 0:16] & 0xF).max(axis=1), (arr[:, 0:16] >> 4).max(axis=1)
        empty = (top_s == 0) & ~arr[:, 16:80].any(axis=1)
        return ((top_s == 15) | empty) & ((top_m == 15) | (top_m == 0))
    if ttype == 14:  # 16 signed bytes; the largest scale is stored as -128
        return (arr[:, 192:208] == 0x80).any(axis=1)
    if ttype == 11:  # 16 six-bit scales stored with an offset of 32; the largest is stored as 0 (or 1 after refinement)
        q = arr[:, 96:108]
        low = np.concatenate([q[:, 0:8] & 0xF, q[:, 0:8] >> 4], axis=1)
        high = np.stack([(q[:, 8 + j % 4] >> (2 * (j // 4))) & 3 for j in range(16)], axis=1)
        return ((low | (high << 4)) <= 1).any(axis=1)
    return None


# Where the K-quant types keep their per-group scale indices.
SCALE_INDEX = {10: (0, 16), 11: (96, 108), 12: (4, 16), 13: (4, 16)}


def blank_scales(arr, ttype: int):
    """Blocks whose scale indices are all zero while values are present. None when the type has no such form.

    llama.cpp writes this when it quantises with an importance matrix and a block's weights are close to
    exactly zero (below 1e-15): make_qp_quants in ggml-quants.c then stores every scale index as zero, and
    the values found in the first pass stay in place. Like the mark, this form is easy to forge.
    """
    span = SCALE_INDEX.get(ttype)
    if span is None:
        return None
    return ~arr[:, span[0] : span[1]].any(axis=1)


def scan_weights(rep, f, g, skip: bool = False) -> None:
    rep.declare("gguf.weights")
    if np is None:
        rep.not_run("gguf.weights", "the numpy package is not installed")
        return
    if skip:
        rep.not_run("gguf.weights", "the tensor table is inconsistent")
        return
    sample = bytearray()  # bytes of unused blocks that normal quantiser output does not explain
    side = bytearray()  # free bytes that are explained (repeats, quantiser output); searched, not measured
    blocks = repeats = marked = blank = 0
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
        t_blocks = t_repeats = t_marked = t_blank = 0
        t_sample = bytearray()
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
                if not same.all():
                    odd_rows = arr[idx[~same]]
                    mark = quantiser_mark(odd_rows, t.ttype)
                    if mark is not None:
                        t_marked += int(mark.sum())
                    empty = blank_scales(odd_rows, t.ttype)
                    if empty is not None:
                        t_blank += int((empty & ~mark).sum() if mark is not None else empty.sum())
                    if len(t_sample) < SAMPLE_CAP:
                        t_sample += odd_rows[:, span[0] : span[1]].tobytes()[: SAMPLE_CAP - len(t_sample)]
            last = arr[-1].copy()
        if t_blocks:
            blocks += t_blocks
            repeats += t_repeats
            t_odd = t_blocks - t_repeats
            if t_odd and t_marked + t_blank >= MARK_SHARE * t_odd:
                # Quantiser output for weights too small for a 16-bit scale: still searched, not measured.
                marked += t_marked
                blank += t_blank
                side += t_sample[: max(0, SIDE_CAP - len(side))]
                t_explained = t_repeats + t_odd
            else:
                sample += t_sample[: max(0, SAMPLE_CAP - len(sample))]
                t_explained = t_repeats
            per_tensor.append((t_blocks - t_explained, t_blocks, t_marked, t_blank, t.name, t.ttype, t.nbytes // bb))
    rep.info["unused weight blocks holding bytes"] = blocks
    if skipped:
        names = ", ".join(f"{t} ({TYPE_FAMILY.get(t, 'IQ family' if t < 34 else 'newer type')})" for t in sorted(skipped))
        rep.partial("gguf.weights", f"block types {names} are not analysed")
    if not blocks:
        return
    odd = sum(r[0] for r in per_tensor)
    rep.info["unused weight blocks that repeat the block before them"] = repeats
    rep.info["unused weight blocks that carry the quantiser's mark"] = marked
    rep.info["unused weight blocks with blank scale indices"] = blank
    rep.info["unused weight blocks that the quantiser does not explain"] = odd
    per_tensor.sort(reverse=True)

    def listing(rows) -> str:
        out = "; ".join(f"{safe(name, 80)} ({TYPE_NAMES.get(tt, tt)}): {n:,} of {total:,} blocks, {m:,} with the "
                        f"quantiser's mark, {z:,} with blank scale indices" for _, n, m, z, name, tt, total in rows[:5])
        return out + (f"; and {len(rows) - 5} more tensor(s)" if len(rows) > 5 else "")

    where = listing(per_tensor)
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
                f"{odd:,} unused block(s) hold bytes that are as uniform as encrypted or compressed data, and they "
                "do not look like the output of llama.cpp's quantiser for very small weights. "
                f"{listing([r for r in per_tensor if r[0]])}. "
                "This threshold has not been calibrated on a large set of real models.")
    if not labels and not text:
        rep.add("gguf.weights", "info", "Leftover bytes in unused weight blocks",
                f"{blocks:,} block(s) with a zero scale hold bytes. llama.cpp's quantiser writes such blocks when "
                "a block's weights are too small for its 16-bit scale, which is common in rarely used expert layers. "
                f"{marked:,} carry the mark it leaves (the largest scale index at the top of its range), {blank:,} "
                f"have blank scale indices as it writes for near-zero weights with an importance matrix, {repeats:,} "
                f"repeat the block before them and {odd:,} match none of these. No executable or text was found in "
                f"any of them. {where}. `sanitize --scrub-weights` clears them.")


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
