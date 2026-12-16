"""The Triton kernels of MiMo-V2's attention, for `mimo_attention`, which launches them: one launch turns a frame's
queries and keys by the rotary embedding, writes its keys and values into the layer's cache and attends each row over
the cache and the frame (`attend_kernel`); where it split the context into key segments, a second launch merges them
(`merge_kernel`).

The grid is (key-value head, tile of packed rows, segment). A packed row is one query head of one frame row, and a
tile holds `BLOCK_M` of them, every query head of the key-value head for `BLOCK_M / GROUP` consecutive rows, so a tile
reads each key and value once for all its rows. Each program turns its tile's queries from the fused QKV rows in
registers, then reads its run of the context, the positions before the frame's first, from the cache, `BLOCK_N` keys a
step. The last segment's programs also turn the frame's own keys from the fused rows and attend to them under each
row's causal bound, and the last tile's one writes them, with the values times the value scale, into the cache: the
frame's keys reach the scores without a trip through memory, and no program reads a row another one writes, since the
context's positions and the frame's never share a cache row (a window ring holds the window plus the widest frame).
Scores are fp32 in log2 units, the softmax runs online in fp32, and the probabilities are rounded to bf16 before the
product with the values, accumulated in fp32. With one segment the program normalises and writes its rows. With more,
each writes its fp32 sums, its running maximum and its sum of exponentials, and the merge's launch reads them: one
program a row, query head and MERGE_DIMS value dims, so the segments' sums of a whole frame are read by programs on
every SM at once, in a fixed reduction over the segments whatever order the attention's programs ended in.

Precedent: vLLM's unified Triton attention (`vllm/v1/attention/ops/triton_unified_attention.py`), which packs a
key-value head's query heads into a program's rows and, in its 3D form, splits the keys into segments that its
`reduce_segments` kernel merges, one program a query and head. The roundings are those of Xiaomi's `MiMoV2Attention`
in bf16: each rotary product and their sum, and the value times its scale, rounded to bf16, as torch's bf16 operations
round.

Triton loads through `importlib`, since only the `cuda` extra installs it, and `mimo_attention` imports this module at
its first call on a CUDA device or at bind.
"""

# why: Triton reads a parameter's `tl.constexpr` annotation at runtime to compile it as a constant, which pyright can't
# read as a type on a module loaded through importlib, and a name a constexpr branch binds is read under the same
# constant later, which pyright reads as possibly unbound; the module holds only the two kernels and their helpers
# pyright: reportInvalidTypeForm=false, reportPossiblyUnboundVariable=false

import importlib
import math

triton = importlib.import_module("triton")
tl = importlib.import_module("triton.language")

# why: the scores run in log2 units, so the sink logit, in the scores' natural units, is scaled by log2(e) to join them
LOG2E = tl.constexpr(math.log2(math.e))
NEG_INF = tl.constexpr(float("-inf"))
# why: the frame's keys are turned in registers, so they go 16 at a time, tl.dot's smallest edge, which keeps the
# rotation's fp32 temporaries in registers at every tile
FRAME_KEYS = tl.constexpr(16)
# why: a merge program reads every segment's sums of this many value dims of one row and query head, so a frame's
# merge runs on four programs a head and query row, enough to read the sums on every SM at once
MERGE_DIMS = tl.constexpr(32)


@triton.jit
def _rounded(x):
    """x in fp32 rounded to bf16 and back, as each bf16 operation in torch rounds its fp32 result."""
    return x.to(tl.bfloat16).to(tl.float32)


@triton.jit
def _turned(rows_at, positions, live, cos, sin, cos_stride, ROTARY: tl.constexpr):
    """The first ROTARY dims of the bf16 heads that start at `rows_at` [R] pointers, turned by rotate-half at each
    row's position [R]: x cos + rotate_half(x) sin, each product and the sum rounded to bf16, [R, ROTARY] bf16."""
    dims = tl.arange(0, ROTARY)
    partner = (dims + ROTARY // 2) % ROTARY
    sign = tl.where(dims < ROTARY // 2, -1.0, 1.0)
    keep = live[:, None]
    x = tl.load(rows_at[:, None] + dims[None, :], mask=keep, other=0.0).to(tl.float32)
    other = tl.load(rows_at[:, None] + partner[None, :], mask=keep, other=0.0).to(tl.float32)
    table = positions[:, None] * cos_stride + dims[None, :]
    c = tl.load(cos + table, mask=keep, other=0.0).to(tl.float32)
    s = tl.load(sin + table, mask=keep, other=0.0).to(tl.float32)
    return (_rounded(x * c) + sign[None, :] * _rounded(other * s)).to(tl.bfloat16)


@triton.jit
def _absorb(acc, top, total, scores, values):
    """One block of keys folded into each row's running softmax: `scores` [M, N] fp32 in log2 units, -inf where the
    row doesn't see the key, `values` [N, V] bf16; `top` the row's running maximum, `total` its sum of exponentials
    and `acc` [M, V] its fp32 sum of probabilities times values, all relative to `top`."""
    new_top = tl.maximum(top, tl.max(scores, 1))
    shift = tl.where(new_top == NEG_INF, 0.0, new_top)
    fade = tl.exp2(top - shift)
    probabilities = tl.exp2(scores - shift[:, None])
    total = total * fade + tl.sum(probabilities, 1)
    acc = tl.dot(probabilities.to(tl.bfloat16), values, acc * fade[:, None])
    return acc, new_top, total


@triton.jit
def _scores(q_turned, q_kept, k_turned, k_kept, qk_scale):
    """q . k for each packed row and key, [M, N] fp32 in log2 units: the turned dims' product and the kept dims'."""
    product = tl.dot(q_turned, tl.trans(k_turned))
    return tl.dot(q_kept, tl.trans(k_kept), product) * qk_scale


@triton.jit
def _scale(top, total, sink, head, live, HAS_SINK: tl.constexpr):
    """Each packed row's factor [M] fp32 from its sums to its output, one over its denominator, with the head's sink
    logit in the denominator when given: `top` is the row's maximum in log2 units, `total` its sum of exponentials
    relative to it."""
    scale = 1.0 / total
    if HAS_SINK:
        logit = tl.load(sink + head, mask=live, other=0.0).to(tl.float32) * LOG2E
        joined = tl.maximum(top, logit)
        fade = tl.exp2(top - joined)
        scale = fade / (total * fade + tl.exp2(logit - joined))
    return scale


@triton.jit
def _store_rows(
    out, rows_out, head, row, live, start, HEADS: tl.constexpr, V_HEAD_DIM: tl.constexpr, WIDTH: tl.constexpr
):
    """Each live packed row's `rows_out` [M, WIDTH] fp32 written in bf16 to `out` [rows, HEADS, V_HEAD_DIM] at its
    dims from `start`."""
    dims = start + tl.arange(0, WIDTH)
    at = out + (row * HEADS + head)[:, None] * V_HEAD_DIM + dims[None, :]
    tl.store(at, rows_out.to(tl.bfloat16), mask=live[:, None])


@triton.jit
def attend_kernel(  # noqa: PLR0915  # why: the kernel's body is one program's whole pass, prologue to its sums
    fused,
    cos,
    sin,
    positions,
    keys,
    values,
    sink,
    out,
    partial,
    stats,
    rows,
    fused_stride,
    cos_stride,
    key_stride,
    value_stride,
    value_scale,
    qk_scale,
    window,
    ring,
    HEADS: tl.constexpr,
    GROUP: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    V_HEAD_DIM: tl.constexpr,
    ROTARY: tl.constexpr,
    CHUNK: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SEGMENTS: tl.constexpr,
    WINDOWED: tl.constexpr,
    WRAP: tl.constexpr,
    HAS_SINK: tl.constexpr,
):
    """One program: key-value head `program_id(0)`, packed-row tile `program_id(1)`, context segment `program_id(2)`.
    `fused` [rows, kv_heads x CHUNK] bf16, each key-value head's chunk its GROUP query heads, its key and its value;
    `positions` [rows] int64, consecutive and ascending; `keys` [slots, kv_heads, HEAD_DIM] and `values` [slots,
    kv_heads, V_HEAD_DIM] bf16, a position's row at its index, or at its index modulo `ring` when WRAP."""
    kv_head = tl.program_id(0)
    tile = tl.program_id(1)
    segment = tl.program_id(2)
    KEPT: tl.constexpr = HEAD_DIM - ROTARY
    ROWS_PER_TILE: tl.constexpr = BLOCK_M // GROUP
    packed = tile * BLOCK_M + tl.arange(0, BLOCK_M)
    row = packed // GROUP
    live = row < rows
    head = kv_head * GROUP + packed % GROUP
    # why: positions fit in int32, and int32 offsets halve the registers each element's address takes
    at = tl.load(positions + row, mask=live, other=0).to(tl.int32)
    first = tl.load(positions).to(tl.int32)
    first_row = tile * ROWS_PER_TILE
    last_row = tl.minimum(rows, first_row + ROWS_PER_TILE) - 1
    turned = tl.arange(0, ROTARY)
    kept = tl.arange(0, KEPT)
    dims = tl.arange(0, V_HEAD_DIM)

    q_at = fused + row * fused_stride + kv_head * CHUNK + (packed % GROUP) * HEAD_DIM
    q_turned = _turned(q_at, at, live, cos, sin, cos_stride, ROTARY)
    q_kept = tl.load(q_at[:, None] + ROTARY + kept[None, :], mask=live[:, None], other=0.0)

    top = tl.full([BLOCK_M], NEG_INF, tl.float32)
    total = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, V_HEAD_DIM], tl.float32)

    # why: the context, the positions before the frame's first that the tile's rows can see, is cut into SEGMENTS runs
    # of whole blocks from the frame's first position on the device, so one captured graph serves every context
    lowest = tl.maximum(first + first_row - window + 1, 0) if WINDOWED else first * 0
    blocks = tl.cdiv(tl.maximum(first - lowest, 0), BLOCK_N)
    per = tl.cdiv(blocks, SEGMENTS)
    for block in range(segment * per, tl.minimum(segment * per + per, blocks)):
        key_at = lowest + block * BLOCK_N + tl.arange(0, BLOCK_N)
        held = key_at < first
        slot = key_at % ring if WRAP else key_at
        k_at = keys + slot * key_stride + kv_head * HEAD_DIM
        k_turned = tl.load(k_at[:, None] + turned[None, :], mask=held[:, None], other=0.0)
        k_kept = tl.load(k_at[:, None] + ROTARY + kept[None, :], mask=held[:, None], other=0.0)
        v = tl.load(
            values + slot[:, None] * value_stride + kv_head * V_HEAD_DIM + dims[None, :], mask=held[:, None], other=0.0
        )
        seen = held[None, :] & live[:, None]
        if WINDOWED:
            seen &= key_at[None, :] > at[:, None] - window
        scores = tl.where(seen, _scores(q_turned, q_kept, k_turned, k_kept, qk_scale), NEG_INF)
        acc, top, total = _absorb(acc, top, total, scores, v)

    # why: the frame's own keys are turned from the fused rows here rather than read back from the cache, so no program
    # reads a cache row another one writes in this launch; each row sees them under its causal bound
    if segment == SEGMENTS - 1:
        writer = tile == tl.num_programs(1) - 1
        for start in range(0, last_row + 1, FRAME_KEYS):
            frame_row = start + tl.arange(0, FRAME_KEYS)
            fresh = frame_row <= last_row
            key_at = tl.load(positions + frame_row, mask=fresh, other=0).to(tl.int32)
            k_at = fused + frame_row * fused_stride + kv_head * CHUNK + GROUP * HEAD_DIM
            k_turned = _turned(k_at, key_at, fresh, cos, sin, cos_stride, ROTARY)
            k_kept = tl.load(k_at[:, None] + ROTARY + kept[None, :], mask=fresh[:, None], other=0.0)
            raw = tl.load(k_at[:, None] + HEAD_DIM + dims[None, :], mask=fresh[:, None], other=0.0)
            v = (raw.to(tl.float32) * value_scale).to(tl.bfloat16)
            slot = key_at % ring if WRAP else key_at
            stored = (fresh & writer)[:, None]
            cached = keys + slot * key_stride + kv_head * HEAD_DIM
            tl.store(cached[:, None] + turned[None, :], k_turned, mask=stored)
            tl.store(cached[:, None] + ROTARY + kept[None, :], k_kept, mask=stored)
            tl.store(values + slot[:, None] * value_stride + kv_head * V_HEAD_DIM + dims[None, :], v, mask=stored)
            seen = fresh[None, :] & live[:, None] & (key_at[None, :] <= at[:, None])
            if WINDOWED:
                seen &= key_at[None, :] > at[:, None] - window
            scores = tl.where(seen, _scores(q_turned, q_kept, k_turned, k_kept, qk_scale), NEG_INF)
            acc, top, total = _absorb(acc, top, total, scores, v)

    if SEGMENTS == 1:
        scale = _scale(top, total, sink, head, live, HAS_SINK)
        _store_rows(out, acc * scale[:, None], head, row, live, 0, HEADS, V_HEAD_DIM, V_HEAD_DIM)
    else:
        mine = (row * HEADS + head) * SEGMENTS + segment
        tl.store(partial + mine[:, None] * V_HEAD_DIM + dims[None, :], acc, mask=live[:, None])
        tl.store(stats + 2 * mine, top, mask=live)
        tl.store(stats + 2 * mine + 1, total, mask=live)


@triton.jit
def merge_kernel(
    partial,
    stats,
    sink,
    out,
    HEADS: tl.constexpr,
    V_HEAD_DIM: tl.constexpr,
    SEGMENTS: tl.constexpr,
    SEGMENTS_POW2: tl.constexpr,
    HAS_SINK: tl.constexpr,
):
    """One program: frame row `program_id(0)`, query head `program_id(1)`, value dims `program_id(2)` x MERGE_DIMS
    onward. Its segments' fp32 sums from `partial` [rows x HEADS x SEGMENTS, V_HEAD_DIM] and their (maximum, sum of
    exponentials) from `stats`, rescaled to their largest maximum and summed over the segments, times one over the
    row's denominator, the head's sink logit in it when given, written in bf16 to `out` [rows, HEADS, V_HEAD_DIM]. A
    segment with no keys holds a maximum of -inf and weighs nothing; the segment holding the row's own position always
    has a key, so the largest maximum is finite."""
    row = tl.program_id(0)
    head = tl.program_id(1)
    dims = tl.program_id(2) * MERGE_DIMS + tl.arange(0, MERGE_DIMS)
    parts = tl.arange(0, SEGMENTS_POW2)
    present = parts < SEGMENTS
    entries = (row * HEADS + head) * SEGMENTS + parts
    tops = tl.load(stats + 2 * entries, mask=present, other=NEG_INF)
    sums = tl.load(stats + 2 * entries + 1, mask=present, other=0.0)
    top = tl.max(tops, 0)
    weights = tl.exp2(tops - top)
    # why: `_scale` masks the sink's load by its rows' liveness; this program's one row is live
    scale = _scale(top, tl.sum(sums * weights, 0), sink, head, head < HEADS, HAS_SINK)
    pieces = tl.load(partial + entries[:, None] * V_HEAD_DIM + dims[None, :], mask=present[:, None], other=0.0)
    merged = tl.sum(pieces * weights[:, None], 0) * scale
    tl.store(out + (row * HEADS + head) * V_HEAD_DIM + dims, merged.to(tl.bfloat16))
