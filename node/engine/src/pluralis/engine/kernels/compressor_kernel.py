"""DeepSeek V4's gated-pooling compressor on a CUDA device in two Triton launches a frame: one writes the frame's rows
with the APE added, every frame, and one compresses the windows that close in the frame, one program a window.

Precedent: `Compressor.forward` in DeepSeek's `inference/model.py` (MIT), the operations of its decode branch in its
order, and the engine's chain that runs them a frame at a time (`plugins/deepseek_v4/compressor.py`, `write_rows`,
`pool` and `_compress`), which these two launches replace. SGLang 0.5.23's V4 compressor
(`kernels/jit/csrc/deepseek_v4/c4_v2.cuh`, `c128_v2.cuh` and `fused_norm_rope_v2.cuh`, Apache-2.0) fuses the same
steps across two kernels; this file takes the mechanism, not its code. A compression program reads each row of its
window once: the ratio's rows, or at the overlap ratio the earlier window's first half and the current window's second
half, in chunks of CHUNK rows, with the softmax over the window taken online (the running largest score, the running
sum of exponentials and the running weighted sum of keys, each rescaled when the largest score grows), so the pooled
entry is the fp32 sum the reference takes in another order. It then rounds the entry to bf16, normalises it
(`row_math.rms_norm_row`) and rounds it to bf16, rotates the last `rope` values at the position the window's last
`ratio` rows start at in fp32 and rounds to bf16, and stores it in the state's format:

- FP8_PAGES: the fp8 attention state's 584-byte row (`fp8_ds_mla_kernel`): the 448 non-rotary values in seven blocks
  of 64 as e4m3 codes under each block's power-of-two scale, its largest magnitude floored at 1e-4 over 448 as
  `act_quant` takes it, the 64 rotary values in bf16 and the seven scale exponents in the page's footer, at row
  `offset` + end // ratio.
- FP8_SIMULATED: a bf16 entry whose non-rotary values are fp8 e4m3-simulated in blocks of 64 by the same rule
  (`act_quant` in place), at entry end // ratio.
- FP4_ROTATED: the indexer's bf16 entry, Hadamard-rotated in fp32 and rounded to bf16, then e2m1-simulated in blocks of
  32 under power-of-two scales over 6 (`fp4_simulate`), at entry end // ratio.

No value is stored, read or computed in a narrower format than the reference's: fp32 rows, scores, softmax and sums,
bf16 at the reference's three roundings, and the reference's quantisers. The rows a call writes are distinct, as the
state's row scatter takes them, and each window's entry has one program, so no two programs store to one place and no
sum takes atomics. A frame's later rows are written before its windows pool, as the engine's chain writes them, and a
window reads only rows at or before its end.
"""

# why: Triton reads a parameter's `tl.constexpr` annotation at runtime to compile it as a constant, which pyright
# can't read as a type
# pyright: reportInvalidTypeForm=false

from typing import Final

import torch
import triton
import triton.language as tl
from torch import Tensor

from pluralis.engine.kernels import row_math

# units: the entry stores, by the state each writes (`compress`'s mode)
FP8_PAGES: Final = 0
FP8_SIMULATED: Final = 1
FP4_ROTATED: Final = 2
# units: columns a row-write program copies; window rows a compression program reads at once
WRITE_BLOCK: Final = 256
CHUNK: Final = 8
# why: Triton reads only constexpr globals inside a kernel
# units: rows a page holds; values a row has before its rotary part; bytes of a row's data and of its footer
PAGE_ROWS = tl.constexpr(64)
NOPE = tl.constexpr(448)
ROW_DATA = tl.constexpr(576)
ROW_FOOTER = tl.constexpr(8)
# why: e2m1's largest magnitude and `fp4_simulate`'s floor under a block's largest magnitude, the smallest normal fp32
# times 6
FP4_MAX = tl.constexpr(6.0)
FP4_AMAX_FLOOR = tl.constexpr(6.0 * 2.0**-126)
# units: values a scale covers, for the fp8 entries and for the indexer's fp4 entries
FP8_BLOCK = tl.constexpr(64)
FP4_BLOCK = tl.constexpr(32)
WARPS: Final = 8


@triton.jit
def _write_rows(  # noqa: PLR0913, PLR0917  # why: Triton passes a kernel's tensors and sizes as its arguments
    kv,
    score,
    kv_stride,
    score_stride,
    positions,
    ape,
    kv_rows,
    score_rows,
    ROWS: tl.constexpr,
    RATIO: tl.constexpr,
    COLS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    columns = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    inside = columns < COLS
    position = tl.load(positions + row)
    slot = position % ROWS
    tl.store(kv_rows + slot * COLS + columns, tl.load(kv + row * kv_stride + columns, mask=inside), mask=inside)
    added = tl.load(score + row * score_stride + columns, mask=inside) + tl.load(
        ape + (position % RATIO) * COLS + columns, mask=inside
    ).to(tl.float32)
    tl.store(score_rows + slot * COLS + columns, added, mask=inside)


@triton.jit
def _pooled(  # noqa: PLR0913, PLR0917  # why: Triton passes a kernel's tensors and sizes as its arguments
    kv_rows,
    score_rows,
    first,
    ROWS: tl.constexpr,
    RATIO: tl.constexpr,
    OVERLAP: tl.constexpr,
    HEAD: tl.constexpr,
    CHUNK: tl.constexpr,
):
    """The window's softmax-weighted sum of keys [HEAD] in fp32, its rows read once, the softmax taken online."""
    cols: tl.constexpr = HEAD * (1 + OVERLAP)
    length: tl.constexpr = RATIO * (1 + OVERLAP)
    values = tl.arange(0, HEAD)
    peak = tl.full([HEAD], float("-inf"), tl.float32)
    total = tl.zeros([HEAD], tl.float32)
    weighted = tl.zeros([HEAD], tl.float32)
    for start in tl.static_range(0, length, CHUNK):
        index = start + tl.arange(0, CHUNK)
        if OVERLAP:
            earlier = index < RATIO
            position = first - RATIO + index
            column = tl.where(earlier, 0, HEAD)
        else:
            position = first + index
            column = tl.zeros([CHUNK], tl.int32)
        # why: before position ratio the earlier window's rows wrap to the end of the rows, as torch's % wraps them
        slot = ((position % ROWS) + ROWS) % ROWS
        offsets = slot[:, None] * cols + column[:, None] + values[None, :]
        keys = tl.load(kv_rows + offsets)
        scores = tl.load(score_rows + offsets)
        grown = tl.maximum(peak, tl.max(scores, axis=0))
        # why: the first chunk's running values are empty, and exp(-inf - -inf) would be nan
        rescale = tl.where(peak == float("-inf"), 0.0, tl.exp(peak - grown))
        weights = tl.exp(scores - grown[None, :])
        total = total * rescale + tl.sum(weights, axis=0)
        weighted = weighted * rescale + tl.sum(weights * keys, axis=0)
        peak = grown
    return weighted / total


@triton.jit
def _rotated(entry, rope, first, HEAD: tl.constexpr, ROPE: tl.constexpr):
    """The entry [HEAD] fp32 with its last ROPE values rotated pair by pair at row `first` of the table [P, ROPE]
    (complex64 as fp32 pairs), in fp32."""
    real, imag = tl.split(tl.reshape(entry, (HEAD // 2, 2)))
    pair = tl.arange(0, HEAD // 2) - (HEAD - ROPE) // 2
    rotated = pair >= 0
    cos = tl.load(rope + first * ROPE + 2 * pair, mask=rotated, other=1.0)
    sin = tl.load(rope + first * ROPE + 2 * pair + 1, mask=rotated, other=0.0)
    return tl.reshape(tl.join(real * cos - imag * sin, real * sin + imag * cos), (HEAD,))


@triton.jit
def _fp8_store(entry, pages, target, HEAD: tl.constexpr):
    """The rotated bf16 entry [HEAD] (as fp32) into row `target` of the fp8 pages, as `fp8_ds_mla_kernel` writes it."""
    blocks: tl.constexpr = HEAD // FP8_BLOCK
    page = pages + (target // PAGE_ROWS) * (PAGE_ROWS * (ROW_DATA + ROW_FOOTER))
    slot = target % PAGE_ROWS
    block = tl.arange(0, blocks)
    within = tl.arange(0, FP8_BLOCK)
    nope = block < NOPE // FP8_BLOCK
    values = tl.reshape(entry, (blocks, FP8_BLOCK))
    codes, exponent = row_math.e4m3_groups(values)
    data = page + slot * ROW_DATA
    offsets = block[:, None] * FP8_BLOCK + within[None, :]
    tl.store(data + offsets, codes.to(tl.uint8, bitcast=True), mask=nope[:, None])
    rope = (data + NOPE).to(tl.pointer_type(tl.bfloat16)) + (offsets - NOPE)
    tl.store(rope, values.to(tl.bfloat16), mask=~nope[:, None])
    footer = page + PAGE_ROWS * ROW_DATA + slot * ROW_FOOTER
    tl.store(footer + block, tl.where(nope, exponent, 0).to(tl.uint8))


@triton.jit
def _fp8_simulated(entry, HEAD: tl.constexpr):
    """The entry [HEAD] (bf16 values as fp32) with its non-rotary values fp8-simulated by `act_quant`'s rule."""
    blocks: tl.constexpr = HEAD // FP8_BLOCK
    values = tl.reshape(entry, (blocks, FP8_BLOCK))
    codes, exponent = row_math.e4m3_groups(values)
    simulated = codes.to(tl.float32) * row_math.exponent_scale(exponent)[:, None]
    nope = (tl.arange(0, blocks) < NOPE // FP8_BLOCK)[:, None]
    return tl.reshape(tl.where(nope, simulated, values), (HEAD,))


@triton.jit
def _fp4_simulated(entry, HEAD: tl.constexpr, SCALE: tl.constexpr):
    """The entry [HEAD] (bf16 values as fp32) Hadamard-rotated, rounded to bf16 and fp4-simulated."""
    rotated = row_math.hadamard_row(entry, HEAD, SCALE).to(tl.bfloat16).to(tl.float32)
    values = tl.reshape(rotated, (HEAD // FP4_BLOCK, FP4_BLOCK))
    amax = tl.maximum(tl.max(tl.abs(values), axis=1), FP4_AMAX_FLOOR)
    exponent = row_math.scale_exponent(amax, FP4_MAX)
    quantised = tl.clamp(values * row_math.exponent_inverse(exponent)[:, None], -FP4_MAX, FP4_MAX)
    grid = row_math.e2m1_round(tl.abs(quantised))
    signed = tl.where(quantised < 0, -grid, grid)
    return tl.reshape(signed * row_math.exponent_scale(exponent)[:, None], (HEAD,))


@triton.jit
def _compress(  # noqa: PLR0913, PLR0917  # why: Triton passes a kernel's tensors and sizes as its arguments
    ends,
    ends_stride,
    kv_rows,
    score_rows,
    norm,
    rope,
    entries,
    offset,
    eps,
    ROWS: tl.constexpr,
    RATIO: tl.constexpr,
    OVERLAP: tl.constexpr,
    HEAD: tl.constexpr,
    ROPE: tl.constexpr,
    MODE: tl.constexpr,
    HADAMARD_SCALE: tl.constexpr,
    CHUNK: tl.constexpr,
):
    end = tl.load(ends + tl.program_id(0) * ends_stride)
    first = end + 1 - RATIO
    pooled = _pooled(kv_rows, score_rows, first, ROWS, RATIO, OVERLAP, HEAD, CHUNK)
    pooled = pooled.to(tl.bfloat16).to(tl.float32)
    weight = tl.load(norm + tl.arange(0, HEAD)).to(tl.float32)
    normed = row_math.rms_norm_row(pooled, weight, eps, HEAD).to(tl.bfloat16).to(tl.float32)
    entry = _rotated(normed, rope, first, HEAD, ROPE).to(tl.bfloat16).to(tl.float32)
    target = end // RATIO
    if MODE == 0:
        _fp8_store(entry, entries, target + offset, HEAD)
    else:
        if MODE == 1:  # noqa: SIM108  # why: Triton compiles a constexpr branch, and its ternary of two calls is untested
            stored = _fp8_simulated(entry, HEAD)
        else:
            stored = _fp4_simulated(entry, HEAD, HADAMARD_SCALE)
        tl.store(entries + target * HEAD + tl.arange(0, HEAD), stored.to(tl.bfloat16))


def write_rows(kv: Tensor, score: Tensor, positions: Tensor, ape: Tensor, kv_rows: Tensor, score_rows: Tensor) -> None:
    """Write the frame's key rows kv and gate scores score [1, s, cols] fp32 (dense in their last dim, any row stride)
    at `positions` [s] int64 (contiguous, distinct modulo the rows) into kv_rows and score_rows [1, rows, cols] fp32,
    row `p % rows` for position p, each score plus APE row `p % ratio` of ape [ratio, cols], in one launch."""
    count, cols = kv.size(1), kv.size(2)
    _write_rows[(count, triton.cdiv(cols, WRITE_BLOCK))](
        kv,
        score,
        kv.stride(1),
        score.stride(1),
        positions,
        ape,
        kv_rows,
        score_rows,
        ROWS=kv_rows.size(1),
        RATIO=ape.size(0),
        COLS=cols,
        BLOCK=WRITE_BLOCK,
    )


def compress(  # noqa: PLR0913  # why: the windows, the two row stores, the norm, the rope table and the store
    ends: Tensor,
    kv_rows: Tensor,
    score_rows: Tensor,
    norm: Tensor,
    rope: Tensor,
    entries: Tensor,
    *,
    ratio: int,
    rope_dim: int,
    eps: float,
    mode: int,
    offset: int = 0,
) -> None:
    """Compress each window closing at one of `ends` [n] int64 (any stride) from kv_rows and score_rows [1, rows,
    cols] fp32, normalise it by norm [head_dim], rotate its last `rope_dim` values by rope [P, rope_dim / 2]
    complex64 and store it in `entries` by `mode`: the fp8 pages [pages, 64, 584] uint8 at row `offset` + end //
    ratio, or entries [1, windows, head_dim] bf16 at entry end // ratio, in one launch of one program a window."""
    head = norm.size(0)
    overlap = kv_rows.size(2) == 2 * head
    _compress[(ends.size(0),)](
        ends,
        ends.stride(0),
        kv_rows,
        score_rows,
        norm,
        torch.view_as_real(rope),
        entries,
        offset,
        eps,
        ROWS=kv_rows.size(1),
        RATIO=ratio,
        OVERLAP=overlap,
        HEAD=head,
        ROPE=rope_dim,
        MODE=mode,
        HADAMARD_SCALE=head**-0.5,
        CHUNK=CHUNK,
        num_warps=WARPS,
    )
