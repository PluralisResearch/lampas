"""A decoder layer's RMSNorm on a CUDA device, with the residual add before it and the FP8 E4M3 quantisation of its
rows after it, in one Triton launch; and a sigmoid mixture-of-experts router over a frame of any width, in two: the
gate's logits, then each row's sigmoid scores, its top k by score plus the correction bias, and their weights
renormalised. `mimo_layer` launches both.

Written from Xiaomi's MiMo-V2 reference (`MiMoV2RMSNorm` and `MiMoV2MoEGate.forward` in `modeling_mimo_v2.py`, revision
73875d00, Apache-2.0) and the decoder layer's add before its second norm. Each value is rounded where the reference
rounds it: the residual stream to bf16 after the add, the normalised row to bf16 before the weight, the weighted row to
bf16; the sum of squares, the logits and the routing weights stay in fp32. The quantiser is `reference.fp8_quant`'s, as
`act_quant` chooses a scale: each block of 128 values' largest magnitude floored at `FP8_AMAX_FLOOR`, times the fp32
reciprocal of 448, rounded up to a power of two for E8M0 scales, and each value divided by its scale, clamped and
rounded to E4M3, ties to even.

The norm. A decode frame holds a few rows, and one program a row would run each row's 6,144 values through one SM while
the others idle. So a row is split into slices of whole blocks, a program a slice: each program reads its whole row to
sum the squares, which after the first program's read comes from L2, then normalises, weights, quantises and writes
only its slice. Every program of a row sums in the same order, so they agree on the row's scale bit for bit. A wide
frame fills the SMs with rows alone and takes one program a row; where one tile holds the row, it reads the row once.
`NORM_TILES` holds the slices by frame width, chosen by the bake-off's sweep.

The router. A call reads the whole gate, 384 x 6,144 bf16 (4.7 MB) on MiMo-V2.6-Pro-RL, from DRAM, so the logits are
split over experts and over the hidden width until every SM reads a share, and the products run on the tensor cores in
fp32, which holds each bf16 product exactly. Each step's products are added to the split's sum by an fp32 add rounded
to nearest, not chained in the tensor cores' accumulator, whose error grows with the chain's length. Each split writes
its fp32 partial sums, and the select kernel adds them in split order, one program a row, so a call's bits don't
depend on which program finishes first. `ROUTER_TILES` holds the splits by frame width. Unverified: ties in the biased
score go to the lowest expert id, as a stable sort orders them.

Each row's result depends only on its own inputs and the call's width, so no later row of a frame changes an earlier
one's bits (DRAFTS-1), and two calls on the same inputs give the same bits (REPEAT). This module imports Triton at
module scope; `mimo_layer` imports it at the first call on a CUDA device or at bind.
"""

# why: Triton reads a kernel's `tl.constexpr` annotations as runtime objects of a module imported through importlib,
# which pyright cannot read as types; the module holds the kernels and their launches
# pyright: reportInvalidTypeForm=false

import importlib
import math
from dataclasses import dataclass
from typing import Final

import torch
from torch import Tensor

from pluralis.engine.kernels.reference import FP8_AMAX_FLOOR, FP8_MAX, MANTISSA_BITS

triton = importlib.import_module("triton")
tl = importlib.import_module("triton.language")
libdevice = importlib.import_module("triton.language.extra.libdevice")

# why: Triton reads a module's names inside a kernel only as constexprs; a bf16 value is an fp32's upper 16 bits, and
# an fp32 whose magnitude bits pass +inf's is a NaN
BF16_SHIFT: Final = tl.constexpr(16)
INFINITY_BITS: Final = tl.constexpr(0x7F800000)
MANTISSA: Final = tl.constexpr(MANTISSA_BITS)
# why: the router's pick key, an fp32 score's bits mapped to an int32 of the same order in its upper half and the
# expert id's complement in its lower half; an expert already picked takes the lowest int64
SIGN_SHIFT: Final = tl.constexpr(31)
MAGNITUDE: Final = tl.constexpr(0x7FFFFFFF)
KEY_SHIFT: Final = tl.constexpr(32)
LOW_HALF: Final = tl.constexpr(0xFFFFFFFF)
UNPICKED: Final = tl.constexpr(-(1 << 63))


@dataclass(frozen=True, slots=True, kw_only=True)
class NormTile:
    """How a norm call splits its rows: `blocks` blocks of 128 values a step, and `steps` steps a program, so a row
    takes ceil(blocks a row / (blocks x steps)) programs; `warps` a program. A step that holds the whole row reads it
    once."""

    blocks: int
    steps: int
    warps: int


@dataclass(frozen=True, slots=True, kw_only=True)
class RouterTile:
    """How a router call splits the gate's product: `rows` x `experts` logits a program over a split of the hidden
    width in steps of `depth`, `splits` splits, `warps` and `stages` (Triton's pipelined loads) a program; and
    `select_warps` for each row's selection."""

    rows: int
    experts: int
    depth: int
    splits: int
    warps: int
    stages: int
    select_warps: int


# why: by the widest frame each tile serves, the fastest tile of the bake-off's sweep at MiMo-V2.6-Pro-RL's hidden
# width of 6,144; the last entry serves every wider frame. Each router tile splits the hidden width 8 ways, 768 values
# a split, at which MKERNEL-1 holds at 512 rows
NORM_TILES: Final = (
    (16, NormTile(blocks=8, steps=1, warps=8)),
    (128, NormTile(blocks=16, steps=1, warps=8)),
    (1 << 62, NormTile(blocks=16, steps=3, warps=8)),
)
ROUTER_TILES: Final = (
    (16, RouterTile(rows=16, experts=32, depth=256, splits=8, warps=4, stages=3, select_warps=2)),
    (32, RouterTile(rows=32, experts=32, depth=128, splits=8, warps=4, stages=3, select_warps=2)),
    (128, RouterTile(rows=64, experts=64, depth=128, splits=8, warps=4, stages=3, select_warps=2)),
    (1 << 62, RouterTile(rows=64, experts=64, depth=64, splits=8, warps=4, stages=3, select_warps=1)),
)


def norm_tile(rows: int) -> NormTile:
    """The norm's tile for a frame of `rows` rows."""
    return next(tile for widest, tile in NORM_TILES if rows <= widest)


def router_tile(rows: int) -> RouterTile:
    """The router's tile for a frame of `rows` rows."""
    return next(tile for widest, tile in ROUTER_TILES if rows <= widest)


def rms_norm(
    x: Tensor,
    weight: Tensor,
    eps: float,
    residual: Tensor | None,
    *,
    block: int,
    scales: torch.dtype | None,
    tile: NormTile | None = None,
) -> tuple[Tensor, Tensor, Tensor | None, Tensor | None]:
    """x [n, hidden] in bf16, contiguous, hidden a multiple of `block`, plus `residual` [n, hidden] in bf16 when given,
    normalised by its root mean square and times `weight` [hidden] in bf16. Returns the summed rows (x itself without a
    residual), the normed rows in bf16, and, when `scales` names a dtype, the normed rows in E4M3 [n, hidden] with one
    scale a `block` values [n, hidden / block], fp32 for torch.float32 and E8M0 for torch.float8_e8m0fnu."""
    rows, hidden = x.shape
    tile = tile or norm_tile(rows)
    per_row = hidden // block
    chunks = -(-per_row // tile.blocks)
    programs = 1 if tile.blocks >= per_row else -(-chunks // tile.steps)
    summed = x if residual is None else torch.empty_like(x)
    normed = torch.empty_like(x)
    pow2 = scales is torch.float8_e8m0fnu
    values = torch.empty(rows, hidden, dtype=torch.float8_e4m3fn, device=x.device) if scales else None
    # why: E8M0 scales are written as their exponent bytes, since Triton has no E8M0 type
    stored = torch.uint8 if pow2 else torch.float32
    scale_rows = torch.empty(rows, per_row, dtype=stored, device=x.device) if scales else None
    rms_norm_kernel[rows, programs](
        x,
        x if residual is None else residual,
        weight,
        summed,
        normed,
        normed if values is None else values,
        normed if scale_rows is None else scale_rows,
        eps,
        HIDDEN=hidden,
        BLOCK=block,
        BLOCKS=tile.blocks,
        STEPS=tile.steps,
        ADD=residual is not None,
        QUANTISE=scales is not None,
        POW2=pow2,
        FP8_LIMIT=FP8_MAX,
        AMAX_FLOOR=FP8_AMAX_FLOOR,
        num_warps=tile.warps,
    )
    if pow2 and scale_rows is not None:
        scale_rows = scale_rows.view(torch.float8_e8m0fnu)
    return summed, normed, values, scale_rows


def route(
    h: Tensor, gate: Tensor, bias: Tensor, picks: int, *, guard: float, tile: RouterTile | None = None
) -> tuple[Tensor, Tensor]:
    """Each of h's rows [n, hidden] in bf16, contiguous, routed by `gate` [experts, hidden] in bf16, contiguous: the
    sigmoid of its fp32 logits, the `picks` experts of the highest score plus `bias` [experts] in fp32, best first,
    [n, picks] int64, and their scores [n, picks] in fp32, each over the picks' sum plus `guard` when `picks` is 2 or
    more and as it is for 1."""
    rows, hidden = h.shape
    experts = gate.size(0)
    tile = tile or router_tile(rows)
    # why: every split covers whole steps of the hidden width, so no load needs a mask along it
    depth = math.gcd(tile.depth, hidden)
    splits = tile.splits
    while splits > 1 and hidden % (splits * depth):
        splits //= 2
    partial = torch.empty(splits, rows, experts, dtype=torch.float32, device=h.device)
    grid = (triton.cdiv(rows, tile.rows), triton.cdiv(experts, tile.experts), splits)
    router_logits_kernel[grid](
        h,
        gate,
        partial,
        rows,
        HIDDEN=hidden,
        EXPERTS=experts,
        ROWS=tile.rows,
        COLUMNS=tile.experts,
        DEPTH=depth,
        SPLIT=hidden // splits,
        num_warps=tile.warps,
        num_stages=tile.stages,
    )
    ids = torch.empty(rows, picks, dtype=torch.int64, device=h.device)
    weights = torch.empty(rows, picks, dtype=torch.float32, device=h.device)
    router_select_kernel[(rows,)](
        partial,
        bias,
        ids,
        weights,
        rows,
        guard,
        EXPERTS=experts,
        LANES=triton.next_power_of_2(experts),
        SPLITS=splits,
        PICKS=picks,
        PICK_LANES=triton.next_power_of_2(picks),
        RENORMALISE=picks > 1,
        num_warps=tile.select_warps,
    )
    return ids, weights


@triton.jit
def _bf16_rounded(x):
    """fp32 `x` rounded to the nearest bf16, ties to even, kept in fp32, through its bits, so the compiler can't fold
    the rounding away as it may a float round trip: 0x7FFF plus the kept half's last bit carries into the kept half
    exactly when the dropped half is past its midpoint, or at it with the kept half odd, and the dropped half is then
    cleared. A NaN passes as it is, as a bf16 cast keeps it: the GPU's NaN, 0x7FFFFFFF, would carry into the sign bit
    and come out as -0.0."""
    bits = x.to(tl.uint32, bitcast=True)
    carried = bits + 0x7FFF + ((bits >> BF16_SHIFT) & 1)
    rounded = ((carried >> BF16_SHIFT) << BF16_SHIFT).to(tl.float32, bitcast=True)
    return tl.where((bits & MAGNITUDE) > INFINITY_BITS, x, rounded)


@triton.jit
def _power_of_two_above(x):
    """The power of two at or above each positive normal fp32 in `x`: a full mantissa added carries into the exponent
    exactly when a mantissa bit is set, and the mantissa is then cleared."""
    bits = x.to(tl.uint32, bitcast=True) + ((1 << MANTISSA) - 1)
    return ((bits >> MANTISSA) << MANTISSA).to(tl.float32, bitcast=True)


@triton.jit
def _stream(x_ptr, residual_ptr, at, inside, ADD: tl.constexpr):
    """The residual stream's values at `at` in fp32: x's, or x plus the residual rounded to bf16 when ADD."""
    values = tl.load(x_ptr + at, mask=inside, other=0.0).to(tl.float32)
    if ADD:
        values = _bf16_rounded(values + tl.load(residual_ptr + at, mask=inside, other=0.0).to(tl.float32))
    return values


@triton.jit
def _write_slice(  # noqa: PLR0913, PLR0917  # why: a slice's values, where they go and the switches that shape it
    stream,
    inverse,
    row,
    first_block,
    columns,
    inside,
    weight_ptr,
    summed_ptr,
    normed_ptr,
    values_ptr,
    scales_ptr,
    HIDDEN: tl.constexpr,
    BLOCK: tl.constexpr,
    BLOCKS: tl.constexpr,
    ADD: tl.constexpr,
    QUANTISE: tl.constexpr,
    POW2: tl.constexpr,
    FP8_LIMIT: tl.constexpr,
    AMAX_FLOOR: tl.constexpr,
):
    """One slice's outputs, [BLOCKS, BLOCK] values from block `first_block` of the row: the summed values when ADD, the
    normed values, and with QUANTISE their E4M3 codes and each block's scale, fp32 or, when POW2, E8M0's exponent
    byte."""
    at = row * HIDDEN + columns
    if ADD:
        tl.store(summed_ptr + at, stream.to(tl.bfloat16), mask=inside)
    unit = _bf16_rounded(stream * inverse)
    normed = _bf16_rounded(unit * tl.load(weight_ptr + columns, mask=inside, other=0.0).to(tl.float32))
    tl.store(normed_ptr + at, normed.to(tl.bfloat16), mask=inside)
    if QUANTISE:
        scale = tl.maximum(tl.max(tl.abs(normed), axis=1), AMAX_FLOOR) * (1.0 / FP8_LIMIT)
        if POW2:
            scale = _power_of_two_above(scale)
        codes = tl.clamp(libdevice.div_rn(normed, scale[:, None]), -FP8_LIMIT, FP8_LIMIT)
        tl.store(values_ptr + at, codes.to(tl.float8e4nv), mask=inside)
        blocks = first_block + tl.arange(0, BLOCKS)
        where = row * (HIDDEN // BLOCK) + blocks
        if POW2:
            exponent = (scale.to(tl.uint32, bitcast=True) >> MANTISSA).to(tl.uint8)
            tl.store(scales_ptr + where, exponent, mask=blocks < HIDDEN // BLOCK)
        else:
            tl.store(scales_ptr + where, scale, mask=blocks < HIDDEN // BLOCK)


@triton.jit
def rms_norm_kernel(  # noqa: PLR0913, PLR0917  # why: a kernel's arguments are its launch's pointers, scalars and shapes
    x_ptr,
    residual_ptr,
    weight_ptr,
    summed_ptr,
    normed_ptr,
    values_ptr,
    scales_ptr,
    eps,
    HIDDEN: tl.constexpr,
    BLOCK: tl.constexpr,
    BLOCKS: tl.constexpr,
    STEPS: tl.constexpr,
    ADD: tl.constexpr,
    QUANTISE: tl.constexpr,
    POW2: tl.constexpr,
    FP8_LIMIT: tl.constexpr,
    AMAX_FLOOR: tl.constexpr,
):
    """Program (row, slice): the row's sum of squares over every step of BLOCKS blocks, then STEPS steps of its slice
    written by `_write_slice`; when one step holds the row, the row is read once and the slice is the row."""
    row = tl.program_id(0).to(tl.int64)
    tile = tl.arange(0, BLOCKS)[:, None] * BLOCK + tl.arange(0, BLOCK)[None, :]
    if BLOCKS * BLOCK >= HIDDEN:
        inside = tile < HIDDEN
        stream = _stream(x_ptr, residual_ptr, row * HIDDEN + tile, inside, ADD)
        inverse = libdevice.rsqrt(tl.sum(tl.sum(stream * stream, axis=1), axis=0) / HIDDEN + eps)
        _write_slice(
            stream,
            inverse,
            row,
            0,
            tile,
            inside,
            weight_ptr,
            summed_ptr,
            normed_ptr,
            values_ptr,
            scales_ptr,
            HIDDEN,
            BLOCK,
            BLOCKS,
            ADD,
            QUANTISE,
            POW2,
            FP8_LIMIT,
            AMAX_FLOOR,
        )
    else:
        squares = tl.zeros([BLOCKS, BLOCK], dtype=tl.float32)
        for start in tl.static_range(0, HIDDEN, BLOCKS * BLOCK):
            columns = start + tile
            stream = _stream(x_ptr, residual_ptr, row * HIDDEN + columns, columns < HIDDEN, ADD)
            squares += stream * stream
        inverse = libdevice.rsqrt(tl.sum(tl.sum(squares, axis=1), axis=0) / HIDDEN + eps)
        for step in tl.static_range(STEPS):
            first_block = (tl.program_id(1) * STEPS + step) * BLOCKS
            columns = first_block * BLOCK + tile
            inside = columns < HIDDEN
            stream = _stream(x_ptr, residual_ptr, row * HIDDEN + columns, inside, ADD)
            _write_slice(
                stream,
                inverse,
                row,
                first_block,
                columns,
                inside,
                weight_ptr,
                summed_ptr,
                normed_ptr,
                values_ptr,
                scales_ptr,
                HIDDEN,
                BLOCK,
                BLOCKS,
                ADD,
                QUANTISE,
                POW2,
                FP8_LIMIT,
                AMAX_FLOOR,
            )


@triton.jit
def router_logits_kernel(  # noqa: PLR0913, PLR0917  # why: as rms_norm_kernel's
    h_ptr,
    gate_ptr,
    partial_ptr,
    rows,
    HIDDEN: tl.constexpr,
    EXPERTS: tl.constexpr,
    ROWS: tl.constexpr,
    COLUMNS: tl.constexpr,
    DEPTH: tl.constexpr,
    SPLIT: tl.constexpr,
):
    """Program (rows, experts, split): the logits of ROWS rows of h by COLUMNS experts' gate rows over SPLIT values of
    the hidden width, bf16 products summed in fp32, each DEPTH step's products added to the split's sum by a
    round-to-nearest fp32 add, into partial[split, row, expert]."""
    row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    expert = tl.program_id(1) * COLUMNS + tl.arange(0, COLUMNS)
    split = tl.program_id(2)
    lanes = tl.arange(0, DEPTH)
    sums = tl.zeros([ROWS, COLUMNS], dtype=tl.float32)
    for start in tl.range(split * SPLIT, split * SPLIT + SPLIT, DEPTH):
        h = tl.load(h_ptr + row[:, None] * HIDDEN + (start + lanes)[None, :], mask=row[:, None] < rows, other=0.0)
        g = tl.load(
            gate_ptr + expert[:, None] * HIDDEN + (start + lanes)[None, :], mask=expert[:, None] < EXPERTS, other=0.0
        )
        # why: chained in the tensor cores' accumulator, a split's sum drifts past four times the torch arm's error at
        # 512 rows (MKERNEL-1); an explicit add, which the compiler can't fold back into the chain, holds it there and
        # costs nothing measurable at 1 to 8 rows
        sums = libdevice.add_rn(sums, tl.dot(h, tl.trans(g)))
    at = (split * rows + row[:, None]) * EXPERTS + expert[None, :]
    tl.store(partial_ptr + at, sums, mask=(row[:, None] < rows) & (expert[None, :] < EXPERTS))


@triton.jit
def router_select_kernel(  # noqa: PLR0913, PLR0917  # why: as rms_norm_kernel's
    partial_ptr,
    bias_ptr,
    ids_ptr,
    weights_ptr,
    rows,
    guard,
    EXPERTS: tl.constexpr,
    LANES: tl.constexpr,
    SPLITS: tl.constexpr,
    PICKS: tl.constexpr,
    PICK_LANES: tl.constexpr,
    RENORMALISE: tl.constexpr,
):
    """Program row: its logits, the splits' partial sums added in split order; the sigmoid scores; PICKS times, the
    expert of the highest score plus bias left, the lowest id among equals; their scores, over their sum plus `guard`
    when RENORMALISE. A pick is one max over a key that orders the biased score and then the lower id: the score's
    bits as an int32 of the same order (a negative float's magnitude bits flipped, -0.0 made +0.0 first, since the two
    are equal scores) above the id's complement. The max's lower half gives the pick's id, and its score is a sum over
    the one lane that matched, which the next pick's max doesn't wait on. Unverified: the order among equal scores,
    which no case holds."""
    row = tl.program_id(0)
    expert = tl.arange(0, LANES)
    real = expert < EXPERTS
    logits = tl.load(partial_ptr + row * EXPERTS + expert, mask=real, other=0.0)
    for split in tl.static_range(1, SPLITS):
        logits += tl.load(partial_ptr + (split * rows + row) * EXPERTS + expert, mask=real, other=0.0)
    scores = libdevice.div_rn(1.0, 1.0 + libdevice.exp(-logits))
    choice = tl.where(real, scores + tl.load(bias_ptr + expert, mask=real, other=0.0), float("-inf"))
    bits = tl.where(choice == 0.0, 0.0, choice).to(tl.int32, bitcast=True)
    ordered = bits ^ ((bits >> SIGN_SHIFT) & MAGNITUDE)
    key = (ordered.to(tl.int64) << KEY_SHIFT) | (LANES - 1 - expert).to(tl.int64)
    slot = tl.arange(0, PICK_LANES)
    picked = tl.zeros([PICK_LANES], dtype=tl.int64)
    chosen = tl.zeros([PICK_LANES], dtype=tl.float32)
    for pick in tl.static_range(PICKS):
        best = tl.max(key, axis=0)
        here = key == best
        picked = tl.where(slot == pick, (LANES - 1) - (best & LOW_HALF), picked)
        chosen = tl.where(slot == pick, tl.sum(tl.where(here, scores, 0.0), axis=0), chosen)
        key = tl.where(here, UNPICKED, key)
    if RENORMALISE:
        chosen = libdevice.div_rn(chosen, tl.sum(chosen, axis=0) + guard)
    tl.store(ids_ptr + row * PICKS + slot, picked, mask=slot < PICKS)
    tl.store(weights_ptr + row * PICKS + slot, chosen, mask=slot < PICKS)
