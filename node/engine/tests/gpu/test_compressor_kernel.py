"""V4's fused compressor (`kernels.compressor_kernel`), which `Compressor.write_rows` runs on the gpu lane's card at
the three compressor shapes V4 Flash and V4 Pro share, against the fp64 oracle of DeepSeek's compressor, in the gpu
lane: against the chain it replaces (KERNEL-1), every stored code the oracle's or its neighbour (COMPRESS-1), against
the same rows written one position at a time (MARGIN-1), run twice (REPEAT-1) and with later drafts changed (DRAFTS-1).

Each case writes a frame of 1, 4, 6, 32 or 128 positions whose first closes a window, from position 4,095 of a session
whose earlier rows hold random values, into the state the model's stage holds: V4 Flash's attention compressors into
the fp8 attention state's pages, V4 Pro's into bf16 entries fp8-simulated by `act_quant`'s rule, and either model's
indexer into bf16 entries Hadamard-rotated and fp4-simulated. The oracle takes the rows the path's own projections give
(`compressor.projections`, which `test_frame_margins.py` judges), adds the APE in fp64, pools each closing window by
the softmax of its scores, rounds to bf16 where DeepSeek's reference rounds (the pooled, normed and rotated entry, and
the indexer's Hadamard rotation) and quantises by the reference's rule (`reference.fp8_quant`, `reference.fp4_quant`).
A stored entry is judged dequantised, each quantised element on its format's grid at the oracle's block scale: one a
code from the oracle's is held to its own value, the allowance COMPRESS-1 gives a quantiser, and every other element to
the oracle's. A window pooled from another window's rows, rotated at another position or stored in another window's
slot, or a score given another position's APE row, moves an entry's or a row's error far past the bar, and a value off
the grid or two codes away fails COMPRESS-1; a summation order a few ulps apart stays inside both. Since that allowance
would pass a quantiser that rounds each value one code off, the fused stores' quantisers are also held bit for bit to
the reference's on the same bf16 values.
"""

# why: Triton reads a parameter's `tl.constexpr` annotation at runtime to compile it as a constant, which pyright
# can't read as a type
# pyright: reportInvalidTypeForm=false

import math
from collections import Counter
from dataclasses import dataclass
from functools import partial
from typing import Final

import pytest
import torch
import triton
import triton.language as tl
from torch import Tensor
from torch.profiler import DeviceType, ProfilerActivity, profile

from pluralis.engine.kernels import compressor_kernel, reference, row_math
from pluralis.engine.plugins.deepseek_v4.attention import rope_table
from pluralis.engine.plugins.deepseek_v4.compressor import (
    CHAIN,
    FUSED_KERNEL,
    Compressor,
    bind_compressors,
    projections,
)
from pluralis.engine.plugins.deepseek_v4.config import (
    CONFIGS,
    FLASH_0731_ID,
    FP4_BLOCK,
    KV_QUANT_BLOCK,
    OVERLAP_RATIO,
    PRO_0813_ID,
    PROMPT_CHUNK_MAX,
    TINY,
    keeps_attention_state_in_fp8,
)
from pluralis.engine.plugins.deepseek_v4.state import CompressorState, allocate_layer, require
from pluralis.engine.plugins.deepseek_v4.variants import LayerKey, key, layer_plan
from pluralis.engine.plugins.deepseek_v4.weights import COMPRESSOR_PROJECTIONS, joined_rows
from pluralis.engine.ports import StateDescriptor
from pluralis.testing import fp8_state
from pluralis.testing.drawn_weights import DrawnOnce
from pluralis.testing.reference import first_difference

CUDA: Final = torch.device("cuda", 0)
CPU: Final = torch.device("cpu")
# why: the kernel check, a row's largest error against the fp64 oracle at most four times the reference's, each
# floored at four ulps of the output's dtype at the row's largest oracle value
KERNEL_ERROR_MULTIPLE: Final = 4.0
ERROR_FLOOR_ULPS: Final = 4
# why: one decode position, K + 1 at K = 3 and 5, a 32-position prompt chunk and the widest a stage forms
ROWS: Final = (1, 4, 6, 32, PROMPT_CHUNK_MAX)
# why: the last position of a window at both ratios (4,096 is a multiple of 128), inside a benchmark's 8,192 positions;
# from it a frame of 32 rows or more wraps the ratio-4 compressors' rows
FIRST_END: Final = 4095
# units: drafts a frame verifies at V4's K = 5
DRAFT_LENGTH: Final = 5
KINDS: Final = ("attention-overlap", "attention-plain", "indexer")
MODELS: Final = (FLASH_0731_ID, PRO_0813_ID)
# why: every model, compressor and served row count, the bake-off's cells that adopted the kernels
CASES: Final = tuple(
    pytest.param(model_id, kind, rows, id=f"{model_id}-{kind}-rows-{rows}")
    for model_id in MODELS
    for kind in KINDS
    for rows in ROWS
)
# why: the fused kernels' names in a profiler's record, the row write and the compression
FUSED_LAUNCHES: Final = ("_write_rows", "_compress")
# units: e4m3's largest magnitude; e2m1's magnitudes in code order
E4M3_MAX: Final = 448.0
E2M1_GRID: Final = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
# units: the stores `_stored` runs: V4 Pro's fp8-simulated attention entry, the indexer's rotation alone, and the
# indexer's rotated and fp4-simulated entry; rows of bf16 values each quantiser test takes
FP8_STORE: Final = 0
ROTATION: Final = 1
FP4_STORE: Final = 2
QUANTISED_ROWS: Final = 64


@dataclass(frozen=True, slots=True, kw_only=True)
class Compression:
    """One compressor of a model's layer and a frame for it on one device: the compressor, its state as the model's
    stage holds it with random earlier rows, the frame's rows x [1, s, dim] in bf16, positions and keys, and what the
    oracle reads."""

    compressor: Compressor
    state: CompressorState
    x: Tensor
    positions: Tensor
    keys: tuple[LayerKey, ...]
    weight: Tensor
    ape: Tensor
    norm: Tensor
    rope: Tensor
    ratio: int
    rotate: bool
    rope_dim: int
    eps: float


@dataclass(frozen=True, slots=True, kw_only=True)
class Judged:
    """One path's frame against its oracle: each result's per-row errors (the rows written, kv and score, then the
    stored entries, a row a closing window), and the stored elements neither on the oracle's code nor its
    neighbour's."""

    errors: tuple[Tensor, Tensor, Tensor]
    others: int


def _allocated(device: torch.device, descriptor: StateDescriptor) -> Tensor:
    return torch.full(descriptor.shape, descriptor.fill, dtype=descriptor.dtype, device=device)


def compression(model_id: str, kind: str, rows: int, device: torch.device, *, seed: int = 0) -> Compression:
    """The `kind` compressor of `model_id`'s first layer of its ratio on `device` and a frame of `rows` positions from
    FIRST_END, its random values drawn on the CPU from `seed`, so every device sees the same."""
    config = CONFIGS[model_id]
    rotate = kind == "indexer"
    ratio = max(config.compress_ratios) if kind == "attention-plain" else OVERLAP_RATIO
    layer = config.compress_ratios.index(ratio)
    prefix = f"layers.{layer}.attn.{'indexer.compressor.' if rotate else 'compressor.'}"
    weights = DrawnOnce(config=config, device=device)
    rope = rope_table(config, compressed=True, device=device)
    fp8 = device.type == "cuda" and not rotate and keeps_attention_state_in_fp8(model_id)
    held = allocate_layer(
        config, layer, DRAFT_LENGTH, partial(_allocated, device), prompt_chunk=PROMPT_CHUNK_MAX, fp8=fp8
    )
    state = require(held.indexer if rotate else held.compressor, kind)
    generator = torch.Generator().manual_seed(seed * 1009 + rows * 31 + KINDS.index(kind))
    state.kv_rows.copy_(torch.randn(state.kv_rows.shape, generator=generator))
    state.score_rows.copy_(torch.randn(state.score_rows.shape, generator=generator))
    plan = layer_plan(config, layer)
    weight, _ = joined_rows(weights, tuple(f"{prefix}{name}.weight" for name in COMPRESSOR_PROJECTIONS))
    head_dim = config.index_head_dim if rotate else config.head_dim
    return Compression(
        compressor=Compressor(config, weights, prefix, ratio, head_dim, rotate=rotate, rope=rope),
        state=state,
        x=torch.randn(1, rows, config.dim, generator=generator).bfloat16().to(device),
        positions=torch.arange(FIRST_END, FIRST_END + rows, device=device),
        keys=tuple(key(plan, FIRST_END + row) for row in range(rows)),
        weight=weight,
        ape=weights.tensor(f"{prefix}ape"),
        norm=weights.tensor(f"{prefix}norm.weight"),
        rope=rope,
        ratio=ratio,
        rotate=rotate,
        rope_dim=config.rope_head_dim,
        eps=config.norm_eps,
    )


def write_frame(case: Compression) -> tuple[Tensor, Tensor]:
    """The frame written in one call, as a stage writes it; the kv and score rows its projections gave."""
    case.compressor.write_rows(case.x, case.positions, case.state, case.keys)
    return projections(case.x, case.weight)


def write_alone(case: Compression) -> tuple[Tensor, Tensor]:
    """The frame written one position at a time, as decode steps write it; the kv and score rows each step's
    projection gave."""
    made = []
    for row in range(case.x.size(1)):
        x = case.x[:, row : row + 1]
        case.compressor.write_rows(x, case.positions[row : row + 1], case.state, case.keys[row : row + 1])
        made.append(projections(x, case.weight))
    return torch.cat([kv for kv, _ in made], dim=1), torch.cat([score for _, score in made], dim=1)


def closing_ends(case: Compression) -> Tensor:
    """The positions of the frame at which a window closes, [n] int64."""
    return case.positions[(case.positions + 1) % case.ratio == 0]


def written(case: Compression) -> tuple[Tensor, Tensor, Tensor]:
    """The frame's rows as the state holds them, kv and score [1, s, cols] in fp32, and the entries of the windows that
    close in it as stored, [1, n, head_dim] dequantised to bf16, which holds an e4m3 or e2m1 code times a power of
    two exactly."""
    state = case.state
    slots = case.positions % state.kv_rows.size(1)
    entry = closing_ends(case) // case.ratio
    stored = (
        fp8_state.rows(state.entries, entry + state.first_entry) if state.fp8 else state.entries.index_select(1, entry)
    )
    return state.kv_rows.index_select(1, slots), state.score_rows.index_select(1, slots), stored


def _bf16(x: Tensor) -> Tensor:
    return x.to(torch.bfloat16).double()


def _hadamard64(x: Tensor) -> Tensor:
    """Sylvester's orthonormal Hadamard rotation of x's last dim, a power of two, in fp64."""
    matrix = torch.ones(1, 1, dtype=torch.float64)
    while matrix.size(0) < x.size(-1):
        matrix = torch.cat([torch.cat([matrix, matrix], dim=1), torch.cat([matrix, -matrix], dim=1)])
    return x @ matrix * x.size(-1) ** -0.5


def oracle(case: Compression, rows_before: tuple[Tensor, Tensor], kv: Tensor, score: Tensor) -> dict[str, Tensor]:
    """DeepSeek's compressor in fp64 on the CPU over the state's rows before the frame, `rows_before` (kv and score [R,
    cols]), and the frame's projected rows kv and score [1, s, cols]: the rows it writes, each closing window's entry
    with the reference's bf16 roundings, quantised by the reference's rule, and that rule's codes' block scales."""
    positions = case.positions.cpu()
    kv64, score64 = (rows.double().clone() for rows in rows_before)
    ratio, head_dim = case.ratio, case.norm.numel()
    frame_kv = kv[0].double().cpu()
    frame_score = score[0].double().cpu() + case.ape.double().cpu()[positions % ratio]
    kv64[positions % kv64.size(0)], score64[positions % kv64.size(0)] = frame_kv, frame_score
    ends = positions[(positions + 1) % ratio == 0]
    own = (ends.unsqueeze(-1) + 1 - ratio + torch.arange(ratio)) % kv64.size(0)
    if ratio == OVERLAP_RATIO:
        earlier = (own - ratio) % kv64.size(0)
        window_kv = torch.cat([kv64[earlier, :head_dim], kv64[own, head_dim:]], dim=1)
        window_score = torch.cat([score64[earlier, :head_dim], score64[own, head_dim:]], dim=1)
    else:
        window_kv, window_score = kv64[own], score64[own]
    pooled = _bf16((window_kv * window_score.softmax(dim=1)).sum(dim=1))
    norm = case.norm.double().cpu()
    normed = _bf16(pooled * torch.rsqrt(pooled.square().mean(-1, keepdim=True) + case.eps) * norm)
    nope, turned = normed.split([head_dim - case.rope_dim, case.rope_dim], dim=-1)
    pairs = torch.view_as_complex(turned.unflatten(-1, (-1, 2)).contiguous())
    angles = case.rope.cpu()[ends + 1 - ratio].to(torch.complex128)
    entry = torch.cat([nope, _bf16(torch.view_as_real(pairs * angles).flatten(-2))], dim=-1)
    if case.rotate:
        entry = _bf16(_hadamard64(entry))
        _, scales = reference.fp4_quant(entry.float(), FP4_BLOCK)
        stored = entry.float()
        reference.fp4_simulate(stored, FP4_BLOCK)
        return {"kv": frame_kv, "score": frame_score, "entries": stored.double(), "scales": scales.float().double()}
    values, scales = reference.fp8_quant(
        entry[:, : -case.rope_dim].float(), KV_QUANT_BLOCK, round_scale=True, scale_dtype=torch.float32
    )
    spread = scales.double().repeat_interleave(KV_QUANT_BLOCK, dim=-1)
    stored = torch.cat([values.double() * spread, entry[:, -case.rope_dim :]], dim=-1)
    return {"kv": frame_kv, "score": frame_score, "entries": stored, "scales": scales.double()}


def codes(values: Tensor, *, e2m1: bool) -> Tensor:
    """Each value's signed index on the e2m1 or e4m3 grid, NaN for a value off the grid."""
    sign = torch.where(values < 0, -1.0, 1.0).double()
    if e2m1:
        match = values.abs().unsqueeze(-1) == torch.tensor(E2M1_GRID, dtype=torch.float64)
        return torch.where(match.any(-1), match.double().argmax(-1) * sign, math.nan)
    rounded = values.clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn)
    index = (rounded.view(torch.uint8).long() & 0x7F).double() * sign
    return torch.where(rounded.double() == values, index, math.nan)


def row_errors(got: Tensor, want: Tensor, dtype: torch.dtype) -> Tensor:
    """Each row's largest |got - want| for [n, ...], floored at ERROR_FLOOR_ULPS ulps of `dtype` at the row's largest
    wanted value."""
    error = (got.double().cpu() - want).abs().flatten(1).amax(dim=1)
    floor = ERROR_FLOOR_ULPS * torch.finfo(dtype).eps * want.abs().flatten(1).amax(dim=1)
    return torch.maximum(error, floor)


def judge(case: Compression, rows_before: tuple[Tensor, Tensor], kv: Tensor, score: Tensor) -> Judged:
    """The path's written rows and stored entries against the oracle of its own projected rows kv and score, each
    stored element a code from the oracle's held to its own value."""
    want = oracle(case, rows_before, kv, score)
    got_kv, got_score, stored = written(case)
    got = stored[0].double().cpu()
    block = FP4_BLOCK if case.rotate else KV_QUANT_BLOCK
    quantised = got.size(-1) if case.rotate else got.size(-1) - case.rope_dim
    spread = want["scales"].repeat_interleave(block, dim=-1)
    mine = codes(got[:, :quantised] / spread, e2m1=case.rotate)
    theirs = codes(want["entries"][:, :quantised] / spread, e2m1=case.rotate)
    steps = (mine - theirs).abs()
    held = want["entries"].clone()
    held[:, :quantised] = torch.where(steps == 1, got[:, :quantised], held[:, :quantised])
    others = int((~(steps <= 1)).sum())
    return Judged(
        errors=(
            row_errors(got_kv[0], want["kv"], torch.float32),
            row_errors(got_score[0], want["score"], torch.float32),
            row_errors(got, held, torch.bfloat16),
        ),
        others=others,
    )


def rows_of(state: CompressorState) -> tuple[Tensor, Tensor]:
    """The state's kv and score rows [R, cols] before a frame, in fp64 on the CPU."""
    return state.kv_rows[0].double().cpu(), state.score_rows[0].double().cpu()


@pytest.mark.assertion("KERNEL-1")
@pytest.mark.assertion("COMPRESS-1")
@pytest.mark.parametrize(("model_id", "kind", "rows"), CASES)
def test_the_fused_compressor_stores_each_window_within_four_times_the_chains_error(model_id, kind, rows):
    """A frame through `Compressor.write_rows` on the card, the fused kernels, writes its rows and the entry of each
    window that closes in it with each row's error against the oracle at most four times that of the chain it
    replaces, run on the CPU over the same inputs, and every stored element of either is the oracle's code or its
    neighbour's (COMPRESS-1)."""
    fused, chain = (compression(model_id, kind, rows, device) for device in (CUDA, CPU))
    assert fused.compressor.fuses(fused.x)
    judged = []
    for case in (fused, chain):
        before = rows_of(case.state)
        judged.append(judge(case, before, *write_frame(case)))
    ratios = [float((mine / theirs).max()) for mine, theirs in zip(judged[0].errors, judged[1].errors, strict=True)]
    assert (max(ratios) <= KERNEL_ERROR_MULTIPLE, judged[0].others, judged[1].others) == (True, 0, 0), ratios


@pytest.mark.assertion("MARGIN-1")
@pytest.mark.assertion("REPEAT-1")
@pytest.mark.parametrize(("model_id", "kind", "rows"), CASES)
def test_a_frames_fused_compression_stays_within_four_times_the_one_position_error(model_id, kind, rows):
    """A frame written in one call errs on each row it writes and each entry it stores at most four times as much as
    the same frame written one position at a time, as decode steps write it, each against the oracle of its own
    projections; and the frame written again from the same state stores the same bytes (REPEAT-1)."""
    frame, alone, again = (compression(model_id, kind, rows, CUDA) for _ in range(3))
    before = rows_of(frame.state)
    batched = judge(frame, before, *write_frame(frame))
    single = judge(alone, before, *write_alone(alone))
    write_frame(again)
    ratios = [float((mine / theirs).max()) for mine, theirs in zip(batched.errors, single.errors, strict=True)]
    repeated = [first_difference(*pair) for pair in zip(written(again), written(frame), strict=True)]
    assert (max(ratios) <= KERNEL_ERROR_MULTIPLE, repeated) == (True, [None] * 3), ratios


@pytest.mark.assertion("DRAFTS-1")
@pytest.mark.parametrize("model_id", MODELS)
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("cut", [0, 15, 30], ids=["first", "middle", "second-last"])
def test_a_fused_frame_keeps_its_rows_and_entries_up_to_a_row_when_the_drafts_after_it_change(model_id, kind, cut):
    """A 32-row frame whose rows after row `cut` change keeps the bytes of every row it writes up to `cut` and of the
    entry of every window that closes at or before it, since a window's program reads only rows at or before its
    end."""
    first, other = compression(model_id, kind, 32, CUDA), compression(model_id, kind, 32, CUDA, seed=1)
    changed = compression(model_id, kind, 32, CUDA)
    changed.x[:, cut + 1 :] = other.x[:, cut + 1 :]
    write_frame(first)
    write_frame(changed)
    kept = int(((closing_ends(first) - FIRST_END) <= cut).sum())
    rows = [part[:, : cut + 1] for part in written(first)[:2]], [part[:, : cut + 1] for part in written(changed)[:2]]
    entries = written(first)[2][:, :kept], written(changed)[2][:, :kept]
    differences = [first_difference(*pair) for pair in zip(*rows, strict=True)] + [first_difference(*entries)]
    assert differences == [None] * 3


@pytest.mark.assertion("KERNEL-1")
@pytest.mark.parametrize("model_id", MODELS)
def test_a_stage_names_and_launches_the_fused_compressor_at_each_shape_it_serves(model_id):
    """A V4 stage binds the fused kernels at each of its compressor shapes and the tiny model the chain, since two of
    its shapes are unmeasured and its indexer's, a measured one, has fp32 scales that `Compressor.fuses` sends to the
    chain, and each compressor's write of a 6-row frame that closes windows launches the row write and the
    compression once each, found by name in the profiler's record. A dispatch that fell back to the chain (a dtype,
    shape or architecture rule drifted from the binding's) launches neither and fails here, where the error tests
    would pass on the chain's own numbers."""
    config = CONFIGS[model_id]
    bindings = {binding.config: binding.kernel for binding in bind_compressors(config, CUDA)}
    tiny = {binding.kernel for binding in bind_compressors(TINY, CUDA)}
    launched = {}
    for kind in KINDS:
        case = compression(model_id, kind, 6, CUDA)
        write_frame(case)
        with profile(activities=[ProfilerActivity.CUDA]) as profiled:
            write_frame(case)
            torch.cuda.synchronize(CUDA)
        names = Counter(event.name for event in profiled.events() or () if event.device_type == DeviceType.CUDA)
        launched[kind] = tuple(sum(n for name, n in names.items() if launch in name) for launch in FUSED_LAUNCHES)
    assert (set(bindings.values()), tiny, launched) == ({FUSED_KERNEL}, {CHAIN}, dict.fromkeys(KINDS, (1, 1)))


@triton.jit
def _stored(rows, out, MODE: tl.constexpr, HEAD: tl.constexpr, SCALE: tl.constexpr):
    """Each row [HEAD] fp32 of `rows` through one of the fused compressor's own stores, into `out`: FP8_STORE,
    ROTATION or FP4_STORE."""
    offsets = tl.program_id(0) * HEAD + tl.arange(0, HEAD)
    entry = tl.load(rows + offsets)
    if MODE == 0:
        stored = compressor_kernel._fp8_simulated(entry, HEAD)
    elif MODE == 1:
        stored = row_math.hadamard_row(entry, HEAD, SCALE).to(tl.bfloat16).to(tl.float32)
    else:
        stored = compressor_kernel._fp4_simulated(entry, HEAD, SCALE)
    tl.store(out + offsets, stored)


def through_store(rows: Tensor, mode: int) -> Tensor:
    """rows [n, head] fp32 on the card through `_stored`'s `mode`, with the Hadamard scale `compress` passes."""
    out = torch.empty_like(rows)
    _stored[(rows.size(0),)](rows, out, MODE=mode, HEAD=rows.size(1), SCALE=rows.size(1) ** -0.5)
    return out


def bf16_rows(head: int, *, seed: int) -> Tensor:
    """QUANTISED_ROWS rows [n, head] of bf16 values as fp32 on the card, each block of FP4_BLOCK at its own magnitude
    from 1e-6 to 1e3, so the scales cross e4m3's amax floor and many binades, and about one value in sixteen sits on
    an e4m3 tie."""
    generator = torch.Generator().manual_seed(seed)
    blocks = torch.randn(QUANTISED_ROWS, head // FP4_BLOCK, FP4_BLOCK, generator=generator)
    magnitudes = torch.logspace(-6, 3, QUANTISED_ROWS * head // FP4_BLOCK).view(QUANTISED_ROWS, -1, 1)
    return (blocks * magnitudes).flatten(1).bfloat16().float().to(CUDA)


@pytest.mark.assertion("KERNEL-1")
def test_the_fused_fp8_store_quantises_bf16_values_as_act_quant_does_bit_for_bit():
    """V4 Pro's fused store of an attention entry gives `reference.act_quant`'s fp8 simulation of its non-rotary values
    bit for bit, scales and codes, and leaves its rotary values as they were. A scale a power of two off, an e4m3
    rounding toward zero or a tie rounded away from the even code moves a value one code, which COMPRESS-1's
    allowance passes and this fails."""
    config = CONFIGS[PRO_0813_ID]
    rows = bf16_rows(config.head_dim, seed=1)
    want = rows.clone()
    reference.act_quant(want[:, : config.head_dim - config.rope_head_dim], KV_QUANT_BLOCK, round_scale=True)
    assert first_difference(through_store(rows, FP8_STORE), want) is None


@pytest.mark.assertion("KERNEL-1")
def test_the_fused_fp4_store_quantises_its_rotated_values_as_fp4_simulate_does_bit_for_bit():
    """The indexer's fused store gives `reference.fp4_simulate`'s result on the bf16 values its own rotation gives, bit
    for bit. A scale a power of two off or an e2m1 tie rounded away from the even code moves a value one code, which
    COMPRESS-1's allowance passes and this fails; the rotation itself is held by KERNEL-1's error bar above."""
    rows = bf16_rows(CONFIGS[FLASH_0731_ID].index_head_dim, seed=2)
    want = through_store(rows, ROTATION)
    reference.fp4_simulate(want, FP4_BLOCK)
    assert first_difference(through_store(rows, FP4_STORE), want) is None
