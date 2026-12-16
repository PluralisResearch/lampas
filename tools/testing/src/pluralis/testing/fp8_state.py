"""An fp8 attention state's rows read back for the tests (`pluralis.engine.kernels.fp8_ds_mla`): the bf16 values a
row of FlashInfer's 584-byte `fp8_ds_mla` layout holds, its non-rotary values and scales in fp64, which the tests hold
to `act_quant`'s rule (`pluralis.testing.quantiser_rule`), a state packed by that rule on the CPU, and the attention
cells the bake-offs timed: a compressing layer's, a window-only layer's and a DSpark block's.

A page of 64 rows is their 576 data bytes each (448 e4m3 codes, then 64 bf16 rotary values) and then their 8 footer
bytes each (7 UE8M0 scale exponents and a pad byte), as FlashInfer's `kv_cache_io.cuh` and vLLM's quantising insert lay
it out; row n sits at page n // 64, slot n % 64.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import Final

import torch
from torch import Tensor

from pluralis.engine import kernels
from pluralis.engine.kernels import fp8_ds_mla, fp8_ds_mla_layout, reference
from pluralis.engine.kernels.fp8_ds_mla_layout import PAGE_ROWS
from pluralis.engine.plugins.deepseek_v4.config import OVERLAP_RATIO, V4Config
from pluralis.engine.plugins.deepseek_v4.state import compressed_lanes, frame_rows, window_lanes, window_slots
from pluralis.testing.quantiser_rule import dequantised, e8m0_scales

# units: values a row has before its rotary part, rotary values, values a scale block covers, scale blocks a row has
NOPE: Final = 448
ROPE: Final = 64
BLOCK: Final = 64
BLOCKS: Final = NOPE // BLOCK
# units: data bytes and footer bytes a row takes in its page
ROW_DATA: Final = NOPE + 2 * ROPE
ROW_FOOTER: Final = 8
# why: the bake-off's context, where the window is full and a ratio-4 layer's picks are half -1 at V4 Flash's 512
CONTEXT: Final = 4096
# units: drafts a frame verifies at V4's K = 5, which sizes the window ring
DRAFT_LENGTH: Final = 5


def regions(state: Tensor) -> tuple[Tensor, Tensor]:
    """The state [pages, 64, 584] uint8 as its data bytes [pages, 64, 576] and footer bytes [pages, 64, 8]."""
    flat = state.view(state.size(0), -1)
    return (
        flat[:, : PAGE_ROWS * ROW_DATA].view(-1, PAGE_ROWS, ROW_DATA),
        flat[:, PAGE_ROWS * ROW_DATA :].view(-1, PAGE_ROWS, ROW_FOOTER),
    )


def row_bytes(state: Tensor, index: Tensor) -> tuple[Tensor, Tensor]:
    """The data bytes [n, 576] and footer bytes [n, 8] of the state's rows `index` [n] int64."""
    data, footer = regions(state)
    page, slot = index // PAGE_ROWS, index % PAGE_ROWS
    return data[page, slot], footer[page, slot]


def rows(state: Tensor, index: Tensor) -> Tensor:
    """The bf16 rows [1, n, 512] the state holds at `index` [n] int64: each e4m3 code times its block's scale, which
    bf16 holds exactly, then the rotary values as stored."""
    data, footer = row_bytes(state, index)
    count = index.numel()
    codes = data[:, :NOPE].contiguous().view(torch.float8_e4m3fn).float().view(count, BLOCKS, BLOCK)
    scales = (footer[:, :BLOCKS].int() << 23).view(torch.float32).unsqueeze(-1)
    nope = (codes * scales).view(count, NOPE).to(torch.bfloat16)
    rope = data[:, NOPE:].contiguous().view(torch.bfloat16)
    return torch.cat([nope, rope], dim=-1).unsqueeze(0)


def nope_values(data: Tensor, footer: Tensor) -> tuple[Tensor, Tensor]:
    """Rows' data bytes [n, 576] and footer bytes [n, 8] (`row_bytes`) as their non-rotary values [n, 448], each e4m3
    code times its block's scale, and the scales [n, 7], both in fp64."""
    scales = e8m0_scales(footer[:, :BLOCKS].contiguous())
    codes = data[:, :NOPE].contiguous().view(torch.float8_e4m3fn)
    return dequantised(codes, scales, BLOCK), scales


def _act_quant_codes(x: Tensor) -> tuple[Tensor, Tensor]:
    """The e4m3 codes [n, 448] and UE8M0 scale bytes [n, 7] DeepSeek's `act_quant` rule gives the first 448 values of
    each row of x [n, 512] in bf16, by the engine's CPU reference (`reference.fp8_quant` with power-of-two scales)."""
    values, scales = reference.fp8_quant(
        x[:, :NOPE].float().cpu(), BLOCK, round_scale=True, scale_dtype=torch.float8_e8m0fnu
    )
    return values.view(torch.uint8), scales.view(torch.uint8)


def packed(x: Tensor) -> Tensor:
    """The fp8 state [pages, 64, 584] uint8 on the CPU holding the rows x [1, n, 512] in bf16 at rows 0 to n - 1, each
    its `act_quant` codes, its rotary values' bf16 bytes, its scale bytes and a zero pad byte (`_act_quant_codes`), the
    bytes the row writer stores."""
    values = x[0].cpu()
    count = values.size(0)
    codes, scales = _act_quant_codes(values)
    state = torch.zeros(fp8_ds_mla_layout.pages(count), PAGE_ROWS, fp8_ds_mla_layout.ROW_BYTES, dtype=torch.uint8)
    data, footer = regions(state)
    page, slot = torch.arange(count) // PAGE_ROWS, torch.arange(count) % PAGE_ROWS
    data[page, slot] = torch.cat([codes, values[:, NOPE:].contiguous().view(torch.uint8)], dim=1)
    footer[page, slot, :BLOCKS] = scales
    return state


type Operands = Callable[[Callable[..., Tensor], torch.Generator, int], tuple[Tensor, ...]]


def held_operands(operands: Operands) -> Operands:
    """A sparse attention case's `operands` (`kernel_cases.KernelCase`) as a V4 stage holding an fp8 attention state
    keeps them: the query, the cache's rows as the state holds them (`act_quant`'s values and the rotary values as they
    are), the sinks, the lanes, and the state [pages, 64, 584] uint8 itself (`packed`)."""

    def held(draw: Callable[..., Tensor], generator: torch.Generator, count: int) -> tuple[Tensor, ...]:
        query, cache, sink, lanes = operands(draw, generator, count)
        state = packed(cache)
        return query, rows(state, torch.arange(cache.size(1))), sink, lanes, state

    return held


def attend_held(tensors: Sequence[Tensor]) -> tuple[Tensor, ...]:
    """The sparse attention over an fp8 attention state (`held_operands`' operands), as a V4 stage runs it: on a CUDA
    device FlashInfer's bf16-math kernel over the state's pages (`fp8_ds_mla.attend`), and on the CPU, which keeps the
    bf16 state, the engine's attention over the values the state holds."""
    query, values, sink, lanes, state = tensors
    scale = query.size(-1) ** -0.5
    if query.device.type == "cuda":
        return (fp8_ds_mla.attend(query, state, sink, lanes, scale),)
    return (kernels.sparse_attention(query, values, sink, lanes, scale),)


@dataclass(frozen=True, slots=True, kw_only=True)
class AttentionCell:
    """One sparse attention over an fp8 state as a V4 layer or a DSpark block runs it: the query q [1, s, heads, 512]
    in bf16 at unit RMS a head, the state's rows written by the row writer, both as the fp8 state [pages, 64, 584] and
    as the bf16 values [1, rows, 512] it holds, the sink [heads] in fp32, the lanes [1, s, k] int32 and the scale."""

    q: Tensor
    state: Tensor
    values: Tensor
    sink: Tensor
    lanes: Tensor
    scale: float


def _cell(config: V4Config, count: int, total: int, generator: torch.Generator) -> AttentionCell:
    """A cell's query of `count` rows, `total` state rows written by the row writer and the sink, on `generator`'s
    device, with every lane -1; the caller gives the lanes."""
    device = generator.device
    q = torch.randn(1, count, config.n_heads, config.head_dim, generator=generator, device=device)
    q = (q * torch.rsqrt(q.square().mean(-1, keepdim=True))).to(torch.bfloat16)
    written = torch.randn(1, total, config.head_dim, generator=generator, device=device).to(torch.bfloat16)
    state = torch.zeros(
        fp8_ds_mla_layout.pages(total), PAGE_ROWS, fp8_ds_mla_layout.ROW_BYTES, dtype=torch.uint8, device=device
    )
    every = torch.arange(total, device=device)
    fp8_ds_mla.store_rows(state, every, written)
    sink = torch.randn(config.n_heads, generator=generator, device=device)
    lanes = torch.full((1, count, 1), -1, dtype=torch.int32, device=device)
    return AttentionCell(
        q=q, state=state, values=rows(state, every), sink=sink, lanes=lanes, scale=config.head_dim**-0.5
    )


def attention_cell(
    config: V4Config, count: int, generator: torch.Generator, *, ratio: int, context: int = CONTEXT
) -> AttentionCell:
    """The attention bake-offs' cell of a layer at `ratio` (round 3's and stage 1's `fam_attn.case`) on `generator`'s
    device: a frame of `count` rows ending at position `context` - 1, 4,095 by default, its lanes the window's slots
    oldest first and then, at ratio 4, the indexer's `index_topk` picks of the visible entries by seeded scores, -1
    past them, at another compressing ratio every visible entry in order, -1 past them, the entries of a
    `context`-position context after the window ring at K = 5, and at ratio 0, a window-only layer, the window ring
    alone."""
    device = generator.device
    slots = window_slots(config, frame_rows(DRAFT_LENGTH, 1))
    entries = context // ratio if ratio else 0
    cell = _cell(config, count, slots + entries, generator)
    positions = torch.arange(context - count, context, device=device)
    window = window_lanes(positions, config.window_size, slots)
    if ratio == OVERLAP_RATIO:
        visible = (positions + 1) // ratio
        scores = torch.rand(count, entries, generator=generator, device=device)
        scores = scores.masked_fill(torch.arange(entries, device=device) >= visible.unsqueeze(1), -1.0)
        top = scores.topk(config.index_topk, dim=1)
        lanes = torch.cat([window, torch.where(top.values >= 0, top.indices + slots, -1).int().view(1, count, -1)], -1)
    elif ratio:
        lanes = torch.cat([window, compressed_lanes(positions, ratio, entries, slots)], dim=-1)
    else:
        lanes = window
    return replace(cell, lanes=lanes.contiguous())


def dspark_cell(config: V4Config, count: int, generator: torch.Generator) -> AttentionCell:
    """A DSpark block's cell on `generator`'s device (`drafter.DSparkAttention.attend` over fp8 windows): a block of
    `count` rows over the drafter's window of W slots, past its wrap so every slot is filled, and then the block's own
    rows, each row's lanes every slot in slot order and then the block's rows, W + `count` lanes, as the drafter's
    lanes give them (`drafter._lanes`)."""
    total = config.window_size + count
    cell = _cell(config, count, total, generator)
    lanes = torch.arange(total, dtype=torch.int32, device=generator.device).expand(1, count, total)
    return replace(cell, lanes=lanes.contiguous())
