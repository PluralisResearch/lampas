"""A session's state on one stage of DeepSeek V4, in rollback-free rings indexed by position.

Precedent: the buffers of DeepSeek's `inference/model.py` (MIT): `Attention.kv_cache` (a window ring, then the
compressed entries), `Compressor.kv_state` and `score_state` (the open compression window) and the indexer's own
`kv_cache`; and DeepInfer's rollback-free layout, rings with spare slots indexed by position. Nothing is copied or
restored after a rejected draft: the next round's rows start at the rewind and write each position again, and a ring
holds enough spare slots that no rejected write lands on a slot a later read needs. With W the window and F the
widest frame a slot runs (`frame_rows`: a verify frame of K + 1 positions, K the draft length, or a prompt chunk of P,
which writes all its rows before its first row reads), the window ring has W + F slots; a compressor at ratio r keeps
the rows of its last two windows (overlap) or its last one (plain), indexed by position, plus F spares, instead of
DeepSeek's open window shifted in place. A query reads only what its own position may read, the W positions ending at
itself and the compressed entries of the windows that closed at or before it, so a stale entry past it is never read
(MODEL-2). Changed from DeepSeek's buffers, the state is a slot's (`slots.py`), allocated through the backend and reset
for each session the slot serves, where DeepSeek holds module buffers for a fixed batch. A CUDA stage of a model
`config.FP8_ATTENTION_STATE` names holds each layer's window ring and compressed entries as fp8 rows in FlashInfer's
584-byte `fp8_ds_mla` pages (`kernels.fp8_ds_mla`), the layout vLLM's DeepSeek V4 keeps its cache in, with the same
rows at the same lane numbers; the compressors' rows and the indexer's entries stay as they are.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Final

import torch
from torch import Tensor

from pluralis.engine.kernels import fp8_ds_mla_layout, norm_rope_insert
from pluralis.engine.plugins.deepseek_v4.config import OVERLAP_RATIO, POWER_OF_TWO_SCALE, V4Config
from pluralis.engine.ports import StateDescriptor

# why: a softmax score of -inf gives its row zero weight, which is what a compression row not yet written must carry
EMPTY_SCORE: Final = float("-inf")
ACTIVATION: Final = torch.bfloat16
ACCUMULATOR: Final = torch.float32
# why: an fp8 state's pages are bytes, each row 448 e4m3 codes, 64 bf16 values and 8 scale bytes (`fp8_ds_mla`)
FP8_STATE_DTYPE: Final = torch.uint8


@dataclass(frozen=True, slots=True, kw_only=True)
class CompressorState:
    """One compressor's rows and entries: `kv_rows` and `score_rows` [1, rows, width] in fp32, row `p % rows` holding
    position p, and `entries` [1, windows, head_dim] in bf16, entry `p // ratio` closing at position p. Where `fp8`,
    `entries` is the layer's fp8 attention state [pages, 64, 584] uint8 (`fp8_ds_mla`) and entry e is its row
    `first_entry` + e."""

    kv_rows: Tensor
    score_rows: Tensor
    entries: Tensor
    fp8: bool = False
    first_entry: int = 0


@dataclass(frozen=True, slots=True, kw_only=True)
class AttentionState:
    """One layer's attention state: `kv` [1, window_slots + windows, head_dim] in bf16, the window ring first (slot
    `p % window_slots` holding position p) and the attention compressor's entries after it, and the two compressors.
    Where `fp8`, `kv` holds the same rows as fp8 rows in pages, [pages, 64, 584] uint8 (`fp8_ds_mla`), row n at page
    n // 64, slot n % 64."""

    kv: Tensor
    window_slots: int
    compressor: CompressorState | None
    indexer: CompressorState | None
    fp8: bool = False


class StateMismatchError(RuntimeError):
    """A layer was handed state that another layer kind allocated. This is an invariant of the stage model, never an
    input."""

    def __init__(self, part: str) -> None:
        self.part = part
        super().__init__(f"the layer's state has no {part}")


def require(part: CompressorState | None, name: str) -> CompressorState:
    """The compressor state a layer of this kind always has; its absence is an invariant violation."""
    if part is None:
        raise StateMismatchError(name)
    return part


def frame_rows(draft_length: int, prompt_chunk: int) -> int:
    """The widest frame a slot of K = `draft_length` runs: a verify frame of K + 1 positions or a prompt chunk of
    `prompt_chunk`, whichever is wider."""
    return max(draft_length + 1, prompt_chunk)


def window_slots(config: V4Config, rows: int) -> int:
    """The window ring's slots are the window plus the widest frame, `rows`: a rewind reaches back at most a frame,
    and a chunk's last write then lands past every slot its first row reads."""
    return config.window_size + rows


def compressor_rows(ratio: int, rows: int) -> int:
    """A compressor's rows are the windows a compression reads (two when they overlap) plus the widest frame, `rows`,
    so neither a rewind nor a chunk's later rows overwrite a row its first compression reads."""
    windows = 2 if ratio == OVERLAP_RATIO else 1
    return windows * ratio + rows


def _compressor_descriptors(prefix: str, ratio: int, head_dim: int, rows: int) -> list[StateDescriptor]:
    width = (1 + (ratio == OVERLAP_RATIO)) * head_dim
    shape = (1, compressor_rows(ratio, rows), width)
    return [
        StateDescriptor(name=f"{prefix}kv_rows", shape=shape, dtype=ACCUMULATOR, fill=0.0),
        StateDescriptor(name=f"{prefix}score_rows", shape=shape, dtype=ACCUMULATOR, fill=EMPTY_SCORE),
    ]


def fits_fp8_state(config: V4Config, *, switch: bool) -> bool:
    """Whether the layers of `config` fit an fp8 attention state, by their shape alone: under `switch`, the model's
    rule (`config.keeps_attention_state_in_fp8`), an attention shape the bake-offs measured
    (`fp8_ds_mla_layout.measured_shape`), where vLLM's quantising insert writes the ring
    (`norm_rope_insert.measured_shape`), with power-of-two scales, whose codes and scales hold `act_quant`'s values
    exactly. Every layer of a model shares the attention's shape, so the rule holds for all or none of its layers: the
    compressing layers, the window-only ones and the DSpark blocks, whose windows `drafter.DSparkDrafter` holds, since
    the bake-offs timed all three lane layouts. It checks no device and no architecture: a stage's memory declaration
    reads it with no device, `holds_fp8_state` adds the CUDA device, and `fp8_ds_mla.bind` refuses an architecture the
    bake-off didn't measure."""
    shape = (config.n_heads, config.head_dim, config.rope_head_dim)
    return (
        switch
        and config.scale_fmt == POWER_OF_TWO_SCALE
        and fp8_ds_mla_layout.measured_shape(*shape)
        and norm_rope_insert.measured_shape(config.q_lora_rank, *shape)
    )


def holds_fp8_state(config: V4Config, device: torch.device, *, switch: bool) -> bool:
    """Whether the attention state of `config`'s layers on `device`, and its drafter's windows, are fp8 under
    `switch`, the model's rule (`fits_fp8_state`), on a CUDA device only; the CPU keeps the bf16 state. A stage on an
    architecture the bake-off didn't measure is refused when it binds its kernels (`fp8_ds_mla.bind`)."""
    return device.type == "cuda" and fits_fp8_state(config, switch=switch)


def layer_descriptors(
    config: V4Config, layer: int, draft_length: int, *, prompt_chunk: int, fp8: bool = False
) -> tuple[StateDescriptor, ...]:
    """Every tensor of one layer's state at K = `draft_length` and prompt chunks of `prompt_chunk` positions, by name:
    the window ring with the compressed entries after it, as fp8 rows in pages where `fp8`, the compressor's rows, and
    at the overlap ratio the indexer's entries and its compressor's rows, each ring sized for the widest frame
    (`frame_rows`)."""
    rows = frame_rows(draft_length, prompt_chunk)
    prefix = f"layers.{layer}.attn."
    ratio = config.compress_ratios[layer]
    windows = config.max_positions // ratio if ratio else 0
    slots = window_slots(config, rows) + windows
    ring = (
        StateDescriptor(
            name=f"{prefix}kv",
            shape=(fp8_ds_mla_layout.pages(slots), fp8_ds_mla_layout.PAGE_ROWS, fp8_ds_mla_layout.ROW_BYTES),
            dtype=FP8_STATE_DTYPE,
            fill=0.0,
        )
        if fp8
        else StateDescriptor(name=f"{prefix}kv", shape=(1, slots, config.head_dim), dtype=ACTIVATION, fill=0.0)
    )
    descriptors = [ring]
    if ratio:
        descriptors += _compressor_descriptors(f"{prefix}compressor.", ratio, config.head_dim, rows)
    if ratio == OVERLAP_RATIO:
        shape = (1, windows, config.index_head_dim)
        descriptors.append(StateDescriptor(name=f"{prefix}indexer.kv", shape=shape, dtype=ACTIVATION, fill=0.0))
        descriptors += _compressor_descriptors(f"{prefix}indexer.compressor.", ratio, config.index_head_dim, rows)
    return tuple(descriptors)


def _compressor_state(
    tensors: dict[str, Tensor], prefix: str, entries: Tensor | None, *, fp8: bool = False, first_entry: int = 0
) -> CompressorState | None:
    rows = tensors.get(f"{prefix}kv_rows")
    if rows is None or entries is None:
        return None
    return CompressorState(
        kv_rows=rows, score_rows=tensors[f"{prefix}score_rows"], entries=entries, fp8=fp8, first_entry=first_entry
    )


def allocate_layer(
    config: V4Config,
    layer: int,
    draft_length: int,
    alloc: Callable[[StateDescriptor], Tensor],
    *,
    prompt_chunk: int,
    fp8: bool = False,
) -> AttentionState:
    """One layer's state at K = `draft_length` and prompt chunks of `prompt_chunk` positions, each tensor from `alloc`
    (the backend's allocator), its rows fp8 where `fp8`; the attention compressor's entries are the part of `kv` after
    the window ring, as DeepSeek's compressor writes into the attention's cache, and in an fp8 state its rows from
    `window_slots` on."""
    descriptors = layer_descriptors(config, layer, draft_length, prompt_chunk=prompt_chunk, fp8=fp8)
    tensors = {descriptor.name: alloc(descriptor) for descriptor in descriptors}
    prefix = f"layers.{layer}.attn."
    slots = window_slots(config, frame_rows(draft_length, prompt_chunk))
    kv = tensors[f"{prefix}kv"]
    entries = kv if fp8 else kv[:, slots:]
    return AttentionState(
        kv=kv,
        window_slots=slots,
        compressor=_compressor_state(
            tensors, f"{prefix}compressor.", entries, fp8=fp8, first_entry=slots if fp8 else 0
        ),
        indexer=_compressor_state(tensors, f"{prefix}indexer.compressor.", tensors.get(f"{prefix}indexer.kv")),
        fp8=fp8,
    )


def window_lanes(positions: Tensor, window: int, slots: int) -> Tensor:
    """The window part of each query's kv indices, [1, s, window] int32 on the positions' device, for `positions`, a
    [s] int64 tensor, which a stage's frame index computes once a frame for every layer (`frame_index.FrameIndex`).
    A row holds the slots of the last `window` positions up to its own, oldest first, then -1 for
    each position before the first. It is DeepSeek's lane layout, slot for slot, computed on the device, so its shape
    is the same at every position and no host value enters it. A row names no position after its own, so a chunk's
    later rows, written to the ring before any row reads it, reach no earlier row, and the ring's spare slots, one for
    each row of the widest frame, keep them off every slot an earlier row reads."""
    ends = positions.unsqueeze(1)
    others = (ends - (window - 1)).clamp_min(0) + torch.arange(window, device=positions.device)
    return torch.where(others <= ends, others % slots, -1).int().view(1, positions.size(0), window)


def compressed_lanes(positions: Tensor, ratio: int, width: int, offset: int) -> Tensor:
    """The plain compressor's part of each query's kv indices, [1, s, width] int32 on the positions' device, and the
    indexer's where its read fits in its picks, which a stage's frame index computes once a frame for each such read
    (`frame_index.FrameIndex`). Entry e sits at kv row `offset + e`. The
    entries of the windows closed at or before a row's position come first, in entry order, then -1 up to `width`. It
    is DeepSeek's lane list padded to one width, so its shape is the same at every position."""
    entries = torch.arange(width, device=positions.device)
    visible = (positions.unsqueeze(1) + 1) // ratio
    return torch.where(entries < visible, entries + offset, -1).int().view(1, positions.size(0), width)
