"""A DeepSeek V4 stage's frame index: the rotary rows, ring slots and kv lanes each kind of layer reads, written once a
frame into a slot's buffers.

Precedent: SGLang's DeepSeek V4 attention backend, which builds its forward metadata once a batch, before any layer
runs (`init_forward_metadata_*`), and has every layer read it. A V4 layer's index tensors depend only on the frame's
positions, the layer's rope kind, its compress ratio and its key's read width (`variants.py`), so every layer of one
kind computes the same values: the rows of its rope kind's rotary table at the positions, each position's slot in the
window ring, the window's kv lanes, a compressor's lanes where no score picks them, and the mask of the entries each
row's indexer may not pick. A slot holds one buffer of each at its widest frame, F rows (`state.frame_rows`), and each
step's first call writes the frame's rows of the buffers its reads take, each compressing plan's at the frame's read
(`FrameIndex.write`), which each layer then reads through views made once, when its step is made (`FrameIndex.layer`).
A frame's work is its own reads', so it grows with the entries a frame reads and not with the context: a scoring
indexer's mask has a column a held entry, 65,536 on V4 at 262,144 positions, and a frame that reads 1,024 of them
writes 1,024. The buffers come from the backend like the slot's other
tensors and stay at fixed addresses for the slot's life, so a captured step reads them in place, and a step split
around an eager mixture of experts reads in a later graph part what its first part wrote. The values are the
per-layer formulas' (`state.window_lanes`, `state.compressed_lanes`, a gather of the layer's own table), so they are
the same integers and the same rotary rows. A compressor's lanes keep their join with the window's lanes, written once
a frame, so every lane tensor a sparse attention reads is contiguous; a narrower read's mask is the widest read's first
columns, since an entry's visibility doesn't depend on the read's width. Left out: SGLang's metadata over a batch of
sessions, since a slot runs one session's frame at a time; and a compressor's own index math, which its chain keeps
(`compressor.Compressor`).
"""

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Final

import torch
from torch import Tensor

from pluralis.engine.plugins.deepseek_v4.config import OVERLAP_RATIO, V4Config
from pluralis.engine.plugins.deepseek_v4.state import compressed_lanes, window_lanes, window_slots
from pluralis.engine.plugins.deepseek_v4.variants import LayerKey, LayerPlan, keys
from pluralis.engine.ports import StateDescriptor

# why: the rotary table's dtype (`attention.rope_table`), the lanes' as the sparse attention reads them, and the ring
# slots' as the ring's scatter takes them (`kernels.scatter_rows`)
FREQS: Final = torch.complex64
LANES: Final = torch.int32
SLOTS: Final = torch.int64


@dataclass(frozen=True, slots=True, kw_only=True)
class LayerIndex:
    """What one layer's attention reads of its frame's index over s rows, each a view of a slot's buffer at a fixed
    address. `positions` [s] int64 are the frame's; `freqs` [s, rope_head_dim / 2] complex64 are the rows of the
    layer's rotary table at them; `slots` [s] int64 are each position's slot in the window ring; `lanes` [1, s, n]
    int32 are the attention's kv indices that no score picks, the window's (`state.window_lanes`) and, on a plain
    compressor's layer or an indexer's whose read fits in its picks, its visible entries after them
    (`state.compressed_lanes`); `hidden` [s, read] bool marks the entries each row's indexer may not pick, those of
    windows not closed at or before the row's position, where the indexer scores its read, and is None elsewhere."""

    positions: Tensor
    freqs: Tensor
    slots: Tensor
    lanes: Tensor
    hidden: Tensor | None


def scores(plan: LayerPlan, width: int) -> bool:
    """Whether a layer of `plan` scores its compressed entries at a read of `width`: an indexer whose read passes its
    picks, `index_topk` (`compressor.Indexer.select`). A plain compressor and an indexer whose read fits in its picks
    read every visible entry in entry order."""
    return plan.ratio == OVERLAP_RATIO and width > plan.floor


def frame_read(layer_keys: Iterable[LayerKey]) -> int:
    """A layer's read over a frame whose keys are `layer_keys`, one a position: the widest of them, which every row of
    the frame reads."""
    return max(key.read_width for key in layer_keys)


def _joined_widths(plan: LayerPlan) -> tuple[int, ...]:
    """The read widths at which a layer of `plan` reads its visible entries in entry order after the window's lanes: a
    plain compressor's one width and an indexer's widths that fit in its picks; none on a window-only layer."""
    if not plan.ratio:
        return ()
    return tuple(sorted({key.read_width for key in keys(plan) if not scores(plan, key.read_width)}))


def _scored(plan: LayerPlan) -> bool:
    """Whether a layer of `plan` scores at any of its reads."""
    return any(scores(plan, key.read_width) for key in keys(plan))


class FrameIndex:
    """A slot's frame index for a stage whose layers are `layers`, each its plan and its attention's rotary table
    (`attention.rope_table`, one a rope kind, shared by the layers of that kind), in buffers from `alloc` (the
    backend's allocator) for frames of up to `rows` positions, whose ring slots are each position modulo the window
    ring's slots for such frames (`state.window_slots`). About 80 KiB a row on V4 Flash at 262,144 positions, mostly
    the scoring indexer's mask, which the memory declaration leaves to the card's headroom (`memory.py`)."""

    def __init__(
        self,
        config: V4Config,
        layers: Iterable[tuple[LayerPlan, Tensor]],
        rows: int,
        alloc: Callable[[StateDescriptor], Tensor],
    ) -> None:
        pairs = tuple(layers)
        plans = tuple(dict.fromkeys(plan for plan, _ in pairs))
        window = config.window_size

        def buffer(name: str, shape: tuple[int, ...], dtype: torch.dtype) -> Tensor:
            return alloc(StateDescriptor(name=f"index.{name}", shape=shape, dtype=dtype, fill=0.0))

        self._window = window
        self._ring = window_slots(config, rows)
        self._tables = {bool(plan.ratio): rope for plan, rope in pairs}
        self._freqs = {
            kind: buffer(f"freqs.{'compressed' if kind else 'window'}", (rows, config.rope_head_dim // 2), FREQS)
            for kind in self._tables
        }
        self._slots = buffer("slots", (rows,), SLOTS)
        self._window_lanes = buffer("window", (1, rows, window), LANES)
        self._joined = {
            (plan.ratio, width): buffer(f"lanes.{plan.ratio}.{width}", (1, rows, window + width), LANES)
            for plan in plans
            for width in _joined_widths(plan)
        }
        self._hidden = {
            plan.ratio: buffer(f"hidden.{plan.ratio}", (rows, plan.widest), torch.bool)
            for plan in plans
            if _scored(plan)
        }

    def write(self, positions: Tensor, frame_keys: Mapping[LayerPlan, Sequence[LayerKey]]) -> None:
        """Write the first s rows of the buffers a frame at `positions` reads, a [s] int64 tensor on the buffers'
        device with s at most the slot's widest frame, whose keys are `frame_keys`, one a position for each compressing
        plan the frame's layers read: one gather a rope kind, one remainder and the window's lanes once, then each
        plan's join in entry order or its scoring indexer's mask, at the frame's read (`frame_read`), whatever the
        stage's layer count and its context."""
        count = positions.size(0)
        for compressed, table in self._tables.items():
            torch.index_select(table, 0, positions, out=self._freqs[compressed].narrow(0, 0, count))
        torch.remainder(positions, self._ring, out=self._slots.narrow(0, 0, count))
        window = window_lanes(positions, self._window, self._ring)
        self._window_lanes.narrow(1, 0, count).copy_(window)
        for plan, layer_keys in frame_keys.items():
            width = frame_read(layer_keys)
            if scores(plan, width):
                columns = torch.arange(width, device=positions.device)
                hidden = self._hidden[plan.ratio].narrow(0, 0, count).narrow(1, 0, width)
                torch.ge(columns, ((positions + 1) // plan.ratio).unsqueeze(-1), out=hidden)
            elif plan.ratio:
                entries = compressed_lanes(positions, plan.ratio, width, self._ring)
                torch.cat([window, entries], dim=-1, out=self._joined[plan.ratio, width].narrow(1, 0, count))

    def layer(self, plan: LayerPlan, layer_keys: Sequence[LayerKey], positions: Tensor) -> LayerIndex:
        """The views a layer of `plan` reads over a frame at `positions`, [s] int64, whose keys are `layer_keys`, one
        a position: its rope kind's rotary rows, the ring slots, and its lanes and mask at the frame's widest read,
        where an indexer scores if any of the frame's reads passes its picks, as `compressor.Indexer.select` reads
        `hidden`. A read the layer's plan never meets has no buffer and raises KeyError, an invariant of the keys
        (`variants.keys`)."""
        count = positions.size(0)
        width = frame_read(layer_keys)
        scored = scores(plan, width)
        lanes = self._window_lanes if not plan.ratio or scored else self._joined[plan.ratio, width]
        return LayerIndex(
            positions=positions,
            freqs=self._freqs[bool(plan.ratio)].narrow(0, 0, count),
            slots=self._slots.narrow(0, 0, count),
            lanes=lanes.narrow(1, 0, count),
            hidden=self._hidden[plan.ratio].narrow(0, 0, count).narrow(1, 0, width) if scored else None,
        )
