"""The frame index of a DeepSeek V4 stage (FRAMEINDEX-1): each layer kind's rotary rows, ring slots, lanes and indexer
mask, written once a frame, against their definitions.

A slot writes its frame's index once before its layers run (`frame_index.FrameIndex`) and every layer reads its views
of it, so a wrong value reaches every layer of its kind. The cases are a decode step of one position, verify frames of
6 and prompt chunks of 16 and 32, on every layer kind: the tiny configuration's window-only layer, its indexer (k 8, so
every read scores) and its ratio-8 compressor; a tiny indexer whose k is its first rung, 16, so a read of 16 fits in
its picks and a read of 64 scores; and V4 Flash 0731's and V4 Pro 0813's layers at the served 262,144 positions,
Flash's indexer scoring a read of 1,024 at k 512 and of 4,096 past 8,192, its ratio-128 layer reading the rung of 256
past 8,192, and Pro's fitting one at k 1,024. Each frame index is built for every layer of its model, as a stage of all
of them builds it, with frames of up to 16 rows on the tiny models and 32 on V4's, so a window ring of 32 and 160
slots. The oracle is a loop over the rows written from the definitions: a row's rope-table row; its position modulo the
ring's slots; DeepSeek's lane layout, the slots of the row's last `window` positions oldest first with -1 before
position 0, then, where no score picks them, entry e at kv row ring + e if its window closed at or before the row's
position, (p + 1) // ratio of them, and -1 after; and where the indexer scores, the entries it may not pick, the rest.
Every value is an integer or a row of the same table, so each is held to the oracle by value."""

from dataclasses import replace
from typing import Final

import pytest
import torch
from torch import Tensor

from pluralis.engine.plugins.deepseek_v4.attention import rope_table
from pluralis.engine.plugins.deepseek_v4.config import FLASH_0731, PRO_0813, TINY, V4Config
from pluralis.engine.plugins.deepseek_v4.frame_index import FrameIndex
from pluralis.engine.plugins.deepseek_v4.variants import key, layer_plan
from pluralis.engine.ports import StateDescriptor

CPU: Final = torch.device("cpu")


def alloc(descriptor: StateDescriptor) -> Tensor:
    """A buffer as the CPU backend allocates one (`backends.cpu.CpuBackend.alloc`). Building the backend would set the
    process's torch threads and deterministic algorithms for every later test in this worker, and costs a second."""
    return torch.full(descriptor.shape, descriptor.fill, dtype=descriptor.dtype, device=CPU)


# why: the tiny indexer whose k is its first rung, so it reads 16 entries in entry order up to position 66 and scores
# its read of 64 from 67
FITTING: Final = replace(TINY, index_topk=16)


def oracle(
    config: V4Config, rows: int, positions: range, ratio: int, read: int, *, scored: bool
) -> tuple[list[int], list[list[list[int]]], list[list[bool]] | None]:
    """Each row's ring slot, its lanes and, where the indexer scores, the entries it may not pick, by the definitions,
    for a slot whose frames reach `rows` positions."""
    window, ring = config.window_size, config.window_size + rows
    slots, lanes, hidden = [], [], []
    for p in positions:
        first = max(p - window + 1, 0)
        row = [q % ring for q in range(first, p + 1)] + [-1] * (window - (p + 1 - first))
        visible = (p + 1) // ratio if ratio else 0
        if ratio and not scored:
            row += [ring + e if e < visible else -1 for e in range(read)]
        slots.append(p % ring)
        lanes.append(row)
        hidden.append([e >= visible for e in range(read)])
    return slots, [lanes], hidden if scored else None


@pytest.mark.unit
@pytest.mark.assertion("FRAMEINDEX-1")
@pytest.mark.parametrize(
    ("config", "rows", "layer", "frame", "read", "scored"),
    [
        pytest.param(TINY, 16, 0, range(5, 6), 0, False, id="tiny-window-only-decode-at-5"),
        pytest.param(TINY, 16, 2, range(30, 36), 16, True, id="tiny-indexer-verify-frame-from-30-across-the-ring"),
        pytest.param(TINY, 16, 3, range(32, 48), 32, False, id="tiny-ratio-8-prompt-chunk-from-32"),
        pytest.param(FITTING, 16, 2, range(58, 64), 16, False, id="fitting-indexer-verify-frame-from-58"),
        pytest.param(FITTING, 16, 2, range(64, 70), 64, True, id="fitting-indexer-verify-frame-from-64-scores"),
        pytest.param(FLASH_0731, 32, 0, range(4093, 4094), 0, False, id="flash-window-only-decode-at-4093"),
        pytest.param(FLASH_0731, 32, 2, range(4093, 4094), 1024, True, id="flash-indexer-decode-at-4093"),
        pytest.param(FLASH_0731, 32, 3, range(4093, 4099), 64, False, id="flash-ratio-128-verify-frame-from-4093"),
        pytest.param(PRO_0813, 32, 2, range(4093, 4099), 1024, False, id="pro-indexer-verify-frame-from-4093-fits"),
        pytest.param(PRO_0813, 32, 2, range(4096, 4128), 2048, True, id="pro-indexer-prompt-chunk-from-4096-scores"),
        pytest.param(FLASH_0731, 32, 3, range(8316, 8322), 256, False, id="flash-ratio-128-verify-frame-from-8316"),
        pytest.param(FLASH_0731, 32, 2, range(8192, 8224), 4096, True, id="flash-indexer-prompt-chunk-from-8192"),
    ],
)
def test_each_layer_kind_reads_its_rotary_rows_slots_lanes_and_mask_from_one_pass(
    config, rows, layer, frame, read, scored
):
    """One pass over a frame gives a layer of each kind, at the frame's widest read, the rows of its rope kind's table
    at the frame's positions, each position modulo the ring's slots, its lanes as contiguous int32 (the window's, then
    its visible entries in entry order where no score picks them), and where its indexer scores the mask of the
    entries it may not pick, each equal to the oracle's. The reads and whether they score are by hand: the fitting
    indexer from 64 sees 17 entries from 67 and reads 64; Flash's indexer at 4,093 sees 1,023 entries and reads the
    rung of 1,024, past its k of 512; Pro's verify frame from 4,093 sees at most 1,024 and reads 1,024, its k; its
    chunk from 4,096 sees 1,025 from 4,099 and reads 2,048. At the served 262,144 positions Flash's ratio-128 frame
    from 8,316 sees 65 entries from 8,319 and reads the rung of 256, and its indexer's chunk from 8,192 sees 2,049
    from 8,195 and reads 4,096. A gather from the other rope kind's table, a slot taken
    modulo another ring, a lane list shifted by a row or a ring, an entry shown to a row before its window closes, the
    joined lanes of a fitting read given to a scoring one, the mask read at another width, or a buffer the frame's
    reads leave unwritten moves a value, and every layer of the kind would read it."""
    plans = [layer_plan(config, each) for each in range(config.n_layers)]
    ropes = {kind: rope_table(config, compressed=kind, device=CPU) for kind in (True, False)}
    frame_index = FrameIndex(config, ((plan, ropes[bool(plan.ratio)]) for plan in plans), rows, alloc)
    positions = torch.tensor(frame)
    plan = layer_plan(config, layer)
    layer_keys = [key(plan, p) for p in frame]
    frame_index.write(positions, {plan: layer_keys})
    index = frame_index.layer(plan, layer_keys, positions)
    expected_slots, expected_lanes, expected_hidden = oracle(config, rows, frame, plan.ratio, read, scored=scored)
    table = ropes[bool(plan.ratio)]
    assert torch.equal(index.freqs, torch.stack([table[p] for p in frame]))
    assert index.slots.tolist() == expected_slots
    assert (index.lanes.dtype, index.lanes.is_contiguous(), index.lanes.tolist()) == (
        torch.int32,
        True,
        expected_lanes,
    )
    assert (None if index.hidden is None else index.hidden.tolist()) == expected_hidden
