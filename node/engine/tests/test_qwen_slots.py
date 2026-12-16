"""Where a decode row of the Qwen3.5 plugin keeps its recurrent states (QSLOTS-1), the rule the GPU's slot kernel runs.

The state after position p sits in slot 1 + p mod (K + 1), slot 0 being the null block the kernel skips, and a row
starts from the slot of the position before it, the last of its K + 1 indices. The CUDA decode row reads its indices
from `state.row_slots`, and QKERNEL-1 grades the GPU's kernel against the CPU reference
`gated_delta.recurrent_gated_delta_rule_in_slots`, so both are held here on the CPU, before any rental.
"""

import pytest
import torch

from pluralis.engine.kernels import gated_delta
from pluralis.engine.plugins.qwen3_5.state import row_slots

CPU = torch.device("cpu")
HEADS = 2
HEAD_DIM = 4
# why: a row of 3 positions at K = 3 from position 5, whose indices are slots 2, 3 and 4 and then slot 1, the slot of
# position 4, which holds the state the row starts from
ROW = [2, 3, 4, 1]
SLOT_COUNT = 5


@pytest.mark.unit
@pytest.mark.assertion("QSLOTS-1")
@pytest.mark.parametrize(
    ("start", "draft_length", "expected"),
    [
        pytest.param(5, 3, [2, 3, 4, 1], id="from-5-at-k3"),
        pytest.param(4, 3, [1, 2, 3, 4], id="from-4-at-k3"),
        pytest.param(0, 3, [1, 2, 3, 4], id="from-0-at-k3"),
        pytest.param(7, 0, [1], id="from-7-at-k0"),
    ],
)
def test_a_decode_row_keeps_each_position_in_its_own_slot_and_starts_from_the_slot_before_it(
    start, draft_length, expected
):
    """The slots of a decode row from `start` are 1 + p mod (K + 1) for its K + 1 positions, the last of them also the
    slot of position start - 1, where the row's starting state sits, and slot 0 never appears. A rule without the null
    block's offset would write states the kernel skips, and one a position off would start a row from another
    position's state."""
    assert row_slots(start, draft_length, CPU).tolist() == expected


@pytest.mark.unit
@pytest.mark.assertion("QSLOTS-1")
def test_the_cpu_reference_of_the_slot_kernel_starts_from_the_last_index_and_writes_each_state_to_its_own_slot():
    """Over a row of 3 positions with the indices [2, 3, 4, 1], the CPU reference of the slot kernel starts from slot
    1, writes the states after the positions into slots 2, 3 and 4, leaves slots 0 and 1 as they were, and returns the
    rule's output, each state and output equal to the plain rule's from slot 1. A reference that started from the first
    index or wrote a state one slot off would grade the GPU's kernel against the wrong slots."""
    generator = torch.Generator().manual_seed(3)
    query, key, value = (torch.randn(1, 3, HEADS, HEAD_DIM, generator=generator) for _ in range(3))
    g = -torch.rand(1, 3, HEADS, generator=generator)
    beta = torch.rand(1, 3, HEADS, generator=generator)
    slots = torch.randn(SLOT_COUNT, 1, HEADS, HEAD_DIM, HEAD_DIM, generator=generator)
    before = slots.clone()
    out = gated_delta.recurrent_gated_delta_rule_in_slots(query, key, value, g, beta, slots, torch.tensor(ROW))
    whole, after_2 = gated_delta.recurrent_gated_delta_rule(query, key, value, g, beta, before[1])
    _, after_0 = gated_delta.recurrent_gated_delta_rule(
        query[:, :1], key[:, :1], value[:, :1], g[:, :1], beta[:, :1], before[1]
    )
    _, after_1 = gated_delta.recurrent_gated_delta_rule(
        query[:, :2], key[:, :2], value[:, :2], g[:, :2], beta[:, :2], before[1]
    )
    assert torch.equal(out, whole)
    assert torch.equal(slots[2], after_0)
    assert torch.equal(slots[3], after_1)
    assert torch.equal(slots[4], after_2)
    assert torch.equal(slots[:2], before[:2])
