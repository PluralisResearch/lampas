"""QKERNEL-1's recurrent cases time the kernel alone (QKERNEL-2), in the unit lane.

QKERNEL-1 and the gpu lane's profile time a case's call over operands the case placed on the device beforehand. Served
decode keeps a layer's recurrent slots in the kernel's own layout and hands the kernel that bank, so a case's call must
write the bank it is handed rather than lay it out or copy it first, or the timing holds the copy. Before the
placement moved out of the call, Nsight Systems measured 429 us of copy against 48.7 us of kernel over ten calls of the
48-head, one-row case on an RTX 4090.
"""

from typing import Final

import pytest
import torch

from pluralis.testing.qwen_kernel_cases import CASES

CPU: Final = torch.device("cpu")
RECURRENT_CASES: Final = [name for name in CASES if name.startswith("fused_recurrent")]
# why: a recurrent case's operands are the rule's query, key, value, decay and write strength, then the slot bank,
# then the row's slot indices
BANK: Final = 5


@pytest.mark.unit
@pytest.mark.assertion("QKERNEL-2")
@pytest.mark.parametrize("name", RECURRENT_CASES, ids=RECURRENT_CASES)
def test_a_recurrent_case_writes_the_slot_bank_it_is_handed_and_copies_none_of_it(name):
    """A recurrent case's call over placed operands returns as its slots the bank it was handed, written in place, as
    served decode writes its layer's bank. A call that copies the bank or lays it out before the kernel returns
    another tensor's storage, and a timed call then measures that copy beside the kernel."""
    case, generator = CASES[name], torch.Generator().manual_seed(0)
    placed = case.place(case.operands(lambda *shape: torch.randn(*shape, generator=generator), generator), CPU)
    _, slots = case.call(placed)
    assert slots.untyped_storage().data_ptr() == placed[BANK].untyped_storage().data_ptr()
