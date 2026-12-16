"""The allocator cap a checkpoint step's memory test runs each real stage under and the budget the run is held to
(HEADROOM-4), on the CPU in the unit lane, so the rule holds before a box runs a model's real stages under it.

The figures are the fifth RTX 4090 run's at the default cut [0, 22), [22, 46) and [46, 64): each stage's weights and
one session's state by hand from the checkpoint, the tail's drafter cache with them, and the bytes that run measured in
use outside the allocator before each stage's load. The excess is the RTX 4090's row for Qwen3.8-27B, 2,226,507,328
bytes, and the drift margin 300,000,000.
"""

from typing import Final

import pytest

from pluralis.engine.plugins.memory import UnmeasuredHeadroomError
from pluralis.engine.plugins.qwen3_5.config import QWEN38_27B_ID
from pluralis.testing.memory_budget import HeadroomExceededError, allocator_cap, cap_excess_bytes

# units: bytes, the RTX 4090's total as torch.cuda.mem_get_info reported it
RTX_4090_BYTES: Final = 25_250_627_584
# units: bytes, the excess the RTX 4090's measured run took for Qwen3.8-27B, by hand from its record
EXCESS: Final = 2_226_507_328
# units: bytes, 1 MiB
MIB: Final = 1_048_576
RTX_4090: Final = "NVIDIA GeForce RTX 4090"


@pytest.mark.unit
@pytest.mark.assertion("HEADROOM-4")
@pytest.mark.parametrize(
    ("stage_bytes", "context_bytes", "allowed", "budget"),
    [
        (19_733_885_376, 435_224_576, 21_525_168_128, 22_260_392_704),
        (18_751_551_360, 550_567_936, 20_427_490_752, 21_278_058_688),
        (20_030_054_080, 550_567_936, 21_705_993_472, 22_556_561_408),
    ],
    ids=["the head", "the body", "the tail with its drafter"],
)
def test_a_real_stage_is_capped_at_its_bytes_and_the_excess_less_the_context(
    stage_bytes, context_bytes, allowed, budget
):
    """Each stage, given a budget of its weights and state and the RTX 4090's headroom, the measured excess and the
    300,000,000-byte drift margin, has its allocator capped at that budget less the margin and less the bytes outside
    the allocator, 21,525,168,128, 20,427,490,752 and 21,705,993,472 by hand, that share of the device's 25,250,627,584
    bytes the fraction torch takes, and its whole run is held to that budget, 22,260,392,704, 21,278,058,688 and
    22,556,561,408. A cap that adds the context instead of taking it off, or gives the allocator the margin, leaves the
    context's growth after the cap nowhere to go; a budget without the margin fails a run on the 107 MB the head's
    context grew as its kernels loaded."""
    cap = allocator_cap(
        budget_bytes=budget,
        stage_bytes=stage_bytes,
        context_bytes=context_bytes,
        total_bytes=RTX_4090_BYTES,
    )
    assert (cap.allowed_bytes, cap.fraction, cap.budget_bytes) == (
        allowed,
        pytest.approx(allowed / RTX_4090_BYTES, rel=1e-12),
        budget,
    )


@pytest.mark.unit
@pytest.mark.assertion("HEADROOM-4")
def test_a_context_one_mib_past_the_excess_is_refused():
    """A device whose bytes outside the allocator are 1 MiB past the excess is refused before the stage loads, since
    its cap would leave the allocator 1 MiB less than the tail's own weights and state. A cap that took it would fail
    the stage's load or its state for want of memory, and the failure would read as the stage's, not the headroom's."""
    with pytest.raises(
        HeadroomExceededError,
        match=f"^{EXCESS + MIB:,} bytes in use outside the allocator are past the {EXCESS:,} bytes the cap gives "
        "beyond the stage's own$",
    ):
        allocator_cap(
            budget_bytes=22_556_561_408,
            stage_bytes=20_030_054_080,
            context_bytes=EXCESS + MIB,
            total_bytes=RTX_4090_BYTES,
        )


@pytest.mark.unit
@pytest.mark.assertion("HEADROOM-4")
@pytest.mark.parametrize(
    ("card", "measuring", "excess"),
    [
        pytest.param(RTX_4090, None, EXCESS, id="a-measured-card-takes-its-row"),
        pytest.param("NVIDIA GeForce RTX 5090", 2 * 2**30, 2 * 2**30, id="a-measuring-run-takes-its-own"),
        pytest.param(RTX_4090, 2**30, 2**30, id="a-measuring-run-on-a-measured-card-takes-its-own"),
    ],
)
def test_a_stage_is_capped_at_its_cards_measured_excess_or_a_measuring_runs_own(card, measuring, excess):
    """A run held to the measured headroom caps each stage at the excess its card's row records for the model,
    2,226,507,328 bytes on the RTX 4090; a measuring run caps at the excess it names, on any card, so it can measure a
    card with no row or measure a measured one again. A cap from another card's row, or one that ignored the measuring
    run's, would hold the stage to a figure no run measured on its card."""
    assert cap_excess_bytes(card, QWEN38_27B_ID, measuring=measuring) == excess


@pytest.mark.unit
@pytest.mark.assertion("HEADROOM-4")
def test_a_card_no_run_measured_is_refused_without_a_measuring_run():
    """A stage on a card no run measured for Qwen3.8-27B, and no measuring run named, is refused by name before it
    loads, so no default headroom stands in for the measurement the card lacks."""
    with pytest.raises(UnmeasuredHeadroomError, match=f"{QWEN38_27B_ID} on NVIDIA GeForce RTX 5090"):
        cap_excess_bytes("NVIDIA GeForce RTX 5090", QWEN38_27B_ID, measuring=None)
