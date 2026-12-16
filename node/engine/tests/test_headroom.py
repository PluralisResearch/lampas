"""The headroom a stage needs beyond its weights and state on a card, from the run that measured it (HEADROOM-1).

The RTX 4090's row for Qwen3.8-27B comes from that run's JUnit record, `qmem-1[the-head-0-to-21]`: the head stage's
weights and state of 19,733,885,376 bytes, the allocator's peak of 21,418,213,376 reserved bytes and 542,179,328 bytes
in use outside the allocator at the sequence's end. The RTX PRO 6000's row for V4 Flash 0731 comes from its measuring
run's JUnit record, `mem-1[stage-2]`, a run of each stage on its CUDA graphs: the stage of layers 28 to 42, its weights
and state of 68,664,782,936 bytes, the allocator's peak of 70,923,583,488 reserved bytes and 881,000,448 bytes in use
outside the allocator at the sequence's end. Its row for V4 Pro 0813 comes from the JUnit record of Pro's measuring run
at K = 5, `mem-1[stage-10]`: the tail of layers 59 and 60 with DSpark, its weights and state of 75,812,147,312 bytes,
the allocator's peak of 79,077,310,464 reserved bytes and 1,097,007,104 bytes in use outside the allocator at the
menu's end. Every expected value is written by hand from those figures.
"""

import re

import pytest

from pluralis.engine.plugins.deepseek_v4.config import FLASH_0731_ID, PRO_0813_ID
from pluralis.engine.plugins.memory import UnmeasuredHeadroomError, measured_headroom
from pluralis.engine.plugins.qwen3_5.config import QWEN38_27B_ID

RTX_4090 = "NVIDIA GeForce RTX 4090"
RTX_5090 = "NVIDIA GeForce RTX 5090"
RTX_PRO_6000 = "NVIDIA RTX PRO 6000 Blackwell Server Edition"


@pytest.mark.unit
@pytest.mark.assertion("HEADROOM-1")
def test_a_cards_headroom_is_its_runs_peak_and_context_past_the_stage_and_the_drift_margin():
    """On the RTX 4090, Qwen3.8-27B's head took 21,418,213,376 + 542,179,328 - 19,733,885,376 = 2,226,507,328 bytes
    beyond its weights and state, and the card's headroom for the model is that and the 0.3 GB drift margin,
    2,526,507,328 bytes. A headroom without the context, 1,684,328,000, would cap a stage below what it ran in and
    rent cards too small for it; one without the margin leaves a later run's context growth nowhere to go; a margin
    of 0.3 GiB, 2,548,629,875, misreads the margin's 0.3 GB as binary units."""
    row = measured_headroom(RTX_4090, QWEN38_27B_ID)
    assert (row.excess_bytes, row.headroom_bytes) == (2_226_507_328, 2_526_507_328)


@pytest.mark.unit
@pytest.mark.assertion("HEADROOM-1")
@pytest.mark.parametrize(
    ("model", "excess", "headroom"),
    [
        pytest.param(FLASH_0731_ID, 3_139_801_000, 3_439_801_000, id="v4-flash-0731-its-tail-of-three-stages"),
        pytest.param(PRO_0813_ID, 4_362_170_256, 4_662_170_256, id="v4-pro-0813-its-tail-of-eleven-stages"),
    ],
)
def test_a_cards_headroom_for_a_model_is_the_excess_of_the_stage_that_took_the_most(model, excess, headroom):
    """On the RTX PRO 6000, V4 Flash 0731's stage of layers 28 to 42 on its CUDA graphs took 70,923,583,488 +
    881,000,448 - 68,664,782,936 = 3,139,801,000 bytes beyond its weights and state, more than the 1,917,718,832 and
    1,950,095,664 bytes of the stages of layers 0 to 13 and 14 to 27, and the card's headroom for the model is that and
    the 0.3 GB drift margin, 3,439,801,000 bytes. V4 Pro 0813's tail, layers 59 and 60, at K = 5 took 79,077,310,464
    + 1,097,007,104 - 75,812,147,312 = 4,362,170,256 bytes, more than the first stage's 2,018,852,216 and the middle
    stages' 2,263,741,024 to 2,670,588,512, so its headroom is 4,662,170,256 bytes. A row from Flash's stage of layers
    14 to 27 would hold its last stage to 1,189,705,336 bytes less than it ran in, one from Pro's stage of layers 53 to
    58 would hold Pro's tail to 1,691,581,744 bytes less, and one that took the bytes outside the allocator before
    Flash's load, 870,514,688, for those at the sequence's end would hold its last stage 10,485,760 bytes short."""
    row = measured_headroom(RTX_PRO_6000, model)
    assert (row.excess_bytes, row.headroom_bytes) == (excess, headroom)


@pytest.mark.unit
@pytest.mark.assertion("HEADROOM-1")
@pytest.mark.parametrize(
    ("card", "model"),
    [
        pytest.param(RTX_5090, QWEN38_27B_ID, id="qwen-on-a-card-no-run-measured"),
        pytest.param(RTX_5090, FLASH_0731_ID, id="v4-flash-on-a-card-no-run-measured"),
        pytest.param(RTX_4090, FLASH_0731_ID, id="a-measured-card-for-another-model"),
    ],
)
def test_a_card_and_model_no_run_measured_are_refused_by_name(card, model):
    """A card and model no run measured raise naming both, so a run on them stops before it rents or loads. A default
    in their place, the old 2 GiB among them, would hold a stage to a figure no run showed it fits, a lookup by the
    card alone would give V4 Flash the headroom Qwen3.8-27B took, and one by the model alone would give the RTX 5090
    the headroom V4 Flash took on the RTX PRO 6000."""
    with pytest.raises(UnmeasuredHeadroomError, match=f"{re.escape(model)} on {re.escape(card)}"):
        measured_headroom(card, model)
