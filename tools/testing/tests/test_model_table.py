"""The CLI's model table against the plugins it's generated from (`pluralis.testing.model_table`)."""

import re

import pytest

from pluralis.cli import models
from pluralis.contracts.profile import SamplingDefaults
from pluralis.engine.plugins.deepseek_v4.config import FLASH_0731_ID
from pluralis.engine.plugins.mimo_v2.config import MIMO_V26_PRO_RL_ID
from pluralis.engine.plugins.qwen3_5.config import QWEN38_27B_ID
from pluralis.testing import model_table

# why: a card's sampling, temperature 1.0 and top-p 0.95, in the profile's thousandths
CARD = SamplingDefaults(temperature_milli=1000, top_p_milli=950, agentic_top_p_milli=950)


@pytest.mark.model
@pytest.mark.assertion("MODELS-1")
def test_the_clis_model_table_is_what_the_plugins_give_now():
    """The table the installed CLI reads every model's facts from is byte for byte what the generator writes from the
    plugins now, with every model the CLI names in it. A plugin change that moved a cut, a K, a position's shape or a
    stage's size, with the table left as it was, would have the CLI place and size rings from stale facts, which no
    CLI test, reading the same file, could see."""
    assert models.TABLE_FILE.read_bytes() == model_table.encoded(model_table.table()), f"run {model_table.COMMAND}"


@pytest.mark.model
@pytest.mark.assertion("MODELS-1")
@pytest.mark.parametrize(
    ("model_id", "draft_lengths", "prefill_chunks", "samplings", "setting"),
    [
        (MIMO_V26_PRO_RL_ID, {MIMO_V26_PRO_RL_ID: 7}, {}, {MIMO_V26_PRO_RL_ID: CARD}, "prefill chunk"),
        (QWEN38_27B_ID, {}, {QWEN38_27B_ID: 64}, {QWEN38_27B_ID: CARD}, "draft length"),
        (FLASH_0731_ID, {FLASH_0731_ID: 5}, {FLASH_0731_ID: 32}, {}, "sampling"),
    ],
    ids=["mimo-names-no-prefill-chunk", "qwen-names-no-draft-length", "flash-names-no-sampling"],
)
def test_a_model_with_ring_cuts_and_a_store_manifest_must_name_each_ring_setting(
    model_id, draft_lengths, prefill_chunks, samplings, setting
):
    """Ring settings that leave one out for a model with ring cuts and a store manifest, MiMo-V2.6-Pro-RL's prefill
    chunk, Qwen3.8-27B's K or V4 Flash's card's sampling: the generator refuses them in one line naming the model and
    the setting. A generator that wrote `null` there would send that model's rings the ring lane's 16-position chunk
    or the lane's DeepSeek V4 card, as `up` served MiMo at top-p 1.0 where its card says 0.95, or leave its K to be
    refused only once a user asked `up` for its ring."""
    expected = f"^{re.escape(model_id)} has ring cuts and a store manifest but its plugin names no {setting} for its"

    with pytest.raises(ValueError, match=expected):
        model_table.ring_settings(model_id, draft_lengths, prefill_chunks, samplings)
