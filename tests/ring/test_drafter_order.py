"""Each drafter's refusals of a commit, an advance or a block out of order (DRAFTER-1, DRAFTER-2), on each model
plugin's drafter at its tiny configuration on the CPU.

The tail writes each committed position's tap into the drafter's state once and in order, and drafts the next block
from the first position whose tap is not committed (`pluralis.engine.ports.DrafterPort`). A commit from anywhere else
writes a position twice or skips one, and a block anchored anywhere else drafts from a history that disagrees with the
committed one. The verifier keeps the target's law whatever the drafts are, so either fault would show only as lost
acceptance, with no error. Each drafter refuses both by name instead. The cases run on DSpark at the tiny DeepSeek V4,
on the MTP layer at the tiny Qwen3.5 and on DFlash at the tiny MiMo-V2, each fed the taps its plugin's own one-stage
tail computes. A new drafter joins with an entry like `DSPARK` and its rows in the tables.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Final

import pytest
import torch

from pluralis.cli.ring_cut import DEEPSEEK_V4_TINY, QWEN_TINY, RingModel, prefill_chunk, ring_model
from pluralis.engine.backends.cpu import CpuBackend
from pluralis.engine.plugins.deepseek_v4 import drafter as dspark
from pluralis.engine.plugins.deepseek_v4.plugin import DeepSeekV4Plugin
from pluralis.engine.plugins.mimo_v2 import drafter as dflash
from pluralis.engine.plugins.mimo_v2.config import MIMO_V2_TINY_ID
from pluralis.engine.plugins.mimo_v2.plugin import MiMoV2Plugin
from pluralis.engine.plugins.qwen3_5 import mtp
from pluralis.engine.plugins.qwen3_5.plugin import Qwen35Plugin
from pluralis.engine.ports import DrafterPort, ModelPlugin
from pluralis.testing.manifests import RingStage, manifest, profile

K: Final = 3
SEQUENCE: Final = (17, 301, 4, 99, 250, 7, 412)
# why: each case first commits the taps and tokens of positions 0 to 4, so position 5 is the first uncommitted one
PROMPT: Final = 5


@dataclass(frozen=True, slots=True, kw_only=True)
class DrafterCase:
    """The drafter a case runs, named by its tiny model and its plugin, with the three refusals it raises."""

    model: RingModel
    plugin: Callable[[], ModelPlugin]
    commit_refusal: type[ValueError]
    advance_refusal: type[ValueError]
    anchor_refusal: type[ValueError]


DSPARK: Final = DrafterCase(
    model=DEEPSEEK_V4_TINY,
    plugin=DeepSeekV4Plugin,
    commit_refusal=dspark.CommitOrderError,
    advance_refusal=dspark.CommitOrderError,
    anchor_refusal=dspark.AnchorError,
)
MTP: Final = DrafterCase(
    model=QWEN_TINY,
    plugin=Qwen35Plugin,
    commit_refusal=mtp.CommitOrderError,
    advance_refusal=mtp.AdvanceError,
    anchor_refusal=mtp.AnchorError,
)
DFLASH: Final = DrafterCase(
    model=ring_model(MIMO_V2_TINY_ID, 3),
    plugin=MiMoV2Plugin,
    commit_refusal=dflash.CommitOrderError,
    advance_refusal=dflash.CommitOrderError,
    anchor_refusal=dflash.AnchorError,
)


@dataclass(frozen=True, slots=True, kw_only=True)
class Tail:
    """A drafter loaded for a one-stage ring, with the taps that ring's tail computes for SEQUENCE, [7, tap width] in
    bf16."""

    drafter: DrafterPort
    taps: torch.Tensor


def one_stage_tail(case: DrafterCase, backend: CpuBackend) -> Tail:
    """The case's drafter, loaded for a ring of one stage holding every layer of its model with the coordinator on it,
    and the taps that stage computes for SEQUENCE as one prompt chunk of the model's test-ring width; no address is
    ever dialled."""
    ring = manifest(
        [RingStage(node_id="node-0", address="127.0.0.1:29600", layer_start=0, layer_end=case.model.layers)],
        execution=profile(draft_length=K, prefill_chunk_positions=prefill_chunk(case.model.model_id)),
        model=case.model,
    )
    plugin = case.plugin()
    stage = plugin.load_stage(ring, 0, backend)
    taps = stage.prefill(stage.new_state(K), 0, SEQUENCE, None).taps
    assert taps is not None
    return Tail(drafter=plugin.load_drafter(ring, backend), taps=taps)


@pytest.fixture(scope="module")
def tails() -> dict[DrafterCase, Tail]:
    """Each drafter with its tail's taps, on the CPU backend, which runs one thread and deterministic algorithms for
    the whole worker process."""
    backend = CpuBackend()
    return {case: one_stage_tail(case, backend) for case in (DSPARK, MTP, DFLASH)}


def argmax(slot: int, logits: torch.Tensor) -> torch.Tensor:
    """The point-mass draft, the slot's argmax."""
    del slot
    return logits.argmax()


@pytest.mark.assertion("DRAFTER-1")
@pytest.mark.parametrize(
    ("case", "start", "message"),
    [
        pytest.param(DSPARK, 6, "from position 6, with 5 positions committed", id="dspark-ahead"),
        pytest.param(DSPARK, 4, "from position 4, with 5 positions committed", id="dspark-behind"),
        pytest.param(MTP, 6, "from position 6, with 5 committed", id="mtp-ahead"),
        pytest.param(MTP, 4, "from position 4, with 5 committed", id="mtp-behind"),
        pytest.param(DFLASH, 6, "from position 6, with 5 positions committed", id="dflash-ahead"),
        pytest.param(DFLASH, 4, "from position 4, with 5 positions committed", id="dflash-behind"),
    ],
)
def test_a_commit_from_anywhere_but_the_first_uncommitted_position_is_refused(tails, case, start, message):
    """After the prompt's commit, a commit from position 6 would skip position 5 and one from position 4 would write
    position 4 again, and either would leave the drafter counting positions whose taps it doesn't hold. Each drafter
    refuses both by name, with the start and the committed count."""
    tail = tails[case]
    state = tail.drafter.new_state()
    tail.drafter.commit(state, 0, tail.taps[:PROMPT], SEQUENCE[:PROMPT])
    with pytest.raises(case.commit_refusal, match=message):
        tail.drafter.commit(state, start, tail.taps[start : start + 1], SEQUENCE[start : start + 1])


@pytest.mark.assertion("DRAFTER-1")
@pytest.mark.parametrize(
    ("taps", "tokens", "message"),
    [
        pytest.param(2, 1, "of 2 taps and 1 tokens from position 5", id="fewer-tokens-than-taps"),
        pytest.param(1, 2, "of 1 taps and 2 tokens from position 5", id="more-tokens-than-taps"),
    ],
)
def test_an_mtp_commit_whose_tokens_are_not_one_per_tap_is_refused(tails, taps, tokens, message):
    """The MTP layer's row at a position reads that position's tap with the next position's token. A commit with
    fewer tokens than taps would drop its newest tap, so the next commit would write that position's row from the tap
    before it, and one with more tokens would read a tap that isn't there. The MTP drafter refuses both by name, with
    both counts."""
    tail = tails[MTP]
    state = tail.drafter.new_state()
    tail.drafter.commit(state, 0, tail.taps[:PROMPT], SEQUENCE[:PROMPT])
    with pytest.raises(MTP.commit_refusal, match=message):
        tail.drafter.commit(state, PROMPT, tail.taps[PROMPT : PROMPT + taps], SEQUENCE[PROMPT : PROMPT + tokens])


@pytest.mark.assertion("DRAFTER-1")
@pytest.mark.parametrize(
    ("case", "start", "message"),
    [
        pytest.param(DSPARK, 6, "from position 6, with 5 positions committed", id="dspark-ahead"),
        pytest.param(DSPARK, 4, "from position 4, with 5 positions committed", id="dspark-behind"),
        pytest.param(MTP, 5, "an advance of 2 positions from 5, where the MTP layer reads every position", id="mtp"),
        pytest.param(DFLASH, 6, "from position 6, with 5 positions committed", id="dflash-ahead"),
        pytest.param(DFLASH, 4, "from position 4, with 5 positions committed", id="dflash-behind"),
    ],
)
def test_an_advance_from_anywhere_but_the_first_uncommitted_position_is_refused(tails, case, start, message):
    """After the prompt's commit, DSpark and DFlash each refuse an advance of two positions from position 6 or 4 by
    name, as they refuse such a commit, since it would leave the drafter counting positions it skipped or counted
    twice, and DFlash's next commit would write its ring slots at another position's rotation. The MTP
    layer, whose steps read every committed position, refuses any advance by name, even from position 5."""
    tail = tails[case]
    state = tail.drafter.new_state()
    tail.drafter.commit(state, 0, tail.taps[:PROMPT], SEQUENCE[:PROMPT])
    with pytest.raises(case.advance_refusal, match=message):
        tail.drafter.advance(state, start, 2)


@pytest.mark.assertion("DRAFTER-2")
@pytest.mark.parametrize(
    ("case", "anchor", "message"),
    [
        pytest.param(DSPARK, 6, "anchored at position 6, with 5 positions committed", id="dspark-ahead"),
        pytest.param(DSPARK, 4, "anchored at position 4, with 5 positions committed", id="dspark-behind"),
        pytest.param(MTP, 6, "anchored at position 6, with 5 positions committed", id="mtp-ahead"),
        pytest.param(MTP, 4, "anchored at position 4, with 5 positions committed", id="mtp-behind"),
        pytest.param(DFLASH, 6, "anchored at position 6, with 5 positions committed", id="dflash-ahead"),
        pytest.param(DFLASH, 4, "anchored at position 4, with 5 positions committed", id="dflash-behind"),
    ],
)
def test_a_block_anchored_anywhere_but_the_first_uncommitted_position_is_refused(tails, case, anchor, message):
    """After the prompt's commit the next block is anchored at position 5. A block anchored at 6 or at 4 would read the
    committed taps as another position's history, so its drafts would lose acceptance with no error. Each drafter
    refuses both by name, with the anchor and the committed count."""
    tail = tails[case]
    state = tail.drafter.new_state()
    tail.drafter.commit(state, 0, tail.taps[:PROMPT], SEQUENCE[:PROMPT])
    with pytest.raises(case.anchor_refusal, match=message):
        tail.drafter.draft(state, anchor, SEQUENCE[anchor], K, argmax)


@pytest.mark.assertion("DRAFTER-2")
@pytest.mark.parametrize(
    "case", [pytest.param(DSPARK, id="dspark"), pytest.param(MTP, id="mtp"), pytest.param(DFLASH, id="dflash")]
)
def test_a_block_anchored_before_any_tap_is_committed_is_refused(tails, case):
    """A fresh state holds no committed tap. Each drafter refuses a block anchored at position 0 by name, before DSpark
    would draft from an empty window, the MTP layer would start its first step from a tap it doesn't have, or DFlash
    would draft a block from an empty context, attending to itself alone."""
    tail = tails[case]
    with pytest.raises(case.anchor_refusal, match="anchored at position 0, with 0 positions committed"):
        tail.drafter.draft(tail.drafter.new_state(), 0, SEQUENCE[0], K, argmax)
