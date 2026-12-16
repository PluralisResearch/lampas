"""The tiny Qwen3.5's MTP drafter at the tail against vLLM's MTP forward over transformers' layers, within the error
margins (QMODEL-3), and its context bound against the frame codec's (QCONTEXT-1).

The reference is `pluralis.testing.reference.qwen3_5.ReferenceQwen35` in bf16, and the oracle the same model in float64
(`pluralis.testing.reference.outside_margins`); both draft from the tail's taps (`drafts_from`). Transformers' text
model gives every position's normalised last row, which is the tap. The MTP layer's forward, transcribed from vLLM's
`Qwen3_5MultiTokenPredictor`, runs one position at a time over the committed sequence, its row at p from the tap at p
and the token at p + 1; at an anchor it drafts three tokens by argmax, each step over its own previous output, and its
rows past the anchor then leave its cache. The plugin's drafter takes the same taps and tokens through `commit`, in the
chunks a ring commits them (a prompt, then 1, 2 and 4 positions, as rounds that keep 0, 1 and 3 drafts commit them),
and drafts the argmax through a point-mass `propose`. Its rows written past the anchor stay in its cache until the next
commits write those positions again, so a draft logit that reads one would differ. The 5-token prompt drafts from a
cache still short. The 250-token prompt then commits one position at a time to anchor 252, the last whose verify row,
the anchor and its three drafts at positions 252 to 255, fits the 256-position context.
"""

from dataclasses import dataclass
from typing import Final

import pytest
import torch

from pluralis.contracts.manifest import EpochManifest, Stage, TcpAddress
from pluralis.contracts.plan import Operation, Plan, PlanRow
from pluralis.contracts.profile import DraftingRule, ExecutionProfile, SamplingDefaults
from pluralis.engine.backends.cpu import CpuBackend
from pluralis.engine.frames.codec import FrameCodec, FrameRefusedError
from pluralis.engine.plugins.qwen3_5.config import TINY, TINY_TIED
from pluralis.engine.plugins.qwen3_5.mtp import DraftShapeError
from pluralis.engine.plugins.qwen3_5.plugin import Qwen35Plugin
from pluralis.engine.plugins.qwen3_5.weights import SeededWeights
from pluralis.engine.ports import DrafterPort, StageModelPort
from pluralis.testing.frames import build_frame
from pluralis.testing.reference import outside_margins
from pluralis.testing.reference.qwen3_5 import ReferenceQwen35

MODEL_ID: Final = "qwen3.8-tiny"
TIED_ID: Final = "qwen3.8-tiny-tied"
K: Final = 3
CHUNK: Final = 64
SEQUENCE: Final = tuple(
    torch.randint(0, TINY.vocab_size, (TINY.max_positions,), generator=torch.Generator().manual_seed(8)).tolist()
)
# why: the tail's taps for SEQUENCE come from its first 64 positions as one prompt chunk and every later one alone
PROMPT_CHUNKS: Final = (CHUNK,)
# why: a prompt's taps are committed first, then 1, 2 and 4 more positions; each anchor is the newest committed
# token's position
AFTER_70: Final = (70, 71, 73, 77)
AFTER_5: Final = (5, 6, 8, 12)
# why: the verify row after anchor a holds positions a to a + K, so a + K + 1 <= 256 makes 252 the last anchor
LAST_FITTING: Final = TINY.max_positions - K - 1
FIRST_PAST: Final = LAST_FITTING + 1
AT_THE_CONTEXT_END: Final = (250, 251, LAST_FITTING)
ANCHORS: Final = (*AFTER_70, *AFTER_5, *AT_THE_CONTEXT_END)


def one_stage_ring(model_id: str = MODEL_ID) -> EpochManifest:
    """One stage of `model_id` holding every layer, the coordinator with the drafter on it; no address is ever
    dialled."""
    profile = ExecutionProfile(
        sampling=SamplingDefaults(temperature_milli=1000, top_p_milli=1000, agentic_top_p_milli=950),
        drafting_rule=DraftingRule.POINT_MASS,
        draft_length=K,
        prefill_chunk_positions=CHUNK,
        engine_build="dev",
        test_ring_greedy=False,
        code_prefill_frames=False,
        code_decode_frames=False,
    )
    stage = Stage(
        node_id="node-0",
        layer_start=0,
        layer_end=TINY.num_hidden_layers,
        address=TcpAddress(host="127.0.0.1", port=29_800),
    )
    return EpochManifest(
        version=1,
        ring_id="ring-1",
        ring_epoch=1,
        model_id=model_id,
        model_layer_count=TINY.num_hidden_layers,
        stages=(stage,),
        coordinator_stage=0,
        profile=profile,
    )


def tail_taps(stage: StageModelPort) -> torch.Tensor:
    """The tail's taps of every position of SEQUENCE, [256, hidden] in bf16, are computed with the first 64 positions
    as one prompt chunk and every later one alone."""
    state = stage.new_state(K)
    calls = [(0, CHUNK, stage.prefill), *((position, 1, stage.run) for position in range(CHUNK, len(SEQUENCE)))]
    taps: list[torch.Tensor] = []
    for start, count, compute in calls:
        rows = compute(state, start, SEQUENCE[start : start + count], None).taps
        assert rows is not None
        taps.append(rows)
    return torch.cat(taps)


@dataclass(frozen=True)
class Drafted:
    """One anchor's block: the logits each slot handed `propose`, [K, vocab] in fp32, the tokens `propose` chose in
    slot order, and the tuple `draft` returned."""

    logits: torch.Tensor
    chosen: tuple[int, ...]
    returned: tuple[int, ...]


def drafted_blocks(drafter: DrafterPort, taps: torch.Tensor, anchors: tuple[int, ...]) -> dict[int, Drafted]:
    """At each anchor, after committing the taps and tokens since the last one, the block drafted there, each draft the
    argmax, the lowest token id on a tie."""
    state = drafter.new_state()
    drafted: dict[int, Drafted] = {}
    committed = 0
    for anchor in anchors:
        drafter.commit(state, committed, taps[committed:anchor], SEQUENCE[committed:anchor])
        committed = anchor
        seen: list[torch.Tensor] = []
        chosen: list[int] = []

        def propose(
            slot: int, logits: torch.Tensor, seen: list[torch.Tensor] = seen, chosen: list[int] = chosen
        ) -> torch.Tensor:
            assert slot == len(seen)
            seen.append(logits.clone())
            chosen.append(int(logits.argmax()))
            return logits.argmax()

        returned = tuple(drafter.draft(state, anchor, SEQUENCE[anchor], K, propose).tolist())
        drafted[anchor] = Drafted(logits=torch.stack(seen), chosen=tuple(chosen), returned=returned)
    return drafted


@pytest.fixture(scope="module")
def backend() -> CpuBackend:
    """The CPU backend runs with one thread and deterministic algorithms for the whole worker process."""
    return CpuBackend()


@pytest.fixture(scope="module")
def stage_taps(backend) -> torch.Tensor:
    """The taps the one-stage tail computes for every position of SEQUENCE."""
    return tail_taps(Qwen35Plugin().load_stage(one_stage_ring(), 0, backend))


@pytest.fixture(scope="module")
def tails(backend, stage_taps) -> dict[str, tuple[ReferenceQwen35, ReferenceQwen35, torch.Tensor]]:
    """By model id, transformers' model and vLLM's MTP forward on the plugin's weights in bf16, the reference
    implementation, and in float64, the oracle of its declared algorithm, each running SEQUENCE once for every case,
    and the taps the one-stage tail computes for every position of SEQUENCE: the toy's, and the toy's with its output
    head tied to its embedding."""
    tied_taps = tail_taps(Qwen35Plugin().load_stage(one_stage_ring(TIED_ID), 0, backend))
    return {
        model_id: (
            ReferenceQwen35(config, SeededWeights(config)),
            ReferenceQwen35(config, SeededWeights(config), dtype=torch.float64),
            taps,
        )
        for model_id, config, taps in ((MODEL_ID, TINY, stage_taps), (TIED_ID, TINY_TIED, tied_taps))
    }


@pytest.mark.assertion("QMODEL-3")
@pytest.mark.parametrize("model_id", [MODEL_ID, TIED_ID], ids=["toy", "tied-output-head"])
def test_the_tails_taps_are_within_the_error_margins_of_the_references_normalised_last_rows(tails, model_id):
    """The taps the one-stage tail hands the drafter, at every position of SEQUENCE, are within MARGIN-1 of
    transformers' float64 normalised last rows and within KERNEL-1's gate of its bf16 ones. A tap taken before the
    final norm moves every row past them."""
    reference, oracle, taps = tails[model_id]
    expected = reference.run(SEQUENCE, prompt_chunks=PROMPT_CHUNKS).taps
    truth = oracle.run(SEQUENCE, prompt_chunks=PROMPT_CHUNKS).taps
    assert outside_margins(taps, expected, truth) is None


@pytest.mark.assertion("QMODEL-3")
@pytest.mark.parametrize(
    ("model_id", "anchors"),
    [
        pytest.param(MODEL_ID, AFTER_70, id="prompt-of-70-then-commits-of-1-2-4"),
        pytest.param(MODEL_ID, AFTER_5, id="prompt-of-5-then-commits-of-1-2-4"),
        pytest.param(MODEL_ID, AT_THE_CONTEXT_END, id="prompt-of-250-to-the-last-block-that-fits"),
        pytest.param(TIED_ID, AFTER_70, id="tied-output-head-prompt-of-70-then-commits-of-1-2-4"),
    ],
)
def test_draft_logits_are_within_the_error_margins_of_the_reference_mtp(backend, tails, model_id, anchors):
    """Each slot's logits at each anchor are within the error margins of the reference MTP's drafted from the tail's
    taps, and `draft` returns the tokens `propose` chose, in slot order. The embedding and the hidden row joined in the
    other order or normalised by each other's weights, a committed row written one position late, or a draft step at
    the anchor's position instead of the one before it moves slots past MARGIN-1 (the last on the 5- and 70-token
    prompts; on the 250-token one a shift of one position stays under the margins); a drafter that returns fewer
    drafts, or them in another order, hands the verifier drafts it never proposed. Unverified: a row a rejected draft
    wrote, read by a later block."""
    reference, oracle, taps = tails[model_id]
    drafter = Qwen35Plugin().load_drafter(one_stage_ring(model_id), backend)
    drafted = drafted_blocks(drafter, taps, anchors)
    expected = reference.drafts_from(SEQUENCE, taps, anchors=anchors, draft_length=K)
    truth = oracle.drafts_from(SEQUENCE, taps, anchors=anchors, draft_length=K)
    found = {anchor: outside_margins(drafted[anchor].logits, expected[anchor], truth[anchor]) for anchor in anchors}
    assert found == dict.fromkeys(anchors)
    assert {anchor: block.returned for anchor, block in drafted.items()} == {
        anchor: block.chosen for anchor, block in drafted.items()
    }


def verify_plan(anchor: int, tokens: tuple[int, ...]) -> Plan:
    """The next round's plan for session s, one decode row of `tokens` from `anchor`, the anchor and its drafts."""
    row = PlanRow(
        session_id="s",
        session_epoch=1,
        start_position=anchor,
        position_count=len(tokens),
        tap_count=len(tokens),
        token_ids=tokens,
    )
    return Plan(
        ring_epoch=1, fencing_token=1, plan_id=1, operation=Operation.DECODE, rows=(row,), released_sessions=()
    )


def argmax(slot: int, logits: torch.Tensor) -> torch.Tensor:
    """The point-mass draft, the slot's argmax."""
    del slot
    return logits.argmax()


@pytest.mark.assertion("QCONTEXT-1")
def test_the_drafter_drafts_a_block_only_when_its_verify_row_fits_the_context(backend, stage_taps):
    """At K = 3 in the 256-position context, anchor 252 is the last whose verify row, the anchor and three drafts at
    positions 252 to 255, fits, and the tail's frame codec takes that row. At anchor 253 the row would reach position
    256, so the drafter refuses the block, as the codec refuses the row. A guard that lets the drafts reach position
    256 hands the coordinator a block whose verify frame the stages refuse, a guard one position stricter drops the
    context's last block, and a drafter that returns no drafts at 252 sends a row of the anchor alone."""
    drafter = Qwen35Plugin().load_drafter(one_stage_ring(), backend)
    codec = FrameCodec(Qwen35Plugin().spec(MODEL_ID), head=True, copies=backend)
    state = drafter.new_state()
    drafter.commit(state, 0, stage_taps[:LAST_FITTING], SEQUENCE[:LAST_FITTING])
    drafts = drafter.draft(state, LAST_FITTING, SEQUENCE[LAST_FITTING], K, argmax).tolist()
    fitting = verify_plan(LAST_FITTING, (SEQUENCE[LAST_FITTING], *drafts))
    taken = codec.decode(build_frame(fitting, None, ()), 0)
    drafter.commit(state, LAST_FITTING, stage_taps[LAST_FITTING:FIRST_PAST], SEQUENCE[LAST_FITTING:FIRST_PAST])
    with pytest.raises(DraftShapeError, match="from anchor 253 ends at position 257, past the 256-position context"):
        drafter.draft(state, FIRST_PAST, SEQUENCE[FIRST_PAST], K, argmax)
    overflowing = verify_plan(FIRST_PAST, (SEQUENCE[FIRST_PAST],) * (K + 1))
    with pytest.raises(FrameRefusedError, match=r"position_out_of_range: rows\[0\] ends at position 257 of a 256"):
        codec.decode(build_frame(overflowing, None, ()), 0)
    assert len(drafts) == K
    assert taken.plan == fitting
