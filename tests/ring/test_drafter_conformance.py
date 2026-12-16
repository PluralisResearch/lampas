"""DSpark at the tail of the tiny DeepSeek V4 against DeepSeek's own `forward_spec` within the error margins (MODEL-3),
its context bound against the rotary table's and the frame codec's (CONTEXT-1), and the draft length the plugin
refuses (PARTITION-1).

The reference is the vendored model driven one token at a time, twice: in bf16, the reference implementation, and in
float64, the oracle of its declared algorithm, with DeepSeek's fixed fp32 steps kept (`ReferenceV4`'s `dtype`). After
each position `forward_spec` takes that position's taps, writes them into every DSpark block's window and drafts the
block anchored at the next position, so its drafts at an anchor saw the taps of every position before it, once each.
The plugin's drafter takes the stage's taps through `commit`, in the chunks a ring commits them (a prompt, then 1, 2
and 4 positions), and drafts the argmax through a point-mass `propose`, as the reference does at temperature 0. Both
references draft from the same taps (`ReferenceV4.drafts_from`) and the same anchor token, and each later slot adds the
Markov bias of its own path's previous draft. With kernels batched, no two of them are compared by bits or tokens,
since a row may round by how a call holds it and by the CPU it runs on: each slot's logits are within MARGIN-1 of the
float64 oracle (each row's largest error at most 4 times the bf16 reference's own, both floored at 4 ulps of fp32 at
the row's largest value) and each row within KERNEL-1's gate of the bf16 reference, and the stage's taps are held the
same way to the target's float64 run, floored at 4 ulps of bf16. With each logit within its bar of the oracle's, and
the reference's within its own error, a slot's top-1 token can differ from the reference's only where the reference's
top two sit within twice the bar plus twice its own error, so every flip the margins pass is a near tie by
construction. The 40-token prompt drafts from a window that has wrapped; the 5-token prompt drafts from a 16-slot
window that is still filling, where a block reads only the committed slots; the 248-token prompt drafts up to anchor
250, the last whose verify row, the anchor and its five drafts at positions 250 to 255, fits the 256-position context,
and the taps of all 256 positions are compared. MODEL-3 and CONTEXT-1 run on both tiny configurations, one with bf16
weights and one with V4 Flash's formats, where DSpark's projection of the taps and each block's query, key and output
projections are fp8 and its routed experts fp4. The two share the vocabulary, the context, the layers and the block
size.

On the seeded weights the margins can't tell a tap read from one hyper-connection stream, or a Markov bias taken from
the anchor's token, from rounding: the four streams sit within 1.1% of a row's largest value at the tap layers, under
the bf16 floor's 3.1%, and the bias moves a slot's logits by at most 1.9 times the bf16 reference's own error. One test
runs the bf16 tiny on weights whose streams part and whose Markov head's two matrices are 32 times the seeded ones, so
its bias is 1,024 times (`PartedWeights`), where both defects move rows far past the margins. Unverified: at fp8-fp4
anchor 250 the float64 oracle's slot-1 token differs from the bf16 reference's, so its slot-2 Markov bias differs and
the bf16 reference's own error on that row is 0.30, which leaves MARGIN-1 loose there and KERNEL-1's gate the binding
check."""

from dataclasses import dataclass

import msgspec
import pytest
import torch

from pluralis.contracts.manifest import EpochManifest, Stage, TcpAddress
from pluralis.contracts.plan import Operation, Plan, PlanRow
from pluralis.contracts.profile import DraftingRule, ExecutionProfile, SamplingDefaults
from pluralis.engine.backends.cpu import CpuBackend
from pluralis.engine.frames.codec import FrameCodec, FrameRefusedError
from pluralis.engine.plugins.deepseek_v4.config import (
    CONFIGS,
    TINY,
    V4Config,
    keeps_attention_state_in_fp8,
    runs_fp8_gemms_on_deep_gemm,
)
from pluralis.engine.plugins.deepseek_v4.drafter import DraftShapeError, DSparkDrafter
from pluralis.engine.plugins.deepseek_v4.model import StageModel
from pluralis.engine.plugins.deepseek_v4.plugin import DeepSeekV4Plugin
from pluralis.engine.plugins.deepseek_v4.weights import SeededWeights
from pluralis.engine.plugins.partition import PartitionError
from pluralis.engine.ports import DrafterPort, StageModelPort
from pluralis.testing.frames import build_frame
from pluralis.testing.reference import outside_margins
from pluralis.testing.reference.deepseek_v4 import ReferenceV4

BLOCK = TINY.dspark_block_size
# why: the bf16 tiny configuration and the one with V4 Flash's weight formats
MODELS = (
    pytest.param("deepseek-v4-tiny", id="bf16"),
    pytest.param("deepseek-v4-tiny-quantised", id="fp8-fp4"),
)
SEQUENCE = tuple(
    torch.randint(0, TINY.vocab_size, (TINY.max_positions,), generator=torch.Generator().manual_seed(7)).tolist()
)
# why: a prompt's taps are committed first, then 1, 2 and 4 more positions, as rounds that accept 0, 1 and 3 drafts
# commit them; each anchor is the newest committed token's position
AFTER_40 = (40, 41, 43, 47)
AFTER_5 = (5, 6, 8, 12)
# why: the verify row after anchor a holds positions a to a + 5 at K = 5, so a + 5 + 1 <= 256 makes 250 the last
# anchor
LAST_FITTING = TINY.max_positions - BLOCK - 1
FIRST_PAST = LAST_FITTING + 1
AT_THE_CONTEXT_END = (LAST_FITTING - 2, LAST_FITTING - 1, LAST_FITTING)
# why: a block anchored at a rotates positions a to a + 4, so with one draft the block binds before its verify row
# does, and 251 is the last anchor
LAST_BLOCK_FITTING = TINY.max_positions - BLOCK
FIRST_BLOCK_PAST = LAST_BLOCK_FITTING + 1
# why: the tiny model's taps are layers 5, 6 and 7, so a tail from layer 6 takes layer 5's tap from its input; 48
# positions pass the window's wrap at 16, close ratio-4 and ratio-8 windows on the head and reach the last anchor of
# AFTER_40
TAP_AT_THE_INPUT = 6
INPUT_TAP_POSITIONS = 48
BF16_MODEL = "deepseek-v4-tiny"
# why: the post part of a target layer's hyper-connection bases and the weight added to its combination's diagonal,
# which part the four streams to 66% of a row's largest value at the tap layers (1.1% on the seeded weights), and the
# Markov head's scale, which lifts a slot's bias to several logits while keeping slots 0 and 1's top two 0.048 or more
# apart at anchors 40 to 47 on the bf16 tiny, about 8 times what the largest move a runner's rounding has made (0.0029
# a logit) closes when it moves both logits, so no slot flips on a correct drafter and the next slot's bias stays
# shared with the references; a flip there would hand the next slot another token's bias and fail it
PARTED_POST = (2.0, -2.0, 1.0, -1.0)
PARTED_COMBINATION = 4.0
MARKOV_SCALE = 32.0


def one_stage_ring(draft_length: int, model_id: str = "deepseek-v4-tiny") -> EpochManifest:
    """One stage holding every layer, the coordinator with the drafter on it; no address is ever dialled."""
    profile = ExecutionProfile(
        sampling=SamplingDefaults(temperature_milli=1000, top_p_milli=1000, agentic_top_p_milli=950),
        drafting_rule=DraftingRule.POINT_MASS,
        draft_length=draft_length,
        prefill_chunk_positions=32,
        engine_build="dev",
        test_ring_greedy=False,
        code_prefill_frames=False,
        code_decode_frames=False,
    )
    stage = Stage(
        node_id="node-0", layer_start=0, layer_end=TINY.n_layers, address=TcpAddress(host="127.0.0.1", port=29_600)
    )
    return EpochManifest(
        version=1,
        ring_id="ring-1",
        ring_epoch=1,
        model_id=model_id,
        model_layer_count=TINY.n_layers,
        stages=(stage,),
        coordinator_stage=0,
        profile=profile,
    )


def two_stage_ring(tail_start: int, model_id: str) -> EpochManifest:
    """The one-stage ring cut before layer `tail_start`, the coordinator with the drafter on the tail."""
    cuts = ((0, tail_start), (tail_start, TINY.n_layers))
    stages = tuple(
        Stage(
            node_id=f"node-{index}", layer_start=start, layer_end=end, address=TcpAddress(host="127.0.0.1", port=port)
        )
        for index, ((start, end), port) in enumerate(zip(cuts, (29_600, 29_601), strict=True))
    )
    return msgspec.structs.replace(one_stage_ring(BLOCK, model_id), stages=stages, coordinator_stage=1)


def taps_one_position_at_a_time(stage: StageModelPort, token_ids: tuple[int, ...]) -> torch.Tensor:
    """The tail's taps of every position, each position run alone, [n, 3 * dim] in bf16."""
    state = stage.new_state(BLOCK)
    rows: list[torch.Tensor] = []
    for position, token in enumerate(token_ids):
        taps = stage.run(state, position, [token], None).taps
        assert taps is not None
        rows.append(taps)
    return torch.cat(rows)


@dataclass(frozen=True)
class Drafted:
    """One anchor's block. It holds the Markov-biased logits each slot handed `propose`, [block, vocab] in fp32, the
    tokens `propose` chose in slot order, and the tuple `draft` returned."""

    logits: torch.Tensor
    chosen: tuple[int, ...]
    returned: tuple[int, ...]


def drafted_blocks(drafter: DrafterPort, taps: torch.Tensor, anchors: tuple[int, ...]) -> dict[int, Drafted]:
    """At each anchor, after committing the taps since the last one, the block drafted there, each draft the argmax,
    the lowest token id on a tie."""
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

        returned = tuple(drafter.draft(state, anchor, SEQUENCE[anchor], BLOCK, propose).tolist())
        drafted[anchor] = Drafted(logits=torch.stack(seen), chosen=tuple(chosen), returned=returned)
    return drafted


class PartedWeights:
    """The seeded weights of `config` with every target layer's hyper-connection bases given PARTED_POST as their post
    part and PARTED_COMBINATION added to their combination's diagonal, and the Markov head's two matrices scaled by
    MARKOV_SCALE, a power of two that bf16 holds exactly."""

    def __init__(self, config: V4Config) -> None:
        self._seeded = SeededWeights(config)
        self._streams = config.hc_mult

    def names(self) -> tuple[str, ...]:
        """Every tensor name of the model."""
        return self._seeded.names()

    def tensor(self, name: str) -> torch.Tensor:
        """The seeded tensor called `name`, parted or scaled where the class says."""
        tensor = self._seeded.tensor(name)
        if name.startswith("layers.") and name.endswith(("hc_attn_base", "hc_ffn_base")):
            parted = tensor.clone()
            parted[self._streams : 2 * self._streams] = torch.tensor(PARTED_POST)
            parted[2 * self._streams :] += PARTED_COMBINATION * torch.eye(self._streams).flatten()
            return parted
        if name.endswith(("markov_w1.weight", "markov_w2.weight")):
            return (tensor.float() * MARKOV_SCALE).to(tensor.dtype)
        return tensor


@pytest.fixture(scope="module")
def backend() -> CpuBackend:
    """The CPU backend runs one thread and deterministic algorithms for the whole worker process."""
    return CpuBackend()


@pytest.fixture(scope="module", params=MODELS)
def model_id(request: pytest.FixtureRequest) -> str:
    """Each tiny configuration's model id, the plugin's and the reference's."""
    return request.param


@pytest.fixture(scope="module")
def reference(model_id: str) -> ReferenceV4:
    """DeepSeek's reference in bf16 on the plugin's weights, the reference implementation; it runs SEQUENCE once for
    every case."""
    config = CONFIGS[model_id]
    return ReferenceV4(config, SeededWeights(config))


@pytest.fixture(scope="module")
def oracle(model_id: str) -> ReferenceV4:
    """The same reference in float64, the oracle of its declared algorithm; it runs SEQUENCE once for every case."""
    config = CONFIGS[model_id]
    return ReferenceV4(config, SeededWeights(config), dtype=torch.float64)


@pytest.fixture(scope="module")
def stage_taps(backend, model_id) -> torch.Tensor:
    """The taps the one-stage tail computes for every position of SEQUENCE, [256, 3 * dim] in bf16."""
    stage = DeepSeekV4Plugin().load_stage(one_stage_ring(BLOCK, model_id), 0, backend)
    return taps_one_position_at_a_time(stage, SEQUENCE)


@pytest.fixture(scope="module")
def reference_drafts(reference, oracle, stage_taps) -> tuple[dict[int, torch.Tensor], dict[int, torch.Tensor]]:
    """The logits the bf16 reference and the float64 oracle draft each block from, by anchor, from the stage's taps."""
    return reference.drafts_from(SEQUENCE, stage_taps), oracle.drafts_from(SEQUENCE, stage_taps)


@pytest.mark.slow
@pytest.mark.assertion("MODEL-3")
def test_the_stages_taps_are_within_the_error_margins_of_the_references(reference, oracle, stage_taps):
    """The taps the one-stage tail hands the drafter at all 256 positions are within MARGIN-1 of DeepSeek's in float64
    and each row within KERNEL-1's gate of them in bf16. A GEMM that applies a scale twice or takes another block's
    scale, in V4 Flash's formats, or the three taps in another order, moves rows past MARGIN-1. Slow: it alone needs
    both references' runs over the whole context."""
    assert outside_margins(stage_taps, reference.taps(SEQUENCE), oracle.taps(SEQUENCE)) is None


@pytest.mark.slow
@pytest.mark.assertion("MODEL-3")
@pytest.mark.parametrize(
    "anchors",
    [
        pytest.param(AFTER_40, id="prompt-of-40-in-a-wrapped-window"),
        pytest.param(AFTER_5, id="prompt-of-5-in-a-filling-window"),
        pytest.param(AT_THE_CONTEXT_END, id="to-the-last-block-that-fits"),
    ],
)
def test_draft_logits_are_within_the_error_margins_of_the_reference_forward_spec(
    backend, model_id, stage_taps, reference_drafts, anchors
):
    """From the stage's taps, each slot's logits at each anchor are within MARGIN-1 of DeepSeek's `forward_spec` in
    float64 and within KERNEL-1's gate of it in bf16, and `draft` returns the tokens `propose` chose, in slot order. In
    V4 Flash's formats a GEMM that applies a scale twice or takes another block's scale, or DSpark's projection of the
    taps scaled twice, moves a slot's row past MARGIN-1; a commit that writes a tap before it is copied in moves rows
    past MARGIN-1 at every bf16 anchor and at 5 of 11 in V4 Flash's formats, and past KERNEL-1's gate alone at the
    other 6; a window read past its committed slots moves rows past one or the other; and a drafter that returns fewer
    drafts, or them in another order, hands the verifier drafts it never proposed. Slow: its first case runs both
    references' drafts over the whole context, over two minutes on a 2-CPU runner for V4 Flash's formats."""
    drafter = DeepSeekV4Plugin().load_drafter(one_stage_ring(BLOCK, model_id), backend)
    drafted = drafted_blocks(drafter, stage_taps, anchors)
    expected, truth = reference_drafts
    outside = {anchor: outside_margins(drafted[anchor].logits, expected[anchor], truth[anchor]) for anchor in anchors}
    assert outside == dict.fromkeys(anchors)
    assert {anchor: block.returned for anchor, block in drafted.items()} == {
        anchor: block.chosen for anchor, block in drafted.items()
    }


@pytest.mark.assertion("MODEL-3")
def test_a_tail_one_layer_past_a_tap_layer_takes_that_tap_from_its_input_and_drafts_from_it(
    backend, model_id, reference, oracle
):
    """A ring cut before layer 6, one past DSpark's first tap layer, 5, hands its tail's drafter taps within the
    error margins of DeepSeek's reference over the first 48 positions, layer 5's from the tail's input streams, the
    head's output for the position, then layers 6 and 7's, and the drafter on that tail drafts within them of
    `forward_spec` from those taps at anchors 40 to 47. A tail that left that tap out hands the drafter taps of another
    width, and one that took it after its own first layer or put it after the others moves their rows past the
    margins."""
    ring = two_stage_ring(TAP_AT_THE_INPUT, model_id)
    head, tail = (DeepSeekV4Plugin().load_stage(ring, index, backend) for index in (0, 1))
    states = (head.new_state(BLOCK), tail.new_state(BLOCK))
    rows: list[torch.Tensor] = []
    for position, token in enumerate(SEQUENCE[:INPUT_TAP_POSITIONS]):
        hidden = head.run(states[0], position, [token], None).hidden
        taps = tail.run(states[1], position, [token], hidden).taps
        assert taps is not None
        rows.append(taps)
    tail_taps = torch.cat(rows)
    drafted = drafted_blocks(DeepSeekV4Plugin().load_drafter(ring, backend), tail_taps, AFTER_40)
    tokens = SEQUENCE[:INPUT_TAP_POSITIONS]
    expected_taps, true_taps = (each.taps(tokens) for each in (reference, oracle))
    expected, truth = (each.drafts_from(tokens, tail_taps) for each in (reference, oracle))
    assert outside_margins(tail_taps, expected_taps, true_taps) is None
    outside = {anchor: outside_margins(drafted[anchor].logits, expected[anchor], truth[anchor]) for anchor in AFTER_40}
    assert outside == dict.fromkeys(AFTER_40)


@pytest.mark.assertion("MODEL-3")
def test_on_weights_whose_streams_part_the_taps_and_draft_logits_stay_within_the_error_margins(backend):
    """On the bf16 tiny with `PartedWeights`, the one-stage tail's taps over the first 48 positions and each slot's
    logits at anchors 40 to 47 are within MARGIN-1 of DeepSeek's float64 run and KERNEL-1's gate of its bf16 run, the
    drafter and both references drafting from the stage's taps. A tap read from one hyper-connection stream instead of
    their mean moves 42 of the 48 tap rows past 4 times the bf16 reference's own error, and a Markov bias taken from
    the anchor's token instead of the previous draft moves slots 1 and 2 past 600 times it; on the seeded weights the
    margins pass both."""
    config = CONFIGS[BF16_MODEL]
    weights = PartedWeights(config)
    stage = StageModel(
        config,
        0,
        config.n_layers,
        weights,
        backend,
        fp8_attention=keeps_attention_state_in_fp8(BF16_MODEL),
        prompt_chunk=32,
        deep_gemm=runs_fp8_gemms_on_deep_gemm(BF16_MODEL),
    )
    drafter = DSparkDrafter(config, weights, backend)
    drafter.warm()
    tokens = SEQUENCE[:INPUT_TAP_POSITIONS]
    taps = taps_one_position_at_a_time(stage, tokens)
    drafted = drafted_blocks(drafter, taps, AFTER_40)
    reference, oracle = (ReferenceV4(config, weights, dtype=dtype) for dtype in (torch.bfloat16, torch.float64))
    expected, truth = (each.drafts_from(tokens, taps) for each in (reference, oracle))
    assert outside_margins(taps, reference.taps(tokens), oracle.taps(tokens)) is None
    outside = {anchor: outside_margins(drafted[anchor].logits, expected[anchor], truth[anchor]) for anchor in AFTER_40}
    assert outside == dict.fromkeys(AFTER_40)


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


@pytest.mark.assertion("CONTEXT-1")
def test_the_drafter_drafts_a_block_only_when_its_verify_row_fits_the_context(backend, model_id, stage_taps):
    """At K = 5 in the 256-position context, anchor 250 is the last whose verify row, the anchor and five drafts at
    positions 250 to 255, fits, and the tail's frame codec takes that row. At anchor 251 the block's own positions
    still fit, but its row would reach position 256, so the drafter refuses the block, as the codec refuses the row. A
    guard that lets the drafts reach position 256 hands the coordinator a block whose verify frame the stages refuse,
    a guard one position stricter drops the context's last block, and a drafter that returns no drafts at 250 sends a
    row of the anchor alone."""
    drafter = DeepSeekV4Plugin().load_drafter(one_stage_ring(BLOCK, model_id), backend)
    codec = FrameCodec(DeepSeekV4Plugin().spec(model_id), head=True, copies=backend)
    state = drafter.new_state()
    drafter.commit(state, 0, stage_taps[:LAST_FITTING], SEQUENCE[:LAST_FITTING])
    drafts = drafter.draft(state, LAST_FITTING, SEQUENCE[LAST_FITTING], BLOCK, argmax).tolist()
    fitting = verify_plan(LAST_FITTING, (SEQUENCE[LAST_FITTING], *drafts))
    taken = codec.decode(build_frame(fitting, None, ()), 0)
    drafter.commit(state, LAST_FITTING, stage_taps[LAST_FITTING:FIRST_PAST], SEQUENCE[LAST_FITTING:FIRST_PAST])
    with pytest.raises(
        DraftShapeError,
        match="from anchor 251 with a block of 5, the block ending at position 256 and the verify row at 257",
    ):
        drafter.draft(state, FIRST_PAST, SEQUENCE[FIRST_PAST], BLOCK, argmax)
    overflowing = verify_plan(FIRST_PAST, (SEQUENCE[FIRST_PAST],) * (BLOCK + 1))
    with pytest.raises(FrameRefusedError, match=r"position_out_of_range: rows\[0\] ends at position 257 of a 256"):
        codec.decode(build_frame(overflowing, None, ()), 0)
    assert len(drafts) == BLOCK
    assert taken.plan == fitting


@pytest.mark.assertion("CONTEXT-1")
def test_the_drafter_drafts_a_block_only_when_the_block_fits_the_context(backend, model_id, stage_taps):
    """DSpark's pass rotates all 5 positions of its block whatever the count, so with one draft the block binds before
    its verify row does. Anchor 251 is the last whose block, positions 251 to 255, fits the 256-position context, and
    the drafter refuses anchor 252, whose block would rotate position 256 although its verify row, positions 252 and
    253, would fit. A guard on the verify row alone would run that block past the rotary table and stop the tail with
    a shape error that names no reason."""
    drafter = DeepSeekV4Plugin().load_drafter(one_stage_ring(1, model_id), backend)
    state = drafter.new_state()
    drafter.commit(state, 0, stage_taps[:LAST_BLOCK_FITTING], SEQUENCE[:LAST_BLOCK_FITTING])
    drafts = drafter.draft(state, LAST_BLOCK_FITTING, SEQUENCE[LAST_BLOCK_FITTING], 1, argmax)
    drafter.commit(
        state,
        LAST_BLOCK_FITTING,
        stage_taps[LAST_BLOCK_FITTING:FIRST_BLOCK_PAST],
        SEQUENCE[LAST_BLOCK_FITTING:FIRST_BLOCK_PAST],
    )
    with pytest.raises(
        DraftShapeError,
        match="from anchor 252 with a block of 5, the block ending at position 257 and the verify row at 254",
    ):
        drafter.draft(state, FIRST_BLOCK_PAST, SEQUENCE[FIRST_BLOCK_PAST], 1, argmax)
    assert len(drafts) == 1


@pytest.mark.assertion("PARTITION-1")
def test_a_draft_length_above_the_block_size_loads_no_drafter(backend):
    """DSpark drafts one block of `dspark_block_size` tokens per pass; a profile asking for more would have the tail
    verify drafts the drafter never made, so the plugin refuses it by name."""
    with pytest.raises(PartitionError, match="draft_length_above_block"):
        DeepSeekV4Plugin().load_drafter(one_stage_ring(BLOCK + 1), backend)
