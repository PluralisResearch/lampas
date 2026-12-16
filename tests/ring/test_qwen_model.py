"""The tiny Qwen3.5 on the CPU against transformers' Qwen3.5 text model, within its error margins (QMODEL-1, QMODEL-2,
QVERIFY-1, QROLLBACK-1, QPREFILL-1), a row against itself when the drafts after it change, bit for bit (QDRAFTS-1), a
prompt in 64-position pieces against the same prompt prefilled whole, within the kernel gate (QPREFILL-2), and what the
plugin and the pool refuse and reserve (QSTATE-1, QPARTITION-1, QREWIND-1).

The reference is transformers 5.10.1's `Qwen3_5TextModel`, driven by
`pluralis.testing.reference.qwen3_5.ReferenceQwen35` on the plugin's own seeded weights in bf16, and the oracle is the
same model and weights run in float64, the steps transformers fixes in fp32 kept in fp32. Each runs a prompt in the
chunks a ring sends, each chunk one call, which takes the reference's chunk form, then every later token alone, which
takes its recurrent form. The plugin is run the same way, with `prefill` for each chunk and `run` for decode rows, or
in the frames a test names. Since kernels run batched, a row's result may depend on how many rows a call holds, so each
arm is held to `pluralis.testing.reference.outside_margins`: MARGIN-1, each row's largest error against the float64 run
at most 4 times the bf16 run's own, both floored at 4 ulps of the row's dtype at its largest value, then KERNEL-1's
gate against the bf16 run, row by row. Two arms of the plugin, a frame of K + 1 and frames of one, are each held to the
reference, never to each other. QPREFILL-2 compares two schedules of the plugin within the kernel gate
(`pluralis.testing.reference.outside_gate`). The 130-token prompt in 64-position chunks crosses two chunk boundaries
and ends inside a third tile; the decode rows that follow carry the recurrent state and the convolution window from the
prompt. Nothing of ours is faked.
"""

from dataclasses import dataclass
from typing import Final

import pytest
import torch

from pluralis.contracts.manifest import EpochManifest, Stage, TcpAddress
from pluralis.contracts.plan import Operation, Plan, PlanRow, SessionRef
from pluralis.contracts.profile import DraftingRule, ExecutionProfile, SamplingDefaults
from pluralis.engine.backends.cpu import CpuBackend
from pluralis.engine.frames.codec import FrameCodec
from pluralis.engine.plugins.partition import PartitionError
from pluralis.engine.plugins.qwen3_5.config import TINY, TINY_TIED
from pluralis.engine.plugins.qwen3_5.model import StageModel
from pluralis.engine.plugins.qwen3_5.mtp import MtpState
from pluralis.engine.plugins.qwen3_5.plugin import Qwen35Plugin
from pluralis.engine.plugins.qwen3_5.state import ACTIVATION, AttentionState, LinearState, StageState
from pluralis.engine.plugins.qwen3_5.weights import SeededWeights
from pluralis.engine.ports import StageModelPort, StageOutput
from pluralis.engine.stage.stage import Stage as StageRunner
from pluralis.engine.state.pool import StatePool
from pluralis.testing.frames import build_frame
from pluralis.testing.reference import first_difference, logits_outside_gate, outside_gate, outside_margins
from pluralis.testing.reference.qwen3_5 import ReferenceQwen35

MODEL_ID: Final = "qwen3.8-tiny"
TIED_ID: Final = "qwen3.8-tiny-tied"
K: Final = 3
CHUNK: Final = 64
# why: two full chunks and two positions of a third, so the prompt crosses two chunk boundaries and its last chunk
# ends inside a tile of the chunk form
PROMPT_CHUNKS: Final = (CHUNK, CHUNK, 2)
PROMPT: Final = sum(PROMPT_CHUNKS)
SEQUENCE: Final = tuple(
    torch.randint(0, TINY.vocab_size, (TINY.max_positions,), generator=torch.Generator().manual_seed(6)).tolist()
)
# why: the prompt and 30 decode positions, so the decode rows wrap the 4 recurrent slots and the 6 window columns
DECODED: Final = PROMPT + 30
# why: the ring lane's cuts, a head of linear layers, a body and a tail with both kinds
CUTS: Final = (3, 6)
STAGES: Final = ((0, 3), (3, 6), (6, TINY.num_hidden_layers))


def profile(chunk: int = CHUNK) -> ExecutionProfile:
    """The ring lane's profile for the tiny Qwen3.5: the card's sampling, K = 3 and 64-position prompt chunks."""
    return ExecutionProfile(
        sampling=SamplingDefaults(temperature_milli=1000, top_p_milli=1000, agentic_top_p_milli=950),
        drafting_rule=DraftingRule.SAMPLED,
        draft_length=K,
        prefill_chunk_positions=chunk,
        engine_build="dev",
        test_ring_greedy=False,
        code_prefill_frames=False,
        code_decode_frames=False,
    )


def manifest(
    *ranges: tuple[int, int],
    coordinator: int | None = None,
    model_id: str = MODEL_ID,
    layers: int = TINY.num_hidden_layers,
    chunk: int = CHUNK,
) -> EpochManifest:
    """A ring of one stage per layer range, the coordinator on the tail unless named; no address is ever dialled."""
    stages = tuple(
        Stage(
            node_id=f"node-{index}",
            layer_start=start,
            layer_end=end,
            address=TcpAddress(host="127.0.0.1", port=29_700 + index),
        )
        for index, (start, end) in enumerate(ranges)
    )
    return EpochManifest(
        version=1,
        ring_id="ring-1",
        ring_epoch=1,
        model_id=model_id,
        model_layer_count=layers,
        stages=stages,
        coordinator_stage=len(stages) - 1 if coordinator is None else coordinator,
        profile=profile(chunk),
    )


@dataclass(frozen=True)
class Chained:
    """A sequence through chained stages gives the tail's logits [n, vocab] and each stage's hidden rows but the
    tail's."""

    logits: torch.Tensor
    rows: tuple[torch.Tensor, ...]


def chained(stages: list[StageModelPort], prompt_chunks: tuple[int, ...], length: int) -> Chained:
    """The first `length` tokens of SEQUENCE go through the chained stages. The prompt goes in its chunks through
    `prefill`, then each later position goes alone through `run`."""
    states = [stage.new_state(K) for stage in stages]
    logits: list[torch.Tensor] = []
    rows: list[list[torch.Tensor]] = [[] for _ in stages[:-1]]
    start = 0
    calls = [*((count, True) for count in prompt_chunks), *((1, False) for _ in range(length - sum(prompt_chunks)))]
    for count, prefill in calls:
        output = StageOutput(hidden=None, logits=None, taps=None)
        tokens = SEQUENCE[start : start + count]
        for index, (stage, state) in enumerate(zip(stages, states, strict=True)):
            compute = stage.prefill if prefill else stage.run
            output = compute(state, start, tokens, output.hidden)
            if output.hidden is not None:
                rows[index].append(output.hidden)
        assert output.logits is not None
        logits.append(output.logits)
        start += count
    return Chained(logits=torch.cat(logits), rows=tuple(torch.cat(parts) for parts in rows))


def tail_rows(stage: StageModelPort, state: object, start: int, tokens: list[int], *, prefill: bool) -> torch.Tensor:
    """The logits of one call of a stage that holds every layer."""
    logits = (stage.prefill if prefill else stage.run)(state, start, tokens, None).logits
    assert logits is not None
    return logits


def prefilled(stage: StageModelPort, prompt_chunks: tuple[int, ...] = PROMPT_CHUNKS) -> object:
    """A fresh session's state after the prompt went through `prefill` in its chunks."""
    state = stage.new_state(K)
    start = 0
    for count in prompt_chunks:
        stage.prefill(state, start, SEQUENCE[start : start + count], None)
        start += count
    return state


@pytest.fixture(scope="module")
def backend() -> CpuBackend:
    """The CPU backend runs with one thread and deterministic algorithms for the whole worker process."""
    return CpuBackend()


@pytest.fixture(scope="module")
def reference() -> ReferenceQwen35:
    """transformers' model on the plugin's weights; it runs each schedule once for every case."""
    return ReferenceQwen35(TINY, SeededWeights(TINY))


@pytest.fixture(scope="module")
def references(reference) -> dict[str, ReferenceQwen35]:
    """transformers' model for each tiny configuration a test row names: the toy, and the toy with its output head
    tied to its embedding."""
    return {MODEL_ID: reference, TIED_ID: ReferenceQwen35(TINY_TIED, SeededWeights(TINY_TIED))}


@pytest.fixture(scope="module")
def oracle() -> ReferenceQwen35:
    """transformers' model on the plugin's weights in float64, the oracle of its declared algorithm; it runs each
    schedule once for every case."""
    return ReferenceQwen35(TINY, SeededWeights(TINY), dtype=torch.float64)


@pytest.fixture(scope="module")
def oracles(oracle) -> dict[str, ReferenceQwen35]:
    """The float64 oracle for each tiny configuration a test row names."""
    return {MODEL_ID: oracle, TIED_ID: ReferenceQwen35(TINY_TIED, SeededWeights(TINY_TIED), dtype=torch.float64)}


def by_head(recurrent: torch.Tensor) -> torch.Tensor:
    """A Gated DeltaNet layer's recurrent state [1, heads, key dim, value dim] as one row per value head, so each head
    is held to its own margin."""
    return recurrent.flatten(0, 1)


def by_position(window: torch.Tensor) -> torch.Tensor:
    """A convolution window [1, packed, columns] as one row per position, [columns, packed]."""
    return window[0].transpose(0, 1)


@pytest.fixture(scope="module")
def whole(backend) -> StageModelPort:
    """One stage holding every layer, the head and the tail at once."""
    return Qwen35Plugin().load_stage(manifest((0, TINY.num_hidden_layers)), 0, backend)


@pytest.mark.assertion("QMODEL-1")
@pytest.mark.parametrize(
    ("model_id", "ranges", "prompt_chunks", "length"),
    [
        pytest.param(MODEL_ID, ((0, 8),), PROMPT_CHUNKS, DECODED, id="one-stage-prompt-in-64-position-chunks"),
        pytest.param(MODEL_ID, STAGES, PROMPT_CHUNKS, DECODED, id="three-stages-chained"),
        pytest.param(
            MODEL_ID, ((0, 8),), (CHUNK, CHUNK, CHUNK), TINY.max_positions, id="to-the-last-position-of-the-context"
        ),
        pytest.param(MODEL_ID, ((0, 8),), (1,), 40, id="one-token-prompt"),
        pytest.param(TIED_ID, STAGES, PROMPT_CHUNKS, DECODED, id="three-stages-chained-with-a-tied-output-head"),
    ],
)
def test_rows_are_within_the_error_margins_of_the_reference(
    backend, references, oracles, model_id, ranges, prompt_chunks, length
):
    """Every position's logits are within the error margins of transformers' under the same prompt chunks, the
    prompt's through the chunk form and each decode position's through the recurrence, in one stage, in three chained,
    and with the output head tied to the embedding. A convolution window one column old, a decode step that reads the
    recurrent state two positions back, a key rotated one position late, or a chunk form started from zeros, without
    the window of the chunk before or with its state kept one position early moves rows past MARGIN-1, and a body that
    sends normalised rows moves the chained stages' logits past it. A recurrent state rounded to bf16 fails only
    KERNEL-1's gate, at a cosine of about 0.99988 against 0.9999. Unverified: the gates, the norm-then-gate order, the
    grouping of key heads to value heads, the zero-centred norms, the output gate and the MLP, which no mutation has
    run."""
    ring = manifest(*ranges, model_id=model_id)
    stages = [Qwen35Plugin().load_stage(ring, index, backend) for index in range(len(ranges))]
    rows = chained(stages, prompt_chunks, length).logits
    expected = references[model_id].run(SEQUENCE[:length], prompt_chunks=prompt_chunks).logits
    truth = oracles[model_id].run(SEQUENCE[:length], prompt_chunks=prompt_chunks).logits
    assert outside_margins(rows, expected, truth) is None


@pytest.mark.assertion("QMODEL-2")
def test_each_stage_sends_rows_within_the_error_margins_of_the_references_after_its_last_layer(
    backend, reference, oracle
):
    """The hidden rows the head and the body send, after layers 2 and 5, are within the error margins of
    transformers' rows after those layers, for the prompt's chunks and the decode positions alike. A stage that sends
    its decode rows normalised moves them past MARGIN-1, 0.85 against the bf16 run's 1.5e-2, an error the tail's logits
    can hide when it is small; a convolution window one column old or a key rotated one position late moves them
    too."""
    ring = manifest(*STAGES)
    stages = [Qwen35Plugin().load_stage(ring, index, backend) for index in range(len(STAGES))]
    rows = chained(stages, PROMPT_CHUNKS, DECODED).rows
    expected = reference.run(SEQUENCE[:DECODED], prompt_chunks=PROMPT_CHUNKS, cuts=CUTS).rows_at
    truth = oracle.run(SEQUENCE[:DECODED], prompt_chunks=PROMPT_CHUNKS, cuts=CUTS).rows_at
    found = [outside_margins(sent, expected[cut], truth[cut]) for sent, cut in zip(rows, CUTS, strict=True)]
    assert found == [None, None]


@pytest.mark.assertion("QVERIFY-1")
@pytest.mark.parametrize(
    "first_frame",
    [
        pytest.param(K + 1, id="frames-of-4-from-the-prompts-end"),
        pytest.param(2, id="a-frame-of-2-then-frames-of-4"),
    ],
)
def test_rows_inside_frames_of_k_plus_1_and_in_frames_of_one_are_within_the_error_margins_of_the_reference(
    whole, reference, oracle, first_frame
):
    """After the prompt, the rows of 24 positions decoded in frames of K + 1 = 4, and the same positions decoded one
    per frame, are each within the error margins of transformers' rows, never compared with each other. Every position
    of a frame computed at the frame's start moves rows past MARGIN-1, 0.43 against 1.7e-2, as do a convolution window
    one column old and a key rotated one position late; a recurrent state rounded to bf16 between positions fails only
    KERNEL-1's gate, at a cosine of 0.99988 against its 0.9999."""
    one_state, frame_state = prefilled(whole), prefilled(whole)
    single = [tail_rows(whole, one_state, p, [SEQUENCE[p]], prefill=False) for p in range(PROMPT, PROMPT + 24)]
    sizes = [first_frame, *([K + 1] * ((24 - first_frame) // (K + 1))), (24 - first_frame) % (K + 1)]
    framed: list[torch.Tensor] = []
    start = PROMPT
    for size in (size for size in sizes if size):
        framed.append(tail_rows(whole, frame_state, start, list(SEQUENCE[start : start + size]), prefill=False))
        start += size
    expected = reference.run(SEQUENCE[:DECODED], prompt_chunks=PROMPT_CHUNKS).logits[PROMPT : PROMPT + 24]
    truth = oracle.run(SEQUENCE[:DECODED], prompt_chunks=PROMPT_CHUNKS).logits[PROMPT : PROMPT + 24]
    found = [outside_margins(torch.cat(arm), expected, truth) for arm in (framed, single)]
    assert found == [None, None]


@pytest.mark.assertion("QROLLBACK-1")
@pytest.mark.parametrize(
    ("accepted", "widths"),
    [
        pytest.param(0, (K + 1,), id="rejected-at-0"),
        pytest.param(1, (K + 1,), id="rejected-at-1"),
        pytest.param(2, (K + 1,), id="rejected-at-2"),
        pytest.param(K, (K + 1,), id="every-draft-kept"),
        pytest.param(1, (1, K + 1), id="rejected-at-1-then-a-frame-of-1"),
        pytest.param(2, (1, K + 1), id="rejected-at-2-then-a-frame-of-1"),
    ],
)
def test_after_a_rejection_the_next_rounds_rows_are_within_the_error_margins_of_the_committed_sequences(
    whole, reference, oracle, accepted, widths
):
    """A round of K + 1 = 4 positions whose drafts after the first `accepted` are other tokens, then frames of
    `widths` positions from one past the last kept position. The kept rows and every row of the frames after them equal
    transformers' rows of the committed sequence decoded one token at a time, within the error margins. A recurrent
    ring one slot short, which hands the next round the slot the round's last draft overwrote, moves the rejected-at-0
    case's rows past MARGIN-1, 0.167 against 1.66e-2; every position of a frame computed at its start, a convolution
    window one column old, a decode step reading the state two positions back, or a key rotated one position late
    moves every case's. A frame of one position after a partly kept round is the shape of vLLM's #62304, where a step
    without drafts read a slot that a second state path kept and so lost the kept drafts' state."""
    state = prefilled(whole)
    tokens = [
        SEQUENCE[p] if p <= PROMPT + accepted else (SEQUENCE[p] + 97) % TINY.vocab_size
        for p in range(PROMPT, PROMPT + K + 1)
    ]
    rows = [tail_rows(whole, state, PROMPT, tokens, prefill=False)[: accepted + 1]]
    start = PROMPT + accepted + 1
    for width in widths:
        rows.append(tail_rows(whole, state, start, list(SEQUENCE[start : start + width]), prefill=False))
        start += width
    expected = reference.run(SEQUENCE[:DECODED], prompt_chunks=PROMPT_CHUNKS).logits
    truth = oracle.run(SEQUENCE[:DECODED], prompt_chunks=PROMPT_CHUNKS).logits
    assert outside_margins(torch.cat(rows), expected[PROMPT:start], truth[PROMPT:start]) is None


@pytest.mark.assertion("QDRAFTS-1")
@pytest.mark.parametrize(
    "kept",
    [
        pytest.param(1, id="drafts-after-the-anchor-differ"),
        pytest.param(2, id="drafts-after-the-first-draft-differ"),
        pytest.param(K, id="the-last-draft-differs"),
    ],
)
def test_a_row_does_not_change_when_the_drafts_after_it_change(whole, kept):
    """A frame of K + 1 = 4 positions and the same frame with every token after its first `kept` replaced, each on the
    same history. The first `kept` rows are the same bits. A row that reads a later position of its frame, through the
    convolution window, the recurrent state or the attention, depends on drafts the verifier may reject."""
    tokens = list(SEQUENCE[PROMPT : PROMPT + K + 1])
    others = [*tokens[:kept], *((token + 131) % TINY.vocab_size for token in tokens[kept:])]
    rows = tail_rows(whole, prefilled(whole), PROMPT, tokens, prefill=False)
    other_rows = tail_rows(whole, prefilled(whole), PROMPT, others, prefill=False)
    assert first_difference(rows[:kept], other_rows[:kept]) is None


@pytest.mark.assertion("QPREFILL-1")
@pytest.mark.parametrize(
    ("length", "prompt_chunks", "reference_chunks"),
    [
        pytest.param(PROMPT, (PROMPT,), (PROMPT,), id="the-prompt-whole"),
        pytest.param(PROMPT, PROMPT_CHUNKS, PROMPT_CHUNKS, id="the-prompt-in-64-position-chunks"),
    ],
)
def test_a_prompt_gives_rows_and_state_within_the_error_margins_of_the_reference(
    whole, reference, oracle, length, prompt_chunks, reference_chunks
):
    """The prompt's rows, the first decode row after it and every Gated DeltaNet layer's state after it (the recurrent
    state per value head and the convolution's inputs before the next position, per position) are within the error
    margins of transformers' under the same chunks. A chunk form started from zeros instead of the state the chunk
    before left, one that drops the window of the chunk before, a window that keeps the convolved outputs instead of
    the inputs, or a state kept one position early moves rows past MARGIN-1."""
    state = whole.new_state(K)
    rows: list[torch.Tensor] = []
    start = 0
    for count in prompt_chunks:
        rows.append(tail_rows(whole, state, start, list(SEQUENCE[start : start + count]), prefill=True))
        start += count
    assert isinstance(state, StageState)
    kept = {
        index: (layer.state_after(length - 1).clone(), layer.context(length, TINY.linear_conv_kernel_dim)[..., 1:])
        for index, layer in enumerate(state.layers)
        if isinstance(layer, LinearState)
    }
    rows.append(tail_rows(whole, state, length, [SEQUENCE[length]], prefill=False))
    expected = reference.run(SEQUENCE[: length + 1], prompt_chunks=reference_chunks)
    truth = oracle.run(SEQUENCE[: length + 1], prompt_chunks=reference_chunks)
    found = {
        index: (
            outside_margins(
                by_head(recurrent),
                by_head(expected.prompt_state[index].recurrent),
                by_head(truth.prompt_state[index].recurrent),
            ),
            outside_margins(
                by_position(conv),
                by_position(expected.prompt_state[index].conv[..., 1:]),
                by_position(truth.prompt_state[index].conv[..., 1:]),
            ),
        )
        for index, (recurrent, conv) in kept.items()
    }
    assert outside_margins(torch.cat(rows), expected.logits, truth.logits) is None
    assert found == dict.fromkeys(kept, (None, None))


def chunk_plan(operation: Operation, start: int, count: int) -> Plan:
    """A plan of one row for session s, the tokens of SEQUENCE at positions `start` onwards."""
    row = PlanRow(
        session_id="s",
        session_epoch=1,
        start_position=start,
        position_count=count,
        tap_count=count,
        token_ids=SEQUENCE[start : start + count],
    )
    return Plan(
        ring_epoch=1, fencing_token=1, plan_id=start + 1, operation=operation, rows=(row,), released_sessions=()
    )


@pytest.mark.assertion("QPREFILL-1")
def test_the_stage_takes_a_prompt_chunk_through_the_chunk_form(backend, reference, oracle, whole):
    """A prompt in 64-position chunks, each a prefill frame the stage decodes and executes as the worker does, then one
    decode frame. Its rows are within the error margins of transformers' under the same chunks. A stage that hands a
    prompt chunk to the decode path computes it one position at a time, a correct computation that MARGIN-1 passes;
    it moves 124 of the 131 rows past KERNEL-1's gate of the bf16 reference only by a cosine of about 0.99989 against
    0.9999, a gate that sits inside the bf16 run's own distance from float64 on this model, so the catch is weak."""
    codec = FrameCodec(Qwen35Plugin().spec(MODEL_ID), head=True, copies=backend)
    stage = StageRunner(whole, StatePool(whole, K, 2, recurrent=True), backend)
    calls = [*((Operation.PREFILL, count) for count in PROMPT_CHUNKS), (Operation.DECODE, 1)]
    rows: list[torch.Tensor] = []
    start = 0
    for operation, count in calls:
        output = stage.execute(codec.decode(build_frame(chunk_plan(operation, start, count), None, ()), 0))
        assert output.logits is not None
        rows.append(output.logits)
        start += count
    expected = reference.run(SEQUENCE[: PROMPT + 1], prompt_chunks=PROMPT_CHUNKS).logits
    truth = oracle.run(SEQUENCE[: PROMPT + 1], prompt_chunks=PROMPT_CHUNKS).logits
    assert outside_margins(torch.cat(rows), expected, truth) is None


def prefill_rows(stage: StageModelPort, pieces: tuple[int, ...]) -> tuple[torch.Tensor, StageState]:
    """The logits of every position of a prompt of SEQUENCE prefilled in `pieces` through `prefill`, and the state of
    the fresh session they leave."""
    state = stage.new_state(K)
    rows: list[torch.Tensor] = []
    start = 0
    for count in pieces:
        rows.append(tail_rows(stage, state, start, list(SEQUENCE[start : start + count]), prefill=True))
        start += count
    assert isinstance(state, StageState)
    return torch.cat(rows), state


def linear_layer_states(state: StageState, length: int) -> dict[int, tuple[torch.Tensor, torch.Tensor]]:
    """Each Gated DeltaNet layer's recurrent state after position `length - 1`, which the next row starts from, and
    its convolution window, by layer index."""
    return {
        index: (layer.state_after(length - 1), layer.window)
        for index, layer in enumerate(state.layers)
        if isinstance(layer, LinearState)
    }


@pytest.mark.assertion("QPREFILL-2")
@pytest.mark.parametrize(
    ("length", "pieces"),
    [
        pytest.param(PROMPT, PROMPT_CHUNKS, id="130-positions-in-pieces-of-64-64-and-2"),
        pytest.param(2 * CHUNK + 1, (CHUNK, CHUNK, 1), id="129-positions-in-pieces-of-64-64-and-1"),
        pytest.param(3 * CHUNK, (CHUNK, CHUNK, CHUNK), id="192-positions-in-three-pieces-of-64"),
    ],
)
def test_a_prompt_in_64_position_pieces_stays_within_the_gate_of_the_prompt_whole(whole, length, pieces):
    """A prompt prefilled in pieces of 64 positions gives each row's logits within the kernel gate of the same prompt
    prefilled in one call, with the same top-1 token, and leaves every Gated DeltaNet layer's recurrent state after
    the prompt's last position and its convolution window within the gate too. The two schedules may round otherwise,
    because a product over another row count can sum in another order, which the exactness policy accepts. A piece
    that drops a convolution input of the piece before it, or that starts from the state after another position,
    moves the rows and the state far outside the gate. The 129-position prompt's last piece is one position long and
    takes the chunk form, as every prompt piece does."""
    one_call_rows, one_call_state = prefill_rows(whole, (length,))
    piece_rows, piece_state = prefill_rows(whole, pieces)
    expected = linear_layer_states(one_call_state, length)
    found = linear_layer_states(piece_state, length)
    assert logits_outside_gate(piece_rows, one_call_rows, precision=ACTIVATION) is None
    assert {
        index: (outside_gate(recurrent, expected[index][0]), outside_gate(window, expected[index][1]))
        for index, (recurrent, window) in found.items()
    } == dict.fromkeys(expected, (None, None))


@pytest.mark.assertion("QPREFILL-2")
@pytest.mark.parametrize(
    ("want", "got", "expected"),
    [
        pytest.param(
            (1.0, 0.0, -100.0),
            (0.0, 1.0, -100.0),
            "1 of 1 rows outside the gate; the first, row 0: top-1 token 1 against 0",
            id="a-top-1-swap-beside-a-large-negative-logit",
        ),
        pytest.param((1.0, 0.9921875, -100.0), (0.9921875, 1.0, -100.0), None, id="one-unit-below-the-top-at-1"),
        pytest.param((1.75, 1.734375, -100.0), (1.734375, 1.75, -100.0), None, id="two-units-below-the-top-at-1.75"),
        pytest.param(
            (1.75, 1.7265625, -100.0),
            (1.7265625, 1.75, -100.0),
            "1 of 1 rows outside the gate; the first, row 0: top-1 token 1 against 0",
            id="three-units-below-the-top-at-1.75",
        ),
        pytest.param(
            (1.0, 0.0, -1.0),
            (1.0, 0.0, -1.5),
            "1 of 1 rows outside the gate; the first, row 0: relative error 5.000e-01 (at most 0.02), cosine 0.980581 "
            "(at least 0.9999)",
            id="the-same-top-1-token-with-a-relative-error-of-0.5",
        ),
        pytest.param(
            (100.0, 1.0, 1.0),
            (100.0, 1.0, -1.0),
            "1 of 1 rows outside the gate; the first, row 0: relative error 2.000e-02 (at most 0.02), cosine 0.999800 "
            "(at least 0.9999)",
            id="a-relative-error-at-the-bound-with-a-cosine-below-it",
        ),
        pytest.param((1e-12, 0.0, 0.0), (1e-12, 0.0, 0.0), None, id="two-equal-rows-of-small-norm"),
        pytest.param(
            (2.0**-128, 2.0**-128 - 2.0**-133, -100.0),
            (2.0**-128 - 2.0**-133, 2.0**-128, -100.0),
            None,
            id="one-subnormal-step-below-a-subnormal-top",
        ),
        pytest.param(
            (1.0, 0.0, -100.0),
            (1.0, float("nan"), -100.0),
            "1 of 1 rows outside the gate; the first, row 0: relative error 1.000e+00 (at most 0.02), cosine 1.000000 "
            "(at least 0.9999)",
            id="a-nan-beside-the-same-top-1-token",
        ),
    ],
)
def test_the_logits_gate_takes_a_top_1_token_only_within_two_units_of_the_largest(want, got, expected):
    """QPREFILL-2's logits gate takes a token as a row's top-1 only within two bf16 units in the last place of the
    row's largest logit, on logits the head computes in bf16 and returns in fp32. A tie reach scaled by the row's
    largest absolute logit lets a -100 logit hide a swap of the top two tokens, which a relative error of 0.01 and a
    cosine of 0.9999 also pass; a reach in fp32's unit refuses a one-unit bf16 near-tie a correct schedule can swap;
    a reach of eps times the top logit admits three units at 1.75."""
    actual = torch.tensor([got], dtype=torch.float32)
    reference = torch.tensor([want], dtype=torch.float32)
    assert logits_outside_gate(actual, reference, precision=ACTIVATION) == expected


@pytest.mark.assertion("QPREFILL-2")
def test_the_logits_gate_names_the_one_row_of_several_whose_top_1_token_swaps():
    """The logits gate holds each row on its own and names the rows outside it, so one row whose top-1 token swaps
    among rows that agree is refused by its index; a gate that read only the first row would pass it."""
    reference = torch.tensor([[1.0, 0.0, -100.0], [1.0, 0.0, -100.0]])
    actual = torch.tensor([[1.0, 0.0, -100.0], [0.0, 1.0, -100.0]])
    expected = "1 of 2 rows outside the gate; the first, row 1: top-1 token 1 against 0"
    assert logits_outside_gate(actual, reference, precision=ACTIVATION) == expected


def reserved_bytes(state: object) -> int:
    """The bytes of every tensor a session's stage state holds."""
    assert isinstance(state, StageState)
    total = 0
    for layer in state.layers:
        match layer:
            case LinearState(recurrent=recurrent, window=window):
                total += recurrent.nbytes + window.nbytes
            case AttentionState(key=key, value=value):
                total += key.nbytes + value.nbytes
    return total


@pytest.mark.assertion("QSTATE-1")
@pytest.mark.parametrize(
    ("start", "end", "draft_length", "expected"),
    [
        # units: bytes. A Gated DeltaNet layer: the kernel's null slot and K + 1 slots, K + 2 of 6 x 128 x 128 fp32
        # (393,216 B each), and 3 + K columns of 1,280 packed channels in bf16 (2,560 B each); an attention layer: a
        # key and a value cache of 1 head x 256 positions x 256 dims in bf16 (131,072 B each).
        pytest.param(0, 3, K, 3 * (5 * 393_216 + 6 * 2_560), id="head-k3-three-linear-layers"),
        pytest.param(3, 6, K, 2 * 131_072 + 2 * (5 * 393_216 + 6 * 2_560), id="body-k3-one-attention-two-linear"),
        pytest.param(6, 8, K, (5 * 393_216 + 6 * 2_560) + 2 * 131_072, id="tail-k3-one-linear-one-attention"),
        pytest.param(0, 3, 0, 3 * (2 * 393_216 + 3 * 2_560), id="head-k0-one-slot-and-the-null-three-columns"),
        pytest.param(3, 6, 0, 2 * 131_072 + 2 * (2 * 393_216 + 3 * 2_560), id="body-k0"),
    ],
)
def test_each_stage_reserves_the_bytes_the_memory_model_gives_its_layers(backend, start, end, draft_length, expected):
    """A session's state on a stage takes the null slot and K + 1 recurrent slots and 3 + K window columns per Gated
    DeltaNet layer and a key-value cache over the context per attention layer, the bytes worked out by hand from the
    tiny configuration. Slots kept per position of the context, where one round needs K + 1, or a cache kept per round,
    where the context needs every position, reserves other bytes and is refused or overflows at the real model's sizes,
    and a ring without the null slot would put a state where the GPU's recurrent kernel never reads it."""
    stage = StageModel(TINY, start, end, SeededWeights(TINY), backend)
    assert reserved_bytes(stage.new_state(draft_length)) == expected


@pytest.mark.assertion("QSTATE-1")
def test_the_drafter_reserves_one_key_value_cache_over_the_context(backend):
    """The MTP drafter's state is one attention layer's cache over the context, 2 x 1 head x 256 positions x 256 dims
    in bf16, 262,144 B, whatever K is. A cache sized per draft block would lose the committed rows its attention reads.
    """
    drafter_state = Qwen35Plugin().load_drafter(manifest((0, 8)), backend).new_state()
    assert isinstance(drafter_state, MtpState)
    assert drafter_state.cache.key.nbytes + drafter_state.cache.value.nbytes == 2 * 131_072


@pytest.mark.assertion("QPARTITION-1")
@pytest.mark.parametrize(
    ("ring", "reason"),
    [
        pytest.param(manifest((0, 8), model_id="qwen3.8-other"), "unknown_model", id="another-model"),
        pytest.param(manifest((0, 9), layers=9), "layer_count_mismatch", id="another-layer-count"),
        pytest.param(manifest(*STAGES, coordinator=0), "coordinator_not_tail", id="coordinator-on-head"),
        pytest.param(manifest(*STAGES, chunk=32), "prefill_chunk_unaligned", id="chunk-of-32"),
        pytest.param(manifest(*STAGES, chunk=96), "prefill_chunk_unaligned", id="chunk-of-96"),
    ],
)
def test_a_ring_the_plugin_cannot_serve_is_refused_by_name(ring, reason):
    """A ring the plugin cannot serve is refused before any layer is built: another model's weights, a coordinator off
    the tail, which holds the MTP drafter and the output head, or a prompt chunk whose boundaries split a tile of the
    chunk form's 64 positions, so the prefill rows no longer match a whole prompt's tiles."""
    with pytest.raises(PartitionError, match=reason):
        Qwen35Plugin().check_partition(ring)


def plan(start: int, count: int) -> Plan:
    """A decode plan of one row of `count` positions from `start` for session s."""
    row = PlanRow(
        session_id="s",
        session_epoch=1,
        start_position=start,
        position_count=count,
        tap_count=count,
        token_ids=tuple(range(count)),
    )
    return Plan(
        ring_epoch=1, fencing_token=1, plan_id=1, operation=Operation.DECODE, rows=(row,), released_sessions=()
    )


@pytest.mark.assertion("QREWIND-1")
@pytest.mark.parametrize(
    ("history", "start", "fault"),
    [
        pytest.param(((0, 64, True),), 63, "rewind_too_deep", id="into-a-prompt-chunk"),
        pytest.param(((0, 64, True),), 64, None, id="at-a-prompt-chunks-end"),
        pytest.param(((0, 64, True), (64, 4, False)), 64, "rewind_too_deep", id="at-the-last-rows-start"),
        pytest.param(((0, 64, True), (64, 4, False)), 65, None, id="one-past-the-last-rows-start"),
        pytest.param(((0, 64, True), (64, 4, False)), 68, None, id="at-the-last-rows-end"),
        pytest.param(((0, 64, True), (64, 4, False)), 69, "position_gap", id="past-the-last-rows-end"),
        pytest.param(((0, 64, True), (64, 4, False), (66, 1, False)), 66, "rewind_too_deep", id="after-a-short-row"),
    ],
)
def test_a_stage_with_a_recurrent_state_refuses_a_start_its_slots_do_not_hold(backend, history, start, fault):
    """After a prompt chunk the state is held only after its last position, and after a decode row of up to K + 1
    positions only after each of them, so the pool of a stage with Gated DeltaNet layers accepts a next row only from
    one past the last row's start to its end, or at a prompt chunk's end. A start deeper in reads another position's
    slot, a silent wrong row, and is refused by name as a rewind too deep; one past the end leaves a gap."""
    stage = StageModel(TINY, 0, 3, SeededWeights(TINY), backend)
    pool = StatePool(stage, K, 2, recurrent=True)
    session = SessionRef(session_id="s", session_epoch=1)
    for row_start, count, prefill in history:
        pool.acquire(session, row_start, count, prefill=prefill)
    refusal = pool.refusal(plan(start, 1))
    assert (refusal.value if refusal is not None else None) == fault
