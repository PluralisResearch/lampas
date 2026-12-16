"""The tiny Qwen3.5 on one CUDA device (QMODEL-1 to QMODEL-3, QVERIFY-1, QDRAFTS-1, QROLLBACK-1, QPREFILL-1,
QPREFILL-2 and QDETERMINISM-1 in the gpu lane).

QMODEL-1 to QMODEL-3, QROLLBACK-1 and QPREFILL-1 are the ring lane's tests (`tests/ring/test_qwen_model.py` and
`test_qwen_drafter.py`) with the plugin on the CUDA backend and transformers' model on the same GPU over the same
kernels (`pluralis.testing.reference.qwen3_5` on CUDA), which are vLLM's delta rule kernels at their pinned
configurations, the row-invariant GEMM, and torch's convolutions and eager attention. A bit that differs is a wrapper
that hands a kernel other operands (a stride, the state's layout or dtype, a slot index) or a step whose result depends
on the device. On CUDA a decode row runs layer by layer, its products over the whole row, so the decode frames here
take every served width, 1 to K + 1 positions. QMODEL-1 chains three stages through frames of each width in turn,
QVERIFY-1 holds a row inside a frame of any width to its row in a frame of one, QDRAFTS-1 holds a row to its own bits
when the drafts after it change, as the ring lane does, and QROLLBACK-1 holds the rows after a
rejection, frames of one, two and three positions after a partly kept round among them, to the reference's one-token
decode. QPREFILL-2 holds the plugin to itself within the kernel gate, a prompt in 64-position pieces against the same
prompt prefilled whole, as the ring lane does. QDETERMINISM-1 runs the model in two processes. QKERNEL-1
(`test_qwen_kernels.py`) holds the kernels themselves to their CPU references. The helpers repeat the ring lane's,
since a test module of another lane is not importable here.
"""

import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import pytest
import torch

from pluralis.contracts.manifest import EpochManifest, Stage, TcpAddress
from pluralis.contracts.profile import DraftingRule, ExecutionProfile, SamplingDefaults
from pluralis.engine.backends.cuda import CudaBackend
from pluralis.engine.plugins.qwen3_5.config import TINY
from pluralis.engine.plugins.qwen3_5.plugin import Qwen35Plugin
from pluralis.engine.plugins.qwen3_5.state import ACTIVATION, LinearState, StageState
from pluralis.engine.plugins.qwen3_5.weights import SeededWeights
from pluralis.engine.ports import DrafterPort, StageModelPort, StageOutput
from pluralis.testing.reference import first_difference, logits_outside_gate, outside_gate
from pluralis.testing.reference.qwen3_5 import ROW_INVARIANT_GEMM, VLLM_CHUNK, VLLM_RECURRENT, ReferenceQwen35

CUDA: Final = torch.device("cuda", 0)
MODEL_ID: Final = "qwen3.8-tiny"
K: Final = 3
CHUNK: Final = 64
# why: two full chunks and two positions of a third, so the prompt crosses two chunk boundaries and its last chunk
# ends inside a tile of the chunk form
PROMPT_CHUNKS: Final = (CHUNK, CHUNK, 2)
PROMPT: Final = sum(PROMPT_CHUNKS)
SEQUENCE: Final = tuple(
    torch.randint(0, TINY.vocab_size, (TINY.max_positions,), generator=torch.Generator().manual_seed(6)).tolist()
)
DRAFT_SEQUENCE: Final = tuple(
    torch.randint(0, TINY.vocab_size, (TINY.max_positions,), generator=torch.Generator().manual_seed(8)).tolist()
)
# why: the prompt and 30 decode positions, so the decode rows wrap the 4 recurrent slots and the 6 window columns
DECODED: Final = PROMPT + 30
# why: the 30 decode positions one a frame, and in three turns of frames of every served width, 1 to K + 1 positions
FRAMES_OF_ONE: Final = (1,) * (DECODED - PROMPT)
FRAMES_OF_EVERY_WIDTH: Final = tuple(range(1, K + 2)) * 3
CUTS: Final = (3, 6)
STAGES: Final = ((0, 3), (3, 6), (6, TINY.num_hidden_layers))
# why: the bodies the oracle runs on CUDA, which are vLLM's two delta rules, transformers' convolution update, and
# every projection through the row-invariant GEMM
CUDA_BODIES: Final = frozenset({VLLM_CHUNK, VLLM_RECURRENT, "torch_causal_conv1d_update", ROW_INVARIANT_GEMM})
# why: the MTP drafter's anchors as the ring lane's QMODEL-3 takes them, after a 70-token prompt, after a 5-token one,
# and up to anchor 252, the last whose verify row fits the 256-position context
AFTER_70: Final = (70, 71, 73, 77)
AFTER_5: Final = (5, 6, 8, 12)
AT_THE_CONTEXT_END: Final = (250, 251, TINY.max_positions - K - 1)
ANCHORS: Final = (*AFTER_70, *AFTER_5, *AT_THE_CONTEXT_END)


def manifest(*ranges: tuple[int, int]) -> EpochManifest:
    """A ring of one stage per layer range, the coordinator on the tail; no address is ever dialled."""
    stages = tuple(
        Stage(
            node_id=f"node-{index}",
            layer_start=start,
            layer_end=end,
            address=TcpAddress(host="127.0.0.1", port=29_700 + index),
        )
        for index, (start, end) in enumerate(ranges)
    )
    execution = ExecutionProfile(
        sampling=SamplingDefaults(temperature_milli=1000, top_p_milli=1000, agentic_top_p_milli=950),
        drafting_rule=DraftingRule.SAMPLED,
        draft_length=K,
        prefill_chunk_positions=CHUNK,
        engine_build="dev",
        test_ring_greedy=False,
        code_prefill_frames=False,
        code_decode_frames=False,
    )
    return EpochManifest(
        version=1,
        ring_id="ring-1",
        ring_epoch=1,
        model_id=MODEL_ID,
        model_layer_count=TINY.num_hidden_layers,
        stages=stages,
        coordinator_stage=len(stages) - 1,
        profile=execution,
    )


@dataclass(frozen=True)
class Chained:
    """A sequence through chained stages, with the tail's logits [n, vocab] and each stage's hidden rows but the
    tail's."""

    logits: torch.Tensor
    rows: tuple[torch.Tensor, ...]


def chained(stages: list[StageModelPort], prompt_chunks: tuple[int, ...], frames: tuple[int, ...]) -> Chained:
    """The tokens of SEQUENCE through the chained stages, the prompt in its chunks through `prefill` and the positions
    after it in decode frames of `frames` positions through `run`."""
    states = [stage.new_state(K) for stage in stages]
    logits: list[torch.Tensor] = []
    rows: list[list[torch.Tensor]] = [[] for _ in stages[:-1]]
    start = 0
    calls = [*((count, True) for count in prompt_chunks), *((count, False) for count in frames)]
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


def prefilled(stage: StageModelPort) -> object:
    """A fresh session's state after the prompt went through `prefill` in its chunks."""
    state = stage.new_state(K)
    start = 0
    for count in PROMPT_CHUNKS:
        stage.prefill(state, start, SEQUENCE[start : start + count], None)
        start += count
    return state


@pytest.fixture(scope="module")
def backend() -> CudaBackend:
    """The CUDA backend on the first GPU, with deterministic algorithms and IEEE float32 for the whole process."""
    return CudaBackend(CUDA, graphs=False, graph_bound=0)


@pytest.fixture(scope="module")
def reference() -> ReferenceQwen35:
    """transformers' model on the plugin's weights on the same GPU over the same kernels; each schedule runs once."""
    return ReferenceQwen35(TINY, SeededWeights(TINY), device=CUDA)


@pytest.fixture(scope="module")
def whole(backend) -> StageModelPort:
    """One stage holding every layer on the GPU, the head and the tail at once."""
    return Qwen35Plugin().load_stage(manifest((0, TINY.num_hidden_layers)), 0, backend)


@pytest.mark.assertion("QMODEL-1")
@pytest.mark.parametrize(
    ("ranges", "prompt_chunks", "frames"),
    [
        pytest.param(((0, 8),), PROMPT_CHUNKS, FRAMES_OF_ONE, id="one-stage-prompt-in-64-position-chunks"),
        pytest.param(STAGES, PROMPT_CHUNKS, FRAMES_OF_ONE, id="three-stages-chained"),
        pytest.param(STAGES, PROMPT_CHUNKS, FRAMES_OF_EVERY_WIDTH, id="three-stages-chained-in-frames-of-1-to-4"),
        pytest.param(
            ((0, 8),),
            (CHUNK, CHUNK, CHUNK),
            (1,) * (TINY.max_positions - 3 * CHUNK),
            id="to-the-last-position-of-the-context",
        ),
        pytest.param(((0, 8),), (1,), (1,) * 39, id="one-token-prompt"),
    ],
)
def test_rows_on_the_gpu_equal_the_reference_on_the_gpu_bit_for_bit(backend, reference, ranges, prompt_chunks, frames):
    """Every position's logits on the GPU equal transformers' on the same GPU over the same kernels, the prompt's
    through vLLM's chunk kernels and each decode position's through its recurrent kernel, in frames of one position or
    of each served width in turn, and the oracle ran exactly the device's bodies. A wrapper that hands a kernel another
    stride, the state in another layout or dtype, or the wrong slot, a stage that computes a frame's rows from another
    stage differently at some width, or a step that depends on the device (a tensor made on the CPU, a rotary table
    computed elsewhere), changes a row's bits, and an oracle that fell back to transformers' torch bodies would grade
    the plugin against another arithmetic."""
    ring = manifest(*ranges)
    stages = [Qwen35Plugin().load_stage(ring, index, backend) for index in range(len(ranges))]
    rows = chained(stages, prompt_chunks, frames).logits
    expected = reference.run(SEQUENCE[: sum(prompt_chunks) + sum(frames)], prompt_chunks=prompt_chunks)
    assert first_difference(rows, expected.logits) is None
    assert expected.kernels == CUDA_BODIES


@pytest.mark.assertion("QMODEL-2")
def test_each_stage_on_the_gpu_sends_the_reference_rows_after_its_last_layer(backend, reference):
    """The hidden rows the head and the body send on the GPU, after layers 2 and 5, equal transformers' rows after
    those layers on the same GPU, for the prompt's chunks and the decode positions alike. A stage that sends its rows
    before its last layer's residual, normalised, or in another dtype hands the next stage a row the reference never
    computes."""
    ring = manifest(*STAGES)
    stages = [Qwen35Plugin().load_stage(ring, index, backend) for index in range(len(STAGES))]
    rows = chained(stages, PROMPT_CHUNKS, FRAMES_OF_ONE).rows
    expected = reference.run(SEQUENCE[:DECODED], prompt_chunks=PROMPT_CHUNKS, cuts=CUTS).rows_at
    assert [first_difference(sent, expected[cut]) for sent, cut in zip(rows, CUTS, strict=True)] == [None, None]


def tail_taps(stage: StageModelPort) -> torch.Tensor:
    """The tail's taps of every position of DRAFT_SEQUENCE, the first 64 as one prompt chunk and every later one
    alone."""
    state = stage.new_state(K)
    calls = [
        (0, CHUNK, stage.prefill),
        *((position, 1, stage.run) for position in range(CHUNK, len(DRAFT_SEQUENCE))),
    ]
    taps: list[torch.Tensor] = []
    for start, count, compute in calls:
        rows = compute(state, start, DRAFT_SEQUENCE[start : start + count], None).taps
        assert rows is not None
        taps.append(rows)
    return torch.cat(taps)


def drafted_logits(drafter: DrafterPort, taps: torch.Tensor, anchors: tuple[int, ...]) -> dict[int, torch.Tensor]:
    """At each anchor, after committing the taps and tokens since the last one, the logits of the block drafted there,
    each draft the argmax."""
    state = drafter.new_state()
    drafted: dict[int, torch.Tensor] = {}
    committed = 0
    for anchor in anchors:
        drafter.commit(state, committed, taps[committed:anchor], DRAFT_SEQUENCE[committed:anchor])
        committed = anchor
        seen: list[torch.Tensor] = []

        def propose(slot: int, logits: torch.Tensor, seen: list[torch.Tensor] = seen) -> torch.Tensor:
            assert slot == len(seen)
            seen.append(logits.clone())
            return logits.argmax()

        drafter.draft(state, anchor, DRAFT_SEQUENCE[anchor], K, propose)
        drafted[anchor] = torch.stack(seen)
    return drafted


@pytest.mark.assertion("QMODEL-3")
@pytest.mark.parametrize(
    "anchors",
    [
        pytest.param(AFTER_70, id="prompt-of-70-then-commits-of-1-2-4"),
        pytest.param(AFTER_5, id="prompt-of-5-then-commits-of-1-2-4"),
        pytest.param(AT_THE_CONTEXT_END, id="prompt-of-250-to-the-last-block-that-fits"),
    ],
)
def test_draft_logits_on_the_gpu_equal_the_reference_mtp_bit_for_bit(backend, reference, anchors):
    """On the GPU each slot's logits equal the reference MTP's on the same GPU at each anchor, and the tail's taps
    equal transformers' normalised last rows. A drafter tensor made on the wrong device, or a projection that reads
    its weight through another kernel than the oracle's, changes the bits."""
    ring = manifest((0, TINY.num_hidden_layers))
    taps = tail_taps(Qwen35Plugin().load_stage(ring, 0, backend))
    drafted = drafted_logits(Qwen35Plugin().load_drafter(ring, backend), taps, anchors)
    expected = reference.run(DRAFT_SEQUENCE, prompt_chunks=(CHUNK,), anchors=ANCHORS, draft_length=K)
    assert first_difference(taps, expected.taps) is None
    assert {anchor: first_difference(drafted[anchor], expected.drafts[anchor]) for anchor in anchors} == dict.fromkeys(
        anchors
    )


@pytest.mark.assertion("QVERIFY-1")
@pytest.mark.parametrize(
    "first_frame",
    [
        pytest.param(K + 1, id="frames-of-4-from-the-prompts-end"),
        pytest.param(2, id="a-frame-of-2-then-frames-of-4"),
        pytest.param(3, id="a-frame-of-3-then-frames-of-4-and-a-frame-of-1"),
    ],
)
def test_a_row_inside_a_frame_of_k_plus_1_equals_its_row_in_a_frame_of_one_on_the_gpu(whole, first_frame):
    """After the prompt, the rows of 24 positions decoded on the GPU in frames of K + 1 = 4, after a first frame of 4,
    2 or 3 positions and with a last frame of what is left, equal their rows decoded one position per frame, so each
    width from 1 to K + 1 serves. A GEMM or a norm whose rounding follows the number of rows, an attention over a
    longer masked row, a strided read that holds at some widths only, or a recurrent state rounded between frames,
    gives a verify row bits its decode row does not have."""
    one_state, frame_state = prefilled(whole), prefilled(whole)
    single = [tail_rows(whole, one_state, p, [SEQUENCE[p]], prefill=False) for p in range(PROMPT, PROMPT + 24)]
    sizes = [first_frame, *([K + 1] * ((24 - first_frame) // (K + 1))), (24 - first_frame) % (K + 1)]
    framed: list[torch.Tensor] = []
    start = PROMPT
    for size in (size for size in sizes if size):
        framed.append(tail_rows(whole, frame_state, start, list(SEQUENCE[start : start + size]), prefill=False))
        start += size
    assert first_difference(torch.cat(framed), torch.cat(single)) is None


@pytest.mark.assertion("QDRAFTS-1")
@pytest.mark.parametrize(
    "kept",
    [
        pytest.param(1, id="drafts-after-the-anchor-differ"),
        pytest.param(2, id="drafts-after-the-first-draft-differ"),
        pytest.param(K, id="the-last-draft-differs"),
    ],
)
def test_a_row_on_the_gpu_does_not_change_when_the_drafts_after_it_change(whole, kept):
    """A frame of K + 1 = 4 positions on the GPU and the same frame with every token after its first `kept` replaced,
    each on the same history: the first `kept` rows are the same bits. A layer-at-once decode row that reads a later
    position of its frame, through the convolution window, the recurrent state's slots or the attention, depends on
    drafts the verifier may reject."""
    tokens = list(SEQUENCE[PROMPT : PROMPT + K + 1])
    others = [*tokens[:kept], *((token + 131) % TINY.vocab_size for token in tokens[kept:])]
    rows = tail_rows(whole, prefilled(whole), PROMPT, tokens, prefill=False)
    other_rows = tail_rows(whole, prefilled(whole), PROMPT, others, prefill=False)
    assert first_difference(rows[:kept], other_rows[:kept]) is None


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
        pytest.param(0, (2, K + 1), id="rejected-at-0-then-a-frame-of-2"),
        pytest.param(1, (3, K + 1), id="rejected-at-1-then-a-frame-of-3"),
    ],
)
def test_after_a_rejection_the_next_rounds_rows_on_the_gpu_equal_a_session_decoded_one_token_at_a_time(
    whole, reference, accepted, widths
):
    """A round of K + 1 = 4 positions on the GPU whose drafts after the first `accepted` are other tokens, then frames
    of `widths` positions from one past the last kept position, each served width among them. The kept rows and every
    later row equal transformers' rows of the committed sequence decoded one token at a time on the same GPU. A
    rejected draft's state left in a slot the next frame reads, the recurrent kernel's start taken from a slot one off
    or from the null slot, or a frame of one, two or three positions that reads another slot than a frame of K + 1
    (vLLM's #62304), changes the later rows' bits."""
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
    assert first_difference(torch.cat(rows), expected[PROMPT:start]) is None


@pytest.mark.assertion("QPREFILL-1")
@pytest.mark.parametrize(
    ("length", "prompt_chunks", "reference_chunks"),
    [
        pytest.param(PROMPT, (PROMPT,), (PROMPT,), id="the-prompt-whole"),
        pytest.param(PROMPT, PROMPT_CHUNKS, PROMPT_CHUNKS, id="the-prompt-in-64-position-chunks"),
    ],
)
def test_a_prompt_on_the_gpu_gives_the_reference_rows_and_state(
    whole, reference, length, prompt_chunks, reference_chunks
):
    """The prompt's rows, the first decode row after it and every Gated DeltaNet layer's state after it equal
    transformers' on the same GPU under the same chunks. A piece started from zeros or from the state in the wrong
    layout, or the chunk's final state kept in the wrong slot, changes them."""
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
    differences = {
        index: (
            first_difference(recurrent, expected.prompt_state[index].recurrent),
            first_difference(conv, expected.prompt_state[index].conv[..., 1:]),
        )
        for index, (recurrent, conv) in kept.items()
    }
    assert first_difference(torch.cat(rows), expected.logits) is None
    assert differences == dict.fromkeys(kept, (None, None))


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
def test_a_prompt_in_64_position_pieces_on_the_gpu_stays_within_the_gate_of_the_prompt_whole(whole, length, pieces):
    """On the GPU a prompt prefilled in pieces of 64 positions gives each row's logits within the kernel gate of the
    same prompt prefilled in one call, with the same top-1 token, and leaves every Gated DeltaNet layer's recurrent
    state after the prompt's last position and its convolution window within the gate too. The schedules may round
    otherwise, as cuBLAS's product of the attention weights and the values does over 130 keys against 128, which the
    gate's margin allows. A piece that drops a convolution input of the piece before it, or that starts from the
    state after another position, moves them far outside the gate, also where the plugin and the oracle share the
    code, which QPREFILL-1's same chunks can't show."""
    one_call_rows, one_call_state = prefill_rows(whole, (length,))
    piece_rows, piece_state = prefill_rows(whole, pieces)
    expected = linear_layer_states(one_call_state, length)
    found = linear_layer_states(piece_state, length)
    assert logits_outside_gate(piece_rows, one_call_rows, precision=ACTIVATION) is None
    assert {
        index: (outside_gate(recurrent, expected[index][0]), outside_gate(window, expected[index][1]))
        for index, (recurrent, window) in found.items()
    } == dict.fromkeys(expected, (None, None))


@pytest.mark.assertion("QDETERMINISM-1")
def test_two_processes_compute_the_same_bits_for_a_prompt_and_its_decode_frames(tmp_path: Path):
    """Two fresh processes each prefill a 130-position prompt in 64-position chunks and decode 24 positions in frames
    of K + 1 on the GPU (`pluralis.testing.qwen_rows`), and every frame's logits, every recurrent slot and window, and
    the configuration each autotuned kernel ran are the same bits in both. A chunk kernel that tuned itself in each
    process could pick another tile by its own timings, and another tile adds a reduction in another order."""
    runs = []
    for name in ("first", "second"):
        out = tmp_path / f"{name}.pt"
        subprocess.run([sys.executable, "-m", "pluralis.testing.qwen_rows", "--out", str(out)], check=True)
        runs.append(torch.load(out, weights_only=True))
    first, second = runs
    assert first["configs"] == second["configs"]
    assert first_difference(first["logits"], second["logits"]) is None
    assert [first_difference(a, b) for a, b in zip(first["slots"], second["slots"], strict=True)] == [None] * len(
        first["slots"]
    )
    assert [first_difference(a, b) for a, b in zip(first["windows"], second["windows"], strict=True)] == [None] * len(
        first["windows"]
    )
