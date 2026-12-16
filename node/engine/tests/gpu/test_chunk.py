"""A verify frame as one chunk on one CUDA device, on its graphs and eagerly (CHUNK-1, PREFILL-1, DRAFTS-1 and
GRAPH-2's chunk arm). Every kernel runs once over a chunk's rows, so a row may round by the chunk's row count, and on
the tiny models that rounding flips near-tied expert choices against the per-position loop. So these tests compare
chunks of one width with each other, bit for bit, as the ring lane does on the CPU (`tests/ring/test_verify_chunk.py`):
a session with rewinds against the same session with other rejected drafts (CHUNK-1), a prompt in chunks against its
pieces run as frames (PREFILL-1), and a row against the same frame with other drafts after it (DRAFTS-1). CHUNK-1 also
holds the graphs to the eager chunk, bit for bit, in the rows and in every state tensor, and a tail past a tap layer to
the loop in its input's tap; PREFILL-1 holds the tail's logits to the kernel check against an fp64 projection. The
checkpoint step records the chunk against DeepSeek's reference on the real stages, a number and not a gate
(`test_v4_stages.py`)."""

from dataclasses import dataclass, field
from itertools import accumulate
from typing import Final, override

import pytest
import torch
import torch.nn.functional as F
from torch import Tensor

from pluralis.engine.backends.cuda import CudaBackend
from pluralis.engine.backends.cuda_graphs import GraphBoundError
from pluralis.engine.plugins.deepseek_v4.config import (
    CONFIGS,
    TINY,
    keeps_attention_state_in_fp8,
    runs_fp8_gemms_on_deep_gemm,
)
from pluralis.engine.plugins.deepseek_v4.model import OutputHead, StageModel, output_head
from pluralis.engine.plugins.deepseek_v4.plugin import stage_graphs
from pluralis.engine.plugins.deepseek_v4.slots import Slot
from pluralis.engine.plugins.deepseek_v4.variants import VERIFY_CHUNK
from pluralis.engine.plugins.deepseek_v4.weights import SeededWeights
from pluralis.engine.ports import Reads
from pluralis.testing.manifests import profile
from pluralis.testing.reference import first_difference, outside_gate, outside_kernel_rule
from pluralis.testing.verify_frames import REJECTED_SHIFT, rejected, verify_frames

CUDA: Final = torch.device("cuda", 0)
MODELS: Final = (
    pytest.param("deepseek-v4-tiny", id="bf16"),
    pytest.param("deepseek-v4-tiny-quantised", id="fp8-fp4"),
)
TOKENS: Final = tuple(torch.randint(0, TINY.vocab_size, (90,), generator=torch.Generator().manual_seed(4)).tolist())
# why: another shift than the ring lane's, so the second session's rejected drafts are other tokens of the vocabulary
OTHER_SHIFT: Final = 31
# why: the tiny model's taps are layers 5, 6 and 7, so a tail from layer 6 takes layer 5's tap from its input
TAIL_PAST_A_TAP: Final = 6
# why: the slot's decode steps at load, which a bound must leave room for before any chunk's capture
DECODE_GRAPHS: Final = 6
# why: a prompt to position 80 crosses ratio 4's and ratio 8's windows, the 16-position window's wrap and the head's
# indexer rung after position 66, and the frames after it read every state tensor the prompt wrote
PROMPT: Final = 80
# why: the head [0, 5) and the tail [5, 8) each hold both compressors, and the tail every DSpark tap layer
CUT: Final = 5
# why: the ring lane profile's prefill chunk, the width of the tiny V4's prompt chunks
PROMPT_CHUNK: Final = profile().prefill_chunk_positions
# why: a prompt chunk whose rings, W + 24 = 40 window slots and 8 + 24 = 32 compressor rows at ratios 4 and 8, are no
# multiple of it, so the chunk from 24 wraps inside both rings; 24 is a multiple of both ratios, which the plugin takes
WRAPPING_CHUNK: Final = 24
# why: a session's head and tail (`session`)
SESSION_STAGES: Final = (range(CUT), range(CUT, TINY.n_layers))

type Call = tuple[str, int, list[int]]


def stage(
    model_id: str,
    backend: CudaBackend,
    layer_end: int,
    *,
    chunks: bool,
    layer_start: int = 0,
    prompt_chunk: int = 1,
    head: OutputHead | None = None,
) -> StageModel:
    """Layers `layer_start` to `layer_end` of the tiny model on the GPU, its verify frames and its prompts' pieces in
    chunks or one position at a time, its prompt chunks `prompt_chunk` positions wide, and on the tail `head`, or the
    checkpoint's own output head."""
    config = CONFIGS[model_id]
    return StageModel(
        config,
        layer_start,
        layer_end,
        SeededWeights(config, device=CUDA),
        backend,
        verify_chunks=chunks,
        head=head,
        prompt_chunk=prompt_chunk,
        fp8_attention=keeps_attention_state_in_fp8(model_id),
        deep_gemm=runs_fp8_gemms_on_deep_gemm(model_id),
    )


def graph_bound(model_id: str, draft_length: int, *stages: range, prompt_chunk: int = 1) -> int:
    """The bound of a backend the stage models of `stages` share: the sum of the graphs each may hold at K =
    `draft_length` and prompt chunks of `prompt_chunk` positions (`plugin.stage_graphs`)."""
    config = CONFIGS[model_id]
    return sum(
        stage_graphs(config, layers, draft_length=draft_length, prompt_chunk=prompt_chunk, coordinator=False)
        for layers in stages
    )


def session(
    model_id: str, backend: CudaBackend, draft_length: int, calls: list[Call], prompt_chunk: int = 1
) -> tuple[list[tuple[Tensor, Tensor, Tensor]], list[str | None]]:
    """Each call's rows on one new session of a head [0, CUT) and a tail [CUT, 8) fed the head's streams, verify
    frames and prompts' pieces in chunks, prompt chunks `prompt_chunk` wide: the head's streams, the tail's logits and
    its taps; and for each call where the tail's logits leave the kernel check against an fp64 projection
    (`projection_outside`), or None."""
    taken = head_inputs(model_id)
    head = stage(model_id, backend, CUT, chunks=True, prompt_chunk=prompt_chunk)
    tail = stage(model_id, backend, TINY.n_layers, chunks=True, layer_start=CUT, prompt_chunk=prompt_chunk, head=taken)
    head_state, tail_state = head.new_state(draft_length), tail.new_state(draft_length)
    # why: the slot's warm-up position, which the output head projects too, is none of the session's calls
    taken.calls.clear()
    rows, projections = [], []
    for verb, start, tokens in calls:
        streams = getattr(head, verb)(head_state, start, tokens, None).hidden
        out = getattr(tail, verb)(tail_state, start, tokens, streams)
        assert streams is not None
        assert out.logits is not None
        assert out.taps is not None
        rows.append((streams, out.logits, out.taps))
        projections.append(projection_outside(taken, taken.pieces(), out.logits))
    return rows, projections


@pytest.mark.assertion("CHUNK-1")
@pytest.mark.parametrize("model_id", MODELS)
@pytest.mark.parametrize("graphs", [True, False], ids=["graphs", "eager"])
@pytest.mark.parametrize("draft_length", [1, 2, 3, 4, 5], ids=lambda k: f"width-{k + 1}")
def test_a_rewind_leaves_no_state_of_the_drafts_it_rejected(model_id, graphs, draft_length):
    """Every frame of a session with rewinds, chunked, against the same session with other rejected drafts, on the
    graphs and eagerly: the rows of the positions each round keeps bit for bit, the head's streams, the tail's logits
    and its taps. Both sessions run every frame at one width, so their kept rows share their arithmetic. A rewind that
    leaves a rejected draft's key in a window slot, its row in a compressor's partial window or its entry in the
    indexer, where a later frame reads it, changes a kept row. Both sessions would share a position a capture froze,
    which the graphs-against-eager test below catches."""
    # why: two sessions' heads and tails share this backend
    backend = CudaBackend(
        CUDA, graphs=graphs, graph_bound=graph_bound(model_id, draft_length, *SESSION_STAGES, *SESSION_STAGES)
    )
    frames, other_frames = (
        verify_frames(TOKENS, draft_length, TINY.vocab_size, shift) for shift in (REJECTED_SHIFT, OTHER_SHIFT)
    )
    rows, _ = session(model_id, backend, draft_length, [("run", *frame) for frame in frames])
    other_rows, _ = session(model_id, backend, draft_length, [("run", *frame) for frame in other_frames])
    changed = {}
    for (start, tokens), (_, other_tokens), row, other_row in zip(frames, other_frames, rows, other_rows, strict=True):
        kept = sum(token == other for token, other in zip(tokens, other_tokens, strict=True))
        changed[start] = tuple(first_difference(a[:kept], b[:kept]) for a, b in zip(row, other_row, strict=True))
    assert changed == dict.fromkeys(changed, (None, None, None))


@pytest.mark.assertion("PREFILL-1")
@pytest.mark.parametrize("model_id", MODELS)
@pytest.mark.parametrize("graphs", [True, False], ids=["graphs", "eager"])
@pytest.mark.parametrize(
    ("prompt_chunk", "chunk", "pieces"),
    [
        (1, 16, (4,) * 20),
        (1, 13, (4, 4, 4, 1) * 6 + (1, 1)),
        (PROMPT_CHUNK, 20, (16, 4) + (4,) * 10 + (4, 16)),
        (WRAPPING_CHUNK, WRAPPING_CHUNK, (24, 24, 24, 4, 4)),
    ],
    ids=["frames-in-calls-of-16", "frames-in-calls-of-13", "chunks-of-16-in-calls-of-20", "chunks-of-24"],
)
def test_a_prompt_in_chunks_gives_the_rows_of_its_pieces_run_as_frames(model_id, graphs, prompt_chunk, chunk, pieces):
    """A prompt prefilled in calls of `chunk` positions at K = 3 on stages whose prompt chunk is `prompt_chunk` (none,
    the lane profile's 16, or 24), then verify frames with rewinds, on a head and a tail fed the head's rows, against
    the same prompt run as `pieces`, each at its position as a prompt chunk where it is `prompt_chunk` wide and as a
    frame of its width otherwise, then the same frames, on the graphs and eagerly: the head's streams, the tail's
    logits and its taps bit for bit, and the chunked tail's logits held to the kernel check, each row within 4 times
    the error of DeepSeek's reference projection of the same rows against an fp64 projection. The stage cuts a call
    into prompt chunks at the multiples of `prompt_chunk`, pieces of K + 1 positions and single positions, so each
    piece runs the step it runs here, over the same rows. A piece run at another position or width, a
    single position dropped or written to another row, a tail piece fed another piece's rows, or a state a piece wrote
    that its frame wouldn't, which the frames after the prompt read, changes a row; an output head that projects less
    exactly than the reference fails the check."""
    draft_length = 3
    # why: the chunked session's head and tail and the pieces' session's share this backend
    backend = CudaBackend(
        CUDA,
        graphs=graphs,
        graph_bound=graph_bound(model_id, draft_length, *SESSION_STAGES, *SESSION_STAGES, prompt_chunk=prompt_chunk),
    )
    frames = [
        ("run", PROMPT + start, frame)
        for start, frame in verify_frames(TOKENS[PROMPT:], draft_length, TINY.vocab_size)
    ]
    prompt = [
        ("prefill", start, list(TOKENS[start : min(start + chunk, PROMPT)])) for start in range(0, PROMPT, chunk)
    ]
    as_pieces = [
        ("prefill" if width == prompt_chunk else "run", start, list(TOKENS[start : start + width]))
        for start, width in zip(accumulate(pieces, initial=0), pieces, strict=False)
    ]
    rows, projections = session(model_id, backend, draft_length, [*prompt, *frames], prompt_chunk)
    expected, _ = session(model_id, backend, draft_length, [*as_pieces, *frames], prompt_chunk)
    joined = [torch.cat(column) for column in zip(*rows, strict=True)]
    joined_expected = [torch.cat(column) for column in zip(*expected, strict=True)]
    differences = [first_difference(a, b) for a, b in zip(joined, joined_expected, strict=True)]
    assert (differences, projections) == ([None, None, None], [None] * len(projections))


def read_session(
    model_id: str, backend: CudaBackend, calls: list[Call], reads: list[Reads], prompt_chunk: int
) -> tuple[Tensor, Tensor, list[Tensor], OutputHead]:
    """A prompt's calls on one new session at K = 3 of a head [0, CUT) and a tail [CUT, 8) fed the head's streams,
    each call's logits the rows its `reads` names: the taps of every call, the logits of every call, the streams
    [n, hc, dim] of each call of the tail's output head, in order, and that head."""
    taken = head_inputs(model_id)
    head = stage(model_id, backend, CUT, chunks=True, prompt_chunk=prompt_chunk)
    tail = stage(model_id, backend, TINY.n_layers, chunks=True, layer_start=CUT, prompt_chunk=prompt_chunk, head=taken)
    head_state, tail_state = head.new_state(3), tail.new_state(3)
    # why: the slot's warm-up position, which the output head projects too, is none of the session's calls
    taken.calls.clear()
    taps, logits = [], []
    for (_, start, tokens), read in zip(calls, reads, strict=True):
        streams = head.prefill(head_state, start, tokens, None).hidden
        out = tail.prefill(tail_state, start, tokens, streams, read)
        assert out.logits is not None
        assert out.taps is not None
        taps.append(out.taps)
        logits.append(out.logits)
    return torch.cat(taps), torch.cat(logits), taken.pieces(), taken


@pytest.mark.assertion("PREFILL-1")
@pytest.mark.parametrize("model_id", MODELS)
@pytest.mark.parametrize(
    ("prompt_chunk", "chunk"),
    [(PROMPT_CHUNK, 20), (1, 13)],
    ids=["ends-in-a-prompt-chunk-of-16", "ends-in-single-positions"],
)
def test_a_prompts_last_row_read_alone_is_that_rows_projection_within_the_kernel_check(model_id, prompt_chunk, chunk):
    """An 80-token prompt prefilled on the graphs in calls of `chunk` positions, the tail reading no logits of any call
    but the last and that call's last row alone, as the tail asks (`Tail.reads`), against the same calls reading every
    row. The last call, 60 to 80, ends in a prompt chunk of 16 on stages whose prompt chunk is 16, and in two single
    positions, 78 and 79, on stages without prompt chunks. The taps are the same bits, the output head runs once, over
    one row whose streams are the same bits as the last row of the head's last call when every row is read, position
    79's, and its logits are within 4 times the error of DeepSeek's reference projection of that row against an fp64
    projection. A stage that projected another row of the last piece fails the streams, one that projected every row
    and kept the last, or projected the unread calls' rows, fails the head's one call."""
    backend = CudaBackend(
        CUDA,
        graphs=True,
        graph_bound=graph_bound(model_id, 3, *SESSION_STAGES, *SESSION_STAGES, prompt_chunk=prompt_chunk),
    )
    calls: list[Call] = [
        ("prefill", start, list(TOKENS[start : min(start + chunk, PROMPT)])) for start in range(0, PROMPT, chunk)
    ]
    every = [Reads.ALL] * len(calls)
    last = [Reads.NONE] * (len(calls) - 1) + [Reads.LAST]
    every_taps, _, every_inputs, _ = read_session(model_id, backend, calls, every, prompt_chunk)
    taps, logits, inputs, head = read_session(model_id, backend, calls, last, prompt_chunk)
    found = (
        first_difference(taps, every_taps),
        len(inputs),
        first_difference(inputs[0], every_inputs[-1][-1:]),
        projection_outside(head, inputs, logits),
    )
    assert found == (None, 1, None, None)


def head_inputs(model_id: str) -> "HeadInputs":
    """The tiny model's output head as a tail builds its own (`model.output_head`), keeping each call's streams."""
    config = CONFIGS[model_id]
    head = output_head(config, SeededWeights(config, device=CUDA), "", "head.weight")
    return HeadInputs(mix=head.mix, norm=head.norm, weight=head.weight, norm_eps=head.norm_eps, hc_eps=head.hc_eps)


@dataclass(frozen=True, slots=True, kw_only=True)
class HeadInputs(OutputHead):
    """A tail's output head, its arithmetic unchanged, keeping the streams of each call, one call a piece."""

    calls: list[Tensor] = field(default_factory=list[Tensor])

    # why: OutputHead's methods by name, since zero-argument super() fails in a slots dataclass, which is a new class
    @override
    def logits(self, x: Tensor) -> Tensor:
        self.calls.append(x[0].clone())
        return OutputHead.logits(self, x)

    @override
    def verify_logits(self, x: Tensor) -> Tensor:
        self.calls.append(x[0].clone())
        return OutputHead.verify_logits(self, x)

    def pieces(self) -> list[Tensor]:
        """The streams [n, hc, dim] of each call since the last, in order."""
        calls = self.calls.copy()
        self.calls.clear()
        return calls


def projection_outside(head: OutputHead, pieces: list[Tensor], logits: Tensor | None) -> str | None:
    """Where the logits [n, vocab] of the pieces' rows leave the kernel check against an fp64 projection of each row's
    collapsed streams: the reference is DeepSeek's head, one fp32 product over a piece's collapsed rows
    (`ParallelHead.forward`, `tools/testing/vendor/deepseek_v4/model.py`), each row collapsed alone, as the head
    collapses one position."""
    assert logits is not None
    collapsed = [torch.cat([head.collapse(row[None, None])[:, -1] for row in piece]).float() for piece in pieces]
    reference = torch.cat([F.linear(rows, head.weight) for rows in collapsed])
    oracle = torch.cat(collapsed).double() @ head.weight.double().T
    return outside_kernel_rule(logits, reference, oracle)


@pytest.mark.assertion("CHUNK-1")
@pytest.mark.parametrize("model_id", MODELS)
def test_a_chunks_graphs_give_the_eager_chunks_rows_and_state_bit_for_bit(model_id):
    """The frames of a session with rewinds on the chunk's graphs, with its compressor chains on side streams, against
    the same frames on the eager twin in one stream: every row's logits and taps, then every state tensor of the slot.
    A chain that reads what the kernels after its spawn write, a join in the wrong place, or a read width or compress
    flag a capture froze, differs where the frames part."""
    draft_length = 3
    graphed_backend = CudaBackend(
        CUDA, graphs=True, graph_bound=graph_bound(model_id, draft_length, range(TINY.n_layers))
    )
    graphed = stage(model_id, graphed_backend, TINY.n_layers, chunks=True)
    eager = stage(model_id, CudaBackend(CUDA, graphs=False, graph_bound=0), TINY.n_layers, chunks=True)
    state, twin_state = graphed.new_state(draft_length), eager.new_state(draft_length)
    assert isinstance(state, Slot)
    assert isinstance(twin_state, Slot)
    differences = {}
    for start, tokens in verify_frames(TOKENS, draft_length, TINY.vocab_size):
        ours, twin = graphed.run(state, start, tokens, None), eager.run(twin_state, start, tokens, None)
        assert ours.logits is not None
        assert twin.logits is not None
        assert ours.taps is not None
        assert twin.taps is not None
        differences[start] = (first_difference(ours.logits, twin.logits), first_difference(ours.taps, twin.taps))
    assert differences == dict.fromkeys(differences, (None, None))
    tensors = zip(state.state, twin_state.state, strict=True)
    states = {descriptor.name: first_difference(ours, twin) for (descriptor, ours), (_, twin) in tensors}
    assert states == dict.fromkeys(states)


@pytest.mark.assertion("CHUNK-1")
@pytest.mark.parametrize("model_id", MODELS)
def test_a_tail_past_a_tap_layer_hands_over_the_same_taps_in_chunks_as_one_position_at_a_time(model_id):
    """A tail that starts at layer 6, one past DSpark's first tap layer, 5, takes that layer's tap from its input in a
    verify chunk as in the per-position loop: every frame's taps of the loop's width, and the first of them, the
    input's, within the kernel gate of the loop's, the head's rows its input, over a session with rewinds. The tail's
    own taps follow its experts' choices, which the chunk's rounding flips on the tiny models' near-ties, so they
    aren't held to the loop here. A chunk that left the input tap out, or put it after the tail's own taps, hands the
    drafter taps of another width or order."""
    draft_length = 3
    tail = range(TAIL_PAST_A_TAP, TINY.n_layers)
    # why: the head and the chunked and looped tails share this backend
    backend = CudaBackend(
        CUDA, graphs=True, graph_bound=graph_bound(model_id, draft_length, range(TAIL_PAST_A_TAP), tail, tail)
    )
    config = CONFIGS[model_id]
    head = stage(model_id, backend, TAIL_PAST_A_TAP, chunks=False)
    chunked, looped = (
        StageModel(
            config,
            TAIL_PAST_A_TAP,
            config.n_layers,
            SeededWeights(config, device=CUDA),
            backend,
            verify_chunks=chunks,
            prompt_chunk=1,
            fp8_attention=keeps_attention_state_in_fp8(model_id),
            deep_gemm=runs_fp8_gemms_on_deep_gemm(model_id),
        )
        for chunks in (True, False)
    )
    states = [model.new_state(draft_length) for model in (head, chunked, looped)]
    differences = {}
    for start, tokens in verify_frames(TOKENS, draft_length, TINY.vocab_size):
        hidden = head.run(states[0], start, tokens, None).hidden
        ours, loop = (
            chunked.run(states[1], start, tokens, hidden).taps,
            looped.run(states[2], start, tokens, hidden).taps,
        )
        assert ours is not None
        assert loop is not None
        differences[start] = (ours.shape == loop.shape, outside_gate(ours[:, : config.dim], loop[:, : config.dim]))
    assert differences == dict.fromkeys(differences, (True, None))


@pytest.mark.assertion("DRAFTS-1")
@pytest.mark.parametrize("model_id", MODELS)
@pytest.mark.parametrize("graphs", [True, False], ids=["graphs", "eager"])
@pytest.mark.parametrize("start", [0, 2, 13, 61], ids=lambda s: f"from-{s}")
def test_a_row_of_a_chunk_is_the_same_when_the_drafts_after_it_change(model_id, graphs, start):
    """A row's bits don't change when any draft after it changes, at every draft index, from starts where a frame
    closes one ratio-4 window and from one where it closes two. A cross-position leak in a fused kernel, a mask off by
    one, a side stream that ran a later piece before an earlier one read, a window's entry pooled with a later
    window's rows, or an expert whose rounding follows how many rows it holds changes a row that no draft before it
    touched."""
    draft_length = 5
    backend = CudaBackend(CUDA, graphs=graphs, graph_bound=graph_bound(model_id, draft_length, range(TINY.n_layers)))
    model = stage(model_id, backend, TINY.n_layers, chunks=True)
    frame = list(TOKENS[start : start + draft_length + 1])
    changed = {}
    for first_changed in range(1, draft_length + 1):
        states = [model.new_state(draft_length) for _ in range(2)]
        for position in range(start):
            for state in states:
                model.run(state, position, [TOKENS[position]], None)
        other = [*frame[:first_changed], *[rejected(token, TINY.vocab_size) for token in frame[first_changed:]]]
        rows = model.run(states[0], start, frame, None).logits
        other_rows = model.run(states[1], start, other, None).logits
        assert rows is not None
        assert other_rows is not None
        changed[first_changed] = first_difference(rows[:first_changed], other_rows[:first_changed])
        for state in states:
            model.release_state(state)
    assert changed == dict.fromkeys(changed)


@pytest.mark.assertion("GRAPH-2")
def test_a_chunk_capture_past_the_bound_refuses_the_frame_and_the_report_names_the_chunks_graphs():
    """With room for one chunk graph beside the decode steps, the first frame's capture serves and the report names its
    family, and the next frame with another key raises instead of serving eagerly. An eager fallback would enter every
    measurement as a graphed frame."""
    backend = CudaBackend(CUDA, graphs=True, graph_bound=DECODE_GRAPHS + 1)
    model = stage("deepseek-v4-tiny", backend, TINY.n_layers, chunks=True)
    state = model.new_state(3)
    model.run(state, 0, list(TOKENS[:4]), None)
    families = [graph.family for graph in backend.report().graphs]
    assert families.count(VERIFY_CHUNK) == 1
    with pytest.raises(GraphBoundError, match="past the bound"):
        model.run(state, 1, list(TOKENS[1:5]), None)
