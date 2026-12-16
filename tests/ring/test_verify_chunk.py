"""A verify frame as one chunk on the CPU, against the per-position loop within the kernel gate (VERIFY-1) and against
the same chunks with other drafts (CHUNK-1, DRAFTS-1 and PREFILL-1), in the ring lane, and a frame's compressions
against its rows written one position at a time (COMPRESS-1), the lanes of an indexer whose read fits in its picks
(INDEXER-1), a session on a slot a warm-up ran every chunk step on against one on a slot never warmed (SLOT-1), and
the engine's ring insert's refusal of an fp8 attention state before a frame writes anything (FP8STATE-1).

A stage on a CUDA device runs a full verify frame of K + 1 positions in one pass through its layers. The chunk's masks,
its ring writes, its compressor chains and its rewinds do the same work on either device, so the CPU catches here,
without a rented box, a mask or window slot a chunk gets wrong, a rejected draft's state that a rewind leaves, a later
draft that reaches an earlier row, and a prompt piece run at another position or width. Every kernel runs once over a
chunk's rows, so a row may round by the chunk's row count, and on the CPU a product over one row rounds apart from one
over several. From layer 2 on that moves some rows past the kernel gate, through the near-tied experts a row routes to
and the indexer's near-tied picks, so a stage's chunk meets the loop on the layers before the first compressed one,
which route by token and hold window attention alone, and a compressed layer's attention on the bf16 tiny meets it on
its own, at ratio 8 at every position and at ratio 4 while the indexer reads every entry a position sees; CHUNK-1,
DRAFTS-1 and PREFILL-1 compare chunks of one width with each other, bit for bit. A compressor alone reads no expert's
rows, so COMPRESS-1 holds each window's entry before its quantiser to the loop within the kernel gate, and each stored
entry to the loop's by cosine, in frames wider than the tiny models' rings send, where two or three windows close in
one frame. The compressed layers' chunks also run vLLM's path from the latents to the ring, as a CUDA stage wires it
where vLLM's kernels serve, on those kernels' CPU references. On a GPU, VERIFY-1 holds every layer's chunk of the
fp8-fp4 tiny to the loop (`node/engine/tests/gpu/test_tiny_gpu.py`), and the gpu lane's checkpoint step records V4
Flash's real stages against it, a number and not a gate (`test_flash_verify.py`)."""

from collections.abc import Sequence
from dataclasses import replace
from itertools import accumulate
from typing import Final

import pytest
import torch
from torch import Tensor

from pluralis.engine.backends.cpu import CpuBackend
from pluralis.engine.plugins.deepseek_v4.attention import Attention, Fp8RingInsertError, rope_table
from pluralis.engine.plugins.deepseek_v4.compressor import Compressor, Indexer
from pluralis.engine.plugins.deepseek_v4.config import (
    CONFIGS,
    TINY,
    V4Config,
    keeps_attention_state_in_fp8,
    runs_fp8_gemms_on_deep_gemm,
)
from pluralis.engine.plugins.deepseek_v4.frame_index import FrameIndex, LayerIndex
from pluralis.engine.plugins.deepseek_v4.model import StageModel
from pluralis.engine.plugins.deepseek_v4.state import allocate_layer, require, window_slots
from pluralis.engine.plugins.deepseek_v4.variants import LayerKey, LayerPlan, key, layer_plan
from pluralis.engine.plugins.deepseek_v4.weights import SeededWeights
from pluralis.engine.ports import SERIAL
from pluralis.testing.manifests import profile
from pluralis.testing.reference import first_difference, gate_measures, outside_gate
from pluralis.testing.verify_frames import REJECTED_SHIFT, rejected, verify_frames

MODELS: Final = (
    pytest.param("deepseek-v4-tiny", id="bf16"),
    pytest.param("deepseek-v4-tiny-quantised", id="fp8-fp4"),
)
TOKENS: Final = tuple(torch.randint(0, TINY.vocab_size, (90,), generator=torch.Generator().manual_seed(4)).tolist())
# why: another shift than the ring lane's, so the second session's rejected drafts are other tokens of the vocabulary
OTHER_SHIFT: Final = 31
# why: a prompt to position 80 crosses ratio 4's and ratio 8's windows, the 16-position window's wrap and the head's
# indexer rung after position 66; the head [0, 5) and the tail [5, 8) each hold both compressors, the tail every tap
PROMPT: Final = 80
CUT: Final = 5
# why: the ring lane profile's prefill chunk, the width of the tiny V4's prompt chunks
PROMPT_CHUNK: Final = profile().prefill_chunk_positions
# why: a prompt chunk whose rings, W + 24 = 40 window slots and 8 + 24 = 32 compressor rows at ratios 4 and 8, are no
# multiple of it, so the chunk from 24 wraps inside both rings; 24 is a multiple of both ratios, which the plugin takes
WRAPPING_CHUNK: Final = 24
# why: frames of 9 positions, K = 8, so a frame closes two or three ratio-4 windows and one or two ratio-8 windows
COMPRESSED_FRAME: Final = 9
# why: a stored entry is quantised, and the rounding a frame's row count allows can carry one of its elements to the
# neighbouring code, which keeps its cosine with the loop's entry above 0.999; an entry left at its fill or written to
# another window's slot has a cosine near 0 with the loop's
STORED_COSINE_MIN: Final = 0.99
# why: frames of K + 1 = 6 positions, the widest the tiny ring sends, and most windows close before a frame's last row
FRAME: Final = 6
# why: a tiny indexer whose k is its first rung, 16 entries, so its read of 16 fits in its picks up to position 66,
# before the 17th ratio-4 window closes at 67 and the read takes the next rung; the tiny model's k of 8 is below every
# rung, so its indexer always scores
FITTING_INDEXER: Final = replace(TINY, index_topk=16)
INDEXER_LAYER: Final = 2
# why: the indexer reads its top 8 entries, so up to position 34, before the ninth ratio-4 window closes at 35, a query
# of layer 2 reads every entry its position sees and no near-tie between two entries' scores changes what it reads;
# layer 3's ratio-8 lanes hold every entry at every position, so it runs to the context's last; the fitting indexer's
# layer 2 reads its entries in entry order, with no scores, up to position 66
COMPRESSED_LAYERS: Final = (
    pytest.param(TINY, 2, 35, id="ratio-4-indexer"),
    pytest.param(TINY, 3, TINY.max_positions, id="ratio-8"),
    pytest.param(FITTING_INDEXER, INDEXER_LAYER, 67, id="ratio-4-indexer-reading-its-picks"),
)

Call = tuple[str, int, list[int]]


def plain_layers(model_id: str) -> int:
    """How many of the model's first layers route by token and hold window attention alone: the layers before its
    first compressed one, within its hash-routed ones."""
    config = CONFIGS[model_id]
    first_compressed = next(layer for layer, ratio in enumerate(config.compress_ratios) if ratio)
    return min(config.n_hash_layers, first_compressed)


def stage(model_id: str, layer_end: int, *, chunks: bool, layer_start: int = 0, prompt_chunk: int = 1) -> StageModel:
    """Layers `layer_start` to `layer_end` of the tiny model on the CPU, its verify frames and its prompts' pieces in
    chunks or one position at a time, its prompt chunks `prompt_chunk` positions wide."""
    config = CONFIGS[model_id]
    return StageModel(
        config,
        layer_start,
        layer_end,
        SeededWeights(config),
        CpuBackend(),
        verify_chunks=chunks,
        prompt_chunk=prompt_chunk,
        fp8_attention=keeps_attention_state_in_fp8(model_id),
        deep_gemm=runs_fp8_gemms_on_deep_gemm(model_id),
    )


def session(
    model_id: str, draft_length: int, calls: list[Call], prompt_chunk: int = 1, *, warm: bool = False
) -> list[tuple[Tensor, Tensor, Tensor]]:
    """Each call's rows on one new session of a head [0, CUT) and a tail [CUT, 8) fed the head's streams, verify frames
    and prompts' pieces in chunks, prompt chunks `prompt_chunk` wide: the head's streams, the tail's logits and its
    taps. With `warm`, each stage first runs every step its first slot can meet, as a CUDA stage's load runs them
    (`StageModel.warm`), and the session gets that slot."""
    head = stage(model_id, CUT, chunks=True, prompt_chunk=prompt_chunk)
    tail = stage(model_id, TINY.n_layers, chunks=True, layer_start=CUT, prompt_chunk=prompt_chunk)
    if warm:
        head.warm(draft_length)
        tail.warm(draft_length)
    head_state, tail_state = head.new_state(draft_length), tail.new_state(draft_length)
    rows = []
    for verb, start, tokens in calls:
        streams = getattr(head, verb)(head_state, start, tokens, None).hidden
        out = getattr(tail, verb)(tail_state, start, tokens, streams)
        assert streams is not None
        assert out.logits is not None
        assert out.taps is not None
        rows.append((streams, out.logits, out.taps))
    return rows


def compressed_entries(layer: int, compressor: str, width: int) -> tuple[Tensor, dict[int, Tensor]]:
    """The entries of one compressor of the tiny quantised model's layer `layer`, the attention's or the indexer's,
    after seeded rows at every position of the context are written in frames of `width` positions, each frame in one
    call, with the keys and the rotary table a stage gives them: the entries as stored, [windows, head_dim] after the
    quantiser, and each window's entry before it, [head_dim] by the position the window closes at, pooled in one call
    with the other windows that close in its frame, as the frame pools them. The state's rows hold frames of the
    wider of COMPRESSED_FRAME and `width`, as a stage's slot sizes them for its prompt chunk."""
    config = CONFIGS["deepseek-v4-tiny-quantised"]
    weights, prefix = SeededWeights(config), f"layers.{layer}.attn."
    rope = rope_table(config, compressed=True, device=torch.device("cpu"))
    layer_state = allocate_layer(config, layer, COMPRESSED_FRAME - 1, CpuBackend().alloc, prompt_chunk=width)
    if compressor == "indexer":
        writer = Indexer(config, weights, f"{prefix}indexer.", rope, deep_gemm=False).compressor
        state = require(layer_state.indexer, compressor)
    else:
        ratio = config.compress_ratios[layer]
        writer = Compressor(config, weights, f"{prefix}compressor.", ratio, config.head_dim, rotate=False, rope=rope)
        state = require(layer_state.compressor, compressor)
    plan = layer_plan(config, layer)
    rows = torch.randn(1, config.max_positions, config.dim, generator=torch.Generator().manual_seed(7)).bfloat16()
    pooled: dict[int, Tensor] = {}
    for start in range(0, config.max_positions, width):
        positions = torch.arange(start, min(start + width, config.max_positions))
        frame_keys = [key(plan, int(position)) for position in positions]
        writer.write_rows(rows[:, start : start + positions.numel()], positions, state, frame_keys)
        ends = positions[[frame_key.compress for frame_key in frame_keys]]
        if ends.numel():
            pooled |= dict(zip(ends.tolist(), writer.pool(ends, state, rows.dtype)[0], strict=True))
    return state.entries[0], pooled


def frame_index_of(
    config: V4Config, plan: LayerPlan, rope: Tensor, positions: Tensor, keys: Sequence[LayerKey]
) -> LayerIndex:
    """What a layer of `plan` reads of the frame's index at `positions`, a frame of at most FRAME, written as a slot's
    step writes it before its layers run, its rotary rows from `rope`."""
    frame_index = FrameIndex(config, [(plan, rope)], FRAME, CpuBackend().alloc)
    frame_index.write(positions, {plan: keys})
    return frame_index.layer(plan, keys, positions)


def attention_rows(config: V4Config, layer: int, positions: int, width: int, *, fused: bool = False) -> Tensor:
    """The attention output [positions, dim] of `config`'s layer `layer` for seeded rows at its first `positions`
    positions, written in frames of `width` positions, each frame in one call, on a state for frames of FRAME, with the
    keys and the rotary table a stage gives them. With `fused`, the attention takes vLLM's path from its latents to the
    ring (`Attention._fused_query_and_insert`) on its kernels' CPU references."""
    backend = CpuBackend()
    rope = rope_table(config, compressed=True, device=torch.device("cpu"))
    # why: a stage builds vLLM's table only where vLLM's kernels serve, never on the CPU (`attention.insert_table`);
    # built here from the same rotary table, it runs the attention's wiring of vLLM's path on the CPU
    cos_sin = torch.cat([rope.real, rope.imag], dim=-1) if fused else None
    attention = Attention(
        config, SeededWeights(config), f"layers.{layer}.attn.", layer, rope, cos_sin=cos_sin, deep_gemm=False
    )
    state = allocate_layer(config, layer, FRAME - 1, backend.alloc, prompt_chunk=1)
    plan = layer_plan(config, layer)
    rows = torch.randn(1, positions, config.dim, generator=torch.Generator().manual_seed(7)).bfloat16()
    out = []
    for start in range(0, positions, width):
        frame = torch.arange(start, min(start + width, positions))
        frame_keys = [key(plan, int(position)) for position in frame]
        x = rows[:, start : start + frame.numel()]
        index = frame_index_of(config, plan, rope, frame, frame_keys)
        out.append(attention.forward(x, index, state, frame_keys, backend.side_streams())[0])
    return torch.cat(out)


@pytest.mark.assertion("VERIFY-1")
@pytest.mark.parametrize("model_id", MODELS)
@pytest.mark.parametrize("draft_length", [1, 2, 3, 4, 5], ids=lambda k: f"width-{k + 1}")
def test_a_row_of_a_chunk_is_within_the_kernel_gate_of_the_row_run_one_position_at_a_time(model_id, draft_length):
    """Every row of every verify frame of a session with rewinds, run as one chunk on the layers before the first
    compressed one, which route by token, is within the kernel gate of the same row run one position at a time. A chunk
    whose mask hides a row from a later row of its frame, lets a row read past itself, or reads a window slot another
    row of the frame wrote moves rows past the gate; the chunk-to-chunk tests below share the error between their two
    sessions and pass it."""
    end = plain_layers(model_id)
    chunked, looped = stage(model_id, end, chunks=True), stage(model_id, end, chunks=False)
    chunked_state, looped_state = chunked.new_state(draft_length), looped.new_state(draft_length)
    outside = {}
    for start, tokens in verify_frames(TOKENS, draft_length, TINY.vocab_size):
        rows = chunked.run(chunked_state, start, tokens, None).hidden
        expected = looped.run(looped_state, start, tokens, None).hidden
        assert rows is not None
        assert expected is not None
        outside |= {
            (start, row): reason
            for row, (actual, wanted) in enumerate(zip(rows, expected, strict=True))
            if (reason := outside_gate(actual, wanted)) is not None
        }
    assert outside == {}


@pytest.mark.assertion("VERIFY-1")
@pytest.mark.parametrize("fused", [False, True], ids=["engine", "vllm-path"])
@pytest.mark.parametrize(("config", "layer", "positions"), COMPRESSED_LAYERS)
def test_a_row_of_a_compressed_layers_attention_over_a_chunk_is_within_the_kernel_gate_of_the_loop(
    config, layer, positions, fused
):
    """Each row of a compressed layer's attention, its rows written in frames of 6 positions, each frame in one call,
    is within the kernel gate of the same row written one position at a time. Most frames close a window before their
    last row, so a chunk whose compressed lanes or indexer mask hide that window's entry from the frame's later rows,
    or show a row an entry its position hasn't closed, moves the rows that read it past the gate. The stage test above
    stops before the first compressed layer, and the chunk-to-chunk tests below share such a mistake between their two
    sessions and pass it. It runs the bf16 tiny alone: the lanes and masks don't depend on the weights' formats, and
    the fp8-fp4 tiny quantises each projection's input to fp8, where a frame's rounding can carry an element to the
    neighbouring code and move a correct row past the gate. The chunk also runs vLLM's path from the latents to the
    ring, held to the engine's loop: a key-value fp8-simulated on its rotary dims, written to another slot or past the
    ring's end, or rotated by another table or position moves rows past the gate. An indexer whose read fits in its
    picks gives the attention its lanes in entry order (`Indexer.select`), held to the same loop."""
    chunked = attention_rows(config, layer, positions, FRAME, fused=fused)
    looped = attention_rows(config, layer, positions, 1)
    outside = {
        position: reason
        for position, (actual, wanted) in enumerate(zip(chunked, looped, strict=True))
        if (reason := outside_gate(actual, wanted)) is not None
    }
    assert outside == {}


@pytest.mark.assertion("CHUNK-1")
@pytest.mark.parametrize("model_id", MODELS)
@pytest.mark.parametrize("draft_length", [1, 2, 3, 4, 5], ids=lambda k: f"width-{k + 1}")
def test_a_rewind_leaves_no_state_of_the_drafts_it_rejected(model_id, draft_length):
    """Every frame of a session with rewinds, chunked, against the same session with other rejected drafts: the rows of
    the positions each round keeps bit for bit, the head's streams, the tail's logits and its taps. Both sessions run
    every frame at one width, so their kept rows share their arithmetic. A rewind that leaves a rejected draft's key in
    a window slot, its row in a compressor's partial window or its entry in the indexer, where a later frame reads it,
    changes a kept row. A frame of at most 4 positions closes at most one window, every
    compress ratio being at least 4, so there a rejected draft reaches a kept entry only through the entry a rejected
    row closes and leaves in its slot or the row a kept window's pool reads past its end; a leak between two windows
    closing in one frame needs a wider frame."""
    frames, other_frames = (
        verify_frames(TOKENS, draft_length, TINY.vocab_size, shift) for shift in (REJECTED_SHIFT, OTHER_SHIFT)
    )
    rows = session(model_id, draft_length, [("run", *frame) for frame in frames])
    other_rows = session(model_id, draft_length, [("run", *frame) for frame in other_frames])
    changed = {}
    for (start, tokens), (_, other_tokens), row, other_row in zip(frames, other_frames, rows, other_rows, strict=True):
        kept = sum(token == other for token, other in zip(tokens, other_tokens, strict=True))
        changed[start] = tuple(first_difference(a[:kept], b[:kept]) for a, b in zip(row, other_row, strict=True))
    assert changed == dict.fromkeys(changed, (None, None, None))


@pytest.mark.assertion("PREFILL-1")
@pytest.mark.parametrize("model_id", MODELS)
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
def test_a_prompt_in_chunks_gives_the_rows_of_its_pieces_run_as_frames(model_id, prompt_chunk, chunk, pieces):
    """A prompt prefilled in calls of `chunk` positions at K = 3 on stages whose prompt chunk is `prompt_chunk` (none,
    the lane profile's 16, or 24), then verify frames with rewinds, on a head and a tail fed the head's rows, against
    the same prompt run as `pieces`, each at its position as a prompt chunk where it is `prompt_chunk` wide and as a
    frame of its width otherwise, then the same frames: the head's streams, the tail's logits and its taps bit for
    bit. The stage cuts a call into prompt chunks at the multiples of `prompt_chunk`, pieces of K + 1 positions before
    the call's end or the next multiple, and single positions, so each piece runs the step it runs here, over the same
    rows, and no two widths are compared by bits. A piece run at another position or width, a single position dropped
    or written to another row, a tail piece fed another piece's rows, or a state a piece wrote that its frame wouldn't,
    which the frames after the prompt read, changes a row."""
    draft_length = 3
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
    chunked = session(model_id, draft_length, [*prompt, *frames], prompt_chunk)
    rows = [torch.cat(column) for column in zip(*chunked, strict=True)]
    expected = [
        torch.cat(column)
        for column in zip(*session(model_id, draft_length, [*as_pieces, *frames], prompt_chunk), strict=True)
    ]
    assert [first_difference(a, b) for a, b in zip(rows, expected, strict=True)] == [None, None, None]


@pytest.mark.assertion("SLOT-1")
@pytest.mark.parametrize("model_id", MODELS)
def test_a_slot_warmed_through_every_chunk_step_gives_a_session_the_rows_of_a_slot_never_warmed(model_id):
    """An 80-token prompt in calls of 20 with prompt chunks of 16, then verify frames with rewinds, at K = 3 on a head
    and a tail that first ran every verify-chunk and prompt-chunk step their first slot can meet, against the same
    session on a head and a tail that ran none: the head's streams, the tail's logits and its taps bit for bit. The
    session gets the slot the warm-up ran on, so a warm-up that left a key in a window slot, a row in a compressor's
    partial window or an entry in the indexer, where a frame reads it, changes a row."""
    draft_length = 3
    frames = [
        ("run", PROMPT + start, frame)
        for start, frame in verify_frames(TOKENS[PROMPT:], draft_length, TINY.vocab_size)
    ]
    prompt = [("prefill", start, list(TOKENS[start : start + 20])) for start in range(0, PROMPT, 20)]
    calls = [*prompt, *frames]
    warmed = session(model_id, draft_length, calls, PROMPT_CHUNK, warm=True)
    never_warmed = session(model_id, draft_length, calls, PROMPT_CHUNK)
    changed = {
        start: tuple(first_difference(a, b) for a, b in zip(row, other, strict=True))
        for (_, start, _), row, other in zip(calls, warmed, never_warmed, strict=True)
    }
    assert changed == dict.fromkeys(changed, (None, None, None))


@pytest.mark.assertion("PREFILL-1")
@pytest.mark.parametrize("model_id", [pytest.param("deepseek-v4-tiny", id="bf16")])
@pytest.mark.parametrize(
    "prompt_chunk", [PROMPT_CHUNK, WRAPPING_CHUNK], ids=["chunks-of-16", "chunks-of-24-wrapping-the-ring"]
)
def test_a_prompt_chunks_rows_are_within_the_kernel_gate_of_the_rows_run_one_position_at_a_time(
    model_id, prompt_chunk
):
    """Every row of the prompt prefilled in calls of `prompt_chunk` positions, each a prompt chunk through its step on
    layer 0, which routes by token and holds window attention alone, is within the kernel gate of the same row run one
    position at a time; the chunk of 24 from position 24 wraps inside the window ring's 40 slots. A prompt chunk that
    writes a key to another window slot, lets a row read a slot a later row of its chunk wrote, or hides an earlier row
    from a later one moves rows past the gate, which the pieces test above passes, since both its sessions run the same
    chunk. It runs the bf16 tiny alone: on an x86 CPU torch's bf16 rsqrt rounds once over each full 32 values of a call
    and twice over the rest, so a chunk's per-head query norm lands a bf16 ulp from the loop's on about a fifth of its
    heads, and the fp8-fp4 tiny's activation quantiser carries that ulp to neighbouring codes and its rows past the
    gate. One layer holds every window slot and mask a prompt chunk writes; a second carries the first's rounding,
    through its six routed experts, past the gate's cosine on a few rows (0.99987 at 3 of 80 positions, at chunks of 16
    and of 24 alike)."""
    chunked = stage(model_id, 1, chunks=True, prompt_chunk=prompt_chunk)
    looped = stage(model_id, 1, chunks=False)
    chunked_state, looped_state = chunked.new_state(3), looped.new_state(3)
    outside = {}
    for start in range(0, PROMPT, prompt_chunk):
        tokens = list(TOKENS[start : min(start + prompt_chunk, PROMPT)])
        rows = chunked.prefill(chunked_state, start, tokens, None).hidden
        expected = looped.prefill(looped_state, start, tokens, None).hidden
        assert rows is not None
        assert expected is not None
        outside |= {
            start + row: reason
            for row, (actual, wanted) in enumerate(zip(rows, expected, strict=True))
            if (reason := outside_gate(actual, wanted)) is not None
        }
    assert outside == {}


@pytest.mark.assertion("DRAFTS-1")
@pytest.mark.parametrize("model_id", MODELS)
# why: from 61 a case runs 61 positions one at a time on two states for each of the five drafts, over two minutes on a
# 2-CPU runner for V4 Flash's formats, so it runs in the lane's slow step
@pytest.mark.parametrize(
    "start", [0, 2, 5, 13, 28, pytest.param(61, marks=pytest.mark.slow)], ids=lambda s: f"from-{s}"
)
def test_a_row_of_a_chunk_is_the_same_when_the_drafts_after_it_change(model_id, start):
    """A row's bits don't change when any draft after it changes, at every draft index, over rows that route to other
    experts for other drafts, from starts where a frame closes one ratio-4 window and from one where it closes two. A
    cross-position leak in a mask, a compressor chain run out of order, a window's entry pooled with a later window's
    rows, or an expert whose rounding follows how many rows it holds changes a row that no draft before it touched."""
    draft_length = 5
    model = stage(model_id, TINY.n_layers, chunks=True)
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


@pytest.mark.assertion("COMPRESS-1")
@pytest.mark.parametrize(
    ("layer", "compressor", "width"),
    [
        (2, "attention", COMPRESSED_FRAME),
        (2, "indexer", COMPRESSED_FRAME),
        (3, "attention", COMPRESSED_FRAME),
        (2, "attention", WRAPPING_CHUNK),
        (3, "attention", WRAPPING_CHUNK),
    ],
    ids=[
        "ratio-4-attention",
        "ratio-4-indexer",
        "ratio-8-attention",
        "ratio-4-attention-in-chunks-of-24",
        "ratio-8-attention-in-chunks-of-24",
    ],
)
def test_a_frame_writes_the_entry_of_every_window_that_closes_in_it(layer, compressor, width):
    """Each window's entry before its quantiser, pooled in one call with the other windows that close in its frame of
    `width`, is within the kernel gate of the same window's entry after the rows are written one position at a time,
    and each entry as stored, after its quantiser, has a cosine of at least STORED_COSINE_MIN with the loop's. A frame
    of 9 closes two or three ratio-4 windows or one or two ratio-8 windows; a prompt chunk of 24 closes six or three,
    and the chunk from 24 wraps inside the compressor's 32 rows. A frame that pooled a window from another
    window's rows or rotated it at another window's position moves its entry far past the gate, and one that compressed
    only some of its windows or wrote an entry to another window's slot leaves a stored entry whose cosine with the
    loop's is near 0. The gate holds an entry before its quantiser, since the rounding a frame's row count allows can
    carry an element of the stored entry to the neighbouring fp8 or fp4 code, a step larger than the gate's relative
    error. A mistake the one-position path shares passes here; MODEL-1 holds that path to DeepSeek's reference within
    the error margins in this lane."""
    stored, pooled = compressed_entries(layer, compressor, width)
    stored_alone, pooled_alone = compressed_entries(layer, compressor, 1)
    outside = {
        end: reason for end, entry in pooled.items() if (reason := outside_gate(entry, pooled_alone[end])) is not None
    }
    low_cosine = {
        index: cosine
        for index, (actual, wanted) in enumerate(zip(stored, stored_alone, strict=True))
        if (cosine := gate_measures(actual, wanted)[2]) < STORED_COSINE_MIN
    }
    assert (outside, low_cosine) == ({}, {})


@pytest.mark.assertion("INDEXER-1")
@pytest.mark.parametrize(
    ("start", "visible", "written"),
    [
        pytest.param(0, (0, 0, 0, 1, 1, 1), [0], id="from-0"),
        pytest.param(58, (14, 15, 15, 15, 15, 16), [14, 15], id="from-58-to-a-read-of-all-16"),
    ],
)
def test_an_indexer_whose_read_fits_in_its_picks_gives_each_row_its_visible_entries_in_entry_order(
    start, visible, written
):
    """A frame of 6 positions on an indexer whose read of 16 entries fits in its 16 picks picks nothing itself, and the
    frame index's lanes give each row, after the window's, the entries of the windows closed at or before its
    position, (p + 1) // 4 of them, in entry order at kv row offset + e with -1 after them, while its compressor still
    writes the entry of each window that closes in the frame (at 3; at 59 and 63). Lanes that show a row an entry a
    later row of the frame closes, or hide one its own window closed, change what that row's attention reads, and a
    skip that dropped the compressor chain leaves the entries a later scored read takes as they were. The entries
    start at random values, so a scored read's order isn't entry order."""
    config = FITTING_INDEXER
    rope = rope_table(config, compressed=True, device=torch.device("cpu"))
    indexer = Indexer(config, SeededWeights(config), f"layers.{INDEXER_LAYER}.attn.indexer.", rope, deep_gemm=False)
    state = require(
        allocate_layer(config, INDEXER_LAYER, FRAME - 1, CpuBackend().alloc, prompt_chunk=1).indexer, "indexer"
    )
    positions = torch.arange(start, start + FRAME)
    plan = layer_plan(config, INDEXER_LAYER)
    keys = [key(plan, int(position)) for position in positions]
    generator = torch.Generator().manual_seed(start)
    state.entries.copy_(torch.randn(state.entries.shape, generator=generator).to(state.entries.dtype))
    x = torch.randn(1, FRAME, config.dim, generator=generator).bfloat16()
    qr = torch.randn(1, FRAME, config.q_lora_rank, generator=generator).bfloat16()
    offset, before = window_slots(config, FRAME), state.entries.clone()
    index = frame_index_of(config, plan, rope, positions, keys)
    picks = indexer.select(x, qr, index, state, keys, offset, SERIAL)
    expected = [[offset + entry for entry in range(count)] + [-1] * (config.index_topk - count) for count in visible]
    changed = (state.entries[0] != before[0]).any(dim=-1).nonzero().flatten().tolist()
    assert (picks, index.lanes[0, :, config.window_size :].tolist(), changed) == (None, expected, written)


@pytest.mark.assertion("FP8STATE-1")
def test_an_fp8_state_handed_to_the_engines_ring_insert_is_refused_before_the_frame_writes_anything():
    """The tiny V4's ratio-8 layer on the engine's path from its latents to the ring, which a layer takes without
    vLLM's rotary table, refuses an fp8 attention state (`Fp8RingInsertError`) over a frame of 6 from position 8 and
    leaves the state's pages and its compressor's rows and scores with the bits they had. A refusal after the
    compressor chain starts would write the frame's compressor rows first, and at a window's last position the
    window's entry."""
    # why: positions 8 to 13 close no ratio-8 window, so the compressor chain's only writes are its rows and scores
    layer, start = 3, 8
    backend = CpuBackend()
    rope = rope_table(TINY, compressed=True, device=torch.device("cpu"))
    attention = Attention(TINY, SeededWeights(TINY), f"layers.{layer}.attn.", layer, rope, deep_gemm=False)
    state = allocate_layer(TINY, layer, FRAME - 1, backend.alloc, prompt_chunk=1, fp8=True)
    compressor = require(state.compressor, "compressor")
    pages, rows, scores = state.kv.clone(), compressor.kv_rows.clone(), compressor.score_rows.clone()
    positions = torch.arange(start, start + FRAME)
    plan = layer_plan(TINY, layer)
    keys = [key(plan, int(position)) for position in positions]
    x = torch.randn(1, FRAME, TINY.dim, generator=torch.Generator().manual_seed(start)).bfloat16()
    index = frame_index_of(TINY, plan, rope, positions, keys)
    with pytest.raises(Fp8RingInsertError, match="can't write the fp8 attention state"):
        attention.forward(x, index, state, keys, backend.side_streams())
    assert first_difference(state.kv, pages) is None
    assert first_difference(compressor.kv_rows, rows) is None
    assert first_difference(compressor.score_rows, scores) is None
