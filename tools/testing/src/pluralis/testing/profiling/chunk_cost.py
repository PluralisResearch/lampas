"""What a verify frame costs per layer-position on a real V4 Flash stage, one position at a time against one chunk, and
whether the chunk's rows hold there. It loads one stage from the checkpoint on one GPU, with `wo_a` and the attention
state in the forms V4 Flash's stages serve them (`config.keeps_wo_a_in_fp8`, `config.keeps_attention_state_in_fp8`)
and its dense fp8 projections on DeepSeek's GEMM, as the records it compares with ran them, and writes one JSON file,
which names the `wo_a` form (`wo_a`).

Usage: python -m pluralis.testing.profiling.chunk_cost --folder DIR --out FILE [--layer-end N] [--no-rows]

The cost of a frame is the wall time of `run` through `torch.cuda.synchronize`, the median over frames that capture
nothing, at a width of 1, at K + 1 position by position on the graphs, and at K + 1 as a chunk, on the graphs and
eagerly. A layer-position is one layer's work for one position, a frame's time over its layers and its width, so the
figures compare with the old harness's 0.19 ms at width 6 and 0.59 ms at width 1 and with the first real run's 3.9 and
3.5 ms. CHUNK-1 and DRAFTS-1 on the real weights go in the same record: the chunk's streams, on its graphs and eagerly,
against the loop's across the boundaries 127, 639, 2,051 and 4,099 with rewinds, as the largest relative error and the
least cosine of any row and the frame each came from, numbers and not a verdict, since the two may round apart; and a
row's streams when the drafts after it change, by raw bits. Each run takes tens of minutes on a rented box, so this is
an operator's measurement and no lane runs it.
"""

import argparse
import json
import math
import statistics
import time
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Final

import torch
from torch import Tensor

from pluralis.cli.durable import made, replaced
from pluralis.engine.backends.cuda import CudaBackend
from pluralis.engine.kernels import fp8_ds_mla
from pluralis.engine.plugins.deepseek_v4.attention import bind_output_latent
from pluralis.engine.plugins.deepseek_v4.checkpoint_weights import load_stage_weights
from pluralis.engine.plugins.deepseek_v4.checkpoints import CHECKPOINTS
from pluralis.engine.plugins.deepseek_v4.config import (
    FLASH_0731,
    FLASH_0731_ID,
    keeps_attention_state_in_fp8,
    keeps_wo_a_in_fp8,
)
from pluralis.engine.plugins.deepseek_v4.model import StageModel
from pluralis.engine.plugins.deepseek_v4.plugin import stage_graphs
from pluralis.engine.plugins.deepseek_v4.variants import VERIFY_CHUNK
from pluralis.engine.ports import StageOutput
from pluralis.testing.reference import first_difference, worst_rows
from pluralis.testing.verify_frames import rejected, verify_frames

CUDA: Final = torch.device("cuda", 0)
DRAFT_LENGTH: Final = 5
WIDTH: Final = DRAFT_LENGTH + 1
# why: the first real run's prompts held up to 143 tokens, and this many positions past them leave the rung and the
# ratio-128 window out of the timed frames
PROMPT: Final = 150
TIMED_FRAMES: Final = 40
# why: the plan's CHUNK-1 boundaries, and just past the last, where the frames stop
BOUNDARIES: Final = (127, 639, 2051, 4099)
SEQUENCE: Final = BOUNDARIES[-1] + 8
_MS_PER_S: Final = 1_000


def _tokens(count: int) -> tuple[int, ...]:
    """The first `count` tokens of one fixed sequence, uniform over the vocabulary."""
    drawn = torch.randint(0, FLASH_0731.vocab_size, (count,), generator=torch.Generator().manual_seed(4))
    return tuple(int(token) for token in drawn)


def _hidden(output: StageOutput) -> Tensor:
    """The frame's hidden rows, which the head stage this measures always gives."""
    assert output.hidden is not None  # noqa: S101  # why: this operator's tool measures a stage before the tail
    return output.hidden


def _median_frame_ms(run_frame: Callable[[int, list[int]], StageOutput], width: int, frames: int) -> float:
    """The median wall time of `frames` frames of `width` positions from PROMPT, in milliseconds. A wider frame's next
    one starts a position back, a rewind of one that meets every alignment with the ratio-4 windows."""
    advance = max(1, width - 1)
    tokens = _tokens(PROMPT + advance * frames + width)
    times: list[float] = []
    for index in range(frames):
        first = PROMPT + index * advance
        torch.cuda.synchronize(CUDA)
        began = time.perf_counter()
        run_frame(first, list(tokens[first : first + width]))
        torch.cuda.synchronize(CUDA)
        times.append((time.perf_counter() - began) * _MS_PER_S)
    return statistics.median(times)


def _timed(model: StageModel, width: int, frames: int) -> float:
    """`_median_frame_ms` on a new session of `model`, its first PROMPT positions run one at a time, its slot released
    after, so the next session on `model` reuses the slot and the graphs its frames captured."""
    state = model.new_state(DRAFT_LENGTH)
    tokens = _tokens(PROMPT)
    for position in range(PROMPT):
        model.run(state, position, [tokens[position]], None)
    median = _median_frame_ms(partial(_frame, model, state), width, frames)
    model.release_state(state)
    return median


def _frame(model: StageModel, state: object, start: int, frame: list[int]) -> StageOutput:
    return model.run(state, start, frame, None)


def _measure(models: dict[str, StageModel], layers: int) -> dict[str, float]:
    """Each path's median frame time and its cost per layer-position. A chunk's first pass makes its captures, and only
    its second, over the same frames, is timed."""
    measured = {
        "width_1_frame_ms": _timed(models["loop"], 1, TIMED_FRAMES),
        "width_6_loop_frame_ms": _timed(models["loop"], WIDTH, TIMED_FRAMES // 4),
    }
    for name in ("chunk", "eager_chunk"):
        _timed(models[name], WIDTH, TIMED_FRAMES // 2)
        measured[f"width_6_{name}_frame_ms"] = _timed(models[name], WIDTH, TIMED_FRAMES // 2)
    widths = {"width_1": 1, "width_6_loop": WIDTH, "width_6_chunk": WIDTH, "width_6_eager_chunk": WIDTH}
    for name, width in widths.items():
        measured[f"{name}_ms_per_layer_position"] = measured[f"{name}_frame_ms"] / (layers * width)
    return measured


def _rows_hold(models: dict[str, StageModel]) -> dict[str, object]:
    """CHUNK-1's streams on the real weights, frame by frame across the boundaries with rewinds, the chunk on its
    graphs and eagerly against the loop, and DRAFTS-1 past the last boundary: how many frames ran, each chunk's largest
    relative error and least cosine over the rows, each with the start of its frame, and the first difference by raw
    bits of the rows before each first changed draft."""
    tokens = _tokens(SEQUENCE)
    chunks = ("chunk", "eager_chunk")
    states = {name: models[name].new_state(DRAFT_LENGTH) for name in ("loop", *chunks)}
    frames = verify_frames(tokens, DRAFT_LENGTH, FLASH_0731.vocab_size)
    # units: (relative error or cosine, the start of the frame it came from)
    worst: dict[str, tuple[float, int]] = dict.fromkeys(chunks, (-math.inf, -1))
    least: dict[str, tuple[float, int]] = dict.fromkeys(chunks, (math.inf, -1))
    for start, frame in frames:
        expected = _hidden(models["loop"].run(states["loop"], start, frame, None))
        for name in chunks:
            error, cosine = worst_rows(_hidden(models[name].run(states[name], start, frame, None)), expected)
            worst[name], least[name] = max(worst[name], (error, start)), min(least[name], (cosine, start))
    start, frame = frames[-1]
    drafts: dict[int, str | None] = {}
    for first_changed in range(1, WIDTH):
        other = [*frame[:first_changed], *[rejected(token, FLASH_0731.vocab_size) for token in frame[first_changed:]]]
        rows = _hidden(models["chunk"].run(states["chunk"], start, frame, None))
        other_rows = _hidden(models["chunk"].run(states["chunk"], start, other, None))
        drafts[first_changed] = first_difference(rows[:first_changed], other_rows[:first_changed])
    against_the_loop = {name: {"worst_rel_err": worst[name], "least_cosine": least[name]} for name in chunks}
    return {"frames": len(frames), "streams_against_the_loop": against_the_loop, "drafts_differences": drafts}


def main() -> int:
    """Load the stage, measure, and write the record."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, required=True, help="the checkpoint's folder")
    parser.add_argument("--out", type=Path, required=True, help="the JSON file to write")
    parser.add_argument("--layer-end", type=int, default=14, help="the head stage's end, [0, N); 14 by default")
    parser.add_argument("--no-rows", action="store_true", help="the costs alone, without CHUNK-1 and DRAFTS-1")
    arguments = parser.parse_args()
    layers = range(arguments.layer_end)
    checkpoint = CHECKPOINTS[FLASH_0731_ID]
    wo_a_in_fp8 = keeps_wo_a_in_fp8(FLASH_0731_ID)
    weights = load_stage_weights(
        FLASH_0731, checkpoint, arguments.folder, layers, drafter=False, device=CUDA, fp8_wo_a=wo_a_in_fp8
    )
    if wo_a_in_fp8:
        # why: as at a stage's load (`plugin.bind_kernels`), the fp8 `wo_a`'s kernels build before a frame is captured
        bind_output_latent(FLASH_0731, CUDA)
    fp8_state = keeps_attention_state_in_fp8(FLASH_0731_ID)
    if fp8_state:
        # why: as at a stage's load, the fp8 attention state's kernels build before a frame is captured
        fp8_ds_mla.bind(CUDA)
    stop = layers.stop
    one = stage_graphs(FLASH_0731, range(stop), draft_length=DRAFT_LENGTH, prompt_chunk=1, coordinator=False)
    # why: the loop's stage and the chunk's share the graphed backend
    graphed, eager = (
        CudaBackend(CUDA, graphs=True, graph_bound=2 * one),
        CudaBackend(CUDA, graphs=False, graph_bound=0),
    )
    models = {
        name: StageModel(
            FLASH_0731,
            0,
            stop,
            weights,
            backend,
            verify_chunks=chunks,
            fp8_attention=fp8_state,
            prompt_chunk=1,
            deep_gemm=False,
        )
        for name, backend, chunks in (("loop", graphed, False), ("chunk", graphed, True), ("eager_chunk", eager, True))
    }
    record: dict[str, object] = {
        "layers": layers.stop,
        "draft_length": DRAFT_LENGTH,
        "wo_a": "fp8" if wo_a_in_fp8 else "bf16",
    }
    made(arguments.out.parent)
    record.update(_measure(models, layers.stop))
    chunk_graphs = [graph for graph in graphed.report().graphs if graph.family == VERIFY_CHUNK]
    record["chunk_graphs"] = len(chunk_graphs)
    record["chunk_capture_ms"] = [graph.capture_us / _MS_PER_S for graph in chunk_graphs]
    record["pool_reserved_bytes"] = torch.cuda.memory_reserved(CUDA)
    replaced(arguments.out, json.dumps(record, indent=1))
    if not arguments.no_rows:
        record.update(_rows_hold(models))
        replaced(arguments.out, json.dumps(record, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
