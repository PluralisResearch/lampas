"""A DeepSeek V4 model's stages from its real checkpoint on one GPU (MODEL-1, KERNEL-1, MEM-1 and GRAPH-2 on real
stages), the gpu lane's checkpoint step, which runs only when the lane is given the checkpoint's folder (`tools/check
gpu --checkpoint-folder DIR`, a folder `tools/fetch-checkpoint MODEL DIR` fills), and then only for the model whose
pinned index the folder holds: V4 Flash 0731 on its three-stage cut [0, 14), [14, 28), [28, 43), and V4 Pro 0813 on its
eleven-stage cut, [0, 5), six layers a stage to 59 and [59, 61) (`stage_memory.CUTS`).

Each stage of the model's cut, the tail with DSpark's weights, loads in turn onto the GPU from its pinned files after
the files are dropped from the page cache, so the load reads them from the disk, as a stage's first load after a reboot
does. The load's report (files, bytes, and the load's, the hashing's, the read waits' and the copies' times, with the
weights digest) and the GPU's memory before and after the load, the bytes the load's tensors asked the allocator for
and the peak go into the JUnit record, and MEM-1 holds a V4 Flash stage's asked bytes to its declared weights less the
parts it builds after the load, to the byte. KERNEL-1 then runs the fp8 and fp4 GEMMs on the stage's own weights
against their CPU references: every fp8 projection of every block and three routed experts of each, at one, six and 128
rows, under `config.FP8_WO_A` each `wo_a` as the stage runs it, SGLang's quantiser and DeepGEMM's einsum with its
scales in the load's layout, against each group's fp8 GEMM, and under `config.DEEP_GEMM_FP8_GEMM` each projection of
its layers DeepGEMM serves as the stage runs it, a pair joined, DeepGEMM's GEMM with its scales in the load's layout at
each of one, six, 32 and 128 rows it serves, and those weights are freed. The stage then loads again as a stage process
loads it, by the plugin on the checkpoint's folder (`load_stage`, and on the tail `load_drafter`) from a test ring's
manifest of the cut at the K and the prefill chunk its rings serve (`registry.RING_DRAFT_LENGTHS`,
`ring_cut.prefill_chunk`: 5 on V4 Flash and V4 Pro, at 32 positions), on a CUDA backend bounded at the graphs the
plugin counts for the stage (`graph_count`), every mixture of experts on the fastest levers its experts take. One
session then runs a sequence of about 4,100 tokens on the stage's CUDA graphs, its first 32 positions a prompt chunk
through the stage's prefill, then verify frames of every width from 2 to K + 1 positions (4,106 tokens), and is
released. Away from the boundaries each frame keeps all its positions. At the window's wrap (position 127), the fifth
ratio-128 entry (639), the ratio-4 entry past which the indexer's top k drops entries (V4 Flash's 513th at 2,051, V4
Pro's 1,025th at 4,099), and the indexer's read past 4,096 positions (4,099), frames of each width start before or at
the boundary, keep some positions and reject the rest, which run on other tokens as rejected drafts do, so the next
frame rewinds over slots those drafts wrote (CHUNK-1's widths, boundaries and rewinds). In the stage's place on the
GPU, DeepSeek's reference cut at the same layers loads the same files through DeepSeek's own convert.py
(`ReferenceStage`) and runs the same frames one token at a time, as DeepSeek's decode loop does, rewinding as they
rewind by putting its caches back. MODEL-1 records every frame's rows, rejected drafts included, against the cut's:
each frame's relative error and cosine and, on the tail, how many rows keep the cut's top-1 token, a number and not a
gate, since a full verify frame's kernels round by its row count and a stage's real layers grow that rounding through
fp8 activation quantisation and the router's top-k. Each frame whose cosine falls far under the median of its stage's
(`reference.far_under_median`) is named in the lane's summary and `model-1-real-far[stage-<i>]`, reported and not
gated. It holds that the cut computes every frame and that every frame's rows have the cut's shape and dtype and are
finite. The head takes each frame's tokens, and the body, the tail and their reference cuts take the rows of the same
frame from the stage before, as a ring's stages pass a frame on, so every stage computes on the real model's
activations. Where DeepSeek's sparse attention does not fit a block's shared memory, as at V4 Flash's 64 heads of 512
on sm_120, the reference cut runs the test kit's plain-torch transcription of it (ORACLE-4) while the stage attends
over its fp8 state with FlashInfer's kernel, so MODEL-1's record covers every part of a stage, its attention too. A
model's stages run in one module fixture, in order, since each needs the one before and no two fit the GPU at once; the
tests read what it recorded. Left out: the eager half of CHUNK-1 on the real stages, which GRAPH-1 holds to the graphed
one on the tiny model, and the drafter's rows (MODEL-3).

The stage then serves its whole menu: MAX_SESSIONS sessions at once, one a slot, in three phases. The first meets every
chunk key `variants.slot_keys` names over the context the model serves, one call at the start of each key's last frame
(`reach_session`), so every slot holds the graphs a stage holds once its sessions have reached the context's end, which
the first slot's warm-up gives it at load and a later slot captures at its frames. The other two (`MENU`) are each a
prompt in calls of the prefill chunk and then verify frames of K + 1 positions from every start of a stretch, as rounds
that reject every draft; on the tail a drafter session beside each of the last two commits its prompt's taps and drafts
one block. With every session held, GRAPH-2 holds the stage's live graphs to exactly every key at each slot and the
tail's drafter steps, as many as the backend's bound, so a frame of the last two phases whose key the enumeration lacks
is refused past the bound. The whole
turn runs with the caching allocator capped from before the first load at the stage's weights, MAX_SESSIONS sessions'
state and the excess its card's measured run took for the model, or a measuring run's (`--measure-headroom-bytes`),
less the bytes in use outside the allocator, so the graphs' pool, the served levers' workspace and the drafter's slots
share one budget. MEM-1 holds the allocator's peak and those bytes with the menu live to the weights, the state and the
card's headroom (`pluralis.testing.memory_budget`), and the record keeps what the stage took past its weights and
state, the largest of which gives the card's row (`pluralis.engine.plugins.memory`). A turn out of memory under the cap
stops the step with its figures, and a card no run measured, outside a measuring run, is refused by name before any
stage loads.
"""

import gc
import json
import os
import sys
import time
import traceback
from collections import Counter
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from functools import cache
from pathlib import Path
from typing import Final

import pytest
import torch
from torch import Tensor

from pluralis.cli.ring_cut import RingModel
from pluralis.contracts.manifest import EpochManifest
from pluralis.engine.backends.cuda import CudaBackend
from pluralis.engine.kernels import deep_gemm_fp8
from pluralis.engine.plugins.checkpoint import Checkpoint, LoadReport
from pluralis.engine.plugins.deepseek_v4 import checkpoints
from pluralis.engine.plugins.deepseek_v4.checkpoint_weights import load_stage_weights
from pluralis.engine.plugins.deepseek_v4.config import (
    CONFIGS,
    FLASH_0731_ID,
    PRO_0813_ID,
    V4Config,
    keeps_wo_a_in_fp8,
    runs_fp8_gemms_on_deep_gemm,
)
from pluralis.engine.plugins.deepseek_v4.drafter import COMMIT_STEP, DRAFT_STEP
from pluralis.engine.plugins.deepseek_v4.moe import fastest_levers
from pluralis.engine.plugins.deepseek_v4.plugin import DeepSeekV4Plugin, stage_graphs
from pluralis.engine.plugins.deepseek_v4.variants import (
    DECODE,
    PREFILL_CHUNK,
    VERIFY_CHUNK,
    layer_plan,
    slot_keys,
    stage_plans,
)
from pluralis.engine.plugins.deepseek_v4.weights import layer_fp8_gemms
from pluralis.engine.plugins.memory import headroom_bytes
from pluralis.engine.plugins.registry import RING_DRAFT_LENGTHS
from pluralis.engine.ports import DrafterPort, StageModelPort, StageOutput
from pluralis.testing.manifests import RingStage, manifest, profile
from pluralis.testing.memory_budget import AllocatorCap, allocator_cap, cap_excess_bytes
from pluralis.testing.once import Once
from pluralis.testing.reference import (
    COSINE_MIN,
    FAR_DEVIATIONS,
    REL_ERR_MAX,
    FarFrames,
    far_under_median,
    gate_measures,
)
from pluralis.testing.reference.deepseek_v4_stage import ReferenceStage, VerifyFrame
from pluralis.testing.reference.deepseek_v4_stage_kernels import KernelRecord, kernel_records, kernel_summary
from pluralis.testing.stage_memory import CUTS, HEADROOM_TESTS, record_names, stage_memory
from pluralis.testing.stage_schedules import Call, Schedule

# why: every test here loads a real checkpoint; each stage's parameter names its model (`STAGES`)
pytestmark = pytest.mark.checkpoint

CUDA: Final = torch.device("cuda", 0)
# why: where each model's frames cross a boundary: the window's wrap (127), the fifth ratio-128 entry (639), the
# ratio-4 entry past which the indexer's top k drops entries (V4 Flash's top 512 at its 513th entry, 2,051; V4 Pro's
# top 1,024 at its 1,025th, 4,099) and the indexer's read past 4,096 positions (4,099)
BOUNDARIES: Final = {FLASH_0731_ID: (127, 639, 2051, 4099), PRO_0813_ID: (127, 639, 4099)}
# why: by draft length K, the frames at each boundary as (start less the boundary, width, positions kept), each
# starting where the one before stopped keeping, so a frame of every width from 2 to K + 1 crosses the boundary,
# rejects a suffix and is rewound over it: K = 5, V4 Flash's and V4 Pro's rings' (`RING_DRAFT_LENGTHS`)
REWINDS: Final = {
    5: ((-3, 6, 1), (-2, 5, 0), (-2, 4, 2), (0, 3, 0), (0, 2, 1), (1, 6, 6)),
}
# why: a rejected draft runs on another token of the vocabulary, as the rewound chunks of test_tiny_gpu.py do
REJECTED_SHIFT: Final = 97
GIB: Final = 2**30
# why: the caching allocator's count of the bytes its live blocks were asked for, before it rounds each block up, so a
# load's tensors' own bytes show apart from the rounding (`torch.cuda.memory_stats`)
REQUESTED_BYTES: Final = "requested_bytes.all.current"
# why: the sessions each slot of a stage serves in turn after the menu's first phase, as (prompt positions, first
# frame start, last frame start): a prompt in calls of P from position 0, then a verify frame of K + 1 positions from
# every start of the stretch, each keeping one position, as rounds that reject every draft. The first meets every
# offset of the ratio-4 windows and of the ratio-128 entries at 3,967 and 4,095 while the indexer reads 1,024 entries,
# and every frame across the widening at 4,099; the second, a prompt of 4,224 positions, the prompt keys up to it and
# every offset past the widening. Past 4,351 only the first phase's calls reach a slot's keys (`reach_session`)
MENU: Final = ((3_840, 3_840, 4_098), (4_224, 4_224, 4_351))
# why: the caching allocator's counts, since the turn began, of the times it handed its cached blocks back to stay
# under its cap and of the times it ran out of memory under it (`torch.cuda.memory_stats`)
ALLOC_RETRIES: Final = "num_alloc_retries"
OUT_OF_MEMORY: Final = "num_ooms"


@dataclass(frozen=True, slots=True, kw_only=True)
class Step:
    """One model's checkpoint step: its configuration, its pinned checkpoint, the cut its stages run on one card, the
    draft length K, DSpark's block, and the frames every stage runs, each crossing the model's boundaries."""

    model_id: str
    config: V4Config
    checkpoint: Checkpoint
    cut: tuple[range, ...]
    frames: tuple[VerifyFrame, ...]

    @property
    def draft_length(self) -> int:
        """The K the model's test rings serve (`registry.RING_DRAFT_LENGTHS`)."""
        return RING_DRAFT_LENGTHS[self.model_id]

    @property
    def prompt_chunk(self) -> int:
        """The prefill chunk P the model's test rings serve, to which a slot is sized (`ring_cut.prefill_chunk`)."""
        return HEADROOM_TESTS[self.model_id].prompt_chunk

    @property
    def sessions(self) -> int:
        """The sessions a stage's turn holds at once (`stage_memory.HEADROOM_TESTS`), MAX_SESSIONS."""
        return HEADROOM_TESTS[self.model_id].sessions

    @property
    def deep_gemm(self) -> bool:
        """Whether the model's stages run their layers' dense fp8 projections on DeepGEMM's GEMM where it serves them
        (`config.runs_fp8_gemms_on_deep_gemm`)."""
        return runs_fp8_gemms_on_deep_gemm(self.model_id)

    @property
    def experts(self) -> frozenset[int]:
        """Three of a block's routed experts, its first, a middle one and its last, so the fp4 GEMM meets weights of
        each part of the expert bank without a CPU reference for every expert projection of a block."""
        count = self.config.n_routed_experts
        return frozenset({0, count // 2 - 1, count - 1})


def verify_frames(
    config: V4Config, draft_length: int, boundaries: tuple[int, ...], prompt_chunk: int
) -> tuple[VerifyFrame, ...]:
    """The frames every stage of `config` runs on one state, in order: a prompt chunk of `prompt_chunk` positions at
    position 0, then frames of every width from 2 to K + 1 in turn that keep every position, up to each of
    `boundaries`' REWINDS, which follow. Each frame starts where the one before
    stopped keeping; a frame's kept positions take the sequence's tokens, and each position it rejects another token.
    """
    widths, rewinds = tuple(range(2, draft_length + 2)), REWINDS[draft_length]
    positions = boundaries[-1] + rewinds[-1][0] + rewinds[-1][2]
    generator = torch.Generator().manual_seed(4)
    tokens = tuple(torch.randint(0, config.vocab_size, (positions,), generator=generator).tolist())

    def frame(start: int, width: int, kept: int) -> VerifyFrame:
        shifted = (
            tokens[p] if p < start + kept else (tokens[p] + REJECTED_SHIFT) % config.vocab_size
            for p in range(start, start + width)
        )
        return VerifyFrame(start=start, tokens=tuple(shifted), kept=kept)

    frames = [frame(0, prompt_chunk, prompt_chunk)]
    position = prompt_chunk
    for boundary in boundaries:
        first = boundary + rewinds[0][0]
        while position < first:
            width = min(widths[len(frames) % len(widths)], first - position)
            frames.append(frame(position, width, width))
            position += width
        frames.extend(frame(boundary + offset, width, kept) for offset, width, kept in rewinds)
        position = boundary + rewinds[-1][0] + rewinds[-1][2]
    return tuple(frames)


STEPS: Final = {
    model_id: Step(
        model_id=model_id,
        config=CONFIGS[model_id],
        checkpoint=checkpoints.CHECKPOINTS[model_id],
        cut=CUTS[model_id],
        frames=verify_frames(
            CONFIGS[model_id], RING_DRAFT_LENGTHS[model_id], boundaries, HEADROOM_TESTS[model_id].prompt_chunk
        ),
    )
    for model_id, boundaries in BOUNDARIES.items()
}
# why: each stage of each model's cut, marked with its model, so a run whose folder holds one model's checkpoint runs
# only that model's stages
STAGES: Final = [
    pytest.param(
        model_id,
        index,
        id=f"{model_id.split('/')[-1]}-stage-{index}-layers-{layers.start}-to-{layers.stop - 1}",
        marks=pytest.mark.checkpoint(model_id),
    )
    for model_id, step in STEPS.items()
    for index, layers in enumerate(step.cut)
]
# why: by hand, the bytes each V4 Flash 0731 stage builds once it's built, after its load, which its declaration counts
# and its load doesn't ask for: the fp32 copy of each hash-routed layer's gate, 256 by 4,096 at four bytes (4,194,304),
# vLLM's rotary table for each rope kind its layers use, the served 262,144 positions of 64 fp32 (67,108,864), and the
# block scales in DeepGEMM's layout of each layer's projections DeepGEMM serves (`config.DEEP_GEMM_FP8_GEMM`), 770,048
# a layer and 65,536 more for a ratio-4 layer's indexer (`test_stage_memory.py` has the sum): the head's 3 gates, 2
# kinds and 14 layers with 6 indexers, the body's 1 kind and 14 layers with 7, and the tail's 1 kind and 15 layers with
# 8, DSpark's projections running DeepSeek's GEMM; each `wo_a` is bf16, since `config.FP8_WO_A` doesn't name the model,
# so none has its block scales copied into DeepGEMM's layout
BUILT_AFTER_LOAD: Final = {0: 157_974_528, 1: 78_348_288, 2: 79_183_872}
# why: the stages whose built parts `BUILT_AFTER_LOAD` counts, V4 Flash 0731's
FLASH_STAGES: Final = [stage for stage in STAGES if stage.values[0] == FLASH_0731_ID]
# why: a live graph as a backend's report names it, by its variant's family and key
type Graph = tuple[str, tuple[int | bool | str, ...]]
# why: rows[phase][session][call], the hidden rows of each call of a stage's menu on the host, for the stage after
type MenuRows = list[list[list[Tensor]]]
# why: a drafter session beside a stage's session on the tail, the drafter and the session's state on it
type Drafting = tuple[DrafterPort, object]


@dataclass(frozen=True, slots=True, kw_only=True)
class StageRun:
    """What one stage's turn leaves on the host: the cold load's report and the GPU's memory around it (before it,
    resident, the bytes its tensors asked for, the peak, and once the stage is freed), the stage's weights with
    MAX_SESSIONS sessions' state and with one, the allocator's cap, the bytes outside the allocator before the turn and
    the device's total, the allocator's figures at the end of the one session's frames and with the menu live
    (`allocator_figures`), the graphs live then, KERNEL-1's records, the plugin's rows of every frame, the seconds of
    each part, and the reference cut's rows of every frame or why it could not compute them."""

    report: LoadReport
    before_bytes: int
    resident_bytes: int
    requested_bytes: int
    peak_bytes: int
    freed_bytes: int
    held_bytes: int
    one_held_bytes: int
    cap: AllocatorCap
    context_bytes: int
    device_bytes: int
    one_slot: dict[str, int]
    menu: dict[str, int]
    graphs: tuple[Graph, ...]
    kernel_records: list[KernelRecord]
    frame_rows: list[Tensor]
    seconds: dict[str, float]
    reference_rows: list[Tensor] | None = None
    reference_failure: str | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class MenuSession:
    """One session of a stage's menu: its prompt calls of P positions through the stage's prefill, in order, then its
    verify frames of K + 1 positions."""

    prompt: Schedule
    frames: Schedule


@dataclass(frozen=True, slots=True, kw_only=True)
class Served:
    """The served stage's part of a turn: the rows of the step's frames, the allocator's figures at their end and with
    the menu live, the graphs live then, the menu's rows for the stage after, and each part's seconds."""

    frame_rows: list[Tensor]
    one_slot: dict[str, int]
    menu: dict[str, int]
    graphs: tuple[Graph, ...]
    menu_rows: MenuRows
    seconds: dict[str, float]


class TurnOutOfMemoryError(RuntimeError):
    """A stage's turn out of memory under its cap, with the figures MEM-1 holds and the allocator's own then."""

    def __init__(self, stage: int, figures: Mapping[str, object]) -> None:
        super().__init__(f"stage {stage}'s turn ran out of memory under its cap: {json.dumps(figures)}")


def read_cold(checkpoint: Checkpoint, folder: Path) -> None:
    """Each file `checkpoint` pins, flushed to the disk and dropped from the page cache, so the next load reads it
    from the disk; the kernel drops only a file's clean pages, hence the flush."""
    for pinned in (checkpoint.index, *checkpoint.shards):
        with (folder / pinned.name).open("rb") as handle:
            os.fsync(handle.fileno())
            if sys.platform == "linux":
                os.posix_fadvise(handle.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)


def step_graphs(step: Step, layers: range) -> int:
    """The graphs the plugin bounds a stage of `layers` at, at the step's K and the prompt chunk its rings serve, the
    tail's with its drafter's (`plugin.stage_graphs`)."""
    return stage_graphs(
        step.config,
        layers,
        draft_length=step.draft_length,
        prompt_chunk=step.prompt_chunk,
        coordinator=layers.stop == step.config.n_layers,
    )


def menu_graphs(step: Step, layers: range) -> Counter[Graph]:
    """The graphs a stage of `layers` holds once each of the turn's slots has met every key `variants.slot_keys` names
    at the step's K and P, keyed as `slots.py` keys them (the slot, a chunk's width, each position's read width and
    compress flag at each compressing plan, the in-graph mixture of experts' family), and on the tail each drafter
    slot's commit and draft steps (`drafter.py`)."""
    levers = fastest_levers(step.config, CUDA)
    held = (levers.family,) if levers.in_graph else ()
    plans = stage_plans([layer_plan(step.config, layer) for layer in layers])
    keys = slot_keys(
        plans, positions=step.config.max_positions, draft_length=step.draft_length, prompt_chunk=step.prompt_chunk
    )
    graphs: Counter[Graph] = Counter()
    for index in range(step.sessions):
        for found in keys:
            width = () if found.family == DECODE else (len(found.key),)
            flat = tuple(value for at in found.key for one in at for value in (one.read_width, one.compress))
            graphs[found.family, (index, *width, *flat, *held)] += 1
        if layers.stop == step.config.n_layers and levers.in_graph:
            graphs[COMMIT_STEP, (index,)] += 1
            graphs[DRAFT_STEP, (index, levers.family)] += 1
    return graphs


def ring(step: Step) -> EpochManifest:
    """The step's cut as the manifest of a test ring of it, at the K and the prefill chunk its rings serve, the
    coordinator on the tail; no address is ever dialled."""
    stages = [
        RingStage(
            node_id=f"node-{index}", address=f"127.0.0.1:{29_600 + index}", layer_start=held.start, layer_end=held.stop
        )
        for index, held in enumerate(step.cut)
    ]
    partition = tuple((stage.node_id, stage.layer_start, stage.layer_end) for stage in stages)
    model = RingModel(model_id=step.model_id, layers=step.config.n_layers, partition=partition)
    execution = profile(draft_length=step.draft_length, prefill_chunk_positions=step.prompt_chunk)
    return manifest(stages, execution=execution, model=model)


def menu_session(step: Step, prompt: int, first: int, last: int, *, seed: int) -> MenuSession:
    """A session of the menu on tokens of its own, drawn from `seed`: `prompt` positions from position 0 in calls of
    P, then a verify frame of K + 1 positions from each start from `first` to `last`."""
    width, chunk = step.draft_length + 1, step.prompt_chunk
    generator = torch.Generator().manual_seed(seed)
    tokens = tuple(torch.randint(0, step.config.vocab_size, (last + width,), generator=generator).tolist())
    return MenuSession(
        prompt=tuple(
            Call(start=start, tokens=tokens[start : start + chunk], prefill=True) for start in range(0, prompt, chunk)
        ),
        frames=tuple(Call(start=start, tokens=tokens[start : start + width]) for start in range(first, last + 1)),
    )


@cache
def chunk_starts(model_id: str) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """The starts of the last frame of each prompt-chunk key and of each verify-chunk key that a stage of the model's
    cut meets over the context the model serves (`variants.slot_keys`), over every stage of the cut, each ascending."""
    step = STEPS[model_id]
    plans = {stage_plans([layer_plan(step.config, layer) for layer in layers]) for layers in step.cut}
    found = [
        each
        for held in plans
        for each in slot_keys(
            held, positions=step.config.max_positions, draft_length=step.draft_length, prompt_chunk=step.prompt_chunk
        )
    ]
    return (
        tuple(sorted({each.start for each in found if each.family == PREFILL_CHUNK})),
        tuple(sorted({each.start for each in found if each.family == VERIFY_CHUNK})),
    )


def reach_session(step: Step, *, seed: int) -> MenuSession:
    """A session that meets every chunk key of the context the model serves on each stage of its cut, on tokens of
    its own drawn from `seed`: a prompt chunk of P through the stage's prefill at each prompt-chunk key's start and a
    verify frame of K + 1 through its run at each verify-chunk key's start (`chunk_starts`). A slot then holds the
    graphs of a slot whose sessions have reached the context's end, as the first slot's warm-up leaves it at load
    (`warm_chunks`), where a session from position 0 reaches the last keys only after 260,000 positions."""
    width, chunk = step.draft_length + 1, step.prompt_chunk
    prompts, frames = chunk_starts(step.model_id)
    generator = torch.Generator().manual_seed(seed)

    def drawn(count: int) -> tuple[int, ...]:
        return tuple(torch.randint(0, step.config.vocab_size, (count,), generator=generator).tolist())

    return MenuSession(
        prompt=tuple(Call(start=start, tokens=drawn(chunk), prefill=True) for start in prompts),
        frames=tuple(Call(start=start, tokens=drawn(width)) for start in frames),
    )


def menu_sessions(step: Step) -> tuple[tuple[MenuSession, ...], ...]:
    """The menu's sessions phase by phase, in each phase one for each of the turn's slots: first `reach_session`'s,
    then `MENU`'s."""
    slots = range(step.sessions)
    reach = tuple(reach_session(step, seed=len(MENU) * step.sessions + slot) for slot in slots)
    return (
        reach,
        *(
            tuple(menu_session(step, *bounds, seed=phase * step.sessions + slot) for slot in slots)
            for phase, bounds in enumerate(MENU)
        ),
    )


def allocator_figures() -> dict[str, int]:
    """The caching allocator's figures now, in bytes: reserved and allocated, now and at their peaks, the peak its
    blocks asked for, the bytes in use outside it, and its counts of cap retries and out-of-memory errors."""
    free, total = torch.cuda.mem_get_info(CUDA)
    stats = torch.cuda.memory_stats(CUDA)
    reserved = stats["reserved_bytes.all.current"]
    return {
        "reserved": reserved,
        "peak_reserved": stats["reserved_bytes.all.peak"],
        "allocated": stats["allocated_bytes.all.current"],
        "peak_allocated": stats["allocated_bytes.all.peak"],
        "peak_requested": stats["requested_bytes.all.peak"],
        "context_end": total - free - reserved,
        "alloc_retries": stats[ALLOC_RETRIES],
        "out_of_memory": stats[OUT_OF_MEMORY],
    }


def greedy(_slot: int, logits: Tensor) -> Tensor:
    """A draft's token, the drafter's most likely one, as an int64 [] tensor on its device."""
    return logits.argmax()


def call_output(stage: StageModelPort, state: object, call: Call, hidden: Tensor | None) -> StageOutput:
    """One call of a session held as `state` on `stage`: a prompt call through the stage's prefill, a frame through its
    run, on `hidden`, the stage before's rows of the same call, moved to the GPU, or on the head on its tokens."""
    compute = stage.prefill if call.prefill else stage.run
    return compute(state, call.start, list(call.tokens), None if hidden is None else hidden.to(CUDA))


def session_rows(
    stage: StageModelPort, state: object, session: MenuSession, inputs: list[Tensor] | None, drafting: Drafting | None
) -> list[Tensor]:
    """The hidden rows of each call of `session`, held as `state` on `stage`, in order on the host, on the stage
    before's rows of each call, `inputs`. On the tail a drafter session, `drafting`, commits each prompt call's taps
    and then drafts K from the anchor the first frame starts at, as a coordinator does before its first round."""
    calls = (*session.prompt, *session.frames)
    given: list[Tensor | None] = [None] * len(calls) if inputs is None else list(inputs)
    drafter, draft = drafting if drafting is not None else (None, None)
    rows: list[Tensor] = []
    for number, (call, hidden) in enumerate(zip(calls, given, strict=True)):
        if drafter is not None and number == len(session.prompt):
            anchor = session.frames[0]
            drafter.draft(draft, anchor.start, anchor.tokens[0], len(anchor.tokens) - 1, greedy)
        output = call_output(stage, state, call, hidden)
        rows.extend([] if output.hidden is None else [output.hidden.cpu()])
        if drafter is not None and call.prefill:
            assert output.taps is not None
            drafter.commit(draft, call.start, output.taps, list(call.tokens))
    return rows


def menu_turn(
    step: Step, stage: StageModelPort, drafter: DrafterPort | None, backend: CudaBackend, inputs: MenuRows | None
) -> tuple[MenuRows, dict[str, int], tuple[Graph, ...]]:
    """The stage's menu (`menu_sessions`), phase by phase, a session on each slot held until the phase ends, on the
    stage before's rows of its calls, `inputs`, with a drafter session beside each in the tail's last phase; the
    allocator's figures and the live graphs with the last phase's sessions held, and each call's rows for the stage
    after."""
    rows: MenuRows = []
    figures: dict[str, int] = {}
    graphs: tuple[Graph, ...] = ()
    phases = menu_sessions(step)
    for number, sessions in enumerate(phases):
        last = number == len(phases) - 1
        given: list[list[Tensor] | None] = [None] * len(sessions) if inputs is None else list(inputs[number])
        states = [stage.new_state(step.draft_length) for _ in sessions]
        drafts: list[Drafting | None] = [None] * len(sessions)
        if last and drafter is not None:
            drafts = [(drafter, drafter.new_state()) for _ in sessions]
        rows.append([session_rows(stage, *held) for held in zip(states, sessions, given, drafts, strict=True)])
        if last:
            torch.cuda.synchronize(CUDA)
            figures = allocator_figures()
            graphs = tuple((graph.family, graph.key) for graph in backend.report().graphs)
        for state in states:
            stage.release_state(state)
        for drafting, draft in (held for held in drafts if held is not None):
            drafting.release_state(draft)
    return rows, figures, graphs


def plugin_frames(step: Step, stage: StageModelPort, state: object, inputs: list[Tensor] | None) -> list[Tensor]:
    """The stage's rows of each of the step's frames, run in order on `state`, a session the stage holds, on the host:
    the streams [n, hc, dim] in bf16, or on the tail the logits [n, vocab] in fp32, every position of the frame,
    rejected drafts included, a frame wider than K + 1 through the stage's prefill as a prompt chunk. A stage that does
    not embed takes `inputs`, the stage before's rows of each frame."""
    frame_rows: list[Tensor] = []
    for index, frame in enumerate(step.frames):
        hidden = None if inputs is None else inputs[index].to(CUDA)
        verb = stage.prefill if len(frame.tokens) > step.draft_length + 1 else stage.run
        output = verb(state, frame.start, list(frame.tokens), hidden)
        computed = output.hidden if output.logits is None else output.logits
        assert computed is not None
        frame_rows.append(computed.cpu())
    return frame_rows


def released() -> int:
    """The GPU's allocated bytes once what was dropped and cuBLAS's workspaces are freed and the cache emptied."""
    gc.collect()
    # why: torch keeps a cuBLAS workspace per stream that ran cuBLAS for the process, and each stage's turn adds
    # streams of its own, so a turn would hold earlier stages' under its cap; torch's CUDA leak check frees them so too
    torch._C._cuda_clearCublasWorkspaces()
    torch.cuda.empty_cache()
    return torch.cuda.memory_allocated(CUDA)


def served_turn(
    step: Step, folder: Path, index: int, inputs: list[Tensor] | None, menu_inputs: MenuRows | None
) -> Served:
    """Stage `index` as a stage process builds it from the step's ring manifest, the tail with its drafter, on a CUDA
    backend of its own bounded at the graphs the plugin counts for the stage: the step's frames on one session, on
    `inputs`, and the allocator's figures at their end, then the menu (`menu_turn`) on `menu_inputs`."""
    clock = [time.monotonic()]
    plugin, served = DeepSeekV4Plugin(folder), ring(step)
    bound = plugin.graph_count(served, index)
    backend = CudaBackend(CUDA, graphs=plugin.spec(step.model_id).graph_steps, graph_bound=bound)
    stage = plugin.load_stage(served, index, backend)
    drafter = plugin.load_drafter(served, backend) if index == served.coordinator_stage else None
    clock.append(time.monotonic())
    state = stage.new_state(step.draft_length)
    frame_rows = plugin_frames(step, stage, state, inputs)
    torch.cuda.synchronize(CUDA)
    one_slot = allocator_figures()
    stage.release_state(state)
    clock.append(time.monotonic())
    menu_rows, menu, graphs = menu_turn(step, stage, drafter, backend, menu_inputs)
    clock.append(time.monotonic())
    parts = ("served_load", "plugin_frames", "menu")
    return Served(
        frame_rows=frame_rows,
        one_slot=one_slot,
        menu=menu,
        graphs=graphs,
        menu_rows=menu_rows,
        seconds={part: round(end - start, 1) for part, start, end in zip(parts, clock[:-1], clock[1:], strict=True)},
    )


def plugin_turn(
    step: Step, folder: Path, index: int, inputs: list[Tensor] | None, menu_inputs: MenuRows | None, excess_bytes: int
) -> tuple[StageRun, MenuRows]:
    """The plugin's turn on the GPU for stage `index`: its load from cold files and KERNEL-1 on its weights, then
    freed, and the served stage's frames and menu (`served_turn`), with the caching allocator capped from before the
    load at the stage's weights, the turn's sessions' state and `excess_bytes`, less the bytes in use outside the
    allocator; out of memory under the cap, it raises `TurnOutOfMemoryError` with its figures."""
    layers = step.cut[index]
    read_cold(step.checkpoint, folder)
    # why: the bytes earlier GPU work in the process left allocated, which the load's own bytes are counted past
    before = released()
    asked = torch.cuda.memory_stats(CUDA)[REQUESTED_BYTES]
    declared = stage_memory(step.model_id, layers)
    held = declared.holding(step.sessions)
    free, total = torch.cuda.mem_get_info(CUDA)
    context = total - free - torch.cuda.memory_reserved(CUDA)
    given = held + headroom_bytes(excess_bytes)
    cap = allocator_cap(budget_bytes=given, stage_bytes=held, context_bytes=context, total_bytes=total)
    torch.cuda.set_per_process_memory_fraction(cap.fraction, CUDA)
    torch.cuda.reset_peak_memory_stats(CUDA)
    torch.cuda.reset_accumulated_memory_stats(CUDA)
    clock = [time.monotonic()]
    try:
        weights = load_stage_weights(
            step.config,
            step.checkpoint,
            folder,
            layers,
            drafter=layers.stop == step.config.n_layers,
            device=CUDA,
            fp8_wo_a=keeps_wo_a_in_fp8(step.model_id),
        )
        clock.append(time.monotonic())
        resident, peak = torch.cuda.memory_allocated(CUDA), torch.cuda.max_memory_allocated(CUDA)
        report = weights.report
        requested = torch.cuda.memory_stats(CUDA)[REQUESTED_BYTES] - asked
        records = kernel_records(step.config, weights, step.experts, deep_gemm=step.deep_gemm)
        clock.append(time.monotonic())
        # why: the served stage reads the same files again, and two copies of a stage's weights don't fit its budget
        del weights
        released()
        served = served_turn(step, folder, index, inputs, menu_inputs)
    except RuntimeError as error:
        if torch.cuda.memory_stats(CUDA)[OUT_OF_MEMORY] == 0:
            raise
        figures = {"weights_and_state": held, "context": context, "cap": cap.allowed_bytes, "fraction": cap.fraction}
        figures |= {"budget": cap.budget_bytes, **allocator_figures()}
        # why: the failed turn's frames hold its stage on the GPU, which the step's other modules then run beside
        traceback.clear_frames(error.__traceback__)
        raise TurnOutOfMemoryError(index, figures) from error
    finally:
        # why: the reference cut runs DeepSeek's own model on the stage, which the stage's budget does not cover
        torch.cuda.set_per_process_memory_fraction(1.0, CUDA)
    freed = released()
    parts = ("load", "kernels")
    seconds = {part: round(end - start, 1) for part, start, end in zip(parts, clock[:-1], clock[1:], strict=True)}
    run = StageRun(
        report=report,
        before_bytes=before,
        resident_bytes=resident,
        requested_bytes=requested,
        peak_bytes=peak,
        freed_bytes=freed,
        held_bytes=held,
        one_held_bytes=declared.holding(1),
        cap=cap,
        context_bytes=context,
        device_bytes=total,
        one_slot=served.one_slot,
        menu=served.menu,
        graphs=served.graphs,
        kernel_records=records,
        frame_rows=served.frame_rows,
        seconds=seconds | served.seconds,
    )
    return run, served.menu_rows


def reference_turn(
    step: Step, run: StageRun, folder: Path, layers: range, inputs: list[Tensor] | None, scratch: Path
) -> StageRun:
    """The plugin's turn joined by the reference cut's, in the GPU memory the plugin freed: the cut at the stage's
    layers loaded from the same files and its rows of every one of the step's frames, rewinds included, on the stage
    before's rows of each frame, `inputs`, as the plugin took them, or, when the cut cannot compute them, why, with the
    traceback. A cut that fails then fails only this stage's MODEL-1, so the rental's evidence of the plugin's turn
    stands."""
    clock = time.monotonic()
    try:
        reference = ReferenceStage(step.config, layers, device=CUDA)
        reference.load(folder, scratch)
        loaded = time.monotonic()
        rows = reference.frames(step.frames, inputs)
    except Exception as error:  # why: the oracle's failure is that stage's MODEL-1 finding, named with its traceback
        return replace(run, reference_failure="".join(traceback.format_exception(error)))
    seconds = {"reference_load": round(loaded - clock, 1), "reference_rows": round(time.monotonic() - loaded, 1)}
    return replace(run, reference_rows=rows, seconds=run.seconds | seconds)


def load_record(run: StageRun) -> dict[str, object]:
    """A stage's load as the JUnit record keeps it: the report, its times in seconds, and the GPU's memory in GiB,
    the bytes allocated before the load and the bytes the load's tensors asked for among them."""
    report = run.report
    return {
        "file_count": report.file_count,
        "byte_count": report.byte_count,
        "load_s": report.load_ns / 1e9,
        "read_s": report.read_ns / 1e9,
        "hash_s": report.hash_ns / 1e9,
        "read_wait_s": report.read_wait_ns / 1e9,
        "copy_s": report.copy_ns / 1e9,
        "planned_files_at_once": report.planned_files_at_once,
        "files_at_once": report.files_at_once,
        "usable_cpus": report.usable_cpus,
        "weights_digest": report.weights_digest,
        "gpu_before_load_gib": run.before_bytes / GIB,
        "gpu_resident_gib": run.resident_bytes / GIB,
        "gpu_load_requested_gib": run.requested_bytes / GIB,
        "gpu_peak_gib": run.peak_bytes / GIB,
        "gpu_after_free_gib": run.freed_bytes / GIB,
        "live_graphs": len(run.graphs),
        "seconds": run.seconds,
    }


def memory_record(run: StageRun) -> dict[str, object]:
    """A stage's turn under its cap as the JUnit record keeps it, in bytes: the bytes outside the allocator before the
    load, the device's total, and with the menu live what the allocator reserved, its peak and the bytes outside it;
    the weights and the sessions' state, the cap, its fraction and the budget; the excess past the weights and state, a
    measuring run's largest the card's row; and the allocator's own figures with the menu live and at the end of the
    one session's frames, with one session's weights and state and its excess."""
    menu, one = run.menu, run.one_slot
    record: dict[str, object] = {
        "context": run.context_bytes,
        "device_total": run.device_bytes,
        "reserved": menu["reserved"],
        "peak_reserved": menu["peak_reserved"],
        "context_end": menu["context_end"],
        "weights_and_state": run.held_bytes,
        "cap": run.cap.allowed_bytes,
        "fraction": run.cap.fraction,
        "budget": run.cap.budget_bytes,
        "excess": menu["peak_reserved"] + menu["context_end"] - run.held_bytes,
    }
    one_excess = one["peak_reserved"] + one["context_end"] - run.one_held_bytes
    return record | {
        "allocator": menu,
        "one_slot": {**one, "weights_and_state": run.one_held_bytes, "excess": one_excess},
    }


def check_cut(step: Step) -> None:
    """The step's cut, as a test ring's manifest of it (`ring`), through the plugin's partition check, so a cut a ring
    could not serve (a tail short of the last layer, a tap layer before the tail's input, a prefill chunk the plugin
    refuses) fails before any stage loads."""
    DeepSeekV4Plugin().check_partition(ring(step))


def run_stages(
    step: Step,
    reporter: pytest.TerminalReporter,
    folder: Path,
    tmp_path_factory: pytest.TempPathFactory,
    record_testsuite_property,
    measuring: int | None,
) -> dict[int, StageRun]:
    """Each stage of the step's cut run in turn, the body stages and the tail and their reference cuts on the plugin's
    rows of each frame of the stage before, and their menus on the rows of each call of the stage before's, each
    stage's load recorded as the suite property `stage-load[stage-<i>]` and written to the terminal as soon as its turn
    ends, with its memory under the cap. Each turn is capped at the excess `measuring`, a measuring run's, names, or
    else the excess the device's card took for the model in its measured run; a card no run measured, outside a
    measuring run, is refused by name before any stage loads."""
    check_cut(step)
    excess = cap_excess_bytes(torch.cuda.get_device_name(CUDA), step.model_id, measuring=measuring)
    runs: dict[int, StageRun] = {}
    inputs: list[Tensor] | None = None
    menu_inputs: MenuRows | None = None
    for index, layers in enumerate(step.cut):
        run, menu_inputs = plugin_turn(step, folder, index, inputs, menu_inputs, excess)
        # why: a test case's own properties are refused under the JUnit family the lanes write (xunit2), and the lane
        # turns that warning into an error; a property of the test suite, one per stage, is not
        record = json.dumps(load_record(run))
        record_testsuite_property(f"stage-load[stage-{index}]", record)
        # why: a rented box's log keeps these lines however its run ends, and the JUnit file reaches the operator only
        # with the box's manifest, which a run stopped at its deadline never writes; they are written before the
        # reference cut runs, so a cut that fails cannot take them with it
        reporter.write_line(f"stage-load[stage-{index}] {record}")
        reporter.write_line(f"kernel-1-real[stage-{index}] {json.dumps(kernel_summary(run.kernel_records))}")
        reporter.write_line(f"{record_names(step.model_id)[index]} {json.dumps(memory_record(run))}")
        # why: on a box pytest's output is a pipe to tee, so the writer holds these lines until pytest's next flush,
        # which comes with the first test's report, after this fixture returns
        reporter.flush()
        scratch = tmp_path_factory.mktemp(f"stage-{index}")
        runs[index] = reference_turn(step, run, folder, layers, inputs, scratch)
        failure = runs[index].reference_failure
        reporter.write_line(f"stage-reference[stage-{index}] {failure.splitlines()[-1] if failure else 'computed'}")
        reporter.flush()
        inputs = run.frame_rows
    return runs


@pytest.fixture(scope="module")
def v4_stages(
    request: pytest.FixtureRequest,
    checkpoint_folder: Path,
    tmp_path_factory: pytest.TempPathFactory,
    record_testsuite_property,
    measure_headroom_bytes: int | None,
) -> Callable[[str], dict[int, StageRun]]:
    """The stages of a model's step, each run once for the module at the first test that asks for them (`run_stages`);
    a run's folder holds one model's checkpoint, so one model's stages run. A run that raised, pytest-timeout's end of
    a test past its bound among the causes, raises again for every later test of its model, so the stages never start
    over (`once.Once`)."""
    reporter = request.config.pluginmanager.get_plugin("terminalreporter")
    assert reporter is not None

    def run(model_id: str) -> dict[int, StageRun]:
        return run_stages(
            STEPS[model_id],
            reporter,
            checkpoint_folder,
            tmp_path_factory,
            record_testsuite_property,
            measure_headroom_bytes,
        )

    return Once(run)


# why: a tail's logits are [positions, vocab]; a stage's streams have two more dims
VOCAB_RANK: Final = 2


def frame_record(frame: VerifyFrame, rows: Tensor, reference: Tensor) -> dict[str, int | float]:
    """A frame's rows against the reference cut's, as the step's record keeps them: where the frame starts, its width,
    whether the bits are equal, the largest relative error and the cosine (`gate_measures`), and on the tail's logits
    how many rows keep the cut's top-1 token."""
    exact, error, cosine = gate_measures(rows, reference)
    record: dict[str, int | float] = {"start": frame.start, "width": len(frame.tokens), "exact": exact}
    record |= {"rel_err": error, "cosine": cosine}
    if rows.dim() == VOCAB_RANK:
        record["top1_kept"] = int((rows.argmax(dim=-1) == reference.argmax(dim=-1)).sum())
    return record


def far_record(far: FarFrames, records: list[dict[str, int | float]]) -> dict[str, object]:
    """A stage's frames far under its median cosine, as the step's record keeps them: the median, the median absolute
    deviation and the distance past which a frame is far, and each far frame's index among the step's frames with its
    record."""
    frames = [{"frame": index, **records[index]} for index in far.frames]
    return {"median": far.median, "deviation": far.deviation, "distance": far.distance, "frames": frames}


def far_line(stage: int, far: FarFrames, records: list[dict[str, int | float]]) -> str:
    """A stage's frames far under its median cosine in one line of the lane's summary: how many of its frames, the
    distance and the median, and each far frame's first position, width and cosine."""
    head = (
        f"model-1-real[stage-{stage}]: {len(far.frames)} of {len(records):,} frames more than {far.distance:.4g} under"
        f" the median cosine {far.median:.5f} ({FAR_DEVIATIONS} median absolute deviations of {far.deviation:.2g})"
    )
    named = [records[index] for index in far.frames]
    frames = [f"position {one['start']:,} width {one['width']} cosine {one['cosine']:.4f}" for one in named]
    return "; ".join([head, *frames])


@pytest.mark.assertion("MODEL-1")
@pytest.mark.parametrize(("model_id", "stage"), STAGES)
def test_a_stages_rows_on_its_real_layers_go_on_record_against_the_reference_cut(
    v4_stages, record_testsuite_property, lane_summary, model_id, stage
):
    """The rows of every verify frame of a V4 stage on its real weights, every position of the frame, rejected drafts
    included, the head's and the body's streams and the tail's logits, against the rows of DeepSeek's reference cut at
    the same layers, loaded from the same files through DeepSeek's convert.py and fed the same frames one token at a
    time on one state, rewound as the frames rewind, at every width from 2 to K + 1 and across each boundary: each
    frame's relative error, cosine and the tail's top-1 agreement go into the suite property `model-1-real[stage-<i>]`,
    a number and not a gate, since a full verify frame's kernels round by its row count and the real layers grow that
    rounding to a cosine near 0.99 (`frame_record`). Each frame whose cosine falls more than FAR_DEVIATIONS median
    absolute deviations of the stage's cosines under their median, as a frame that reads a wrong lane, slot or state
    does, goes into `model-1-real-far[stage-<i>]` and the lane's summary, reported and not gated. A cut that can't
    compute the frames, a frame whose rows take another shape or dtype than the cut's, or a NaN or an infinity in any
    frame's rows fails."""
    run, frames = v4_stages(model_id)[stage], STEPS[model_id].frames
    assert run.reference_rows is not None, run.reference_failure
    pairs = list(zip(run.frame_rows, run.reference_rows, strict=True))
    assert [(rows.shape, rows.dtype) for rows, _ in pairs] == [(cut.shape, cut.dtype) for _, cut in pairs]
    records = [frame_record(frame, rows, cut) for frame, (rows, cut) in zip(frames, pairs, strict=True)]
    record_testsuite_property(f"model-1-real[stage-{stage}]", json.dumps(records))
    far = far_under_median([record["cosine"] for record in records])
    record_testsuite_property(f"model-1-real-far[stage-{stage}]", json.dumps(far_record(far, records)))
    lane_summary.append(far_line(stage, far, records))
    assert [index for index, (rows, _) in enumerate(pairs) if not bool(torch.isfinite(rows).all())] == []


@pytest.mark.assertion("KERNEL-1")
@pytest.mark.parametrize(("model_id", "stage"), STAGES)
def test_each_gemm_on_a_stages_real_weights_matches_its_cpu_reference(
    v4_stages, record_testsuite_property, model_id, stage
):
    """Each fp8 projection of a V4 stage, an fp8 `wo_a` as its einsum, and three of each block's routed experts in fp4,
    on the GPU at one, six and 128 rows, and on a model `config.DEEP_GEMM_FP8_GEMM` names each projection of its
    layers DeepGEMM serves, as the stage runs it on DeepGEMM's GEMM with its scales in the load's layout, at each of
    one, six, 32 and 128 rows it serves, agree with their CPU references within KERNEL-1's bar, a relative error of
    0.02 and a cosine of 0.9999. A GEMM that is wrong only at a real model's shapes or on a scale its real weights
    hold, where the plugin and the reference cut run the same kernel and MODEL-1 cannot tell, or a DeepGEMM layout
    that gives a row another block's scale, fails here. The worst case of each GEMM goes into the JUnit record, and a
    stage that runs DeepGEMM's GEMM on this card but recorded no case of it fails too."""
    records = v4_stages(model_id)[stage].kernel_records
    record_testsuite_property(f"kernel-1-real[stage-{stage}]", json.dumps(kernel_summary(records)))
    failing = [record for record in records if not (record.rel_err <= REL_ERR_MAX and record.cosine >= COSINE_MIN)]
    assert failing == []
    shapes = layer_fp8_gemms(CONFIGS[model_id]).values()
    if runs_fp8_gemms_on_deep_gemm(model_id) and any(deep_gemm_fp8.measured(n, k, CUDA) for n, k in shapes):
        assert any(record.gemm == deep_gemm_fp8.KERNEL for record in records)


@pytest.mark.assertion("MEM-1")
@pytest.mark.parametrize(("model_id", "stage"), STAGES)
def test_a_stages_whole_menu_fits_its_weights_its_sessions_state_and_its_cards_headroom(
    v4_stages, record_testsuite_property, model_id, stage
):
    """Each V4 stage's turn, its cold load, KERNEL-1, its load as a stage process loads it, the one session's frames
    and the whole menu, MAX_SESSIONS sessions held with every key `variants.slot_keys` names live at each slot and the
    tail's drafter sessions beside them, ran capped from before the first load at its weights, MAX_SESSIONS sessions'
    state and its card's measured excess, or a measuring run's, less the bytes outside the allocator, so the CUDA
    context, the loads' staging and fragmentation, the graphs' pool and the drafter's slots fit what a card of exactly
    that memory gives. A load, a workspace or a capture past the excess runs out of memory under the cap and stops the
    step with its figures (`TurnOutOfMemoryError`); an uncapped turn reserves past the cap. The bytes outside the
    allocator grow as kernels load and graphs are made, so the allocator's peak and those bytes with the menu live are
    held together to the weights, the state, the excess and the drift margin, a failure naming the whole record, which
    keeps the excess a measuring run's largest gives the card's row."""
    run = v4_stages(model_id)[stage]
    record = memory_record(run)
    record_testsuite_property(record_names(model_id)[stage], json.dumps(record))
    assert run.menu["peak_reserved"] <= run.cap.allowed_bytes, record
    assert run.menu["peak_reserved"] + run.menu["context_end"] <= run.cap.budget_bytes, record


@pytest.mark.assertion("MEM-1")
@pytest.mark.parametrize(("model_id", "stage"), FLASH_STAGES)
def test_a_stages_load_asks_the_gpu_for_its_declared_weights_less_what_it_builds_after(v4_stages, model_id, stage):
    """Each V4 Flash 0731 stage's load asks the caching allocator for the stage's declared weights
    (`registry.stage_memory`) less the parts the stage builds once it's built (`BUILT_AFTER_LOAD`), to the byte, past
    whatever earlier GPU work in the process left allocated. A loader that keeps one tensor the declaration doesn't
    count, or takes a projection in a wider dtype than it counts, as fp32 compressor projections would, asks for more
    and fails here, where RENTAL-11's anchors, read from one run's records, stay green and MEM-1's cap catches only
    what passes its slack."""
    layers = STEPS[model_id].cut[stage]
    declared = stage_memory(model_id, layers).weight_bytes
    assert v4_stages(model_id)[stage].requested_bytes == declared - BUILT_AFTER_LOAD[stage]


@pytest.mark.assertion("GRAPH-2")
@pytest.mark.parametrize(("model_id", "stage"), STAGES)
def test_a_stages_whole_menu_holds_every_graph_its_bound_counts_and_no_other(v4_stages, model_id, stage):
    """Each real stage, loaded as a stage process loads it on a backend bounded at the graphs the plugin counts for it
    (`graph_count`), holds live, with the last of its menu's sessions held on its MAX_SESSIONS slots, exactly the
    graphs of every key `variants.slot_keys` names at each slot, the first by its load's warm-up and every slot by the
    menu's first phase (`reach_session`), and the tail's drafter steps (`menu_graphs`), as many as the bound. A bound
    that undercounts, as one counting a prompt chunk as K + 1 pieces does, refuses the capture past it and stops the
    step; a key the enumeration leaves out, which would refuse frames mid-serve as a ring's contexts grew, or a bound
    counting graphs no slot holds fails here."""
    step = STEPS[model_id]
    layers = step.cut[stage]
    graphs = v4_stages(model_id)[stage].graphs
    assert Counter(graphs) == menu_graphs(step, layers)
    assert len(graphs) == step_graphs(step, layers)
