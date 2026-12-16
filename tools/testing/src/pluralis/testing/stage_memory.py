"""The GPU memory a checkpoint run's box needs, from the pins: the cut of each pinned model into the stages the gpu
lane's checkpoint step runs, one at a time on one card; the byte budget each stage is given, its plugin's memory
declaration for the sessions the step's turn holds at once (`registry.stage_memory`) and the headroom beside it that a
measured run recorded for the card and the model (`pluralis.engine.plugins.memory`), a card and model no run measured
refused by name. The CLI's `box` group refuses an offer whose GPU holds less than the cut's largest budget before it
rents, and each model's checkpoint step runs the cut under its stage's budget
(`node/engine/tests/gpu/test_v4_stages.py`, `node/engine/tests/gpu/test_qwen_stages.py`).

Nothing here names a model's arithmetic: a stage's weights and its session's state are what the model's plugin
declares, so a new model of an existing plugin, or a budget a member chooses below its card's, takes no new path. What
differs between the models' checkpoint steps is data in one table (`HEADROOM_TESTS`): the registry clause of the
step's memory test, the stage count of the ring cut it runs (`registry.RING_CUTS`), the sessions its turn holds and how
its JUnit record names a stage. Each session is sized at the K and the prefill chunk the model's test rings serve
(`registry.RING_DRAFT_LENGTHS`, `ring_cut.prefill_chunk`).
"""

import hashlib
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Final

from pluralis.cli.ring_cut import prefill_chunk
from pluralis.engine.config import MAX_SESSIONS
from pluralis.engine.plugins import registry
from pluralis.engine.plugins.deepseek_v4.config import FLASH_0731_ID, PRO_0813_ID
from pluralis.engine.plugins.memory import StageMemory, measured_headroom
from pluralis.engine.plugins.qwen3_5.config import QWEN38_27B_ID
from pluralis.testing import qwen_stage_cuts


def stage_place(index: int, _layers: range) -> str:
    """A stage's name in its memory test's record by its place in the cut alone, as `stage-2`."""
    return f"stage-{index}"


@dataclass(frozen=True, slots=True, kw_only=True)
class MemoryTest:
    """A model's checkpoint-step memory test: the registry clause that caps the model's stages at a measuring run's
    headroom and records what they took, the stage count of the model's ring cut the step runs, the sessions the step's
    turn on a stage holds at once, the prefill chunk width each session's state is sized at, the one the model's test
    rings serve (`ring_cut.prefill_chunk`), and the name its JUnit record gives the stage at a place of the cut
    holding some layers. Each session is sized at the K the model's test rings serve
    (`registry.RING_DRAFT_LENGTHS`)."""

    clause: str
    stage_count: int
    sessions: int
    prompt_chunk: int
    stage_name: Callable[[int, range], str]


# why: each model's checkpoint step: V4 Flash 0731's three stages of step 4.6 and V4 Pro 0813's eleven of step 5.12,
# each named by its place, holding MAX_SESSIONS sessions, the whole menu a V4 stage's graph bound counts, and
# Qwen3.8-27B's default cut serving one session, each named by its place and layers, each at the prefill chunk the
# model's test rings serve; a measuring run of a model without one would measure nothing, so it is refused
HEADROOM_TESTS: Final[Mapping[str, MemoryTest]] = MappingProxyType(
    {
        FLASH_0731_ID: MemoryTest(
            clause="MEM-1",
            stage_count=3,
            sessions=MAX_SESSIONS.value,
            prompt_chunk=prefill_chunk(FLASH_0731_ID),
            stage_name=stage_place,
        ),
        PRO_0813_ID: MemoryTest(
            clause="MEM-1",
            stage_count=11,
            sessions=MAX_SESSIONS.value,
            prompt_chunk=prefill_chunk(PRO_0813_ID),
            stage_name=stage_place,
        ),
        QWEN38_27B_ID: MemoryTest(
            clause="QMEM-1",
            stage_count=3,
            sessions=1,
            prompt_chunk=prefill_chunk(QWEN38_27B_ID),
            stage_name=qwen_stage_cuts.stage_name,
        ),
    }
)
CUTS: Final[Mapping[str, tuple[range, ...]]] = MappingProxyType(
    {model: registry.RING_CUTS[model][test.stage_count] for model, test in HEADROOM_TESTS.items()}
)
# why: the slowest stages a checkpoint step has run, V4 Flash 0731's on an RTX PRO 6000 S, took 27 minutes each,
# 4,773 s for three (the load, KERNEL-1, the frames and the oracle's turn, in the run that measured its card's row in
# `pluralis.engine.plugins.memory`), so a stage is bounded at 45 minutes
CHECKPOINT_STAGE_BOUND_S: Final = 2700
# why: what the step's first test does before its first stage, CUDA's start and the backend's, bounded at ten minutes
CHECKPOINT_SETUP_BOUND_S: Final = 600
# why: step 4.6's cut of V4 Flash 0731 into three stages, the tail with DSpark's weights, each on one RTX PRO 6000
FLASH_0731_CUT: Final = CUTS[FLASH_0731_ID]


def record_names(model: str) -> tuple[str, ...]:
    """The name of each stage of `model`'s cut in its memory test's JUnit record, `<clause>[<stage>]` with the clause
    in lowercase and the stage named as the test names it: a V4 Flash stage by its place, so the tail's is
    `mem-1[stage-2]`, and a Qwen3.8-27B stage by its place and its layers, so the tail's is
    `qmem-1[the-tail-46-to-63]`. The tests name their records by these, and a measuring run's verdict expects exactly
    these."""
    test = HEADROOM_TESTS[model]
    return tuple(
        f"{test.clause.lower()}[{test.stage_name(index, layers)}]" for index, layers in enumerate(CUTS[model])
    )


def stage_memory(model: str, layers: range) -> StageMemory:
    """The bytes the stage of `model` holding `layers` keeps on the device, as its plugin declares them, at the draft
    length its checkpoint step serves and its prefill chunk."""
    return registry.stage_memory(model, layers, registry.RING_DRAFT_LENGTHS[model], HEADROOM_TESTS[model].prompt_chunk)


def largest_stage_bytes(model: str) -> int:
    """The bytes the largest stage of `model`'s cut keeps on the device before its headroom: its weights and the state
    of the sessions the step's turn holds."""
    return max(stage_memory(model, layers).holding(HEADROOM_TESTS[model].sessions) for layers in CUTS[model])


def gpu_bytes(model: str, card: str) -> int:
    """The device memory a checkpoint run of `model` needs on the card whose CUDA name is `card`, the largest budget a
    stage of its cut is given: that stage's bytes and the headroom a measured run recorded for that card and model. A
    pair no run measured raises `UnmeasuredHeadroomError`, naming both."""
    return largest_stage_bytes(model) + measured_headroom(card, model).headroom_bytes


def held_models(folder: Path) -> list[str]:
    """The models whose pinned index `folder` holds, by the index's size and SHA-256 among the engine's pinned
    checkpoints."""
    return [
        model
        for model, checkpoint in registry.CHECKPOINTS.items()
        if (index := folder / checkpoint.index.name).is_file()
        and index.stat().st_size == checkpoint.index.size_bytes
        and hashlib.sha256(index.read_bytes()).hexdigest() == checkpoint.index.sha256
    ]


def checkpoint_bound_s(folder: Path) -> int:
    """The longest the checkpoint step's test may run on the checkpoint in `folder`: the setup's bound and a stage's
    for each stage of its model's cut. A folder of no one pinned model, whose tests the step's collection refuses, gets
    the setup's alone."""
    held = held_models(folder)
    stages = len(CUTS[held[0]]) if len(held) == 1 and held[0] in CUTS else 0
    return CHECKPOINT_SETUP_BOUND_S + stages * CHECKPOINT_STAGE_BOUND_S
