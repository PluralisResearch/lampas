"""The kernel warm-up of a GPU box's setup (WARM-1), in the gpu lane: on the tiny DeepSeek V4 in V4 Flash's weight
formats in every run of the lane, and on V4 Flash 0731's real tail in its checkpoint step, which runs only when the
lane is given the checkpoint's folder (`tools/check gpu --checkpoint-folder DIR`).

Box setup runs the warm-up, `tools/warm-kernels`, once a stage's files are on the box and before a ring starts the
stage, so a stage's first start doesn't spend the link-open wait compiling kernels. In each test the warm-up starts a
stage's tail once on the GPU, with tilelang's kernel cache in a folder of the test's own that starts empty, as a fresh
box's does (`TILELANG_CACHE_DIR`), and the tail then starts again from the same environment as a ring starts it
(`warm_up.start_once`), timed from its manifest's delivery to its `engine.process.started`, with its checkpoint's load
read from its own record. The tiny model's tail, layers 5 to 7 of the ring lane's cut, runs the block-scaled fp8 and
fp4 GEMMs and the quantisers that bf16 weights never run, at the tiny shapes, and draws its weights on the CPU at each
start, about 70 s of a start on a warm cache on an RTX PRO 6000's box, which no kernel cache shortens, so it holds the
cache alone.
V4 Flash's tail, layers 28 to 42 with DSpark's weights, loads its checkpoint, the warm-up there being the command's own
work (`warm_up.warm_up`), and holds the time to ready as well. Both starts' figures go into the JUnit record as
`warm-1[<model>]`; the warm-up's are those of a stage's first start on a cold cache.
"""

import json
from typing import Final

import pytest
import torch

from pluralis.cli.ring_cut import DEEPSEEK_V4_TINY
from pluralis.engine.config import LINK_OPEN_TIMEOUT_S
from pluralis.engine.plugins.deepseek_v4.config import FLASH_0731_ID
from pluralis.testing import warm_up

CUDA: Final = torch.device("cuda", 0)
# why: V4 Flash 0731's three-stage ring, the cut its checkpoint step's tail is of
FLASH_CUT: Final = warm_up.CUTS[FLASH_0731_ID][3]
# why: the tiny V4 in V4 Flash's weight formats, whose start compiles the quantised kernels at the ring lane's cut
TINY_QUANTISED: Final = "deepseek-v4-tiny-quantised"
TINY_CUT: Final = tuple(range(start, end) for _, start, end in DEEPSEEK_V4_TINY.partition)


def figures(start: warm_up.Start) -> dict[str, float | int]:
    """A start's figures as the JUnit record keeps them, its times in seconds."""
    return {
        "ready_s": start.ready_s,
        "load_s": start.load_s,
        "past_load_s": start.past_load_s,
        "added_files": len(start.added),
    }


def record(record_testsuite_property, model: str, warmed: warm_up.Start, start: warm_up.Start) -> None:
    """Both starts' figures, as the suite property `warm-1[<model>]`."""
    figured = {"warm_up": figures(warmed), "start": figures(start), "link_open_wait_s": LINK_OPEN_TIMEOUT_S.value}
    record_testsuite_property(f"warm-1[{model}]", json.dumps(figured))


@pytest.mark.assertion("WARM-1")
def test_a_tiny_stage_started_after_its_warm_up_compiles_nothing(tmp_path, monkeypatch, record_testsuite_property):
    """The tiny V4's tail in V4 Flash's weight formats, started on the GPU after a first start on an empty kernel
    cache, adds no file to that cache, and the first start filled it. A kernel whose cache key changes from one process
    to the next, and a start that reads another folder than the one the first start filled, compile at the second
    start and fail here, in every run of the gpu lane."""
    monkeypatch.setenv(warm_up.CACHE_VARIABLE, str(tmp_path / "kernel-cache"))
    warmed = warm_up.start_once(TINY_QUANTISED, TINY_CUT, 2, tmp_path / "warm-up", device=CUDA, folder=None)
    start = warm_up.start_once(TINY_QUANTISED, TINY_CUT, 2, tmp_path / "start", device=CUDA, folder=None)
    record(record_testsuite_property, TINY_QUANTISED, warmed, start)
    assert warmed.added != frozenset()
    assert start.added == frozenset()


@pytest.mark.checkpoint(FLASH_0731_ID)
@pytest.mark.assertion("WARM-1")
def test_a_stage_started_after_the_warm_up_compiles_nothing_and_reports_ready_inside_the_link_open_wait(
    checkpoint_folder, tmp_path, monkeypatch, record_testsuite_property
):
    """V4 Flash 0731's tail, started after the warm-up on the GPU, adds no file to the kernel cache and reports ready
    within the link-open wait past its checkpoint's load, and the warm-up, its first start on an empty cache, filled
    that cache. A warm-up that compiled none of the stage's kernels, or other shapes than its start runs, or into
    another folder than the one the stage reads; a kernel whose cache key changes from one process to the next; and a
    build whose compiles or captures outlast the wait leave a ring's start of the stage compiling while its neighbours,
    whose builds are over, wait out the link-open wait and stop."""
    monkeypatch.setenv(warm_up.CACHE_VARIABLE, str(tmp_path / "kernel-cache"))
    tail = len(FLASH_CUT) - 1
    (warmed,) = warm_up.warm_up(FLASH_0731_ID, FLASH_CUT, checkpoint_folder, [tail], tmp_path / "warm-up")
    start = warm_up.start_once(
        FLASH_0731_ID, FLASH_CUT, tail, tmp_path / "start", device=CUDA, folder=checkpoint_folder
    )
    record(record_testsuite_property, FLASH_0731_ID, warmed, start)
    assert warmed.added != frozenset()
    assert start.added == frozenset()
    assert start.past_load_s <= LINK_OPEN_TIMEOUT_S.value
