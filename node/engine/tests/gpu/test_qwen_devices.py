"""vLLM's delta rule kernels build their candidates for the GPU they load for (QDEVICE-1), in the gpu lane.

The vendored files pick the chunk output kernel's tiles and warp counts and the vector cumsum's tiles from what a GPU
reports when they import, and vLLM's callers ask device 0. A stage is one process on the GPU its `--device cuda:N`
names, so on a host whose cuda:0 is another GPU its candidates must still be its own GPU's, or a pin that is a
candidate there is refused and the stage never starts. A rental holds one GPU, so `pluralis.testing.qwen_host` shows a
fresh process a host of two, a recorded A100 or H100 at cuda:0 before the box's own GPU, and loads the kernels for
cuda:1; each test holds what they were built with to the same GPU loaded alone.
"""

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest


def host(out: Path, *options: str) -> subprocess.CompletedProcess[str]:
    """A fresh process of `pluralis.testing.qwen_host` given `options`, writing its record to `out`."""
    command = [sys.executable, "-m", "pluralis.testing.qwen_host", "--out", str(out), *options]
    return subprocess.run(command, capture_output=True, text=True, check=False)


def built(out: Path, *options: str) -> dict[str, Any]:
    """What the kernels were built with in a fresh process given `options`; a process that failed shows its error."""
    done = host(out, *options)
    assert done.returncode == 0, done.stderr
    return json.loads(out.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def alone(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """The box's GPU alone at cuda:0, as every other Qwen GPU test loads the kernels."""
    return built(tmp_path_factory.mktemp("alone") / "built.json")


@pytest.mark.assertion("QDEVICE-1")
@pytest.mark.parametrize(
    ("before", "shared_memory"),
    [pytest.param("a100", 166_912, id="behind-an-a100"), pytest.param("h100", 232_448, id="behind-an-h100")],
)
def test_the_kernels_build_the_candidates_of_the_gpu_they_load_for(tmp_path, alone, before, shared_memory):
    """Loaded for cuda:1 behind an A100 or an H100 at cuda:0, the kernels hold the same candidate lists and pinned
    configurations as on the same GPU alone, and the vendored files saw the other GPU's shared memory first.
    Candidates built from cuda:0 take its 64- and 128-wide output tiles, where the RTX 4090's pin (BK 32, BV 32) is no
    candidate, so the load refuses, and the H100's name gives the output kernel Hopper's warp counts."""
    behind = built(tmp_path / "behind.json", "--before", before)
    assert behind["shared_memory"] == [shared_memory, *alone["shared_memory"]]
    assert behind["candidates"] == alone["candidates"]
    assert behind["configs"] == alone["configs"]


@pytest.mark.assertion("QDEVICE-1")
def test_a_process_whose_kernels_loaded_refuses_to_load_them_for_another_gpu(tmp_path):
    """After the kernels load for cuda:0, a load for cuda:1 in the same process refuses, since the files built cuda:0's
    candidates when they imported and would serve cuda:1 with them."""
    done = host(tmp_path / "built.json", "--again", "1")
    assert done.returncode == 1, done.stderr
    assert "LoadedBeforeError: the vendored kernels imported in this process before" in done.stderr
