"""The test kit's stage process launcher on the GPU (LAUNCH-2), in the gpu lane.

The gpu lane runs every test in one pytest process (`-n 0`), and torch's caching allocator keeps each block a tensor
frees reserved for the process that freed it until the cache is emptied, so a stage process started on the same GPU
can use only what the driver has left. `StageProcess.start` returns those blocks before the stage starts.
"""

from typing import Final

import pytest
import torch

from pluralis.testing.stage_process import StageProcess

CUDA: Final = torch.device("cuda", 0)
# units: bytes, a request large enough to take a segment of its own, which the cache can return to the driver whole
FREED_BYTES: Final = 1 << 30


@pytest.mark.assertion("LAUNCH-2")
def test_a_stage_started_on_the_gpu_gets_the_memory_this_process_freed(tmp_path):
    """A stage process started on the GPU finds every byte this process freed there back with the driver, none of it
    held in this process's cache. A launcher that starts the stage beside that cache gives it the card less every block
    the lane's earlier tests freed, and a stage that needs most of the card, as V4 Flash's tail does with 69 GB, runs
    out of memory at its load."""
    torch.cuda.empty_cache()
    reserved = torch.cuda.memory_reserved(CUDA)
    freed = torch.empty(FREED_BYTES, dtype=torch.uint8, device=CUDA)
    del freed
    with StageProcess.start("body", "tcp", tmp_path / "stage", device=CUDA):
        assert torch.cuda.memory_reserved(CUDA) == reserved
