"""Torch's intra-op threads in a GPU stage's process, which the CUDA backend sets when it is built (THREADS-1 in the
gpu lane). The count belongs to the whole process, so the test puts back the count it found."""

from collections.abc import Iterator
from typing import Final

import pytest
import torch

from pluralis.engine.backends.cuda import CudaBackend
from pluralis.engine.config import GPU_INTRA_OP_THREADS

CUDA: Final = torch.device("cuda", 0)


@pytest.fixture
def threads_kept() -> Iterator[None]:
    """The process's intra-op thread count, put back once the test ends."""
    threads = torch.get_num_threads()
    yield
    torch.set_num_threads(threads)


@pytest.mark.assertion("THREADS-1")
@pytest.mark.usefixtures("threads_kept")
def test_a_cuda_backend_runs_torch_on_the_knobs_intra_op_threads():
    """A GPU stage's process builds the CUDA backend at its start, so the backend's count is the process's. A backend
    that kept torch's default, the host's CPUs rather than the container's quota, took 128 threads under a 15.36-CPU
    quota, where one sampler round took 7.09 s, and its float64 sums depended on the box."""
    torch.set_num_threads(GPU_INTRA_OP_THREADS.value + 1)

    CudaBackend(CUDA, graphs=False, graph_bound=0)

    assert torch.get_num_threads() == GPU_INTRA_OP_THREADS.value
