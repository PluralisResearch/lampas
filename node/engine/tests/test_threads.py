"""Torch's intra-op threads in a CPU stage's process, which the CPU backend sets when it is built (THREADS-2). The
count belongs to the whole process, so the test puts back the count it found."""

from collections.abc import Iterator

import pytest
import torch

from pluralis.engine.backends.cpu import CpuBackend


@pytest.fixture
def threads_kept() -> Iterator[None]:
    """The process's intra-op thread count, put back once the test ends."""
    threads = torch.get_num_threads()
    yield
    torch.set_num_threads(threads)


@pytest.mark.model
@pytest.mark.assertion("THREADS-2")
@pytest.mark.usefixtures("threads_kept")
def test_a_cpu_backend_runs_torch_on_one_intra_op_thread():
    """A CPU stage runs torch on the one intra-op thread its rows' bits need. On more threads each reduction's order
    follows the thread count, so the CPU ring's rows would depend on the machine they ran on."""
    torch.set_num_threads(2)

    CpuBackend()

    assert torch.get_num_threads() == 1
