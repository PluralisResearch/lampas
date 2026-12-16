"""The frame-hop profile's workload on one CUDA device, its hop through the Iroh adapter and its measurement under
contention (PROFILE-6, PROFILE-7), and the tail-round measurement's rounds (PROFILE-8).

The profile's hops (`pluralis.testing.profiling.frame_hops`) take a frame's rows from the GPU onto the GPU through
links of the memory adapter and through a link of the Iroh adapter on the loopback, where noq copies each frame into
its own send buffer. The hop cases run the profile's own hop over that link, with the after path's links pinned as
the engine pins its links. The workload also times the transport's calls while a worker thread launches kernels beside
them, as the stage's worker does (`contended`). That case runs the measurement in a process of its own, because what
it guards is the process's exit, and gives it a measurement that fails with the bridge's own timeout, the error a
bridge call raises at its deadline. The tail-round measurement (`pluralis.testing.profiling.tail_round`) runs one
case at the tiny model's vocabulary, so the lane checks the rounds it would time at V4's. Nothing of ours is replaced.
"""

import subprocess
import sys
from collections.abc import Iterator
from typing import Final

import pytest
import torch

from pluralis.engine.backends.cuda import CudaBackend
from pluralis.engine.plugins.deepseek_v4.config import TINY
from pluralis.testing.profiling import frame_hops, tail_round

CUDA: Final = torch.device("cuda", 0)

FAILING_MEASUREMENT: Final = """
from pluralis.testing.profiling.frame_hops import contended


def measure() -> None:
    raise TimeoutError("no answer within the deadline")


contended(measure)
"""
# units: seconds for the process to import torch, start CUDA in the worker, fail and end; a worker that is never
# stopped keeps the process alive past any bound
EXIT_WITHIN_S: Final = 60.0


@pytest.mark.assertion("PROFILE-6")
def test_a_measurement_that_fails_under_contention_ends_its_process_with_the_failure():
    """A measurement that raises while the worker thread launches kernels beside it ends the process with exit status
    1 and the measurement's own error. A worker that the failure leaves running keeps launching kernels and, as a
    thread the interpreter waits for, keeps the profile's workload process alive until the step's bound kills it, so
    the step loses its record and the error that caused it."""
    ended = subprocess.run(
        [sys.executable, "-c", FAILING_MEASUREMENT],
        capture_output=True,
        text=True,
        timeout=EXIT_WITHIN_S,
        check=False,
    )
    failure = "TimeoutError: no answer within the deadline"
    assert (ended.returncode, failure in ended.stderr.splitlines()) == (1, True)


def bits(rows: torch.Tensor) -> bytes:
    """The bytes of `rows`, wherever they are, in row-major order."""
    return rows.contiguous().view(torch.uint8).cpu().numpy().tobytes()


@pytest.fixture(scope="module")
def hops() -> Iterator[dict[str, frame_hops.Hop]]:
    """The profile's hops on the first GPU by name, with the after path's links pinned by the CUDA backend."""
    with frame_hops.hops(CudaBackend(CUDA, graphs=False, graph_bound=0)) as cases:
        yield {case.name: case for case in cases}


@pytest.mark.assertion("PROFILE-7")
@pytest.mark.parametrize("name", ["quic-6", "quic-256"], ids=["verify-frame", "prefill-chunk"])
def test_a_hop_through_the_iroh_adapter_carries_its_rows_onto_the_gpu_bit_for_bit(hops, name):
    """The profile's hop through a link of the Iroh adapter takes a 6-position verify frame's and a 256-position
    chunk's rows from the GPU, through noq's send, onto the GPU bit for bit, so the send the profile times is that of a
    frame that crossed whole. A hop that timed a frame cut at the stream's 8 MiB window, which the 256-position chunk
    passes by 1,266 bytes, or rows taken from a stale buffer, would report the cost of a send that never carried the
    frame."""
    case = hops[name]
    _times, rows = frame_hops.hop(case, None)
    assert rows is not None
    assert bits(rows) == bits(case.rows)


@pytest.mark.assertion("PROFILE-8")
def test_the_tail_round_measurement_serves_each_round_through_the_tails_draft_path():
    """A case of the tail-round measurement at the tiny model's 512-token vocabulary and K = 3 serves ROUNDS measured
    rounds, each verifying the K drafts the round before drafted, and records verify and draft medians above zero. A
    stand-in drafter whose state the tail read as K = 0, a loop that sent no drafts back or a case that timed nothing
    would put a sampler without its drafts beside its bound of 2% of the measured round."""
    draft_length = 3
    case = tail_round.measured(
        CudaBackend(CUDA, graphs=False, graph_bound=0), TINY.vocab_size, draft_length, 1.0, "spread"
    )
    timed = (case.verify.median_us > 0, case.draft.median_us > 0)
    assert (case.rounds, case.drafts_verified, timed) == (
        tail_round.ROUNDS,
        tail_round.ROUNDS * draft_length,
        (True, True),
    )
