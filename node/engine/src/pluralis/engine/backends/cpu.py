"""The CPU adapter of `ExecutionBackendPort` runs one thread with deterministic algorithms, so every row is bit-exact.

It runs plain torch on the CPU, which the unit and ring lanes drive at each model's tiny configuration. One thread
fixes the order of every reduction, so a row's bits do not depend on the machine's core count, and deterministic
algorithms make an operation without a deterministic CPU implementation fail instead of varying. Both settings are
process-wide, so the backend sets them once at construction; the test kit's reference driver sets the same two before
it runs DeepSeek's code. The variant is ignored because the CPU has no graphs, and a frame's priority because one
thread runs everything in the order it is issued. A frame's rows take one host copy each way, into the send buffer from
the stage's output and out of the receive buffer into memory of their own, aligned for the rows' dtype. Left out:
streams, graphs and device memory, which the CUDA backend holds.
"""

from collections.abc import Callable, Hashable
from contextlib import AbstractContextManager, nullcontext
from typing import Final

import torch
from torch import Tensor

from pluralis.contracts.plan import Operation
from pluralis.engine.ports import (
    SERIAL,
    Completion,
    ExecutionReport,
    GraphVariant,
    LinkBuffers,
    SideStreams,
    StateDescriptor,
)

CPU: Final = torch.device("cpu")


class _Passed:
    """A completion the work behind it has already reached."""

    def wait(self) -> None:
        """Return at once."""


PASSED: Final = _Passed()


class CpuBackend:
    """The CPU backend. It has one device, uses `torch.full` for state, and runs every forward without autograd.

    Forwards run under `torch.no_grad`, not inference mode, because the rows they return go on to the codec, the
    verifier and other stages. An inference-mode tensor refuses some uses outside that mode.
    """

    def __init__(self) -> None:
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        self._eager: set[str] = set()

    def device_group(self) -> tuple[torch.device, ...]:
        """The one CPU device."""
        return (CPU,)

    def alloc(self, descriptor: StateDescriptor) -> Tensor:
        """A CPU tensor of the descriptor's shape and dtype, every element at its fill value."""
        return torch.full(descriptor.shape, descriptor.fill, dtype=descriptor.dtype, device=CPU)

    def forward[**P, R](self, variant: Hashable, fn: Callable[P, R], *args: P.args, **kwargs: P.kwargs) -> R:
        """`fn(*args, **kwargs)` without autograd; the variant names a family the CPU runs eagerly, as it runs all."""
        self._eager.add(variant.family if isinstance(variant, GraphVariant) else str(variant))
        with torch.no_grad():
            return fn(*args, **kwargs)

    def side_streams(self) -> SideStreams:
        """One after another, the only way the CPU runs anything."""
        return SERIAL

    def report(self) -> ExecutionReport:
        """The CPU's: no graphs asked for or held, no streams, and every family it has run, each eagerly."""
        return ExecutionReport(
            device=str(CPU),
            graphs_requested=False,
            graph_bound=0,
            graphs=(),
            eager=tuple(sorted(self._eager)),
            streams=(),
        )

    def completion(self) -> Completion:
        """A point already passed: the CPU has finished the work issued on this thread when this is called."""
        return PASSED

    def annotate(self, name: str) -> AbstractContextManager[None]:
        """A context that does nothing, since no GPU profiler reads the CPU's work."""
        del name
        return nullcontext()

    @property
    def zeroed_send_buffers(self) -> bool:
        """True, the transport's default, since the CPU path keeps the fill, so a filler that skips a byte can't send
        an earlier frame's bytes."""
        return True

    def pin(self, link: LinkBuffers) -> AbstractContextManager[None]:
        """A context that does nothing, since the CPU copies from and into any memory alike."""
        del link
        return nullcontext()

    def priority(self, operation: Operation) -> AbstractContextManager[None]:
        """A context that does nothing, since one thread runs every operation's work in the order it is issued."""
        del operation
        return nullcontext()

    def write_rows(self, rows: Tensor, target: memoryview, offset: int) -> None:
        """The rows' bytes into `target` from `offset` on, in one copy through a tensor over the buffer."""
        # invariant: the tensor over the send buffer lives only in this call. torch keeps no export of the view, only
        # a reference to it, so the bridge's refusal to send a buffer while a view is held cannot see this tensor,
        # and a tensor kept past the return could write into bytes the transport is sending
        payload = torch.frombuffer(target, dtype=torch.uint8, offset=offset, count=rows.nbytes)
        payload.copy_(rows.contiguous().view(torch.uint8).reshape(-1))

    def read_rows(self, payload: memoryview, dtype: torch.dtype, shape: tuple[int, ...]) -> Tensor:
        """The rows copied once out of `payload` into memory of their own."""
        # why: the payload's address in the receive buffer is not aligned to its element size, and a tensor over the
        # read-only buffer would warn; the copy into a bytearray is the one copy a received frame needs
        return torch.frombuffer(bytearray(payload), dtype=dtype).reshape(shape)
