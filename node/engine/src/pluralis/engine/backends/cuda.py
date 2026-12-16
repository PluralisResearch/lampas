"""The CUDA adapter of `ExecutionBackendPort`: one GPU per stage process, the session state on it, and each graph step
replayed from its CUDA graphs when the backend is asked for graphs.

A stage keeps its weights and caches on its one GPU. The backend runs deterministic algorithms and float32 matrix
products in IEEE float32 rather than TF32, so no kernel picks a cheaper rounding by itself. For the same reason a bf16
product sums its split-K partial results in float32: torch's default (`allow_bf16_reduced_precision_reduction`) lets
cuBLAS round them to bf16 first, which cuBLAS 13.1 does at some shapes and row counts (MiMo's attention output
projection at 32 rows, V4 Flash's indexer weights at 8 and 32 and V4 Pro's at 6 and 8), so a row whose partial sums
cancel errs by dozens of bf16 ulps of its result at that width and by half of one at the others. Split-K itself stays
allowed. The one convolution, Qwen3.5's short one, runs in bf16, which cuDNN's TF32 flag doesn't cover, so cuDNN's
flags stay as torch sets them, because setting cuDNN's precision through torch's newer flags makes its older
`allow_tf32` getter raise for any library that reads it. Torch's operators on the host, the sampler's among them, run
on GPU_INTRA_OP_THREADS intra-op threads, one, since torch's default counts the host's CPUs rather than the container's
quota and its float64 sums then depend on the box. These settings are process-wide, so the backend sets them once at
construction, as the CPU backend sets its own; the test kit's reference drivers set the same ones before they run a
reference model on a CUDA device. cuBLAS is deterministic only with `CUBLAS_WORKSPACE_CONFIG=:4096:8` in the process
environment before its first call; the engine reads no environment, so whoever starts the process sets it. The gpu
lane's `env` in `tools/lanes.toml` does this for its tests and for the stage processes they start. Under deterministic
algorithms, torch refuses a cuBLAS call without it, so a process that lacks it fails at its first matrix product
instead of varying. The device is the stage's one GPU, `cuda:N` from the process's `--device`, chosen by whoever starts
the process; the composition root refuses a device this process cannot reach before it builds this backend. A frame's
work runs on one of two streams made at construction, decode at the device's greatest priority and prefill at its least
(`torch.cuda.Stream.priority_range`), inside `priority`: the work stream waits for the stream current when it opens and
that stream waits for the work stream when it closes, both through events, so every frame is ordered after the one
before it, whichever stream ran it, and the work after it sees its rows. The scheduler issues a decode row only when
nothing else is in flight, so the priorities change nothing yet; they are the structure a decode frame beside a prefill
frame would need. Everything outside a frame runs on the device's default stream, which no thread of the engine
replaces, and a frame's rows cross between that stream and the transport's page-locked buffers on two copy streams
(`cuda_frames`, where the hand-off contract is). A backend made with `graphs` captures each `GraphVariant`'s step the
first time it meets it and replays the capture after, the eager families the step calls running between its graph parts
(`cuda_graphs`), and refuses a capture past `graph_bound` live graphs with `GraphBoundError` rather than serve the step
eagerly; made without, it runs every step eagerly, the eager twin GRAPH-1 holds the graphs to. A verify chunk's chains
run on `side_streams`. Each pair of a thread and a stream that runs a matrix product keeps a cuBLAS workspace of the
size `CUBLAS_WORKSPACE_CONFIG` names for the process's life, beside the stage's own tensors, so `memory.backend_bytes`
declares the most a backend holds, one workspace for each thread that runs a stage's products on the default stream,
each work stream and, with graphs, the capture stream and every side stream, so a stage's memory budget can count it.
`report` says what runs: the graphs that live, the eager families that ran and the priority each stream holds, read
back from the device, since a lever that reads as on and isn't costs a meaningless measurement.
"""

from collections.abc import Callable, Generator, Hashable
from contextlib import AbstractContextManager, contextmanager
from typing import Final, cast

import torch
from torch import Tensor

from pluralis.contracts.plan import Operation
from pluralis.engine.backends.cuda_frames import FrameCopies
from pluralis.engine.backends.cuda_graphs import CudaGraphs, GraphStepError
from pluralis.engine.backends.side_streams import ForkedPieces
from pluralis.engine.config import GPU_INTRA_OP_THREADS
from pluralis.engine.ports import (
    SERIAL,
    Completion,
    ExecutionReport,
    GraphVariant,
    LinkBuffers,
    SideStreams,
    StateDescriptor,
    StreamBinding,
)

# why: `ieee` is torch's name for plain float32 arithmetic, the setting that turns TF32 off.
IEEE: Final = "ieee"
# why: a frame runs on its operation's stream, one each, so decode can hold the device's greatest priority and prefill
# its least
WORK_OPERATIONS: Final = (Operation.DECODE, Operation.PREFILL)


class _Completion:
    """An event recorded on `stream` after the work issued there so far; `wait` returns once that work has finished."""

    def __init__(self, stream: torch.cuda.Stream) -> None:
        self._event = torch.cuda.Event()
        self._event.record(stream)

    def wait(self) -> None:
        """Wait on the host until the event has passed."""
        self._event.synchronize()


class CudaBackend:
    """One CUDA device. `torch.full` creates its state on it, and every forward runs there without autograd.

    Forwards run under `torch.no_grad`, not inference mode, for the CPU backend's reason, and with the device as the
    calling thread's current device. The engine's worker thread, not the thread that built the backend, runs them.
    `graphs` asks for graph steps to be captured; `graph_bound` is how many may live at once, any count from 0, which
    refuses every capture, upward: the stage plugin's `graph_count` in a stage process, and the sum of their counts on
    a backend several stage models share; each graph takes 6 MiB of pool at the tiny model's size.
    """

    def __init__(self, device: torch.device, *, graphs: bool, graph_bound: int) -> None:
        self._device = device
        torch.set_num_threads(GPU_INTRA_OP_THREADS.value)
        torch.cuda.set_device(device)
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.fp32_precision = IEEE
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
        default = torch.cuda.default_stream(device)
        least, greatest = default.priority_range()
        priorities = {Operation.DECODE: greatest, Operation.PREFILL: least}
        self._requested = {operation: priorities[operation] for operation in WORK_OPERATIONS}
        self._work = {
            operation: torch.cuda.Stream(device, priority=priority) for operation, priority in self._requested.items()
        }
        self._frames = FrameCopies(
            device, compute=default, to_host=torch.cuda.Stream(device), to_device=torch.cuda.Stream(device)
        )
        self._graph_bound = graph_bound
        self._graphs = CudaGraphs(device, bound=graph_bound) if graphs else None
        self._side_streams: SideStreams = ForkedPieces(device) if graphs else SERIAL
        self._eager: set[str] = set()

    def device_group(self) -> tuple[torch.device, ...]:
        """The stage's one GPU."""
        return (self._device,)

    def alloc(self, descriptor: StateDescriptor) -> Tensor:
        """A tensor on the GPU of the descriptor's shape and dtype, every element at its fill value."""
        return torch.full(descriptor.shape, descriptor.fill, dtype=descriptor.dtype, device=self._device)

    def forward[**P, R](self, variant: Hashable, fn: Callable[P, R], *args: P.args, **kwargs: P.kwargs) -> R:
        """`fn(*args, **kwargs)` without autograd on the stage's GPU. With graphs, a `GraphVariant` replays its
        capture, made from `fn` at its first call, and returns None, and any other variant inside a capture is an eager
        call between two graph parts; otherwise `fn` runs eagerly and its variant is an eager family of the report."""
        with torch.no_grad(), torch.cuda.device(self._device):
            graphs = self._graphs
            if graphs is not None and isinstance(variant, GraphVariant):
                if args or kwargs:
                    raise GraphStepError(variant, "its fn came with arguments, which a replay cannot pass")
                graphs.run(variant, cast(Callable[[], object], fn))
                return cast(R, None)
            self._eager.add(variant.family if isinstance(variant, GraphVariant) else str(variant))
            breaking = None if graphs is None else graphs.breaking()
            if breaking is None:
                return fn(*args, **kwargs)
            if args or kwargs:
                raise GraphStepError(None, "it came with arguments inside a capture, which a replay cannot pass")
            breaking.eager(cast(Callable[[], object], fn))
            return cast(R, None)

    def side_streams(self) -> SideStreams:
        """Side by side on streams of the stage's GPU when this backend captures graphs, and one after another on its
        eager twin (`side_streams`)."""
        return self._side_streams

    def completion(self) -> Completion:
        """An event recorded on the calling thread's current stream, after the work issued there so far; its `wait`
        is the event's `synchronize`."""
        return _Completion(torch.cuda.current_stream(self._device))

    def annotate(self, name: str) -> AbstractContextManager[None]:
        """An NVTX range named `name` on the calling thread, which Nsight Systems shows on that thread's row."""
        return torch.cuda.nvtx.range(name)

    def report(self) -> ExecutionReport:
        """What this backend runs, observed now: its live graphs, the eager families that ran, and each work stream's
        priority as the device reports it beside the end of the device's range it was asked for."""
        return ExecutionReport(
            device=str(self._device),
            graphs_requested=self._graphs is not None,
            graph_bound=self._graph_bound if self._graphs is not None else 0,
            graphs=() if self._graphs is None else self._graphs.bound(),
            eager=tuple(sorted(self._eager)),
            streams=tuple(
                StreamBinding(operation=operation, requested=self._requested[operation], priority=stream.priority)
                for operation, stream in self._work.items()
            ),
        )

    @property
    def zeroed_send_buffers(self) -> bool:
        """False, as `FrameCopies.zeroed_send_buffers` says."""
        return self._frames.zeroed_send_buffers

    def pin(self, link: LinkBuffers) -> AbstractContextManager[None]:
        """Page-lock every buffer of `link` while the context is open (`FrameCopies.pin`)."""
        return self._frames.pin(link)

    @contextmanager
    def priority(self, operation: Operation) -> Generator[None]:
        """Issue the work inside on `operation`'s stream, after the calling thread's current stream's work so far, and
        make that stream wait for it on the way out, both waits on the device."""
        work = self._work[operation]
        current = torch.cuda.current_stream(self._device)
        work.wait_stream(current)
        try:
            with torch.cuda.stream(work):
                yield
        finally:
            current.wait_stream(work)

    def write_rows(self, rows: Tensor, target: memoryview, offset: int) -> None:
        """The rows' bytes into the page-locked `target` from `offset` on, copied by the GPU on the to-host stream."""
        self._frames.write_rows(rows, target, offset)

    def read_rows(self, payload: memoryview, dtype: torch.dtype, shape: tuple[int, ...]) -> Tensor:
        """The rows in the page-locked `payload` on the GPU, one copy by the GPU on the to-device stream."""
        return self._frames.read_rows(payload, dtype, shape)
