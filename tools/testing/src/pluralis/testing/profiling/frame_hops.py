"""The frame path's hops on one GPU, for the gpu lane's profile. A hop takes a frame's hidden rows from the GPU through
a link and onto the GPU again. On memory links it runs by the copies step 4.7 brought (page-locked transport buffers,
copy streams, no zero-fill) and by the copies before it (a pageable copy into a zeroed send buffer, and a bytearray
then a pageable copy out of the receive buffer). On a link of the Iroh adapter over the loopback it runs by step 4.7's
copies, and there the egress owner's write hands each frame to noq, which copies it into a send buffer of its own
(decision 1A). Every hop runs at V4 Flash's position, four hyper-connection streams of 4,096 bf16 values, and at the
two frame sizes the phase-4 plan names, a 6-position verify frame and a 256-position prefill chunk.

`run_hops` runs each hop in an NVTX range, `hop-<path>-<positions>:<i>`, and inside it the hop's send, from the
bridge's `send` to its ticket's end, in the range `send-<path>-<positions>:<i>`. On the Iroh link the ticket ends once
noq has taken every byte of the frame into its send buffer, so that range holds noq's copy of the frame and the
hand-off to the egress owner around it, and for a frame longer than the stream's 8 MiB window, the 256-position chunk
among them, also the wait for the receiver to widen the window. `rowless_sends` sends a frame without rows over the
same link, each send in the range `send-quic-rowless:<i>`, as a small-payload send baseline, since noq still copies its
few hundred bytes. The summary groups the ranges into one row per path, size and range with its wall time, host
synchronisations and copies. `measure` gives what the summary cannot see: the median times by the host's clock of each
hop's write into the send buffer, its send, its take onto the GPU and the whole hop, inside the capture and outside it,
and of the send without rows outside it; the cost of the page-lock check every pinned copy makes first; the time to
page-lock both sides of a link at the production windows and whether the copies' host tensors were page-locked; the
transport's four calls per frame on the memory adapter, with the worker thread idle and with it launching kernels; and
the zero-fill an acquire skips.

Precedent: the sequence workload beside it, and the frame-cost method of the phase-3 build (the median of many frames
over a memory link, the old and the new path interleaved in one process). Left out: TCP links, whose writes reach the
kernel's socket buffer with no copy of the transport's own.
"""

import importlib
import statistics
import threading
import time
from collections.abc import Callable, Generator
from contextlib import AbstractContextManager, ExitStack, contextmanager, nullcontext
from dataclasses import dataclass
from types import ModuleType
from typing import Final, Literal

import torch
from torch import Tensor

from pluralis.contracts.frame import FrameHeader, encode_frame
from pluralis.contracts.plan import Operation, Plan, PlanRow
from pluralis.engine.backends.cuda import CudaBackend
from pluralis.engine.frames.codec import FrameCodec
from pluralis.engine.plugins.deepseek_v4.config import FLASH_0731_ID
from pluralis.engine.plugins.registry import model_plugin
from pluralis.engine.ports import ArchitectureSpec, RowCopies
from pluralis.transport import Inbound, Outbound, SendTicket, Transport

CUDA: Final = torch.device("cuda", 0)
# why: V4 Flash's frame position, four hyper-connection streams of width 4,096 in bf16, 32 KiB, and its vocabulary and
# served context, which the codec holds a frame's plan to; the tiny configurations have no position this large
FLASH: Final = model_plugin(FLASH_0731_ID).spec(FLASH_0731_ID)
# why: the phase-4 plan's two frames for step 4.7, a K = 5 verify frame and a 256-position prefill chunk
POSITIONS: Final = {6: Operation.DECODE, 256: Operation.PREFILL}
# units: hops per path and size, and calls per timed transport call, after as many unmarked to warm up
HOPS: Final = 20
CALLS: Final = 200
# units: kernels the contending worker launches between two synchronisations, about one layer of the tiny model's
LAUNCHES: Final = 100
PATIENCE_S: Final = 30.0
# units: buffers a side at the production windows, 16 decode and 2 prefill frames
PRODUCTION_WINDOWS: Final = (16, 2)
LOOPBACK: Final = "127.0.0.1:0"
type Priority = Literal["decode", "prefill"]
type Link = tuple[Outbound, Inbound]


def _nvtx() -> ModuleType:
    """torch's NVTX bindings, which name the ranges Nsight Systems reads."""
    return importlib.import_module("torch.cuda.nvtx")


def _range(name: str | None) -> AbstractContextManager[object]:
    """The NVTX range `name` around a block, or no range when no name is given."""
    return nullcontext() if name is None else _nvtx().range(name)


class PageableCopies:
    """The row copies before step 4.7, as the codec and the stage made them. The rows go into a zeroed send buffer by
    one synchronous copy from the GPU through the driver's staging, and the payload goes into a bytearray, then onto
    the GPU through the driver's staging."""

    @property
    def zeroed_send_buffers(self) -> bool:
        """True, as every send buffer was zeroed before step 4.7."""
        return True

    def write_rows(self, rows: Tensor, target: memoryview, offset: int) -> None:
        """The rows into `target` through a tensor over the send buffer, copied from the GPU before this returns."""
        payload = torch.frombuffer(target, dtype=torch.uint8, offset=offset, count=rows.nbytes)
        payload.copy_(rows.contiguous().view(torch.uint8).reshape(-1))

    def read_rows(self, payload: memoryview, dtype: torch.dtype, shape: tuple[int, ...]) -> Tensor:
        """The rows copied into a bytearray, then onto the GPU."""
        return torch.frombuffer(bytearray(payload), dtype=dtype).reshape(shape).to(CUDA)


@dataclass(frozen=True, slots=True, kw_only=True)
class Hop:
    """One path at one frame size, with its name, the link it crosses, the codec over its copies, the plan and rows."""

    name: str
    link: Link
    codec: FrameCodec
    plan: Plan
    rows: Tensor


def memory_link(name: str, *, decode_window: int, prefill_window: int) -> tuple[tuple[Transport, Transport], Link]:
    """Two memory endpoints with the same windows and the link between them; the endpoints outlive the link."""
    sender = Transport("memory", f"{name}-s", decode_window=decode_window, prefill_window=prefill_window)
    receiver = Transport("memory", f"{name}-r", decode_window=decode_window, prefill_window=prefill_window)
    outbound = sender.open(receiver.address, PATIENCE_S)
    return (sender, receiver), (outbound, receiver.accept(PATIENCE_S))


def quic_link(*, decode_window: int, prefill_window: int) -> tuple[tuple[Transport, Transport], Link]:
    """Two endpoints of the Iroh adapter on the loopback with the same windows and the link between them, over which
    noq copies each frame into its own send buffer; the endpoints outlive the link."""
    sender = Transport("quic", LOOPBACK, decode_window=decode_window, prefill_window=prefill_window)
    receiver = Transport("quic", LOOPBACK, decode_window=decode_window, prefill_window=prefill_window)
    outbound = sender.open(receiver.address, PATIENCE_S)
    return (sender, receiver), (outbound, receiver.accept(PATIENCE_S))


def frame_plan(positions: int) -> Plan:
    """A plan of one row of `positions` positions, a decode row for the verify frame and a prefill chunk otherwise."""
    row = PlanRow(
        session_id="s-1",
        session_epoch=1,
        start_position=0,
        position_count=positions,
        tap_count=positions,
        token_ids=tuple(range(positions)),
    )
    return Plan(
        ring_epoch=1, fencing_token=1, plan_id=1, operation=POSITIONS[positions], rows=(row,), released_sessions=()
    )


def priority_of(plan: Plan) -> Priority:
    """The stream a plan's frame takes."""
    return "decode" if plan.operation is Operation.DECODE else "prefill"


def hop(case: Hop, send_range: str | None) -> tuple[tuple[float, float, float, float], Tensor | None]:
    """One frame from the GPU to the GPU, acquired, written, sent and waited for, received, decoded and its rows
    taken, as the egress, the ingress and the worker do, until the rows are on the GPU. The send, from the bridge's
    `send` to its ticket's end, runs in the NVTX range `send_range` when one is named. Returns the seconds of the write
    into the send buffer, of the send, of the take onto the GPU and of the whole hop, and the rows taken, None only
    for a frame that arrived without them."""
    outbound, inbound = case.link
    started = time.perf_counter()
    payload = case.codec.encode_rows(case.rows, None, case.plan)
    head = case.codec.head(case.plan, payload, ())
    buffer = outbound.acquire_buffer(
        priority_of(case.plan), head.length, PATIENCE_S, zeroed=case.codec.zeroed_send_buffers
    )
    with memoryview(buffer) as view:
        writing = time.perf_counter()
        case.codec.write(view, head, payload)
        written = time.perf_counter()
    with _range(send_range):
        sending = time.perf_counter()
        outbound.send(buffer).wait(PATIENCE_S)
        sent = time.perf_counter()
    work = case.codec.decode(inbound.receive(PATIENCE_S), 0)
    taking = time.perf_counter()
    rows = work.take_rows().hidden
    torch.cuda.synchronize()
    taken = time.perf_counter()
    return (written - writing, sent - sending, taken - taking, taken - started), rows


@contextmanager
def hops(backend: CudaBackend) -> Generator[list[Hop]]:
    """The six hops at each size, before and after on memory links and after on a QUIC link, with the after path's
    links pinned by `backend` while the context is open."""
    with ExitStack() as held:
        before_ends, before = memory_link("before", decode_window=2, prefill_window=1)
        after_ends, after = memory_link("after", decode_window=2, prefill_window=1)
        quic_ends, quic = quic_link(decode_window=2, prefill_window=1)
        for side in (*after, *quic):
            held.enter_context(backend.pin(side))
        copies: dict[str, tuple[Link, RowCopies]] = {
            "before": (before, PageableCopies()),
            "after": (after, backend),
            "quic": (quic, backend),
        }
        generator = torch.Generator().manual_seed(47)
        yield [
            Hop(
                name=f"{path}-{positions}",
                link=link,
                codec=FrameCodec(FLASH, head=False, copies=row_copies),
                plan=frame_plan(positions),
                rows=torch.randn(positions, *FLASH.position_shape, generator=generator).to(torch.bfloat16).to(CUDA),
            )
            for positions in POSITIONS
            for path, (link, row_copies) in copies.items()
        ]
        del before_ends, after_ends, quic_ends


def run_hops(cases: list[Hop], *, marked: bool) -> dict[str, dict[str, float]]:
    """Each case's hops, the cases interleaved. When `marked`, each hop runs in its NVTX range `hop-<case>:<i>` and its
    send in the range `send-<case>:<i>` inside it. Returns each case's median times by the host's clock, in us, of the
    write, the send, the take and the whole hop."""
    times: dict[str, list[tuple[float, float, float, float]]] = {case.name: [] for case in cases}
    for index in range(HOPS):
        for case in cases:
            with _range(f"hop-{case.name}:{index}" if marked else None):
                times[case.name].append(hop(case, f"send-{case.name}:{index}" if marked else None)[0])
    parts = ("write", "send", "take", "hop")
    return {
        name: {part: _median_us([sample[at] for sample in samples]) for at, part in enumerate(parts)}
        for name, samples in times.items()
    }


def rowless_frame() -> bytes:
    """The verify frame's plan with no rows, as a frame into the head carries it, a few hundred bytes."""
    return encode_frame(FrameHeader(plan=frame_plan(6), tensors=(), stage_stamps=()), b"")


def rowless_sends(cases: list[Hop], *, marked: bool) -> float:
    """A frame without rows sent HOPS times over the QUIC hops' link, each send in the NVTX range
    `send-quic-rowless:<i>` when `marked`, and the send's median time by the host's clock in us. noq copies a write of
    at most 1,452 bytes into the segment it is filling and a longer one into a `Bytes` of its own
    (`SendBufferData::append`), so this send is a small-payload send baseline that still copies its few hundred
    bytes."""
    outbound, inbound = next(case.link for case in cases if case.name.startswith("quic"))
    data = rowless_frame()
    samples: list[float] = []
    for index in range(HOPS):
        buffer = outbound.acquire_buffer("decode", len(data), PATIENCE_S)
        with memoryview(buffer) as view:
            view[:] = data
        with _range(f"send-quic-rowless:{index}" if marked else None):
            started = time.perf_counter()
            outbound.send(buffer).wait(PATIENCE_S)
            samples.append(time.perf_counter() - started)
        frame = inbound.receive(PATIENCE_S)
        del frame
    return _median_us(samples)


def pinned_check_us(link: Link) -> float:
    """The median time of the check every pinned copy makes first, `is_pinned` on a tensor over a send buffer."""
    outbound = link[0]
    samples: list[float] = []
    buffer = outbound.acquire_buffer("decode", 1, PATIENCE_S)
    with memoryview(buffer) as view:
        bytes_view = torch.frombuffer(view, dtype=torch.uint8)
        for _ in range(2 * CALLS):
            started = time.perf_counter()
            bytes_view.is_pinned()
            samples.append(time.perf_counter() - started)
        del bytes_view
    return _median_us(samples[CALLS:])


def lock(backend: CudaBackend) -> dict[str, object]:
    """Both sides of a link at the production windows, page-locked by `backend`. Returns the bytes and the time, and
    whether a send buffer's and a received frame's host tensors report page-locked while the pins are open."""
    decode, prefill = PRODUCTION_WINDOWS
    ends, (outbound, inbound) = memory_link("lock", decode_window=decode, prefill_window=prefill)
    data = _frame(FLASH, 6)
    with ExitStack() as pins:
        started = time.perf_counter()
        pins.enter_context(backend.pin(outbound))
        pins.enter_context(backend.pin(inbound))
        lock_ms = (time.perf_counter() - started) * 1e3
        buffer = outbound.acquire_buffer("decode", len(data), PATIENCE_S)
        with memoryview(buffer) as view:
            send_pinned = torch.frombuffer(view, dtype=torch.uint8).is_pinned()
        del buffer
        _submit(outbound, data).wait(PATIENCE_S)
        received = inbound.receive(PATIENCE_S)
        received_pinned = torch.frombuffer(received, dtype=torch.uint8).is_pinned()
        del received
    regions = [*outbound.buffer_regions(), *inbound.buffer_regions()]
    del ends
    return {
        "pinned_bytes": sum(length for _, length in regions),
        "lock_ms": round(lock_ms, 2),
        "send_view_pinned": send_pinned,
        "received_view_pinned": received_pinned,
    }


def bridge_calls(link: Link, data: bytes) -> dict[str, dict[str, float]]:
    """The transport's four calls for one frame of `data` on a memory link, each call's median and 99th percentile in
    us, since a thread that waits for the GIL shows in the tail first."""
    outbound, inbound = link
    samples: dict[str, list[float]] = {"acquire_buffer": [], "send": [], "wait": [], "receive": []}
    for _ in range(2 * CALLS):
        started = time.perf_counter()
        buffer = outbound.acquire_buffer("decode", len(data), PATIENCE_S)
        acquired = time.perf_counter()
        with memoryview(buffer) as view:
            view[:] = data
        sending = time.perf_counter()
        ticket = outbound.send(buffer)
        sent = time.perf_counter()
        ticket.wait(PATIENCE_S)
        waited = time.perf_counter()
        frame = inbound.receive(PATIENCE_S)
        received = time.perf_counter()
        del frame
        for call, seconds in (
            ("acquire_buffer", acquired - started),
            ("send", sent - sending),
            ("wait", waited - sent),
            ("receive", received - waited),
        ):
            samples[call].append(seconds)
    return {
        call: {"median": _median_us(values[CALLS:]), "p99": _p99_us(values[CALLS:])}
        for call, values in samples.items()
    }


def contended[T](measure: Callable[[], T]) -> T:
    """`measure` while another thread launches kernels as the worker does, `LAUNCHES` at a time between
    synchronisations, which give up the GIL while they wait. The thread is stopped and joined however `measure`
    ends, so a measurement that raises ends its process with its own error."""
    stop = threading.Event()

    def launch() -> None:
        counter = torch.zeros(1_024, device=CUDA)
        while not stop.is_set():
            for _ in range(LAUNCHES):
                counter.add_(1.0)
            torch.cuda.synchronize()

    worker = threading.Thread(target=launch, name="contending-worker")
    worker.start()
    try:
        return measure()
    finally:
        stop.set()
        worker.join()


def acquire_us(outbound: Outbound, priority: Priority, length: int, *, zeroed: bool) -> float:
    """The median time of one acquire of a `length`-byte send buffer, zeroed or not, from a warm pool."""
    samples: list[float] = []
    for _ in range(2 * CALLS):
        started = time.perf_counter()
        buffer = outbound.acquire_buffer(priority, length, PATIENCE_S, zeroed=zeroed)
        samples.append(time.perf_counter() - started)
        del buffer
    return _median_us(samples[CALLS:])


def measure(backend: CudaBackend, cases: list[Hop], captured_us: dict[str, dict[str, float]]) -> dict[str, object]:
    """The frame path's figures that the profile's summary cannot show, which are the hops' host-clock medians inside
    the capture (`captured_us`) and again outside it, and the rest of the module's figures."""
    lengths = {positions: len(_frame(FLASH, positions)) for positions in POSITIONS}
    ends, link = memory_link("calls", decode_window=2, prefill_window=1)
    small = _frame(FLASH, 6)
    calls = {
        "idle": bridge_calls(link, small),
        "worker_launching": contended(lambda: bridge_calls(link, small)),
    }
    outbound = link[0]
    fill = {
        f"{positions}": {
            "zeroed_us": acquire_us(outbound, priority_of(frame_plan(positions)), length, zeroed=True),
            "unzeroed_us": acquire_us(outbound, priority_of(frame_plan(positions)), length, zeroed=False),
        }
        for positions, length in lengths.items()
    }
    del ends
    return {
        "frame_bytes": {**lengths, "rowless": len(rowless_frame())},
        "hop_median_us_captured": captured_us,
        "hop_median_us": run_hops(cases, marked=False),
        "quic_send_rowless_median_us": rowless_sends(cases, marked=False),
        "is_pinned_median_us": pinned_check_us(next(case.link for case in cases if case.name.startswith("after"))),
        "lock": lock(backend),
        "bridge_call_median_us": calls,
        "acquire_median_us": fill,
    }


def _submit(outbound: Outbound, data: bytes) -> SendTicket:
    """Send `data` as one decode frame and return its ticket."""
    buffer = outbound.acquire_buffer("decode", len(data), PATIENCE_S)
    with memoryview(buffer) as view:
        view[:] = data
    return outbound.send(buffer)


def _frame(spec: ArchitectureSpec, positions: int) -> bytes:
    """A whole frame of `positions` rows of `spec`'s position, all zero, written by the codec on the host."""
    rows = torch.zeros(positions, *spec.position_shape, dtype=torch.bfloat16)
    codec = FrameCodec(spec, head=False, copies=PageableCopies())
    plan = frame_plan(positions)
    payload = codec.encode_rows(rows, None, plan)
    head = codec.head(plan, payload, ())
    target = bytearray(head.length)
    with memoryview(target) as view:
        codec.write(view, head, payload)
    return bytes(target)


def _p99_us(samples: list[float]) -> float:
    """The 99th percentile of `samples`, seconds, in microseconds to a tenth."""
    return round(statistics.quantiles(samples, n=100, method="inclusive")[98] * 1e6, 1)


def _median_us(samples: list[float]) -> float:
    """The median of `samples`, seconds, in microseconds to a tenth."""
    return round(statistics.median(samples) * 1e6, 1)
