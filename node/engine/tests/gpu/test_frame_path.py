"""The frame path on one CUDA device, COPY-1 to COPY-4 and PIN-1 in the gpu lane. The cases copy a frame's hidden
rows between the GPU and the transport's page-locked buffers, write a frame without the send buffer's zero-fill, and
pin a link whose buffers the CUDA runtime refuses to lock.

Every case runs on real links of the memory adapter, whose buffers the CUDA backend page-locks as the engine pins its
links, and on real CUDA streams. A case that has to see a copy still in flight queues a GPU sleep
(`torch.cuda._sleep`, which torch's own stream tests use) on the stream the copy waits for, so the copy is still
pending when the case looks; no part of the engine is replaced. The oracle for a frame's bytes is the test kit's
`build_frame`, which reads the rows' bits through numpy on the host and joins the frame with `encode_frame`.
"""

import json
import threading
import time
import uuid
from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from typing import Final, Literal

import pytest
import torch
from hypothesis import given
from hypothesis import strategies as st

from pluralis.contracts.limits import CLOCK32_MAX
from pluralis.contracts.plan import Operation, Plan, PlanRow
from pluralis.contracts.stamps import StageStamp
from pluralis.engine.backends.cuda import CudaBackend
from pluralis.engine.backends.cuda_frames import FrameCopies, PinningRefusedError, UnpinnedBufferError
from pluralis.engine.frames.codec import FrameCodec
from pluralis.engine.plugins.deepseek_v4.plugin import DeepSeekV4Plugin
from pluralis.engine.ports import LinkBuffers
from pluralis.testing.frames import build_frame
from pluralis.testing.manifests import MODEL_ID
from pluralis.transport import Inbound, Outbound, ReceivedFrame, SendTicket, Transport, TransportError

CUDA: Final = torch.device("cuda", 0)
SPEC = DeepSeekV4Plugin().spec(MODEL_ID)
PATIENCE_S = 10.0
# units: GPU clock cycles torch.cuda._sleep spins for, 0.7 to 2 s at the 1 to 3 GHz an RTX 5090 or RTX PRO 6000 runs at
SLEEP_CYCLES = 2_000_000_000
# units: seconds a case waits before it looks at a copy that must still be pending, a third of the shortest sleep
SETTLE_S = 0.2
# units: positions in one row of a generated frame; three rows of the tiny model's 2 KiB positions stay far inside
# the 2 MiB decode bound
ROW_POSITIONS = 48
# units: bytes of one bf16 element
BF16_BYTES = 2
SESSION_IDS = ("s-1", "s-2", "s-3")
type Priority = Literal["decode", "prefill"]

clock = st.integers(0, CLOCK32_MAX)


def memory_link(*, decode_window: int, prefill_window: int) -> tuple[tuple[Transport, Transport], Outbound, Inbound]:
    """Two memory endpoints with the same windows and the link between them; the endpoints outlive the link."""
    name = uuid.uuid4().hex
    sender = Transport("memory", f"s-{name}", decode_window=decode_window, prefill_window=prefill_window)
    receiver = Transport("memory", f"r-{name}", decode_window=decode_window, prefill_window=prefill_window)
    outbound = sender.open(receiver.address, PATIENCE_S)
    return (sender, receiver), outbound, receiver.accept(PATIENCE_S)


def seeded_rows(positions: int, seed: int) -> torch.Tensor:
    """Hidden rows of the tiny model on the host, [positions, 4, 256] in bf16, every bit pattern drawn from `seed`."""
    count = positions * 4 * 256 * BF16_BYTES
    drawn = torch.randint(0, 256, (count,), dtype=torch.uint8, generator=torch.Generator().manual_seed(seed))
    return drawn.view(torch.bfloat16).reshape(positions, *SPEC.position_shape)


def decode_plan(positions: int) -> Plan:
    """A decode plan of one row of `positions` positions from position 0."""
    row = PlanRow(
        session_id="s-1",
        session_epoch=1,
        start_position=0,
        position_count=positions,
        tap_count=positions,
        token_ids=tuple(range(positions)),
    )
    return Plan(
        ring_epoch=1, fencing_token=1, plan_id=1, operation=Operation.DECODE, rows=(row,), released_sessions=()
    )


def bits(rows: torch.Tensor) -> bytes:
    """The bytes of `rows`, wherever they are, in row-major order."""
    return rows.contiguous().view(torch.uint8).cpu().numpy().tobytes()


def submit(outbound: Outbound, priority: Priority, data: bytes) -> SendTicket:
    """Fill a send buffer of `priority` with `data` through a view, release the view and send it."""
    buffer = outbound.acquire_buffer(priority, len(data), PATIENCE_S)
    with memoryview(buffer) as view:
        view[:] = data
    return outbound.send(buffer)


def locked(outbound: Outbound, priority: Priority) -> bool:
    """Whether the CUDA runtime reports the link's next free send buffer of `priority` page-locked."""
    buffer = outbound.acquire_buffer(priority, 1, PATIENCE_S)
    with memoryview(buffer) as view:
        return torch.frombuffer(view, dtype=torch.uint8).is_pinned()


def received_locked(frame: ReceivedFrame) -> bool:
    """Whether the CUDA runtime reports a received frame's buffer page-locked."""
    return torch.frombuffer(frame, dtype=torch.uint8).is_pinned()


def pin_and_unpin(backend: CudaBackend, link: LinkBuffers) -> None:
    """Pin `link` and unpin it at once."""
    with backend.pin(link):
        pass


class Regions:
    """A link side of chosen buffer regions, for a case that locks some of a link's buffers as another owner would."""

    def __init__(self, regions: Sequence[tuple[int, int]]) -> None:
        self._regions = list(regions)

    def buffer_regions(self) -> list[tuple[int, int]]:
        """The chosen regions."""
        return self._regions


@pytest.fixture(scope="module")
def backend() -> CudaBackend:
    """The CUDA backend on the first GPU, with its copy streams."""
    return CudaBackend(CUDA, graphs=False, graph_bound=0)


@pytest.fixture(scope="module")
def pinned_link(backend: CudaBackend) -> Iterator[tuple[Outbound, Inbound]]:
    """A memory link of 2 decode buffers and 1 prefill buffer a side, both sides pinned by the backend as the engine
    pins its links, after one frame has crossed it, so a case's first frame pays no first use of a stream."""
    endpoints, outbound, inbound = memory_link(decode_window=2, prefill_window=1)
    codec = FrameCodec(SPEC, head=False, copies=backend)
    rows = seeded_rows(1, seed=0).to(CUDA)
    with backend.pin(outbound), backend.pin(inbound):
        payload = codec.encode_rows(rows, None, decode_plan(1))
        head = codec.head(decode_plan(1), payload, ())
        buffer = outbound.acquire_buffer("decode", head.length, PATIENCE_S)
        with memoryview(buffer) as view:
            codec.write(view, head, payload)
        outbound.send(buffer).wait(PATIENCE_S)
        codec.decode(inbound.receive(PATIENCE_S), 0).take_rows()
        yield outbound, inbound
    del endpoints


@pytest.fixture(scope="module")
def single_buffer_link(backend: CudaBackend) -> Iterator[tuple[Outbound, Inbound]]:
    """A memory link of one buffer a priority a side, so each acquire lends the buffer the one before used, both sides
    pinned by the backend, after one frame has crossed it."""
    endpoints, outbound, inbound = memory_link(decode_window=1, prefill_window=1)
    with backend.pin(outbound), backend.pin(inbound):
        submit(outbound, "decode", build_frame(decode_plan(1), seeded_rows(1, seed=0), ())).wait(PATIENCE_S)
        FrameCodec(SPEC, head=False, copies=backend).decode(inbound.receive(PATIENCE_S), 0).take_rows()
        yield outbound, inbound
    del endpoints


def written_over(
    link: tuple[Outbound, Inbound],
    codec: FrameCodec,
    frame: tuple[Plan, torch.Tensor | None, tuple[StageStamp, ...]],
    fill: int,
) -> bytes:
    """The bytes a receiver gets of `frame` written by the GPU path into a send buffer that is not zeroed and that the
    buffer's last user left all `fill`."""
    outbound, inbound = link
    plan, rows, stamps = frame
    payload = codec.encode_rows(None if rows is None else rows.to(CUDA), None, plan)
    head = codec.head(plan, payload, stamps)
    priority: Priority = "decode" if plan.operation is Operation.DECODE else "prefill"
    left = outbound.acquire_buffer(priority, head.length, PATIENCE_S)
    with memoryview(left) as view:
        view[:] = bytes([fill]) * head.length
    del left
    buffer = outbound.acquire_buffer(priority, head.length, PATIENCE_S, zeroed=False)
    with memoryview(buffer) as view:
        codec.write(view, head, payload)
    outbound.send(buffer).wait(PATIENCE_S)
    return bytes(inbound.receive(PATIENCE_S))


@st.composite
def frames(draw: st.DrawFn) -> tuple[Plan, torch.Tensor, tuple[StageStamp, ...]]:
    """What the egress hands the codec on a body stage. The plan has one to three rows inside the tiny model's
    context, the hidden rows hold one row per position in arbitrary bf16 bit patterns, NaN and infinity included,
    and zero to three stamps go with them."""
    rows = []
    for session_id in SESSION_IDS[: draw(st.integers(1, len(SESSION_IDS)))]:
        count = draw(st.integers(1, ROW_POSITIONS))
        first, step = draw(st.integers(0, SPEC.vocab_size - 1)), draw(st.integers(1, SPEC.vocab_size - 1))
        rows.append(
            PlanRow(
                session_id=session_id,
                session_epoch=draw(st.integers(1, 2**40)),
                start_position=draw(st.integers(0, SPEC.max_positions - count)),
                position_count=count,
                tap_count=count,
                token_ids=tuple((first + step * index) % SPEC.vocab_size for index in range(count)),
            )
        )
    plan = Plan(
        ring_epoch=draw(st.integers(1, 2**40)),
        fencing_token=draw(st.integers(1, 2**40)),
        plan_id=draw(st.integers(1, 2**40)),
        operation=draw(st.sampled_from(list(Operation))),
        rows=tuple(rows),
        released_sessions=(),
    )
    stamp = st.builds(StageStamp, arrival_us=clock, started_us=clock, departure_us=clock)
    stamps = tuple(draw(st.lists(stamp, max_size=3)))
    positions = sum(row.position_count for row in rows)
    return plan, seeded_rows(positions, draw(st.integers(0, 2**63 - 1))), stamps


@pytest.mark.assertion("COPY-1")
@given(frame=frames())
def test_rows_on_the_gpu_cross_a_link_in_the_bytes_the_host_path_writes(backend, pinned_link, frame):
    """Rows on the GPU that the CUDA backend copies into a page-locked send buffer reach the receiver as exactly the
    bytes the host path writes for the same plan, rows and stamps, and the receiver's copy puts the same bits back on
    its GPU. A copy from the wrong offset, of the wrong length or in another byte order puts a frame on the wire that
    the next stage refuses or reads as other rows, and a copy through a buffer that is not page-locked is refused."""
    plan, rows, stamps = frame
    outbound, inbound = pinned_link
    codec = FrameCodec(SPEC, head=False, copies=backend)
    payload = codec.encode_rows(rows.to(CUDA), None, plan)
    head = codec.head(plan, payload, stamps)
    priority: Priority = "decode" if plan.operation is Operation.DECODE else "prefill"
    buffer = outbound.acquire_buffer(priority, head.length, PATIENCE_S)
    with memoryview(buffer) as view:
        codec.write(view, head, payload)
    outbound.send(buffer).wait(PATIENCE_S)
    received = inbound.receive(PATIENCE_S)
    wire = bytes(received)
    back = codec.decode(received, 0).take_rows().hidden
    del received
    assert back is not None
    assert (wire, bits(back), back.device) == (build_frame(plan, rows, stamps), bits(rows), CUDA)


@pytest.mark.assertion("COPY-1")
def test_a_copy_through_a_buffer_no_pin_holds_is_refused_by_name(backend):
    """On a link the backend never pinned, writing a frame's rows from the GPU into a send buffer and taking a received
    frame's rows onto the GPU each raise UnpinnedBufferError before any copy starts. Either copy would otherwise run
    through the driver's pageable staging, slower and unseen, where the engine claims the page-locked path."""
    endpoints, outbound, inbound = memory_link(decode_window=1, prefill_window=1)
    codec = FrameCodec(SPEC, head=False, copies=backend)
    plan, rows = decode_plan(1), seeded_rows(1, seed=4)
    payload = codec.encode_rows(rows.to(CUDA), None, plan)
    head = codec.head(plan, payload, ())
    buffer = outbound.acquire_buffer("decode", head.length, PATIENCE_S)
    with memoryview(buffer) as view, pytest.raises(UnpinnedBufferError, match="not page-locked"):
        codec.write(view, head, payload)
    del buffer
    submit(outbound, "decode", build_frame(plan, rows, ())).wait(PATIENCE_S)
    work = codec.decode(inbound.receive(PATIENCE_S), 0)
    with pytest.raises(UnpinnedBufferError, match="not page-locked"):
        work.take_rows()
    del endpoints


@pytest.mark.assertion("COPY-3")
@given(frame=frames(), with_rows=st.booleans())
def test_a_frame_written_without_the_zero_fill_still_has_every_byte_written(
    backend, single_buffer_link, frame, with_rows
):
    """The GPU path writes a frame into a send buffer that is not zeroed first, so the frame's head and the copy of its
    rows from the GPU have to write every byte. In a buffer its last user left all 0x00, and in one it left all 0xFF,
    a frame with rows and one without arrive with exactly the bytes build_frame gives. A byte the head or the copy
    left unwritten would carry the earlier byte, which one of the two fills shows."""
    plan, rows, stamps = frame
    hidden = rows if with_rows else None
    codec = FrameCodec(SPEC, head=False, copies=backend)
    expected = build_frame(plan, hidden, stamps)
    written = (
        written_over(single_buffer_link, codec, (plan, hidden, stamps), 0x00),
        written_over(single_buffer_link, codec, (plan, hidden, stamps), 0xFF),
    )
    assert written == (expected, expected)


@pytest.mark.assertion("COPY-2")
def test_a_send_buffer_cannot_leave_while_its_rows_are_copied_from_the_gpu(backend, pinned_link):
    """Rows that a kernel queued behind a GPU sleep is still computing are written into a send buffer by a writer that
    holds the buffer's view, as the egress does. A fifth of a second later the write is still waiting and a send of the
    buffer is refused, and the frame the peer receives once the write returns has the rows' bytes. A copy that returned
    before its event would let the egress send the buffer while the GPU still wrote it, so the peer would get the bytes
    the buffer held before."""
    outbound, inbound = pinned_link
    codec = FrameCodec(SPEC, head=False, copies=backend)
    plan, rows = decode_plan(6), seeded_rows(6, seed=6)
    head = codec.head(plan, codec.encode_rows(rows, None, plan), ())
    staged = rows.to(CUDA)
    torch.cuda.synchronize()
    buffer = outbound.acquire_buffer("decode", head.length, PATIENCE_S)
    holding = threading.Event()

    def write(hidden: torch.Tensor) -> None:
        with memoryview(buffer) as view:
            holding.set()
            codec.write(view, head, codec.encode_rows(hidden, None, plan))

    torch.cuda._sleep(SLEEP_CYCLES)
    computed = staged.clone()
    with ThreadPoolExecutor(max_workers=1) as executor:
        writing = executor.submit(write, computed)
        holding.wait(PATIENCE_S)
        time.sleep(SETTLE_S)
        waiting = not writing.done()
        with pytest.raises(TransportError, match="views of it are held"):
            outbound.send(buffer)
        writing.result(PATIENCE_S)
    outbound.send(buffer).wait(PATIENCE_S)
    assert (waiting, bytes(inbound.receive(PATIENCE_S))) == (True, build_frame(plan, rows, ()))


@pytest.mark.assertion("COPY-4")
def test_a_received_frame_stays_out_of_the_pool_while_its_rows_are_copied_to_the_gpu():
    """With a window of one decode frame and the copy to the GPU queued behind a GPU sleep, a worker taking a received
    frame's rows is still waiting a fifth of a second later, the frame's buffer is still out of the pool and the
    sender's next frame still waits for its credit. Once the worker has the rows they are the first frame's, bit for
    bit, and the next frame arrives. A copy that let the frame go before its event would let the next frame land in
    the buffer the GPU was about to read."""
    slow = torch.cuda.Stream(CUDA)
    copies = FrameCopies(
        CUDA, compute=torch.cuda.default_stream(CUDA), to_host=torch.cuda.Stream(CUDA), to_device=slow
    )
    endpoints, outbound, inbound = memory_link(decode_window=1, prefill_window=1)
    codec = FrameCodec(SPEC, head=False, copies=copies)
    plan, first, second = decode_plan(6), seeded_rows(6, seed=1), seeded_rows(6, seed=2)
    with copies.pin(outbound), copies.pin(inbound):
        submit(outbound, "decode", build_frame(plan, first, ())).wait(PATIENCE_S)
        work = codec.decode(inbound.receive(PATIENCE_S), 0)
        following = submit(outbound, "decode", build_frame(plan, second, ()))
        with torch.cuda.stream(slow):
            torch.cuda._sleep(SLEEP_CYCLES)
        with ThreadPoolExecutor(max_workers=1) as executor:
            taking = executor.submit(work.take_rows)
            del work
            time.sleep(SETTLE_S)
            meanwhile = (taking.done(), inbound.buffers_out("decode"), outbound.credit("decode")[2])
            rows = taking.result(PATIENCE_S).hidden
        following.wait(PATIENCE_S)
        arrived = bytes(inbound.receive(PATIENCE_S))
    del endpoints
    assert rows is not None
    assert (meanwhile, bits(rows), arrived) == ((False, 1, 1), bits(first), build_frame(plan, second, ()))


@pytest.mark.assertion("PIN-1")
def test_a_link_is_page_locked_while_its_pin_is_open_and_unlocked_after(backend, record_testsuite_property):
    """Both sides of a link at the production windows, 16 decode and 2 prefill buffers a side, are page-locked while
    their pins are open, a send buffer of each priority and a received frame's buffer among them, and none is once the
    pins close. A pin that unlocked nothing would hold 64 MiB per link side locked for good, and one that locked
    nothing would leave every copy pageable. The time to lock both sides goes into the JUnit record as
    `pin-1[production-link]`."""
    endpoints, outbound, inbound = memory_link(decode_window=16, prefill_window=2)
    frame = build_frame(decode_plan(1), seeded_rows(1, seed=3), ())
    with ExitStack() as pins:
        started = time.perf_counter()
        pins.enter_context(backend.pin(outbound))
        pins.enter_context(backend.pin(inbound))
        lock_s = time.perf_counter() - started
        submit(outbound, "decode", frame).wait(PATIENCE_S)
        received = inbound.receive(PATIENCE_S)
        during = (locked(outbound, "decode"), locked(outbound, "prefill"), received_locked(received))
        del received
    submit(outbound, "decode", frame).wait(PATIENCE_S)
    received = inbound.receive(PATIENCE_S)
    after = (locked(outbound, "decode"), locked(outbound, "prefill"), received_locked(received))
    del received, endpoints
    pinned = sum(length for regions in (outbound.buffer_regions(), inbound.buffer_regions()) for _, length in regions)
    record_testsuite_property(
        "pin-1[production-link]", json.dumps({"pinned_bytes": pinned, "lock_ms": round(lock_s * 1e3, 3)})
    )
    assert (during, after) == ((True, True, True), (False, False, False))


@pytest.mark.assertion("PIN-1")
def test_a_link_the_runtime_refuses_to_lock_is_refused_by_name_and_left_unlocked(backend):
    """With a link's prefill buffer, its last region, already locked by another owner, pinning the link locks its
    decode buffer, then raises PinningRefusedError naming the prefill buffer, unlocks the decode buffer and leaves the
    prefill buffer locked for its owner. A stage that carried on would copy through pageable memory unseen, and one
    that left a buffer locked would hold that memory locked for good."""
    endpoints, outbound, _inbound = memory_link(decode_window=1, prefill_window=1)
    _decode, (prefill_at, prefill_length) = outbound.buffer_regions()
    refused = f"cudaHostRegister refused the {prefill_length}-byte buffer at {prefill_at:#x}"
    with backend.pin(Regions([(prefill_at, prefill_length)])):
        # why: a refused registration leaves the CUDA runtime's last error set in the thread that asked, and the next
        # kernel launch on that thread would report it, so the refusal happens on a thread of its own
        with ThreadPoolExecutor(max_workers=1) as executor:
            attempt = executor.submit(pin_and_unpin, backend, outbound)
            with pytest.raises(PinningRefusedError, match=refused):
                attempt.result(PATIENCE_S)
        left = (locked(outbound, "decode"), locked(outbound, "prefill"))
    del endpoints
    assert left == (False, True)
