"""The stage's link threads in this process, on real memory links (QUEUE-1, DEADLINE-1), a QUIC one (CLOSE-1) and TLS
ones (PEER-4), and the TLS links' user timeout against the engine's bounds (DEADLINE-2).

Each case runs the engine's own thread bodies from `pluralis.engine.frames.links` against a link of the transport's
memory adapter, the same bridge the stage process uses with its other adapters, and plays the neighbour from the test;
the QUIC case's neighbour is a peer process the test kills, and the TLS case's are endpoints on localhost.
No worker runs, so what the ingress queues stays queued. The deadline cases run on the fake clock, the one double the
test rules allow, so a bound of 30 s or 330 s expires when the test advances the clock past it, with no real wait.
"""

import json
import socket
import subprocess
import sys
import threading
import time
import uuid
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime

import pytest

from pluralis.contracts.plan import Operation, Plan, PlanRow, SessionRef
from pluralis.engine.backends.cpu import CpuBackend
from pluralis.engine.backends.system_clock import SystemClock
from pluralis.engine.config import LINK_OPEN_TIMEOUT_S, OUTBOX_FRAMES, RESULT_DEADLINE_S, SEND_WAIT_S
from pluralis.engine.frames.codec import FrameCodec, Work
from pluralis.engine.frames.links import (
    Egress,
    Ingress,
    Outbox,
    Outgoing,
    PredecessorMissingError,
    RefusalReport,
    SendStalledError,
    accept_predecessor,
)
from pluralis.engine.plugins.deepseek_v4.plugin import DeepSeekV4Plugin
from pluralis.engine.stage.run_queue import RunQueue
from pluralis.telemetry.catalog import EventName
from pluralis.telemetry.sink import EVENTS_FILE, open_sink
from pluralis.testing.clock import FakeClock
from pluralis.testing.frames import POLL_S, build_frame, closed_within
from pluralis.testing.manifests import MODEL_ID
from pluralis.testing.stage_process import LOCALHOST, record_lines
from pluralis.transport import TLS_USER_TIMEOUT_S, Inbound, Outbound, SendTicket, Transport

PATIENCE_S = 10.0
# why: a close on the memory adapter ends at once, but the bridge documents 9 s as its bound
CLOSE_S = 9.0
# units: frames; narrowed from the production 16, so the window fills in a few frames
DECODE_WINDOW = 2
# why: long enough for a credit the receiver returns to reach the sender, short enough to keep the case fast
CREDIT_WAIT_S = 0.5
SPEC = DeepSeekV4Plugin().spec(MODEL_ID)
START = datetime(2030, 1, 1, tzinfo=UTC)
_NS_PER_S = 1_000_000_000
# why: long enough for the stage's wait to poll the transport's refusals several times, at WAIT_POLL_S each, and
# for a refused dialler's second connection to be counted
QUIET_S = 0.5
UNEXPECTED_LOCALHOST = ("unexpected_peer", "127.0.0.1")
FAILED_LOCALHOST = ("handshake_failed", "127.0.0.1")
# units: seconds of the stage's clock between the two refused dialers, inside LINK_OPEN_TIMEOUT_S and short of
# REFUSAL_REPORT_S, so a bound any shorter records the second
REFUSAL_GAP_S = 25.0
# why: what a client that isn't TLS sends first, which fails the TLS acceptor's handshake
NOT_TLS = b"GET / HTTP/1.1\r\nHost: stage\r\n\r\n"
# units: seconds before the link-open deadline at which a second stray link arrives; a wait that restarted its
# deadline at that refusal would still be waiting one second later, when the first deadline has passed
STRAY_BEFORE_DEADLINE_S = 1.0
HEAD_PLAN = Plan(
    ring_epoch=1,
    fencing_token=1,
    plan_id=1,
    operation=Operation.DECODE,
    rows=(
        PlanRow(session_id="s-1", session_epoch=1, start_position=0, position_count=1, tap_count=1, token_ids=(7,)),
    ),
    released_sessions=(),
)
RELEASE_PLAN = Plan(
    ring_epoch=1,
    fencing_token=1,
    plan_id=1,
    operation=Operation.DECODE,
    rows=(),
    released_sessions=(SessionRef(session_id="s-1", session_epoch=1),),
)


@dataclass
class Link:
    """A memory link from `sending` to `receiving`. `outbound` is its sending side and `inbound` its receiving side,
    one of them the stage's and the other the test's."""

    sending: Transport
    receiving: Transport
    outbound: Outbound
    inbound: Inbound


@contextmanager
def memory_link(*, decode_window: int | None = None) -> Iterator[Link]:
    """A fresh link between two memory endpoints, its receiving end narrowed to `decode_window`; both sides closed
    on exit."""
    sending = Transport("memory", f"sending-{uuid.uuid4().hex}")
    receiving = Transport("memory", f"receiving-{uuid.uuid4().hex}", decode_window=decode_window)
    outbound = sending.open(receiving.address, PATIENCE_S)
    inbound = receiving.accept(PATIENCE_S)
    try:
        yield Link(sending=sending, receiving=receiving, outbound=outbound, inbound=inbound)
    finally:
        inbound.close(CLOSE_S)
        outbound.close(CLOSE_S)


def submit(outbound: Outbound, data: bytes) -> SendTicket:
    """Copy one frame's bytes into a send buffer of the decode priority and submit it."""
    buffer = outbound.acquire_buffer("decode", len(data), PATIENCE_S)
    with memoryview(buffer) as view:
        view[:] = data
    return outbound.send(buffer)


@pytest.mark.assertion("QUEUE-1")
@pytest.mark.parametrize(
    ("head", "frame_plan"),
    [
        pytest.param(True, HEAD_PLAN, id="frames-into-the-head"),
        pytest.param(False, RELEASE_PLAN, id="release-only-frames"),
    ],
)
def test_frames_without_a_tensor_stay_within_the_window_while_no_worker_takes_them(tmp_path, head, frame_plan):
    """With a decode window of 2 and no worker, the ingress queues 2 frames that carry no tensor and the next frame the
    predecessor sends is not written until the worker takes one. A queued frame that let its receive buffer go would
    return the credit while its work still waits, so a busy or stalled worker would let the predecessor queue
    without bound, and one that kept it after the worker took it would stall the ring."""
    data = build_frame(frame_plan, None, ())
    queue = RunQueue()
    halt = threading.Event()
    with memory_link(decode_window=DECODE_WINDOW) as link, ThreadPoolExecutor(max_workers=1) as executor:
        ingress = Ingress(
            link.inbound,
            FrameCodec(SPEC, head=head, copies=CpuBackend()),
            queue,
            SystemClock(),
            sink=open_sink(tmp_path / EVENTS_FILE),
        )
        running = executor.submit(ingress.run, halt)
        for _ in range(DECODE_WINDOW):
            submit(link.outbound, data).wait(PATIENCE_S)
        beyond = submit(link.outbound, data)
        try:
            with pytest.raises(TimeoutError, match="no answer within the deadline"):
                beyond.wait(CREDIT_WAIT_S)
            taken = queue.get(PATIENCE_S)
            assert isinstance(taken, Work)
            assert taken.take_rows().hidden is None
            beyond.wait(PATIENCE_S)
        finally:
            halt.set()
            running.result(PATIENCE_S)


def past(deadline_s: float) -> int:
    """Nanoseconds that take the fake clock one past a deadline `deadline_s` seconds after its reading."""
    return int(deadline_s * _NS_PER_S) + 1


def queued_within(outbound: Outbound, timeout_s: float) -> bool:
    """Whether a decode frame waits in the link's send queue, submitted and not yet written, within `timeout_s`."""
    deadline = time.monotonic() + timeout_s
    while outbound.credit("decode")[2] == 0 and time.monotonic() < deadline:
        time.sleep(POLL_S)
    return outbound.credit("decode")[2] > 0


@pytest.mark.assertion("DEADLINE-1")
def test_the_wait_for_the_predecessor_ends_at_its_deadline_on_the_stage_clock(tmp_path):
    """Waiting for its predecessor, the stage refuses a link from another endpoint at the start of its wait and another
    one second before LINK_OPEN_TIMEOUT_S, and once its clock passes LINK_OPEN_TIMEOUT_S from the start it raises
    PredecessorMissingError at its next poll. A wait without its deadline, or one that links from other endpoints
    restart, leaves a stage waiting forever for a predecessor that never comes."""
    clock = FakeClock(start_wall=START)
    stage, stray = Transport("memory", f"stage-{uuid.uuid4().hex}"), Transport("memory", f"stray-{uuid.uuid4().hex}")
    halt = threading.Event()
    sink = open_sink(tmp_path / EVENTS_FILE)
    with ThreadPoolExecutor(max_workers=1) as executor:
        refusals = RefusalReport(stage, sink, clock)
        waiting = executor.submit(
            accept_predecessor, stage, "the-predecessor", refusals=refusals, sink=sink, clock=clock, halt=halt
        )
        try:
            # why: the first refusal shows the wait has read its deadline from the clock, so the clock moves after it
            first = closed_within(stray.open(stage.address, PATIENCE_S), PATIENCE_S)
            clock.advance(ns=int((LINK_OPEN_TIMEOUT_S.value - STRAY_BEFORE_DEADLINE_S) * _NS_PER_S))
            second = closed_within(stray.open(stage.address, PATIENCE_S), PATIENCE_S)
            clock.advance(ns=past(STRAY_BEFORE_DEADLINE_S))
            with pytest.raises(PredecessorMissingError, match="no link from the predecessor within"):
                waiting.result(PATIENCE_S)
        finally:
            halt.set()
    assert (first, second) == (("peer", "none"), ("peer", "none"))


def recorded(tmp_path) -> list[tuple[object, ...]]:
    """The reason, peer, source and count of each stage.frame.refused in the record at `tmp_path`, in order."""
    return [
        (line["reason"], line["peer"], line["source"], line["count"])
        for line in record_lines(tmp_path / EVENTS_FILE)
        if line["event_name"] == EventName.STAGE_FRAME_REFUSED.value
    ]


def recorded_within(tmp_path, timeout_s: float) -> list[tuple[object, ...]]:
    """What `recorded` reads once the record holds a stage.frame.refused, or after `timeout_s` without one."""
    deadline = time.monotonic() + timeout_s
    while not recorded(tmp_path) and time.monotonic() < deadline:
        time.sleep(POLL_S)
    return recorded(tmp_path)


def settled_count(transport: Transport, refusal: tuple[str, str]) -> int:
    """The TLS acceptor's count of one reason and source once it has held for QUIET_S, the refusals of a dialler's
    two connections both counted; fail the test past PATIENCE_S."""
    deadline = time.monotonic() + PATIENCE_S
    count = -1
    while time.monotonic() < deadline:
        last, count = count, sum(n for r, source, n in transport.refusals() if (r, source) == refusal)
        if count == last:
            return count
        time.sleep(QUIET_S)
    pytest.fail(f"the refusal count still moved after {PATIENCE_S} s")


def not_tls(address: str) -> None:
    """Connect to the TLS endpoint at `address` from 127.0.0.1, send what a client that isn't TLS sends, and close."""
    host, _, port = address.partition("@")[2].rpartition(":")
    with socket.create_connection((host, int(port)), PATIENCE_S) as connection:
        connection.sendall(NOT_TLS)


@pytest.mark.assertion("PEER-4")
def test_a_sources_refusals_reach_the_record_once_while_the_stage_waits_and_whole_once_its_link_opens(tmp_path):
    """While the stage waits for its predecessor on TLS, two endpoints with keys of their own dial it from the
    predecessor's address REFUSAL_GAP_S apart on the stage's clock, within one REFUSAL_REPORT_S, and a client that
    isn't TLS connects from the same address. The record holds one stage.frame.refused for the first (reason
    unexpected_peer, no peer, source 127.0.0.1 and a count of at least one) and none for the source's later refusals
    while the stage waits, polling past them, and once the predecessor's link opens one more for each reason with the
    count the transport then holds. A stage that recorded every poll's new count, or one a reason, would let a flood
    of refused connections fill its record, and one that skipped the read after the link opens would leave the record
    short of the refusals."""
    clock = FakeClock(start_wall=START)
    stage, predecessor = Transport("tls", LOCALHOST), Transport("tls", LOCALHOST)
    stage.expect(predecessor.address)
    key = predecessor.address.partition("@")[0]
    halt = threading.Event()
    sink = open_sink(tmp_path / EVENTS_FILE)
    refusals = RefusalReport(stage, sink, clock)
    with ThreadPoolExecutor(max_workers=1) as executor:
        waiting = executor.submit(accept_predecessor, stage, key, refusals=refusals, sink=sink, clock=clock, halt=halt)
        try:
            first_stray = closed_within(Transport("tls", LOCALHOST).open(stage.address, PATIENCE_S), PATIENCE_S)
            first = recorded_within(tmp_path, PATIENCE_S)
            clock.advance(ns=int(REFUSAL_GAP_S * _NS_PER_S))
            second_stray = closed_within(Transport("tls", LOCALHOST).open(stage.address, PATIENCE_S), PATIENCE_S)
            not_tls(stage.address)
            unexpected, failed = settled_count(stage, UNEXPECTED_LOCALHOST), settled_count(stage, FAILED_LOCALHOST)
            waited = recorded(tmp_path)
            to_stage = predecessor.open(stage.address, PATIENCE_S)
            accepted = waiting.result(PATIENCE_S)
        finally:
            halt.set()
    assert (first_stray, second_stray) == (("io", "key_refused"), ("io", "key_refused"))
    assert accepted is not None
    assert accepted.peer == key
    assert [event[:3] for event in first] == [("unexpected_peer", "", "127.0.0.1")]
    assert first[0][3] in range(1, unexpected)
    assert failed >= 1
    assert waited == first
    assert sorted(recorded(tmp_path)) == sorted(
        [*first, ("unexpected_peer", "", "127.0.0.1", unexpected), ("handshake_failed", "", "127.0.0.1", failed)]
    )
    accepted.close(CLOSE_S)
    to_stage.close(CLOSE_S)


@pytest.mark.assertion("DEADLINE-1")
def test_a_frame_the_successor_never_takes_ends_its_send_at_the_deadline_on_the_stage_clock():
    """With the successor holding its whole window of 1 and taking nothing, the egress's frame waits unwritten and,
    once the stage's clock passes SEND_WAIT_S, the egress raises SendStalledError. A send without its deadline
    leaves the stage blocked behind a successor that holds its window and takes nothing, with no failure to report."""
    clock = FakeClock(start_wall=START)
    halt = threading.Event()
    outbox = Outbox(OUTBOX_FRAMES.value)
    outbox.put(Outgoing(plan=RELEASE_PLAN, payload={}, stamps=(), residence=None), halt)
    with memory_link(decode_window=1) as link, ThreadPoolExecutor(max_workers=1) as executor:
        submit(link.outbound, build_frame(RELEASE_PLAN, None, ())).wait(PATIENCE_S)
        held = link.inbound.receive(PATIENCE_S)
        egress = Egress(
            link.outbound,
            Operation.DECODE,
            outbox=outbox,
            codec=FrameCodec(SPEC, head=False, copies=CpuBackend()),
            clock=clock,
        )
        sending = executor.submit(egress.run, halt)
        try:
            submitted = queued_within(link.outbound, PATIENCE_S)
            clock.advance(ns=past(SEND_WAIT_S.value))
            with pytest.raises(SendStalledError, match="a decode frame could not be sent within"):
                sending.result(PATIENCE_S)
        finally:
            halt.set()
        del held
    assert submitted


@pytest.mark.assertion("DEADLINE-2")
def test_a_tls_links_user_timeout_is_the_send_wait_which_outlasts_the_result_deadline():
    """The transport's TLS user timeout, set in the Rust crate, equals the stage's send wait, and the send wait
    outlasts the coordinator's result deadline, so while plans fly the coordinator ends a stalled ring before a stage
    or the kernel ends a link. A user timeout under the send wait lets TCP end a link on a hop in loss recovery that
    the engine still waits on, and one over it keeps an idle link to a silent peer open past the ring's bounds."""
    assert SEND_WAIT_S.value == TLS_USER_TIMEOUT_S
    assert SEND_WAIT_S.value > RESULT_DEADLINE_S.value


# why: a predecessor in a process of its own, so the test's kill ends it with no close sent, as a crash does
SILENT_PREDECESSOR = """
import sys, time
from pluralis.transport import Transport

endpoint = Transport("quic", "127.0.0.1:0")
outbound = endpoint.open(sys.argv[1], float(sys.argv[2]))
time.sleep(60)
"""


@pytest.mark.assertion("CLOSE-1")
def test_a_predecessor_killed_without_closing_has_its_link_closed_event_name_the_timeout(tmp_path):
    """A QUIC predecessor killed after the stage accepted its link sends no close, so the stage's idle timeout ends the
    link, and the ingress's transport.link.closed names why: reason io, cause timed_out. An event without the cause, or
    with one that ignores the link's, left a lost link's cause to inference from its timing."""
    stage = Transport("quic", "127.0.0.1:0")
    predecessor = subprocess.Popen([sys.executable, "-c", SILENT_PREDECESSOR, stage.address, str(PATIENCE_S)])
    halt = threading.Event()
    try:
        inbound = stage.accept(PATIENCE_S)
        predecessor.kill()
        predecessor.wait(PATIENCE_S)
        ingress = Ingress(
            inbound,
            FrameCodec(SPEC, head=False, copies=CpuBackend()),
            RunQueue(),
            SystemClock(),
            sink=open_sink(tmp_path / EVENTS_FILE),
        )
        with ThreadPoolExecutor(max_workers=1) as executor:
            running = executor.submit(ingress.run, halt)
            try:
                running.result(PATIENCE_S)
            finally:
                halt.set()
    finally:
        predecessor.kill()
        predecessor.wait(PATIENCE_S)
    events = [json.loads(line) for line in (tmp_path / EVENTS_FILE).read_text().splitlines()]
    closed = [
        (event["direction"], event["reason"], event["cause"])
        for event in events
        if event["event_name"] == EventName.TRANSPORT_LINK_CLOSED
    ]
    assert closed == [("inbound", "io", "timed_out")]
