"""The stage's two links and the threads that serve them. There is one ingress thread on the predecessor's link, and
one egress thread per priority on the successor's.

A stage holds a link in from its predecessor and a link out to its successor, and drops both on a link's error, over
the transport's bridge (`pluralis.transport`), whose every wait releases the GIL and ends with `TimeoutError` at its
deadline. Each blocking call here takes `WAIT_POLL_S`, the designed poll, so a thread sees the stop signal; a
`TransportError` is the link's close, which ends the thread, and an egress with nothing to send reads its link's close
reason after each empty poll, so a successor that closes while the stage is idle ends the stage within that poll too.
The ingress accepts only the predecessor the manifest names, by the key its entry names (`peer_key`): on TLS the
handshake proves the dialler's public key and on QUIC its endpoint id, each the same 64 lowercase hex digits as the
manifest's `public_key` or `endpoint_id`, and a link from any other key is refused (`unexpected_peer`) and closed; TCP
carries no identity, so its links are not checked. The engine reads a manifest's address only through the transports'
declaration (`pluralis.contracts.transports`). The composition root has the transport expect the predecessor first
thing in its build (`expect_predecessor`), before the stage loads its weights: a TLS acceptor takes no connection
before it, then refuses, before any link exists, a connection from an IP the predecessor's entry doesn't name
(`address_refused`), a key it doesn't name (`unexpected_peer`) and a handshake that fails (`handshake_failed`). The
engine's `RefusalReport` reads those refusals on every poll of the wait for the predecessor's link, once after the link
opens and once as the engine's serve ends, however it ends, and records each reason and source's new cumulative count
as `stage.frame.refused`, at most one event in `REFUSAL_REPORT_S` for each source while the stage waits, so a flood of
refused connections fills no record; the later reads record every count that moved, and none moves after the link
opens, since the acceptor drops its listener once the link pairs. A link that closes lost (`lost_link`: a protocol
violation, or an I/O close its transport's declaration names a lost connection, such as a reset, a timeout, a TLS
alert, a TLS record that failed authentication or a TLS stream that ended without `close_notify`) ends the stage as a
failure the process names by its cause. On QUIC the transport also
checks each link's paths when it starts against its peer's manifest addresses and closes one that moves off them; the
links record each admitted check (`transport.path.checked`) and each move (`transport.path.left`) from the link's
path record, and a refused check stops the stage, whose supervisor records it. A frame the contracts or the codec
refuse closes the inbound link, and so does a frame whose plan's operation is not the priority of the stream it came
on (`priority_mismatch`). A frame this stage relays goes out with its stamp appended, the departure taken as the
frame's head is encoded, and is written straight into the send buffer the transport lends, so no copy of the frame
waits outside it. With a frame digest record (`frames.digests`), the ingress hashes each frame as it arrives and the
egress each frame once it is written, before the transport takes it. With a frame timing record (`frames.timings`, a
test ring's `--profile`), each thread takes the frame's marks around its steps, the egress waiting first for the
device's work on the frame, and opens the backend's profiler range around each step; without one, no thread reads the
clock beyond the header stamps and the send's deadline. Left out: reconnecting a link, which belongs to heals, and an
application retry of a frame, which would reorder the ring.
"""

import threading
from collections import deque
from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
from typing import Final, Literal

from pluralis.contracts.errors import ContractError
from pluralis.contracts.manifest import EpochManifest
from pluralis.contracts.plan import Operation, Plan
from pluralis.contracts.stamps import StageStamp
from pluralis.contracts.transports import dial_address, peer_key
from pluralis.engine.config import (
    LINK_CLOSE_TIMEOUT_S,
    LINK_OPEN_TIMEOUT_S,
    REFUSAL_REPORT_S,
    SEND_WAIT_S,
    WAIT_POLL_S,
)
from pluralis.engine.frames.codec import FrameCodec, FrameRefusedError, Payload, stamp_us
from pluralis.engine.frames.digests import FrameDigests
from pluralis.engine.frames.payloads import FramePayloads
from pluralis.engine.frames.timings import FrameMarks, FrameTimings, Kind
from pluralis.engine.ports import ClockPort
from pluralis.engine.stage.run_queue import RunQueue
from pluralis.telemetry.catalog import EventName
from pluralis.telemetry.sink import Sink
from pluralis.transport import (
    Inbound,
    LinkPath,
    Outbound,
    ReceivedFrame,
    SendBuffer,
    SendTicket,
    Transport,
    TransportError,
)

UNEXPECTED_PEER: Final = "unexpected_peer"
# why: a refused frame or link names its peer and no source, and counts once; a connection the TLS acceptor refused
# proved no key, so it names no peer, and the acceptor counts its refusals by reason and source
NO_PEER: Final = ""
NO_SOURCE: Final = ""
ONCE: Final = 1
# why: the source the acceptor's record gives the refusals it pools from sources past the accept backlog's number
OTHER_SOURCES: Final = "others"
PROTOCOL: Final = "protocol"
# why: the reason of a start check that found the link on its manifest's addresses; a refusal names its fault's code
ADMITTED: Final = "admitted"
# why: the profiler ranges a stage with a frame timing record opens around each frame's steps, one name per step
RECEIVE_SPAN: Final = "stage.receive"
LAYERS_SPAN: Final = "stage.layers"
STEP_SPAN: Final = "stage.step"
ENCODE_SPAN: Final = "stage.encode"
# why: the context a stage without a frame timing record enters for a step, reused, so it reads no clock
UNTIMED: Final[AbstractContextManager[None]] = nullcontext()
PRIORITY_MISMATCH: Final = "priority_mismatch"
_NS_PER_S: Final = 1_000_000_000
type Priority = Literal["decode", "prefill"]
type Direction = Literal["outbound", "inbound"]
PRIORITIES: Final[dict[Operation, Priority]] = {
    Operation.DECODE: "decode",
    Operation.PREFILL: "prefill",
}


class PredecessorMissingError(TimeoutError):
    """No link from the predecessor arrived within `LINK_OPEN_TIMEOUT_S`."""

    def __init__(self) -> None:
        super().__init__(f"no link from the predecessor within {LINK_OPEN_TIMEOUT_S.value} s")


class SendStalledError(TimeoutError):
    """A frame could not leave within `SEND_WAIT_S`: the successor holds its window and takes nothing."""

    def __init__(self, priority: str) -> None:
        super().__init__(f"a {priority} frame could not be sent within {SEND_WAIT_S.value} s")


class LinkStateError(RuntimeError):
    """A link that names no close reason after its close returned: an invariant of the bridge."""

    def __init__(self) -> None:
        super().__init__("the link names no close reason after closing")


def expect_predecessor(transport: Transport, manifest: EpochManifest, stage_index: int) -> None:
    """Have `transport` expect the predecessor of the stage at `stage_index` at its manifest entry, so a TLS acceptor
    takes its links, and refuses every other, from now on, and a QUIC one checks their paths against it. A predecessor
    whose entry names no key, a TCP one, is expected by nothing."""
    predecessor = manifest.stages[stage_index - 1].address
    if peer_key(predecessor) is not None:
        transport.expect(dial_address(predecessor))


def close_reason(link: Inbound | Outbound) -> tuple[str, str]:
    """Why a closed link closed: the kind the bridge names (`local`, `peer`, `protocol` or `io`) and the cause of an
    `io` close (`timed_out`, `reset`, `closed_by_peer`, `bad_record` for a TLS record that failed authentication,
    `key_refused` for a TLS successor's refusal of this stage's key, `truncated` for a TLS stream that ended without
    `close_notify`, `transport_error`, `locally_closed`, `path_refused` for a peer that refused the link's start path,
    `path_left` for a watchdog's close on a path outside the link's set at either end, or `other`; `none` for the
    other kinds). Neither carries the error's text."""
    closed = link.closed
    if closed is None:
        raise LinkStateError
    return closed


@dataclass(frozen=True, slots=True, kw_only=True)
class LostLink:
    """A link that closed lost: its direction and its cause, an I/O close's cause or `protocol`."""

    direction: Direction
    cause: str


def lost_link(link: Inbound | Outbound | None, direction: Direction, lost: frozenset[str]) -> LostLink | None:
    """The loss of a closed `link`, when it closed on a protocol violation or an I/O cause in `lost`, its transport's
    (`TransportDeclaration.lost`); None for a link that is open, was never opened, or ended in either end's own
    close."""
    closed = None if link is None else link.closed
    if closed is None:
        return None
    kind, cause = closed
    if kind == PROTOCOL:
        return LostLink(direction=direction, cause=PROTOCOL)
    return LostLink(direction=direction, cause=cause) if cause in lost else None


def record_check(sink: Sink, direction: Direction, peer: str, reason: str, path: LinkPath) -> None:
    """Record a QUIC link's start check, `reason` being `admitted` or the refusal's code, with the address the endpoint
    bound, the one the link started on and the IPs the peer's manifest entry allows. `peer` is the peer's endpoint
    id."""
    sink.emit(
        EventName.TRANSPORT_PATH_CHECKED,
        direction=direction,
        peer=peer,
        reason=reason,
        local_address=path.local,
        remote_address=path.remote,
        allowed_addresses=path.allowed,
    )


def record_close(sink: Sink, link: Inbound | Outbound, direction: Direction, peer: str) -> None:
    """Record why a closed link closed. A link whose watchdog closed it on a path outside its set first records the
    path's address against the set (`transport.path.left`); then `transport.link.closed` names the close and counts
    the admitted path openings and selections the watchdog read, 0 on a link no check ran on. `peer` is the peer's
    endpoint id."""
    reason, cause = close_reason(link)
    path = link.path
    if path is not None and path.left is not None:
        sink.emit(
            EventName.TRANSPORT_PATH_LEFT,
            direction=direction,
            peer=peer,
            remote_address=path.left,
            allowed_addresses=path.allowed,
            incarnation=link.incarnation,
        )
    sink.emit(
        EventName.TRANSPORT_LINK_CLOSED,
        direction=direction,
        reason=reason,
        cause=cause,
        incarnation=link.incarnation,
        paths_opened=0 if path is None else path.opened,
        paths_selected=0 if path is None else path.selected,
    )


@dataclass(frozen=True, slots=True, kw_only=True)
class Residence:
    """When a frame reached this stage and when the worker began it, as stamp values."""

    arrival_us: int
    started_us: int


@dataclass(frozen=True, slots=True, kw_only=True)
class Outgoing:
    """A frame for the egress: the plan, the payload the worker encoded (empty for a frame without rows), the stamps it
    carried in, and this stage's residence, which the egress completes into this stage's stamp; None for a plan the
    coordinator issues, which carries none. On a stage with a frame timing record, the frame's marks so far, which the
    egress completes."""

    plan: Plan
    payload: Payload
    stamps: tuple[StageStamp, ...]
    residence: Residence | None
    marks: FrameMarks | None = None


def span(timings: FrameTimings | None, name: str) -> AbstractContextManager[None]:
    """The profiler range `name` of a stage with a frame timing record, and a context that does nothing otherwise."""
    return UNTIMED if timings is None else timings.span(name)


class Outbox:
    """The frames of one priority waiting for its egress thread, at most `capacity` (`OUTBOX_FRAMES`); `taken`, when
    given, is called on the egress thread after each frame leaves, outside the outbox's lock."""

    def __init__(self, capacity: int, taken: Callable[[], object] | None = None) -> None:
        self._capacity = capacity
        self._taken = taken
        self._frames: deque[Outgoing] = deque()
        self._changed = threading.Condition()

    def put(self, frame: Outgoing, halt: threading.Event) -> None:
        """Queue a frame, waiting while the outbox is full; a frame waiting when the engine stops is dropped."""
        with self._changed:
            while len(self._frames) >= self._capacity:
                if halt.is_set():
                    return
                self._changed.wait(WAIT_POLL_S.value)
            self._frames.append(frame)
            self._changed.notify_all()

    def has_room(self) -> bool:
        """Whether a frame put now goes in without waiting."""
        with self._changed:
            return len(self._frames) < self._capacity

    def get(self, timeout_s: float) -> Outgoing | None:
        """The oldest frame, or None when none arrives within `timeout_s`."""
        with self._changed:
            if not self._changed.wait_for(lambda: self._frames, timeout_s):
                return None
            frame = self._frames.popleft()
            self._changed.notify_all()
        if self._taken is not None:
            self._taken()
        return frame


class RefusalReport:
    """The transport's refusals of connections, read into the stage's record: each reason and source's cumulative
    count, emitted as `stage.frame.refused` once it has moved, at most one event in `REFUSAL_REPORT_S` for each source,
    and every moved count at a `last` read. Only a TLS acceptor refuses connections; every other adapter's list is
    empty."""

    def __init__(self, transport: Transport, sink: Sink, clock: ClockPort) -> None:
        self._transport = transport
        self._sink = sink
        self._clock = clock
        # invariant: holds each reason and source's count as last recorded, and each source's clock reading when an
        # event last named it
        self._recorded: dict[tuple[str, str | None], int] = {}
        self._named_at: dict[str | None, int] = {}

    def read(self, *, last: bool = False) -> None:
        """Record each count that moved since it was last recorded, unless an event named its source within
        `REFUSAL_REPORT_S` and this isn't the `last` read."""
        now = self._clock.monotonic_ns()
        for reason, source, count in self._transport.refusals():
            if count == self._recorded.get((reason, source), 0):
                continue
            at = self._named_at.get(source)
            if not last and at is not None and now - at < REFUSAL_REPORT_S.value * _NS_PER_S:
                continue
            named = OTHER_SOURCES if source is None else source
            self._sink.emit(EventName.STAGE_FRAME_REFUSED, reason=reason, peer=NO_PEER, source=named, count=count)
            self._recorded[reason, source] = count
            self._named_at[source] = now


def accept_predecessor(
    transport: Transport,
    expected_peer: str | None,
    *,
    refusals: RefusalReport,
    sink: Sink,
    clock: ClockPort,
    halt: threading.Event,
) -> Inbound | None:
    """The predecessor's link, refusing and closing a link from any other key when `expected_peer` names one; None
    when the engine stops first. Past `LINK_OPEN_TIMEOUT_S` without one, it raises `PredecessorMissingError`. A link
    whose start check the transport admitted has the check recorded; one it refused raises `LinkRefusedError`. Each
    poll reads the transport's refusals into the record, and the link's opening reads them whole (`refusals`, whose
    owner reads them once more when the wait ends otherwise)."""
    deadline = clock.monotonic_ns() + int(LINK_OPEN_TIMEOUT_S.value * _NS_PER_S)
    while not halt.is_set():
        # why: checked on every pass, so links from other endpoints arriving back to back cannot outlast the bound
        if clock.monotonic_ns() > deadline:
            raise PredecessorMissingError
        refusals.read()
        try:  # boundary: the bridge's timeout is the designed poll
            inbound = transport.accept(WAIT_POLL_S.value)
        except TimeoutError:
            continue
        if expected_peer is None or inbound.peer == expected_peer:
            path = inbound.path
            if path is not None:
                record_check(sink, "inbound", inbound.peer, ADMITTED, path)
            incarnation = inbound.incarnation
            sink.emit(EventName.TRANSPORT_LINK_OPENED, direction="inbound", peer=inbound.peer, incarnation=incarnation)
            refusals.read(last=True)
            return inbound
        sink.emit(
            EventName.STAGE_FRAME_REFUSED, reason=UNEXPECTED_PEER, peer=inbound.peer, source=NO_SOURCE, count=ONCE
        )
        inbound.close(LINK_CLOSE_TIMEOUT_S.value)
    return None


class Ingress:
    """The body of the ingress thread. It moves frames from the predecessor's link, decoded and stamped with their
    arrival, into the run queue, until the link closes, a frame is refused or the engine stops. Then it closes the
    link."""

    def __init__(  # noqa: PLR0913  # why: the link, the codec, the queue and the clock, then the three optional records
        self,
        inbound: Inbound,
        codec: FrameCodec,
        queue: RunQueue,
        clock: ClockPort,
        *,
        sink: Sink,
        digests: FrameDigests | None = None,
        payloads: FramePayloads | None = None,
        timings: FrameTimings | None = None,
    ) -> None:
        self._inbound = inbound
        self._codec = codec
        self._queue = queue
        self._clock = clock
        self._sink = sink
        self._digests = digests
        self._payloads = payloads
        self._timings = timings

    def run(self, halt: threading.Event) -> None:
        """Serve the link until it closes, a frame is refused or `halt` is set, then close it and say why."""
        while not halt.is_set() and self._receive():
            continue
        self._inbound.close(LINK_CLOSE_TIMEOUT_S.value)
        record_close(self._sink, self._inbound, "inbound", self._inbound.peer)

    def _receive(self) -> bool:
        """Queue the next frame, if one arrives within the poll; False once the link closed or a frame was refused."""
        try:  # boundary: the bridge's timeout is the designed poll, and its TransportError the link's close
            frame = self._inbound.receive(WAIT_POLL_S.value)
        except TimeoutError:
            return True
        except TransportError:
            return False
        arrival_us = stamp_us(self._clock)
        with span(self._timings, RECEIVE_SPAN):
            return self._queued(frame, arrival_us)

    def _queued(self, frame: ReceivedFrame, arrival_us: int) -> bool:
        """Check the frame and queue it as work; False once it was refused."""
        if self._digests is not None:
            self._digests.received(frame.priority, frame)
        try:  # boundary: a peer's frame is untrusted input, refused by name before anything reads it
            work = self._codec.decode(frame, arrival_us)
        except ContractError as error:
            self._refused(error.code.value)
            return False
        except FrameRefusedError as error:
            self._refused(error.fault.value)
            return False
        # why: the run queue files a frame by its plan's operation, and a frame sent on the other stream would wait
        # in the other priority's queue, outside the credit window that bounds that queue
        if PRIORITIES[work.plan.operation] != frame.priority:
            self._refused(PRIORITY_MISMATCH)
            return False
        # why: after the codec took the frame, so a refused frame is never read, and before the queue, so the worker
        # cannot yet have let the frame's buffer go
        if self._payloads is not None:
            self._payloads.received(frame.priority, frame)
        if self._timings is not None:
            marks = self._timings.open(Kind.RELAYED, frame.priority, work.plan, arrival_us, len(frame))
            marks.queued = stamp_us(self._clock)
            work.marks = marks
        self._queue.put(work)
        return True

    def _refused(self, reason: str) -> None:
        """Record a frame from the predecessor refused for `reason`."""
        self._sink.emit(
            EventName.STAGE_FRAME_REFUSED, reason=reason, peer=self._inbound.peer, source=NO_SOURCE, count=ONCE
        )


class Egress:
    """The body of an egress thread. It moves the frames of one priority from its outbox onto the successor's link,
    each stamped with its departure, until the link closes, seen on a send or between two empty polls, or the engine
    stops."""

    def __init__(  # noqa: PLR0913  # why: the link and its outbox, the codec and the clock, then the three optional records
        self,
        outbound: Outbound,
        priority: Operation,
        *,
        outbox: Outbox,
        codec: FrameCodec,
        clock: ClockPort,
        digests: FrameDigests | None = None,
        payloads: FramePayloads | None = None,
        timings: FrameTimings | None = None,
    ) -> None:
        self._outbound = outbound
        self._priority: Priority = PRIORITIES[priority]
        self._outbox = outbox
        self._codec = codec
        self._clock = clock
        self._digests = digests
        self._payloads = payloads
        self._timings = timings

    def run(self, halt: threading.Event) -> None:
        """Send each frame of the outbox in order until the link closes or `halt` is set; with the outbox empty, a
        poll that finds the link closed ends the thread as a failed send does."""
        while not halt.is_set():
            frame = self._outbox.get(WAIT_POLL_S.value)
            if frame is None:
                if self._outbound.closed is not None:
                    return
                continue
            if not self._send(frame, halt):
                return

    def _send(self, frame: Outgoing, halt: threading.Event) -> bool:
        """Stamp the frame and encode its head, acquire a send buffer of its length, write the frame straight into
        it, send it and wait until it is written; False once the link closed or the engine stopped first. With a
        frame timing record, the frame's marks are taken around each step, the device's work for it awaited first."""
        marks, timings = frame.marks, self._timings
        if marks is not None:
            marks.taken = stamp_us(self._clock)
            if marks.completion is not None:
                marks.completion.wait()
            marks.computed = stamp_us(self._clock)
        stamps = frame.stamps
        if frame.residence is not None:
            stamp = StageStamp(
                arrival_us=frame.residence.arrival_us,
                started_us=frame.residence.started_us,
                departure_us=stamp_us(self._clock),
            )
            stamps = (*stamps, stamp)
        with span(timings, ENCODE_SPAN):
            head = self._codec.head(frame.plan, frame.payload, stamps)
        if marks is not None:
            marks.headed = stamp_us(self._clock)
        deadline = self._clock.monotonic_ns() + int(SEND_WAIT_S.value * _NS_PER_S)
        try:  # boundary: the bridge's TransportError is the link's close, which ends this thread
            buffer = self._acquire(head.length, deadline, halt)
            if buffer is None:
                return False
            if marks is not None:
                marks.credited = stamp_us(self._clock)
            with span(timings, ENCODE_SPAN), memoryview(buffer) as view:
                self._codec.write(view, head, frame.payload)
            if self._digests is not None:
                self._digests.sent(self._priority, frame.plan.plan_id, buffer)
            if self._payloads is not None:
                self._payloads.sent(self._priority, buffer)
            if marks is not None:
                marks.written = stamp_us(self._clock)
            if marks is not None and timings is not None:
                # why: taken before the transport has the buffer, since the successor may read the frame from then on
                marks.sent, marks.sent_bytes, marks.completion = stamp_us(self._clock), head.length, None
                timings.done(marks)
            return self._written(self._outbound.send(buffer), deadline, halt)
        except TransportError:
            return False

    def _acquire(self, length: int, deadline: int, halt: threading.Event) -> SendBuffer | None:
        """A send buffer of `length` bytes once the priority's credit allows; None when the engine stops first."""
        while not halt.is_set():
            try:  # boundary: the bridge's timeout is the designed poll
                return self._outbound.acquire_buffer(
                    self._priority, length, WAIT_POLL_S.value, zeroed=self._codec.zeroed_send_buffers
                )
            except TimeoutError:
                self._within(deadline)
        return None

    def _written(self, ticket: SendTicket, deadline: int, halt: threading.Event) -> bool:
        """Whether the frame's bytes were written before the engine stopped."""
        while not halt.is_set():
            try:  # boundary: the bridge's timeout is the designed poll
                ticket.wait(WAIT_POLL_S.value)
            except TimeoutError:
                self._within(deadline)
            else:
                return True
        return False

    def _within(self, deadline: int) -> None:
        if self._clock.monotonic_ns() > deadline:
            raise SendStalledError(self._priority)
