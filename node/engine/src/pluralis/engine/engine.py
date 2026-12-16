"""The Engine role runs on every stage of the ring. It runs the stage's threads, supervised from the asyncio loop, and
on the coordinator's stage it is the `ExecutorPort` the coordinator reaches the ring through.

A stage's loop (receive a frame, run its layers, forward the result) is split into threads:
one ingress thread on the predecessor's link, one worker that owns the fence, the state pool and all
torch work, and one egress thread per priority on the successor's link. The worker begins each frame by stamping
`started_us`, drops a stale frame at the fence, refuses a plan its state cannot serve, frees the sessions the plan
releases, runs the rows and hands the result to the egress of the plan's priority. On the coordinator's stage, the
tail, the worker instead runs the tail's step on the rows (`stage.tail`: verify, write the taps, draft) and hands the
round's result to the coordinator through `results`; the plans the coordinator submits leave through the egress with
no tensor and no stamp, and a session's reservation and end reach the worker through the run queue, in order with
the frames, so the worker alone owns the tail's sessions. The asyncio loop owns one TaskGroup over the threads: when
any thread ends, by a closed link, a refused frame or an error, every other thread sees the stop signal within
`WAIT_POLL_S` and the links close, so the stage stops whole (crash-only). Each thread runs in a copy of the caller's
context, so the correlation ids bound there reach every event. Each link's buffers are pinned for the backend's row
copies (`ExecutionBackendPort.pin`, page-locked on a GPU) once the link opens, before its first frame, and stay pinned
until every thread has stopped, so no copy can touch them afterwards. Both pins run on the stage's executor, whose exit
waits for a registration still running, so a cancellation never closes the pins while a link is being pinned. With a
frame digest record, the links write each frame's digest to it, and it closes once every thread has stopped, or as the
serve ends when it ends before any thread starts, in the hold or at the successor's link; a frame payload record, a
test ring's for stage replay, is written and closed the same way, and so is a frame timing record (`frames.timings`, a
test ring's `--profile`): the worker marks each frame's start and its hand-over, after a point in the device's work for
the egress to wait on, on the tail once the device has finished the frame's layers, and the coordinator's plans their
hand-over to the egress. The composition root has the transport expect the predecessor before the engine is built
(`frames.links.expect_predecessor`); the ingress then accepts a link only from the key the predecessor's entry names,
a TLS public key or a QUIC endpoint id, and the egress dials the successor at its entry, a TLS dial pinned to its key,
each read from the entry through the transports' declaration (`pluralis.contracts.transports`). The engine reads the
transport's refusals of connections into its record while it waits for its predecessor and once more as its serve
ends, however it ends (`frames.links.RefusalReport`). On QUIC both links check their paths when they start
(`frames.links` records each admitted check and each move off a link's set), and a refused check ends the stage as any
error does. A serve that ends with a link closed lost (`frames.links.lost_link`, by the causes its transport's
declaration names), however it ended, says so in `lost`, which the process turns into its failure. An engine serves
once. Left out: heals, and an `ExecutorPort` out of process.
"""

import asyncio
import contextvars
import threading
from collections.abc import AsyncIterator, Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass
from enum import StrEnum
from typing import Final

from pluralis.contracts.manifest import EpochManifest
from pluralis.contracts.plan import Operation, Plan, SessionRef
from pluralis.contracts.transports import declaration, dial_address, peer_key
from pluralis.engine.config import LINK_CLOSE_TIMEOUT_S, LINK_OPEN_TIMEOUT_S, OUTBOX_FRAMES, WAIT_POLL_S
from pluralis.engine.executor import RoundResult, SessionPolicy
from pluralis.engine.frames.codec import FrameCodec, Work, stamp_us
from pluralis.engine.frames.digests import FrameDigests
from pluralis.engine.frames.links import (
    ADMITTED,
    LAYERS_SPAN,
    NO_SOURCE,
    ONCE,
    PRIORITIES,
    STEP_SPAN,
    Direction,
    Egress,
    Ingress,
    LostLink,
    Outbox,
    Outgoing,
    RefusalReport,
    Residence,
    accept_predecessor,
    lost_link,
    record_check,
    record_close,
    span,
)
from pluralis.engine.frames.payloads import FramePayloads
from pluralis.engine.frames.timings import FrameTimings, Kind
from pluralis.engine.ports import ClockPort, ExecutionBackendPort
from pluralis.engine.stage.fence import Drop, Fence
from pluralis.engine.stage.run_queue import RunQueue
from pluralis.engine.stage.stage import Stage
from pluralis.engine.stage.tail import Tail
from pluralis.telemetry.catalog import EventName
from pluralis.telemetry.sink import Sink
from pluralis.transport import Inbound, Outbound, Transport

# why: a stage runs one ingress thread, one worker and one egress thread per priority.
_THREADS: Final = 2 + len(Operation)


@dataclass(frozen=True, slots=True, kw_only=True)
class Control:
    """A session's reservation for the tail's worker with its policy, or with no policy the session's end (a cancel or
    a finish), carried through the run queue in order with the frames."""

    session: SessionRef
    policy: SessionPolicy | None


class Ending(StrEnum):
    """Why `Engine.serve` returned. Either its stop event was set, or a thread ended first, because a link closed or a
    frame was refused."""

    STOP_SET = "stop_set"
    LINK_CLOSED = "link_closed"


class ReservationError(RuntimeError):
    """A reservation reached a stage that runs no coordinator role. This is an invariant of the composition root."""

    def __init__(self) -> None:
        super().__init__("a session reservation reached a stage without the coordinator role")


class NotServingError(RuntimeError):
    """A round's result arrived, or a coordinator's plan left its outbox, before the engine serves. This is an
    invariant of the worker and the egress, which run only while serving."""

    def __init__(self) -> None:
        super().__init__("a round's result or a plan's departure was handed on before the engine began serving")


class RoomSignal:
    """The coordinator's wakeup as frames leave its stage's prefill outbox. The outbox calls `taken` on the egress
    thread after each frame leaves, which sets an event on the coordinator's loop, and `wait` returns once the event is
    set and clears it. It holds the loop and the event and nothing of the engine, so the outbox that holds `taken`
    closes no reference cycle through the engine, and a dropped engine's stage is freed with its last reference, not at
    the cycle collector's next run (CYCLE-1)."""

    def __init__(self) -> None:
        self._loop: asyncio.AbstractEventLoop | None = None
        self._freed = asyncio.Event()

    def bind(self, loop: asyncio.AbstractEventLoop) -> None:
        """Set the event on `loop`, the coordinator's, from now on."""
        self._loop = loop

    def taken(self) -> None:
        """Set the event on the coordinator's loop, from the egress thread that took a frame."""
        if self._loop is None:
            raise NotServingError
        self._loop.call_soon_threadsafe(self._freed.set)

    async def wait(self) -> None:
        """Return once a frame has left since the last return."""
        await self._freed.wait()
        self._freed.clear()


class Engine:
    """One stage of the ring, run as threads. The composition root builds it, and it serves until its stop event, a
    closed link or a refused frame. With a `tail`, the stage is the coordinator's and the engine is its
    `ExecutorPort`. `go`, when given, holds the stage until the launcher's go (`control.wait_for_go`), and a stop
    while it holds ends the stage with no link opened. `serve` sets its `released` event once the stage is past its
    hold, which the composition root's node waits for before it starts the coordinator role."""

    def __init__(  # noqa: PLR0913  # why: the stage's collaborators, each passed in by the composition root
        self,
        *,
        manifest: EpochManifest,
        stage_index: int,
        transport: Transport,
        stage: Stage,
        codec: FrameCodec,
        backend: ExecutionBackendPort,
        sink: Sink,
        clock: ClockPort,
        tail: Tail | None = None,
        digests: FrameDigests | None = None,
        payloads: FramePayloads | None = None,
        timings: FrameTimings | None = None,
        go: Callable[[threading.Event], object] | None = None,
    ) -> None:
        count = len(manifest.stages)
        # why: None for a TCP predecessor, whose links prove no key
        self._expected = peer_key(manifest.stages[(stage_index - 1) % count].address)
        successor = manifest.stages[(stage_index + 1) % count].address
        self._successor = dial_address(successor)
        # why: a TLS or QUIC link's records name its peer by its key, as its accepted side and its path events do; a
        # TCP peer has none, so its records name its address
        key = peer_key(successor)
        self._successor_id = self._successor if key is None else key
        self._lost_causes = declaration(successor).lost
        self._go = go
        self._transport = transport
        self._stage = stage
        self._codec = codec
        self._backend = backend
        self._sink = sink
        self._clock = clock
        self._tail = tail
        self._digests = digests
        self._payloads = payloads
        self._timings = timings
        self._fence = Fence(manifest.ring_epoch)
        self._queue = RunQueue()
        # why: on the coordinator's stage the outboxes carry only the coordinator's plans, and only a prompt chunk is
        # ever held back for want of room, so each frame that leaves the prefill outbox wakes `wait_for_room`, and a
        # decode plan, one a round, leaves without waking the coordinator's loop; the outbox reaches the loop through
        # `RoomSignal`, which holds nothing of the engine
        self._room = RoomSignal()
        self._outboxes = {
            operation: Outbox(
                OUTBOX_FRAMES.value, self._room.taken if tail is not None and operation is Operation.PREFILL else None
            )
            for operation in Operation
        }
        self._peer = ""
        self._refusals = RefusalReport(transport, sink, clock)
        # invariant: set once, by the ingress thread as it accepts the predecessor's link, and read by `serve` only
        # after every thread has stopped
        self._inbound: Inbound | None = None
        self._lost: LostLink | None = None
        self._halt = threading.Event()
        # invariant: holds each link's pin; `serve` enters the successor's and the ingress thread the predecessor's,
        # once each and both on the stage's executor, and `serve` closes it only after that executor has waited for
        # every registration and every thread
        self._pins = ExitStack()
        # why: one result per plan in flight, which the coordinator's scheduler bounds (at most `pipeline_depth`
        # prompt chunks of the active session, otherwise one plan), so the queue needs no bound of its own
        self._results: asyncio.Queue[RoundResult] = asyncio.Queue()
        self._loop: asyncio.AbstractEventLoop | None = None

    def reserve(self, session: SessionRef, policy: SessionPolicy) -> None:
        """`ExecutorPort.reserve` hands the session's policy to the tail's worker through the run queue, ahead of the
        session's first frame."""
        self._queue.put(Control(session=session, policy=policy))

    def has_room(self, operation: Operation) -> bool:
        """`ExecutorPort.has_room`: whether the outbox of `operation`'s priority can take a frame now."""
        return self._outboxes[operation].has_room()

    async def wait_for_room(self) -> None:
        """`ExecutorPort.wait_for_room` returns once a frame has left the prefill outbox since the last return."""
        await self._room.wait()

    def submit_plan(self, plan: Plan) -> None:
        """`ExecutorPort.submit_plan` sends the plan out through the egress of its priority, with no tensor and no
        stamp. The outbox holds two frames per priority, so with one plan in flight, or a prompt chunk issued only
        when `has_room` says so, this never waits."""
        marks = None
        if self._timings is not None:
            issued_us = stamp_us(self._clock)
            marks = self._timings.open(Kind.ISSUED, PRIORITIES[plan.operation], plan, issued_us)
            marks.handed = issued_us
        frame = Outgoing(plan=plan, payload={}, stamps=(), residence=None, marks=marks)
        self._outboxes[plan.operation].put(frame, self._halt)

    def cancel(self, session: SessionRef) -> None:
        """`ExecutorPort.cancel` sends the session's end to the tail's worker through the run queue."""
        self._queue.put(Control(session=session, policy=None))

    @property
    def lost(self) -> LostLink | None:
        """A link that had closed lost when the serve ended, once `serve` has returned, however it ended: the link
        whose thread ended the serve when that one did, else either, the predecessor's read first; None otherwise."""
        return self._lost

    async def results(self) -> AsyncIterator[RoundResult]:
        """`ExecutorPort.results` yields each round's result as the tail's worker completes it."""
        # why: the stream lasts as long as the engine serves; the coordinator stops reading at its stop event
        while True:
            yield await self._results.get()

    async def serve(self, stop: asyncio.Event, released: asyncio.Event) -> Ending:
        """Hold for the launcher's go when the stage has a hold, ending as the stop with no link opened if `stop` is
        set first; then set `released`, open the successor's link and pin it, serve until `stop` is set or a thread
        ends, unpin both links, then close the successor's, and say which came first. A stage without a hold sets
        `released` at once, and one that ends while it holds never sets it. A go refused or never come raises
        `GoRefusedError` before any link opens. An error in any thread propagates once every thread has stopped, and a
        link the backend cannot pin (`PinningRefusedError`) ends the stage before its first frame. A cancellation
        propagates too, once a registration it interrupted has finished and every pin is closed. However the serve
        ends, in the hold or after it, the transport's refusals are read into the record a last time, and the frame
        digest and payload records close, so each ends with its own last line, and so does the frame timing record once
        it has started past the hold; one that never started writes nothing, and each record closes even when an
        earlier one's close raised. A serve that ends with a link closed lost, however it ended, sets `lost`. Before
        any of it, the stage records its endpoint's address and the decode keep-warm the endpoint bound with
        (`transport.endpoint.bound`), on every stage, the tail included."""
        loop = self._loop = asyncio.get_running_loop()
        self._room.bind(loop)
        self._sink.emit(
            EventName.TRANSPORT_ENDPOINT_BOUND,
            address=self._transport.address,
            decode_keep_warm=int(self._transport.decode_keep_warm),
        )
        try:
            if self._go is not None:
                # why: a held stage opens no link until the launcher's go, so no neighbour's build runs into this wait
                await self._hold(self._go, stop)
                if stop.is_set():
                    return Ending.STOP_SET
            # why: after the hold, so a stage that ends while it holds has started no timing record, and before the
            # release, so the coordinator's first plan finds the record's writer running
            if self._timings is not None:
                self._timings.start()
            released.set()
            outbound = await asyncio.to_thread(self._open_successor)
            try:
                # invariant: every pin and every thread of the stage runs on this executor, and its exit waits for
                # each, so the pins close only once no registration is running and no thread can copy through a pinned
                # buffer
                with self._pins, ThreadPoolExecutor(max_workers=_THREADS, thread_name_prefix="stage") as executor:
                    context = contextvars.copy_context()
                    pin = self._backend.pin(outbound)
                    await loop.run_in_executor(executor, lambda: context.run(self._pins.enter_context, pin))
                    ending, ended = await self._supervise(stop, outbound, executor)
                    # why: every thread has stopped, so the ingress has closed its link and the successor's is closed
                    # only when it closed itself, before this stage closes it below; read on a stop too, since an idle
                    # egress sees its link's close only at its next poll
                    self._lost = self._first_lost(ended, outbound)
                    return ending
            finally:
                await asyncio.to_thread(self._close_successor, outbound)
        finally:
            # invariant: each record closes even when an earlier close raised, so one failed write loses no other
            # record's end; the refusals are read first and the frame timing record closes last
            with ExitStack() as closing:
                for record in (self._timings, self._payloads, self._digests):
                    if record is not None:
                        closing.callback(record.close)
                closing.callback(self._refusals.read, last=True)

    async def _hold(self, go: Callable[[threading.Event], object], stop: asyncio.Event) -> None:
        """Run `go` in a thread until the launcher's go comes or `stop` is set, which halts the thread within
        WAIT_POLL_S. A refused go propagates; a cancellation propagates too, and the halt ends the thread after it."""
        halt = threading.Event()
        try:
            async with asyncio.TaskGroup() as group:
                waiting = group.create_task(asyncio.to_thread(go, halt))
                stopped = group.create_task(stop.wait())
                await asyncio.wait([waiting, stopped], return_when=asyncio.FIRST_COMPLETED)
                halt.set()
                stopped.cancel()
        finally:
            # why: a cancelled await leaves the thread polling, so the halt ends it rather than its hold's timeout
            halt.set()

    def _open_successor(self) -> Outbound:
        """Open the successor's link and record it, with its start check when the transport ran one; a check the
        transport refused raises `LinkRefusedError`."""
        outbound = self._transport.open(self._successor, LINK_OPEN_TIMEOUT_S.value)
        path = outbound.path
        if path is not None:
            record_check(self._sink, "outbound", self._successor_id, ADMITTED, path)
        self._sink.emit(
            EventName.TRANSPORT_LINK_OPENED,
            direction="outbound",
            peer=self._successor_id,
            incarnation=outbound.incarnation,
        )
        return outbound

    def _close_successor(self, outbound: Outbound) -> None:
        outbound.close(LINK_CLOSE_TIMEOUT_S.value)
        record_close(self._sink, outbound, "outbound", self._successor_id)

    async def _supervise(
        self, stop: asyncio.Event, outbound: Outbound, executor: ThreadPoolExecutor
    ) -> tuple[Ending, frozenset[Direction]]:
        """Run the threads on `executor` until the first one ends or `stop` is set; then signal the rest and wait for
        them. Say which came first, and the links whose threads, the ingress's or an egress's, ended in that pass."""
        halt = self._halt
        parts: tuple[Callable[[threading.Event], None], ...] = (
            self._ingress,
            self._work,
            *(self._egress(outbound, operation) for operation in Operation),
        )
        loop = asyncio.get_running_loop()
        try:
            async with asyncio.TaskGroup() as group:
                threads = [group.create_task(_in_thread(loop, executor, part, halt)) for part in parts]
                stopped = group.create_task(stop.wait())
                done, _ = await asyncio.wait([stopped, *threads], return_when=asyncio.FIRST_COMPLETED)
                halt.set()
                stopped.cancel()
        finally:
            halt.set()
        links: tuple[Direction | None, ...] = ("inbound", None, *("outbound" for _ in Operation))
        ended: frozenset[Direction] = frozenset(
            link for link, thread in zip(links, threads, strict=True) if link is not None and thread in done
        )
        # why: when a thread and the stop event end in one loop pass, the thread's end is the cause worth naming
        return (Ending.LINK_CLOSED if done.intersection(threads) else Ending.STOP_SET), ended

    def _first_lost(self, ended: frozenset[Direction], outbound: Outbound) -> LostLink | None:
        """The first link closed lost, by its transport's causes, of the links whose threads in `ended` ended the
        serve, then of the others, the predecessor's before the successor's."""
        links: dict[Direction, Inbound | Outbound | None] = {"inbound": self._inbound, "outbound": outbound}
        order = sorted(links, key=lambda direction: direction not in ended)
        losses = (lost_link(links[direction], direction, self._lost_causes) for direction in order)
        return next((lost for lost in losses if lost is not None), None)

    def _ingress(self, halt: threading.Event) -> None:
        """Accept the predecessor's link, from the key its manifest entry names, then serve it until it closes, a frame
        is refused or the engine stops."""
        inbound = accept_predecessor(
            self._transport, self._expected, refusals=self._refusals, sink=self._sink, clock=self._clock, halt=halt
        )
        if inbound is None:
            return
        self._inbound = inbound
        self._pins.enter_context(self._backend.pin(inbound))
        # invariant: set before the first frame is queued, so the worker reads it after the queue's lock
        self._peer = inbound.peer
        Ingress(
            inbound,
            self._codec,
            self._queue,
            self._clock,
            sink=self._sink,
            digests=self._digests,
            payloads=self._payloads,
            timings=self._timings,
        ).run(halt)

    def _egress(self, outbound: Outbound, operation: Operation) -> Callable[[threading.Event], None]:
        outbox = self._outboxes[operation]
        egress = Egress(
            outbound,
            operation,
            outbox=outbox,
            codec=self._codec,
            clock=self._clock,
            digests=self._digests,
            payloads=self._payloads,
            timings=self._timings,
        )
        return egress.run

    def _work(self, halt: threading.Event) -> None:
        """The worker thread: each item of the run queue in turn until the engine stops or a frame is refused."""
        while not halt.is_set():
            self._next(halt)

    def _next(self, halt: threading.Event) -> None:
        # why: the item is local to this call, so a dropped frame's buffer goes back to the transport when it returns
        item = self._queue.get(WAIT_POLL_S.value)
        match item:
            case None:
                return
            case Control(session=session, policy=policy):
                if self._tail is None:
                    raise ReservationError
                if policy is None:
                    self._tail.end(session)
                else:
                    self._tail.reserve(session, policy)
            case Work():
                self._run(item, halt)

    def _run(self, work: Work, halt: threading.Event) -> None:
        """Process one frame. It stamps its start, fences it, refuses it, frees its releases and runs its rows. Then
        the result goes to the egress, or on the tail to the tail's step and then the coordinator."""
        started_us = stamp_us(self._clock)
        plan, pool = work.plan, self._stage.pool
        verdict = self._fence.check(plan, pool)
        if isinstance(verdict, Drop):
            self._sink.emit(EventName.STAGE_FRAME_FENCED, reason=verdict.reason.value, plan_id=plan.plan_id)
            self._dropped(work)
            return
        fault = pool.refusal(plan)
        if fault is not None:
            self._sink.emit(
                EventName.STAGE_FRAME_REFUSED, reason=fault.value, peer=self._peer, source=NO_SOURCE, count=ONCE
            )
            self._dropped(work)
            # why: a refused frame closes the inbound link, and a stage without its predecessor stops whole
            halt.set()
            return
        for session in plan.released_sessions:
            with self._sink.scope(session_id=session.session_id):
                self._sink.emit(EventName.STAGE_STATE_RELEASED, positions_count=pool.release(session))
            if self._tail is not None:
                self._tail.release(session)
        # why: the tail's head reads only the prompt rows its step reads, which skips the output head's read for the
        # rest of a chunk
        reads = () if self._tail is None else self._tail.reads(plan)
        with span(self._timings, LAYERS_SPAN):
            output = self._stage.execute(work, reads)
        marks = work.marks
        if marks is not None:
            marks.started = started_us
        if self._tail is not None:
            if marks is not None and self._timings is not None:
                # why: the tail's frame ends with its layers on the device, before the step, which the round record
                # times; nothing after the tail waits for that work on the host when no draft reads it
                self._backend.completion().wait()
                marks.kind, marks.handed = Kind.ENDED, stamp_us(self._clock)
                self._timings.done(marks)
            with span(self._timings, STEP_SPAN):
                result = self._tail.step(work, output, started_us)
            self._hand(result)
            return
        payload = self._codec.encode_rows(output.hidden, output.taps, plan)
        if marks is not None:
            marks.completion = self._backend.completion()
            marks.handed = stamp_us(self._clock)
        residence = Residence(arrival_us=work.arrival_us, started_us=started_us)
        frame = Outgoing(plan=plan, payload=payload, stamps=work.stamps, residence=residence, marks=marks)
        self._outboxes[plan.operation].put(frame, halt)

    def _dropped(self, work: Work) -> None:
        """Settle the timing marks of a frame the stage dropped on purpose, which has no timing event."""
        if work.marks is not None and self._timings is not None:
            self._timings.drop()

    def _hand(self, result: RoundResult) -> None:
        """Give a round's result to the coordinator's loop, from the worker thread."""
        if self._loop is None:
            raise NotServingError
        self._loop.call_soon_threadsafe(self._results.put_nowait, result)


async def _in_thread(
    loop: asyncio.AbstractEventLoop,
    executor: ThreadPoolExecutor,
    part: Callable[[threading.Event], None],
    halt: threading.Event,
) -> None:
    """Run one thread's body in the executor, in a copy of this task's context; set `halt` however it ends."""
    try:
        context = contextvars.copy_context()
        await loop.run_in_executor(executor, lambda: context.run(part, halt))
    finally:
        halt.set()
