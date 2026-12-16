"""The frame timings (TIMING-1) are six durations for every frame a test ring's stage handles, one
`stage.frame.timing` event a stage and a plan in the stage's event record, so the driver can divide a ring's round into
each stage's parts and, by what is left, its hops.

Precedent: the frame digest record (`frames.digests`), whose writer thread and bounded queue this keeps. The v1 stamps
alone can't give the six durations, since they carry each stage's own clock and stamp the departure before the encode
and the credit wait, so they cannot tell a hop from the time a stage spends framing and queueing. The event's fields
are the ones the benchmark driver's attribution reads (BENCH-12): the round's key (`ring_epoch`, `fencing_token`,
`plan_id`) and `receive_us`, `queue_us`, `compute_us`, `encode_us`, `credit_wait_us` and `egress_us`, then `priority`,
`first_us` and `last_us` (the stamp values that bound the six) and `received_bytes` and `sent_bytes`. Each frame's
threads write its marks (`FrameMarks`) in turn on the stage's monotonic clock, as stamp values (`stamp_us`,
microseconds, low 32 bits), and its last thread hands them to the record, which takes no lock and never waits; the
writer thread works out the durations and emits the events, so the sink's file never holds a hop.

A frame a stage relays has every mark, in this order: `arrival` as its link delivered it, `queued` once the codec took
it and before the run queue, `started` when the worker began it, `handed` before the outbox, `taken` when the egress
took it, `computed` once the device has finished the work the worker issued for it
(`ExecutionBackendPort.completion`), `headed` once the frame's head is encoded, `credited` once the transport lent a
send buffer, which waits for the successor's credit, `written` once the frame is in that buffer, and `sent` just before
the transport takes the buffer, after the digest and payload records' own work. The six partition the stage's time
from `arrival` to `sent`:

- `receive_us`: `queued - arrival`, the codec's checks and the records' own work on the ingress;
- `queue_us`: `(started - queued) + (taken - handed)`, the waits in the run queue and in the outbox;
- `compute_us`: `(handed - started) + (computed - taken)`, the worker's work and the device's after the egress took
  it, so the device's work while the frame waits in the outbox counts as queue;
- `encode_us`: `(headed - computed) + (written - credited)`, the head and the rows' copy into the send buffer;
- `credit_wait_us`: `credited - headed`, the wait for a send buffer under the successor's credit;
- `egress_us`: `sent - written`, the records' work between the write and the hand-over to the transport; the send
  call and the transport's write belong to the hop, since the successor may be reading the frame from the call on, so
  no part of one stage overlaps the next stage's.

The tail's event joins the two frames of its round. The plan the coordinator issues starts at `handed`, when the
coordinator gives it to the egress, and gives the round's queue in the outbox, encode, credit wait and egress; the
frame the tail ends gives the receive, the run queue and the compute, which ends once the device has finished the
frame's layers, before the tail's step, whose verify and draft the round record times. Its `first_us` is the plan's
hand-over and its `last_us` the end of the layers, so the coordinator's own time and the step lie outside the six.

A frame that finds TIMING_QUEUE_LINES frames already waiting is not recorded. At its close the record waits up to
TIMING_DRAIN_S for the writer and then emits `stage.frame.timings.ended` with `lost_count`, every frame the stage
opened marks for and neither recorded nor dropped (`drop`, a frame the fence or the pool refused): one the queue had no
room for, one the stage stopped before sending, or a tail's frame whose other half never came. A close whose writer
failed or could not drain raises `TimingRecordError`. The events exist only on a test ring's stage started with
`--profile`, and a stage without it reads no clock beyond its header stamps. No event holds a token id, a row or any
request text.
"""

import contextvars
import itertools
import threading
import weakref
from collections import deque
from collections.abc import Callable
from contextlib import AbstractContextManager
from dataclasses import dataclass
from enum import StrEnum
from typing import Final, Literal

from pluralis.contracts.limits import CLOCK32_MAX
from pluralis.contracts.plan import Plan
from pluralis.engine.config import TIMING_DRAIN_S, TIMING_QUEUE_LINES, WAIT_POLL_S
from pluralis.engine.ports import Completion
from pluralis.telemetry.catalog import EventName
from pluralis.telemetry.sink import Sink

type Priority = Literal["decode", "prefill"]
# why: the six durations' fields, in the order the event names them
PARTS: Final = ("receive_us", "queue_us", "compute_us", "encode_us", "credit_wait_us", "egress_us")


class Kind(StrEnum):
    """What the stage did with the frame: relayed it to its successor, ended it at the tail's step, or issued it as
    the coordinator's plan."""

    RELAYED = "relayed"
    ENDED = "ended"
    ISSUED = "issued"


class TimingRecordError(RuntimeError):
    """A frame timing record whose writer failed, or could not emit its waiting frames within its drain bound of the
    record's close, so the stage's record has no end event for its timings."""

    def __init__(self, *, drain_s: float | None = None) -> None:
        lost = "lost its writer, whose error is in the stage's log"
        why = lost if drain_s is None else f"took no frame for {drain_s} s"
        super().__init__(f"the frame timing record {why}, so it has no end event")


@dataclass(slots=True, kw_only=True)
class FrameMarks:
    """One frame's marks as stamp values, written by its threads in turn: the ingress and the worker before they
    hand the frame on, the egress before it hands the marks to the record. A frame with no work on the device has
    `computed` at `taken`."""

    kind: Kind
    priority: Priority
    plan: Plan
    arrival: int
    received_bytes: int = 0
    queued: int = 0
    started: int = 0
    handed: int = 0
    completion: Completion | None = None
    taken: int = 0
    computed: int = 0
    headed: int = 0
    credited: int = 0
    written: int = 0
    sent: int = 0
    sent_bytes: int = 0


class _Writer:
    """The record's writer thread and what it shares with the frame threads: the queue they append to, the counts of
    frames opened and dropped, and the close's signal. It holds no reference to the record, so a record never closed
    is still collected."""

    def __init__(self, sink: Sink) -> None:
        self.sink = sink
        self.marks: deque[FrameMarks] = deque()
        self.opened = itertools.count()
        self.dropped = itertools.count()
        self.closing = threading.Event()
        self.ended = False
        # why: the tail's frames of one round, kept until the other half arrives, at most TIMING_QUEUE_LINES of them;
        # the writer thread alone reads it
        self.halves: dict[tuple[int, int, int], FrameMarks] = {}
        self.thread = threading.Thread(target=self.run, name="frame-timings", daemon=True)

    def start(self) -> None:
        """Start the thread in a copy of the caller's context, so its events carry the correlation ids bound there."""
        context = contextvars.copy_context()
        self.thread = threading.Thread(target=context.run, args=(self.run,), name="frame-timings", daemon=True)
        self.thread.start()

    def run(self) -> None:
        """Emit the waiting frames' events, looking again every WAIT_POLL_S, until the close's signal finds the queue
        empty; then emit the end event with the frames never recorded."""
        recorded = 0
        while not (self.closing.is_set() and not self.marks):
            while self.marks:
                recorded += self._emit(self.marks.popleft())
            self.closing.wait(WAIT_POLL_S.value)
        lost = next(self.opened) - next(self.dropped) - recorded
        self.sink.emit(EventName.STAGE_FRAME_TIMINGS_ENDED, lost_count=lost)
        self.ended = True

    def _emit(self, marks: FrameMarks) -> int:
        """Emit the event `marks` completes and return the frames it recorded: one for a relayed frame, both for the
        tail's two halves of a round once the second arrives, and none while the first waits for it."""
        if marks.kind is Kind.RELAYED:
            self.sink.emit(EventName.STAGE_FRAME_TIMING, **fields(marks, marks))
            return 1
        plan = marks.plan
        key = (plan.ring_epoch, plan.fencing_token, plan.plan_id)
        other = self.halves.pop(key, None)
        if other is None:
            if len(self.halves) >= TIMING_QUEUE_LINES.value:
                # why: the oldest waiting half's partner is past any queue the stage still holds, so it is lost
                del self.halves[next(iter(self.halves))]
            self.halves[key] = marks
            return 0
        issued, ended = (marks, other) if marks.kind is Kind.ISSUED else (other, marks)
        self.sink.emit(EventName.STAGE_FRAME_TIMING, **fields(ended, issued))
        return 2


class FrameTimings:
    """Emits one `stage.frame.timing` event a frame through `sink`, from the record's own writer thread until `close`,
    which the engine calls once its threads have stopped and which waits `drain_s` for the writer; a record never
    closed has its writer told to end when it is collected. `open`, `drop` and `done` are safe to call from every
    frame thread at once. `annotate` opens the backend's profiler ranges (`ExecutionBackendPort.annotate`), which the
    stage's threads open around each frame's steps through `span`."""

    def __init__(
        self,
        sink: Sink,
        annotate: Callable[[str], AbstractContextManager[None]],
        *,
        drain_s: float = TIMING_DRAIN_S.value,
    ) -> None:
        self._annotate = annotate
        self._drain_s = drain_s
        self._writer = _Writer(sink)
        weakref.finalize(self, self._writer.closing.set)

    def start(self) -> None:
        """Start the writer in the caller's context, which the engine's serve gives it, so every event carries the
        ring's correlation ids; a record never started emits nothing and closes at once."""
        self._writer.start()

    def open(self, kind: Kind, priority: Priority, plan: Plan, arrival: int, received_bytes: int = 0) -> FrameMarks:
        """New marks for a frame the stage now handles, counted until `done` or `drop` settles them."""
        next(self._writer.opened)
        return FrameMarks(kind=kind, priority=priority, plan=plan, arrival=arrival, received_bytes=received_bytes)

    def drop(self) -> None:
        """Settle a frame the stage dropped on purpose, at its fence or by the pool's refusal, which has no event."""
        next(self._writer.dropped)

    def done(self, marks: FrameMarks) -> None:
        """Queue a frame's marks once its last thread has written them, or leave the frame unrecorded, and so lost,
        when TIMING_QUEUE_LINES frames already wait; nothing here takes a lock or waits."""
        if len(self._writer.marks) < TIMING_QUEUE_LINES.value:
            self._writer.marks.append(marks)

    def span(self, name: str) -> AbstractContextManager[None]:
        """The profiler range `name` around one step of a frame, on the calling thread."""
        return self._annotate(name)

    def close(self) -> None:
        """Signal the writer, wait up to the record's `drain_s` for it to emit every waiting frame and the end event,
        and raise `TimingRecordError` when it failed or is still emitting; a second call checks the same again."""
        writer = self._writer
        writer.closing.set()
        if writer.thread.ident is None:
            return
        writer.thread.join(self._drain_s)
        if writer.thread.is_alive():
            raise TimingRecordError(drain_s=self._drain_s)
        if not writer.ended:
            raise TimingRecordError


def fields(ingress: FrameMarks, egress: FrameMarks) -> dict[str, str | int]:
    """The event's fields from the frame the stage received (`ingress`) and the frame it sent (`egress`), one frame
    for a relayed one and the tail's two halves of a round: the ended frame and the issued plan."""
    relayed = ingress is egress
    plan = ingress.plan
    run_queue = _since(ingress.queued, ingress.started)
    worker = _since(ingress.started, ingress.handed)
    return {
        "ring_epoch": plan.ring_epoch,
        "fencing_token": plan.fencing_token,
        "plan_id": plan.plan_id,
        "priority": ingress.priority,
        "first_us": ingress.arrival if relayed else egress.handed,
        "last_us": egress.sent if relayed else ingress.handed,
        "receive_us": _since(ingress.arrival, ingress.queued),
        "queue_us": run_queue + _since(egress.handed, egress.taken),
        "compute_us": worker + _since(egress.taken, egress.computed),
        "encode_us": _since(egress.computed, egress.headed) + _since(egress.credited, egress.written),
        "credit_wait_us": _since(egress.headed, egress.credited),
        "egress_us": _since(egress.written, egress.sent),
        "received_bytes": ingress.received_bytes,
        "sent_bytes": egress.sent_bytes,
    }


def _since(earlier: int, later: int) -> int:
    """Microseconds from one stamp value to a later one, modulo 2^32, as `pluralis.contracts.stamps` subtracts."""
    return (later - earlier) & CLOCK32_MAX
