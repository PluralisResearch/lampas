"""The coordinator role on the tail: admitted sessions in, plans to the ring, results applied, tokens delivered, rounds
recorded.

The coordinator issues a chunk, reads the tail's reply, commits what it accepts, streams the delta and issues the
next. Precedent: vLLM v1's `update_from_output`, which applies a step's
sampled tokens to each request, stops a request at its stop token or token limit and drops the tokens after the stop.
Every result is checked before anything changes. Its ring epoch, its fencing token and its plan id must name a plan
this coordinator has in flight, and its rows must match the plan's sessions and epochs. A result that fails either
check is dropped with `coordinator.result.dropped` and its reason; a result for a session that ended while its plan
flew retires the plan and changes nothing else. A result that passes is applied row by row through the stop rule
(`sampling.stop.cut`, the rule the tail drafts by), the applied tokens delivered, the round recorded, and the next plan
issued. A prompt chunk's result applies only where the session's applied prompt ends; any other is a broken invariant
(`PromptOrderError`), which fails the role. The scheduling also runs each time a frame leaves the prefill outbox, so a
prompt chunk held back for want of room goes as soon as there is room. The role runs on the asyncio loop alone, so its
table needs no lock: the endpoint's calls, the results and the scheduling all run there. The role issues no plan before
it serves: a session admitted before then waits in the queue, and its first plan is issued as the role begins serving,
so no plan's deadline runs while a held stage waits for its go. While plans fly, the oldest one's result must come back
within `RESULT_DEADLINE_S` of its issue or the ring is stalled and the role fails, which fails the process. Once the
oldest plan in flight passes `STALL_NOTICE_S`, a tenth of that, the role records `engine.ring.stalled` once, and
`engine.ring.resumed` with the stall's length once every plan in flight is younger than the notice again, so the
records show a stalled ring minutes before the bound ends it. When the role stops serving, at its stop event or when
the engine stops on a closed link, or is stopped before it serves (`stop`, a held stage that ended before its go), it
is stopped for good, whatever is still queued or in flight: every open stream ends with `CoordinatorStoppedError`, the
endpoint refuses each later request, a cancel changes nothing, since no reader is left to finish a stream, and the
round records' file is closed, since no result is applied after the stop. Left out: several sessions in one plan,
applied row by row, and a restarted incarnation's higher fencing token.
"""

import asyncio
from enum import StrEnum
from typing import Final

from pluralis.contracts.limits import CLOCK32_MAX
from pluralis.contracts.plan import Operation, Plan, SessionRef
from pluralis.engine.config import RESULT_DEADLINE_S, STALL_NOTICE_S
from pluralis.engine.coordinator.delivery import Delivery, FinishReason, SessionHandle
from pluralis.engine.coordinator.records import RoundRecorder
from pluralis.engine.coordinator.scheduler import Scheduler
from pluralis.engine.coordinator.session import Session, SessionState, SessionTable
from pluralis.engine.executor import ExecutorPort, RoundResult, RowResult, SessionPolicy
from pluralis.engine.ports import ClockPort
from pluralis.engine.sampling.stop import cut
from pluralis.telemetry.catalog import EventName
from pluralis.telemetry.sink import Sink

_NS_PER_US: Final = 1_000
_MS_PER_S: Final = 1_000
# units: thousandths, the unit of the profile's sampling values and of the admitted event's
_MILLI: Final = 1_000
# why: a session is placed once; a heal would move it to the next epoch
_FIRST_SESSION_EPOCH: Final = 1


class PromptOrderError(RuntimeError):
    """A prompt chunk's result that doesn't start where the session's applied prompt ends. Every stage runs a session's
    chunks in the order they were issued and the tail's results reach the coordinator in the order it computed them,
    so this is a broken invariant, and the role fails rather than move the prompt past a gap."""

    def __init__(self, session_id: str, start: int, prefilled: int) -> None:
        super().__init__(f"session {session_id!r}: a prompt chunk from {start} came back with {prefilled} applied")


class DropReason(StrEnum):
    """Why the coordinator dropped a result."""

    RING_EPOCH = "ring_epoch"
    FENCING_TOKEN = "fencing_token"  # noqa: S105  # why: a drop reason, not a credential
    UNKNOWN_PLAN = "unknown_plan"
    ROW_MISMATCH = "row_mismatch"
    SESSION_ENDED = "session_ended"


def stamp_us(clock: ClockPort) -> int:
    """A stamp value on the tail's clock, as every stage stamps a frame. It holds the low 32 bits of the monotonic
    clock in microseconds (`pluralis.contracts.stamps`)."""
    return (clock.monotonic_ns() // _NS_PER_US) & CLOCK32_MAX


class CoordinatorRole:
    """The coordinator of one ring epoch: its sessions, its plans in flight, delivery and the round records."""

    def __init__(
        self, *, executor: ExecutorPort, scheduler: Scheduler, recorder: RoundRecorder, sink: Sink, clock: ClockPort
    ) -> None:
        self._executor = executor
        self._scheduler = scheduler
        self._recorder = recorder
        self._sink = sink
        self._clock = clock
        self._table = SessionTable()
        self._delivery = Delivery()
        self._issued_us: dict[int, int] = {}
        self._issued_at: dict[int, float] = {}
        self._next_session = 1
        self._watch: asyncio.Timeout | None = None
        self._notice: asyncio.TimerHandle | None = None
        self._stalled_at: float | None = None
        self._serving = False
        self._stopped = False

    @property
    def in_flight(self) -> tuple[Plan, ...]:
        """The plans issued whose results have not come back, oldest first."""
        return tuple(self._table.in_flight.values())

    @property
    def serving(self) -> bool:
        """Whether the role serves, from the start of `serve` until it stops; only a serving role issues plans."""
        return self._serving

    @property
    def stopped(self) -> bool:
        """Whether the role has stopped serving, which is for good; before `serve` begins it admits, as it does while
        serving."""
        return self._stopped

    async def serve(self, stop: asyncio.Event) -> None:
        """Issue the first plans of the sessions admitted before it, then apply the ring's results and issue the
        prompt chunks held back for want of room as room comes, until `stop` is set; then the role stops."""
        self._serving = True
        try:
            self._schedule()
            async with asyncio.TaskGroup() as group:
                reader = group.create_task(self._read())
                refill = group.create_task(self._refill())
                await stop.wait()
                reader.cancel()
                refill.cancel()
        finally:
            self.stop()

    def stop(self) -> None:
        """Stop the role for good, at the end of `serve` or in its place when the role never served: every open
        session's stream ends with `CoordinatorStoppedError` and the round records' file closes. A second stop does
        nothing."""
        self._serving = False
        self._stopped = True
        if self._notice is not None:
            self._notice.cancel()
            self._notice = None
        self._delivery.stop()
        self._recorder.close()

    def admit(self, prompt: tuple[int, ...], policy: SessionPolicy) -> SessionHandle:
        """Admit a request the endpoint checked, at the back of the queue, with `session.request.admitted`; its first
        plan is issued at once when the role serves and the ring is idle."""
        ref = SessionRef(session_id=f"s-{self._next_session}", session_epoch=_FIRST_SESSION_EPOCH)
        self._next_session += 1
        self._table.add(Session(ref=ref, policy=policy, prompt=prompt))
        handle = self._delivery.open(ref)
        with self._sink.scope(session_id=ref.session_id):
            self._sink.emit(
                EventName.SESSION_REQUEST_ADMITTED,
                seed_hex=f"{policy.seed:016x}",
                namespace=policy.namespace,
                temperature_milli=round(policy.params.temperature * _MILLI),
                top_p_milli=round(policy.params.top_p * _MILLI),
                drafting_rule=policy.drafting_rule.value,
                draft_length=policy.draft_length,
                prompt_count=policy.prompt_length,
                max_new_tokens=policy.max_new_tokens,
                stop_count=len(policy.stop_token_ids),
                admitted_us=stamp_us(self._clock),
            )
        self._schedule()
        return handle

    def cancel(self, session_id: str) -> None:
        """End a session for its client. Nothing more is delivered, and its stream ends `cancelled`. A session that has
        ended, or that the coordinator does not hold, is left as it is, and so is every session once the role has
        stopped, whose stream the stop ended."""
        session = self._table.get(session_id)
        if self._stopped or session is None or session.state is SessionState.ENDED:
            return
        self._end(session, FinishReason.CANCELLED)
        self._schedule()

    def complete(self, result: RoundResult) -> None:
        """Apply a result the executor returned, or drop it when its identity is stale; then issue the next plan."""
        plan_id = result.plan.plan_id
        reason = self._stale(result)
        if reason is not None:
            self._sink.emit(EventName.COORDINATOR_RESULT_DROPPED, plan_id=plan_id, reason=reason.value)
            if reason is not DropReason.SESSION_ENDED:
                return
            self._retire(plan_id)
            self._schedule()
            return
        completed_us = stamp_us(self._clock)
        issued_us = self._retire(plan_id)
        applied = tuple(self._apply(row, result.plan.operation) for row in result.rows)
        if result.rows:
            self._recorder.write(result, applied, issued_us, completed_us)
        self._schedule()

    def _stale(self, result: RoundResult) -> DropReason | None:
        """Why the result is not one of this coordinator's plans in flight, row for row, or None."""
        plan = result.plan
        if plan.ring_epoch != self._scheduler.ring_epoch:
            return DropReason.RING_EPOCH
        if plan.fencing_token != self._scheduler.fencing_token:
            return DropReason.FENCING_TOKEN
        sent = self._table.in_flight.get(plan.plan_id)
        if sent is None:
            return DropReason.UNKNOWN_PLAN
        sessions = [(row.session_id, row.session_epoch) for row in sent.rows]
        if [(row.session.session_id, row.session.session_epoch) for row in result.rows] != sessions:
            return DropReason.ROW_MISMATCH
        live = (self._table.session(row.session.session_id).state is SessionState.ACTIVE for row in result.rows)
        return None if all(live) else DropReason.SESSION_ENDED

    def _apply(self, row: RowResult, operation: Operation) -> int:
        """Apply one row. It covers a prompt chunk's progress, the committed tokens through the stop rule, delivered,
        and the next block, and returns the count applied."""
        session = self._table.session(row.session.session_id)
        policy = session.policy
        if operation is Operation.PREFILL:
            if row.start_position != session.prefilled:
                raise PromptOrderError(session.ref.session_id, row.start_position, session.prefilled)
            session.prefilled = row.start_position + row.position_count
        ending = cut(
            row.committed,
            committed_count=len(session.committed),
            max_new_tokens=policy.max_new_tokens,
            stop_token_ids=policy.stop_token_ids,
        )
        session.committed.extend(ending.applied)
        self._delivery.deliver(session.ref.session_id, ending.applied)
        session.next_drafts = row.next_drafts
        if ending.reason is not None:
            self._end(session, FinishReason(ending.reason.value))
        return len(ending.applied)

    def _end(self, session: Session, reason: FinishReason) -> None:
        """End a session. Its stream closes with `reason`, `session.request.finished` records it, and the tail is told
        when the session reached it."""
        self._delivery.finish(session.ref.session_id, reason)
        with self._sink.scope(session_id=session.ref.session_id):
            self._sink.emit(
                EventName.SESSION_REQUEST_FINISHED,
                reason=reason.value,
                prompt_count=len(session.prompt),
                committed_count=len(session.committed),
            )
        if session.reserved:
            self._executor.cancel(session.ref)
        self._table.end(session)

    def _schedule(self) -> None:
        """Issue every plan the scheduler gives now, reserving a session on the tail before its first plan; nothing
        before the role serves."""
        if not self._serving:
            return
        while plans := self._scheduler.next_plans(self._table, room=self._executor.has_room(Operation.PREFILL)):
            self._submit(plans)

    def _submit(self, plans: list[Plan]) -> None:
        """Submit `plans`, reserving a session on the tail before its first plan."""
        for plan in plans:
            for row in plan.rows:
                session = self._table.session(row.session_id)
                if not session.reserved:
                    self._executor.reserve(session.ref, session.policy)
                    session.reserved = True
            self._issued_us[plan.plan_id] = stamp_us(self._clock)
            self._issued_at[plan.plan_id] = asyncio.get_running_loop().time()
            self._executor.submit_plan(plan)
            self._arm()
        self._time_notice()

    def _retire(self, plan_id: int) -> int:
        """Take a plan out of flight and return the stamp of its issue."""
        self._table.retire(plan_id)
        del self._issued_at[plan_id]
        self._time_notice()
        return self._issued_us.pop(plan_id)

    def _time_notice(self) -> None:
        """Time the stall notice for the oldest plan in flight. While the ring is stalled, record its resume instead,
        once every plan in flight is younger than the notice, the stall's length counted from the issue of the plan
        that stalled."""
        if self._notice is not None:
            self._notice.cancel()
            self._notice = None
        loop = asyncio.get_running_loop()
        oldest = min(self._issued_at.values(), default=None)
        if self._stalled_at is not None:
            if oldest is not None and loop.time() - oldest >= STALL_NOTICE_S.value:
                return
            stalled_ms = round((loop.time() - self._stalled_at) * _MS_PER_S)
            self._sink.emit(EventName.ENGINE_RING_RESUMED, stalled_ms=stalled_ms)
            self._stalled_at = None
        if oldest is not None and self._serving:
            self._notice = loop.call_at(oldest + STALL_NOTICE_S.value, self._stalled, oldest)

    def _stalled(self, issued_at: float) -> None:
        """Record that the plan issued at loop time `issued_at`, still the oldest in flight, passed the notice."""
        self._notice = None
        self._stalled_at = issued_at
        self._sink.emit(
            EventName.ENGINE_RING_STALLED,
            waited_ms=round((asyncio.get_running_loop().time() - issued_at) * _MS_PER_S),
            deadline_ms=round(RESULT_DEADLINE_S.value * _MS_PER_S),
            in_flight_count=len(self._issued_at),
        )

    def _deadline(self) -> float | None:
        """The loop time by which the oldest plan in flight must be back, or None with nothing in flight."""
        return min(self._issued_at.values()) + RESULT_DEADLINE_S.value if self._issued_at else None

    def _arm(self) -> None:
        """Give the reader's wait the deadline of a plan issued while it waited with none."""
        if self._watch is not None and self._watch.when() is None:
            self._watch.reschedule(self._deadline())

    async def _refill(self) -> None:
        """Schedule again each time a frame leaves the prefill outbox, so a prompt's chunks that `has_room` held back
        go while its first chunks are still on their way round, not only once a result comes back."""
        # why: the wakeups last as long as the ring serves; `serve` cancels this task at its stop
        while True:
            await self._executor.wait_for_room()
            self._schedule()

    async def _read(self) -> None:
        """Apply each result as it arrives; `TimeoutError` when a plan in flight outlives `RESULT_DEADLINE_S`. The
        role holds the reader's wait only while the reader waits, and the reader's frame never holds it. The wait holds
        the reader's task, the task keeps the `CancelledError` that `serve` ends it with, and the error's traceback
        holds this frame, so a wait held by either would close a reference cycle that keeps the role alive, with every
        tensor of the stage its executor runs, until the cycle collector runs."""
        results = aiter(self._executor.results())
        # why: the results last as long as the ring serves; `serve` cancels this task at its stop
        while True:
            try:
                async with asyncio.timeout_at(self._deadline()) as self._watch:
                    result = await anext(results)
            finally:
                self._watch = None
            self.complete(result)
