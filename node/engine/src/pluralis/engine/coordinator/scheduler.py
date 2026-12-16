"""The scheduler picks the next plan. It keeps one active session at a time, and one plan in flight except while a
prompt lasts, when up to `pipeline_depth` of its chunks fly together, so the head computes chunk n + 1 while the body
computes chunk n.

Precedent: vLLM v1's `Scheduler.schedule`, which builds one `SchedulerOutput` per step from the running requests'
chunked prefill and decode work and lists the finished requests whose state the workers free
(`vllm/v1/core/sched/scheduler.py`). A decode chunk is the anchor, with its drafts after it, and its `start` is the
rewind point. With no plan in flight, the next plan is the
active session's next prompt chunk of at most `prefill_chunk_positions` positions while its prompt lasts, then its
decode row [x_n, d_1, ..., d_K'] at the anchor n, the newest committed token. Requests wait first in, first out. A
session that ended is named in `released_sessions` of the first plan issued once none of its plans is in flight, or in
a plan that only releases when nothing else waits, so no stage frees a session's state before the session's last frame
has passed it. While chunks fly, the next chunk goes only beside chunks of the same prompt, in position order from the
session's issued cursor, and only when the prefill outbox has a free frame, so issuing never waits; every stage then
runs a session's chunks in that order, since each link carries the prefill stream in order and each stage's run queue
is first in first out, and the state pool refuses a gap. A session's first decode row waits for its last chunk's
result, the first token. Each row marks its last positions whose drafter taps a draft reads (`tap_count`), from the
drafter's window, so a frame carries no taps the drafter never reads. Plan ids come from one counter that starts at 1,
and the fencing token is 1 for the coordinator's first incarnation. Left out: several active sessions, the reservation
scheduler and ageing.
"""

from typing import Final

from pluralis.contracts.plan import Operation, Plan, PlanRow, SessionRef
from pluralis.contracts.profile import ExecutionProfile
from pluralis.engine.coordinator.session import Session, SessionTable
from pluralis.engine.executor import SessionPolicy

# why: one coordinator incarnation runs per epoch; a restarted coordinator would take the next token
FENCING_TOKEN: Final = 1


def pipeline_depth(stages: int) -> int:
    """The most prompt chunks of one session in flight at once on a ring of `stages` stages: one computing on each
    stage and one waiting at the head, which keeps every stage busy; more would only queue."""
    return stages + 1


def tap_count(
    policy: SessionPolicy, operation: Operation, start_position: int, position_count: int, window: int | None
) -> int:
    """How many of a row's last positions a draft reads the taps of: none for a session the tail drafts nothing for,
    every position of a decode row or where the drafter reads every committed position, and otherwise a prompt
    chunk's positions at or past the prompt's length less the drafter's window."""
    if not policy.drafts:
        return 0
    if operation is Operation.DECODE or window is None:
        return position_count
    return min(position_count, max(0, start_position + position_count - (policy.prompt_length - window)))


class Scheduler:
    """The plans of one coordinator incarnation in one ring epoch, numbered from 1, with at most `depth` prompt chunks
    of the active session in flight at once (`pipeline_depth`). `tap_window` is the tail's drafter's `window`."""

    def __init__(self, profile: ExecutionProfile, *, ring_epoch: int, depth: int, tap_window: int | None) -> None:
        self._chunk = profile.prefill_chunk_positions
        self._ring_epoch = ring_epoch
        self._depth = depth
        self._tap_window = tap_window
        self._next_plan_id = 1

    @property
    def ring_epoch(self) -> int:
        """The ring epoch every plan of this scheduler names."""
        return self._ring_epoch

    @property
    def fencing_token(self) -> int:
        """The fencing token every plan of this scheduler names."""
        return FENCING_TOKEN

    def next_plans(self, table: SessionTable, *, room: bool) -> list[Plan]:
        """The plans to issue now, recorded in the table as in flight. With nothing in flight, the active session's
        next row with every release that may go, or a plan that only releases. With plans in flight, only the active
        session's next prompt chunk, while every plan in flight is one of its prompt chunks, fewer than the depth fly
        and `room` says the prefill outbox takes a frame without waiting; nothing else, so a decode row never flies
        beside its own prompt and an ended session's plans come back before another session starts."""
        if table.in_flight:
            return self._next_chunk(table) if room else []
        released = tuple(session.ref for session in table.awaiting_release())
        active = table.active()
        rows: tuple[PlanRow, ...] = ()
        # why: a plan that only releases travels at decode priority (pluralis.contracts.plan)
        operation = Operation.DECODE
        if active is not None:
            row, operation = self._next_row(active)
            rows = (row,)
        if not rows and not released:
            return []
        return [self._issue(table, operation, rows, released)]

    def _next_chunk(self, table: SessionTable) -> list[Plan]:
        """The active session's next prompt chunk beside the chunks of it in flight, or none."""
        flying = table.in_flight.values()
        active = table.current()
        if active is None or active.issued >= len(active.prompt) or len(flying) >= self._depth:
            return []
        if any(plan.operation is not Operation.PREFILL for plan in flying):
            return []
        if any(row.session_id != active.ref.session_id for plan in flying for row in plan.rows):
            return []
        row, operation = self._next_row(active)
        return [self._issue(table, operation, (row,), ())]

    def _issue(
        self, table: SessionTable, operation: Operation, rows: tuple[PlanRow, ...], released: tuple[SessionRef, ...]
    ) -> Plan:
        plan = Plan(
            ring_epoch=self._ring_epoch,
            fencing_token=FENCING_TOKEN,
            plan_id=self._next_plan_id,
            operation=operation,
            rows=rows,
            released_sessions=released,
        )
        self._next_plan_id += 1
        table.issue(plan)
        return plan

    def _next_row(self, session: Session) -> tuple[PlanRow, Operation]:
        """The session's next prompt chunk while its prompt lasts, then its decode row at the anchor."""
        ref, prompt = session.ref, session.prompt
        if session.issued < len(prompt):
            chunk = prompt[session.issued : session.issued + self._chunk]
            row = PlanRow(
                session_id=ref.session_id,
                session_epoch=ref.session_epoch,
                start_position=session.issued,
                position_count=len(chunk),
                tap_count=tap_count(session.policy, Operation.PREFILL, session.issued, len(chunk), self._tap_window),
                token_ids=chunk,
            )
            session.issued += len(chunk)
            return row, Operation.PREFILL
        tokens = (session.committed[-1], *session.next_drafts)
        row = PlanRow(
            session_id=ref.session_id,
            session_epoch=ref.session_epoch,
            start_position=session.anchor,
            position_count=len(tokens),
            tap_count=tap_count(session.policy, Operation.DECODE, session.anchor, len(tokens), self._tap_window),
            token_ids=tokens,
        )
        return row, Operation.DECODE
