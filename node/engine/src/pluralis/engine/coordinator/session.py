"""This module defines the coordinator's sessions, each request from admission to its release on every stage, and the
table that keeps them with the plans in flight.

Precedent: vLLM v1's `Request`, whose status runs from waiting to running to finished and which carries its prompt,
its output tokens and its sampling parameters, and its scheduler's `finished_req_ids`, the requests whose state every
worker frees next (`vllm/v1/request.py`, `vllm/v1/core/sched/scheduler.py`). A session holds its request's policy (the
draw seed and namespace, the sampling values, the limit and the stop tokens), its prompt, how much of the prompt the
ring has computed, the tokens it has committed and the drafts of its next block, and where it is in its life: queued,
active, then ended while its release travels the ring. The table keeps the sessions by id, the queue of requests in
admission order and the plans in flight by plan id; the scheduler decides, the role applies results. Left out: a
bound on the queue, which admission control would bring with many sessions, and preemption.
"""

from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum

from pluralis.contracts.plan import Plan, SessionRef
from pluralis.engine.executor import SessionPolicy


class SessionState(StrEnum):
    """Where a session is: waiting for the ring, being served, or ended and waiting for its release."""

    QUEUED = "queued"
    ACTIVE = "active"
    ENDED = "ended"


class UnknownSessionError(KeyError):
    """A session id that the table does not hold but the coordinator's own records name. Raising it means an invariant
    is broken."""

    def __init__(self, session_id: str) -> None:
        super().__init__(f"the coordinator holds no session {session_id!r}")


@dataclass(slots=True, kw_only=True)
class Session:
    """One request on the coordinator, from admission until every stage has freed its state."""

    ref: SessionRef
    policy: SessionPolicy
    prompt: tuple[int, ...]
    state: SessionState = SessionState.QUEUED
    issued: int = 0
    prefilled: int = 0
    committed: list[int] = field(default_factory=list[int])
    next_drafts: tuple[int, ...] = ()
    reserved: bool = False
    release_sent: bool = False

    @property
    def anchor(self) -> int:
        """The position of the newest committed token. It is the prompt's length plus the committed count, less one."""
        return len(self.prompt) + len(self.committed) - 1


class SessionTable:
    """The sessions by id, the queue of admitted requests, at most one active session, and the plans in flight."""

    def __init__(self) -> None:
        self._sessions: dict[str, Session] = {}
        self._queue: deque[str] = deque()
        self._active: str | None = None
        self._in_flight: dict[int, Plan] = {}

    @property
    def in_flight(self) -> Mapping[int, Plan]:
        """The plans issued and not yet back, by plan id."""
        return self._in_flight

    def add(self, session: Session) -> None:
        """Admit a session at the back of the queue."""
        self._sessions[session.ref.session_id] = session
        self._queue.append(session.ref.session_id)

    def get(self, session_id: str) -> Session | None:
        """The session, or None once it is released or when the table never held it."""
        return self._sessions.get(session_id)

    def session(self, session_id: str) -> Session:
        """The session the coordinator's own records name; `UnknownSessionError` when the table does not hold it."""
        held = self._sessions.get(session_id)
        if held is None:
            raise UnknownSessionError(session_id)
        return held

    def current(self) -> Session | None:
        """The session being served, or None; unlike `active`, it never makes a queued session active."""
        return None if self._active is None else self._sessions[self._active]

    def active(self) -> Session | None:
        """The session being served, or the oldest queued one, made active, when none is; None when none waits."""
        if self._active is None and self._queue:
            self._active = self._queue.popleft()
            self._sessions[self._active].state = SessionState.ACTIVE
        return None if self._active is None else self._sessions[self._active]

    def end(self, session: Session) -> None:
        """End a session; it waits for its release, or leaves at once when it never reached the ring."""
        if session.state is SessionState.QUEUED:
            self._queue.remove(session.ref.session_id)
            del self._sessions[session.ref.session_id]
            return
        session.state = SessionState.ENDED
        if self._active == session.ref.session_id:
            self._active = None

    def awaiting_release(self) -> tuple[Session, ...]:
        """The ended sessions whose release has not been sent and which have no plan in flight."""
        flying = {row.session_id for plan in self._in_flight.values() for row in plan.rows}
        return tuple(
            session
            for session in self._sessions.values()
            if session.state is SessionState.ENDED
            and not session.release_sent
            and session.ref.session_id not in flying
        )

    def issue(self, plan: Plan) -> None:
        """Record a plan as in flight, with the releases it carries sent."""
        self._in_flight[plan.plan_id] = plan
        for released in plan.released_sessions:
            self.session(released.session_id).release_sent = True

    def retire(self, plan_id: int) -> Plan:
        """The plan that came back, no longer in flight; the sessions it released leave the table."""
        plan = self._in_flight.pop(plan_id)
        for released in plan.released_sessions:
            del self._sessions[released.session_id]
        return plan
