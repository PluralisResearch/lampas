"""The state pool holds each session's state on this stage, from its first row at position 0 until its release, when
the state goes back to the stage model, which may give its tensors to a later session after a reset.

Precedent: vLLM v1's KV block pool, which allocates a request's blocks when it is scheduled and frees them when the
request is finished (`finished_req_ids`). A row's `start` is the rewind, from which a stage writes its state again and
never restores it. The pool tracks two positions per session: its end,
one past the last row it ran, from which the next row must continue; and its floor, the earliest position the next row
may start at, which the stage's kind of state fixes. A stage whose state lives in rings by position, every ring with K
+ 1 spare slots (DeepSeek V4: the attention window of W + K + 1 slots, each compressor's rows and the indexer's),
keeps a position until a later write reaches its slot, so its floor is K + 1 positions before its frontier, one past
the furthest position any row has written, which never decreases, since a short rewind restores none of the slots a
longer write overwrote. A stage whose layers keep a recurrent state (Qwen3.5's Gated DeltaNet, `recurrent`) holds the
state after each position of its last decode row in K + 1 slots by position and, after a prompt chunk, only the state
after its last position. After a decode row its floor is one past the row's start and no more than K positions before
its end, and after a prompt chunk the chunk's end. It refuses a row that starts after the end (`position_gap`), one
that starts before the floor (`rewind_too_deep`), and a new session over the session limit (`session_limit`).
`refusal` checks a whole plan before anything changes, and `acquire` holds the same rule. Left out: vLLM's block tables
and prefix sharing (each session owns whole rings, and no prefix is cached) and preemption.
"""

from collections.abc import Set
from dataclasses import dataclass
from enum import StrEnum

from pluralis.contracts.plan import Plan, SessionRef
from pluralis.engine.ports import StageModelPort


class StateFault(StrEnum):
    """Why the pool refuses a row. The peer's plan asks for something this stage's state cannot serve."""

    SESSION_LIMIT = "session_limit"
    POSITION_GAP = "position_gap"
    REWIND_TOO_DEEP = "rewind_too_deep"


class StateRefusedError(ValueError):
    """A row the pool refuses, by `fault`."""

    def __init__(self, fault: StateFault, detail: str) -> None:
        self.fault = fault
        super().__init__(f"{fault.value}: {detail}")


class UnknownSessionError(KeyError):
    """A row in the middle of a session this pool never held. This is an invariant of the fence, which drops such a
    row."""

    def __init__(self, session_id: str) -> None:
        super().__init__(f"session {session_id!r} has no state on this stage")


@dataclass(slots=True, kw_only=True)
class _Held:
    """One session's state: its epoch, the stage model's state object, its `end` (it holds positions 0 to `end - 1`),
    its `frontier`, one past the furthest position any of its rows wrote, at least `end` and never decreasing, and its
    `floor`, the earliest position its next row may start at."""

    epoch: int
    state: object
    end: int
    frontier: int
    floor: int


class StatePool:
    """Sessions' states, at most `max_sessions` at once, each sized for draft length K; `recurrent` when the stage's
    layers keep a recurrent state."""

    def __init__(self, model: StageModelPort, draft_length: int, max_sessions: int, *, recurrent: bool) -> None:
        self._model = model
        self._draft_length = draft_length
        self._max_sessions = max_sessions
        self._recurrent = recurrent
        # why: the longest rewind a decode round makes is the anchor and its K drafts written again
        self._spare = draft_length + 1
        self._held: dict[str, _Held] = {}

    def held_epoch(self, session_id: str) -> int | None:
        """The epoch of the session's state on this stage, or None when the pool holds none for it."""
        held = self._held.get(session_id)
        return None if held is None else held.epoch

    def refusal(self, plan: Plan) -> StateFault | None:
        """The fault of the first row of `plan` the pool would refuse, counting the plan's releases as done first, or
        None; the fence has already dropped a plan whose rows name a stale or unknown session."""
        released = {session.session_id for session in plan.released_sessions}
        holding = {session_id for session_id in self._held if session_id not in released}
        for row in plan.rows:
            fault = self._fault(row.session_id, row.start_position, holding)
            if fault is not None:
                return fault
            holding.add(row.session_id)
        return None

    def acquire(self, session: SessionRef, start_position: int, position_count: int, *, prefill: bool) -> object:
        """The state for `position_count` positions from `start_position`, for a prompt chunk when `prefill`. A new
        session's state starts at position 0, and otherwise the held one is rewound to `start_position`. Afterwards
        the session holds positions up to the row's end, its frontier reaches that end if it lay before it, and its
        floor is where the stage's state lets the next row start."""
        fault = self._fault(session.session_id, start_position, self._held.keys())
        if fault is not None:
            detail = f"session {session.session_id!r} at position {start_position}"
            raise StateRefusedError(fault, detail)
        held = self._held.get(session.session_id)
        if held is None:
            if start_position != 0:
                raise UnknownSessionError(session.session_id)
            state = self._model.new_state(self._draft_length)
            held = _Held(epoch=session.session_epoch, state=state, end=0, frontier=0, floor=0)
            self._held[session.session_id] = held
        held.end = start_position + position_count
        held.frontier = max(held.frontier, held.end)
        if not self._recurrent:
            held.floor = held.frontier - self._spare
        elif prefill:
            held.floor = held.end
        else:
            # invariant: the K + 1 slots hold the states after the row's last K + 1 positions, so the next row starts
            # after one of them, never at or before the row's start
            held.floor = max(start_position + 1, held.end - self._draft_length)
        return held.state

    def release(self, session: SessionRef) -> int:
        """Free the session's state and hand it back to the stage model; the positions it held, 0 when the pool held
        none for it."""
        held = self._held.pop(session.session_id, None)
        if held is None:
            return 0
        self._model.release_state(held.state)
        return held.end

    def _fault(self, session_id: str, start_position: int, holding: Set[str]) -> StateFault | None:
        held = self._held.get(session_id)
        if held is None or session_id not in holding:
            return StateFault.SESSION_LIMIT if len(holding) >= self._max_sessions else None
        if start_position > held.end:
            return StateFault.POSITION_GAP
        # invariant: a ring's floor is measured from the frontier, not the end, so rewinds that each pass alone cannot
        # add up past the spare slots that a longer write already spent
        if start_position < held.floor:
            return StateFault.REWIND_TOO_DEEP
        return None
