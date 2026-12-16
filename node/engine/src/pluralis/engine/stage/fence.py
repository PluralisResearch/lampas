"""The fence drops a frame from a retired authority, or one for a session the stage cannot place, before any change.

Precedent: fencing tokens (Kleppmann, "How to do distributed locking"). A resource remembers the highest token it has
seen and refuses a lower one, so a coordinator that lost its authority cannot write after its successor did; here
together with the ring epoch, which fixes the membership a stage serves, and each session's epoch, which fixes the
placement its state belongs to. A dropped frame is a counted, expected outcome (`stage.frame.fenced`, INFO), never an
error, because a stale frame is what a heal leaves behind. The fence checks a plan before the stage frees or writes
anything, and it only reads the pool. Left out: fencing each row of a frame that carries several sessions, which only
such frames would need; a frame is admitted or dropped whole.
"""

from dataclasses import dataclass
from enum import StrEnum

from pluralis.contracts.plan import Plan
from pluralis.engine.state.pool import StatePool


class FenceReason(StrEnum):
    """Why the fence dropped a frame."""

    RING_EPOCH = "ring_epoch"
    FENCING_TOKEN = "fencing_token"  # noqa: S105  # why: a fence reason, not a credential
    SESSION_EPOCH = "session_epoch"
    UNKNOWN_SESSION = "unknown_session"


@dataclass(frozen=True, slots=True)
class Admit:
    """The frame may run."""


@dataclass(frozen=True, slots=True, kw_only=True)
class Drop:
    """The frame is dropped, for `reason`."""

    reason: FenceReason


class Fence:
    """The stage's fence for one ring epoch, keeping the highest fencing token it has seen in that epoch."""

    def __init__(self, ring_epoch: int) -> None:
        self._ring_epoch = ring_epoch
        # why: every fencing token is at least 1 (a contract Counter), so the first frame of the epoch passes
        self._highest_token = 0

    def check(self, plan: Plan, pool: StatePool) -> Admit | Drop:
        """Drop a plan of another ring epoch, one whose fencing token is below the highest seen, a row of a session
        the stage holds under another epoch or never saw at position 0, and a release of a held session under another
        epoch; admit the rest. A release of a session the stage does not hold frees nothing and is admitted."""
        if plan.ring_epoch != self._ring_epoch:
            return Drop(reason=FenceReason.RING_EPOCH)
        if plan.fencing_token < self._highest_token:
            return Drop(reason=FenceReason.FENCING_TOKEN)
        # why: a frame with a higher token proves a newer coordinator exists, even if its rows are dropped below
        self._highest_token = plan.fencing_token
        for row in plan.rows:
            held = pool.held_epoch(row.session_id)
            if held is None and row.start_position != 0:
                return Drop(reason=FenceReason.UNKNOWN_SESSION)
            if held is not None and held != row.session_epoch:
                return Drop(reason=FenceReason.SESSION_EPOCH)
        for session in plan.released_sessions:
            held = pool.held_epoch(session.session_id)
            if held is not None and held != session.session_epoch:
                return Drop(reason=FenceReason.SESSION_EPOCH)
        return Admit()
