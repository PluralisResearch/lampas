"""The executor's port: the ring as the coordinator reaches it, with the session policy the tail verifies and drafts
by, a teacher-forced session's continuation, and the round results that come back.

ExecutorPort: reserve, has_room, wait_for_room, submit_plan, cancel, results. The Engine implements it in process on
the coordinator's stage; it can move out of process later. A plan and its result carry the ring epoch, the fencing
token, the plan id and each row's session and epoch, the result the drafts verified, kept and committed and the next
block, and the coordinator drops a result whose identity is stale (FENCE-2) and records what it applied (RECORD-1).
A cancel frees a session's state only after the session's in-flight plans retire (CANCEL-2, the ring's cancel test).
"""

import hashlib
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol, Self

from pluralis.contracts.plan import Operation, Plan, SessionRef
from pluralis.contracts.profile import DraftingRule
from pluralis.contracts.stamps import StageStamp
from pluralis.engine.sampling.rows import SamplingParams


class TeacherPath(StrEnum):
    """The path a teacher-forced continuation takes through the ring: as the drafts of decode frames, K + 1 tokens
    committed a round (`verify`), or as prompt chunks (`prefill`)."""

    VERIFY = "verify"
    PREFILL = "prefill"


def token_digest(token_ids: Sequence[int]) -> bytes:
    """The SHA-256 of token ids written in decimal and joined by commas, the rule a workload's prompt digest follows
    (`pluralis.cli.workload.prompt_digest`), so a teacher-forced row names its prompt as a run's records do."""
    return hashlib.sha256(",".join(map(str, token_ids)).encode()).digest()


@dataclass(frozen=True, slots=True, kw_only=True)
class ForcedContinuation:
    """A teacher-forced session's continuation, served on a test ring only.

    `tokens` are c_0 to c_{L-1} at positions `start` onwards, `start` being the request's prompt length m. The tail
    commits them whatever its rows rank first, and records the row of every position from m - 1 to m + L - 2, whose
    teacher token is the continuation's token one position on. `prompt_sha256` and `continuation_sha256` name the
    prompt and the continuation by `token_digest`, so rows from two runs align by them; `path` is the path the request
    chose, recorded with each row.
    """

    tokens: tuple[int, ...]
    start: int
    prompt_sha256: bytes
    continuation_sha256: bytes
    path: TeacherPath

    @classmethod
    def of(cls, prompt: Sequence[int], continuation: Sequence[int], path: TeacherPath) -> Self:
        """The continuation of `prompt` on `path`, its start and digests derived from the two."""
        return cls(
            tokens=tuple(continuation),
            start=len(prompt),
            prompt_sha256=token_digest(prompt),
            continuation_sha256=token_digest(continuation),
            path=path,
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class SessionPolicy:
    """What the tail needs to verify and draft for one session, fixed when the coordinator admits it.

    `seed` (64 bits) and `namespace` (the generation number, 1 for a session's first) are the session's part of every
    draw address; `params` is the request's temperature and top-p; `drafting_rule` and `draft_length` (K) are the
    profile's; `prompt_length` is m, so the tail knows the chunk that ends the prompt; `max_new_tokens` and
    `stop_token_ids` let the tail draft nothing for a session that ends in a round, without waiting for the
    coordinator's cut. `forced` is a teacher-forced session's continuation, None for every other session.
    """

    seed: int
    namespace: int
    params: SamplingParams
    drafting_rule: DraftingRule
    draft_length: int
    prompt_length: int
    max_new_tokens: int
    stop_token_ids: tuple[int, ...]
    forced: ForcedContinuation | None = None

    @property
    def drafts(self) -> bool:
        """Whether the tail drafts for the session, which then holds a drafter state: K above 0 and not
        teacher-forced."""
        return self.draft_length > 0 and self.forced is None


@dataclass(frozen=True, slots=True, kw_only=True)
class RowResult:
    """The tail's outcome for one row of a plan.

    The row's positions, the drafts it verified (`draft_count`, 0 on a prefill row) and how many were kept, the tokens
    the verdict commits, before the coordinator's cut at a stop token or the token limit, and the drafts of the
    session's next block, none when the session ends in this round or K is 0. A chunk that does not end the prompt
    commits nothing; the chunk that ends it commits the first token.
    """

    session: SessionRef
    start_position: int
    position_count: int
    draft_count: int
    accepted_count: int
    committed: tuple[int, ...]
    next_drafts: tuple[int, ...]


@dataclass(frozen=True, slots=True, kw_only=True)
class RoundResult:
    """One plan's result at the tail: the plan as it came back, one row result per plan row (none for a plan that
    only releases), the stamps of the frame that came back followed by the tail's own, and the tail's verify and draft
    durations in microseconds, 0 when it drafted nothing."""

    plan: Plan
    rows: tuple[RowResult, ...]
    stage_stamps: tuple[StageStamp, ...]
    verify_us: int
    draft_us: int


class ExecutorPort(Protocol):
    """The ring as the coordinator reaches it: a session's reservation, plans out, a session's end, results back."""

    def reserve(self, session: SessionRef, policy: SessionPolicy) -> None:
        """Give the tail a session's policy before its first plan, in order with the frames; the reservation is the
        tail's alone, not ring-wide. A session is reserved once."""
        ...

    def has_room(self, operation: Operation) -> bool:
        """Whether a plan of `operation` submitted now goes out without waiting for its priority's egress. It holds
        until the next submission because the coordinator is the only producer of the frames its stage sends."""
        ...

    async def wait_for_room(self) -> None:
        """Return once a frame has left the prefill outbox since the last return, so a prompt chunk that `has_room`
        held back may go now; several frames leaving before a call give one return. Only a prompt chunk is ever held
        back for want of room, so no frame of another priority wakes it."""
        ...

    def submit_plan(self, plan: Plan) -> None:
        """Send a plan the coordinator issued to the ring's head at its operation's priority, with no tensor and no
        stamp; it never waits with one plan in flight, nor for a prompt chunk issued when `has_room` said so."""
        ...

    def cancel(self, session: SessionRef) -> None:
        """Mark a session ended on the tail, for a cancel or a finish. The tail drafts nothing more for it, and its
        rows still in flight come back without a verdict. The scheduler releases it once its last plan is back."""
        ...

    def results(self) -> AsyncIterator[RoundResult]:
        """Each submitted plan's result, once, in the order the tail completes them."""
        ...
