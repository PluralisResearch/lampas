"""The plan is what the coordinator asks the ring to compute in one round, carried whole in every frame of that
round.

The shape follows vLLM v1's `SchedulerOutput`, which names each scheduled request with its computed and scheduled
token counts, carries the draft tokens to verify, and lists the finished requests whose state every worker frees
(`finished_req_ids`). A plan names the ring epoch, the coordinator's fencing token and the plan id, the operation,
one row per session it runs (the session and its epoch, the first position the frame computes, how many positions
and the token ids at those positions), and the sessions whose state every stage frees. Two parts of vLLM's shape are
left out. The KV block ids are dropped because each stage allocates its own state, and the sampling parameters are
dropped because the verifier sits beside the coordinator on the tail, so they never cross the wire.

`start_position` is also the rewind. A stage overwrites its state from there, so a rejected draft is written again
in the next round and never restored. On a decode row the first position is the last committed token and the rest
are drafts. A row carries no committed position. That position is the one after the anchor on a decode row and the
row's end on a prefill row, and no stage reads it. DeepSeek V4 routes experts by token id only in its first
`n_hash_layers` layers, so only a stage that holds one of those layers reads `token_ids`. The plan carries them to
every stage so that any partition works.

A plan may hold no row when it only releases; such a plan carries the operation `decode`, so it travels at decode
priority and waits in a stage's decode queue, and a decoder refuses it under any other operation. A plan names at
least one session, and each session at most once, as a row or as a release.
"""

from collections.abc import Iterable, Sequence
from enum import StrEnum
from typing import Annotated

import msgspec

from pluralis.contracts.errors import ContractError, ErrorCode
from pluralis.contracts.limits import MAX_POSITIONS_PER_ROW, MAX_ROWS, MAX_TOKEN_ID
from pluralis.contracts.scalars import Contract, Counter, Identifier, Position

TokenId = Annotated[int, msgspec.Meta(ge=0, le=MAX_TOKEN_ID)]


class Operation(StrEnum):
    """The stages either prefill a prompt chunk or decode and verify the drafts of a frame's rows."""

    PREFILL = "prefill"
    DECODE = "decode"


class SessionRef(Contract, frozen=True, kw_only=True):
    """A session at one placement, named by its id and its epoch, as a row names them."""

    session_id: Identifier
    session_epoch: Counter


class PlanRow(Contract, frozen=True, kw_only=True):
    """One session's positions in a round, from `start_position` to `start_position + position_count - 1`; a frame
    carries drafter taps for the row's last `tap_count` positions alone, the ones a draft reads."""

    session_id: Identifier
    session_epoch: Counter
    start_position: Position
    position_count: Annotated[int, msgspec.Meta(ge=1, le=MAX_POSITIONS_PER_ROW)]
    tap_count: Annotated[int, msgspec.Meta(ge=0, le=MAX_POSITIONS_PER_ROW)]
    token_ids: Annotated[tuple[TokenId, ...], msgspec.Meta(min_length=1, max_length=MAX_POSITIONS_PER_ROW)]


class Plan(Contract, frozen=True, kw_only=True):
    """One round's work, identified by ring epoch, fencing token and plan id; the coordinator ignores a result whose
    identity is stale."""

    ring_epoch: Counter
    # why: the coordinator incarnation's token, persisted and raised on each restart; a stage keeps the highest it
    # has seen and drops a plan with a lower one, which fences a stale coordinator within one epoch
    fencing_token: Counter
    plan_id: Counter
    operation: Operation
    rows: Annotated[tuple[PlanRow, ...], msgspec.Meta(max_length=MAX_ROWS)]
    # why: vLLM's `finished_req_ids`; a stage frees these sessions' state before it runs the plan's rows, so the state
    # of a cancelled or finished session does not outlive it on any stage
    released_sessions: Annotated[tuple[SessionRef, ...], msgspec.Meta(max_length=MAX_ROWS)]


def check_plan(plan: Plan) -> None:
    """Refuse a plan whose rows fail `check_rows`, then one that runs no row and releases no session (`plan_empty`),
    then one that only releases under an operation other than decode (`release_operation_invalid`), then one that
    releases a session twice or both runs and releases it (`duplicate_session`). The checks run in this order in both
    languages, so the first fault names the code."""
    check_rows(plan.rows)
    if not plan.rows and not plan.released_sessions:
        raise ContractError(ErrorCode.PLAN_EMPTY, "the plan runs no row and releases no session")
    if not plan.rows and plan.operation is not Operation.DECODE:
        detail = f"a plan that only releases carries the operation decode, not {plan.operation.value}"
        raise ContractError(ErrorCode.RELEASE_OPERATION_INVALID, detail)
    running = {row.session_id for row in plan.rows}
    released: set[str] = set()
    for index, session in enumerate(plan.released_sessions):
        if session.session_id in running:
            detail = f"released_sessions[{index}]: session {session.session_id!r} is also run by a row"
            raise ContractError(ErrorCode.DUPLICATE_SESSION, detail)
        if session.session_id in released:
            detail = f"released_sessions[{index}]: session {session.session_id!r} is released twice"
            raise ContractError(ErrorCode.DUPLICATE_SESSION, detail)
        released.add(session.session_id)


def check_rows(rows: Sequence[PlanRow]) -> None:
    """Refuse rows that name one session twice, carry a token count other than their position count, or mark more
    positions' taps than they hold. The checks run in this order in both languages, so the first fault names the
    code."""
    check_unique_sessions(row.session_id for row in rows)
    for index, row in enumerate(rows):
        if len(row.token_ids) != row.position_count:
            detail = f"rows[{index}]: {len(row.token_ids)} token ids for {row.position_count} positions"
            raise ContractError(ErrorCode.ROW_TOKEN_COUNT_MISMATCH, detail)
        if row.tap_count > row.position_count:
            detail = f"rows[{index}]: taps for {row.tap_count} positions of {row.position_count}"
            raise ContractError(ErrorCode.ROW_TAP_COUNT_TOO_LARGE, detail)


def check_unique_sessions(session_ids: Iterable[str]) -> None:
    """Refuse a second row for one session. A frame or a round names each session at most once."""
    seen: set[str] = set()
    for session_id in session_ids:
        if session_id in seen:
            raise ContractError(ErrorCode.DUPLICATE_SESSION, f"session {session_id!r} appears in two rows")
        seen.add(session_id)
