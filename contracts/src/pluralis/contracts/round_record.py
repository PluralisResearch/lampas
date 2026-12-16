"""The round record is the coordinator's evidence for one round, the input of the round breakdown and of acceptance.

One record per round, written by the coordinator when the round's result is ready. It holds the round's identity,
the stamps of the frame that came back (one per stage, each on that stage's clock), the coordinator's own issue and
completion times and its verify and draft durations, and per session the positions computed and the drafts verified,
accepted and committed. The identity is the ring epoch, the fencing token and the plan id. A coordinator that
restarts inside an epoch takes a higher fencing token and numbers its plans from 1 again, so the three together stay
unique where the epoch and the plan id repeat. The round breakdown reads from each stage's stamp its wait in the run
queue (started minus arrival) and its compute and send (departure minus started), the verify and draft time from the
durations, and the transfer time as the round time less the rest. Acceptance (E[c], the survival of each draft, the
first-draft acceptance) is computed from the counts across records. No record holds a token id or any request text.
"""

from collections.abc import Buffer
from typing import Annotated, Final

import msgspec

from pluralis.contracts.canonical import decode_canonical, encode_canonical
from pluralis.contracts.errors import ContractError, ErrorCode
from pluralis.contracts.limits import MAX_DOCUMENT_BYTES, MAX_DRAFT_LENGTH, MAX_POSITIONS_PER_ROW, MAX_ROWS, MAX_STAGES
from pluralis.contracts.plan import Operation, check_unique_sessions
from pluralis.contracts.scalars import Clock32, Contract, Counter, Identifier, Position, Version
from pluralis.contracts.stamps import StageStamp

ROUND_RECORD_VERSION: Final = 1

DraftCount = Annotated[int, msgspec.Meta(ge=0, le=MAX_DRAFT_LENGTH)]


class RoundRow(Contract, frozen=True, kw_only=True):
    """One session's share of a round. It counts the positions computed, then the drafts verified, accepted and
    committed."""

    session_id: Identifier
    session_epoch: Counter
    start_position: Position
    position_count: Annotated[int, msgspec.Meta(ge=1, le=MAX_POSITIONS_PER_ROW)]
    draft_count: DraftCount
    accepted_count: DraftCount
    committed_count: Annotated[int, msgspec.Meta(ge=0, le=MAX_DRAFT_LENGTH + 1)]


class RoundRecord(Contract, frozen=True, kw_only=True):
    """One round's evidence. It holds its identity (ring epoch, fencing token, plan id), the per-stage stamps, the
    coordinator's clock readings and the per-session counts."""

    version: Version
    ring_epoch: Counter
    fencing_token: Counter
    plan_id: Counter
    operation: Operation
    rows: Annotated[tuple[RoundRow, ...], msgspec.Meta(min_length=1, max_length=MAX_ROWS)]
    stage_stamps: Annotated[tuple[StageStamp, ...], msgspec.Meta(min_length=1, max_length=MAX_STAGES)]
    issued_us: Clock32
    completed_us: Clock32
    verify_us: Clock32
    draft_us: Clock32


def encode_round_record(record: RoundRecord) -> bytes:
    """The record's canonical bytes, one line of the coordinator's local record."""
    return encode_canonical(record)


def decode_round_record(data: Buffer) -> RoundRecord:
    """Decode a round record, refusing by name: `round_record_invalid` for anything that is not the canonical encoding
    of a valid record, `unsupported_version`, `duplicate_session`, then `round_counts_invalid`, in that order."""
    # why: a round record refuses unknown fields and holds no union, so msgspec never skips a value in it (CANONICAL-5)
    record = decode_canonical(
        data, RoundRecord, code=ErrorCode.ROUND_RECORD_INVALID, max_bytes=MAX_DOCUMENT_BYTES, max_depth=None
    )
    # why: read after the full decode, as the manifest's version is
    if record.version != ROUND_RECORD_VERSION:
        detail = f"round record version {record.version}; this decoder reads {ROUND_RECORD_VERSION}"
        raise ContractError(ErrorCode.UNSUPPORTED_VERSION, detail)
    check_unique_sessions(row.session_id for row in record.rows)
    for index, row in enumerate(record.rows):
        if row.draft_count >= row.position_count:
            detail = f"rows[{index}]: {row.draft_count} drafts in {row.position_count} positions; one is the anchor"
            raise ContractError(ErrorCode.ROUND_COUNTS_INVALID, detail)
        if row.accepted_count > row.draft_count:
            detail = f"rows[{index}]: {row.accepted_count} accepted of {row.draft_count} drafts"
            raise ContractError(ErrorCode.ROUND_COUNTS_INVALID, detail)
        if row.committed_count > row.accepted_count + 1:
            detail = f"rows[{index}]: {row.committed_count} committed from {row.accepted_count} accepted plus one"
            raise ContractError(ErrorCode.ROUND_COUNTS_INVALID, detail)
    return record
