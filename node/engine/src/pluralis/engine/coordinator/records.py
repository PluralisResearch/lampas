"""The round recorder writes one round record per result that carries rows, appended to the coordinator's local record.

Precedent: the round record contract (`pluralis.contracts.round_record`) and the standard library's
`logging.FileHandler`, which holds its file open for its life and flushes each record. Each record is one line of
`<record dir>/round-records.jsonl` in its canonical bytes, written to the file the recorder holds open and flushed
before `write` returns. A flush puts the line in the operating system's page cache, so a crash of the process loses no
line already written, as opening, appending and closing the file each time did; neither syncs to disk, so a power loss
can lose the latest lines. A record holds the plan's identity (ring epoch, fencing token, plan id) and operation, the
stamps of the frame that came back and the tail's own, the coordinator's issue and completion times, the tail's verify
and draft durations, and per row the drafts verified and kept as the verdict counted them and the tokens the
coordinator applied, which are fewer than the verdict committed when a stop token or the token limit cut the round. A
plan that only releases carries no row and writes no record. No record holds a token id.
"""

import weakref
from collections.abc import Sequence
from pathlib import Path
from typing import Final

from pluralis.contracts.round_record import ROUND_RECORD_VERSION, RoundRecord, RoundRow, encode_round_record
from pluralis.engine.executor import RoundResult

ROUND_RECORDS_FILE: Final = "round-records.jsonl"


class RoundRecorder:
    """Appends the coordinator's round records to the file at `path`, its folder created if missing. The file is
    opened here and stays open until `close`, which the coordinator calls when it stops; a recorder never closed has
    its file closed when it is collected or the process exits."""

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._file = path.open("ab")
        self._closing = weakref.finalize(self, self._file.close)

    def write(
        self, result: RoundResult, applied_counts: Sequence[int], issued_us: int, completed_us: int
    ) -> RoundRecord:
        """Write and return the record of `result`, flushed before this returns. `applied_counts[i]` is the count of
        tokens the coordinator applied for row i, and `issued_us` and `completed_us` are its stamps of the plan's issue
        and its result. After `close` it raises `ValueError`."""
        plan = result.plan
        rows = tuple(
            RoundRow(
                session_id=row.session.session_id,
                session_epoch=row.session.session_epoch,
                start_position=row.start_position,
                position_count=row.position_count,
                draft_count=row.draft_count,
                accepted_count=row.accepted_count,
                committed_count=applied,
            )
            for row, applied in zip(result.rows, applied_counts, strict=True)
        )
        record = RoundRecord(
            version=ROUND_RECORD_VERSION,
            ring_epoch=plan.ring_epoch,
            fencing_token=plan.fencing_token,
            plan_id=plan.plan_id,
            operation=plan.operation,
            rows=rows,
            stage_stamps=result.stage_stamps,
            issued_us=issued_us,
            completed_us=completed_us,
            verify_us=result.verify_us,
            draft_us=result.draft_us,
        )
        self._file.write(encode_round_record(record))
        self._file.write(b"\n")
        self._file.flush()
        return record

    def close(self) -> None:
        """Close the file for good; a second call does nothing."""
        self._closing()
