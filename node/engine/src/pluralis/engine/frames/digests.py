"""The frame digest record holds the SHA-256 of every frame a stage sends and receives, one line per frame, so a run
can prove after the fact that each hop delivered the bytes its sender wrote.

Precedent: the round recorder (`coordinator.records`), and the observability skill's bounded buffer, which keeps a
record's writing off the frame path. A line is a JSON object with `direction` (`sent` or `received`), `priority`
(`decode` or `prefill`), `bytes` and `sha256`, the 64 hex digits of the frame's digest; a sent line also names the
frame's `plan_id`. A received frame is hashed as it arrives, before the codec reads it, and a sent frame once it is
written, before the transport takes its buffer, so the record names the bytes the link carried. The hash runs on the
frame's own thread, since a hash on another thread would need a copy of a buffer the codec reads or the transport
takes. Everything else is the writer thread's: the frame thread appends the line's fields to the writer's queue, which
takes no lock and never waits, and the writer encodes, appends and flushes the lines in the queue's order, so a slow
or stalled file never holds a hop. One thread records each direction and priority (the ingress both of its
priorities, each egress its own), so the lines of one direction and priority follow the order of their stream, which
one QUIC stream or one TCP connection keeps; a reader matches the i-th frame one stage sent at a priority with the
i-th frame its successor received at that priority.

A frame whose line finds DIGEST_QUEUE_LINES lines already waiting is counted, not recorded. `close` waits up to
DIGEST_DRAIN_S for the writer to write every waiting line, and the writer then ends the record with one line, `lost`,
the frames never recorded. A record that does not end that way, as a stage killed before its close leaves, or whose
end counts a lost frame, proves nothing about its hops (`pluralis.testing.fidelity` refuses it), and a close whose
writer failed or could not drain in time raises `DigestRecordError`. The record is off unless the process is asked for
it, and no run that measures a rate asks for it. Its cost on a frame thread is the hash, nearly all of it, as
`python -m pluralis.testing.profiling.digest_cost` measures: on an Apple M5 Pro a hop's two calls, `sent` and
`received`, take 112 us at a 6-position V4 Flash frame (197,225 B), 0.021% of the 538 ms reference round and 23% of the
hop's share of the round's 1% copy budget, and 4.96 ms at a 256-position chunk, 0.92% of the round and ten times that
share; three more frame threads recording at once add 4 to 9%, a call allocates 549 B at either size, so it copies no
payload, and a link with no record only looks, in 0.04 us. No line holds a token id, a row or any request text.
"""

import hashlib
import json
import threading
import weakref
from collections import deque
from collections.abc import Buffer
from enum import StrEnum
from pathlib import Path
from typing import Final, Literal, get_args

from pluralis.engine.config import DIGEST_DRAIN_S, DIGEST_QUEUE_LINES, WAIT_POLL_S

FRAME_DIGESTS_FILE: Final = "frame-digests.jsonl"
LOST: Final = "lost"
type Priority = Literal["decode", "prefill"]
PRIORITIES: Final[tuple[Priority, ...]] = get_args(Priority.__value__)
# why: one line's fields in the order it writes them: the direction, the priority, a sent frame's plan id, the frame's
# length in bytes and its SHA-256 in hex
type _Line = tuple[str, Priority, int | None, int, str]


class Direction(StrEnum):
    """Whether a stage wrote the frame to its successor or read it from its predecessor."""

    SENT = "sent"
    RECEIVED = "received"


class DigestRecordError(RuntimeError):
    """A frame digest record whose writer failed, or could not write its waiting lines within DIGEST_DRAIN_S of the
    record's close, so the record has no end line."""

    def __init__(self, path: Path, why: str) -> None:
        super().__init__(f"the frame digest record {path} {why}, so it has no end line")


class _Writer:
    """The record's writer thread and what it shares with the frame threads: the queue they append to, the count of
    frames each direction and priority could not queue, written only by the thread that records them, and the
    close's signal. It holds no reference to the record, so a record never closed is still collected."""

    def __init__(self, path: Path) -> None:
        self.file = path.open("a", encoding="utf-8")
        self.lines: deque[_Line] = deque()
        self.lost = {(direction.value, priority): 0 for direction in Direction for priority in PRIORITIES}
        self.closing = threading.Event()
        self.ended = False
        self.thread = threading.Thread(target=self.run, name="frame-digests", daemon=True)
        self.thread.start()

    def run(self) -> None:
        """Write the waiting lines, flushing whenever the queue is empty and looking again every WAIT_POLL_S, until
        the close's signal finds the queue empty; then end the record with the frames never recorded and close it."""
        while not (self.closing.is_set() and not self.lines):
            while self.lines:
                self.file.write(_rendered(self.lines.popleft()))
            self.file.flush()
            self.closing.wait(WAIT_POLL_S.value)
        self.file.write(json.dumps({LOST: sum(self.lost.values())}) + "\n")
        self.file.close()
        self.ended = True


class FrameDigests:
    """Records one line per frame in the file at `path`, its folder created if missing, opened here and written by
    the record's own writer thread until `close`, which the engine calls once its threads have stopped and which waits
    `drain_s` for the writer; a record never closed is closed and ended when it is collected or the process exits.
    Safe to call from the link threads at once, one thread for each direction and priority."""

    def __init__(self, path: Path, *, drain_s: float = DIGEST_DRAIN_S.value) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._path = path
        self._drain_s = drain_s
        self._writer = _Writer(path)
        weakref.finalize(self, self._writer.closing.set)

    def sent(self, priority: Priority, plan_id: int, frame: Buffer) -> None:
        """Record a frame written into its send buffer, before the transport takes the buffer."""
        self._record(Direction.SENT, priority, plan_id, frame)

    def received(self, priority: Priority, frame: Buffer) -> None:
        """Record a frame as the link delivered it, before the codec reads it."""
        self._record(Direction.RECEIVED, priority, None, frame)

    def close(self) -> None:
        """Signal the writer, wait up to the record's `drain_s` for it to write every waiting line and the record's
        end, and raise `DigestRecordError` when it failed or is still writing; a second call checks the same again."""
        writer = self._writer
        writer.closing.set()
        writer.thread.join(self._drain_s)
        if writer.thread.is_alive():
            raise DigestRecordError(self._path, f"took no line for {self._drain_s} s at its close")
        if not writer.ended:
            raise DigestRecordError(self._path, "lost its writer, whose error is in the stage's log")

    def _record(self, direction: Direction, priority: Priority, plan_id: int | None, frame: Buffer) -> None:
        """Hash the frame on this thread, where hashlib releases the GIL on a large buffer, and queue its line for the
        writer, or count it lost when DIGEST_QUEUE_LINES lines already wait; nothing here takes a lock or waits."""
        with memoryview(frame) as view:
            line: _Line = (direction.value, priority, plan_id, view.nbytes, hashlib.sha256(view).hexdigest())
        writer = self._writer
        if len(writer.lines) < DIGEST_QUEUE_LINES.value:
            writer.lines.append(line)
        else:
            writer.lost[direction.value, priority] += 1


def _rendered(line: _Line) -> str:
    """One line of the record, its fields in the order the record has always written them."""
    direction, priority, plan_id, length, digest = line
    planned = {"plan_id": plan_id} if direction == Direction.SENT.value else {}
    fields = {"direction": direction, "priority": priority, **planned, "bytes": length, "sha256": digest}
    return json.dumps(fields) + "\n"
