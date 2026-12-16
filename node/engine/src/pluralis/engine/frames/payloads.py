"""The frame payload record keeps, for stage replay, the payload of every frame a test ring's stage receives, byte for
byte, and the payload's SHA-256 of every frame it receives and sends, so the stage can replay its inputs after the
serve and compare what it sends again with what it sent.

A frame's payload, here, is the frame with its stage stamps dropped: the frame v1 bytes of the same plan and tensors
under a header whose `stage_stamps` is empty (`pluralis.contracts.frame.encode_frame`), so a payload is itself a frame
any decoder reads. A stamp is a clock reading, which no replay can repeat; the plan carries every row's token ids, a
decode row's drafts among them, and the tensors carry the rows, so the payload holds all a stage computes from. A
received frame's payload is appended to `received-<priority>.bin` beside the record, each as its length in 8 bytes,
little-endian, then its bytes, in its stream's order. Every frame's line goes to `payloads.jsonl`: `direction` (`sent`
or `received`), `priority`, the frame's `plan_id`, the payload's `bytes` and `sha256`, and for a received frame the
`offset` of its entry in the priority's file. The record ends with one line, `lost`, the frames never recorded.

Precedent: the frame digest record (`frames.digests`), whose shape this keeps: the frame's own thread decodes the
frame, hashes it and, for a received frame, copies its payload out of the transport's buffer, and the record's writer
thread writes the files in the queue's order, so a slow disk never holds a hop. A frame whose payload finds
PAYLOAD_QUEUE_BYTES already waiting is counted, not recorded, and a record whose end counts a lost frame, or that has
no end, proves nothing (`pluralis.testing.payloads` refuses it). The record is off unless a test ring's stage is
started with `--frame-payloads`, which the composition root refuses on any other stage, and no run that measures a rate
asks for it. Its cost on a frame thread, test rings only: the header's decode and re-encoding, one SHA-256 over the
payload in each direction, and, on a received frame, one copy of the payload. A frame is recorded only after the codec
has taken it, so a frame the codec refuses is never read here."""

import hashlib
import json
import struct
import threading
import weakref
from collections import deque
from collections.abc import Buffer
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from pluralis.contracts.frame import FrameHeader, decode_frame, frame_head
from pluralis.engine.config import PAYLOAD_DRAIN_S, PAYLOAD_QUEUE_BYTES, WAIT_POLL_S
from pluralis.engine.frames.digests import LOST, PRIORITIES, Direction, Priority

PAYLOADS_DIR: Final = "frame-payloads"
INDEX_FILE: Final = "payloads.jsonl"
# units: the little-endian u64 of an entry's length, before its bytes
ENTRY_LENGTH: Final = struct.Struct("<Q")


def received_file(priority: Priority) -> str:
    """The name of the file of a priority's received payloads."""
    return f"received-{priority}.bin"


class PayloadRecordError(RuntimeError):
    """A frame payload record whose writer failed, or could not write what waited within PAYLOAD_DRAIN_S of the
    record's close, so the record has no end line."""

    def __init__(self, folder: Path, why: str) -> None:
        super().__init__(f"the frame payload record {folder} {why}, so it has no end line")


@dataclass(frozen=True, slots=True)
class _Entry:
    """One frame waiting for the writer: its line's fields, and for a received frame its payload's bytes."""

    direction: str
    priority: Priority
    plan_id: int
    length: int
    sha256: str
    payload: bytes | None


class _Writer:
    """The record's writer thread and what it shares with the frame threads: the queue they append to, the bytes
    waiting in it under its lock, the count of frames never recorded, and the close's signal. It holds no reference to
    the record, so a record never closed is still collected."""

    def __init__(self, folder: Path) -> None:
        self.index = (folder / INDEX_FILE).open("a", encoding="utf-8")
        self.files = {priority: (folder / received_file(priority)).open("ab") for priority in PRIORITIES}
        self.offsets = {priority: file.tell() for priority, file in self.files.items()}
        self.entries: deque[_Entry] = deque()
        self.lock = threading.Lock()
        self.waiting = 0
        self.lost = 0
        self.closing = threading.Event()
        self.ended = False
        self.thread = threading.Thread(target=self.run, name="frame-payloads", daemon=True)
        self.thread.start()

    def offer(self, entry: _Entry, size: int) -> None:
        """Queue `entry`, which holds `size` bytes, or count it lost when the queue's bytes would pass the bound."""
        with self.lock:
            if self.waiting + size > PAYLOAD_QUEUE_BYTES.value:
                self.lost += 1
                return
            self.waiting += size
        self.entries.append(entry)

    def run(self) -> None:
        """Write the waiting entries, flushing whenever the queue is empty and looking again every WAIT_POLL_S, until
        the close's signal finds the queue empty; then end the record with the frames never recorded and close it."""
        while not (self.closing.is_set() and not self.entries):
            while self.entries:
                self._write(self.entries.popleft())
            self.index.flush()
            for file in self.files.values():
                file.flush()
            self.closing.wait(WAIT_POLL_S.value)
        with self.lock:
            lost = self.lost
        self.index.write(json.dumps({LOST: lost}) + "\n")
        self.index.close()
        for file in self.files.values():
            file.close()
        self.ended = True

    def _write(self, entry: _Entry) -> None:
        line: dict[str, object] = {
            "direction": entry.direction,
            "priority": entry.priority,
            "plan_id": entry.plan_id,
            "bytes": entry.length,
            "sha256": entry.sha256,
        }
        size = ENTRY_LENGTH.size
        if entry.payload is not None:
            line["offset"] = self.offsets[entry.priority]
            file = self.files[entry.priority]
            file.write(ENTRY_LENGTH.pack(len(entry.payload)))
            file.write(entry.payload)
            self.offsets[entry.priority] += ENTRY_LENGTH.size + len(entry.payload)
            size += len(entry.payload)
        self.index.write(json.dumps(line) + "\n")
        with self.lock:
            self.waiting -= size


class FramePayloads:
    """Records every frame's payload digest, and every received frame's payload, in the folder `folder`, created if
    missing, written by the record's own writer thread until `close`, which the engine calls once its threads have
    stopped and which waits `drain_s` for the writer; a record never closed is ended when it is collected or the
    process exits. Safe to call from the link threads at once."""

    def __init__(self, folder: Path, *, drain_s: float = PAYLOAD_DRAIN_S.value) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        self._folder = folder
        self._drain_s = drain_s
        self._writer = _Writer(folder)
        weakref.finalize(self, self._writer.closing.set)

    def sent(self, priority: Priority, frame: Buffer) -> None:
        """Record the digest of the payload of a frame written into its send buffer, before the transport takes it."""
        self._record(Direction.SENT, priority, frame, keep=False)

    def received(self, priority: Priority, frame: Buffer) -> None:
        """Record the payload of a frame the codec has taken, and its digest, before the transport has it back."""
        self._record(Direction.RECEIVED, priority, frame, keep=True)

    def close(self) -> None:
        """Signal the writer, wait up to the record's `drain_s` for it to write what waits and the record's end, and
        raise `PayloadRecordError` when it failed or is still writing; a second call checks the same again."""
        writer = self._writer
        writer.closing.set()
        writer.thread.join(self._drain_s)
        if writer.thread.is_alive():
            raise PayloadRecordError(self._folder, f"was still writing {self._drain_s} s after its close")
        if not writer.ended:
            raise PayloadRecordError(self._folder, "lost its writer, whose error is in the stage's log")

    def _record(self, direction: Direction, priority: Priority, frame: Buffer, *, keep: bool) -> None:
        """Decode the frame, encode the head of its stamp-free copy, hash that head and the frame's own tensor bytes
        on this thread, and queue the line, with the payload's bytes when `keep`."""
        with memoryview(frame) as view:
            decoded = decode_frame(view)
            header = FrameHeader(plan=decoded.header.plan, tensors=decoded.header.tensors, stage_stamps=())
            head = frame_head(header, decoded.payload.nbytes)
            prefix = bytearray(head.payload_offset)
            head.write(memoryview(prefix))
            digest = hashlib.sha256(prefix)
            digest.update(decoded.payload)
            # why: the one copy of a received payload, out of the transport's buffer, which goes back on release
            payload = b"".join((prefix, decoded.payload)) if keep else None
            length = head.length
            plan_id = decoded.header.plan.plan_id
            decoded.payload.release()
        entry = _Entry(direction.value, priority, plan_id, length, digest.hexdigest(), payload)
        self._writer.offer(entry, ENTRY_LENGTH.size + (length if keep else 0))
