"""The frame payload record's reader. It reads a stage's record (`pluralis.engine.frames.payloads`) strictly and
authenticates every stored payload before stage replay trusts any of it.

A record is a folder copied back from a box, so its bytes are untrusted until checked. Each line of `payloads.jsonl` is
decoded as the record's object, every field required and of its type, a field the record never writes refused, by
msgspec naming the line's place (`$[i]`, the line i + 1), and the last line must be the record's end counting no frame
lost (`frames.payloads` counts a frame it could not queue); a record with no end, as a stage killed before its close
leaves one, or with a lost frame proves nothing, since replay would skip a frame the stage computed. A received frame's
line names the offset of its entry in its priority's file, a sent frame's names none. Then every stored entry is read
and checked: each priority's entries follow each other from offset 0 with no gap and no overlap, each entry's length
prefix is its line's `bytes`, the file holds nothing past the last entry, and each entry's SHA-256 is its line's. A
refusal names the file and what in it is wrong.

Precedent: `pluralis.testing.fidelity`, the frame digest record's strict reader, whose refusals by line number and
whose end-line rule this keeps. Left out: comparing a hop's two records, which stage replay does per stage against
the stage's own sent digests.

"""

import hashlib
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Final, Literal, cast

import msgspec

from pluralis.contracts.frame import PREFIX_BYTES
from pluralis.contracts.limits import MAX_HEADER_BYTES, MAX_PAYLOAD_BYTES
from pluralis.engine.frames.payloads import ENTRY_LENGTH, INDEX_FILE, received_file

type Priority = Literal["decode", "prefill"]
type Sha256 = Annotated[str, msgspec.Meta(pattern=r"^[0-9a-f]{64}$")]
type Count = Annotated[int, msgspec.Meta(ge=0)]
PRIORITIES: Final[tuple[Priority, ...]] = ("decode", "prefill")
# units: bytes; an entry is one whole frame, which the frame format bounds by its prefix, header and payload
MAX_ENTRY_BYTES: Final = PREFIX_BYTES + MAX_HEADER_BYTES + MAX_PAYLOAD_BYTES
# units: bytes; the index is read whole, about 150 bytes a frame, so 256 MiB holds about 1.7 million frames' lines
MAX_INDEX_BYTES: Final = 256 * 2**20


class PayloadRecordError(ValueError):
    """A frame payload record that is not a whole, authentic record, named by its file and the reason."""

    def __init__(self, path: Path, why: str) -> None:
        super().__init__(f"{path}: {why}")


class PayloadLine(msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True):
    """One frame of the record: sent or received, its priority and plan id, its payload's length in bytes and SHA-256,
    and for a received frame the offset of its stored payload in its priority's file."""

    direction: Literal["sent", "received"]
    priority: Priority
    plan_id: Count
    bytes: Annotated[int, msgspec.Meta(ge=1, le=MAX_ENTRY_BYTES)]
    sha256: Sha256
    offset: Count | None = None


class PayloadEnd(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    """The record's last line: how many frames it never recorded."""

    lost: Count


@dataclass(frozen=True, slots=True)
class PayloadRecord:
    """A stage's authenticated record: its folder and every frame's line in the order the stage recorded them. Every
    stored payload it hands out is read again and checked against its line as it is read, so a file changed after the
    record was read is refused rather than replayed."""

    folder: Path
    lines: tuple[PayloadLine, ...]

    def stream(self, direction: Literal["sent", "received"], priority: Priority) -> list[PayloadLine]:
        """The lines of one direction and priority, in their stream's order."""
        return [line for line in self.lines if line.direction == direction and line.priority == priority]

    def payloads(self, priority: Priority) -> Iterator[tuple[PayloadLine, bytes]]:
        """Each received frame of `priority` with its stored payload, checked, in their stream's order."""
        return _entries(self.folder / received_file(priority), self.stream("received", priority))

    def received(self) -> Iterator[tuple[PayloadLine, bytes]]:
        """Each received frame with its stored payload, checked, in the order the stage received them."""
        streams = {priority: self.payloads(priority) for priority in PRIORITIES}
        for line in self.lines:
            if line.direction == "received":
                yield next(streams[line.priority])


def read_payload_record(folder: Path) -> PayloadRecord:
    """The record in `folder`, refused with `PayloadRecordError` unless every line reads, it ends with no frame lost,
    and every stored payload is exactly its line's bytes. The index is read whole only below MAX_INDEX_BYTES, and
    each stored payload one entry at a time, so no file's size sets this process's memory."""
    index = folder / INDEX_FILE
    with index.open("rb") as file:
        data = file.read(MAX_INDEX_BYTES + 1)
    if len(data) > MAX_INDEX_BYTES:
        raise PayloadRecordError(index, f"is past the reader's bound of {MAX_INDEX_BYTES} bytes")
    raw = data.splitlines()
    if not raw:
        raise PayloadRecordError(index, "holds no line, so no end line")
    lines = msgspec.json.decode(b"[" + b",".join(raw[:-1]) + b"]", type=tuple[PayloadLine, ...])
    for number, line in enumerate(lines, start=1):
        if (line.direction == "received") != (line.offset is not None):
            raise PayloadRecordError(index, f"line {number}: a {line.direction} frame's line {_offset_rule(line)}")
    last = msgspec.json.decode(raw[-1])
    if not isinstance(last, dict) or set(cast("dict[str, object]", last)) != {"lost"}:
        raise PayloadRecordError(
            index, "does not end with its end line, as a stage stopped before its close leaves it"
        )
    end = msgspec.json.decode(raw[-1], type=PayloadEnd)
    if end.lost:
        raise PayloadRecordError(index, f"its end counts {end.lost} frames never recorded")
    record = PayloadRecord(folder=folder, lines=lines)
    for priority in PRIORITIES:
        path = folder / received_file(priority)
        cursor = sum(ENTRY_LENGTH.size + payload_line.bytes for payload_line, _ in record.payloads(priority))
        if (past := path.stat().st_size - cursor) != 0:
            raise PayloadRecordError(path, f"holds {past} bytes past its last entry")
    return record


def _offset_rule(line: PayloadLine) -> str:
    return "names no offset" if line.direction == "received" else "names an offset"


def _entries(path: Path, lines: Sequence[PayloadLine]) -> Iterator[tuple[PayloadLine, bytes]]:
    """Each line of a priority's received frames with its entry in `path`, read in turn and refused unless the
    entries follow each other from 0 as their lines say, each its line's length and SHA-256."""
    cursor = 0
    with path.open("rb") as file:
        for line in lines:
            if line.offset != cursor:
                raise PayloadRecordError(
                    path, f"plan {line.plan_id}'s entry is at {line.offset}, the next one at {cursor}"
                )
            prefix = file.read(ENTRY_LENGTH.size)
            if len(prefix) != ENTRY_LENGTH.size or ENTRY_LENGTH.unpack(prefix) != (line.bytes,):
                raise PayloadRecordError(
                    path, f"plan {line.plan_id}'s entry is not the {line.bytes} bytes its line names"
                )
            payload = file.read(line.bytes)
            if len(payload) != line.bytes or hashlib.sha256(payload).hexdigest() != line.sha256:
                raise PayloadRecordError(
                    path, f"plan {line.plan_id}'s entry is not the payload its line's SHA-256 names"
                )
            cursor += ENTRY_LENGTH.size + line.bytes
            yield line, payload
