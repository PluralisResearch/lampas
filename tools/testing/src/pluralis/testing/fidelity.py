"""Transport fidelity compares, hop by hop, the frames a stage sent with the frames its successor received, from the
two stages' frame digest records (`pluralis.engine.frames.digests`).

One QUIC stream per priority, or one TCP connection, keeps its frames in order, so the i-th frame a stage sent at a
priority is the i-th its successor received at that priority. A pair whose length or SHA-256 differs is a frame the
hop changed, and a frame received past the last one sent at its priority came from no sender; either makes the hop not
whole. Frames sent past the last one received at their priority are counted apart as unreceived, since a ring that
stops while a frame flies, such as the release of the last session, leaves the last frames of a stream unread; a frame
lost mid-stream instead shifts every later pair, which then differ. A hop is whole only with evidence that it carried
frames, at least one frame received and paired: records with no received frame, emptied or cut before the receiver's
first line, show no mismatch and no stray frame, and still prove nothing. The records are read strictly: a line that is
not JSON, or not the record's object with its fields of their types, is refused by its line number, and so is a record
that does not end with its end line counting no frame lost (`frames.digests.LOST`), as a stage killed before its close
leaves one, or a writer that fell behind, since a record cut short reads as frames still in flight.
"""

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final, cast

from pluralis.engine.frames.digests import LOST

PRIORITIES: Final = ("decode", "prefill")
DIRECTIONS: Final = ("sent", "received")
# why: a SHA-256 in lowercase hex, as `hashlib`'s hexdigest writes it
SHA256: Final = re.compile(r"[0-9a-f]{64}")


class DigestRecordError(ValueError):
    """A frame digest record line that is not the record's object."""

    def __init__(self, path: Path, number: int, why: str) -> None:
        super().__init__(f"{path} line {number}: {why}")


@dataclass(frozen=True, slots=True, kw_only=True)
class FrameLine:
    """One frame of a digest record: whether the stage sent or received it, its priority, the plan id of a sent
    frame, its length in bytes and its SHA-256 in hex."""

    direction: str
    priority: str
    plan_id: int | None
    length_bytes: int
    sha256: str


@dataclass(frozen=True, slots=True, kw_only=True)
class Hop:
    """One hop's comparison: the sender and receiver by node id, the frames each recorded, the pairs that agree, each
    pair that differs as `<priority> frame <i>`, and the frames past the other side's last at their priority."""

    sender: str
    receiver: str
    sent: int
    received: int
    matched: int
    mismatched: tuple[str, ...]
    unreceived: int
    unsent: int

    @property
    def whole(self) -> bool:
        """At least one frame arrived and paired, no pair differs and no frame arrived that was never sent."""
        return self.matched > 0 and not self.mismatched and self.unsent == 0


def read_frame_digests(path: Path) -> list[FrameLine]:
    """Every frame of a stage's frame digest record, in order; `DigestRecordError` naming the line for a line that is
    not JSON or not a frame's, and for a record whose last line is not its end or whose end counts a frame lost."""
    fields = [
        _object(path, number, text) for number, text in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
    ]
    end = fields[-1] if fields else {}
    lost = end.get(LOST)
    if set(end) != {LOST} or not _count(lost):
        raise DigestRecordError(
            path, len(fields) or 1, f"not the record's end line, so its stage never closed it: {end}"
        )
    if lost:
        raise DigestRecordError(path, len(fields), f"{lost} frames were never recorded, as its writer fell behind")
    return [_frame_line(path, number, line) for number, line in enumerate(fields[:-1], start=1)]


def _object(path: Path, number: int, text: str) -> dict[str, object]:
    """One line of a record as the JSON object it must be."""
    try:  # boundary: a record copied back from a box is untrusted bytes; a line that is not JSON is refused by number
        value: object = json.loads(text)
    except json.JSONDecodeError as error:
        raise DigestRecordError(path, number, f"not JSON: {error.msg}") from error
    if not isinstance(value, dict):
        raise DigestRecordError(path, number, "not an object")
    return cast("dict[str, object]", value)


def _frame_line(path: Path, number: int, fields: dict[str, object]) -> FrameLine:
    direction, priority, plan_id = fields.get("direction"), fields.get("priority"), fields.get("plan_id")
    length, digest = fields.get("bytes"), fields.get("sha256")
    expected = {"direction", "priority", "bytes", "sha256", *(("plan_id",) if direction == "sent" else ())}
    checks = (
        (set(fields) == expected, f"fields {sorted(fields)}, not {sorted(expected)}"),
        (direction in DIRECTIONS and priority in PRIORITIES, f"direction {direction!r} or priority {priority!r}"),
        (_count(plan_id) if direction == "sent" else plan_id is None, f"plan id {plan_id!r}"),
        (_count(length), f"length {length!r}"),
        (isinstance(digest, str) and SHA256.fullmatch(digest) is not None, f"sha256 {digest!r}"),
    )
    for passed, why in checks:
        if not passed:
            raise DigestRecordError(path, number, why)
    return FrameLine(
        direction=cast("str", direction),
        priority=cast("str", priority),
        plan_id=cast("int | None", plan_id),
        length_bytes=cast("int", length),
        sha256=cast("str", digest),
    )


def _count(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def hop(sender: str, sent: Sequence[FrameLine], receiver: str, received: Sequence[FrameLine]) -> Hop:
    """The comparison of what `sender` recorded sending with what `receiver` recorded receiving, per priority."""
    matched, unreceived, unsent = 0, 0, 0
    mismatched: list[str] = []
    for priority in PRIORITIES:
        out = [line for line in sent if line.direction == "sent" and line.priority == priority]
        into = [line for line in received if line.direction == "received" and line.priority == priority]
        for index, (wrote, read) in enumerate(zip(out, into, strict=False)):
            if (wrote.length_bytes, wrote.sha256) == (read.length_bytes, read.sha256):
                matched += 1
            else:
                mismatched.append(f"{priority} frame {index} (plan {wrote.plan_id})")
        unreceived += max(len(out) - len(into), 0)
        unsent += max(len(into) - len(out), 0)
    return Hop(
        sender=sender,
        receiver=receiver,
        sent=sum(line.direction == "sent" for line in sent),
        received=sum(line.direction == "received" for line in received),
        matched=matched,
        mismatched=tuple(mismatched),
        unreceived=unreceived,
        unsent=unsent,
    )


def ring_hops(node_ids: Sequence[str], records: Sequence[Sequence[FrameLine]]) -> list[Hop]:
    """Every hop of a ring, from each stage to the next and from the last back to the first, given each stage's node
    id and digest record in ring order."""
    count = len(records)
    return [
        hop(node_ids[index], records[index], node_ids[(index + 1) % count], records[(index + 1) % count])
        for index in range(count)
    ]
