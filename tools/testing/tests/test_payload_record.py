"""The frame payload record's reader refuses a record that is not whole and authentic (PAYLOADS-3).

Each case writes a record through the engine's own recorder (`pluralis.engine.frames.payloads`), from frames the test
kit builds, then changes one part of it as a box's copy could arrive changed, and reads it back."""

import json
from collections.abc import Callable
from pathlib import Path

import msgspec
import pytest
import torch

from pluralis.contracts.plan import Operation, Plan, PlanRow
from pluralis.engine.frames.payloads import INDEX_FILE, FramePayloads, received_file
from pluralis.testing.frames import build_frame
from pluralis.testing.payloads import PayloadRecordError, read_payload_record

pytestmark = pytest.mark.unit


def recorded(folder: Path) -> Path:
    """A record of two received prefill frames and one sent, as a stage writes it."""
    payloads = FramePayloads(folder)
    for plan_id, start in ((1, 0), (2, 4)):
        row = PlanRow(
            session_id="s-1",
            session_epoch=1,
            start_position=start,
            position_count=4,
            tap_count=4,
            token_ids=(1, 2, 3, 4),
        )
        plan = Plan(
            ring_epoch=1,
            fencing_token=1,
            plan_id=plan_id,
            operation=Operation.PREFILL,
            rows=(row,),
            released_sessions=(),
        )
        frame = build_frame(plan, torch.ones(4, 2, 8, dtype=torch.bfloat16) * plan_id, ())
        payloads.received("prefill", frame)
        payloads.sent("prefill", frame)
    payloads.close()
    return folder


def lines(folder: Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in (folder / INDEX_FILE).read_text().splitlines()]


def rewrite(folder: Path, change: Callable[[list[dict[str, object]]], list[dict[str, object]]]) -> None:
    (folder / INDEX_FILE).write_text("".join(json.dumps(line) + "\n" for line in change(lines(folder))))


def flip_byte(folder: Path) -> None:
    path = folder / received_file("prefill")
    data = bytearray(path.read_bytes())
    data[-1] ^= 1
    path.write_bytes(bytes(data))


def append_byte(folder: Path) -> None:
    with (folder / received_file("prefill")).open("ab") as file:
        file.write(b"\0")


CASES = [
    pytest.param(lambda f: rewrite(f, lambda ls: ls[:-1]), "does not end with its end line", id="no-end-line"),
    pytest.param(lambda f: rewrite(f, lambda ls: [*ls[:-1], {"lost": 1}]), "counts 1 frames never", id="a-lost-frame"),
    pytest.param(
        lambda f: rewrite(f, lambda ls: [{**ls[0], "stamps": []}, *ls[1:]]), "unknown field", id="a-stray-field"
    ),
    pytest.param(
        lambda f: rewrite(f, lambda ls: [{k: v for k, v in ls[0].items() if k != "offset"}, *ls[1:]]),
        "names no offset",
        id="a-received-line-without-its-offset",
    ),
    pytest.param(flip_byte, "not the payload its line's SHA-256 names", id="a-stored-byte-changed"),
    pytest.param(append_byte, "1 bytes past its last entry", id="a-byte-past-the-last-entry"),
    pytest.param(
        lambda f: rewrite(f, lambda ls: [{**ls[0], "bytes": int(str(ls[0]["bytes"])) + 1}, *ls[1:]]),
        "is not the",
        id="a-length-its-entry-does-not-have",
    ),
]


@pytest.mark.assertion("PAYLOADS-3")
@pytest.mark.parametrize(("change", "refusal"), CASES)
def test_the_reader_refuses_a_record_that_is_not_whole_and_authentic(tmp_path, change, refusal):
    """A record with no end line, a lost frame, a field the record never writes, a received line with no offset, a
    stored byte changed, bytes past its last entry, or a length its entry does not have is refused by name, and the
    record as written reads whole. A reader that trusted a copy from a box would replay a frame no stage received."""
    folder = recorded(tmp_path / "record")
    record = read_payload_record(folder)
    whole = ([line.plan_id for line, _ in record.payloads("prefill")], len(record.stream("sent", "prefill")))
    change(folder)
    with pytest.raises((PayloadRecordError, msgspec.ValidationError), match=refusal):
        read_payload_record(folder)
    assert whole == ([1, 2], 2)


@pytest.mark.assertion("PAYLOADS-3")
def test_a_record_read_whole_refuses_a_stored_payload_changed_after_its_reading(tmp_path):
    """A record read whole, one of whose stored payloads then changes on the disk, refuses that payload when it hands
    it out. A reader that checked the files only once, when the record was read, would hand replay bytes no stage
    received."""
    folder = recorded(tmp_path / "record")
    record = read_payload_record(folder)
    flip_byte(folder)
    with pytest.raises(PayloadRecordError, match="not the payload its line's SHA-256 names"):
        list(record.payloads("prefill"))
