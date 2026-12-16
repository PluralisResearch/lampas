"""The hop comparison over frame digest records (FIDELITY-1) and the advertised address of a remote stage (REMOTE-3).

Every record here is written by hand: a frame is its direction, priority, plan id, length and a digest made of one
repeated hex digit, so a reader sees which frames pair up.
"""

import json
from pathlib import Path

import pytest

from pluralis.cli.remote import advertised, ready_look
from pluralis.testing.fidelity import DigestRecordError, FrameLine, hop, read_frame_digests

# why: one whole received line and the end a record's close writes, which every record read from a file carries
GOOD = {"direction": "received", "priority": "prefill", "bytes": 3, "sha256": "b" * 64}
END = {"lost": 0}


def sent(priority: str, plan_id: int, digit: str, length: int = 100) -> FrameLine:
    return FrameLine(direction="sent", priority=priority, plan_id=plan_id, length_bytes=length, sha256=digit * 64)


def received(priority: str, digit: str, length: int = 100) -> FrameLine:
    return FrameLine(direction="received", priority=priority, plan_id=None, length_bytes=length, sha256=digit * 64)


@pytest.mark.unit
@pytest.mark.assertion("FIDELITY-1")
@pytest.mark.parametrize(
    ("into", "expected"),
    [
        ([received("decode", "a"), received("prefill", "b"), received("decode", "c")], (3, (), 0, 0, True)),
        ([received("decode", "a"), received("prefill", "b")], (2, (), 1, 0, True)),
        (
            [received("decode", "a"), received("prefill", "b"), received("decode", "f")],
            (2, ("decode frame 1 (plan 3)",), 0, 0, False),
        ),
        (
            [received("decode", "a"), received("prefill", "b"), received("decode", "c", length=99)],
            (2, ("decode frame 1 (plan 3)",), 0, 0, False),
        ),
        ([received("decode", "c"), received("prefill", "b")], (1, ("decode frame 0 (plan 1)",), 1, 0, False)),
        (
            [received("decode", "a"), received("prefill", "b"), received("decode", "c"), received("prefill", "d")],
            (3, (), 0, 1, False),
        ),
    ],
    ids=[
        "whole",
        "last-frame-in-flight",
        "changed-bytes",
        "changed-length",
        "frame-lost-mid-stream",
        "frame-from-nowhere",
    ],
)
def test_a_hop_pairs_frames_in_stream_order_per_priority(into, expected):
    """The sender wrote decode a, prefill b, decode c. A hop is whole when every received frame pairs with the sent
    frame at its place in its priority's stream; a changed frame, a frame lost before the end of its stream and a
    frame no one sent are not, while frames still in flight at the end only count as unreceived. A comparison that
    pairs across priorities, ignores the length, or lets a lost frame pass as in flight fails."""
    out = [sent("decode", 1, "a"), sent("prefill", 2, "b"), sent("decode", 3, "c")]
    result = hop("head", out, "body", into)
    assert (result.matched, result.mismatched, result.unreceived, result.unsent, result.whole) == expected


@pytest.mark.unit
@pytest.mark.assertion("FIDELITY-1")
@pytest.mark.parametrize(
    ("out", "into"),
    [([sent("decode", 1, "a"), sent("prefill", 2, "b")], []), ([], [])],
    ids=["no-frame-received", "both-records-empty"],
)
def test_a_hop_whose_receiver_recorded_no_frame_is_never_whole(out, into):
    """A receiver's record without a single received frame, beside a sender's that sent two or sent nothing, holds no
    evidence that the hop carried a frame, so the hop is not whole, though nothing differs and nothing came from
    nowhere. A check that reads the absence of a mismatch as whole passes a run whose digest records lost every
    received entry or were emptied."""
    assert hop("head", out, "body", into).whole is False


@pytest.mark.unit
@pytest.mark.assertion("FIDELITY-1")
@pytest.mark.parametrize(
    "line",
    [
        {"direction": "sent", "priority": "decode", "bytes": 10, "sha256": "a" * 64},
        {"direction": "received", "priority": "decode", "plan_id": 4, "bytes": 10, "sha256": "a" * 64},
        {"direction": "sent", "priority": "verify", "plan_id": 4, "bytes": 10, "sha256": "a" * 64},
        {"direction": "received", "priority": "decode", "bytes": -1, "sha256": "a" * 64},
        {"direction": "received", "priority": "decode", "bytes": 10, "sha256": "a" * 12},
        {"direction": "received", "priority": "decode", "bytes": 10, "sha256": "z" * 64},
        {"direction": "sent", "priority": "decode", "plan_id": None, "bytes": 10, "sha256": "a" * 64},
    ],
    ids=[
        "sent-without-plan",
        "received-with-plan",
        "unknown-priority",
        "negative-length",
        "short-digest",
        "digest-not-hex",
        "sent-with-a-null-plan",
    ],
)
def test_a_digest_record_line_outside_the_records_shape_is_refused_by_its_line(tmp_path: Path, line):
    """A record line missing a field the stage writes, carrying one it never writes, or holding a value of the wrong
    shape is refused by its line number, so a damaged record never compares as whole."""
    path = tmp_path / "frame-digests.jsonl"
    path.write_text(f"{json.dumps(GOOD)}\n{json.dumps(line)}\n{json.dumps(END)}\n", encoding="utf-8")
    with pytest.raises(DigestRecordError, match="line 2"):
        read_frame_digests(path)


@pytest.mark.unit
@pytest.mark.assertion("FIDELITY-1")
@pytest.mark.parametrize(
    ("text", "refusal"),
    [
        (f"{json.dumps(GOOD)}\n{json.dumps(GOOD)[:30]}\n{json.dumps(END)}\n", r"line 2: not JSON"),
        (f"{json.dumps(GOOD)}\n", r"line 1: not the record's end line"),
        ("", r"line 1: not the record's end line"),
        (f"{json.dumps(GOOD)}\n{json.dumps({'lost': 2})}\n", r"line 2: 2 frames were never recorded"),
        (f"{json.dumps(END)}\n{json.dumps(GOOD)}\n", r"line 2: not the record's end line"),
    ],
    ids=[
        "a-line-cut-mid-object",
        "no-end-line",
        "an-empty-record",
        "an-end-that-lost-frames",
        "an-end-before-a-frame",
    ],
)
def test_a_digest_record_that_is_cut_or_lost_frames_is_refused_by_its_file_and_line(tmp_path: Path, text, refusal):
    """A line cut mid-object after a whole one, a record with no end line or no line at all, as a stage killed before
    its close leaves, an end line counting frames its writer never recorded, and an end line before a frame are each
    refused naming the record's file and the line. A reader that let a cut record through would read its missing last
    frames as frames still in flight, and the hop as whole."""
    path = tmp_path / "frame-digests.jsonl"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(DigestRecordError, match=rf"{path.name} {refusal}"):
        read_frame_digests(path)


@pytest.mark.unit
@pytest.mark.assertion("REMOTE-3")
@pytest.mark.parametrize(
    ("advertise", "expected"),
    [
        ("203.0.113.7:41234", "c0ffee@203.0.113.7:41234"),
        (None, "c0ffee@172.17.0.2:41234,[fd00::2]:41234"),
    ],
    ids=["public-address", "ready-line-kept"],
)
def test_a_remote_stage_is_dialled_at_its_advertised_address_under_its_own_endpoint_id(advertise, expected):
    """A stage bound on every interface of a box names its container's addresses in its ready line; its peers dial the
    box's public address under the endpoint id from that line. A launcher that keeps the container's addresses, or
    drops the endpoint id, gives a manifest no peer can dial."""
    assert advertised("c0ffee@172.17.0.2:41234,[fd00::2]:41234", advertise) == expected


@pytest.mark.unit
@pytest.mark.assertion("REMOTE-3")
@pytest.mark.parametrize(
    ("look", "expected"),
    [
        ("Welcome to vast.ai\nHave fun!\npoll: running\nready c0ffee@0.0.0.0:41871\n", (None, "c0ffee@0.0.0.0:41871")),
        ("Welcome to vast.ai\npoll: running\n", (None, None)),
        ("Welcome to vast.ai\npoll: 1\n", (1, None)),
    ],
    ids=["ready-after-a-banner", "still-starting", "ended-before-ready"],
)
def test_one_look_at_a_starting_stage_finds_its_ready_line_after_a_login_banner(look, expected):
    """One look at a stage starting on its box gives its address once its log holds a ready line, past the banner a
    box's login shell writes first; while it runs without one, nothing; once its script ended without one, its exit
    status. A reader that takes the banner's first line, or reads a running stage as ended, gives a wrong answer."""
    assert ready_look(look) == expected
