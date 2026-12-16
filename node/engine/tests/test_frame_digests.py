"""The frame digest record's writer thread (DIGEST-2): a frame thread hands each frame's line to the record without
waiting on the record's file, and the record ends with the count of frames it never recorded.

The record's file is a FIFO the test reads, or holds unread, so a write to the file waits exactly when the test lets it
wait. The test hashes each frame with hashlib, apart from the record. Nothing of ours is faked.
"""

import hashlib
import json
import os
import threading
import time
from collections.abc import Callable
from pathlib import Path

import pytest

from pluralis.engine.config import DIGEST_QUEUE_LINES
from pluralis.engine.frames.digests import DigestRecordError, FrameDigests
from pluralis.testing.fidelity import FrameLine, read_frame_digests

# why: a FIFO holds at most 64 KiB unread on macOS and Linux, about 600 of the record's lines, so this many outlast it
FRAMES = 2000
# units: seconds the frame thread's calls may take while the file takes nothing: far over FRAMES hashes of a 4-byte
# frame and their queue appends, far under a wait for a file nobody reads
CALLS_S = 1.0


def fifo(tmp_path: Path) -> tuple[Path, int]:
    """A FIFO for the record and its reading end, opened without waiting for a writer."""
    path = tmp_path / "frame-digests.jsonl"
    os.mkfifo(path)
    return path, os.open(path, os.O_RDONLY | os.O_NONBLOCK)


def drained(reader: int) -> Callable[[], bytes]:
    """Read the FIFO on a thread of its own until the record's writer closes the file; the bytes it read, once it
    has."""
    os.set_blocking(reader, True)
    chunks: list[bytes] = []

    def read() -> None:
        while chunk := os.read(reader, 1 << 16):
            chunks.append(chunk)
        os.close(reader)

    thread = threading.Thread(target=read)
    thread.start()

    def result() -> bytes:
        thread.join()
        return b"".join(chunks)

    return result


def recorded_from_a_thread(record: FrameDigests, frames: list[bytes]) -> tuple[threading.Thread, bool]:
    """The frames recorded as received on a thread of their own, as the ingress records them; whether that thread
    had returned within CALLS_S."""
    calls = threading.Thread(target=lambda: [record.received("decode", frame) for frame in frames])
    calls.start()
    calls.join(CALLS_S)
    return calls, not calls.is_alive()


def line(frame: bytes) -> dict[str, object]:
    """The line a received decode frame is recorded under, from the test's own hash of its bytes."""
    digest = hashlib.sha256(frame).hexdigest()
    return {"direction": "received", "priority": "decode", "bytes": len(frame), "sha256": digest}


@pytest.mark.model
@pytest.mark.assertion("DIGEST-2")
def test_a_frame_thread_never_waits_on_the_records_file(tmp_path):
    """The record's file is a FIFO nobody reads yet, so a write to it waits once the FIFO is full: FRAMES frames
    recorded from one thread still return within a second, and once the FIFO is read every frame's line arrives in
    the order the frames came, then the record's end with no frame lost. A record that encoded, wrote or flushed a
    line on the frame thread would hold that thread, and so its hop, until the file took the line."""
    path, reader = fifo(tmp_path)
    record = FrameDigests(path)
    frames = [index.to_bytes(4, "big") for index in range(FRAMES)]

    calls, returned = recorded_from_a_thread(record, frames)
    read = drained(reader)
    calls.join()
    record.close()
    lines = [json.loads(text) for text in read().splitlines()]

    assert returned is True
    assert lines == [*(line(frame) for frame in frames), {"lost": 0}]


@pytest.mark.model
@pytest.mark.assertion("DIGEST-2")
def test_a_frame_that_finds_the_queue_full_is_counted_and_the_records_end_says_how_many(tmp_path):
    """With the FIFO unread, DIGEST_QUEUE_LINES frames and FRAMES more are recorded: the calls still return within a
    second, and once the FIFO is read the record holds the lines that found room, in the frames' order, and ends with
    the count of the rest, so its lines and that count make every frame and the count is not zero. A later frame can
    find room the writer made after an earlier one was counted, so the lines need not be the first frames. A queue
    with no bound would grow without one behind a stalled disk; one that dropped a line silently would leave a record
    that reads as whole."""
    path, reader = fifo(tmp_path)
    record = FrameDigests(path)
    frames = [index.to_bytes(4, "big") for index in range(DIGEST_QUEUE_LINES.value + FRAMES)]

    calls, returned = recorded_from_a_thread(record, frames)
    read = drained(reader)
    calls.join()
    record.close()
    *kept, end = [json.loads(text) for text in read().splitlines()]
    remaining = iter([line(frame) for frame in frames])

    assert returned is True
    assert all(one in remaining for one in kept)
    assert (len(kept) + end["lost"], end["lost"] > 0) == (len(frames), True)


@pytest.mark.model
@pytest.mark.assertion("DIGEST-2")
def test_a_close_whose_writer_cannot_write_raises_at_its_bound(tmp_path):
    """The FIFO stays unread through the record's close, so its writer cannot write the lines that wait: the close
    raises once its half-second bound has passed, naming the record. A close that returned would let a stage whose
    record was cut short pass, its last frames read as still in flight."""
    path, reader = fifo(tmp_path)
    record = FrameDigests(path, drain_s=0.5)
    for index in range(FRAMES):
        record.received("decode", index.to_bytes(4, "big"))

    started = time.monotonic()
    with pytest.raises(DigestRecordError, match=r"took no line for 0\.5 s"):
        record.close()
    elapsed = time.monotonic() - started
    drained(reader)()

    assert 0.5 <= elapsed < 1.5


# why: the record of a fixed run of frames, committed, so a change to the format or to its reader shows as a reviewed
# diff of these bytes, and a record an earlier stage wrote is still read the way the fidelity check reads it today
GOLDEN = Path(__file__).with_name("goldens") / "frame-digests.jsonl"


@pytest.mark.unit
@pytest.mark.assertion("DIGEST-4")
def test_a_records_bytes_are_the_committed_golden_which_the_fidelity_reader_reads_back(tmp_path, golden):
    """A record of three frames, a decode frame sent under plan 7, a prefill frame received and a decode frame
    received, holds the committed golden's bytes, its end line included, and the fidelity reader reads the golden back
    as those three frames, each its length and hashlib's SHA-256 of its bytes. A change to the format would only show
    as a record no reader of an earlier version, or of this one, takes."""
    path = tmp_path / "frame-digests.jsonl"
    record = FrameDigests(path)
    record.sent("decode", 7, b"head-to-body")
    record.received("prefill", b"chunk")
    record.received("decode", b"verify")
    record.close()

    golden(GOLDEN, path.read_bytes(), render=bytes.decode)

    assert read_frame_digests(GOLDEN) == [
        FrameLine(
            direction="sent",
            priority="decode",
            plan_id=7,
            length_bytes=12,
            sha256=hashlib.sha256(b"head-to-body").hexdigest(),
        ),
        FrameLine(
            direction="received",
            priority="prefill",
            plan_id=None,
            length_bytes=5,
            sha256=hashlib.sha256(b"chunk").hexdigest(),
        ),
        FrameLine(
            direction="received",
            priority="decode",
            plan_id=None,
            length_bytes=6,
            sha256=hashlib.sha256(b"verify").hexdigest(),
        ),
    ]
