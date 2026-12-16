"""Every decoder reads one flat, contiguous run of unsigned bytes from any exporter, in place.

A buffer of another layout is the calling code's fault, never a peer's, so it raises `TypeError` naming the layout
before anything is read, instead of a contract refusal that would blame the bytes.
"""

import re
from pathlib import Path

import pytest

from pluralis.contracts.frame import decode_frame, read_prefix
from pluralis.contracts.manifest import decode_manifest
from pluralis.contracts.probe_report import decode_probe_report
from pluralis.contracts.round_record import decode_round_record
from pluralis.testing.corpus_values import FRAME_FP8, FRAME_FP8_PAYLOAD
from pluralis.testing.lanes import find_root

GOLDENS = find_root(Path(__file__).resolve().parent) / "contracts" / "goldens"
PLAN_FRAME = (GOLDENS / "frame" / "frame-plan-prefill.bin").read_bytes()
FP8_FRAME = (GOLDENS / "frame" / "frame-fp8.bin").read_bytes()
MANIFEST = (GOLDENS / "manifest" / "manifest-flash-tcp.bin").read_bytes()
RECORD = (GOLDENS / "round-record" / "round-record-decode.bin").read_bytes()
REPORT = (GOLDENS / "probe-report" / "probe-report-reachable.bin").read_bytes()

ALONE = bytearray(FP8_FRAME)
# why: one frame at byte 7 of a larger receive buffer, an odd address, as the transport cuts frames from a stream
RECEIVED = bytearray(7) + ALONE + bytearray(1)


def _even(data: bytes) -> bytes:
    """`data` with one zero byte added when its length is odd, so that a u16 view and a two-row view of it exist; a
    decoder refuses either view by its layout before it reads a byte, so the padding changes nothing it checks."""
    return data + bytes(len(data) % 2)


def _strided(data: bytes) -> memoryview:
    """The bytes of `data` sit at every other position of a buffer twice as long, so the view holds the right bytes
    but is not one run."""
    spread = bytearray(2 * len(data))
    spread[::2] = data
    return memoryview(spread)[::2]


@pytest.mark.assertion("BUFFER-1")
@pytest.mark.parametrize(
    ("decode", "view", "named"),
    [
        (decode_frame, memoryview(_even(PLAN_FRAME)).cast("H"), "format 'H'"),
        (decode_frame, memoryview(PLAN_FRAME).cast("c"), "format 'c'"),
        (decode_frame, memoryview(_even(PLAN_FRAME)).cast("B", (2, len(_even(PLAN_FRAME)) // 2)), "2-dimensional"),
        (decode_frame, _strided(PLAN_FRAME), "not contiguous"),
        (read_prefix, memoryview(_even(PLAN_FRAME)).cast("H"), "format 'H'"),
        (decode_manifest, memoryview(_even(MANIFEST)).cast("H"), "format 'H'"),
        (decode_round_record, memoryview(RECORD).cast("c"), "format 'c'"),
        (decode_probe_report, _strided(REPORT), "not contiguous"),
    ],
    ids=[
        "frame-as-u16",
        "frame-as-char",
        "frame-in-two-rows",
        "frame-strided",
        "prefix-as-u16",
        "manifest-as-u16",
        "record-as-char",
        "report-strided",
    ],
)
def test_a_buffer_that_is_not_one_run_of_unsigned_bytes_is_refused_by_its_layout(decode, view, named):
    """Good bytes cast to another view are the cases in question. A u16 view slices the header by element, a char
    view compares unequal to the canonical bytes, a two-row view slices by row, and a strided view is not one run,
    so a decoder would refuse good bytes as malformed, escape with a BufferError or read the prefix of a buffer it
    then misreads."""
    with pytest.raises(TypeError, match=re.escape(named)):
        decode(view)


@pytest.mark.assertion("BUFFER-1")
@pytest.mark.parametrize(
    ("buffer", "exporter"),
    [(ALONE, ALONE), (memoryview(RECEIVED)[7:-1], RECEIVED)],
    ids=["bytearray", "view-into-a-larger-receive-buffer"],
)
def test_a_frame_in_a_receive_buffer_decodes_in_place(buffer, exporter):
    """The transport hands a decoder either a bytearray or a view of one frame inside a larger receive buffer. A
    check that refused either would refuse every frame, and a decoder that copied would add a payload copy per
    frame. The payload is the frame's last 96 bytes, borrowed from the same exporter."""
    frame = decode_frame(buffer)
    assert frame.header == FRAME_FP8
    assert bytes(frame.payload) == FRAME_FP8_PAYLOAD
    assert frame.payload.obj is exporter
