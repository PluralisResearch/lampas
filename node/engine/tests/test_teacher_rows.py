"""The teacher-forced rows file's bytes (ROWSFILE-1): the tail's writer against a file written out by hand from the
layout `stage.teacher_rows` documents, and the reader's refusal of headers it must not map."""

import hashlib
import struct
from datetime import UTC, datetime
from typing import Final

import msgspec
import pytest
import torch

from pluralis.engine.executor import ForcedContinuation, TeacherPath
from pluralis.engine.stage.teacher_rows import TeacherRows
from pluralis.testing.clock import FakeClock
from pluralis.testing.teacher import RowsFileError, read_rows

HEADER: Final = (
    b'{"version":1,"model_id":"toy","vocab_size":3,"logits_dtype":"float32","row_bytes":128,'
    b'"opened_at":"2026-11-03T00:00:00Z"}'
)
# why: written out field by field from the documented layout: the header's length in 8 bytes, the 121-byte header,
# zeros to offset 192, then one 128-byte row: the SHA-256 of "0,1,2,0,1,2" and of "2,0,1,1", the prefill path's code 1,
# position 5, length 4, teacher 2, argmax 0, the log-probability -0.5, the logits 1.0, -2.0 and 0.5 in fp32, and 4
# bytes of padding; every integer field differs from the others, so two fields swapped show
GOLDEN: Final = b"".join(
    (
        bytes.fromhex("7900000000000000"),
        HEADER,
        bytes(63),
        hashlib.sha256(b"0,1,2,0,1,2").digest(),
        hashlib.sha256(b"2,0,1,1").digest(),
        bytes.fromhex("0100000000000000050000000000000004000000000000000200000000000000"),
        bytes.fromhex("0000000000000000000000000000e0bf"),
        bytes.fromhex("0000803f000000c00000003f"),
        bytes(4),
    )
)


@pytest.mark.unit
@pytest.mark.assertion("ROWSFILE-1")
def test_the_writer_lays_out_the_documented_bytes(tmp_path):
    """One prefill-path row of a three-token vocabulary is GOLDEN byte for byte. A change to the header's fields, the
    alignment, a field's order or width, or the path codes, which the writer and the reader would make together and
    the ring's test would pass, fails here."""
    path = tmp_path / "rows.bin"
    record = TeacherRows(path, "toy", FakeClock(start_wall=datetime(2026, 11, 3, tzinfo=UTC)))
    forced = ForcedContinuation.of((0, 1, 2, 0, 1, 2), (2, 0, 1, 1), TeacherPath.PREFILL)
    record.write(forced, 5, torch.tensor([[1.0, -2.0, 0.5]]), (2,), (0,), (-0.5,))
    assert path.read_bytes() == GOLDEN


def forged(header: bytes) -> bytes:
    """A file of one 128-byte row of zeros under `header`, its length first."""
    lead = 8 + len(header)
    return struct.pack("<Q", len(header)) + header + bytes(-(-lead // 64) * 64 - lead) + bytes(128)


@pytest.mark.unit
@pytest.mark.assertion("ROWSFILE-1")
@pytest.mark.parametrize(
    ("contents", "error", "refused"),
    [
        pytest.param(forged(HEADER.replace(b"float32", b"object")), msgspec.ValidationError, "logits_dtype", id="obj"),
        pytest.param(
            forged(HEADER.replace(b"float32", b"float16")), msgspec.ValidationError, "logits_dtype", id="f16"
        ),
        pytest.param(
            forged(HEADER.replace(b'"vocab_size":3', b'"vocab_size":0')),
            msgspec.ValidationError,
            "vocab",
            id="vocab-0",
        ),
        pytest.param(forged(HEADER.replace(b"Z", b"")), msgspec.ValidationError, "opened_at", id="naive-time"),
        pytest.param(forged(HEADER + b" " * 4000), RowsFileError, "past the 4096", id="header-past-the-limit"),
        pytest.param(GOLDEN[:-1], RowsFileError, "not a whole number", id="cut-inside-a-row"),
    ],
)
def test_the_reader_refuses_a_header_it_must_not_map(tmp_path, contents, error, refused):
    """A header naming an object or fp16 dtype, a vocabulary of 0 or a naive time, a header past the limit, and a
    file cut inside a row are refused by name before any row is mapped, so a forged file can't make the reader treat
    its bytes as Python objects or as narrower logits than the tail stored."""
    path = tmp_path / "rows.bin"
    path.write_bytes(contents)
    with pytest.raises(error, match=refused):
        read_rows(path)
