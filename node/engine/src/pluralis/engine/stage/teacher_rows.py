"""The teacher-forced rows record keeps, for the correctness check, the row a test ring's tail computed at each
position of a forced continuation: the logits as the stage model gave them, the token the device ranked first, and the
teacher token's log-probability.

Precedent: llama.cpp's KL-divergence tool, whose base run saves every position's logits to one file that the compared
run reads back (`tools/perplexity/perplexity.cpp`, `--kl-divergence-base`, MIT). The file `teacher-rows.bin` beside the
node's record holds a header, then one fixed-size row after another. The header is its length as a little-endian u64,
then `RowsHeader` in JSON, at most MAX_HEADER_BYTES: the format's version, the model, the vocabulary, the logits' dtype
(`float32`, every plugin's, or `float64`), the bytes of one row and the wall-clock time the file was opened, UTC. Rows
start at the first multiple of ROW_ALIGNMENT after the header. A row is ROW_FIELDS, little-endian: the prompt's and the
continuation's SHA-256 (`executor.token_digest`), the path's code (its index in `TeacherPath`), the position, the
continuation's length L, the teacher token, the device's argmax and the teacher token's log-probability in fp64; then
the vocabulary's logits in their own dtype, the row padded with zeros to a multiple of ROW_ALIGNMENT. Rows go in the
order the tail computed them, which is position order within a session. Every number is little-endian, the byte order
of every machine the ring runs on, which `write` refuses to run without.

The file opens at the first row, so a test ring that serves no forced request writes none, and every `write` flushes,
so a crash loses no row a call returned from. A write costs the tail one copy of the rows' logits to the host, straight
into the bytes written, on test rings only; no run that measures a rate forces a continuation."""

import struct
import sys
import weakref
from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Annotated, BinaryIO, Final, Literal

import msgspec
import torch
from torch import Tensor

from pluralis.engine.executor import ForcedContinuation, TeacherPath
from pluralis.engine.ports import ClockPort

TEACHER_ROWS_FILE: Final = "teacher-rows.bin"
TEACHER_ROWS_VERSION: Final = 1
HEADER_LENGTH: Final = struct.Struct("<Q")
# why: prompt SHA-256, continuation SHA-256, path code, position, length L, teacher token, device argmax, then the
# teacher token's fp64 log-probability; 112 bytes, so the logits after them start 16-aligned
ROW_FIELDS: Final = struct.Struct("<32s32sqqqqqd")
# units: bytes. why: a cache line, so every row, and the logits inside it, start aligned for a memory-mapped read
ROW_ALIGNMENT: Final = 64
PATH_CODES: Final = {path: code for code, path in enumerate(TeacherPath)}
# units: bytes. why: the header's JSON is about 150 bytes, so a reader refuses a longer one before reading it
MAX_HEADER_BYTES: Final = 4096
# why: the logits' dtypes the record stores, each wide enough to keep fp32's distinct values distinct; every plugin's
# head gives fp32 (`ports.StageOutput`), and a narrower dtype would invent ties
type LogitsDtype = Literal["float32", "float64"]
LOGITS_DTYPES: Final[Mapping[torch.dtype, LogitsDtype]] = {torch.float32: "float32", torch.float64: "float64"}
type Positive = Annotated[int, msgspec.Meta(ge=1)]


class RowsHeader(msgspec.Struct, frozen=True, kw_only=True):
    """The rows file's header: the format's version, the model the rows are of, the vocabulary, the logits' dtype by
    name, the bytes of one row, and the time the file was opened, timezone-aware. Its decoder refuses any other dtype,
    a vocabulary or a row size below 1 and a naive time, naming the field."""

    version: int
    model_id: str
    vocab_size: Positive
    logits_dtype: LogitsDtype
    row_bytes: Positive
    opened_at: Annotated[datetime, msgspec.Meta(tz=True)]


class LogitsDtypeError(TypeError):
    """Logits of a dtype the record doesn't store. This is an invariant of the plugin, whose head gives fp32."""

    def __init__(self, dtype: torch.dtype) -> None:
        super().__init__(f"the teacher-forced rows store float32 or float64 logits, not {dtype}")


class ByteOrderError(RuntimeError):
    """A machine whose byte order is not little-endian, which the rows file's logits would leave unreadable."""

    def __init__(self) -> None:
        super().__init__(f"the teacher-forced rows are written little-endian, and this machine is {sys.byteorder}")


def aligned(size: int) -> int:
    """`size` rounded up to a multiple of ROW_ALIGNMENT."""
    return -(-size // ROW_ALIGNMENT) * ROW_ALIGNMENT


def row_bytes(vocab_size: int, itemsize: int) -> int:
    """The bytes of one row: its fields, `vocab_size` logits of `itemsize` bytes, and the padding to the alignment."""
    return aligned(ROW_FIELDS.size + vocab_size * itemsize)


class TeacherRows:
    """Appends a test ring's teacher-forced rows of `model_id` to the file at `path`, opened at the first row with the
    wall-clock time `clock` gives, and flushed at every write. A record never closed has its file closed when it is
    collected or the process exits."""

    def __init__(self, path: Path, model_id: str, clock: ClockPort) -> None:
        self._path = path
        self._model_id = model_id
        self._clock = clock
        self._file: BinaryIO | None = None
        self._row_bytes = 0

    def write(
        self,
        forced: ForcedContinuation,
        first_position: int,
        logits: Tensor,
        teacher: Sequence[int],
        argmax: Sequence[int],
        logprobs: Sequence[float],
    ) -> None:
        """Append the rows of positions `first_position` onwards: `logits` [n, vocab] on any device, with each row's
        teacher token, the device's argmax and the teacher token's log-probability, flushed before this returns."""
        handle = self._open(logits)
        count, size = logits.size(0), self._row_bytes
        buffer = bytearray(count * size)
        rows = torch.frombuffer(buffer, dtype=torch.uint8).view(count, size)
        start = ROW_FIELDS.size
        rows[:, start : start + logits[0].nbytes].copy_(logits.contiguous().view(torch.uint8))
        code, length = PATH_CODES[forced.path], len(forced.tokens)
        for index in range(count):
            ROW_FIELDS.pack_into(
                buffer,
                index * size,
                forced.prompt_sha256,
                forced.continuation_sha256,
                code,
                first_position + index,
                length,
                teacher[index],
                argmax[index],
                logprobs[index],
            )
        handle.write(buffer)
        handle.flush()

    def _open(self, logits: Tensor) -> BinaryIO:
        """The open file, opened with its header at the first row, sized from that row's logits."""
        if self._file is not None:
            return self._file
        if sys.byteorder != "little":
            raise ByteOrderError
        dtype = LOGITS_DTYPES.get(logits.dtype)
        if dtype is None:
            raise LogitsDtypeError(logits.dtype)
        vocab_size = logits.size(-1)
        self._row_bytes = row_bytes(vocab_size, logits.element_size())
        header = msgspec.json.encode(
            RowsHeader(
                version=TEACHER_ROWS_VERSION,
                model_id=self._model_id,
                vocab_size=vocab_size,
                logits_dtype=dtype,
                row_bytes=self._row_bytes,
                opened_at=self._clock.wall(),
            )
        )
        self._path.parent.mkdir(parents=True, exist_ok=True)
        handle = self._path.open("xb")
        weakref.finalize(self, handle.close)
        lead = HEADER_LENGTH.size + len(header)
        handle.write(HEADER_LENGTH.pack(len(header)) + header + bytes(aligned(lead) - lead))
        self._file = handle
        return handle
