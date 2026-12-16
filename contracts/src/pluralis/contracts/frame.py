"""Frame v1 is the message one stage sends the next. It has a 14-byte binary prefix, a canonical JSON header, then
the payload.

The prefix is read before anything is allocated. It holds the magic `LMPF`, a u16 version, a u32 header length and a
u32 payload length, little-endian. A reader learns where the frame ends without parsing JSON and refuses a length
above its bound first, so a lying peer cannot make a stage allocate. The header carries the round's plan, one
descriptor per tensor in the payload and one stamp per stage the frame has passed. The shape follows safetensors,
the usual JSON-header-plus-raw-tensors format: a little-endian length, a JSON header naming each tensor's dtype,
shape and byte range, then the bytes. The frame leaves out two safetensors features. One is the name-keyed map,
which an ordered list replaces so the canonical form stays free of unordered containers. The other is the free-form
metadata.

The payload's tensors are packed in descriptor order from offset 0, each offset a multiple of its element size, and
the last one ends at the payload's end, so every byte is accounted for. That alignment is relative to the payload's
first byte. The payload starts after the 14-byte prefix and a header of any length (at byte 506 of the
`frame-decode` golden), so its address in a buffer is in general not aligned. A consumer that makes a typed view of
a tensor first puts the payload at an address that is a multiple of the widest element size, either by receiving the
frame into such a buffer or by copying the payload. A `raw` tensor's byte length must equal the shape's element
count times the element size. An `ans` tensor's bytes are nvCOMP's ANS stream of the tensor's raw bytes, so its byte
length is the stream's and its decoder, not the frame, checks the decoded size against the shape; a sender puts its
raw tensors first, so a stream of any length leaves every raw offset aligned.

A sender writes a frame straight into its send buffer. `frame_head` encodes the header first, so the frame's length
is known before the buffer is acquired, then the head and the payload are written into the buffer, each once.
`encode_frame` builds the same bytes in one joined copy, for the goldens and the tests.
"""

import math
import struct
from collections.abc import Buffer, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Annotated, Final, NamedTuple

import msgspec

from pluralis.contracts.canonical import byte_view, decode_canonical, encode_canonical
from pluralis.contracts.errors import ContractError, ErrorCode
from pluralis.contracts.limits import (
    MAX_DIMENSION,
    MAX_HEADER_BYTES,
    MAX_PAYLOAD_BYTES,
    MAX_STAGES,
    MAX_TENSOR_RANK,
    MAX_TENSORS,
)
from pluralis.contracts.plan import Plan, check_plan
from pluralis.contracts.scalars import Contract
from pluralis.contracts.stamps import StageStamp

MAGIC: Final = b"LMPF"
FRAME_VERSION: Final = 1
# why: little-endian, as safetensors writes its header length and as every supported host stores the payload's tensors
_PREFIX: Final = struct.Struct("<4sHII")
PREFIX_BYTES: Final = _PREFIX.size


class Dtype(StrEnum):
    """A tensor's element type, named as safetensors names it."""

    BF16 = "BF16"
    F16 = "F16"
    F32 = "F32"
    F8_E4M3 = "F8_E4M3"
    F8_E5M2 = "F8_E5M2"
    I32 = "I32"
    I64 = "I64"
    U8 = "U8"


# units: bytes per element
ELEMENT_BYTES: Final[Mapping[Dtype, int]] = {
    Dtype.BF16: 2,
    Dtype.F16: 2,
    Dtype.F32: 4,
    Dtype.F8_E4M3: 1,
    Dtype.F8_E5M2: 1,
    Dtype.I32: 4,
    Dtype.I64: 8,
    Dtype.U8: 1,
}


class Codec(StrEnum):
    """How a tensor's bytes are encoded on the wire: `raw` sends them as they are in memory, and `ans` sends nvCOMP's
    ANS stream of them, whose length is the stream's and not the shape's."""

    RAW = "raw"
    ANS = "ans"


ByteCount = Annotated[int, msgspec.Meta(ge=0, le=MAX_PAYLOAD_BYTES)]
Dimension = Annotated[int, msgspec.Meta(ge=0, le=MAX_DIMENSION)]


class TensorDescriptor(Contract, frozen=True, kw_only=True):
    """One tensor of the payload: its name, element type, shape, codec and byte range within the payload."""

    name: Annotated[str, msgspec.Meta(pattern=r"^[a-z][a-z0-9_]{0,63}(?!\n)$")]
    dtype: Dtype
    shape: Annotated[tuple[Dimension, ...], msgspec.Meta(max_length=MAX_TENSOR_RANK)]
    codec: Codec
    byte_offset: ByteCount
    byte_length: ByteCount


class FrameHeader(Contract, frozen=True, kw_only=True):
    """The header of frame v1: the round's plan, the payload's tensors and the stamps of the stages passed so far."""

    plan: Plan
    tensors: Annotated[tuple[TensorDescriptor, ...], msgspec.Meta(max_length=MAX_TENSORS)]
    # why: one {arrival_us, started_us, departure_us} object per stage passed, in ring order; the JSON array is its
    # own length prefix, so the header fixes no ring size, and MAX_STAGES only bounds what a decoder parses
    stage_stamps: Annotated[tuple[StageStamp, ...], msgspec.Meta(max_length=MAX_STAGES)]


class Prefix(NamedTuple):
    """The 14-byte prefix's fields after the magic: the frame version and the two lengths in bytes."""

    version: int
    header_length: int
    payload_length: int


@dataclass(frozen=True, slots=True, kw_only=True)
class Frame:
    """A decoded frame holds its header and a view of its payload in the buffer it was decoded from, never a copy."""

    header: FrameHeader
    payload: memoryview


def read_prefix(data: Buffer) -> Prefix:
    """The prefix of `data`, refused by name when it is short, foreign, of another version, or claims a header or a
    payload above its bound. Only the first 14 bytes are read, so a peer's lengths are checked before any allocation.
    A buffer that is not one flat run of unsigned bytes raises `TypeError` (`byte_view`).
    """
    view = byte_view(data)
    if view.nbytes < PREFIX_BYTES:
        raise ContractError(ErrorCode.TRUNCATED, f"{view.nbytes} bytes hold no {PREFIX_BYTES}-byte prefix")
    magic, version, header_length, payload_length = _PREFIX.unpack_from(view)
    if magic != MAGIC:
        raise ContractError(ErrorCode.BAD_MAGIC, f"the frame starts with {bytes(magic)!r}, not {MAGIC!r}")
    if version != FRAME_VERSION:
        raise ContractError(ErrorCode.UNSUPPORTED_VERSION, f"frame version {version}; this decoder reads 1")
    if header_length > MAX_HEADER_BYTES:
        detail = f"a {header_length}-byte header exceeds the bound of {MAX_HEADER_BYTES}"
        raise ContractError(ErrorCode.HEADER_TOO_LARGE, detail)
    if payload_length > MAX_PAYLOAD_BYTES:
        detail = f"a {payload_length}-byte payload exceeds the bound of {MAX_PAYLOAD_BYTES}"
        raise ContractError(ErrorCode.PAYLOAD_TOO_LARGE, detail)
    return Prefix(version=version, header_length=header_length, payload_length=payload_length)


def encode_frame(header: FrameHeader, payload: Buffer) -> bytes:
    """The frame's bytes: the prefix, the header's canonical JSON, then the payload. The encoder trusts its caller."""
    header_bytes = encode_canonical(header)
    body = memoryview(payload)
    return b"".join((_PREFIX.pack(MAGIC, FRAME_VERSION, len(header_bytes), body.nbytes), header_bytes, body))


@dataclass(frozen=True, slots=True, kw_only=True)
class FrameHead:
    """A frame's first bytes, known before its buffer exists. They are the header's canonical JSON and the payload's
    length, which fix the prefix and the frame's length. A sender sizes its send buffer to `length`, writes the head
    into it with `write` and puts the payload's bytes at `payload_offset`, so no joined copy of the frame is made.
    The result is `encode_frame`'s bytes."""

    header_bytes: bytes
    payload_length: int

    @property
    def payload_offset(self) -> int:
        """Where the payload starts in the frame, after the 14-byte prefix and the header."""
        return PREFIX_BYTES + len(self.header_bytes)

    @property
    def length(self) -> int:
        """The whole frame's length in bytes."""
        return self.payload_offset + self.payload_length

    def write(self, target: memoryview) -> None:
        """Write the prefix and the header into the first `payload_offset` bytes of `target`, one flat run of at
        least `length` bytes; the bytes from `payload_offset` on are the payload's, which the caller writes."""
        _PREFIX.pack_into(target, 0, MAGIC, FRAME_VERSION, len(self.header_bytes), self.payload_length)
        target[PREFIX_BYTES : self.payload_offset] = self.header_bytes


def frame_head(header: FrameHeader, payload_length: int) -> FrameHead:
    """The head of a frame whose payload is `payload_length` bytes. The encoder trusts its caller."""
    return FrameHead(header_bytes=encode_canonical(header), payload_length=payload_length)


def decode_frame(data: Buffer) -> Frame:
    """Decode one whole frame: the prefix, then exactly the declared lengths, then the header and its invariants.

    A buffer that is not one flat run of unsigned bytes raises `TypeError` before anything is read (`byte_view`).
    Refusals, in order: the prefix's (`read_prefix`), `truncated` or `trailing_bytes` when the buffer is not exactly
    the declared length, `header_invalid` for a header that is not the canonical encoding of a valid header, then the
    plan (`check_plan`: the rows' `duplicate_session`, `row_token_count_mismatch` and `row_tap_count_too_large`, then
    `plan_empty`, then
    `release_operation_invalid`, then `duplicate_session` for a release) and the tensor layout
    (`tensor_layout_invalid`, `tensor_size_mismatch`)."""
    view = byte_view(data)
    prefix = read_prefix(view)
    end = PREFIX_BYTES + prefix.header_length + prefix.payload_length
    if view.nbytes < end:
        raise ContractError(ErrorCode.TRUNCATED, f"{view.nbytes} bytes of a {end}-byte frame")
    if view.nbytes > end:
        raise ContractError(ErrorCode.TRAILING_BYTES, f"{view.nbytes - end} bytes after a {end}-byte frame")
    header_end = PREFIX_BYTES + prefix.header_length
    # why: a frame header refuses unknown fields and holds no union, so msgspec never skips a value in it and each
    # frame is spared the depth scan (CANONICAL-5)
    header = decode_canonical(
        view[PREFIX_BYTES:header_end],
        FrameHeader,
        code=ErrorCode.HEADER_INVALID,
        max_bytes=MAX_HEADER_BYTES,
        max_depth=None,
    )
    check_plan(header.plan)
    check_tensors(header.tensors, payload_length=prefix.payload_length)
    return Frame(header=header, payload=view[header_end:end])


def check_tensors(tensors: Sequence[TensorDescriptor], *, payload_length: int) -> None:
    """Refuse a tensor layout that repeats a name, leaves a gap or an overlap, misaligns an element, does not end at
    the payload's end, or gives a raw tensor a byte length its shape contradicts. An `ans` tensor's length is its
    stream's, which only its decoder can check against the shape."""
    cursor = 0
    names: set[str] = set()
    for index, tensor in enumerate(tensors):
        element_bytes = ELEMENT_BYTES[tensor.dtype]
        if tensor.name in names:
            raise ContractError(ErrorCode.TENSOR_LAYOUT_INVALID, f"tensors[{index}]: the name {tensor.name!r} repeats")
        if tensor.byte_offset != cursor:
            detail = f"tensors[{index}]: starts at byte {tensor.byte_offset}, the packed layout puts it at {cursor}"
            raise ContractError(ErrorCode.TENSOR_LAYOUT_INVALID, detail)
        if tensor.byte_offset % element_bytes:
            detail = (
                f"tensors[{index}]: byte {tensor.byte_offset} is not a multiple of the {element_bytes}-byte element"
            )
            raise ContractError(ErrorCode.TENSOR_LAYOUT_INVALID, detail)
        # invariant: a raw tensor's byte length is its element count times its size; a zero dimension makes the count
        # zero however large the others are, and the Rust decoder agrees
        expected = math.prod(tensor.shape) * element_bytes
        if tensor.codec is Codec.RAW and tensor.byte_length != expected:
            detail = f"tensors[{index}]: shape {list(tensor.shape)} needs {expected} bytes, not {tensor.byte_length}"
            raise ContractError(ErrorCode.TENSOR_SIZE_MISMATCH, detail)
        names.add(tensor.name)
        cursor += tensor.byte_length
    if cursor != payload_length:
        detail = f"the tensors cover {cursor} bytes of a {payload_length}-byte payload"
        raise ContractError(ErrorCode.TENSOR_LAYOUT_INVALID, detail)
