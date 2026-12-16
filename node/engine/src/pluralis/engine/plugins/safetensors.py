"""The safetensors formats a checkpoint arrives in, a file's header and the index that shards a checkpoint over files.

Precedent: the format's specification and its reader in huggingface/safetensors v0.8.0 (Apache-2.0), `Metadata` and
its `validate` in `safetensors/src/tensor.rs`. A file starts with its header's length as 8 little-endian bytes, then
the header, a JSON object that maps each tensor's name to its dtype, its shape and its byte span (`data_offsets`) in
the data region after the header, beside an optional `__metadata__` object of strings. The spans cover the data region
whole, with no gap and no overlap, so no bytes can hide in a file. A sharded checkpoint's index,
`model.safetensors.index.json` as transformers writes it, maps each tensor's name to the file that holds it.

Changed from the reader: the header is bounded at 16 MiB, where the reader allows 100 MB; a duplicate key is refused,
where serde_json keeps the last one, since the format disallows them; a float, a non-finite constant and an integer of
more than 20 digits are refused anywhere in a header; a document nested deeper than its schema is refused before it is
parsed; a tensor's name is held to the characters checkpoints use; and only the dtypes torch reads whole bytes of are
known, so a sub-byte dtype (F4, F6) and the fnuz fp8 formats are refused by name. The index is held to the same JSON
rules, except that it may hold a finite float of at most 32 characters, since transformers can write the index's total
size as one (Qwen3.8-27B's index at revision 1d4bf0f2 holds `55562855904.0`). The index's schema leaves a float nowhere
but its metadata, which is read past, and holds each of its files to a plain name in the checkpoint's folder. Every
refusal is a `FormatError` whose fault is the code an operator reads, with a detail that names the file and what in it
was wrong. Left out: writing either format, and reading a header through a memory map, since the loader reads each
file once and in order.
"""

import json
import math
import re
import struct
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from enum import StrEnum
from types import MappingProxyType
from typing import Final, NoReturn

from pluralis.contracts.canonical import nesting_depth

# units: bytes. why: V4 Flash's largest header is 173,624 B for 1,576 tensors, and V4 Pro's files hold up to 2,344
# tensors, about 260 KB; 16 MiB keeps a 60x margin and bounds what a replaced file makes a stage read and parse before
# its digest is known
MAX_HEADER_BYTES: Final = 16 * 2**20
# units: bytes. why: V4 Pro's index is 11,651,606 B for 149,782 tensors; 64 MiB keeps a 5x margin
MAX_INDEX_BYTES: Final = 64 * 2**20
# units: bytes, the header's length as a little-endian unsigned 64-bit integer
LENGTH_PREFIX: Final = struct.Struct("<Q")
# why: a header nests three levels (the object, a tensor's entry, its shape) and so does an index (the object, its
# weight map); a deeper document is refused before it is parsed, so no parser recurses on a hostile file
_MAX_DEPTH: Final = 3
# why: every tensor of the checkpoints the plugins load has at most 4 dimensions
MAX_RANK: Final = 8
# why: the reader's shapes and offsets are 64-bit; JSON digits past 20 can name no such value
_MAX_DIGITS: Final = 20
# why: a float64 prints in at most 24 characters (17 significant digits, a sign, a point and a 5-character exponent),
# so 32 takes any float a writer prints and bounds what the parser converts
_MAX_FLOAT_CHARACTERS: Final = 32
_MAX_COUNT: Final = 2**64 - 1
# why: a span's begin and end
_OFFSET_COUNT: Final = 2
# why: the checkpoints the plugins load name their tensors with these characters, 46 of them at the longest in V4
# (`layers.10.attn.indexer.compressor.wgate.weight`) and about 70 in Qwen3.5, and a refusal prints a name, so a name
# stays plain text
_TENSOR_NAME: Final = re.compile(r"[A-Za-z0-9_.-]{1,256}")
# why: a file the index names sits in the checkpoint's folder itself; a name with a folder, or `.` and `..`, could
# reach outside it
_FILE_NAME: Final = re.compile(r"[A-Za-z0-9_-][A-Za-z0-9_.-]{0,255}")
METADATA_KEY: Final = "__metadata__"
_ENTRY_KEYS: Final = frozenset({"dtype", "shape", "data_offsets"})
_INDEX_KEYS: Final = frozenset({"metadata", "weight_map"})
# why: the format pads its header with spaces to a multiple of 8 bytes; an index is a JSON file, so any JSON whitespace
_HEADER_PADDING: Final = " "
_INDEX_PADDING: Final = " \t\r\n"


class StoredDtype(StrEnum):
    """A dtype a safetensors file stores a tensor in, by the format's own name."""

    BOOL = "BOOL"
    U8 = "U8"
    I8 = "I8"
    U16 = "U16"
    I16 = "I16"
    U32 = "U32"
    I32 = "I32"
    U64 = "U64"
    I64 = "I64"
    F16 = "F16"
    BF16 = "BF16"
    F32 = "F32"
    F64 = "F64"
    F8_E4M3 = "F8_E4M3"
    F8_E5M2 = "F8_E5M2"
    F8_E8M0 = "F8_E8M0"


# units: bytes per element
ITEM_BYTES: Final[Mapping[StoredDtype, int]] = MappingProxyType(
    {
        StoredDtype.BOOL: 1,
        StoredDtype.U8: 1,
        StoredDtype.I8: 1,
        StoredDtype.U16: 2,
        StoredDtype.I16: 2,
        StoredDtype.U32: 4,
        StoredDtype.I32: 4,
        StoredDtype.U64: 8,
        StoredDtype.I64: 8,
        StoredDtype.F16: 2,
        StoredDtype.BF16: 2,
        StoredDtype.F32: 4,
        StoredDtype.F64: 8,
        StoredDtype.F8_E4M3: 1,
        StoredDtype.F8_E5M2: 1,
        StoredDtype.F8_E8M0: 1,
    }
)


class FormatFault(StrEnum):
    """Why a checkpoint file's header or index is refused."""

    HEADER_TRUNCATED = "checkpoint_header_truncated"
    HEADER_TOO_LARGE = "checkpoint_header_too_large"
    HEADER_INVALID = "checkpoint_header_invalid"
    TENSOR_SIZE_MISMATCH = "checkpoint_tensor_size_mismatch"
    LAYOUT_INVALID = "checkpoint_layout_invalid"
    INDEX_INVALID = "checkpoint_index_invalid"


class FormatError(ValueError):
    """A header or an index refused by `fault`, with the file it was read from."""

    def __init__(self, fault: FormatFault, file_name: str, detail: str) -> None:
        self.fault = fault
        super().__init__(f"{fault.value}: {file_name}: {detail}")


class _NotStrictJsonError(ValueError):
    """A JSON value the strict reading refuses, raised from inside the parser and named by its caller."""


@dataclass(frozen=True, slots=True, kw_only=True)
class TensorSpan:
    """One tensor of a file: its name, its stored dtype and shape, and its bytes `begin` to `end` of the data
    region."""

    name: str
    dtype: StoredDtype
    shape: tuple[int, ...]
    begin: int
    end: int


@dataclass(frozen=True, slots=True, kw_only=True)
class Header:
    """A file's parsed header: where its data region starts, its tensors in the order of their bytes, and its
    metadata."""

    # units: bytes from the file's start, the length prefix and the header
    data_start: int
    tensors: tuple[TensorSpan, ...]
    metadata: Mapping[str, str]


def header_length(prefix: bytes, file_name: str, file_bytes: int) -> int:
    """The header's length that the file's first 8 bytes give. A file shorter than its prefix or than the header the
    prefix names is refused as truncated, and a length above `MAX_HEADER_BYTES` as too large, before anything reads
    the header."""
    if len(prefix) < LENGTH_PREFIX.size:
        detail = f"{file_bytes} bytes hold no {LENGTH_PREFIX.size}-byte length prefix"
        raise FormatError(FormatFault.HEADER_TRUNCATED, file_name, detail)
    (length,) = LENGTH_PREFIX.unpack(prefix[: LENGTH_PREFIX.size])
    if length > MAX_HEADER_BYTES:
        detail = f"a {length}-byte header exceeds the bound of {MAX_HEADER_BYTES}"
        raise FormatError(FormatFault.HEADER_TOO_LARGE, file_name, detail)
    if LENGTH_PREFIX.size + length > file_bytes:
        detail = f"a {length}-byte header does not fit in {file_bytes} bytes"
        raise FormatError(FormatFault.HEADER_TRUNCATED, file_name, detail)
    return length


def parse_header(text: bytes, file_name: str, data_bytes: int) -> Header:
    """The header `text` of a file whose data region holds `data_bytes`: every tensor's entry checked against the
    schema, its span against its dtype and shape, and the spans against the data region, which they must cover whole
    with no gap and no overlap."""
    document = _strict_json(text, _HEADER_PADDING, FormatFault.HEADER_INVALID, file_name, parse_float=_no_float)
    if not isinstance(document, dict):
        raise FormatError(FormatFault.HEADER_INVALID, file_name, "the header is not a JSON object")
    metadata = document.pop(METADATA_KEY, {})
    if not isinstance(metadata, dict) or not all(isinstance(value, str) for value in metadata.values()):
        raise FormatError(FormatFault.HEADER_INVALID, file_name, f"{METADATA_KEY} is not an object of strings")
    spans = sorted(
        (_span(name, entry, file_name) for name, entry in document.items()), key=lambda span: (span.begin, span.end)
    )
    cursor = 0
    for span in spans:
        if span.begin != cursor:
            detail = f"{span.name} starts at byte {span.begin} of the data, and the tensor before it ends at {cursor}"
            raise FormatError(FormatFault.LAYOUT_INVALID, file_name, detail)
        cursor = span.end
    if cursor != data_bytes:
        detail = f"the tensors end at byte {cursor} of a data region of {data_bytes}"
        raise FormatError(FormatFault.LAYOUT_INVALID, file_name, detail)
    return Header(
        data_start=LENGTH_PREFIX.size + len(text), tensors=tuple(spans), metadata=MappingProxyType(dict(metadata))
    )


def parse_index(text: bytes, file_name: str) -> Mapping[str, str]:
    """The weight map of a sharded checkpoint's index `text`, each tensor's name to the plain name of the file that
    holds it; the index's metadata, which may hold a finite float such as the total size, is read past and kept
    nowhere."""
    if len(text) > MAX_INDEX_BYTES:
        detail = f"{len(text)} bytes exceed the bound of {MAX_INDEX_BYTES}"
        raise FormatError(FormatFault.INDEX_INVALID, file_name, detail)
    document = _strict_json(text, _INDEX_PADDING, FormatFault.INDEX_INVALID, file_name, parse_float=_finite_float)
    if not isinstance(document, dict) or not set(document) <= _INDEX_KEYS:
        detail = f"the index is not a JSON object of {sorted(_INDEX_KEYS)}"
        raise FormatError(FormatFault.INDEX_INVALID, file_name, detail)
    weight_map = document.get("weight_map")
    if not isinstance(weight_map, dict):
        raise FormatError(FormatFault.INDEX_INVALID, file_name, "the index has no weight_map object")
    for name, shard in weight_map.items():
        if _TENSOR_NAME.fullmatch(name) is None:
            raise FormatError(FormatFault.INDEX_INVALID, file_name, f"the tensor name {name[:64]!r} is not plain")
        if not isinstance(shard, str) or _FILE_NAME.fullmatch(shard) is None:
            detail = f"{name} is held by {str(shard)[:64]!r}, which is not a plain file name"
            raise FormatError(FormatFault.INDEX_INVALID, file_name, detail)
    return MappingProxyType(dict(weight_map))


def _span(name: str, entry: object, file_name: str) -> TensorSpan:
    """One tensor's entry, held to the schema: exactly a known dtype, a shape of at most `MAX_RANK` counts and two
    offsets, whose span is the shape's element count times the dtype's size."""
    if _TENSOR_NAME.fullmatch(name) is None:
        raise FormatError(FormatFault.HEADER_INVALID, file_name, f"the tensor name {name[:64]!r} is not plain")
    if not isinstance(entry, dict) or set(entry) != _ENTRY_KEYS:
        detail = f"{name}'s entry is not an object of exactly {sorted(_ENTRY_KEYS)}"
        raise FormatError(FormatFault.HEADER_INVALID, file_name, detail)
    dtype, shape, offsets = entry["dtype"], entry["shape"], entry["data_offsets"]
    if not isinstance(dtype, str) or dtype not in ITEM_BYTES:
        raise FormatError(FormatFault.HEADER_INVALID, file_name, f"{name} has the unknown dtype {str(dtype)[:16]!r}")
    if not _counts(shape) or len(shape) > MAX_RANK:
        detail = f"{name}'s shape is not a list of at most {MAX_RANK} non-negative integers"
        raise FormatError(FormatFault.HEADER_INVALID, file_name, detail)
    if not _counts(offsets) or len(offsets) != _OFFSET_COUNT or offsets[0] > offsets[1]:
        detail = f"{name}'s data_offsets are not two non-negative integers in order"
        raise FormatError(FormatFault.HEADER_INVALID, file_name, detail)
    stored = StoredDtype(dtype)
    begin, end = offsets
    expected = math.prod(shape) * ITEM_BYTES[stored]
    if end - begin != expected:
        detail = f"{name} spans {end - begin} bytes, and {stored.value} of shape {shape} takes {expected}"
        raise FormatError(FormatFault.TENSOR_SIZE_MISMATCH, file_name, detail)
    return TensorSpan(name=name, dtype=stored, shape=tuple(shape), begin=begin, end=end)


def _counts(value: object) -> bool:
    """Whether `value` is a list of integers in [0, 2^64 - 1], a JSON `true` or `false` not among them."""
    return isinstance(value, list) and all(type(item) is int and 0 <= item <= _MAX_COUNT for item in value)


def _strict_json(
    text: bytes, padding: str, fault: FormatFault, file_name: str, *, parse_float: Callable[[str], float]
) -> object:
    """`text` as one JSON value followed by nothing but `padding`, read strictly: no duplicate key, no float that
    `parse_float` refuses, no non-finite constant, no integer longer than 20 digits, and no nesting past three
    levels."""
    if (depth := nesting_depth(text)) > _MAX_DEPTH:
        raise FormatError(fault, file_name, f"nested {depth} levels deep, past the bound of {_MAX_DEPTH}")
    decoder = json.JSONDecoder(
        object_pairs_hook=_object, parse_float=parse_float, parse_int=_bounded_int, parse_constant=_no_constant
    )
    # boundary: a checkpoint file is untrusted bytes until its digest matches; a byte that is not UTF-8, a syntax error
    # and a value the strict reading refuses become the file's named refusal
    try:
        decoded = text.decode()
        document, end = decoder.raw_decode(decoded)
    except (UnicodeDecodeError, json.JSONDecodeError, _NotStrictJsonError) as error:
        raise FormatError(fault, file_name, str(error)) from error
    if decoded[end:].strip(padding):
        raise FormatError(fault, file_name, f"characters other than {padding!r} follow the JSON value")
    return document


def _object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    """A JSON object from its key-value pairs, refusing a key that appears twice."""
    seen = set[str]()
    for key, _ in pairs:
        if key in seen:
            message = f"the key {key[:64]!r} appears twice in one object"
            raise _NotStrictJsonError(message)
        seen.add(key)
    return dict(pairs)


def _no_float(text: str) -> NoReturn:
    message = f"the number {text[:32]} is not an integer"
    raise _NotStrictJsonError(message)


def _finite_float(text: str) -> float:
    """A float of at most `_MAX_FLOAT_CHARACTERS` characters whose value is finite, which an exponent such as 1e999
    is not."""
    if len(text) > _MAX_FLOAT_CHARACTERS:
        message = f"a number of {len(text)} characters exceeds {_MAX_FLOAT_CHARACTERS}"
        raise _NotStrictJsonError(message)
    value = float(text)
    if not math.isfinite(value):
        message = f"the number {text} is not finite"
        raise _NotStrictJsonError(message)
    return value


def _no_constant(text: str) -> NoReturn:
    message = f"the constant {text} is not JSON"
    raise _NotStrictJsonError(message)


def _bounded_int(text: str) -> int:
    if len(text.removeprefix("-")) > _MAX_DIGITS:
        message = f"an integer of {len(text)} characters exceeds {_MAX_DIGITS} digits"
        raise _NotStrictJsonError(message)
    return int(text)
