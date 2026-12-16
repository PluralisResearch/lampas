"""The canonical form of every contract is RFC 8785, restricted to the values the contracts hold.

A contract value encodes as JSON with every object's keys sorted, no whitespace, integers only and strings escaped
the way RFC 8785 escapes them. msgspec's `order="sorted"` emits exactly that for these structs. Their field names
are ASCII (the glossary check holds them to `^[a-z][a-z0-9_]*$`), so sorting by code point equals RFC 8785's sort by
UTF-16 code units. Their integers lie in [0, 2^53 - 1], which a double represents exactly, no struct holds a float,
and a missing measurement is the literal `null`, as RFC 8785 writes it. The contracts tests compare the output with the
RFC's vectors and with an independent reference over generated values.

A decoder accepts only canonical bytes. It decodes into the typed struct, where msgspec refuses a syntax error, a
missing or unknown field, a wrong type and a value out of range, then re-encodes the value and compares. A duplicate
key, whitespace, `-0`, `1.0` for an integer and an escaped letter each decode to a value whose canonical bytes differ,
so each is refused, and a digest or a signature covers the one encoding of a value. When the server signs a manifest,
the verifier takes the bytes as received, never this re-encoding (security-review S1).

msgspec skips a value it doesn't need, an unknown field's or the fields before a union's tag, by recursing once per
nesting level, with no limit of its own below Python 3.14 (its 512-level cap, msgspec PR #1073, was closed unmerged).
A deep enough document overflows a thread's C stack and kills the process. So a contract that makes msgspec skip,
the manifest with its tagged address and the probe report with its tagged class and refusal, is refused past a nesting
bound before it's parsed, and every other contract refuses unknown fields and holds no union, which the contracts
tests prove for each struct.
"""

import re
from collections.abc import Buffer
from itertools import accumulate
from typing import Final

import msgspec

from pluralis.contracts.errors import ContractError, ErrorCode

# why: an escape covers the byte after its backslash, so an escaped quote can't end a string; strings go next, so a
# bracket inside one isn't counted
_ESCAPE: Final = re.compile(rb"\\.", re.DOTALL)
_STRING: Final = re.compile(rb'"[^"]*"')
_NOT_A_BRACKET: Final = bytes(byte for byte in range(256) if byte not in b"[]{}")
_LEVEL_STEP: Final = {ord("["): 1, ord("{"): 1, ord("]"): -1, ord("}"): -1}


def encode_canonical(value: msgspec.Struct) -> bytes:
    """The canonical bytes of a contract value. The encoder trusts its caller, since validation happens at the
    decoder."""
    return msgspec.json.encode(value, order="sorted")


def byte_view(data: Buffer) -> memoryview:
    """`data` as one flat, contiguous run of unsigned bytes, the only input a decoder reads; any other layout raises
    `TypeError` naming its format, dimensions and contiguity.

    A decoder slices and compares by byte. A view cast to another format slices by element, a two-dimensional view
    slices by row, and a strided view is not one run of bytes, so each would decode other bytes than those received.
    The layout is the calling code's choice, never a peer's, so it is a `TypeError`, not a contract refusal.
    """
    view = memoryview(data)
    if view.format != "B" or view.ndim != 1 or not view.c_contiguous:
        layout = "contiguous" if view.c_contiguous else "not contiguous"
        message = (
            "a decoder reads one flat, contiguous run of unsigned bytes (format 'B'), not a buffer of format "
            f"{view.format!r}, {view.ndim}-dimensional and {layout}"
        )
        raise TypeError(message)
    return view


def nesting_depth(data: Buffer) -> int:
    """The deepest array or object nesting in a JSON text. `{}` is 1 and a bare string is 0. Brackets inside a
    string don't count, including those after an escaped quote. Malformed text gets a depth as well, and the decoder
    refuses it later."""
    structure = _STRING.sub(b"", _ESCAPE.sub(b"", data)).translate(None, _NOT_A_BRACKET)
    return max(accumulate(map(_LEVEL_STEP.__getitem__, structure)), default=0)


def decode_canonical[T: msgspec.Struct](
    data: Buffer, kind: type[T], *, code: ErrorCode, max_bytes: int, max_depth: int | None
) -> T:
    """Decode `data` into `kind`, refusing with `code` anything that is not the canonical encoding of a valid value:
    a document over `max_bytes` (checked before parsing), one nested deeper than `max_depth` (checked next, for a
    contract that makes msgspec skip values; `None` for one that never does), a schema fault, or bytes that differ
    from the value's re-encoding. The detail names the field msgspec found at fault. A buffer of another layout raises
    `TypeError` (`byte_view`)."""
    view = byte_view(data)
    if view.nbytes > max_bytes:
        raise ContractError(code, f"{view.nbytes} bytes exceed the bound of {max_bytes}")
    if max_depth is not None and (depth := nesting_depth(view)) > max_depth:
        raise ContractError(code, f"{depth} levels of nesting exceed the bound of {max_depth}")
    # boundary: msgspec reports a malformed document as a DecodeError, and bytes inside a string that are not UTF-8
    # as a UnicodeDecodeError; both become the contract's code
    try:
        value = msgspec.json.decode(view, type=kind)
    except (msgspec.DecodeError, UnicodeDecodeError) as error:
        raise ContractError(code, str(error)) from error
    # why: one value has one accepted encoding, so a duplicate key, whitespace or an escape variant is refused, and
    # msgspec and serde, which meet those faults in different places, accept exactly the same bytes
    if memoryview(encode_canonical(value)) != view:
        raise ContractError(code, "the bytes are not the canonical encoding of their value")
    return value
