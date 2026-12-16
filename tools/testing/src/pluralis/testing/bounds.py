"""The schema faults one field of a contract value can carry, generated from the value's type.

For every integer field with a range, one value below and one above it. For every patterned string, the empty string
and the value with a trailing newline. For every bounded list, one item too few and one too many, and the same
faults for the first item of a list of integers or strings. A field that may be null gets its type's faults when it
holds a value. Nested structs and the first item of a list of structs are walked the same way, each path named by
the fields' wire names. Each fault is returned as the whole value with that one field changed, so a decoder must
refuse it as a schema fault before any other check.
"""

from collections.abc import Iterator
from typing import cast

import msgspec
import msgspec.inspect as mi

type Mutation = tuple[tuple[str, ...], str, msgspec.Struct, str]


def schema_faults(value: msgspec.Struct, path: tuple[str, ...]) -> Iterator[Mutation]:
    """Each schema fault one field can carry, as the whole value with that one field changed."""
    info = mi.type_info(type(value))
    if not isinstance(info, mi.StructType):
        return
    for field in info.fields:
        current: object = getattr(value, field.name)
        here = (*path, field.encode_name)
        for suffix, changed, clause in _field_faults(field.type, current):
            yield here, suffix, msgspec.structs.replace(value, **{field.name: changed}), clause
        for inner_path, suffix, inner, clause in _nested(current, here):
            yield inner_path, suffix, msgspec.structs.replace(value, **{field.name: inner}), clause


def _nested(current: object, here: tuple[str, ...]) -> Iterator[tuple[tuple[str, ...], str, object, str]]:
    if isinstance(current, msgspec.Struct):
        yield from schema_faults(current, here)
    elif isinstance(current, tuple) and current:
        items = cast("tuple[object, ...]", current)
        first = items[0]
        if isinstance(first, msgspec.Struct):
            for inner_path, suffix, inner, clause in schema_faults(first, (*here, "0")):
                yield inner_path, suffix, (inner, *items[1:]), clause


def _field_faults(kind: mi.Type, current: object) -> Iterator[tuple[str, object, str]]:
    """The out-of-range values of one field. A field that may be null and holds a value gets the faults of each of its
    types, of which null has none."""
    if isinstance(kind, mi.Metadata):
        kind = kind.type
    if isinstance(kind, mi.UnionType):
        for member in () if current is None else kind.types:
            yield from _field_faults(member, current)
    else:
        yield from _value_faults(kind, current)


def _value_faults(kind: mi.Type, current: object) -> Iterator[tuple[str, object, str]]:
    """Below and above an integer range, an empty patterned string, a list one item short of its minimum or one past
    its maximum, and the same for the first item of a list of integers or strings."""
    if isinstance(kind, mi.IntType):
        if kind.ge is not None:
            yield "below", kind.ge - 1, f"one below the minimum {kind.ge}"
        if kind.le is not None:
            yield "above", kind.le + 1, f"one above the maximum {kind.le}"
    elif isinstance(kind, mi.StrType) and kind.pattern is not None:
        yield "empty", "", "an empty string against the field's pattern"
        if isinstance(current, str):
            yield "newline", current + "\n", "a trailing newline, which a pattern ending in $ lets through in Python"
    elif isinstance(kind, mi.VarTupleType) and isinstance(current, tuple):
        items = cast("tuple[object, ...]", current)
        if kind.min_length:
            yield "empty", (), f"fewer than {kind.min_length} items"
        if kind.max_length is not None and items:
            yield "overfull", (items[0],) * (kind.max_length + 1), f"more than {kind.max_length} items"
        if items and not isinstance(items[0], msgspec.Struct):
            for suffix, changed, clause in _field_faults(kind.item_type, items[0]):
                yield f"item-{suffix}", (changed, *items[1:]), f"the first item {clause}"
