"""The fields of the contract types, read from their msgspec type information: the names a contract puts on the
wire, and the leaf fields under a struct with their types. The glossary check and the knob registry check read them.
"""

from collections.abc import Iterator

import msgspec
import msgspec.inspect as mi


def wire_names(roots: Iterator[type[msgspec.Struct]]) -> set[str]:
    """Every field name the given contracts put on the wire, nested structs and address tags included."""
    names: set[str] = set()
    for root in roots:
        _collect(mi.type_info(root), names)
    return names


def _collect(info: mi.Type, names: set[str]) -> None:
    if isinstance(info, mi.Metadata):
        info = info.type
    if isinstance(info, mi.StructType):
        if info.tag_field is not None:
            names.add(info.tag_field)
        for field in info.fields:
            names.add(field.encode_name)
            _collect(field.type, names)
    elif isinstance(info, mi.VarTupleType):
        _collect(info.item_type, names)
    elif isinstance(info, mi.UnionType):
        for member in info.types:
            _collect(member, names)


def leaf_fields(root: type[msgspec.Struct], prefix: str) -> dict[str, mi.Type]:
    """The fields under `root` that hold a value rather than a struct, by dotted path from `prefix`."""
    leaves: dict[str, mi.Type] = {}
    info = mi.type_info(root)
    if not isinstance(info, mi.StructType):
        return leaves
    for field in info.fields:
        path = f"{prefix}.{field.encode_name}"
        kind = field.type.type if isinstance(field.type, mi.Metadata) else field.type
        if isinstance(kind, mi.StructType):
            leaves |= leaf_fields(kind.cls, path)
        else:
            leaves[path] = kind
    return leaves
