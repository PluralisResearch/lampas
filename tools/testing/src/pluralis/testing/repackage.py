"""The repackage, `tools/publish-checkpoint repackage MODEL_ID UPSTREAM OUT [--check]`: a checkpoint whose upstream
shards its tensors by expert, written again as a variant of a few files per layer, so a stage fetches its own layers
and no other stage's bytes.

A variant (`Variant`, by model id in `pluralis.testing.variants`) names its upstream repository and revision, the
upstream index and each upstream file it reads, each with its size and its SHA-256 as the revision's tree lists them,
the prefix each file's tensors take in the variant, the tensor names it leaves out by prefix, and its groups: a
pattern over tensor names and the stem of the files it makes, a layer's pattern taking the layer index. The repackage
checks every file in UPSTREAM against its pin before it reads one, then reads each safetensors file's header
(`plugins.safetensors`) and places every tensor in exactly one group; a tensor no group takes and no prefix leaves out,
a name two files give, and a tensor the upstream index names in a file the variant doesn't read are refused by name
before anything is written. A group whose bytes pass one PUT's (`transfers.SINGLE_PUT_BYTES`) splits into parts, its
tensors in natural name order, so a layer's experts stay in index order. Each part is written as a safetensors file
of the upstream bytes under the upstream names, its tensors in that order, its header compact JSON with the format as
its only metadata, padded with spaces to 8 bytes; then OUT gets the index `model.safetensors.index.json` (the weight
map and the total size, keys sorted) and `variant.sha256`, each file's SHA-256 and name in `sha256sum`'s form, the
pins the plugin's checkpoint record copies. The same upstream bytes always give the same files (VARIANT-1).

A pickle is read for one vector only (`PickledVector`): PyTorch's restricted loader (`weights_only=True`), which
builds tensors and plain containers and refuses any other object, and then the document must be exactly the named
vector and id, the id the configuration's, the vector of the named length and dtype, or it is refused (VARIANT-2). It
runs where the upstream files are, on the publisher's box, so no ring box ever opens a pickle.

`--check` writes nothing: it plans the variant again from UPSTREAM and compares the SHA-256 of the bytes each file
would hold with that file in OUT and with `variant.sha256`, the second run that shows the files are the upstream bytes
and the repackage gives them again.

Precedent: transformers' sharded index. Each stage's tensors go into one safetensors file with the upstream bytes and
names. Left out: multipart uploads, which a part under one PUT's bytes avoids; MTP and the encoders, which the
variant's prefixes leave out.
"""

import hashlib
import json
import pickle
import re
from collections import Counter
from collections.abc import Buffer, Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import BinaryIO, Final, Protocol, cast

import torch

from pluralis.engine.plugins.safetensors import (
    LENGTH_PREFIX,
    MAX_HEADER_BYTES,
    METADATA_KEY,
    StoredDtype,
    header_length,
    parse_header,
    parse_index,
)

INDEX_NAME: Final = "model.safetensors.index.json"
PINS_NAME: Final = "variant.sha256"
SUFFIX: Final = ".safetensors"
# units: bytes, each read and write of a tensor's span, as the loader's chunk
CHUNK_BYTES: Final = 64 * 2**20
# units: bytes the plan sets aside for a tensor's entry in a part's header when it cuts a group into files; MiMo's
# longest entry is about 120, and each part's exact size is checked against one file's bytes (`part_size`)
ENTRY_BYTES: Final = 512
# why: a header is padded with spaces to a multiple of 8 bytes, so every tensor's data starts aligned, as
# huggingface/safetensors writes it
ALIGN: Final = 8
HEADER_METADATA: Final[Mapping[str, str]] = {"format": "pt"}
# units: files read or written at once. why: SHA-256 runs near 1.7 GB/s a thread, so 16 keep a box's disk busy
WORKERS: Final = 16
_DIGITS: Final = re.compile(r"(\d+)")
_DTYPES: Final[Mapping[torch.dtype, StoredDtype]] = {torch.bfloat16: StoredDtype.BF16, torch.float32: StoredDtype.F32}


class _Digest(Protocol):
    def update(self, data: Buffer, /) -> None: ...


class RepackageError(ValueError):
    """An upstream that the variant can't be written from, refused by name before any file is written; only an
    upstream file that ends inside a tensor while it is copied, which its checked size rules out, comes later."""


@dataclass(frozen=True, slots=True, kw_only=True)
class PickledVector:
    """The one vector a pickle gives the variant: the document's key holding it and the key holding its id, the id the
    configuration names, its length and dtype, and its name in the variant."""

    tensor: str
    vector_key: str
    id_key: str
    id_value: int
    length: int
    dtype: torch.dtype


@dataclass(frozen=True, slots=True, kw_only=True)
class UpstreamFile:
    """One upstream file: its path in the repository, its size and SHA-256 at the pinned revision, the prefix its
    tensors take in the variant, and, for a pickle, the vector read from it."""

    path: str
    size_bytes: int
    sha256: str
    prefix: str = ""
    vector: PickledVector | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class Group:
    """The tensors whose name `pattern` matches from its start, written as the files of `stem`; a pattern with a
    `layer` group fills `{layer}` in the stem with that index, and `model_layer` says the index is the model's
    layer, not a drafter's."""

    pattern: re.Pattern[str]
    stem: str
    model_layer: bool = False


@dataclass(frozen=True, slots=True, kw_only=True)
class Variant:
    """A repackaged variant of one upstream revision: its name, the upstream index and files it reads, the tensor
    name prefixes it leaves out, its groups in order, and the most bytes one file may hold."""

    name: str
    repo: str
    revision: str
    index: UpstreamFile
    files: tuple[UpstreamFile, ...]
    excluded: tuple[str, ...]
    groups: tuple[Group, ...]
    part_bytes: int


@dataclass(frozen=True, slots=True, kw_only=True)
class Placed:
    """One tensor of the variant: its name, stored dtype and shape, and its bytes, a span `begin` to `end` of an
    upstream file or, for a pickled vector, the bytes themselves."""

    name: str
    dtype: str
    shape: tuple[int, ...]
    path: str
    begin: int
    end: int
    data: bytes | None = None

    @property
    def size(self) -> int:
        """The tensor's bytes."""
        return self.end - self.begin


@dataclass(frozen=True, slots=True, kw_only=True)
class Part:
    """One file of the variant: its name and its tensors in order."""

    name: str
    tensors: tuple[Placed, ...]


def natural_key(name: str) -> tuple[str | int, ...]:
    """`name` split into its text and its numbers, so `experts.10` sorts after `experts.9`."""
    return tuple(int(piece) if piece.isdigit() else piece for piece in _DIGITS.split(name))


def check_pins(variant: Variant, upstream: Path, *, workers: int = WORKERS) -> None:
    """Refuse UPSTREAM unless each upstream file is a regular file of its pinned size and SHA-256, every file read
    whole, `workers` at once."""
    pinned = (variant.index, *variant.files)
    for file in pinned:
        path = upstream / file.path
        if not path.is_file() or path.stat().st_size != file.size_bytes:
            detail = f"{file.path} is not a regular file of its pinned {file.size_bytes} bytes in {upstream}"
            raise RepackageError(detail)
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="pin") as pool:
        digests = list(pool.map(_sha256, (upstream / file.path for file in pinned)))
    for file, digest in zip(pinned, digests, strict=True):
        if digest != file.sha256:
            detail = f"{file.path} has SHA-256 {digest}, and the pinned revision's is {file.sha256}"
            raise RepackageError(detail)


def plan(variant: Variant, upstream: Path) -> tuple[Part, ...]:
    """The variant's files from the checked upstream files in UPSTREAM: every tensor placed in exactly one group,
    each group's tensors in natural name order, split into parts of at most `part_bytes`."""
    tensors = [tensor for file in variant.files for tensor in _tensors(file, upstream)]
    repeated = sorted(name for name, count in Counter(tensor.name for tensor in tensors).items() if count > 1)
    if repeated:
        detail = f"two upstream files give the tensors {repeated[:8]}"
        raise RepackageError(detail)
    _check_coverage(variant, upstream, tensors)
    grouped: dict[str, list[Placed]] = {}
    for tensor in tensors:
        if tensor.name.startswith(variant.excluded):
            continue
        stem, _ = _group(variant.groups, tensor.name)
        grouped.setdefault(stem, []).append(tensor)
    parts: list[Part] = []
    for stem in sorted(grouped, key=natural_key):
        chunks = _split(sorted(grouped[stem], key=lambda tensor: natural_key(tensor.name)), variant.part_bytes)
        for number, chunk in enumerate(chunks, start=1):
            name = f"{stem}{SUFFIX}" if len(chunks) == 1 else f"{stem}-{number}-of-{len(chunks)}{SUFFIX}"
            parts.append(Part(name=name, tensors=tuple(chunk)))
    oversized = [part.name for part in parts if part_size(part) > variant.part_bytes]
    if oversized:
        detail = f"{oversized[:8]} would pass one file's {variant.part_bytes} bytes"
        raise RepackageError(detail)
    return tuple(parts)


def part_size(part: Part) -> int:
    """The bytes the part's file holds: its length prefix and header, then its tensors."""
    return len(header_bytes(part)) + sum(tensor.size for tensor in part.tensors)


def header_bytes(part: Part) -> bytes:
    """The part's length prefix and header: each tensor's dtype, shape and span in order, the format as the only
    metadata, compact JSON padded with spaces to `ALIGN` bytes."""
    entries: dict[str, object] = {METADATA_KEY: dict(HEADER_METADATA)}
    offset = 0
    for tensor in part.tensors:
        entries[tensor.name] = {
            "dtype": tensor.dtype,
            "shape": list(tensor.shape),
            "data_offsets": [offset, offset + tensor.size],
        }
        offset += tensor.size
    text = json.dumps(entries, separators=(",", ":")).encode()
    text += b" " * (-(LENGTH_PREFIX.size + len(text)) % ALIGN)
    if len(text) > MAX_HEADER_BYTES:
        detail = f"{part.name}'s header passes the reader's {MAX_HEADER_BYTES} bytes"
        raise RepackageError(detail)
    return LENGTH_PREFIX.pack(len(text)) + text


def write_part(part: Part, upstream: Path, out: Path | None) -> str:
    """Write the part into OUT, or nowhere when `out` is None, and give the SHA-256 of its bytes: the header, then
    each tensor's upstream bytes in order."""
    digest = hashlib.sha256()
    with ExitStack() as stack:
        sink = None if out is None else stack.enter_context((out / part.name).open("xb"))
        _emit(header_bytes(part), digest, sink)
        for tensor in part.tensors:
            if tensor.data is None:
                _copy_span(upstream / tensor.path, tensor, digest, sink)
            else:
                _emit(tensor.data, digest, sink)
    return digest.hexdigest()


def index_bytes(parts: Sequence[Part]) -> bytes:
    """The variant's index: each tensor's file and the tensors' total bytes, keys sorted, two-space indents and a
    final newline, as transformers writes one."""
    weight_map = {tensor.name: part.name for part in parts for tensor in part.tensors}
    total = sum(tensor.size for part in parts for tensor in part.tensors)
    document = {"metadata": {"total_size": total}, "weight_map": weight_map}
    return (json.dumps(document, sort_keys=True, indent=2) + "\n").encode()


def repackage(variant: Variant, upstream: Path, out: Path, *, workers: int = WORKERS) -> Mapping[str, str]:
    """Write the variant from the checked upstream files in UPSTREAM into OUT, an empty folder, and give each file's
    SHA-256 by name, the index's among them; `variant.sha256` in OUT lists them."""
    check_pins(variant, upstream, workers=workers)
    parts = plan(variant, upstream)
    if any(out.iterdir()):
        detail = f"{out} is not empty"
        raise RepackageError(detail)
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="part") as pool:
        digests = dict(
            zip(
                (part.name for part in parts),
                pool.map(partial(write_part, upstream=upstream, out=out), parts),
                strict=True,
            )
        )
    index = index_bytes(parts)
    (out / INDEX_NAME).write_bytes(index)
    digests[INDEX_NAME] = hashlib.sha256(index).hexdigest()
    (out / PINS_NAME).write_text("".join(f"{digest}  {name}\n" for name, digest in digests.items()))
    return digests


def check(variant: Variant, upstream: Path, out: Path, *, workers: int = WORKERS) -> list[str]:
    """The files of OUT whose bytes differ from what the variant gives from UPSTREAM, or from `variant.sha256`, or
    that one side lacks; none when OUT is the variant."""
    check_pins(variant, upstream, workers=workers)
    parts = plan(variant, upstream)
    pins = out / PINS_NAME
    lines = pins.read_text().splitlines() if pins.is_file() else []
    listed = {name: digest for digest, name in (line.split("  ", 1) for line in lines)}

    def differs(part: Part) -> bool:
        path = out / part.name
        planned = write_part(part, upstream, None)
        return not path.is_file() or planned != _sha256(path) or listed.get(part.name) != planned

    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="check") as pool:
        wrong = [part.name for part, bad in zip(parts, pool.map(differs, parts), strict=True) if bad]
    index = index_bytes(parts)
    written = out / INDEX_NAME
    if not written.is_file() or written.read_bytes() != index or listed.get(INDEX_NAME) != _digest(index):
        wrong.append(INDEX_NAME)
    wrong += sorted(set(listed) - {part.name for part in parts} - {INDEX_NAME})
    return wrong


def model_layers(variant: Variant, weight_map: Mapping[str, str]) -> Mapping[str, tuple[int, ...]]:
    """Each file of the variant's weight map with the model layers whose tensors it holds, by the variant's groups; a
    drafter's file holds none, whatever its own layers' names are."""
    held: dict[str, set[int]] = {}
    for tensor, file in weight_map.items():
        held.setdefault(file, set()).update(_group(variant.groups, tensor)[1])
    return {file: tuple(sorted(layers)) for file, layers in held.items()}


def _tensors(file: UpstreamFile, upstream: Path) -> list[Placed]:
    """The tensors of one upstream file under their variant names, a pickled vector's with its bytes."""
    path = upstream / file.path
    if file.vector is not None:
        return [_vector(file.vector, path, file.path)]
    with path.open("rb") as handle:
        prefix = handle.read(LENGTH_PREFIX.size)
        length = header_length(prefix, file.path, file.size_bytes)
        header = parse_header(handle.read(length), file.path, file.size_bytes - LENGTH_PREFIX.size - length)
    start = header.data_start
    return [
        Placed(
            name=file.prefix + span.name,
            dtype=span.dtype.value,
            shape=span.shape,
            path=file.path,
            begin=start + span.begin,
            end=start + span.end,
        )
        for span in header.tensors
    ]


def _vector(vector: PickledVector, path: Path, name: str) -> Placed:
    """The pickle's one vector, by PyTorch's restricted loader, refused unless the document is exactly its vector and
    id, the id the configuration's, and the vector of its length and dtype."""
    try:  # boundary: an upstream pickle is untrusted bytes; the restricted loader refuses any object but a tensor's
        document = torch.load(path, map_location="cpu", weights_only=True)
    except (pickle.UnpicklingError, RuntimeError, EOFError) as error:
        detail = f"{name} is not a file the restricted loader reads: {str(error)[:200]}"
        raise RepackageError(detail) from error
    keys = {vector.vector_key, vector.id_key}
    if not isinstance(document, dict):
        detail = f"{name} is not exactly {sorted(keys)}"
        raise RepackageError(detail)
    entries = cast("dict[object, object]", document)
    if set(entries) != keys:
        detail = f"{name} is not exactly {sorted(keys)}"
        raise RepackageError(detail)
    found, ident = entries[vector.vector_key], entries[vector.id_key]
    if type(ident) is not int or ident != vector.id_value:
        detail = f"{name}'s {vector.id_key} is {ident!r}, and the configuration's is {vector.id_value}"
        raise RepackageError(detail)
    if not isinstance(found, torch.Tensor) or found.dtype != vector.dtype or tuple(found.shape) != (vector.length,):
        detail = f"{name}'s {vector.vector_key} is not one vector of {vector.length} values of {vector.dtype}"
        raise RepackageError(detail)
    data = found.contiguous().view(torch.uint8).numpy().tobytes()
    return Placed(
        name=vector.tensor,
        dtype=_DTYPES[vector.dtype].value,
        shape=(vector.length,),
        path=name,
        begin=0,
        end=len(data),
        data=data,
    )


def _check_coverage(variant: Variant, upstream: Path, read: Sequence[Placed]) -> None:
    """Refuse a variant that would drop a tensor, one the upstream index names that the variant's files don't give
    and its prefixes don't leave out, which would sit in a file the variant doesn't read; and refuse a file the index
    names that holds a tensor the index places in another file, or in none."""
    weight_map = parse_index((upstream / variant.index.path).read_bytes(), variant.index.path)
    names = {tensor.name: tensor.path for tensor in read}
    missed = sorted(name for name in weight_map if name not in names and not name.startswith(variant.excluded))
    if missed:
        detail = f"the upstream index names {len(missed)} tensors the variant never reads: {missed[:8]}"
        raise RepackageError(detail)
    indexed = set(weight_map.values())
    elsewhere = sorted(name for name, path in names.items() if path in indexed and weight_map.get(name) != path)
    if elsewhere:
        detail = f"{len(elsewhere)} tensors sit in another file than the upstream index names: {elsewhere[:8]}"
        raise RepackageError(detail)


def _group(groups: Sequence[Group], name: str) -> tuple[str, tuple[int, ...]]:
    """The stem of the one group whose pattern matches `name`, and the model layer it names, if any; a name no group
    or two groups match is refused."""
    matched = [(group, found) for group in groups if (found := group.pattern.match(name)) is not None]
    if len(matched) != 1:
        detail = f"{name} is matched by {len(matched)} of the variant's groups, not one"
        raise RepackageError(detail)
    group, found = matched[0]
    if "layer" not in group.pattern.groupindex:
        return group.stem, ()
    layer = int(found["layer"])
    return group.stem.format(layer=layer), (layer,) if group.model_layer else ()


def _split(tensors: Sequence[Placed], part_bytes: int) -> list[list[Placed]]:
    """The tensors in order, cut into parts whose header and data stay within `part_bytes`; a tensor too large for
    one part is refused."""
    parts: list[list[Placed]] = [[]]
    used = LENGTH_PREFIX.size
    for tensor in tensors:
        cost = tensor.size + ENTRY_BYTES
        if cost + LENGTH_PREFIX.size + ENTRY_BYTES > part_bytes:
            detail = f"{tensor.name} alone passes one file's {part_bytes} bytes"
            raise RepackageError(detail)
        if used + cost > part_bytes and parts[-1]:
            parts.append([])
            used = LENGTH_PREFIX.size
        parts[-1].append(tensor)
        used += cost
    return parts


def _emit(data: bytes, digest: _Digest, sink: BinaryIO | None) -> None:
    digest.update(data)
    if sink is not None:
        sink.write(data)


def _copy_span(path: Path, tensor: Placed, digest: _Digest, sink: BinaryIO | None) -> None:
    """Pass the tensor's span of its upstream file to the digest and the sink, `CHUNK_BYTES` at a time."""
    with path.open("rb", buffering=0) as source:
        source.seek(tensor.begin)
        left = tensor.size
        while left:
            chunk = source.read(min(CHUNK_BYTES, left))
            if not chunk:
                detail = f"{tensor.path} ended inside {tensor.name}"
                raise RepackageError(detail)
            _emit(chunk, digest, sink)
            left -= len(chunk)


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb", buffering=0) as handle:
        while chunk := handle.read(CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def run(  # why: the model, its two folders, the mode, the variants and the printer
    model: str,
    upstream: Path,
    out: Path,
    *,
    checking: bool,
    variants: Mapping[str, Variant],
    say: Callable[[str], None],
) -> int:
    """Run `repackage MODEL_ID UPSTREAM OUT [--check]` for a model with a variant; exit 0 when OUT is the variant, 1
    when a check finds a file that differs, 2 when refused."""
    variant = variants.get(model)
    if variant is None:
        say(f"refused: {model!r} has no variant; the variants are {sorted(variants)}")
        return 2
    try:
        if checking:
            wrong = check(variant, upstream, out)
            say(f"{len(wrong)} files differ: {wrong[:16]}" if wrong else "every file is the variant's bytes")
            return 1 if wrong else 0
        out.mkdir(parents=True, exist_ok=True)
        digests = repackage(variant, upstream, out)
    except RepackageError as error:
        say(f"refused: {error}")
        return 2
    say(f"wrote {len(digests)} files into {out}; their SHA-256 are in {PINS_NAME}")
    return 0
