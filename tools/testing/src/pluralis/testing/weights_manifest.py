"""The weights manifest, `weights-manifest/1`: the document that names what a checkpoint at one pinned upstream
revision holds in the object store, and how a box checks every byte it fetches of it.

The store keeps each pinned upstream revision in a folder of its own, each key relative to the store's root, which the
store's configuration places in its bucket (`pluralis.testing.links`), so a manifest's bytes never depend on where the
store lives:

    <org>/<repo>/<40-hex revision>/<file name>            each pinned file under its name in the checkpoint table
    <org>/<repo>/<40-hex revision>/manifest.json          the revision's manifest

which is where the node's stage fetch reads them (`pluralis.engine.fetch`), so a box derives every key from the pin it
checks against (`file_key`, `manifest_key`), and the stage fetch's tests serve their store at these keys
(`pluralis.testing.weights_stand_in`). A file's store source in the manifest names the content address of schema
weights-manifest/1, `blobs/sha256/<64 hex>` (`content_address`), which no object key holds and no reader follows, so
a manifest's bytes stay those V4 Flash 0731's published manifest pins.

Precedent: the OCI image layout (image-spec 1.1, `image-layout.md`), whose blobs live under their digest. Left out:
the digest as an object's key, since the fetch reads each file by its name, and moving an object to another key is a
second copy, a multipart one for a file past 5 GB.

A manifest holds the schema, the upstream repository, its revision and the licence its model card names there,
`chunk_bytes`, and per file, in the table's order (the index, then the shards), its name, its size, its SHA-256, the
layer indices whose tensors it holds (from the index's weight map; none for a file of no layer), its sources (the
store by content address, then, for a revision's own file, the Hub at the pinned revision) and the SHA-256 of each
`chunk_bytes` chunk, the last one short. The published manifests' pinned bytes hold the sources and the chunks,
although no fetch reads either now, since the node's stage fetch takes each file by its name and checks it whole
against its pin. Its bytes are canonical JSON
(`pluralis.contracts.canonical`: keys sorted, no whitespace, integers only), so its SHA-256 is stable, and a box uses a
manifest only once that hash is the one pinned beside the checkpoint record. `manifest_for` builds one from a folder
`tools/fetch-checkpoint` filled, and refuses a file whose size or SHA-256 is not its pin, so a manifest never names
bytes nobody checked, and at once a file that is not a regular file, so it never waits on a FIFO in the folder. A
repackaged variant's checkpoint record (`Checkpoint.variant`, written by `pluralis.testing.repackage`) has a manifest
of the same schema under the same key, since the variant is then all the store holds of that revision: each file's
sources are the store's alone, as no Hub file has its bytes, and its layers come from the variant's groups, which its
caller passes (`layers_of`). Left out: signatures over manifests, which the server's catalogue brings.
"""

import hashlib
import hmac
import io
import os
import re
import stat
import tempfile
from collections.abc import Buffer, Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from enum import StrEnum
from functools import partial
from pathlib import Path
from types import MappingProxyType
from typing import Annotated, Final, Literal

import msgspec

from pluralis.contracts.canonical import byte_view, encode_canonical, nesting_depth
from pluralis.contracts.limits import MAX_DOCUMENT_DEPTH, MAX_LAYERS, SAFE_INTEGER_MAX
from pluralis.contracts.scalars import Contract
from pluralis.engine.fetch import MANIFEST
from pluralis.engine.plugins.checkpoint import (
    Checkpoint,
    CheckpointError,
    CheckpointFault,
    PinnedFile,
    read_weight_map,
)
from pluralis.engine.plugins.registry import LICENCES

SCHEMA: Final = "weights-manifest/1"
# why: the content address a manifest's store source names a file by, as schema weights-manifest/1 has it
BLOBS: Final = "blobs/sha256/"
# units: bytes, the chunk_bytes knob: a fetch checks and retries a file 64 MiB at a time, the size of each read of the
# engine's checkpoint loader, so a bad range costs one chunk and V4 Flash 0731's 167 GB make about 2,500 chunks
CHUNK_BYTES: Final = 64 * 2**20
# units: bytes. why: a reader holds a chunk whole while it checks it, at most this much
MAX_CHUNK_BYTES: Final = 2**30
# units: bytes. why: V4 Pro's 893 GB, the largest catalogue checkpoint, list about 13,300 chunk digests at 64 MiB,
# about 0.9 MB; the bound refuses a document past any catalogue manifest before it is parsed
MAX_MANIFEST_BYTES: Final = 32 * 2**20
# units: files read at once while a manifest is built. why: each takes one chunk buffer and hashes on its own core,
# since hashlib releases the GIL while it digests
HASH_WORKERS: Final = 8
# why: a layer's tensors are named from `layers.<index>.`, at the start of the name (DeepSeek's) or under a prefix
# (`model.layers.<index>.`, Qwen's)
_LAYER: Final = re.compile(r"(?:^|\.)layers\.(\d+)\.")
_SHA256: Final = re.compile(r"[0-9a-f]{64}")
# why: a Hugging Face repository id is an owner and a name, each of letters, digits, `.`, `_` and `-`
_REPO: Final = r"[A-Za-z0-9][A-Za-z0-9._-]{0,95}/[A-Za-z0-9][A-Za-z0-9._-]{0,95}"
_REVISION: Final = r"[0-9a-f]{40}"

Sha256 = Annotated[str, msgspec.Meta(pattern=r"^[0-9a-f]{64}(?!\n)$")]
Revision = Annotated[str, msgspec.Meta(pattern=rf"^{_REVISION}(?!\n)$")]
RepoId = Annotated[str, msgspec.Meta(pattern=rf"^{_REPO}(?!\n)$")]
# why: a file of the checkpoint's folder, never a path: no slash and no leading dot
_FILE_NAME: Final = r"[A-Za-z0-9][A-Za-z0-9._-]{0,254}"
FileName = Annotated[str, msgspec.Meta(pattern=rf"^{_FILE_NAME}(?!\n)$")]
ByteCount = Annotated[int, msgspec.Meta(ge=0, le=SAFE_INTEGER_MAX)]
LayerIndex = Annotated[int, msgspec.Meta(ge=0, le=MAX_LAYERS)]
Licence = Annotated[str, msgspec.Meta(pattern=r"^[a-z0-9][a-z0-9.+-]{0,63}(?!\n)$")]
ChunkBytes = Annotated[int, msgspec.Meta(ge=1, le=MAX_CHUNK_BYTES)]
BlobKey = Annotated[str, msgspec.Meta(pattern=rf"^{re.escape(BLOBS)}[0-9a-f]{{64}}(?!\n)$")]


class ManifestFault(StrEnum):
    """Why a manifest is refused, or not built."""

    FILE_SIZE_MISMATCH = "manifest_file_size_mismatch"
    FILE_DIGEST_MISMATCH = "manifest_file_digest_mismatch"
    LICENCE_UNKNOWN = "manifest_licence_unknown"
    INVALID = "manifest_invalid"
    NOT_PINNED = "manifest_not_pinned"


class ManifestError(ValueError):
    """A manifest refused, or one not built, for `fault`."""

    def __init__(self, fault: ManifestFault, detail: str) -> None:
        self.fault = fault
        super().__init__(f"{fault.value}: {detail}")


class StoreBlob(Contract, frozen=True, kw_only=True, tag="store", tag_field="kind"):
    """The file's content address in the object store, `blobs/sha256/<SHA-256>` (`content_address`), as schema
    weights-manifest/1 names a store source; no object key holds it, since the store keeps each file under its name
    beside the manifest (`file_key`)."""

    key: BlobKey


class HubFile(Contract, frozen=True, kw_only=True, tag="huggingface", tag_field="kind"):
    """The file in its Hugging Face repository at the pinned revision."""

    repo: RepoId
    revision: Revision
    name: FileName


class ManifestFile(Contract, frozen=True, kw_only=True):
    """One file of the checkpoint: its name in the checkpoint's folder, its size in bytes, the SHA-256 of its bytes,
    the layer indices whose tensors it holds in ascending order, its sources as schema weights-manifest/1 names them
    (`file_sources`), and the SHA-256 of each `chunk_bytes` chunk of it in order, the last one short."""

    name: FileName
    size_bytes: ByteCount
    sha256: Sha256
    layers: tuple[LayerIndex, ...]
    sources: tuple[StoreBlob | HubFile, ...]
    chunks: tuple[Sha256, ...]


class Manifest(Contract, frozen=True, kw_only=True):
    """A checkpoint at one revision of its upstream repository, as the object store holds it."""

    schema: Literal["weights-manifest/1"]
    repo: RepoId
    revision: Revision
    licence: Licence
    chunk_bytes: ChunkBytes
    files: tuple[ManifestFile, ...]


# why: where the decoder places a fault, `$` then field names and list places, kept from its message only when every
# field is one of the schema's own, so no value of the document, which may hold anything, a signed link among them,
# rides along
_FAULT_AT: Final = re.compile(r" - at `([^`]*)`\Z")
_FIELDS: Final = sorted(
    {"kind", *Manifest.__struct_fields__, *ManifestFile.__struct_fields__}
    | {*StoreBlob.__struct_fields__, *HubFile.__struct_fields__}
)
_PLACE: Final = re.compile(rf"\$(?:\.(?:{'|'.join(_FIELDS)})|\[\d+\])*")


def content_address(sha256: str) -> str:
    """The content address of the bytes whose SHA-256 is `sha256`, 64 lowercase hex digits, as a manifest's store
    source names them and no object key holds; anything else is refused."""
    if _SHA256.fullmatch(sha256) is None:
        message = f"{sha256[:80]!r} is not a SHA-256 in lowercase hex"
        raise ValueError(message)
    return f"{BLOBS}{sha256}"


def file_key(repo: str, revision: str, name: str) -> str:
    """The object key of the file `name` of `repo` at `revision`, a 40-hex commit, beside the revision's manifest; a
    repository id that is not an owner and a name, a revision that is not a commit, a name that is a path or starts
    with a dot, and the manifest's own name are refused, so no key leaves its revision's folder or takes the
    manifest's."""
    if re.fullmatch(_FILE_NAME, name) is None:
        message = f"{name[:200]!r} is not a file name of a checkpoint's folder"
        raise ValueError(message)
    if name == MANIFEST:
        message = f"{name!r} is not a file name of a checkpoint's folder: the revision's manifest has that key"
        raise ValueError(message)
    return f"{revision_folder(repo, revision)}{name}"


def manifest_key(repo: str, revision: str) -> str:
    """The object key of the manifest of `repo` at `revision`, beside its files (`file_key`)."""
    return f"{revision_folder(repo, revision)}{MANIFEST}"


def revision_folder(repo: str, revision: str) -> str:
    """The folder of `repo` at `revision` in the store, refused unless the repository id is an owner and a name and
    the revision a commit."""
    if re.fullmatch(_REPO, repo) is None or re.fullmatch(_REVISION, revision) is None:
        message = f"{repo[:200]!r} at {revision[:80]!r} is not a repository id at a commit"
        raise ValueError(message)
    return f"{repo}/{revision}/"


def chunk_count(size_bytes: int, chunk_bytes: int) -> int:
    """The chunks a file of `size_bytes` splits into, `chunk_bytes` each and the last one short; none for an empty
    file."""
    return -(-size_bytes // chunk_bytes)


def licence_of(checkpoint: Checkpoint) -> str:
    """The licence of `checkpoint`'s upstream as its plugin records it (`plugins.registry.LICENCES`); a repository
    with none on record is refused."""
    licence = LICENCES.get(checkpoint.repo)
    if licence is None:
        detail = f"{checkpoint.repo} has no licence on record; add its model card's to its plugin's LICENCES"
        raise ManifestError(ManifestFault.LICENCE_UNKNOWN, detail)
    return licence


def manifest_for(
    checkpoint: Checkpoint,
    folder: Path,
    *,
    licence: str,
    chunk_bytes: int = CHUNK_BYTES,
    workers: int = HASH_WORKERS,
    layers_of: Callable[[Mapping[str, str]], Mapping[str, tuple[int, ...]]] | None = None,
) -> Manifest:
    """The manifest of `checkpoint`, whose upstream's licence is `licence`, from its files in `folder`, each read
    whole, `workers` at once: the layers each holds from its pinned index, by `layers_of` from the weight map
    (`file_layers` when None; a repackaged variant's caller passes its groups', so a drafter's own layers count as no
    model layer), its chunk digests and its sources (`file_sources`). A file whose size or
    SHA-256 is not its pin and an index that names a file the revision lacks are refused by name, so a manifest only
    ever names the pinned bytes, and a file that is not a regular file is refused at once, never waited on, the index
    among them (`_weight_map`)."""
    layers = (file_layers if layers_of is None else layers_of)(_weight_map(folder, checkpoint))
    files = (checkpoint.index, *checkpoint.shards)
    read = partial(_file_entry, checkpoint=checkpoint, folder=folder, layers=layers, chunk_bytes=chunk_bytes)
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="manifest") as pool:
        entries = tuple(pool.map(read, files))
    return Manifest(
        schema=SCHEMA,
        repo=checkpoint.repo,
        revision=checkpoint.revision,
        licence=licence,
        chunk_bytes=chunk_bytes,
        files=entries,
    )


def _weight_map(folder: Path, checkpoint: Checkpoint) -> Mapping[str, str]:
    """The weight map of the checkpoint's index in `folder`, as the engine reads and checks it (`read_weight_map`),
    from a copy of the index in a folder of this call's own, which no other process can change. The index in `folder`
    is opened once, without waiting for a writer, and refused by name unless it is a regular file of its pinned size,
    so an index someone swapped for a FIFO between a check and an open is refused at once, where the engine's own open
    by path would wait for a writer, and the builder with it."""
    index = checkpoint.index
    path = folder / index.name
    if not path.exists():
        raise CheckpointError(CheckpointFault.FILE_MISSING, f"{index.name} is not in {folder}")
    # why: O_NONBLOCK opens a FIFO without a writer at once, so the regular-file check refuses it; a regular file reads
    # as it would without it
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NONBLOCK), "rb") as handle:
        found = os.fstat(handle.fileno())
        if not stat.S_ISREG(found.st_mode):
            detail = f"{index.name} is not a regular file of its pinned size (it is {stat.filemode(found.st_mode)})"
            raise ManifestError(ManifestFault.FILE_SIZE_MISMATCH, detail)
        if found.st_size != index.size_bytes:
            detail = f"{index.name} is {found.st_size} bytes, and the pinned revision's is {index.size_bytes}"
            raise ManifestError(ManifestFault.FILE_SIZE_MISMATCH, detail)
        data = handle.read(index.size_bytes)
    with tempfile.TemporaryDirectory(prefix="index-") as own:
        (Path(own) / index.name).write_bytes(data)
        return read_weight_map(Path(own), checkpoint)


def file_layers(weight_map: Mapping[str, str]) -> Mapping[str, tuple[int, ...]]:
    """Each file the weight map names, with the layer indices of the tensors it holds in ascending order; a file that
    holds no layer's tensor, such as the embedding's or a drafter's, maps to none."""
    held: dict[str, set[int]] = {}
    for tensor, file in weight_map.items():
        found = _LAYER.search(tensor)
        held.setdefault(file, set()).update(() if found is None else (int(found.group(1)),))
    return MappingProxyType({file: tuple(sorted(layers)) for file, layers in held.items()})


def _file_entry(
    pinned: PinnedFile,
    *,
    checkpoint: Checkpoint,
    folder: Path,
    layers: Mapping[str, tuple[int, ...]],
    chunk_bytes: int,
) -> ManifestFile:
    """The manifest's entry for one pinned file, read whole from `folder` once it is a regular file of the pin's size:
    each chunk's SHA-256 and the whole file's, which must be the pin's. A file that is not a regular file, a FIFO among
    them, is refused at once, not waited on."""
    whole = hashlib.sha256()
    chunks: list[str] = []
    buffer = memoryview(bytearray(max(1, min(chunk_bytes, pinned.size_bytes))))
    # why: O_NONBLOCK opens a FIFO without a writer at once, so the regular-file check refuses it; a regular file reads
    # as it would without it
    with os.fdopen(os.open(folder / pinned.name, os.O_RDONLY | os.O_NONBLOCK), "rb", buffering=0) as handle:
        mode = os.fstat(handle.fileno()).st_mode
        if not stat.S_ISREG(mode):
            detail = f"{pinned.name} is not a regular file of its pinned size (it is {stat.filemode(mode)})"
            raise ManifestError(ManifestFault.FILE_SIZE_MISMATCH, detail)
        size = handle.seek(0, io.SEEK_END)
        handle.seek(0)
        if size != pinned.size_bytes:
            detail = f"{pinned.name} is {size} bytes, and the pinned revision's is {pinned.size_bytes}"
            raise ManifestError(ManifestFault.FILE_SIZE_MISMATCH, detail)
        for index in range(chunk_count(size, chunk_bytes)):
            length = min(chunk_bytes, size - index * chunk_bytes)
            chunk = buffer[: _fill(handle, buffer[:length], pinned)]
            whole.update(chunk)
            chunks.append(hashlib.sha256(chunk).hexdigest())
    if not hmac.compare_digest(whole.hexdigest(), pinned.sha256):
        detail = f"{pinned.name} has SHA-256 {whole.hexdigest()}, and the pinned revision's is {pinned.sha256}"
        raise ManifestError(ManifestFault.FILE_DIGEST_MISMATCH, detail)
    return ManifestFile(
        name=pinned.name,
        size_bytes=pinned.size_bytes,
        sha256=pinned.sha256,
        layers=layers.get(pinned.name, ()),
        sources=file_sources(checkpoint, pinned.name, pinned.sha256),
        chunks=tuple(chunks),
    )


def file_sources(checkpoint: Checkpoint, name: str, sha256: str) -> tuple[StoreBlob | HubFile, ...]:
    """The sources schema weights-manifest/1 names for the checkpoint's file `name` of SHA-256 `sha256`: its content
    address in the store, then, for a revision's own file, the file in its Hub repository at the revision, since a
    repackaged variant's file exists in the store alone. No fetch reads them: the node's stage fetch takes the file by
    its name beside the manifest (`file_key`)."""
    store = StoreBlob(key=content_address(sha256))
    if checkpoint.variant is not None:
        return (store,)
    return (store, HubFile(repo=checkpoint.repo, revision=checkpoint.revision, name=name))


def _fill(handle: io.RawIOBase, view: memoryview, pinned: PinnedFile) -> int:
    """Fill `view` from the file through as many reads as it takes, and return its length; a file that ends first is
    refused as one whose size changed while it was read."""
    filled = 0
    while filled < view.nbytes:
        count = handle.readinto(view[filled:])
        if not count:
            detail = f"{pinned.name} ended while it was read, short of its pinned size {pinned.size_bytes}"
            raise ManifestError(ManifestFault.FILE_SIZE_MISMATCH, detail)
        filled += count
    return filled


def encode_manifest(manifest: Manifest) -> bytes:
    """The manifest's canonical bytes, whose SHA-256 is the manifest's pin."""
    return encode_canonical(manifest)


def decode_manifest(data: Buffer) -> Manifest:
    """The manifest whose canonical bytes `data` are. A document past MAX_MANIFEST_BYTES or nested past the contracts'
    depth bound is refused before it is parsed, then a schema fault, then bytes that are not the value's canonical
    encoding, and then a file whose chunk digests do not cover its size, or whose sources are not its blob and its
    file at the manifest's revision."""
    view = byte_view(data)
    if view.nbytes > MAX_MANIFEST_BYTES:
        raise ManifestError(ManifestFault.INVALID, f"{view.nbytes} bytes exceed the bound of {MAX_MANIFEST_BYTES}")
    if (depth := nesting_depth(view)) > MAX_DOCUMENT_DEPTH:
        detail = f"{depth} levels of nesting exceed the bound of {MAX_DOCUMENT_DEPTH}"
        raise ManifestError(ManifestFault.INVALID, detail)
    manifest = _decoded(view)
    if isinstance(manifest, str):
        raise ManifestError(ManifestFault.INVALID, f"the bytes are not a {SCHEMA} document{manifest}")
    if memoryview(encode_manifest(manifest)) != view:
        raise ManifestError(ManifestFault.INVALID, "the bytes are not the canonical encoding of their value")
    for index, file in enumerate(manifest.files):
        _check_entry(manifest, file, index)
    return manifest


def _decoded(view: memoryview) -> Manifest | str:
    """The manifest `view` holds, or where the decoder found its fault, as `; its fault is at $.files[0].name`, or
    nothing when its message names no place made of the schema's field names alone. The caller raises its refusal
    outside this handler, so the refusal carries no decoder error, whose message can quote a value of the document."""
    # boundary: msgspec reports a malformed document as a DecodeError, and bytes inside a string that are not UTF-8
    # as a UnicodeDecodeError; both become the place of the fault
    try:
        manifest = msgspec.json.decode(view, type=Manifest)
    except (msgspec.DecodeError, UnicodeDecodeError) as error:
        found = _FAULT_AT.search(str(error))
        return (
            "" if found is None or _PLACE.fullmatch(found.group(1)) is None else f"; its fault is at {found.group(1)}"
        )
    return manifest


def _check_entry(manifest: Manifest, file: ManifestFile, index: int) -> None:
    """Refuse a file whose chunk digests do not cover its size at the manifest's chunk_bytes, or whose sources are not
    exactly its blob and then its file in the Hub at the manifest's revision; the refusal names the file by its place
    in the manifest and its counts, never by a value the document holds."""
    expected = chunk_count(file.size_bytes, manifest.chunk_bytes)
    if len(file.chunks) != expected:
        detail = (
            f"file {index} lists {len(file.chunks)} chunk digests, and its {file.size_bytes} bytes make {expected}"
        )
        raise ManifestError(ManifestFault.INVALID, detail)
    blob = StoreBlob(key=content_address(file.sha256))
    hub = HubFile(repo=manifest.repo, revision=manifest.revision, name=file.name)
    if file.sources not in {(blob,), (blob, hub)}:
        detail = f"file {index}'s sources are not its blob and then its file at the manifest's repository and revision"
        raise ManifestError(ManifestFault.INVALID, detail)


def pinned_manifest(data: Buffer, checkpoint: Checkpoint) -> Manifest:
    """The manifest `data` holds once it decodes (`decode_manifest`) and names exactly `checkpoint`'s repository and
    revision and its pinned files in the table's order, each with its pinned size and SHA-256; any other is refused,
    naming the place of the first file that differs and the pin it should hold, never a value the manifest holds."""
    manifest = decode_manifest(data)
    pins = [(pinned.name, pinned.size_bytes, pinned.sha256) for pinned in (checkpoint.index, *checkpoint.shards)]
    named = [(file.name, file.size_bytes, file.sha256) for file in manifest.files]
    if (manifest.repo, manifest.revision) != (checkpoint.repo, checkpoint.revision):
        detail = f"it names a repository or revision other than {checkpoint.repo} at {checkpoint.revision}"
        raise ManifestError(ManifestFault.NOT_PINNED, detail)
    sourced = next(
        (
            at
            for at, file in enumerate(manifest.files)
            if file.sources != file_sources(checkpoint, file.name, file.sha256)
        ),
        None,
    )
    if sourced is not None:
        where = "the store alone" if checkpoint.variant is not None else "its blob and then the Hub"
        detail = f"its file {sourced} is not sourced from {where}, as the pinned checkpoint's files are"
        raise ManifestError(ManifestFault.NOT_PINNED, detail)
    if named != pins:
        at = next((index for index, (name, pin) in enumerate(zip(named, pins, strict=False)) if name != pin), None)
        detail = (
            f"it names {len(named)} files, and the pinned revision {len(pins)}"
            if at is None
            else f"its file {at} is not {pins[at][0]} at {pins[at][1]} bytes, SHA-256 {pins[at][2]}, as pinned"
        )
        raise ManifestError(ManifestFault.NOT_PINNED, detail)
    return manifest
