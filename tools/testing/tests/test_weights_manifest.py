"""The weights manifest (WEIGHTSMANIFEST-1 to WEIGHTSMANIFEST-4): built from a fetched folder, canonical, and only over
pinned bytes; and the store keys a publish signs (PUBLISH-1), which never leave a revision's folder.

The test checkpoint is an index and two shards whose pins come from their own bytes, at a chunk size of 1,024 bytes,
so the first shard makes two whole chunks and a short one and the second exactly one. Every other expected value is
written by hand, and the golden's digests were checked against `sha256sum` over the same byte ranges.
"""

import hashlib
import json
import os
import re
import secrets
import subprocess
import sys
import traceback
from dataclasses import replace
from functools import partial
from pathlib import Path

import msgspec
import pytest
from hypothesis import given
from hypothesis import strategies as st

from pluralis.engine.fetch import MANIFEST
from pluralis.engine.plugins.checkpoint import Checkpoint, PinnedFile
from pluralis.testing.lanes import find_root
from pluralis.testing.repackage import Group, UpstreamFile, Variant, model_layers
from pluralis.testing.weights_manifest import (
    SCHEMA,
    HubFile,
    Manifest,
    ManifestError,
    ManifestFault,
    ManifestFile,
    StoreBlob,
    chunk_count,
    content_address,
    decode_manifest,
    encode_manifest,
    file_key,
    manifest_for,
    manifest_key,
    pinned_manifest,
)

REPO = "test/checkpoint"
REVISION = "0123456789abcdef0123456789abcdef01234567"
INDEX = "model.safetensors.index.json"
FIRST = "model-00001-of-00002.safetensors"
SECOND = "model-00002-of-00002.safetensors"
# why: the embedding and layer 0 in the first shard, layers 1 and 2 and a drafter block in the second
WEIGHT_MAP = {
    "embed.weight": FIRST,
    "layers.0.attn.wq.weight": FIRST,
    "layers.1.ffn.w1.weight": SECOND,
    "layers.2.ffn.w1.weight": SECOND,
    "mtp.0.norm.weight": SECOND,
}
FILES = {
    INDEX: json.dumps({"metadata": {}, "weight_map": WEIGHT_MAP}).encode() + b"\n",
    FIRST: bytes((7 * at + at // 256) % 256 for at in range(2560)),
    SECOND: b"\x5a\xa5" * 512,
}
# units: bytes, so the first shard's 2,560 bytes, no two of whose chunks are alike, make chunks of 1,024, 1,024 and
# 512, and the second's 1,024 bytes one
CHUNK = 1024
LICENCE = "mit"
# why: the golden holds the manifest's bytes and the newline the end-of-file hook gives every text file
GOLDEN = Path("tools/testing/tests/data/weights-manifest.json")
# units: seconds a builder process may take to end once it starts building, far past what the test checkpoint needs
END_S = 5.0


def pinned(name: str) -> PinnedFile:
    data = FILES[name]
    return PinnedFile(name=name, size_bytes=len(data), sha256=hashlib.sha256(data).hexdigest())


CHECKPOINT = Checkpoint(repo=REPO, revision=REVISION, index=pinned(INDEX), shards=(pinned(FIRST), pinned(SECOND)))


@pytest.fixture
def folder(tmp_path: Path) -> Path:
    """A folder holding the test checkpoint's three files with their pinned bytes."""
    for name, data in FILES.items():
        (tmp_path / name).write_bytes(data)
    return tmp_path


def pretty(data: bytes) -> str:
    """The manifest's bytes as indented JSON, so a golden's diff reads field by field."""
    return json.dumps(json.loads(data), indent=2, sort_keys=True)


@pytest.mark.unit
@pytest.mark.assertion("PUBLISH-1")
@pytest.mark.parametrize(
    "key",
    [
        pytest.param(partial(file_key, REPO, REVISION, "sub/model.safetensors"), id="a-path"),
        pytest.param(partial(file_key, REPO, REVISION, "../model.safetensors"), id="a-path-up-a-folder"),
        pytest.param(partial(file_key, REPO, REVISION, ".hidden"), id="a-leading-dot"),
        pytest.param(partial(file_key, REPO, REVISION, MANIFEST), id="the-manifests-own-name"),
        pytest.param(partial(file_key, "checkpoint", REVISION, FIRST), id="a-file-of-a-repository-with-no-owner"),
        pytest.param(partial(manifest_key, "../checkpoint", REVISION), id="a-repository-up-a-folder"),
        pytest.param(partial(manifest_key, "test/..", REVISION), id="a-repository-ending-up-a-folder"),
        pytest.param(partial(manifest_key, REPO, "main"), id="a-branch-not-a-commit"),
    ],
)
def test_a_key_that_would_leave_its_revisions_folder_is_refused(key):
    """A file's key and the manifest's each refuse a repository id that is not an owner and a name and a revision
    that is not a commit, and a file's refuses a name that is a path, starts with a dot or is the manifest's own, so
    no signed link names an object outside its revision's folder or two objects under one key. A check of the leading
    dot alone would pass `sub/model.safetensors`, and a manifest key that skipped the folder's check would sign a
    link outside it."""
    with pytest.raises(ValueError, match="is not a"):
        key()


@pytest.mark.unit
@pytest.mark.assertion("WEIGHTSMANIFEST-1")
def test_a_folders_manifest_is_its_golden_byte_for_byte(folder, golden):
    """The manifest of the fetched test checkpoint is the golden's bytes: the schema, the repository, revision and
    licence, the chunk size, and per file in the table's order its pin, its layers from the index (none for the index,
    0 for the first shard, 1 and 2 for the second, whose drafter block is no layer), its blob and Hub sources and its
    chunk digests, the first shard's last one short. A manifest whose bytes moved with the code that wrote them would
    change its SHA-256, so every box pinned to it would refuse the published copy."""
    manifest = manifest_for(CHECKPOINT, folder, licence=LICENCE, chunk_bytes=CHUNK)

    golden(find_root(Path.cwd()) / GOLDEN, encode_manifest(manifest) + b"\n", render=pretty)


hex64 = st.text(alphabet="0123456789abcdef", min_size=64, max_size=64)
names = st.from_regex(r"[A-Za-z0-9][A-Za-z0-9._-]{0,24}", fullmatch=True)


@st.composite
def manifests(draw: st.DrawFn) -> Manifest:
    """A manifest whose files are consistent with its chunk size, as `decode_manifest` requires, of any field
    values."""
    chunk_bytes = draw(st.integers(min_value=1, max_value=2**30))
    repo = draw(st.from_regex(r"[A-Za-z0-9][A-Za-z0-9._-]{0,12}/[A-Za-z0-9][A-Za-z0-9._-]{0,12}", fullmatch=True))
    revision = draw(st.text(alphabet="0123456789abcdef", min_size=40, max_size=40))
    files: list[ManifestFile] = []
    for name in draw(st.lists(names, max_size=4, unique=True)):
        size = draw(st.integers(min_value=0, max_value=4 * chunk_bytes))
        digest = draw(hex64)
        files.append(
            ManifestFile(
                name=name,
                size_bytes=size,
                sha256=digest,
                layers=tuple(sorted(draw(st.sets(st.integers(min_value=0, max_value=1024), max_size=3)))),
                sources=(StoreBlob(key=content_address(digest)), HubFile(repo=repo, revision=revision, name=name)),
                chunks=tuple(draw(hex64) for _ in range(chunk_count(size, chunk_bytes))),
            )
        )
    licence = draw(st.from_regex(r"[a-z0-9][a-z0-9.+-]{0,15}", fullmatch=True))
    return Manifest(
        schema=SCHEMA, repo=repo, revision=revision, licence=licence, chunk_bytes=chunk_bytes, files=tuple(files)
    )


@pytest.mark.model
@pytest.mark.assertion("WEIGHTSMANIFEST-1")
@given(manifest=manifests())
def test_a_manifests_bytes_are_its_sorted_key_encoding_and_decode_to_itself(manifest):
    """For any manifest, its bytes equal an independent encoding of its value with every object's keys sorted and no
    whitespace (the standard library's json over msgspec's builtins, whose keys come in the structs' declared order),
    and they decode back to the same value. Bytes that followed the order the fields are declared in would change the
    manifest's hash when a field moved, so the pinned hash would refuse a manifest whose value never changed."""
    reference = json.dumps(msgspec.to_builtins(manifest), sort_keys=True, separators=(",", ":")).encode()

    data = encode_manifest(manifest)

    assert data == reference
    assert decode_manifest(data) == manifest


def edited(manifest: bytes, edit: str) -> bytes:
    """The manifest's bytes with one hand-made fault: whitespace after its first brace, the first shard's last chunk
    digest left out, or the second shard's blob key pointing at the first shard's blob."""
    document = json.loads(manifest)
    first, second = document["files"][1], document["files"][2]
    if edit == "whitespace":
        return b"{ " + manifest[1:]
    if edit == "chunk-left-out":
        first["chunks"] = first["chunks"][:-1]
    else:
        second["sources"][0]["key"] = first["sources"][0]["key"]
    return json.dumps(document, sort_keys=True, separators=(",", ":")).encode()


@pytest.mark.unit
@pytest.mark.assertion("WEIGHTSMANIFEST-1")
@pytest.mark.parametrize(
    ("edit", "match"),
    [
        pytest.param("whitespace", "not the canonical encoding", id="not-canonical"),
        pytest.param("chunk-left-out", "lists 2 chunk digests, and its 2560 bytes make 3", id="chunk-left-out"),
        pytest.param("another-blob", "sources are not its blob", id="source-another-blob"),
    ],
)
def test_a_manifest_that_is_not_canonical_or_not_consistent_is_refused(folder, edit, match):
    """A manifest with whitespace, with a file's last chunk digest left out, or naming another file's blob as a file's
    source is refused at decode, naming the fault. A reader that took the short chunk list would leave a file's tail
    unchecked until the whole file failed its pin after the download, and one that followed the other blob's key
    would fetch the wrong file."""
    data = edited(encode_manifest(manifest_for(CHECKPOINT, folder, licence=LICENCE, chunk_bytes=CHUNK)), edit)

    with pytest.raises(ManifestError, match=match) as raised:
        decode_manifest(data)

    assert raised.value.fault is ManifestFault.INVALID


@pytest.mark.unit
@pytest.mark.assertion("WEIGHTSMANIFEST-2")
@pytest.mark.parametrize(
    ("bytes_on_disk", "fault"),
    [
        pytest.param(b"\x00" + FILES[SECOND][1:], ManifestFault.FILE_DIGEST_MISMATCH, id="one-byte-changed"),
        pytest.param(FILES[SECOND] + b"\x00", ManifestFault.FILE_SIZE_MISMATCH, id="one-byte-appended"),
        pytest.param(FILES[SECOND][:-1], ManifestFault.FILE_SIZE_MISMATCH, id="one-byte-short"),
    ],
)
def test_a_folder_whose_shard_differs_from_its_pin_gets_no_manifest(folder, bytes_on_disk, fault):
    """A folder whose second shard has a byte changed, a byte appended or a byte too few is refused by the shard's
    name and fault, and no manifest is made. A manifest over those bytes would name a blob whose bytes are not the
    pinned ones, and the publisher would sign and upload it."""
    (folder / SECOND).write_bytes(bytes_on_disk)

    with pytest.raises(ManifestError, match=SECOND) as raised:
        manifest_for(CHECKPOINT, folder, licence=LICENCE, chunk_bytes=CHUNK)

    assert raised.value.fault is fault


# why: the builder in a process of its own, so a test can see it end, and kill it when it waits for ever; with a path
# in SWAP, its audit hook puts a FIFO with no writer in place of that file at the file's first open, after any check
BUILDER = """
import json
import os
import sys
from pathlib import Path

from pluralis.engine.plugins.checkpoint import Checkpoint, PinnedFile
from pluralis.testing.weights_manifest import manifest_for

spec = json.loads(sys.argv[1])
pins = [PinnedFile(name=name, size_bytes=size, sha256=sha256) for name, size, sha256 in spec["files"]]
checkpoint = Checkpoint(repo=spec["repo"], revision=spec["revision"], index=pins[0], shards=tuple(pins[1:]))
swap = [spec["swap"]]


def at_open(event, arguments):
    if event == "open" and swap[0] is not None and str(arguments[0]) == swap[0]:
        path, swap[0] = swap[0], None
        os.unlink(path)
        os.mkfifo(path, 0o600)


sys.addaudithook(at_open)
print("building", flush=True)
manifest_for(checkpoint, Path(spec["folder"]), licence="mit", chunk_bytes=1024)
"""


def ended(process: subprocess.Popen[bytes]) -> tuple[bool, bytes]:
    """Whether `process` ends within END_S, and what it wrote to its error stream; one still running then is killed."""
    try:
        _, errors = process.communicate(timeout=END_S)
    except subprocess.TimeoutExpired:
        process.kill()
        return False, process.communicate()[1]
    return True, errors


@pytest.mark.model
@pytest.mark.assertion("WEIGHTSMANIFEST-3")
@pytest.mark.parametrize(
    ("fifo", "swapped"),
    [pytest.param(SECOND, False, id="a-shard-that-is-a-fifo"), pytest.param(INDEX, True, id="the-index-at-its-open")],
)
def test_a_builder_refuses_a_file_that_is_a_fifo_without_waiting_for_a_writer(folder, fifo, swapped):
    """A builder process over a folder whose second shard is a FIFO with no writer, or whose index a FIFO with no
    writer takes the place of at the index's first open, after any check of it, refuses the file by its name as no
    regular file and exits 1 within END_S of starting to build. A builder that opened either as a file would wait for
    a writer that never comes, and the publisher's `manifest` command with it, past any deadline; one that checked the
    index by its path before an open that waits would be held all the same."""
    if not swapped:
        (folder / fifo).unlink()
        os.mkfifo(folder / fifo, 0o600)
    spec = {
        "repo": REPO,
        "revision": REVISION,
        "folder": str(folder),
        "files": [[file.name, file.size_bytes, file.sha256] for file in (CHECKPOINT.index, *CHECKPOINT.shards)],
        "swap": str(folder / fifo) if swapped else None,
    }
    process = subprocess.Popen(
        (sys.executable, "-c", BUILDER, json.dumps(spec)), stdout=subprocess.PIPE, stderr=subprocess.PIPE
    )
    assert process.stdout is not None

    started = process.stdout.readline()
    finished, errors = ended(process)

    assert (started, finished, process.returncode) == (b"building\n", True, 1)
    assert (ManifestFault.FILE_SIZE_MISMATCH.value.encode() in errors, b"not a regular file" in errors) == (True, True)
    assert fifo.encode() in errors


@pytest.mark.unit
@pytest.mark.assertion("WEIGHTSMANIFEST-1")
def test_the_committed_manifest_golden_reads_as_the_manifest_it_holds():
    """The committed golden, written before any later change, decodes to the test checkpoint's manifest: the schema,
    the repository, revision and licence, 1,024-byte chunks, and per file in the table's order its name, its size, the
    layers the index places in it (none, 0, then 1 and 2), one chunk digest per 1,024 bytes (1, 3 and 1), and its blob
    under its SHA-256 first among its sources. A reader that changed what a field means, or refused a manifest written
    before the change, would turn every published manifest away while the writer's own bytes still matched."""
    golden = (find_root(Path.cwd()) / GOLDEN).read_bytes()

    manifest = decode_manifest(golden.removesuffix(b"\n"))

    assert (manifest.schema, manifest.repo, manifest.revision, manifest.licence, manifest.chunk_bytes) == (
        SCHEMA,
        REPO,
        REVISION,
        LICENCE,
        CHUNK,
    )
    assert [(file.name, file.size_bytes, file.layers, len(file.chunks)) for file in manifest.files] == [
        (INDEX, len(FILES[INDEX]), (), 1),
        (FIRST, 2560, (0,), 3),
        (SECOND, 1024, (1, 2), 1),
    ]
    assert [file.sources[0] for file in manifest.files] == [
        StoreBlob(key=content_address(pinned(name).sha256)) for name in FILES
    ]


def signed_url() -> tuple[str, str, str]:
    """A signed GET link's URL in the shape the signer makes, with a key id and a signature made for this run, and
    those two."""
    key_id, signature = secrets.token_hex(16), secrets.token_hex(32)
    query = (
        f"X-Amz-Algorithm=AWS4-HMAC-SHA256&X-Amz-Credential={key_id}%2F20261101%2Fauto%2Fs3%2Faws4_request"
        f"&X-Amz-Date=20261101T000000Z&X-Amz-Expires=3600&X-Amz-SignedHeaders=host&X-Amz-Signature={signature}"
    )
    return f"https://store.example.net/test-bucket/weights/{content_address('0' * 64)}?{query}", key_id, signature


def planted(manifest: bytes, change: str, url: str, signature: str) -> bytes:
    """The manifest's bytes with a signed link's URL, or its signature, where the decoder refuses it: as the schema,
    as the name of a field the schema lacks, as a source's kind, or as a file's name beside a chunk list too short."""
    document = json.loads(manifest)
    first = document["files"][1]
    if change == "url-as-schema":
        document["schema"] = url
    elif change == "url-as-an-unknown-field":
        document[url] = 1
    elif change == "url-as-a-sources-kind":
        first["sources"][0]["kind"] = url
    else:
        first["name"] = signature
        first["chunks"] = first["chunks"][:-1]
    return json.dumps(document, sort_keys=True, separators=(",", ":")).encode()


@pytest.mark.unit
@pytest.mark.assertion("WEIGHTSMANIFEST-1")
@pytest.mark.parametrize(
    "change",
    ["url-as-schema", "url-as-an-unknown-field", "url-as-a-sources-kind", "signature-as-a-files-name"],
)
def test_a_malformed_manifest_is_refused_without_showing_what_it_holds(folder, change):
    """A manifest carrying a signed link's URL as its schema, as the name of a field the schema lacks or as a source's
    kind, and one whose file is named with the link's signature beside a chunk list too short, is refused as invalid,
    and neither the signature nor the key's id appears in the refusal's message, its repr, its traceback or the error
    it was raised from. The decoder quotes an enum's or a tag's value and an unknown field's name, so a refusal that
    kept its message, or named a file by its name, would print a bearer capability wherever the manifest went wrong."""
    url, key_id, signature = signed_url()
    data = planted(
        encode_manifest(manifest_for(CHECKPOINT, folder, licence=LICENCE, chunk_bytes=CHUNK)), change, url, signature
    )

    with pytest.raises(ManifestError, match=ManifestFault.INVALID.value) as raised:
        decode_manifest(data)

    error = raised.value
    shown = "".join([str(error), repr(error), *traceback.format_exception(error), repr(error.__context__)])
    assert [secret for secret in (signature, key_id) if secret in shown] == []


# why: a variant of the test checkpoint whose drafter block sits under a `layers.` name of its own, as DFlash's do
VARIANT_MAP = WEIGHT_MAP | {"draft.layers.0.norm.weight": SECOND}
VARIANT_FILES = FILES | {INDEX: json.dumps({"metadata": {}, "weight_map": VARIANT_MAP}).encode() + b"\n"}


@pytest.mark.unit
@pytest.mark.assertion("WEIGHTSMANIFEST-4")
def test_a_variants_manifest_sends_a_box_to_the_store_alone_and_passes_for_no_other_record(tmp_path):
    """A repackaged variant's manifest sources each file from its blob alone, since no Hub file has its bytes, and
    counts its drafter's `draft.layers.0.` block as no model layer, so the second file holds layers 1 and 2 only;
    and that manifest is refused for the revision's own record, which sources from the Hub too. A variant's manifest
    that sent a box to the Hub would fetch the upstream file of the same name, and a layer map by name alone would
    put the drafter on layer 0's stage. The revision's own manifest, which sources from the Hub too, is refused for
    the variant's record."""
    for name, data in VARIANT_FILES.items():
        (tmp_path / name).write_bytes(data)
    index = PinnedFile(
        name=INDEX, size_bytes=len(VARIANT_FILES[INDEX]), sha256=hashlib.sha256(VARIANT_FILES[INDEX]).hexdigest()
    )
    record = Checkpoint(repo=REPO, revision=REVISION, index=index, shards=CHECKPOINT.shards, variant="per-layer")
    upstream = UpstreamFile(path=INDEX, size_bytes=index.size_bytes, sha256=index.sha256)
    variant = Variant(
        name="per-layer",
        repo=REPO,
        revision=REVISION,
        index=upstream,
        files=(),
        excluded=(),
        groups=(
            Group(pattern=re.compile(r"layers\.(?P<layer>\d+)\."), stem="layer-{layer}", model_layer=True),
            Group(pattern=re.compile(r"(?:embed|mtp|draft)\."), stem="rest"),
        ),
        part_bytes=CHUNK,
    )

    manifest = manifest_for(
        record, tmp_path, licence=LICENCE, chunk_bytes=CHUNK, layers_of=partial(model_layers, variant)
    )

    assert [file.sources for file in manifest.files] == [
        (StoreBlob(key=content_address(file.sha256)),) for file in manifest.files
    ]
    assert [file.layers for file in manifest.files] == [(), (0,), (1, 2)]
    assert pinned_manifest(encode_manifest(manifest), record) == manifest
    with pytest.raises(ManifestError, match="not sourced from its blob and then the Hub"):
        pinned_manifest(encode_manifest(manifest), replace(record, variant=None))
    own = manifest_for(replace(record, variant=None), tmp_path, licence=LICENCE, chunk_bytes=CHUNK)
    with pytest.raises(ManifestError, match="not sourced from the store alone"):
        pinned_manifest(encode_manifest(own), record)
