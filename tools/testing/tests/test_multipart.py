"""The publisher's multipart path (PUBLISH-8) against a stand-in for the weights store on localhost.

The stand-in (`conftest.py`) answers a multipart upload as R2 does: it refuses a part whose bytes are not its signed
MD5 and a completion whose parts are not the ones uploaded, and makes an object whose ETag is the MD5 of its parts'
MD5s and their count. The test checkpoint is an index and two shards, the first past one part at the least part size
R2 takes, planned and published with that size as the limit of one PUT; every expected value is written by hand.
"""

import hashlib
import json
import secrets
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pytest
from msgspec import structs

from pluralis.engine.plugins.checkpoint import Checkpoint, PinnedFile
from pluralis.testing.links import MAX_EXPIRES_S, Credential, Link, Method, read_links
from pluralis.testing.multipart import (
    MIN_PART_BYTES,
    PartsError,
    PartsFile,
    PlannedFile,
    plan_parts,
    read_parts,
    write_parts,
)
from pluralis.testing.publish import run_put, run_sign
from pluralis.testing.weights_manifest import encode_manifest, manifest_for

REPO = "test/checkpoint"
REVISION = "0123456789abcdef0123456789abcdef01234567"
INDEX = "model.safetensors.index.json"
FIRST = "model-00001-of-00002.safetensors"
SECOND = "model-00002-of-00002.safetensors"
WEIGHT_MAP = {"embed.weight": FIRST, "layers.0.attn.wq.weight": FIRST, "layers.1.ffn.w1.weight": SECOND}
# why: a shard past one part at the least part size R2 takes, so its plan holds two parts, the second of 4,096 bytes,
# while the index and the second shard go up in one PUT each
BIG = hashlib.shake_256(b"a shard past one part").digest(MIN_PART_BYTES + 4096)
FILES = {
    INDEX: json.dumps({"metadata": {}, "weight_map": WEIGHT_MAP}).encode() + b"\n",
    FIRST: BIG,
    SECOND: b"\x5a\xa5" * 512,
}
CHANGED = BIG[:-1] + bytes([BIG[-1] ^ 0xFF])
PREFIX = "weights/"
MANIFEST_KEY = f"{REPO}/{REVISION}/manifest.json"
# units: seconds a test's links live, far past any test's run
LIFE_S = 3600
# why: the ETag the store gives the shard made of its two parts, the MD5 of their binary MD5s, a hyphen and their
# count, worked out here from the bytes, not by the publisher's own `multipart_etag`
BIG_ETAG = (
    hashlib.md5(
        hashlib.md5(BIG[:MIN_PART_BYTES], usedforsecurity=False).digest()
        + hashlib.md5(BIG[MIN_PART_BYTES:], usedforsecurity=False).digest(),
        usedforsecurity=False,
    ).hexdigest()
    + "-2"
)
OTHER_ETAG = "0" * 32 + "-2"


def pinned(name: str, data: bytes) -> PinnedFile:
    return PinnedFile(name=name, size_bytes=len(data), sha256=hashlib.sha256(data).hexdigest())


def key_of(name: str) -> str:
    """The store-relative key of the test checkpoint's file `name`."""
    return f"{REPO}/{REVISION}/{name}"


CHECKPOINT = Checkpoint(
    repo=REPO,
    revision=REVISION,
    index=pinned(INDEX, FILES[INDEX]),
    shards=(pinned(FIRST, BIG), pinned(SECOND, FILES[SECOND])),
)
# why: the index's plan as `parts` would make it if the index were past one PUT, which it is not
INDEX_PLAN = PlannedFile(
    name=INDEX,
    size_bytes=len(FILES[INDEX]),
    sha256=hashlib.sha256(FILES[INDEX]).hexdigest(),
    md5s=(hashlib.md5(FILES[INDEX], usedforsecurity=False).hexdigest(),),
)


def filled(folder: Path, files: dict[str, bytes]) -> Path:
    folder.mkdir()
    for name, data in files.items():
        (folder / name).write_bytes(data)
    return folder


def environment(store, credential: Credential) -> dict[str, str]:
    """The environment `sign` reads: the stand-in's place under PREFIX and `credential` as the write key."""
    return {
        "WEIGHTS_STORE_ENDPOINT": store.url,
        "WEIGHTS_STORE_BUCKET": store.bucket,
        "WEIGHTS_STORE_PREFIX": PREFIX,
        "WEIGHTS_STORE_WRITE_KEY_ID": credential.key_id,
        "WEIGHTS_STORE_WRITE_SECRET": credential.secret,
    }


@pytest.fixture
def write_key() -> Credential:
    return Credential(key_id=secrets.token_hex(16), secret=secrets.token_hex(32))


@pytest.fixture
def store(start_store, write_key):
    """A stand-in store for the bucket under PREFIX that knows the write key, made for this run."""
    return start_store(prefix=PREFIX, secrets={write_key.key_id: write_key.secret})


@dataclass(frozen=True, slots=True)
class OnTheBox:
    """What the box holds before `sign`: the checkpoint's folder, its manifest file and its plan file."""

    folder: Path
    manifest: Path
    plan: Path


@pytest.fixture
def box(tmp_path: Path) -> OnTheBox:
    """The test checkpoint's files, its manifest at 1 MiB chunks and the plan of its files past one part, as
    `manifest` and `parts` leave them with one part's least size as the limit of one PUT."""
    folder = filled(tmp_path / "checkpoint", FILES)
    manifest, plan = tmp_path / "manifest.json", tmp_path / "parts.json"
    manifest.write_bytes(encode_manifest(manifest_for(CHECKPOINT, folder, licence="mit", chunk_bytes=2**20)))
    write_parts(plan, plan_parts(CHECKPOINT, folder, part_bytes=MIN_PART_BYTES, workers=2, over_bytes=MIN_PART_BYTES))
    return OnTheBox(folder=folder, manifest=manifest, plan=plan)


def sign(
    store, write_key: Credential, box: OnTheBox, links: Path, *, plan: Path | None = None, expires_s: int = LIFE_S
) -> int:
    """`sign` of the test checkpoint with the box's manifest and `plan`, the box's by default, into `links`."""
    environ = environment(store, write_key)
    parts = plan or box.plan
    return run_sign(
        CHECKPOINT, box.manifest, links, environ=environ, expires_s=expires_s, parts=parts, over_bytes=MIN_PART_BYTES
    )


def put(box: OnTheBox, links: Path, *, plan: Path | None = None) -> int:
    """`put` of the test checkpoint from the box through `links` with `plan`, the box's by default."""
    parts = plan or box.plan
    return run_put(CHECKPOINT, box.folder, box.manifest, links, workers=2, parts=parts, over_bytes=MIN_PART_BYTES)


def with_file(plan: PartsFile, **changes: object) -> PartsFile:
    """`plan` with its one file changed as `changes` say."""
    return structs.replace(plan, files=(structs.replace(plan.files[0], **changes),))


def signature_of(link: Link) -> str:
    return parse_qs(urlsplit(link.url).query)["X-Amz-Signature"][0]


@pytest.mark.model
@pytest.mark.assertion("PUBLISH-8")
def test_a_file_past_one_part_goes_up_in_its_parts_and_a_second_signing_starts_no_upload(
    store, write_key, box, tmp_path
):
    """Signed with the plan, a publish puts the big shard in two part PUTs into the upload `sign` started once a HEAD
    found no object under its key, completes it with a POST, puts the other files in one PUT each and the manifest
    last; the store holds every file's bytes and the manifest, and no upload is left open. A second `sign` finds the
    shard in place and starts no upload, and a publish through its links sends nothing, keeping the shard by its
    pinned size and the ETag its parts' MD5s give. A publisher whose ETag differed from the store's would fail the
    shard it had just put, one that judged a multipart object by a SHA-256 the store never keeps would fail it on
    every rerun, and a signer that started an upload whatever the store held would leave an open upload behind each
    signing and the box a completion over a file in place."""
    first, second = tmp_path / "links.json", tmp_path / "again.json"
    statuses = [sign(store, write_key, box, first), put(box, first)]
    before = len(store.requests)
    statuses += [sign(store, write_key, box, second), put(box, second)]

    big = [(method, status) for method, key, status in store.requests[:before] if key == key_of(FIRST)]
    rerun = [(method, key) for method, key, _ in store.requests[before:] if method in {"PUT", "POST"}]
    assert statuses == [0, 0, 0, 0]
    assert store.objects == {key_of(name): data for name, data in FILES.items()} | {
        MANIFEST_KEY: box.manifest.read_bytes()
    }
    assert big == [
        ("HEAD", 404),
        ("POST", 200),
        ("HEAD", 404),
        ("PUT", 200),
        ("PUT", 200),
        ("POST", 200),
        ("HEAD", 200),
    ]
    assert (store.uploads, rerun) == ({}, [])


@pytest.mark.model
@pytest.mark.assertion("PUBLISH-8")
def test_a_part_the_store_refuses_leaves_its_upload_open_for_a_rerun_through_the_same_links(
    store, write_key, box, tmp_path, capfd
):
    """The big shard's last byte changes on the box once its links are signed: the store refuses its second part,
    whose bytes are not the MD5 signed in, makes no object under its key, and the publish names the shard failed with
    its upload open, exits 1 and never puts the manifest. With the byte mended, a publish through the same links sends
    both parts again, completes the upload and puts the manifest. A publisher that signed no MD5 into a part's PUT
    would leave the part's bytes to a box's own check of the store's answer, which a box running another client never
    makes, and one whose rerun could not finish an upload a failed part left open would leave a new signing as the
    only way on."""
    links = tmp_path / "links.json"
    sign(store, write_key, box, links)
    (box.folder / FIRST).write_bytes(CHANGED)
    failed = put(box, links)
    held = (key_of(FIRST) in store.objects, MANIFEST_KEY in store.objects, len(store.uploads))
    printed = capfd.readouterr().out
    (box.folder / FIRST).write_bytes(BIG)

    mended = put(box, links)

    assert (failed, held, mended) == (1, (False, False, 1), 0)
    assert ("PUT", key_of(FIRST), 400) in store.requests
    assert (f"{FIRST}: failed" in printed, "its upload stays open" in printed) == (True, True)
    assert (store.objects[key_of(FIRST)], MANIFEST_KEY in store.objects, store.uploads) == (BIG, True, {})


@pytest.mark.model
@pytest.mark.assertion("PUBLISH-8")
@pytest.mark.parametrize(
    ("data", "etags"),
    [
        pytest.param(BIG, {key_of(FIRST): OTHER_ETAG}, id="another-etag"),
        pytest.param(BIG, {}, id="no-etag"),
        pytest.param(BIG + b"\0", {key_of(FIRST): BIG_ETAG}, id="the-planned-etag-a-byte-longer"),
    ],
)
def test_an_object_under_a_planned_key_counts_only_at_its_pinned_size_and_planned_etag(
    store, write_key, box, tmp_path, capfd, data, etags
):
    """An object already under the big shard's key, at the pinned size with another ETag or none, or a byte longer
    with the planned ETag: `sign` starts no upload over it, and `put` names the shard failed, exits 1, sends no PUT or
    POST for it, leaves the object as it was and puts no manifest. A publisher that judged a multipart object by its
    size alone, or took any ETag, would publish a manifest over another upload's bytes; one that judged it by its ETag
    alone would take an object of another size; and a signer that started an upload over an object would give the box
    a completion under a key that already holds one."""
    store.objects[key_of(FIRST)] = data
    store.etags.update(etags)
    links = tmp_path / "links.json"

    statuses = (sign(store, write_key, box, links), put(box, links))

    sent = [(method, status) for method, key, status in store.requests if key == key_of(FIRST)]
    assert (statuses, sent) == ((0, 1), [("HEAD", 200), ("HEAD", 200)])
    assert (store.objects[key_of(FIRST)], MANIFEST_KEY in store.objects, store.uploads) == (data, False, {})
    assert f"{FIRST}: failed" in capfd.readouterr().out


@pytest.mark.unit
@pytest.mark.assertion("PUBLISH-8")
@pytest.mark.parametrize(
    ("change", "fault"),
    [
        pytest.param(
            lambda plan: structs.replace(plan, revision="f" * 40), "parts_not_the_pin", id="another-revision"
        ),
        pytest.param(
            lambda plan: with_file(plan, sha256=hashlib.sha256(b"other").hexdigest()),
            "parts_not_the_pin",
            id="a-file-at-another-sha256",
        ),
        pytest.param(
            lambda plan: with_file(plan, size_bytes=len(BIG) - 1), "parts_not_the_pin", id="a-file-at-another-size"
        ),
        pytest.param(
            lambda plan: with_file(plan, name="model-00003-of-00002.safetensors"),
            "parts_not_the_pin",
            id="a-file-the-pins-do-not-name",
        ),
        pytest.param(
            lambda plan: with_file(plan, md5s=plan.files[0].md5s[:1]),
            "parts_file_invalid",
            id="a-part-without-its-md5",
        ),
        pytest.param(
            lambda plan: structs.replace(plan, files=plan.files * 2), "parts_file_invalid", id="a-file-named-twice"
        ),
        pytest.param(
            lambda plan: structs.replace(plan, files=(*plan.files, INDEX_PLAN)),
            "parts_file_invalid",
            id="a-file-one-put-holds",
        ),
        pytest.param(
            lambda plan: structs.replace(plan, files=()), "parts_file_invalid", id="a-file-past-one-part-left-out"
        ),
    ],
)
def test_signing_refuses_a_plan_that_is_not_the_pins_before_any_request(
    store, write_key, box, tmp_path, capfd, change, fault
):
    """A plan of another revision, of a file at another SHA-256 or size than its pin's or one the pins don't name,
    short of an MD5 for one of its parts, naming a file twice, taking a file one PUT holds or leaving out a file past
    one PUT is refused: `sign` exits 2, makes no links file, starts no upload and names the fault. A signer that took
    the plan as it came would sign parts of bytes the pins never named, an upload the box can't complete, an MD5 from
    the box where a single PUT would sign in the pinned SHA-256, or a PUT the store refuses for its size."""
    plan, links = tmp_path / "changed.json", tmp_path / "links.json"
    write_parts(plan, change(read_parts(box.plan)))

    status = sign(store, write_key, box, links, plan=plan)

    assert (status, links.exists(), store.requests) == (2, False, [])
    assert f"refused: {fault}" in capfd.readouterr().out


@pytest.mark.unit
@pytest.mark.assertion("PUBLISH-8")
@pytest.mark.parametrize(
    ("change", "fault"),
    [
        pytest.param(lambda plan, link: plan | {"schema": link.url}, "parts_file_invalid", id="schema"),
        pytest.param(lambda plan, link: plan | {link.url: 1}, "parts_file_invalid", id="an-unknown-field"),
        pytest.param(
            lambda plan, link: plan | {"repo": f"{signature_of(link)}/checkpoint"},
            "parts_not_the_pin",
            id="repository",
        ),
        pytest.param(
            lambda plan, link: plan | {"files": [plan["files"][0] | {"name": signature_of(link)}]},
            "parts_not_the_pin",
            id="file-name",
        ),
    ],
)
def test_a_plan_holding_a_link_is_refused_by_sign_and_put_without_showing_it(
    store, write_key, box, tmp_path, capfd, change, fault
):
    """A plan whose schema is a signed link's URL, that holds the URL as a field of its own, or whose repository or
    file name holds the link's signature, as a box holding the links could write it, is refused by `sign` and by
    `put`: each exits 2 before any request and names the fault, and nothing either prints holds the signature or the
    write key's id. A refusal that quoted the plan, or the decoder's message about it, would put a live link in the
    operator's terminal and the run's log, and let a box print what it likes there."""
    links = tmp_path / "links.json"
    sign(store, write_key, box, links)
    link = read_links(links).link(Method.HEAD, key_of(FIRST))
    plan = tmp_path / "changed.json"
    plan.write_text(json.dumps(change(json.loads(box.plan.read_bytes()), link)))
    before = len(store.requests)
    capfd.readouterr()

    statuses = (sign(store, write_key, box, tmp_path / "again.json", plan=plan), put(box, links, plan=plan))

    shown = "".join(capfd.readouterr())
    assert (statuses, store.requests[before:], shown.count(f"refused: {fault}")) == ((2, 2), [], 2)
    assert (signature_of(link) in shown, write_key.key_id in shown) == (False, False)


@pytest.mark.unit
@pytest.mark.assertion("PUBLISH-8")
def test_signing_refuses_a_link_life_past_the_longest_before_any_request(store, write_key, box, tmp_path, capfd):
    """`sign` with a link's life past the longest exits 2, makes no links file and sends no request. A signer that
    checked the life only as it signed the links would start every upload first and still call its exit a refusal
    before any request, telling the operator no upload was started."""
    links = tmp_path / "links.json"

    status = sign(store, write_key, box, links, expires_s=MAX_EXPIRES_S + 1)

    assert (status, links.exists(), store.requests) == (2, False, [])
    assert "refused: links_configuration" in capfd.readouterr().out


@pytest.mark.unit
@pytest.mark.assertion("PUBLISH-8")
def test_signing_that_fails_after_starting_an_upload_names_its_file(store, write_key, box, tmp_path, capfd):
    """`sign` into a folder that doesn't exist starts the big shard's upload and then fails the links file: it exits
    1, not 2, and names the shard whose upload it started. A signer that called every failure a refusal before any
    request would tell the operator no upload was started when one was."""
    links = tmp_path / "missing" / "links.json"

    status = sign(store, write_key, box, links)

    assert (status, store.requests) == (1, [("HEAD", key_of(FIRST), 404), ("POST", key_of(FIRST), 200)])
    assert FIRST in capfd.readouterr().out


@pytest.mark.unit
@pytest.mark.assertion("PUBLISH-8")
@pytest.mark.parametrize(
    ("data", "match"),
    [
        pytest.param(CHANGED, "SHA-256 is not its pin's", id="another-last-byte"),
        pytest.param(BIG + b"\0", f"is {len(BIG) + 1} bytes, and its pin is {len(BIG)}", id="a-byte-longer"),
    ],
)
def test_a_plan_of_a_file_that_is_not_its_pin_is_refused_on_the_box(tmp_path, data, match):
    """`parts` refuses a file whose size is not its pin's before reading it, and one whose bytes are not its pin's
    once it has read them for its parts' MD5s and its SHA-256. A planner that took MD5s from bytes it never checked
    against the pin would have the store take other bytes under the pinned file's key, since the store checks a part
    only against the MD5 the plan gives, and one that read only the pinned size would plan a longer file as its pin."""
    folder = filled(tmp_path / "big", FILES | {FIRST: data})

    with pytest.raises(PartsError, match=match):
        plan_parts(CHECKPOINT, folder, part_bytes=MIN_PART_BYTES, workers=2, over_bytes=MIN_PART_BYTES)
