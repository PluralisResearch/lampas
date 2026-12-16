"""The publisher (PUBLISH-1 to PUBLISH-7) against a stand-in for the weights store on localhost.

The stand-in (`conftest.py`) checks each presigned request's signature, refuses a PUT whose body's SHA-256 is not its
signed checksum, and records every request. The test checkpoint is an index and two shards whose pins come from their
own bytes; every other expected value is written by hand. The multipart path (PUBLISH-8) is `test_multipart.py`'s.
"""

import base64
import contextlib
import hashlib
import json
import logging
import os
import secrets
import signal
import socket
import subprocess
import sys
import threading
import time
import traceback
import tracemalloc
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, quote, urlsplit

import pytest

from pluralis.contracts.limits import SAFE_INTEGER_MAX
from pluralis.engine.plugins.checkpoint import Checkpoint, PinnedFile
from pluralis.engine.plugins.deepseek_v4.checkpoints import FLASH_0731
from pluralis.engine.plugins.deepseek_v4.config import FLASH_0731_ID
from pluralis.testing.links import (
    Credential,
    Link,
    Links,
    Method,
    Store,
    Wanted,
    checksum_headers,
    read_links,
    sign_links,
    write_links,
)
from pluralis.testing.publish import State, publish, publish_links, run_manifest, run_put, run_sign
from pluralis.testing.publish import main as publish_command
from pluralis.testing.transfers import Client, TransferError
from pluralis.testing.weights_manifest import MAX_MANIFEST_BYTES, encode_manifest, manifest_for

REPO = "test/checkpoint"
REVISION = "0123456789abcdef0123456789abcdef01234567"
INDEX = "model.safetensors.index.json"
FIRST = "model-00001-of-00002.safetensors"
SECOND = "model-00002-of-00002.safetensors"
WEIGHT_MAP = {"embed.weight": FIRST, "layers.0.attn.wq.weight": FIRST, "layers.1.ffn.w1.weight": SECOND}
FILES = {
    INDEX: json.dumps({"metadata": {}, "weight_map": WEIGHT_MAP}).encode() + b"\n",
    FIRST: bytes((7 * at + at // 256) % 256 for at in range(2560)),
    SECOND: b"\x5a\xa5" * 512,
}
CHANGED = b"\xa5" + FILES[SECOND][1:]
PREFIX = "weights/"
MANIFEST_KEY = f"{REPO}/{REVISION}/manifest.json"
# units: seconds a test's links live, far past any test's run
LIFE_S = 3600
# units: seconds a bounded publish may take to end once its deadline passes or it is interrupted, far past what a
# publish of a few kilobytes needs; and the most a test waits for a process of its own to reach a point, coverage on
END_S, REACH_S = 5.0, 30.0
# units: seconds between a test's looks at a condition it waits for
POLL_S = 0.01
# units: seconds a connection that fills a listener's backlog waits to be held, far past a connect on localhost
FILL_S = 0.2


def pinned(name: str, data: bytes) -> PinnedFile:
    return PinnedFile(name=name, size_bytes=len(data), sha256=hashlib.sha256(data).hexdigest())


def key_of(name: str) -> str:
    """The store-relative key of the test checkpoint's file `name`, beside its manifest, where the node's fetch reads
    it."""
    return f"{REPO}/{REVISION}/{name}"


CHECKPOINT = Checkpoint(
    repo=REPO,
    revision=REVISION,
    index=pinned(INDEX, FILES[INDEX]),
    shards=(pinned(FIRST, FILES[FIRST]), pinned(SECOND, FILES[SECOND])),
)


def new_credential() -> Credential:
    """A key made for this run, the shape of R2's."""
    return Credential(key_id=secrets.token_hex(16), secret=secrets.token_hex(32))


def filled(folder: Path, files: dict[str, bytes]) -> Path:
    folder.mkdir()
    for name, data in files.items():
        (folder / name).write_bytes(data)
    return folder


@pytest.fixture
def folder(tmp_path: Path) -> Path:
    """The test checkpoint's three files with their pinned bytes, as `tools/fetch-checkpoint` leaves them."""
    return filled(tmp_path / "checkpoint", FILES)


@pytest.fixture
def manifest(folder: Path) -> bytes:
    """The test checkpoint's manifest bytes, at 1,024-byte chunks."""
    return encode_manifest(manifest_for(CHECKPOINT, folder, licence="mit", chunk_bytes=1024))


@pytest.fixture
def write_key() -> Credential:
    return new_credential()


@pytest.fixture
def store(start_store, write_key):
    """A stand-in store for the bucket under PREFIX that knows the write key, made for this run."""
    return start_store(prefix=PREFIX, secrets={write_key.key_id: write_key.secret})


def signed(store, write_key: Credential, manifest: bytes, path: Path) -> Links:
    """The publisher's links for the test checkpoint with `manifest`, signed with the write key, written to the 0600
    file `path` and read back as a box reads them."""
    place = Store(endpoint=store.url, bucket=store.bucket, prefix=PREFIX)
    write_links(path, publish_links(CHECKPOINT, manifest, place, write_key, now=datetime.now(UTC), expires_s=LIFE_S))
    return read_links(path)


@pytest.fixture
def links(store, write_key, manifest, tmp_path) -> Links:
    """The publisher's links for the test checkpoint and its manifest."""
    return signed(store, write_key, manifest, tmp_path / "links.json")


@pytest.mark.model
@pytest.mark.assertion("PUBLISH-1")
def test_a_publish_puts_each_file_then_the_manifest_once_every_file_is_confirmed(store, folder, manifest, links):
    """Into an empty store a publish puts each file under its name in its revision's folder with its bytes and the
    manifest beside them, where the node's fetch reads both, and the manifest's PUT comes after a HEAD that found each
    file in place. A publisher that wrote another layout would put the files where no fetch reads them, and one that
    sent the manifest first, or alongside the files, would publish a manifest naming a file that is not there yet, or
    never arrived."""
    outcomes = publish(CHECKPOINT, folder, manifest, links, workers=2)

    expected = {key_of(name): data for name, data in FILES.items()} | {MANIFEST_KEY: manifest}
    manifest_put = store.requests.index(("PUT", MANIFEST_KEY, 200))
    confirmed = [
        max(at for at, request in enumerate(store.requests) if request == ("HEAD", key_of(name), 200))
        for name in FILES
    ]
    assert store.objects == expected
    assert [(outcome.name, outcome.state) for outcome in outcomes] == [
        (INDEX, State.UPLOADED),
        (FIRST, State.UPLOADED),
        (SECOND, State.UPLOADED),
        (MANIFEST_KEY, State.UPLOADED),
    ]
    assert max(confirmed) < manifest_put


# why: a 200 that names five bytes of body and sends none before the stand-in closes the connection; and the head of a
# 200 with a chunked body, which a test follows with a chunk-size line and the body it wants
CUT_SHORT = b"HTTP/1.1 200 OK\r\nContent-Length: 5\r\n\r\n"
CHUNKED = b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n"


@pytest.mark.model
@pytest.mark.assertion("PUBLISH-1")
def test_a_file_whose_put_answer_ends_short_is_still_confirmed_and_published(store, folder, manifest, links):
    """When the store keeps the second shard's bytes and answers its PUT 200 with a length of five bytes and no body
    before it closes the connection, the HEAD that confirms the shard finds it, every file lands and the manifest goes
    up. A client that kept a connection whose answer ended short of its length would send that HEAD down the closed
    socket and name a shard the store holds failed, keeping the manifest back."""
    store.canned[("PUT", key_of(SECOND))] = CUT_SHORT

    outcomes = publish(CHECKPOINT, folder, manifest, links, workers=2)

    states = {outcome.name: outcome.state for outcome in outcomes}
    assert states == dict.fromkeys((INDEX, FIRST, SECOND, MANIFEST_KEY), State.UPLOADED)
    assert store.objects == {key_of(name): data for name, data in FILES.items()} | {MANIFEST_KEY: manifest}


@pytest.mark.model
@pytest.mark.assertion("PUBLISH-1")
@pytest.mark.usefixtures("links")
def test_a_manifest_the_store_took_but_no_head_confirmed_is_never_reported_kept_back(
    store, folder, manifest, tmp_path, capfd
):
    """When the store takes the manifest's PUT and answers its confirming HEAD with a size the publisher cannot read,
    `put` exits 1 with the store holding the manifest, its last line names the manifest, and no line says the manifest
    did not go up. A report that read any failed file as the manifest kept back would say so, and the operator would
    look for a file to mend while the manifest is in place."""
    (tmp_path / "manifest.json").write_bytes(manifest)
    store.head_headers[MANIFEST_KEY] = {"Content-Length": "invalid"}

    status = run_put(CHECKPOINT, folder, tmp_path / "manifest.json", tmp_path / "links.json", workers=2)

    printed = capfd.readouterr().out
    assert (status, store.objects.get(MANIFEST_KEY), "did not go up" in printed) == (1, manifest, False)
    assert MANIFEST_KEY in printed.splitlines()[-1]


def broken(fault: str, store, folder: Path) -> None:
    """The second shard's fault: the store answers its PUT 503, answers it 200 and keeps nothing, the folder's copy has
    a byte other than the pin's, or the store already holds other bytes under its key."""
    key = key_of(SECOND)
    if fault == "store-refuses-the-put":
        store.fail[("PUT", key)] = [503]
    elif fault == "store-loses-the-put":
        store.lose.add(key)
    elif fault == "bytes-differ-from-the-pin":
        (folder / SECOND).write_bytes(CHANGED)
    else:
        store.objects[key] = CHANGED
        store.checksums[key] = base64.b64encode(hashlib.sha256(CHANGED).digest()).decode()


@pytest.mark.model
@pytest.mark.assertion("PUBLISH-2")
@pytest.mark.parametrize(
    ("fault", "stored"),
    [
        pytest.param("store-refuses-the-put", None, id="store-refuses-the-put"),
        pytest.param("store-loses-the-put", None, id="store-loses-the-put"),
        pytest.param("bytes-differ-from-the-pin", None, id="bytes-differ-from-the-pin"),
        pytest.param("other-bytes-under-its-key", CHANGED, id="other-bytes-under-its-key"),
    ],
)
def test_a_file_not_in_place_whole_keeps_the_manifest_back(store, folder, manifest, links, fault, stored):
    """When the store answers the second shard's PUT 503, answers it 200 and keeps nothing, refuses it because the
    folder's copy has a byte other than the pin's, or already holds other bytes under its key, the shard is named
    failed, the store holds nothing new under its key (and the other bytes stay, never written over), the other files
    land, and the manifest never goes up. A publisher that trusted the PUT's answer, or uploaded the folder's bytes
    whatever their digest, would publish a manifest naming a file that is missing or not the pinned bytes."""
    broken(fault, store, folder)

    outcomes = publish(CHECKPOINT, folder, manifest, links, workers=2)

    states = {outcome.name: outcome.state for outcome in outcomes}
    assert states == {INDEX: State.UPLOADED, FIRST: State.UPLOADED, SECOND: State.FAILED}
    assert (store.objects.get(key_of(SECOND)), MANIFEST_KEY in store.objects) == (stored, False)


@pytest.mark.model
@pytest.mark.assertion("PUBLISH-3")
def test_a_second_publish_of_the_same_folder_uploads_nothing(store, folder, manifest, links):
    """A second publish of the same folder into the store the first one filled sends no PUT, finds every file and the
    manifest in place by their HEADs, and leaves the store as it was. A publisher that put again what was there would
    spend another 167 GB of a box's uplink on V4 Flash, and one that wrote over a manifest would break every box pinned
    to the old one if the bytes ever differed."""
    publish(CHECKPOINT, folder, manifest, links, workers=2)
    before, objects = len(store.requests), dict(store.objects)

    outcomes = publish(CHECKPOINT, folder, manifest, links, workers=2)

    assert [request for request in store.requests[before:] if request[0] == "PUT"] == []
    assert [outcome.state for outcome in outcomes] == [State.KEPT] * 4
    assert store.objects == objects


@pytest.mark.model
@pytest.mark.assertion("PUBLISH-6")
def test_two_publishers_of_one_revision_never_replace_each_others_manifest(store, folder, write_key, tmp_path):
    """Two publishers of the test checkpoint, one holding links for its manifest at 1,024-byte chunks and one for its
    manifest at 512, publish at once, and the store holds both manifest PUTs until both have come, so each found no
    manifest by its HEAD before either PUT: the store stores one manifest and answers the other PUT 412, the publisher
    whose manifest it holds reports it uploaded, and the other reports it failed, finding another SHA-256 there, which
    it doesn't show, since it is the store's answer. A publisher whose PUT replaced a manifest another had confirmed
    would leave every box pinned to that one refusing the store's copy while both publishers reported success."""
    manifests = [
        encode_manifest(manifest_for(CHECKPOINT, folder, licence="mit", chunk_bytes=size)) for size in (1024, 512)
    ]
    held = [signed(store, write_key, manifest, tmp_path / f"links-{at}.json") for at, manifest in enumerate(manifests)]
    store.held[("PUT", MANIFEST_KEY)] = threading.Barrier(2, timeout=10)

    with ThreadPoolExecutor(max_workers=2) as pool:
        runs = list(
            pool.map(lambda manifest, links: publish(CHECKPOINT, folder, manifest, links, workers=2), manifests, held)
        )

    puts = sorted(status for method, key, status in store.requests if (method, key) == ("PUT", MANIFEST_KEY))
    stored = store.objects[MANIFEST_KEY]
    ends = {(outcomes[-1].state, manifest == stored) for outcomes, manifest in zip(runs, manifests, strict=True)}
    lost = [outcomes[-1].detail for outcomes in runs if outcomes[-1].state is State.FAILED]
    assert puts == [200, 412]
    assert ends == {(State.UPLOADED, True), (State.FAILED, False)}
    assert [hashlib.sha256(stored).hexdigest() in detail for detail in lost] == [False]


def environment(store, credential: Credential) -> dict[str, str]:
    """The environment `sign` reads: the stand-in's place under PREFIX and `credential` as the write key."""
    return {
        "WEIGHTS_STORE_ENDPOINT": store.url,
        "WEIGHTS_STORE_BUCKET": store.bucket,
        "WEIGHTS_STORE_PREFIX": PREFIX,
        "WEIGHTS_STORE_WRITE_KEY_ID": credential.key_id,
        "WEIGHTS_STORE_WRITE_SECRET": credential.secret,
    }


@pytest.mark.model
@pytest.mark.assertion("PUBLISH-4")
def test_no_link_or_key_reaches_a_log_line_an_error_or_the_output(
    store, folder, manifest, write_key, tmp_path, caplog, capfd
):
    """Signing the links from the environment and a publish in which the store answers one shard's PUT 503, loses the
    other's, and answers the index's confirming HEAD with that HEAD link's own signature as the object's SHA-256, in
    base64 as the checksum header carries one, with every logger at DEBUG, print and log nothing that holds a link's
    signature, the write key's id or its secret: not the lines of either command, not the failures they name, not a
    log record. A link in a log line is a bearer capability anyone who reads the box's log can use until it expires,
    and a publisher that printed the SHA-256 a store answered would print a signature the store sent back as one."""
    caplog.set_level(logging.DEBUG)
    (tmp_path / "manifest.json").write_bytes(manifest)
    signed = run_sign(
        CHECKPOINT,
        tmp_path / "manifest.json",
        tmp_path / "links.json",
        environ=environment(store, write_key),
        expires_s=LIFE_S,
    )
    held = json.loads((tmp_path / "links.json").read_bytes())["links"]
    signatures = [link["url"].rpartition("X-Amz-Signature=")[2] for link in held]
    head = next(link for link in held if (link["method"], link["key"]) == ("HEAD", key_of(INDEX)))
    reflected = base64.b64encode(bytes.fromhex(head["url"].rpartition("X-Amz-Signature=")[2])).decode()
    store.head_headers[key_of(INDEX)] = {"x-amz-checksum-sha256": reflected}
    store.fail[("PUT", key_of(FIRST))] = [503]
    store.lose.add(key_of(SECOND))

    published = run_put(CHECKPOINT, folder, tmp_path / "manifest.json", tmp_path / "links.json", workers=2)

    printed = capfd.readouterr()
    shown = printed.out + printed.err + caplog.text
    assert (signed, published) == (0, 1)
    assert [secret for secret in (*signatures, write_key.key_id, write_key.secret) if secret in shown] == []
    assert "X-Amz-" not in shown


def hid(head: dict[str, Any], change: str) -> None:
    """The HEAD link of a links document with its own signed URL hidden where the file refuses it: after ENABLED and
    a CR LF in the value of the checksum-mode header it signs, or percent-encoded as its bracketed host."""
    url = head["url"]
    if change == "url-after-a-crlf-in-a-signed-header":
        head["headers"] = {"x-amz-checksum-mode": f"ENABLED\r\n{url}"}
    else:
        head["url"] = f"https://[{quote(url, safe='')}]/"


@pytest.fixture
def document(store, write_key, manifest, tmp_path) -> dict[str, Any]:
    """The publisher's links for the test checkpoint as `sign` writes them from the environment, read back as a JSON
    document, with the manifest beside them in `tmp_path`."""
    (tmp_path / "manifest.json").write_bytes(manifest)
    environ = environment(store, write_key)
    run_sign(CHECKPOINT, tmp_path / "manifest.json", tmp_path / "signed.json", environ=environ, expires_s=LIFE_S)
    return json.loads((tmp_path / "signed.json").read_bytes())


@pytest.mark.model
@pytest.mark.assertion("PUBLISH-4")
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(
            ("url-after-a-crlf-in-a-signed-header", "links_file_invalid"), id="url-after-a-crlf-in-a-signed-header"
        ),
        pytest.param(("url-quoted-as-a-bracketed-host", "links_link_mismatch"), id="url-quoted-as-a-bracketed-host"),
    ],
)
def test_a_link_hidden_in_a_links_file_is_refused_before_any_request_and_never_shown(
    store, folder, document, tmp_path, caplog, capfd, case
):
    """A publish whose links file carries a HEAD link's own signed URL after ENABLED and a CR LF in the value of the
    checksum-mode header that link signs, or percent-encoded as that link's bracketed host, is refused with exit 2
    before any request, naming the fault, and with every logger at DEBUG neither the URL's signature nor the key's id
    is printed or logged. http.client refuses such a header, and the URL parser such a host, with an error that
    quotes it, so a publisher that sent the one or parsed the other would end in a traceback holding a bearer
    capability."""
    change, fault = case
    caplog.set_level(logging.DEBUG)
    head = next(link for link in document["links"] if link["method"] == "HEAD")
    signature = head["url"].rpartition("X-Amz-Signature=")[2]
    key_id = head["url"].partition("X-Amz-Credential=")[2].partition("%2F")[0]
    hid(head, change)
    (tmp_path / "links.json").write_text(json.dumps(document), encoding="utf-8")
    (tmp_path / "links.json").chmod(0o600)
    capfd.readouterr()

    status = run_put(CHECKPOINT, folder, tmp_path / "manifest.json", tmp_path / "links.json", workers=2)

    printed = capfd.readouterr()
    shown = printed.out + printed.err + caplog.text
    assert (status, store.requests) == (2, [])
    assert [secret for secret in (signature, key_id) if secret in shown] == []
    assert fault in printed.out


@pytest.mark.unit
@pytest.mark.assertion("PUBLISH-4")
def test_a_link_whose_port_is_its_signature_fails_without_showing_it():
    """A HEAD through a link, made in code, whose URL's port is its own signature fails as a TransferError naming the
    error's class, and the signature is in neither its message, its repr, its traceback nor the error it was raised
    from. http.client refuses a port that is not a number with an error that quotes it, and a client that let that
    error out, or kept it as the context of its own, would put the signature in a traceback."""
    signature = "0f" * 32
    url = f"http://127.0.0.1:{signature}/test-bucket/weights/blob?X-Amz-Signature={signature}"
    link = Link(method="HEAD", key="blobs/sha256/" + "0" * 64, query={}, url=url, headers={}, expires_at=0)

    with pytest.raises(TransferError, match="InvalidURL") as raised:
        Client().head(link)

    error = raised.value
    shown = "".join([str(error), repr(error), *traceback.format_exception(error), repr(error.__context__)])
    assert signature not in shown


@pytest.mark.model
@pytest.mark.assertion("PUBLISH-4")
def test_a_put_whose_answer_quotes_its_link_fails_without_showing_it(store, write_key):
    """A PUT of the first shard through its signed link, answered 200 with a chunked body whose chunk-size line is the
    link's own signature parameter, fails as a TransferError naming IncompleteRead, and the signature is in neither its
    message, its repr, its traceback nor the error it was raised in. http.client's error for that line quotes its first
    200 characters, and a client that kept that error as its own error's context would print the signature in any
    traceback of it."""
    place = Store(endpoint=store.url, bucket=store.bucket, prefix=PREFIX)
    key, data = key_of(FIRST), FILES[FIRST]
    wanted = [Wanted(method=Method.PUT, key=key, headers=checksum_headers(hashlib.sha256(data).hexdigest()))]
    link = sign_links(place, write_key, wanted, now=datetime.now(UTC), expires_s=LIFE_S).links[0]
    signature = parse_qs(urlsplit(link.url).query)["X-Amz-Signature"][0]
    head = b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n"
    store.canned[("PUT", key)] = head + f"X-Amz-Signature={signature}\r\n".encode()

    with pytest.raises(TransferError, match="IncompleteRead") as raised:
        Client().put_bytes(link, data)

    error = raised.value
    shown = "".join([str(error), repr(error), *traceback.format_exception(error), repr(error.__context__)])
    assert signature not in shown


@pytest.mark.unit
@pytest.mark.assertion("PUBLISH-7")
def test_a_client_past_its_deadline_starts_no_connect_attempt():
    """A HEAD through a client whose deadline passed a second ago, though nothing has stopped it, fails as a
    TransferError naming the stop before any connect attempt; the link's port is one nothing listens on, which an
    attempt would find refused. A client that started the attempt would hand its socket a timeout under zero, a
    ValueError no caller catches, whenever a deadline passes before the timer that stops the client fires."""
    url = "http://127.0.0.1:9/test-bucket/weights/blob?X-Amz-Signature=0"
    link = Link(method="HEAD", key="blobs/sha256/" + "0" * 64, query={}, url=url, headers={}, expires_at=0)

    with pytest.raises(TransferError, match="the client was stopped"):
        Client(ends=time.monotonic() - 1.0).head(link)


def other_manifest(kind: str, folder: Path) -> bytes:
    """The bytes of a manifest that is not the test checkpoint's: of another revision of its repository, or built from
    a folder whose second shard has other bytes under a pin of its own."""
    if kind == "another-revision":
        other, files = (
            Checkpoint(repo=REPO, revision="f" * 40, index=CHECKPOINT.index, shards=CHECKPOINT.shards),
            FILES,
        )
    else:
        shards = (CHECKPOINT.shards[0], pinned(SECOND, CHANGED))
        other, files = (
            Checkpoint(repo=REPO, revision=REVISION, index=CHECKPOINT.index, shards=shards),
            FILES | {SECOND: CHANGED},
        )
    return encode_manifest(manifest_for(other, filled(folder, files), licence="mit", chunk_bytes=1024))


@pytest.mark.unit
@pytest.mark.assertion("PUBLISH-5")
@pytest.mark.parametrize(
    "manifest_of",
    [
        pytest.param("another-revision", id="another-revision"),
        pytest.param("a-shard-of-other-bytes", id="a-shard-of-other-bytes"),
    ],
)
def test_signing_refuses_a_manifest_that_is_not_the_pinned_checkpoints(store, write_key, tmp_path, manifest_of):
    """A manifest of another revision of the repository, and one built from a folder whose second shard has other
    bytes under a pin of its own, are refused with exit 2 and no links file is made. Links signed for such a manifest
    would publish a manifest every box pinned to the checkpoint refuses, or one naming bytes no pin vouches for."""
    (tmp_path / "manifest.json").write_bytes(other_manifest(manifest_of, tmp_path / "other"))

    status = run_sign(
        CHECKPOINT,
        tmp_path / "manifest.json",
        tmp_path / "links.json",
        environ=environment(store, write_key),
        expires_s=LIFE_S,
    )

    assert (status, (tmp_path / "links.json").exists()) == (2, False)


@pytest.fixture
def traced() -> Iterator[None]:
    """Python's allocations traced while the test runs, so it can read their peak."""
    tracemalloc.start()
    yield
    tracemalloc.stop()


@pytest.mark.model
@pytest.mark.assertion("PUBLISH-5")
def test_signing_reads_an_oversized_manifest_no_further_than_its_bound(store, write_key, tmp_path, traced):
    """A manifest file of 256 MiB, as a shard named as the manifest by mistake would be, is refused with exit 2 and no
    links file, and the refusal's peak of traced memory stays under twice the manifest's bound of 32 MiB. A signer that
    read the file whole before the bound refused it would hold a 3.6 GB shard in the operator's memory."""
    with (tmp_path / "manifest.json").open("wb") as handle:
        handle.truncate(256 * 2**20)

    status = run_sign(
        CHECKPOINT,
        tmp_path / "manifest.json",
        tmp_path / "links.json",
        environ=environment(store, write_key),
        expires_s=LIFE_S,
    )

    assert (status, (tmp_path / "links.json").exists()) == (2, False)
    assert tracemalloc.get_traced_memory()[1] < 2 * MAX_MANIFEST_BYTES


@pytest.mark.model
@pytest.mark.assertion("PUBLISH-2")
@pytest.mark.parametrize(
    "garbled",
    [
        pytest.param({"Content-Length": "invalid"}, id="size-not-a-number"),
        pytest.param({"x-amz-checksum-sha256": "a"}, id="checksum-not-a-sha256"),
        pytest.param({"Content-Length": "9" * 5000}, id="size-past-the-digit-limit"),
    ],
)
def test_a_head_answer_the_publisher_cannot_read_fails_its_object_alone(store, folder, manifest, links, garbled):
    """When the store holds the second shard but answers its HEAD with a size that is not a number or has 5,000
    digits, past the interpreter's limit for converting one, or a checksum that is not a SHA-256 in base64, the shard
    is named failed, the index and the first shard land, and the manifest never goes up. A publisher that read the
    answer unchecked would end in a ValueError that drops every file's outcome and its report."""
    key = key_of(SECOND)
    store.objects[key] = FILES[SECOND]
    store.checksums[key] = base64.b64encode(hashlib.sha256(FILES[SECOND]).digest()).decode()
    store.head_headers[key] = garbled

    outcomes = publish(CHECKPOINT, folder, manifest, links, workers=2)

    states = {outcome.name: outcome.state for outcome in outcomes}
    assert states == {INDEX: State.UPLOADED, FIRST: State.UPLOADED, SECOND: State.FAILED}
    assert MANIFEST_KEY not in store.objects


@pytest.mark.model
@pytest.mark.assertion("PUBLISH-2")
@pytest.mark.usefixtures("traced")
@pytest.mark.parametrize(
    ("size", "body_bytes", "named"),
    [
        pytest.param(b"-FFFFFFFFFFFFFFFF", 0, "IncompleteRead", id="chunk-size-past-a-c-size"),
        pytest.param(b"-1", 32 * 2**20, "LineTooLong", id="chunk-size-minus-one-then-32-mib"),
    ],
)
def test_a_put_answer_whose_body_the_client_cannot_read_fails_its_object_alone(
    store, folder, manifest, links, size, body_bytes, named
):
    """When the store keeps the second shard's bytes and answers its PUT 200 with a chunked body whose first chunk
    size is -FFFFFFFFFFFFFFFF, or -1 and then 32 MiB of body, the shard is named failed with the client's error, the
    index and the first shard land, the manifest never goes up, and the publish's peak of traced memory rises by under
    8 MiB, a quarter of that body. http.client's read takes the first size as a read size, which overflows, and -1 as
    a read to the stream's end, so a client that drained an answer with it would let the OverflowError out, dropping
    every file's outcome, or hold all 32 MiB, and as much as a store that never stops sends."""
    store.canned[("PUT", key_of(SECOND))] = CHUNKED + size + b"\r\n" + b"z" * body_bytes
    tracemalloc.reset_peak()
    held = tracemalloc.get_traced_memory()[0]

    outcomes = publish(CHECKPOINT, folder, manifest, links, workers=2)

    risen = tracemalloc.get_traced_memory()[1] - held
    states = {outcome.name: (outcome.state, named in outcome.detail) for outcome in outcomes}
    assert states == {INDEX: (State.UPLOADED, False), FIRST: (State.UPLOADED, False), SECOND: (State.FAILED, True)}
    assert (MANIFEST_KEY in store.objects, risen < 8 * 2**20) == (False, True)


def publish_threads() -> list[str]:
    """The names of the publish's upload threads still running in this process."""
    return [thread.name for thread in threading.enumerate() if thread.name.startswith("publish")]


# why: the two ways the stand-in keeps a PUT alive: interim 100 Continue lines and never a final answer, or a final
# 200 that closes the connection, which hands its socket from the connection to the answer, and a trickled body
STALLS = [
    pytest.param("stalled", id="interim-answers"),
    pytest.param("trickled", id="trickled-body-after-a-closing-answer"),
]


@pytest.mark.model
@pytest.mark.assertion("PUBLISH-7")
@pytest.mark.parametrize("stall", STALLS)
def test_a_publish_ends_by_its_deadline_though_the_store_never_answers(store, folder, manifest, links, stall):
    """When the store keeps the second shard's PUT alive, with interim 100 Continue lines and never a final answer or
    with a final answer that closes the connection and a body it trickles, a publish whose deadline is a second away
    returns within END_S, the shard named failed, the other files landed and the manifest never sent, and no upload
    thread is left running. A publish bounded only by its socket's inactivity timeout would wait for ever, since every
    line or byte restarts that timeout, and one that stopped only the connections' sockets would miss the socket
    http.client hands to an answer that closes its connection."""
    getattr(store, stall).add(key_of(SECOND))
    started = time.monotonic()

    outcomes = publish(CHECKPOINT, folder, manifest, links, workers=2, ends=started + 1.0)

    states = {outcome.name: outcome.state for outcome in outcomes}
    assert time.monotonic() - started < END_S
    assert states == {INDEX: State.UPLOADED, FIRST: State.UPLOADED, SECOND: State.FAILED}
    assert (store.stalling, MANIFEST_KEY in store.objects, publish_threads()) == ([key_of(SECOND)], False, [])


# why: a publisher in a process of its own, as an operator's `put` runs, so a test can interrupt it, or kill it when it
# waits for ever; it prints each file's state and detail by name once the publish returns
PUBLISHER = """
import json
import sys
from pathlib import Path

from pluralis.engine.plugins.checkpoint import Checkpoint, PinnedFile
from pluralis.testing.links import read_links
from pluralis.testing.publish import publish

spec = json.loads(sys.argv[1])
pins = [PinnedFile(name=name, size_bytes=size, sha256=sha256) for name, size, sha256 in spec["files"]]
checkpoint = Checkpoint(repo=spec["repo"], revision=spec["revision"], index=pins[0], shards=tuple(pins[1:]))
manifest = Path(spec["manifest"]).read_bytes()
outcomes = publish(checkpoint, Path(spec["folder"]), manifest, read_links(Path(spec["links"])), workers=2)
print(json.dumps({outcome.name: [outcome.state.value, outcome.detail] for outcome in outcomes}), flush=True)
"""


def until(condition: Callable[[], bool]) -> bool:
    """Whether `condition` holds within REACH_S, looked at every POLL_S."""
    ends = time.monotonic() + REACH_S
    while not condition():
        if time.monotonic() > ends:
            return False
        time.sleep(POLL_S)
    return True


def ended(process: subprocess.Popen[bytes]) -> bool:
    """Whether `process` ends within END_S."""
    try:
        process.wait(timeout=END_S)
    except subprocess.TimeoutExpired:
        return False
    return True


def publisher(folder: Path, manifest: bytes, tmp_path: Path) -> subprocess.Popen[bytes]:
    """A publisher process for the test checkpoint from `folder` with `manifest`, written beside the links file in
    `tmp_path`, through those links, its outcomes on its standard output."""
    (tmp_path / "manifest.json").write_bytes(manifest)
    spec = {
        "repo": REPO,
        "revision": REVISION,
        "files": [[file.name, file.size_bytes, file.sha256] for file in (CHECKPOINT.index, *CHECKPOINT.shards)],
        "folder": str(folder),
        "manifest": str(tmp_path / "manifest.json"),
        "links": str(tmp_path / "links.json"),
    }
    return subprocess.Popen(
        (sys.executable, "-c", PUBLISHER, json.dumps(spec)), stdout=subprocess.PIPE, stderr=subprocess.DEVNULL
    )


@pytest.mark.model
@pytest.mark.assertion("PUBLISH-7")
@pytest.mark.parametrize("stall", STALLS)
def test_an_interrupted_publish_ends_at_once(store, folder, manifest, links, tmp_path, stall):
    """A publisher process interrupted while the store keeps the second shard's PUT alive, with interim 100 Continue
    lines or with a closing answer and a trickled body, ends within END_S. A publisher that waited for its running
    uploads before it stopped them would outlive the interrupt for as long as the store kept answering, holding the
    box's uplink and its links."""
    getattr(store, stall).add(key_of(SECOND))
    process = publisher(folder, manifest, tmp_path)
    try:
        stalled = until(lambda: store.stalling != [])
        process.send_signal(signal.SIGINT)
        stopped = ended(process)
    finally:
        process.kill()
        process.communicate()

    assert (stalled, stopped) == (True, True)


@pytest.mark.model
@pytest.mark.assertion("PUBLISH-7")
def test_a_publisher_refuses_a_shard_that_is_a_fifo_and_ends(store, folder, manifest, links, tmp_path):
    """A publisher process whose folder holds a FIFO with no writer in place of the second shard ends within END_S of
    its first request, naming the shard failed as no regular file, with the index and the first shard stored and
    neither the second shard nor the manifest. A publisher that opened the shard as a file would wait in its upload
    thread for a writer that never comes, where neither its deadline nor an interrupt reaches it."""
    (folder / SECOND).unlink()
    os.mkfifo(folder / SECOND, 0o600)
    process = publisher(folder, manifest, tmp_path)
    try:
        asked = until(lambda: store.requests != [])
        stopped = ended(process)
    finally:
        process.kill()
        printed, _ = process.communicate()

    assert (asked, stopped) == (True, True)
    state, detail = json.loads(printed)[SECOND]
    assert (state, "not a regular file" in detail) == (State.FAILED.value, True)
    assert set(store.objects) == {key_of(INDEX), key_of(FIRST)}


@pytest.mark.unit
@pytest.mark.assertion("PUBLISH-5")
def test_signing_with_an_endpoint_host_that_is_no_address_refuses_by_name(store, manifest, write_key, tmp_path, capfd):
    """`sign` with WEIGHTS_STORE_ENDPOINT holding the write key's id as a bracketed host, which is no IPv6 address,
    exits 2 naming the variable, makes no links file, and neither prints nor raises the key's id. The signer parses
    the endpoint as a URL, whose parser refuses such a host with a message that quotes it."""
    (tmp_path / "manifest.json").write_bytes(manifest)
    environ = environment(store, write_key) | {"WEIGHTS_STORE_ENDPOINT": f"https://[{write_key.key_id}]"}

    status = run_sign(
        CHECKPOINT, tmp_path / "manifest.json", tmp_path / "links.json", environ=environ, expires_s=LIFE_S
    )

    printed = capfd.readouterr()
    assert (status, (tmp_path / "links.json").exists()) == (2, False)
    assert ("WEIGHTS_STORE_ENDPOINT" in printed.out, write_key.key_id in printed.out + printed.err) == (True, False)


@pytest.mark.model
@pytest.mark.assertion("PUBLISH-7")
def test_a_links_file_whose_expiry_is_not_its_signatures_is_refused_before_any_request(
    store, folder, document, tmp_path, capfd
):
    """A publish whose links file sets every link's expiry to 2^53 - 1, which no signature carries, is refused with
    exit 2 before any request, and no thread raises. A publisher that took that expiry would set a deadline its
    timer's thread cannot wait for, so the thread would raise and the publish would run with no deadline."""
    for link in document["links"]:
        link["expires_at"] = SAFE_INTEGER_MAX
    (tmp_path / "links.json").write_text(json.dumps(document), encoding="utf-8")
    (tmp_path / "links.json").chmod(0o600)
    capfd.readouterr()

    status = run_put(CHECKPOINT, folder, tmp_path / "manifest.json", tmp_path / "links.json", workers=2)

    printed = capfd.readouterr()
    assert (status, store.requests) == (2, [])
    assert ("links_link_mismatch" in printed.out, "Exception in thread" in printed.err) == (True, False)


@pytest.mark.unit
@pytest.mark.assertion("PUBLISH-5")
@pytest.mark.parametrize(
    "index",
    [pytest.param(None, id="index-missing"), pytest.param(b"{}\n", id="index-of-other-bytes")],
)
def test_the_manifest_command_refuses_a_folder_without_its_pinned_index(tmp_path, capfd, index):
    """`manifest` for V4 Flash 0731 over a folder without its pinned index, or with an index of other bytes, exits 2
    naming the index and makes no manifest file. A command that let the checkpoint's refusal out would end in a
    traceback with exit 1, which the operator's script would read as a failed publish rather than a refused one."""
    folder = tmp_path / "checkpoint"
    folder.mkdir()
    if index is not None:
        (folder / FLASH_0731.index.name).write_bytes(index)

    status = publish_command(["manifest", FLASH_0731_ID, str(folder), str(tmp_path / "manifest.json")])

    assert (status, (tmp_path / "manifest.json").exists()) == (2, False)
    assert FLASH_0731.index.name in capfd.readouterr().out


# why: the manifest command, making the file its second argument names, in a process whose files may grow to the bytes
# its third names from its first open in that file's folder until the command returns, past the index's private copy
# and before coverage's own data, so the disk refuses the manifest part way; SIGXFSZ ignored, the write fails EFBIG
LIMITED_MANIFEST = """
import json
import resource
import signal
import sys
from pathlib import Path

from pluralis.engine.plugins.checkpoint import Checkpoint, PinnedFile
from pluralis.testing.publish import run_manifest

spec = json.loads(sys.argv[1])
pins = [PinnedFile(name=name, size_bytes=size, sha256=sha256) for name, size, sha256 in spec["files"]]
checkpoint = Checkpoint(repo=spec["repo"], revision=spec["revision"], index=pins[0], shards=tuple(pins[1:]))
out, limit = Path(sys.argv[2]), [int(sys.argv[3])]
def limited_in_outs_folder(event, arguments):
    if event == "open" and limit and Path(str(arguments[0])).parent == out.parent:
        resource.setrlimit(resource.RLIMIT_FSIZE, (limit.pop(), resource.getrlimit(resource.RLIMIT_FSIZE)[1]))
signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
sys.addaudithook(limited_in_outs_folder)
status = run_manifest(checkpoint, Path(spec["folder"]), out)
resource.setrlimit(resource.RLIMIT_FSIZE, resource.getrlimit(resource.RLIMIT_FSIZE)[1:] * 2)
sys.exit(status)
"""
# units: bytes the limited manifest command's files may grow to, far under the test checkpoint's manifest; and the
# seconds its process may take to end, its imports included, far past what a manifest of a few kilobytes needs
FILE_LIMIT_BYTES = 64
LIMITED_S = 30.0


@pytest.mark.model
@pytest.mark.assertion("PUBLISH-5")
def test_a_disk_that_refuses_the_manifest_part_way_leaves_no_file_a_rerun_refuses(folder, tmp_path):
    """`manifest` in a process whose files may grow to 64 bytes from its first open in OUT's folder on, so the disk
    refuses the manifest's bytes part way, exits 2 with no traceback and leaves nothing in OUT's folder, and the
    command run again with room makes OUT with the manifest's bytes whole. A command that wrote OUT in place would
    leave 64 bytes under OUT, which its next run would refuse to replace, so the box could not make its manifest."""
    checkpoint = replace(CHECKPOINT, repo=FLASH_0731_ID)  # why: a repository with a licence on record
    out = tmp_path / "out" / "manifest.json"
    out.parent.mkdir()
    files = [[file.name, file.size_bytes, file.sha256] for file in (checkpoint.index, *checkpoint.shards)]
    spec = {"repo": checkpoint.repo, "revision": checkpoint.revision, "files": files, "folder": str(folder)}
    command = (sys.executable, "-c", LIMITED_MANIFEST, json.dumps(spec), str(out), str(FILE_LIMIT_BYTES))
    limited = subprocess.run(command, capture_output=True, text=True, timeout=LIMITED_S, check=False)
    left = list(out.parent.iterdir())

    status = run_manifest(checkpoint, folder, out)

    assert (limited.returncode, "Traceback" in limited.stderr, left) == (2, False, [])
    assert (status, out.read_bytes()) == (0, encode_manifest(manifest_for(checkpoint, folder, licence="mit")))


@pytest.fixture
def silent() -> Iterator[tuple[str, list[bytes]]]:
    """A TCP server on localhost that accepts every connection and never answers, so a TLS handshake with it waits:
    its https endpoint, and the first byte each connection sent it, read as it was accepted."""
    server = socket.create_server(("127.0.0.1", 0))
    accepted: list[socket.socket] = []
    first: list[bytes] = []

    def take() -> None:
        while True:
            try:
                connection, _ = server.accept()
            except OSError:
                return
            accepted.append(connection)
            connection.settimeout(END_S)
            try:
                first.append(connection.recv(1))
            except OSError:
                first.append(b"")

    thread = threading.Thread(target=take, daemon=True)
    thread.start()
    yield f"https://127.0.0.1:{server.getsockname()[1]}", first
    # why: on Linux a close leaves the thread blocked in accept, and a shutdown first wakes it; macOS refuses to shut
    # down a socket that is not connected, and there the close wakes it
    with contextlib.suppress(OSError):
        server.shutdown(socket.SHUT_RDWR)
    server.close()
    thread.join()
    for connection in accepted:
        connection.close()


@pytest.mark.model
@pytest.mark.assertion("PUBLISH-7")
def test_a_publish_ends_by_its_deadline_though_no_tls_handshake_ends(folder, manifest, write_key, silent, tmp_path):
    """Against an https endpoint that accepts connections and never answers, so every TLS handshake waits, a publish
    whose deadline is a second away returns within END_S with every file failed, and no upload thread left running;
    every connection sent the store only the start of a TLS handshake, never a request. A client that could stop a
    request only once its connection was made would wait out the socket's timeout in each handshake and then send
    the request it had queued."""
    endpoint, first = silent
    place = Store(endpoint=endpoint, bucket="test-bucket", prefix=PREFIX)
    write_links(
        tmp_path / "links.json",
        publish_links(CHECKPOINT, manifest, place, write_key, now=datetime.now(UTC), expires_s=LIFE_S),
    )
    links = read_links(tmp_path / "links.json")
    started = time.monotonic()

    outcomes = publish(CHECKPOINT, folder, manifest, links, workers=2, ends=started + 1.0)

    assert time.monotonic() - started < END_S
    assert ({outcome.state for outcome in outcomes}, publish_threads()) == ({State.FAILED}, [])
    assert set(first) == {b"\x16"}


@pytest.fixture
def backlogged() -> Iterator[str]:
    """A TCP listener on localhost that never accepts, its backlog filled by two connections of the test's own, so the
    system drops every later connection's SYN and a connect to it waits out its timeout: its http endpoint."""
    server = socket.create_server(("127.0.0.1", 0), backlog=1)
    # why: listen(1) holds one connection on macOS and two on Linux; a filler past it waits FILL_S and gives up, its
    # SYN dropped as every later one is
    fillers = [socket.socket() for _ in range(2)]
    for filler in fillers:
        filler.settimeout(FILL_S)
        filler.connect_ex(server.getsockname())
    yield f"http://127.0.0.1:{server.getsockname()[1]}"
    for filler in fillers:
        filler.close()
    server.close()


@pytest.mark.model
@pytest.mark.assertion("PUBLISH-7")
def test_a_publish_ends_by_its_deadline_though_no_connection_is_made(
    folder, manifest, write_key, backlogged, tmp_path
):
    """Against an endpoint whose listener's backlog is full, so the system drops every SYN and a connect attempt waits
    out its timeout, a publish whose deadline is a second away returns within END_S with every file failed, a connect
    attempt's timeout among the failures, and no upload thread left running. A client that gave each attempt its whole
    timeout, TIMEOUT_S of 60 s, would hold the publish past its deadline for as long as the system retries the SYN, up
    to that timeout (about 8 s on macOS, the whole 60 s on Linux), since a stop reaches no socket still connecting."""
    place = Store(endpoint=backlogged, bucket="test-bucket", prefix=PREFIX)
    write_links(
        tmp_path / "links.json",
        publish_links(CHECKPOINT, manifest, place, write_key, now=datetime.now(UTC), expires_s=LIFE_S),
    )
    links = read_links(tmp_path / "links.json")
    started = time.monotonic()

    outcomes = publish(CHECKPOINT, folder, manifest, links, workers=2, ends=started + 1.0)

    assert time.monotonic() - started < END_S
    assert ({outcome.state for outcome in outcomes}, publish_threads()) == ({State.FAILED}, [])
    assert any("TimeoutError" in outcome.detail for outcome in outcomes)


def manifest_with_a_link(manifest: bytes) -> tuple[bytes, str, str]:
    """`manifest` with a signed link's URL, in the shape the signer makes, as its schema, and that URL's key id and
    signature."""
    key_id, signature = secrets.token_hex(16), secrets.token_hex(32)
    url = (
        f"https://store.example.net/test-bucket/weights/{REPO}/{REVISION}/manifest.json?X-Amz-Algorithm="
        f"AWS4-HMAC-SHA256&X-Amz-Credential={key_id}%2F20261101%2Fauto%2Fs3%2Faws4_request&X-Amz-Date=20261101T000000Z"
        f"&X-Amz-Expires=3600&X-Amz-SignedHeaders=host&X-Amz-Signature={signature}"
    )
    document = json.loads(manifest) | {"schema": url}
    return json.dumps(document, sort_keys=True, separators=(",", ":")).encode(), key_id, signature


@pytest.mark.model
@pytest.mark.assertion("PUBLISH-4")
@pytest.mark.parametrize("command", ["sign", "put"])
def test_a_manifest_holding_a_link_is_refused_by_both_commands_without_showing_it(
    store, folder, manifest, document, tmp_path, capfd, command
):
    """`sign` and `put` over a manifest whose schema is a signed link's URL each exit 2 naming the manifest invalid,
    send nothing, and print neither the URL's signature nor its key id. The decoder quotes the schema's value, so a
    command that printed its refusal as the decoder words it would show a bearer capability to the operator."""
    data, key_id, signature = manifest_with_a_link(manifest)
    (tmp_path / "planted.json").write_bytes(data)
    (tmp_path / "links.json").write_text(json.dumps(document), encoding="utf-8")
    (tmp_path / "links.json").chmod(0o600)
    environ = environment(store, Credential(key_id=secrets.token_hex(16), secret=secrets.token_hex(32)))
    capfd.readouterr()

    if command == "sign":
        status = run_sign(
            CHECKPOINT, tmp_path / "planted.json", tmp_path / "out.json", environ=environ, expires_s=LIFE_S
        )
    else:
        status = run_put(CHECKPOINT, folder, tmp_path / "planted.json", tmp_path / "links.json", workers=2)

    printed = capfd.readouterr()
    shown = printed.out + printed.err
    assert (status, store.requests, "manifest_invalid" in printed.out) == (2, [], True)
    assert [secret for secret in (signature, key_id) if secret in shown] == []


@pytest.mark.unit
@pytest.mark.assertion("PUBLISH-5")
def test_signing_refuses_a_manifest_path_that_is_a_fifo_without_waiting(store, write_key, tmp_path):
    """`sign` handed a FIFO with no writer as its manifest exits 2 at once and makes no links file. A signer that
    opened it as a file would wait for a writer that never comes."""
    os.mkfifo(tmp_path / "manifest.json", 0o600)

    status = run_sign(
        CHECKPOINT,
        tmp_path / "manifest.json",
        tmp_path / "links.json",
        environ=environment(store, write_key),
        expires_s=LIFE_S,
    )

    assert (status, (tmp_path / "links.json").exists()) == (2, False)
