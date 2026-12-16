"""The stage fetch's faults against a stand-in store and Hub on localhost (STAGEFETCH-2 to STAGEFETCH-6), on a
checkpoint that holds the quantised tiny model's tensor names in V4 Flash's layout over seeded bytes: the fetch picks
and checks files by the pinned index and pins and never parses a shard, so only STAGEFETCH-1, which also loads the
stage (`test_v4_checkpoint.py`), needs real safetensors. The last stage's tokenizer (STAGEFETCH-9) is a file of seeded
bytes the checkpoint pins and the store's manifest leaves out, as the store's published manifests do. The command's
choice of model (STAGEFETCH-8) runs against a stand-in that holds nothing, and its default store (STAGEFETCH-11)
against one over HTTPS, which the command's name lookup puts at the public store's host. No test reaches the real
store or Hub.
"""

import fcntl
import hashlib
import json
import os
import re
import ssl
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager
from dataclasses import replace
from pathlib import Path
from typing import Final

import pytest

from pluralis.engine.fetch import NAME_LOCK_PAST_DEADLINE, FolderHeldError, default_deadline_s
from pluralis.engine.plugins.checkpoint import Checkpoint, PinnedFile
from pluralis.engine.plugins.deepseek_v4.checkpoint_weights import stored_tensors
from pluralis.engine.plugins.deepseek_v4.checkpoints import INDEX_NAME
from pluralis.engine.plugins.deepseek_v4.config import FLASH_0731_ID, PRO_0813_ID, TINY_QUANTISED
from pluralis.engine.plugins.deepseek_v4.weights import weight_specs
from pluralis.engine.plugins.qwen3_5.config import QWEN38_27B_ID
from pluralis.engine.plugins.registry import CHECKPOINTS
from pluralis.telemetry.sink import EVENTS_FILE
from pluralis.testing.weights_manifest import manifest_key
from pluralis.testing.weights_stand_in import RANGE_BYTES, Sources, StandInServer, fetched, served, serving

# why: a head file of several ranges, the one each fault lands on
FAULTED = "model-layers-0.safetensors"
HEAD = range(4)
# why: the last stage of the tiny model's 8 layers, the one that holds the coordinator and reads the tokenizer
TAIL = range(4, TINY_QUANTISED.n_layers)
# why: the id the V4 plugin holds the quantised tiny model under, whose stages the fetch takes
MODEL_ID: Final = "deepseek-v4-tiny-quantised"
TOKENIZER = "tokenizer.json"
# units: seconds a test's fetch may take, far more than the checkpoint's bytes need, and the short one of the
# deadline cases, with the slack a fetch may take past it to stop
DEADLINE_S, SHORT_S, STOP_S = 20.0, 2.0, 3.0
# why: the command's name in argparse's usage error, the start of a refusal's last line on stderr
REFUSED: Final = "python -m pluralis.engine.fetch: error: "
# why: the host of the public weights store, the bucket every pinned checkpoint is published to, written by hand so the
# command's default is checked against the bucket and not against the constant it is read from
PUBLIC_HOST: Final = "pub-9418b4c70d364ceb9ce154a62f296ade.r2.dev"
# why: the command's process imports this from PYTHONPATH; it sends STAND_IN_HOST at port 443 to STAND_IN_PORT on
# 127.0.0.1, leaves 127.0.0.1 as it is and resolves no other name, so the process reaches no real host whatever its
# default store
RESOLVER = """import os
import socket

_getaddrinfo = socket.getaddrinfo


def getaddrinfo(host, port, *rest, **named):
    if (host, port) == (os.environ["STAND_IN_HOST"], 443):
        host, port = "127.0.0.1", int(os.environ["STAND_IN_PORT"])
    elif host != "127.0.0.1":
        raise socket.gaierror(socket.EAI_NONAME, f"{host} port {port} is not an address this test resolves")
    return _getaddrinfo(host, port, *rest, **named)


socket.getaddrinfo = getaddrinfo
"""
# why: openssl's configuration of the stand-in's certificate, self-signed and naming PUBLIC_HOST alone, so a client's
# TLS check passes only for that name
CERTIFICATE = f"""[req]
prompt = no
distinguished_name = subject
x509_extensions = extensions
[subject]
CN = {PUBLIC_HOST}
[extensions]
subjectAltName = DNS:{PUBLIC_HOST}
"""


def file_of(name: str) -> str:
    """The file V4 Flash's layout puts a tensor in: the embedding's, its layer's or DSpark block's, or the head's."""
    if name == "embed.weight":
        return "model-embed.safetensors"
    found = re.match(r"(layers|mtp)\.(\d+)\.", name)
    return "model-head.safetensors" if found is None else f"model-{found[1]}-{found[2]}.safetensors"


def pinned(path: Path) -> PinnedFile:
    data = path.read_bytes()
    return PinnedFile(name=path.name, size_bytes=len(data), sha256=hashlib.sha256(data).hexdigest())


@pytest.fixture(scope="module")
def written(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Checkpoint]:
    """The tiny model's stored tensor names placed by V4 Flash's layout, each file three ranges and a bit of bytes
    drawn from its name, with the index naming them, all pinned by their own bytes."""
    folder = tmp_path_factory.mktemp("checkpoint")
    specs = weight_specs(TINY_QUANTISED)
    weight_map = {name: file_of(name) for name in stored_tensors(specs, specs.keys())}
    for file in sorted(set(weight_map.values())):
        seed = hashlib.sha256(file.encode()).digest()
        (folder / file).write_bytes((seed * (3 * RANGE_BYTES // len(seed) + 4))[: 3 * RANGE_BYTES + 100])
    (folder / INDEX_NAME).write_text(json.dumps({"metadata": {}, "weight_map": weight_map}) + "\n")
    shards = tuple(pinned(folder / file) for file in sorted(set(weight_map.values())))
    checkpoint = Checkpoint(repo="test/tiny-v4", revision="0" * 40, index=pinned(folder / INDEX_NAME), shards=shards)
    return folder, checkpoint


@pytest.fixture
def sources(written: tuple[Path, Checkpoint]) -> Iterator[Sources]:
    folder, checkpoint = written
    with served(folder, checkpoint) as serving:
        yield serving


@pytest.fixture
def with_tokenizer(written: tuple[Path, Checkpoint], tmp_path: Path) -> tuple[Path, Checkpoint]:
    """The written checkpoint's files and a tokenizer of seeded bytes beside them, which the checkpoint pins; the
    store's manifest, made from the index and the shards, leaves it out."""
    folder, checkpoint = written
    copied = tmp_path / "checkpoint"
    copied.mkdir()
    for path in folder.iterdir():
        (copied / path.name).write_bytes(path.read_bytes())
    (copied / TOKENIZER).write_bytes(hashlib.sha256(TOKENIZER.encode()).digest() * 100)
    return copied, replace(checkpoint, tokenizer=pinned(copied / TOKENIZER))


def on_disk(folder: Path) -> dict[str, PinnedFile]:
    return {path.name: pinned(path) for path in folder.iterdir() if path.is_file()}


def flipped(sources: Sources, path: str) -> None:
    data = sources.server.objects[path]
    sources.server.objects[path] = bytes([data[0] ^ 0xFF]) + data[1:]


def store_missing(sources: Sources) -> None:
    sources.server.statuses[sources.store_path + FAULTED] = 404


def store_failing(sources: Sources) -> None:
    sources.server.statuses[sources.store_path + FAULTED] = 503


def endless_hub_redirect(sources: Sources) -> None:
    store_missing(sources)
    sources.server.endless.add(sources.hub_path + FAULTED)


def store_other_bytes(sources: Sources) -> None:
    flipped(sources, sources.store_path + FAULTED)


def store_truncated(sources: Sources) -> None:
    """The store's copy of the shard 50 bytes short, as a cut-off upload leaves it, so its last range comes short."""
    path = sources.store_path + FAULTED
    sources.server.objects[path] = sources.server.objects[path][:-50]


def manifest_not_pinned(sources: Sources) -> None:
    sources.server.objects[f"{sources.store_path}manifest.json"] += b" "


def both_other_bytes(sources: Sources) -> None:
    flipped(sources, sources.store_path + FAULTED)
    flipped(sources, f"/cdn/{FAULTED}")


@pytest.mark.assertion("STAGEFETCH-2")
@pytest.mark.parametrize(
    ("fault", "missed", "outcome", "ranges"),
    [
        (store_missing, [], ("engine.weights.fetched", "store_failure", "store http_404"), (0, 4)),
        (endless_hub_redirect, [], ("engine.weights.fetched", "store_failure", "store http_404"), (0, 4)),
        (store_failing, [], ("engine.weights.fetched", "store_failure", "store http_503"), (0, 4)),
        (store_other_bytes, [], ("engine.weights.fetched", "store_failure", "store digest_mismatch"), (0, 4)),
        (store_truncated, [], ("engine.weights.fetched", "store_failure", "store short_body"), (3, 1)),
        (manifest_not_pinned, [], ("engine.weights.fetched", "store_failure", "manifest not_pinned"), (0, 4)),
        (
            both_other_bytes,
            [FAULTED],
            ("engine.weights.missed", "reason", "store digest_mismatch; hub digest_mismatch"),
            (None, None),
        ),
    ],
    ids=[
        "store-404",
        "store-404-and-a-hub-redirect-whose-body-never-ends",
        "store-503-past-its-retries",
        "store-other-bytes",
        "store-truncated",
        "manifest-not-pinned",
        "neither-source-whole",
    ],
)
def test_what_the_store_fails_comes_from_the_hub_and_a_file_neither_delivers_is_never_placed(
    written: tuple[Path, Checkpoint], sources: Sources, tmp_path: Path, fault, missed, outcome, ranges
):
    """A range the store answers with an error or short, past its retries where a retry can mend it, a file whose
    SHA-256 from the store isn't its pin, and every file when the store's manifest isn't the pinned one come from the
    Hub, so the shard lands with its pinned bytes and its event names the store's first failure and the ranges each
    source gave: the short range alone from the Hub, all four otherwise. A shard neither source delivers whole is named
    as missed with each source's reason, and neither it nor its part file is left in the folder. A fetch that trusted
    the store's bytes or an unpinned manifest would place other bytes, one that took a short range as whole, or that
    sent a short range's whole shard to the Hub, would take four Hub ranges where one does, one that placed a partial
    file would leave a name the load then refuses, and one that read a redirect's whole body would wait on an endless
    one past the deadline and miss the shard."""
    _, checkpoint = written
    fault(sources)
    got, events = fetched(sources, checkpoint, MODEL_ID, HEAD, tmp_path, DEADLINE_S)
    name, field, _ = outcome
    event = next(event for event in events if (event["file_name"], event["event_name"]) == (FAULTED, name))
    placed = on_disk(tmp_path / "fetched")
    assert (got, (event["event_name"], field, event[field])) == (missed, outcome)
    assert (event.get("store_range_count"), event.get("hub_range_count")) == ranges
    assert placed.get(FAULTED) == (None if missed else checkpoint.shard(FAULTED))
    assert [file for file in placed if file.endswith(".part")] == []


@pytest.mark.assertion("STAGEFETCH-3")
def test_a_throttled_range_is_fetched_again_alone_after_the_wait_its_retry_after_asks_for(
    written: tuple[Path, Checkpoint], sources: Sources, tmp_path: Path
):
    """A 429 with Retry-After 1 on one range of a shard ends in that range alone fetched again, from the store, at
    least a second after its first request, as the stand-in saw them, so a fetch that ignored the header or skipped
    the wait, restarted the file or left for the Hub at the first throttle shows another wait, more requests or a Hub
    range."""
    _, checkpoint = written
    path, second = sources.store_path + FAULTED, f"bytes={RANGE_BYTES}-{2 * RANGE_BYTES - 1}"
    sources.server.throttled.add((path, second))
    missed, events = fetched(sources, checkpoint, MODEL_ID, HEAD, tmp_path, DEADLINE_S)
    retries = [event for event in events if event["event_name"] == "engine.weights.retried"]
    placed = next(e for e in events if (e["event_name"], e["file_name"]) == ("engine.weights.fetched", FAULTED))
    asked = [ranged for at, ranged in sources.server.asked if at == path]
    times = [when for at, when in zip(sources.server.asked, sources.server.times, strict=True) if at == (path, second)]
    assert (missed, placed["hub_range_count"], asked.count(second), len(asked) - len(set(asked))) == ([], 0, 2, 1)
    assert times[1] - times[0] >= 1.0
    assert [(event["file_name"], event["source"], event["reason"], event["wait_ms"]) for event in retries] == [
        (FAULTED, "store", "http_429", 1000)
    ]


@pytest.mark.assertion("STAGEFETCH-4")
def test_a_fetch_into_a_folder_another_fetch_holds_is_refused_before_any_request(
    written: tuple[Path, Checkpoint], sources: Sources, tmp_path: Path
):
    """While another fetch holds the folder's lock, a fetch into it is refused by name before any request, and the
    other fetch's part file stays. A fetch that went ahead would remove a live fetch's part and race its renames."""
    _, checkpoint = written
    folder = tmp_path / "fetched"
    (folder / ".partial").mkdir(parents=True)
    (folder / ".model-embed.safetensors.0a1b2c3d.part").write_bytes(b"a live fetch's part")
    with (folder / ".partial" / "fetch.lock").open("w") as held:
        fcntl.flock(held, fcntl.LOCK_EX)
        with pytest.raises(FolderHeldError, match=r"^another fetch holds "):
            fetched(sources, checkpoint, MODEL_ID, HEAD, tmp_path, DEADLINE_S)
    assert (sources.server.asked, sorted(path.name for path in folder.iterdir())) == (
        [],
        [".model-embed.safetensors.0a1b2c3d.part", ".partial"],
    )


@contextmanager
def range_drips_on_a_closing_connection(sources: Sources, _: Path) -> Iterator[None]:
    store_missing(sources)
    sources.server.dripping.add((f"/cdn/{FAULTED}", f"bytes=0-{RANGE_BYTES - 1}"))
    yield


@contextmanager
def manifest_drips(sources: Sources, _: Path) -> Iterator[None]:
    sources.server.dripping.add((f"{sources.store_path}manifest.json", ""))
    yield


@contextmanager
def name_lock_held(_: Sources, folder: Path) -> Iterator[None]:
    (folder / ".partial").mkdir(parents=True)
    lock = folder / ".partial" / f"name-{hashlib.sha256(FAULTED.encode()).hexdigest()}.lock"
    with lock.open("w") as held:
        fcntl.flock(held, fcntl.LOCK_EX)
        yield


@pytest.mark.assertion("STAGEFETCH-5")
@pytest.mark.parametrize(
    ("fault", "missed", "reason"),
    [
        (range_drips_on_a_closing_connection, [FAULTED], "store http_404; hub past_deadline"),
        (manifest_drips, [INDEX_NAME], "hub past_deadline"),
        (name_lock_held, [FAULTED], NAME_LOCK_PAST_DEADLINE),
    ],
    ids=[
        "a-hub-range-drips-on-a-closing-connection",
        "the-store-manifest-drips",
        "another-writer-holds-its-name-lock",
    ],
)
def test_a_fetch_ends_at_its_own_deadline_whatever_it_waits_on(
    written: tuple[Path, Checkpoint],
    sources: Sources,
    tmp_path: Path,
    fault: Callable[[Sources, Path], AbstractContextManager[None]],
    missed: list[str],
    reason: str,
):
    """A Hub range that keeps sending on a connection declared closing, a store manifest that keeps sending, and a
    name lock another writer keeps: each fetch returns within STOP_S of its 2 s deadline with the file it waited on
    missed for the deadline, and that file is not in the folder. A fetch whose abort missed a closing response's
    socket, that read the manifest outside its deadline, or that waited on the lock without one would wait until the
    drip ends, 30 s on, or forever."""
    _, checkpoint = written
    with fault(sources, tmp_path / "fetched"):
        started = time.monotonic()
        got, events = fetched(sources, checkpoint, MODEL_ID, HEAD, tmp_path, SHORT_S)
        took = time.monotonic() - started
    lost = next(event for event in events if event["event_name"] == "engine.weights.missed")
    assert (got, lost["reason"], took < SHORT_S + STOP_S) == (missed, reason, True)
    assert missed[0] not in on_disk(tmp_path / "fetched")


@pytest.mark.assertion("STAGEFETCH-5")
def test_the_record_names_the_stores_failure_before_the_hub_is_asked_for_the_file(
    written: tuple[Path, Checkpoint], sources: Sources, tmp_path: Path
):
    """When the store refuses a shard, each of the shard's ranges the Hub is asked for finds the store's 404 for that
    shard already in the fetch's record, read by the stand-in as the request arrives, so a fetch killed during its
    fallback keeps the cause. A fetch that wrote the failure after the Hub's answer, or only at the file's end, would
    leave it out of what the stand-in read."""
    _, checkpoint = written
    store_missing(sources)
    record = tmp_path / "record" / EVENTS_FILE
    sources.server.before[f"/cdn/{FAULTED}"] = record.read_text
    missed, _ = fetched(sources, checkpoint, MODEL_ID, HEAD, tmp_path, DEADLINE_S)
    named = [
        any(
            (event["event_name"], event["file_name"], event.get("reason"))
            == ("engine.source.failed", FAULTED, "http_404")
            for event in map(json.loads, str(text).splitlines())
        )
        for text in sources.server.observed
    ]
    assert (missed, len(named) >= 1, all(named)) == ([], True, True)


@pytest.mark.assertion("STAGEFETCH-9")
def test_the_last_stages_fetch_brings_the_tokenizer_from_the_hub_when_the_stores_manifest_leaves_it_out(
    with_tokenizer: tuple[Path, Checkpoint], tmp_path: Path
):
    """The last stage, whose coordinator turns text into token ids, gets the checkpoint's pinned tokenizer with its
    shards, from the Hub alone, since the store's manifest doesn't list it, and its event says why the store wasn't
    asked; the head stage gets none. A fetch that left the tokenizer out would leave the endpoint without its file, and
    one that asked the store for a file its manifest doesn't list would log a failure every fetch."""
    folder, checkpoint = with_tokenizer
    with served(folder, checkpoint) as sources:
        tail_missed, events = fetched(sources, checkpoint, MODEL_ID, TAIL, tmp_path / "tail", DEADLINE_S)
        head_missed, _ = fetched(sources, checkpoint, MODEL_ID, HEAD, tmp_path / "head", DEADLINE_S)
    placed = next(e for e in events if (e["event_name"], e["file_name"]) == ("engine.weights.fetched", TOKENIZER))
    asked = [path for path, _ in sources.server.asked if path.endswith(TOKENIZER)]
    assert (tail_missed, head_missed) == ([], [])
    assert on_disk(tmp_path / "tail" / "fetched").get(TOKENIZER) == checkpoint.tokenizer
    assert TOKENIZER not in on_disk(tmp_path / "head" / "fetched")
    assert (placed["store_failure"], placed["store_range_count"], placed["hub_range_count"]) == (
        "manifest not_listed",
        0,
        1,
    )
    assert asked == [sources.hub_path + TOKENIZER, f"/cdn/{TOKENIZER}"]


@pytest.mark.assertion("STAGEFETCH-6")
def test_a_fetch_with_no_deadline_given_takes_its_files_bytes_at_the_slowest_rate_and_a_minute():
    """With no deadline named, a fetch of 5 MB and 25 MB of files may take 60 s and 30 MB at 10 MB/s, 63 s, and no
    more: the files it takes, never the whole checkpoint's."""
    files = [
        PinnedFile(name=name, size_bytes=size, sha256="0" * 64) for name, size in (("a", 5_000_000), ("b", 25_000_000))
    ]
    assert default_deadline_s(files) == pytest.approx(63.0)


@pytest.mark.assertion("STAGEFETCH-8")
@pytest.mark.parametrize(
    ("model_id", "layers", "status", "said", "asked"),
    [
        (
            "deepseek-ai/DeepSeek-V5",
            ("0", "1"),
            2,
            [f"{REFUSED}deepseek-ai/DeepSeek-V5 has no pinned checkpoint and store manifest"],
            False,
        ),
        (QWEN38_27B_ID, ("46", "65"), 2, [f"{REFUSED}layers 46 to 65 are not a stage of qwen3.8-27b's 64"], False),
        (FLASH_0731_ID, ("40", "44"), 2, [f"{REFUSED}layers 40 to 44 are not a stage of {FLASH_0731_ID}'s 43"], False),
        (QWEN38_27B_ID, ("46", "64"), 1, [], True),
        (PRO_0813_ID, ("59", "61"), 1, [], True),
    ],
    ids=[
        "an-unknown-model",
        "past-qwen3.8-27bs-64-layers",
        "past-v4-flashs-43-layers",
        "qwen3.8-27bs-last-stage",
        "v4-pro-0813s-last-stage",
    ],
)
def test_the_command_takes_a_pinned_models_stage_by_its_own_layer_count_and_refuses_the_rest_before_any_request(
    tmp_path: Path, model_id: str, layers: tuple[str, str], status: int, said: list[str], asked: bool
):
    """`python -m pluralis.engine.fetch`, pointed at a stand-in store and Hub that hold nothing, refuses a model whose
    checkpoint and store manifest the engine doesn't pin, and layers past Qwen3.8-27B's 64 or V4 Flash 0731's 43, with
    status 2 and the reason as its last line on stderr, before any request; and it takes Qwen3.8-27B's last stage, 46
    to 64, and V4 Pro 0813's, 59 to 61, asks the stand-in for each one's manifest and index, and ends with status 1 for
    the index neither holds. A command that knew only V4's pins would refuse Qwen3.8-27B's stage as unknown, one that
    bounded every model by V4's layer count would refuse it as outside the model, and one without Pro's manifest pin
    would refuse Pro's stage before any request."""
    with serving({}) as server:
        ran = subprocess.run(
            [
                *(sys.executable, "-m", "pluralis.engine.fetch", model_id, str(tmp_path / "fetched"), "--layers"),
                *layers,
                *("--store", server.url, "--hub", server.url, "--record-dir", str(tmp_path / "record")),
                *("--deadline-s", str(DEADLINE_S)),
            ],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
    assert (ran.returncode, ran.stderr.splitlines()[-1:], bool(server.asked)) == (status, said, asked)


@pytest.fixture
def public_store(tmp_path: Path) -> Iterator[tuple[StandInServer, dict[str, str]]]:
    """A stand-in holding nothing over HTTPS, with a certificate for PUBLIC_HOST made for this run, and the environment
    of a process that trusts that certificate and whose name lookup sends PUBLIC_HOST at port 443 to the stand-in and
    resolves no other name but 127.0.0.1."""
    site = tmp_path / "site"
    site.mkdir()
    (site / "sitecustomize.py").write_text(RESOLVER, encoding="utf-8")
    config, certificate, key = tmp_path / "certificate.cnf", tmp_path / "certificate.pem", tmp_path / "key.pem"
    config.write_text(CERTIFICATE, encoding="utf-8")
    subprocess.run(
        [
            *("openssl", "req", "-x509", "-config", str(config), "-days", "1", "-nodes", "-newkey", "ec"),
            *("-pkeyopt", "ec_paramgen_curve:prime256v1", "-keyout", str(key), "-out", str(certificate)),
        ],
        timeout=60,
        check=True,
    )
    tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    tls.load_cert_chain(certificate, key)
    with serving({}, tls) as store:
        lookup = {"STAND_IN_HOST": PUBLIC_HOST, "STAND_IN_PORT": str(store.server_address[1])}
        yield store, {**os.environ, "PYTHONPATH": str(site), "SSL_CERT_FILE": str(certificate), **lookup}


@pytest.mark.assertion("STAGEFETCH-11")
def test_the_command_with_no_store_named_asks_the_public_store_for_the_stages_manifest(
    public_store: tuple[StandInServer, dict[str, str]], tmp_path: Path
):
    """`python -m pluralis.engine.fetch` with no --store asks the public weights store, at PUBLIC_HOST over HTTPS, for
    Qwen3.8-27B's pinned manifest at the key the publisher writes; on the store's 404 the fetch goes on and ends with
    status 1 for the index the stand-in Hub doesn't hold, with nothing on stderr. Its process reaches the stand-in
    store only by that host's name at port 443. A command that still required --store would refuse with status 2,
    one whose --store had no default would fail on the missing value with a traceback, and one whose default was
    empty, the Hub's address or --hub's value would never ask PUBLIC_HOST."""
    store, environment = public_store
    checkpoint = CHECKPOINTS[QWEN38_27B_ID]
    with serving({}) as hub:
        ran = subprocess.run(
            [
                *(sys.executable, "-m", "pluralis.engine.fetch", QWEN38_27B_ID, str(tmp_path / "fetched")),
                *("--layers", "46", "64", "--hub", hub.url, "--record-dir", str(tmp_path / "record")),
            ],
            env=environment,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
    assert (ran.returncode, ran.stderr.splitlines()[-1:], store.asked) == (
        1,
        [],
        [(f"/{manifest_key(checkpoint.repo, checkpoint.revision)}", "")],
    )


@pytest.mark.assertion("STAGEFETCH-10")
@pytest.mark.parametrize(
    ("fault", "missed", "reason"),
    [
        (store_missing, [FAULTED], "store http_404"),
        (store_other_bytes, [FAULTED], "store digest_mismatch"),
        (manifest_not_pinned, [INDEX_NAME], "manifest not_pinned"),
    ],
    ids=["store-404", "store-other-bytes", "manifest-not-pinned"],
)
def test_a_variants_files_come_from_the_store_alone(
    written: tuple[Path, Checkpoint], tmp_path: Path, fault, missed, reason
):
    """A repackaged variant's files are in the store alone, so a file the store fails or serves with other bytes is
    missed with the store's reason, a store whose manifest isn't the pinned one misses the index at once, and the Hub
    is asked for nothing. A fetch that fell back to the Hub would ask it for files it doesn't hold, under names the
    revision may also use for other bytes, and spend the deadline on its refusals."""
    folder, checkpoint = written
    variant = replace(checkpoint, variant="per-layer")
    with served(folder, variant) as sources:
        fault(sources)
        got, events = fetched(sources, variant, MODEL_ID, HEAD, tmp_path, DEADLINE_S)
        hub_asked = [path for _, path in sources.server.asked if path.startswith((sources.hub_path, "/cdn/"))]
    reasons = [event["reason"] for event in events if event["event_name"] == "engine.weights.missed"]
    assert (got, reasons, hub_asked) == (missed, [reason], [])
