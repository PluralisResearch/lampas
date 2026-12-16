"""A stage's activation codec state through the links its operator signs (CODECSTATE-1 and CODECSTATE-2), against
the stand-in store on localhost (`conftest.py`), which refuses a GET whose Signature Version 4 signature isn't valid
for its key. The state is the tiny V4's at its three-stage test ring's cuts, 2 and 4: three files of seeded bytes
under the fit's names, each several of the fetch's ranges, pinned by their own bytes as the engine pins Pro's. Each
stage's files are written here by hand from its layers: the head encodes at layer 2, and the body decodes at 2 and
encodes at 4. The stage's plan is the engine's own (`codec_plan`), through the V4 plugin made for the folder the fetch
filled, as a stage's start makes it. The commands themselves run as processes for Pro's pinned state, whose files of
about 2 GB no test serves, so their test's fetch is one the links refuse before any request.
"""

import hashlib
import secrets
import subprocess
import sys
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import pytest

from pluralis.contracts.plan import Operation
from pluralis.engine.frames.activation import CodecRefusedError, codec_plan
from pluralis.engine.plugins.checkpoint import PinnedFile
from pluralis.engine.plugins.deepseek_v4.config import PRO_0813_ID
from pluralis.engine.plugins.registry import model_plugin
from pluralis.engine.ports import CODEC_STATE_FOLDER
from pluralis.testing.codec_state import (
    CODEC_STORE,
    STATE_FOLDERS,
    StageState,
    fetched,
    stage_state,
    write_signed,
)
from pluralis.testing.links import read_links
from pluralis.testing.manifests import MODEL_ID, RingStage, manifest, profile

# units: bytes of a test fetch's ranges, so each file of three ranges and a bit spans four
RANGE_BYTES = 64 * 1024
# units: ranges in flight in a test's fetch
WORKERS = 4
# units: seconds a command may take, its imports included, before the test fails as hung
COMMAND_S = 60
FOLDER = "activation-codec/test/tiny-v4/fit/"
NAMES = ("b2.pt", "b4.pt", "dsv4_embed.pt")
LAYERS = {"head": range(3), "body": range(3, 5), "tail": range(5, 8)}
RING = manifest(
    [
        RingStage(node_id=node, address=f"memory-{node}:1", layer_start=r.start, layer_end=r.stop)
        for node, r in LAYERS.items()
    ],
    execution=profile(coded=frozenset({Operation.PREFILL})),
)


def seeded(name: str) -> bytes:
    """Three ranges and a hundred bytes drawn from the file's name."""
    seed = hashlib.sha256(name.encode()).digest()
    return (seed * (3 * RANGE_BYTES // len(seed) + 4))[: 3 * RANGE_BYTES + 100]


STATE = {name: seeded(name) for name in NAMES}
PINS = tuple(PinnedFile(name=n, size_bytes=len(d), sha256=hashlib.sha256(d).hexdigest()) for n, d in STATE.items())


@pytest.fixture
def store(start_store):
    """The stand-in codec store holding the tiny's state under FOLDER, and the environment `sign` reads for it."""
    key_id, secret = secrets.token_hex(16), secrets.token_hex(32)
    stand_in = start_store(bucket="codec-store", prefix="", secrets={key_id: secret})
    stand_in.objects.update({FOLDER + name: data for name, data in STATE.items()})
    place = {
        "ENDPOINT": stand_in.url,
        "BUCKET": "codec-store",
        "PREFIX": "",
        "READ_KEY_ID": key_id,
        "READ_SECRET": secret,
    }
    return stand_in, {CODEC_STORE + name: value for name, value in place.items()}


def stage(node: str, shared_embedding: str | None = None) -> StageState:
    """The state the tiny's stage `node` reads, its codec's embedding shared with the checkpoint's `embed.weight`
    when `shared_embedding` names it."""
    plugin = model_plugin(MODEL_ID)
    cuts = plugin.activation_codec(MODEL_ID)
    assert cuts is not None
    layers = LAYERS[node]
    held = plugin.stored_tensors(MODEL_ID, layers)
    shared = replace(cuts, shared_embedding=shared_embedding)
    return stage_state(shared, PINS, FOLDER, layers, plugin.spec(MODEL_ID).layer_count, held)


def fetch(state: StageState, environ: dict[str, str], tmp_path: Path) -> tuple[int, Path]:
    """`sign` for the stage on the operator's side, its links file written as the command writes it, then `fetch` on
    the box's side into `tmp_path / checkpoint`; its exit status and the state's folder there."""
    links = tmp_path / "links.json"
    write_signed(links, state, environ, now=datetime.now(UTC), life_s=600)
    checkpoint = tmp_path / "checkpoint"
    record = tmp_path / "record"
    record.mkdir()
    status = fetched(state, read_links(links), checkpoint, record, connections=WORKERS, range_bytes=RANGE_BYTES)
    return status, checkpoint / CODEC_STATE_FOLDER


def held_files(folder: Path) -> dict[str, bytes]:
    """The files in the state's folder, by name, the fetch's own lock folder aside."""
    return {path.name: path.read_bytes() for path in folder.iterdir() if path.is_file()}


@pytest.mark.model
@pytest.mark.assertion("CODECSTATE-1")
@pytest.mark.parametrize(
    ("node", "shared_embedding", "expected", "embedding"),
    [
        ("body", None, ["b2.pt", "b4.pt", "dsv4_embed.pt"], None),
        ("head", "embed.weight", ["b2.pt"], "embed.weight"),
    ],
    ids=["a body reads both cuts and the table", "the head reads its own embedding"],
)
def test_a_stage_fetches_through_its_signed_links_exactly_the_state_its_codec_plans(
    store, tmp_path, node, shared_embedding, expected, embedding
):
    """The body's links reach b2.pt, b4.pt and the embedding table, and its fetch places each at its pinned bytes in
    the checkpoint folder's activation-codec, where the body's plan finds every file it reads. The head, whose
    checkpoint holds `embed.weight` and whose state's table equals it, signs and fetches b2.pt alone and plans to read
    its own tensor. A fetch that took the wrong cut, a folder the stage doesn't read, a link to another object or a
    signature the store refuses would leave the stage refusing to code; one that took the table on the head would
    spend 1.85 GB of download and of the GPU on V4 Pro."""
    stand_in, environ = store
    state = stage(node, shared_embedding)

    status, folder = fetch(state, environ, tmp_path)

    gets = sorted({key.removeprefix(FOLDER) for key in stand_in.answered("GET")})
    assert (status, held_files(folder), gets) == (0, {name: STATE[name] for name in expected}, expected)
    plugin = model_plugin(MODEL_ID, tmp_path / "checkpoint")
    cuts = plugin.activation_codec(MODEL_ID)
    assert cuts is not None
    shared = replace(cuts, shared_embedding=shared_embedding)
    plan = codec_plan(shared, RING, list(LAYERS).index(node), plugin.stored_tensors(MODEL_ID, LAYERS[node]))
    assert plan is not None
    assert (plan.files(), plan.embedding) == (expected, embedding)


@pytest.mark.model
@pytest.mark.assertion("CODECSTATE-1")
def test_the_commands_link_exactly_a_pro_stages_state_and_refuse_those_links_on_the_next_stage(
    store, tmp_path, monkeypatch
):
    """`sign` run as the operator runs it, with the stand-in's place and a test key in its environment, links Pro's
    stage holding layers 5 to 11 to b4.pt, b10.pt and the table under the fit's folder and nothing else, in a file its
    owner alone reads. `fetch` with that file on the next stage's box, layers 11 to 17, exits 2 naming b16.pt, which
    it has no link for, before any request or part file. A sign that linked another cut would leave the stage
    refusing to code, and a fetch that went on would reserve the next stage's 6 GB for files it can't get."""
    stand_in, environ = store
    for name, value in environ.items():
        monkeypatch.setenv(name, value)
    links, checkpoint, record = tmp_path / "links.json", tmp_path / "checkpoint", tmp_path / "record"
    record.mkdir()
    command = [sys.executable, "-m", "pluralis.testing.codec_state"]
    sign = [*command, "sign", PRO_0813_ID, "--layers", "5", "11", "--out", str(links)]
    next_stage = [*command, "fetch", PRO_0813_ID, str(checkpoint), "--layers", "11", "17"]
    fetch = [*next_stage, "--links", str(links), "--record-dir", str(record)]

    signed = subprocess.run(sign, capture_output=True, text=True, timeout=COMMAND_S, check=False)
    refused = subprocess.run(fetch, capture_output=True, text=True, timeout=COMMAND_S, check=False)

    folder = STATE_FOLDERS[PRO_0813_ID]
    keys = sorted(key for _, key, _ in read_links(links).by_object)
    assert (signed.returncode, keys, links.stat().st_mode & 0o777) == (
        0,
        [f"{folder}b10.pt", f"{folder}b4.pt", f"{folder}dsv4_embed.pt"],
        0o600,
    )
    said = [line.split(" ", 1)[1] for line in refused.stdout.splitlines()]
    assert (refused.returncode, said, stand_in.requests, checkpoint.exists()) == (
        2,
        [f"refused: links_link_missing: the links file holds no GET link for {folder}b16.pt"],
        [],
        False,
    )


@pytest.mark.model
@pytest.mark.assertion("CODECSTATE-2")
@pytest.mark.parametrize(
    ("fault", "reason"),
    [("lacks", "store http_404"), ("other-bytes", "store digest_mismatch")],
    ids=["the store lacks the file", "the store holds other bytes"],
)
def test_a_state_file_the_store_lacks_or_holds_otherwise_is_named_and_the_stage_refuses_to_code(
    store, tmp_path, capsys, fault, reason
):
    """With the store lacking the body's b4.pt, or holding as many other bytes under its key, the fetch exits 1 and
    says in one line that b4.pt didn't arrive, why and where the pinned file belongs, places b2.pt and the table and
    leaves no b4.pt, whole or part; the body's plan then refuses codec_state_missing naming b4.pt. A fetch that placed
    other bytes would code every frame against another basis and serve wrong rows; one that stayed silent would leave
    the operator a ring that refuses to start with no file named."""
    stand_in, environ = store
    if fault == "lacks":
        del stand_in.objects[FOLDER + "b4.pt"]
    else:
        stand_in.objects[FOLDER + "b4.pt"] = bytes(len(STATE["b4.pt"]))

    status, folder = fetch(stage("body"), environ, tmp_path)

    said = [line.split(" ", 1)[1] for line in capsys.readouterr().out.splitlines()]
    action = f"put the pinned file at {FOLDER}b4.pt in the codec store, then sign and fetch again"
    assert said == [f"failed: b4.pt of the activation codec's state didn't arrive ({reason}); {action}"]
    assert (status, sorted(held_files(folder)), sorted(p.name for p in folder.glob(".*.part"))) == (
        1,
        ["b2.pt", "dsv4_embed.pt"],
        [],
    )
    plugin = model_plugin(MODEL_ID, tmp_path / "checkpoint")
    with pytest.raises(CodecRefusedError, match=r"codec_state_missing: .* lacks b4\.pt; fetch"):
        codec_plan(plugin.activation_codec(MODEL_ID), RING, 1, plugin.stored_tensors(MODEL_ID, LAYERS["body"]))
