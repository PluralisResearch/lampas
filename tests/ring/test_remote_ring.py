"""A ring whose head and body are started over ssh, against the one-process ring (REMOTE-1, REMOTE-2).

The head [0, 3) and the body [3, 5) of the tiny DeepSeek V4 run as `python -m pluralis.engine` started by
`pluralis.cli.remote` over ssh with the rental's key, and the tail [5, 8) runs with the coordinator in the test
process, all over TCP inside TLS or over Iroh QUIC. The ssh and scp the launcher calls are the test kit's stand-ins
(`ssh_stand_in`), put first on PATH, so each "box" is a folder here and its checkout is this one; the launcher's own
argument lists run. A real key pair is made for the run, since the stand-in refuses a key file that does not exist. The
reference is the one-process ring on the same requests and draw addresses. Nothing of ours is faked.
"""

import asyncio
import json
import os
import shutil
import signal
import subprocess
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from pluralis.cli.provision import keypair
from pluralis.cli.remote import (
    STREAMED_FILE,
    RecordNotCopiedError,
    RemoteStage,
    RemoteStageProcess,
    TailStage,
)
from pluralis.cli.ring_cut import DEEPSEEK_V4_TINY, RingModel
from pluralis.cli.stage_history import HistoryDamagedError
from pluralis.cli.stage_records import StageStartError
from pluralis.contracts.transports import peer_key
from pluralis.engine.coordinator.endpoint import Request
from pluralis.engine.plugins.checkpoint import CheckpointError
from pluralis.engine.plugins.deepseek_v4.config import FLASH_0731, FLASH_0731_ID, TINY
from pluralis.telemetry.catalog import EventName
from pluralis.testing import ssh_stand_in
from pluralis.testing.cross_box import SshLaunch, cross_box_ring
from pluralis.testing.fidelity import read_frame_digests, ring_hops
from pluralis.testing.late_checkout import LATE_S, late_checkout
from pluralis.testing.manifests import RingStage, manifest, profile, write_manifest
from pluralis.testing.ring import Outcome, Ring, one_process_ring, outcome
from pluralis.testing.stage_process import LOCALHOST
from pluralis.transport import Transport

CHECKOUT = Path(__file__).resolve().parents[2]
# why: a prompt inside one 16-position chunk and one split over three, so prefill and decode frames both cross
PROMPT_LENGTHS = (5, 33)
NEW_TOKENS = 24
SEED = 41
# why: V4 Flash 0731 cut as its first ring serves it, so its stages read a pinned checkpoint, which the tiny V4 has not
FLASH = RingModel(
    model_id=FLASH_0731_ID, layers=FLASH_0731.n_layers, partition=(("head", 0, 14), ("body", 14, 28), ("tail", 28, 43))
)


def requests() -> list[Request]:
    """Two requests at the card's sampling, their prompts uniform over the vocabulary from one fixed stream."""
    generator = np.random.default_rng(SEED)
    return [
        Request(
            prompt=tuple(int(token) for token in generator.integers(0, TINY.vocab_size, size=length)),
            max_new_tokens=NEW_TOKENS,
            seed=SEED + index,
        )
        for index, length in enumerate(PROMPT_LENGTHS)
    ]


async def serve(ring: Ring) -> list[Outcome]:
    async with ring:
        return [await outcome(ring.endpoint.submit(asked)) for asked in requests()]


@pytest.fixture
def boxes(tmp_path, monkeypatch) -> Path:
    """The stand-ins first on PATH and a key pair for the run; the folder that holds the key."""
    stand_ins = ssh_stand_in.install(tmp_path / "bin")
    monkeypatch.setenv("PATH", f"{stand_ins}{os.pathsep}{os.environ['PATH']}")
    keys = tmp_path / "keys"
    keys.mkdir()
    keypair(keys, "erfan-ring-test-key")
    return keys


def box(tmp_path: Path, role: str, adapter: str = "quic") -> RemoteStage:
    """A stage's box: a folder of this machine for its record, this checkout, a free localhost port, its links on
    `adapter`, QUIC's by default, whose text addresses a manifest here reads as they are."""
    return RemoteStage(
        host=f"{role}.box",
        ssh_port=22,
        checkout=str(CHECKOUT),
        record_dir=str(tmp_path / role),
        bind=LOCALHOST,
        adapter=adapter,
    )


@pytest.mark.slow
@pytest.mark.assertion("REMOTE-1")
@pytest.mark.parametrize(
    ("adapter", "late_s"),
    [("tls", 0.0), ("quic", 0.0), ("tls", LATE_S)],
    ids=["tls", "quic", "tls-a-body-built-past-the-link-open-wait"],
)
def test_a_ring_started_over_ssh_serves_the_one_process_rings_tokens_and_every_hop_keeps_its_bytes(
    tmp_path, boxes, adapter, late_s
):
    """Two sessions served by a head and a body started over ssh and a tail in this process, on TLS and on QUIC, and
    with a body built past the link-open wait after its neighbours, deliver the reference's tokens and rounds; each
    remote stage's record comes back with its inbound link from its predecessor's key; and every hop's received frames
    carry the digests their sender recorded, on both priorities. A launcher that delivers the wrong manifest, starts a
    stage from the wrong checkout, node id or adapter, loses a record, or lets a stage open its links before every
    stage is built, or a hop that changes or drops a frame, fails."""
    execution = profile()
    reference = asyncio.run(serve(one_process_ring(execution, tmp_path / "reference")))
    body = replace(
        box(tmp_path / "boxes", "body", adapter), checkout=str(late_checkout(tmp_path / "late", CHECKOUT, late_s))
    )
    remotes = (box(tmp_path / "boxes", "head", adapter), body)
    ring = cross_box_ring(
        SshLaunch(remotes=remotes, key_dir=boxes),
        TailStage(bind=LOCALHOST, adapter=adapter),
        execution,
        tmp_path / "ring",
        frame_digests=True,
    )
    served = asyncio.run(serve(ring))
    stages = ring.manifest.stages
    names = [stage.node_id for stage in stages]
    records = [read_frame_digests(tmp_path / "ring" / name / "record" / "frame-digests.jsonl") for name in names[:2]]
    records.append(read_frame_digests(tmp_path / "ring" / names[2] / "frame-digests.jsonl"))
    hops = ring_hops(names, records)
    expected_peers = [[peer_key(stages[index - 1].address)] for index in range(len(stages))]
    opened = EventName.TRANSPORT_LINK_OPENED.value
    peers = [
        [event["peer"] for event in events if event["event_name"] == opened and event["direction"] == "inbound"]
        for events in ring.stage_events()
    ]
    assert served == reference
    assert peers == expected_peers
    assert [(hop.whole, hop.matched > 0) for hop in hops] == [(True, True)] * 3
    assert {line.priority for record in records for line in record} == {"decode", "prefill"}


@pytest.mark.assertion("REMOTE-2")
def test_a_remote_stage_that_cannot_start_is_refused_with_the_boxs_own_error(tmp_path, boxes):
    """A stage started over ssh from a checkout the box does not have writes no ready line; the launcher raises
    `StageStartError` holding the box's error from ssh's stderr. A launcher that waits out its bound on a dead
    session, or hides why the box refused, fails."""
    missing = RemoteStage(
        host="head.box",
        ssh_port=22,
        checkout=str(tmp_path / "no-checkout"),
        record_dir=str(tmp_path / "boxes" / "head"),
        bind=LOCALHOST,
    )
    with pytest.raises(StageStartError, match="no-checkout"):
        RemoteStageProcess.start("head", missing, boxes, tmp_path / "ring" / "head")


@pytest.mark.assertion("REMOTE-4")
@pytest.mark.parametrize(
    ("given", "reason"),
    [(False, "checkpoint_folder_not_given"), (True, "checkpoint_file_missing")],
    ids=["without-a-folder", "with-an-empty-folder"],
)
def test_a_cross_box_rings_stages_read_their_checkpoint_from_the_folder_the_plan_names(tmp_path, boxes, given, reason):
    """A V4 Flash 0731 body started over ssh with an empty checkpoint folder refuses with checkpoint_file_missing,
    which only a folder that reached the plugin gives, and without one with checkpoint_folder_not_given; a cross-box
    ring's tail, built in this process, refuses the same way from the folder its `TailStage` names. A launcher that
    drops the folder on the box, or a tail that never passes it to its composition root, would serve no Flash stage."""
    empty = tmp_path / "empty"
    empty.mkdir()
    folder = str(empty) if given else None
    head, tail = Transport("quic", LOCALHOST), Transport("quic", LOCALHOST)
    stage = replace(box(tmp_path / "boxes", "body"), checkpoint_folder=folder)
    with RemoteStageProcess.start("body", stage, boxes, tmp_path / "ring" / "body") as body:
        (head_id, head_start, head_end), (body_id, body_start, body_end), (tail_id, tail_start, tail_end) = (
            FLASH.partition
        )
        ring = manifest(
            [
                RingStage(node_id=head_id, address=head.address, layer_start=head_start, layer_end=head_end),
                RingStage(node_id=body_id, address=body.address, layer_start=body_start, layer_end=body_end),
                RingStage(node_id=tail_id, address=tail.address, layer_start=tail_start, layer_end=tail_end),
            ],
            model=FLASH,
        )
        body.deliver(write_manifest(ring, tmp_path / "manifest.json"))
        status = body.wait()
    events = [(event["event_name"], event.get("reason")) for event in body.events()]
    assert (status, events) == (1, [("engine.process.failed", reason)])
    with pytest.raises(CheckpointError, match=reason):
        cross_box_ring(
            SshLaunch(
                remotes=(
                    replace(box(tmp_path / "cross-boxes", "head"), checkpoint_folder=folder),
                    replace(box(tmp_path / "cross-boxes", "body"), checkpoint_folder=folder),
                ),
                key_dir=boxes,
            ),
            TailStage(bind=LOCALHOST, checkpoint_folder=folder, adapter="quic"),
            profile(),
            tmp_path / "cross",
            model=FLASH,
        )


@pytest.mark.assertion("REMOTE-5")
def test_a_stage_record_that_never_came_back_is_refused_by_name_and_copied_on_a_later_close(tmp_path, boxes):
    """The body's record folder is gone from its box when the stage stops, so the copy back fails: its events are
    refused naming the stage, never read as an empty history; once the folder is back, a second close copies it and
    its events read. A launcher that read a lost record as no events would pass a run whose stage records vanished,
    and one that kept a partial copy would never copy again."""
    stage = box(tmp_path / "boxes", "body")
    body = RemoteStageProcess.start("body", stage, boxes, tmp_path / "ring" / "body")
    shutil.move(tmp_path / "boxes" / "body", tmp_path / "away")
    body.close()

    with pytest.raises(RecordNotCopiedError, match="body"):
        body.events()
    shutil.move(tmp_path / "away", tmp_path / "boxes" / "body")
    body.close()
    assert body.events()


@pytest.mark.assertion("REMOTE-5")
@pytest.mark.parametrize("damaged", ["", "{}\n"], ids=["emptied", "an-empty-object"])
def test_a_stage_record_that_came_back_damaged_is_refused_by_name(tmp_path, boxes, damaged):
    """The body stops and its record comes back, then its event record there is emptied or made one empty object:
    its events are refused naming the body, never read as no events or as an event without its fields. A launcher
    that read the copy as it found it would let a run pass with a stage history it never had."""
    body = RemoteStageProcess.start("body", box(tmp_path / "boxes", "body"), boxes, tmp_path / "ring" / "body")
    body.close()
    (body.record_dir / "events.jsonl").write_text(damaged, encoding="utf-8")

    with pytest.raises(HistoryDamagedError, match="the body stage's event record is not its whole history"):
        body.events()


@pytest.mark.assertion("REMOTE-5")
def test_a_copy_its_boxs_manifest_does_not_prove_is_kept_nowhere_and_a_later_close_copies_it(
    tmp_path, boxes, monkeypatch
):
    """The body stops while its box's sha256sum gives every file another digest than its bytes have, so the copy
    disagrees with the box's manifest: the copy is refused by name and kept nowhere. With the box's own sha256sum
    back, a second close copies the record again and its events read. A close that took a copy it had not proven
    would keep a record its box never held, and no later close would copy the true one."""
    body = RemoteStageProcess.start("body", box(tmp_path / "boxes", "body"), boxes, tmp_path / "ring" / "body")
    wrong = tmp_path / "wrong"
    wrong.mkdir()
    (wrong / "sha256sum").write_text(f'#!/bin/sh\necho "{"0" * 64}  $2"\n', encoding="utf-8")
    (wrong / "sha256sum").chmod(0o755)
    path = os.environ["PATH"]
    monkeypatch.setenv("PATH", f"{wrong}{os.pathsep}{path}")
    body.close()
    with pytest.raises(RecordNotCopiedError, match="its copy is not what its box held"):
        body.events()
    kept = body.record_dir.exists()
    monkeypatch.setenv("PATH", path)
    body.close()

    assert (kept, [event["event_name"] for event in body.events()]) == (False, ["engine.process.stopped"])


def blind_to(tmp_path: Path, words: str) -> Path:
    """A folder holding a ps that fails for any call whose words hold `words` and is the system's for the rest, as a
    box whose process listing breaks for one kind of look."""
    folder = tmp_path / "blind-ps"
    folder.mkdir()
    (folder / "ps").write_text(f'#!/bin/sh\ncase "$*" in *{words}*) exit 1;; esac\nexec /bin/ps "$@"\n')
    (folder / "ps").chmod(0o755)
    return folder


@pytest.mark.assertion("REMOTE-6")
@pytest.mark.parametrize("lost", ["the-stop-was-unacknowledged", "every-call-failed-and-the-box-restarted"])
def test_a_later_close_signals_no_process_that_took_the_input_holders_pid(tmp_path, boxes, monkeypatch, lost):
    """A body's first close ends its input but gets no acknowledged stop, the box unable to list process groups, or
    its first close never reaches the box and the stage's group then ends there as a restart ends it. An unrelated
    process now holds the pid the holder's record names, under another start time. A second close leaves that
    process running and stops the body. A close that killed the recorded pid again would end whatever took it."""
    stage = box(tmp_path / "boxes", "body")
    body = RemoteStageProcess.start("body", stage, boxes, tmp_path / "ring" / "body", stop_s=3.0)
    holder = Path(f"{stage.record_dir}.holder")
    path = os.environ["PATH"]
    if lost == "the-stop-was-unacknowledged":
        monkeypatch.setenv("PATH", f"{blind_to(tmp_path, 'pgid')}{os.pathsep}{path}")
        body.close()
    else:
        key = boxes / "id_ed25519"
        kept = key.read_bytes()
        key.unlink()
        body.close()
        key.write_bytes(kept)
        group = (Path(f"{stage.record_dir}.stage.sh.fence") / "start").read_text(encoding="utf-8").splitlines()[0]
        os.killpg(int(group), signal.SIGKILL)
    monkeypatch.setenv("PATH", path)
    other = subprocess.Popen(["sleep", "30"], start_new_session=True)
    try:
        if holder.exists():
            lines = holder.read_text(encoding="utf-8").splitlines()
            holder.write_text("\n".join([str(other.pid), *lines[1:]]) + "\n", encoding="utf-8")
        body.close()
        alive = other.poll() is None
    finally:
        other.kill()
        other.wait()

    assert (alive, running(Path(stage.record_dir))) == (True, False)


def streamed(local_dir: Path) -> list[str]:
    """The event names of the complete lines that have streamed back into `local_dir`."""
    path = local_dir / STREAMED_FILE
    text = path.read_text(encoding="utf-8") if path.exists() else ""
    return [json.loads(line)["event_name"] for line in text.splitlines(keepends=True) if line.endswith("\n")]


def wait_until_serving(local_dir: Path) -> None:
    """Return once the stage's stream back into `local_dir` shows it started, looked for every 0.1 s for at most a
    minute, far longer than building the tiny V4's node takes on a loaded two-core runner. A stage closed while it
    still builds its node ends before its first event, and its record is empty."""
    started_at = time.monotonic()
    while "engine.process.started" not in streamed(local_dir) and time.monotonic() - started_at < 60.0:
        time.sleep(0.1)


def running(record_dir: Path) -> bool:
    """Whether a process of the stage that records into `record_dir` still runs, zombies aside: one in the process
    group its detached start made, whose id the start marker beside its record holds on its first line, on the
    stand-in box, this machine."""
    marker = record_dir.parent / f"{record_dir.name}.stage.sh.fence" / "start"
    group = marker.read_text(encoding="utf-8").splitlines()[0]
    listed = subprocess.run(["/bin/ps", "-A", "-o", "pgid=,stat="], capture_output=True, text=True, check=True).stdout
    rows = [line.split() for line in listed.splitlines()]
    return any(pgid == group and not stat.startswith("Z") for pgid, stat in rows)


@pytest.mark.assertion("REMOTE-6")
def test_a_serving_stages_history_streams_back_and_its_record_is_copied_only_after_its_stop_is_acknowledged(
    tmp_path, boxes, monkeypatch
):
    """A body serving the tiny V4 streams `engine.process.started` back while its box shows it still running. Then
    its box is lost (its key gone, so every call fails as ssh's own): its close gets no acknowledged stop, so its
    record is not copied while it may still write, and the streamed history stays. With the box answering but unable to
    list its processes, a close still copies nothing. Once the box can show the stage gone, a close stops it, its whole
    record comes back beginning with the history that streamed, and no process of it is left. A launcher that copies
    the record only at the end, drops the streamed copy, copies a record whose stage may still write, or reads a stop
    as done without the box's answer, fails."""
    head, tail = Transport("quic", LOCALHOST), Transport("quic", LOCALHOST)
    stage = box(tmp_path / "boxes", "body")
    local = tmp_path / "ring" / "body"
    body = RemoteStageProcess.start("body", stage, boxes, local, stop_s=3.0)
    (head_id, head_start, head_end), (body_id, body_start, body_end), (tail_id, tail_start, tail_end) = (
        DEEPSEEK_V4_TINY.partition
    )
    ring = manifest(
        [
            RingStage(node_id=head_id, address=head.address, layer_start=head_start, layer_end=head_end),
            RingStage(node_id=body_id, address=body.address, layer_start=body_start, layer_end=body_end),
            RingStage(node_id=tail_id, address=tail.address, layer_start=tail_start, layer_end=tail_end),
        ]
    )
    body.deliver(write_manifest(ring, tmp_path / "manifest.json"))
    wait_until_serving(local)
    before = streamed(local)
    serving = ("engine.process.started" in before, (tmp_path / "boxes" / "body.stage.sh.status").exists())
    key = boxes / "id_ed25519"
    kept = key.read_bytes()
    key.unlink()
    body.close()
    lost = (body.record_dir.exists(), streamed(local)[: len(before)] == before, running(Path(stage.record_dir)))
    key.write_bytes(kept)
    blind = tmp_path / "blind"
    blind.mkdir()
    (blind / "ps").write_text("#!/bin/sh\nexit 1\n", encoding="utf-8")
    (blind / "ps").chmod(0o755)
    path = os.environ["PATH"]
    monkeypatch.setenv("PATH", f"{blind}{os.pathsep}{path}")
    body.close()
    unseen = body.record_dir.exists()
    monkeypatch.setenv("PATH", path)
    body.close()
    events = [event["event_name"] for event in body.events()]
    assert serving == (True, False)
    assert lost == (False, True, True)
    assert unseen is False
    assert events[: len(before)] == before
    assert running(Path(stage.record_dir)) is False


@pytest.mark.assertion("REMOTE-6")
def test_a_stages_close_ends_its_input_so_it_stops_as_a_local_stage_does(tmp_path, boxes):
    """A body started on its box and closed before any manifest reads the end of its input and stops by itself: its
    record holds its own stop at the end of its input, and nothing else. A stage that read the FIFO itself would see
    no end of input where the event loop gets none from a FIFO, as macOS's kqueue does, and would be killed at the
    stop's bound with no stop recorded."""
    body = RemoteStageProcess.start("body", box(tmp_path / "boxes", "body"), boxes, tmp_path / "ring" / "body")
    body.close()
    assert [(event["event_name"], event.get("reason")) for event in body.events()] == [
        ("engine.process.stopped", "input_closed")
    ]


@pytest.mark.assertion("REMOTE-6")
def test_an_error_while_a_stage_starts_ends_the_group_the_box_started(tmp_path, boxes):
    """This machine fails the launch once the box has started the body's group and before its ready line is taken:
    the file the first look at the stage goes to is a folder, so the look cannot clear it. The error reaches the
    caller, and no process of that group is left on the box, as for an interrupt, which the same owner covers. A
    launch that only handed its process to the caller once it returned would leave a detached stage running with no
    one to stop it."""
    stage = box(tmp_path / "boxes", "body")
    (tmp_path / "ring" / "body" / "look.out").mkdir(parents=True)

    with pytest.raises(OSError, match=r"look\.out"):
        RemoteStageProcess.start("body", stage, boxes, tmp_path / "ring" / "body", stop_s=3.0)

    assert ((tmp_path / "boxes" / "body.stage.sh.fence" / "start").exists(), running(Path(stage.record_dir))) == (
        True,
        False,
    )


@pytest.mark.assertion("REMOTE-6")
@pytest.mark.parametrize(
    "parts",
    [
        ("boxes ; touch pwned-a", "body $(touch pwned-b)"),
        ("boxes @INPUT@$(touch pwned-c)", "body @CHECKOUT@ @HOLDER@ @RECORD@ @FENCE@ @ATTEMPT@$(touch pwned-d)"),
    ],
    ids=["spaces-and-shell-text", "template-markers-and-shell-text"],
)
def test_a_record_path_with_spaces_and_shell_text_stays_one_literal_path_on_the_box(
    tmp_path, boxes, monkeypatch, parts
):
    """A body whose record folder's path holds spaces, a semicolon and a command substitution, or the launcher's own
    template markers beside one, starts, takes its manifest, serves and stops, and its record comes back from that
    very folder, while no command those characters spell ever runs. A launcher that pasted a path into a root shell
    unquoted would split it or run what it holds, and one that filled a marker inside a path it had already filled in
    would break the path's quoting open."""
    # why: a box command runs where this process runs, and the stage's script in its checkout, so a command a path
    # spells would leave its file in one of the two
    monkeypatch.chdir(tmp_path)
    folder = tmp_path.joinpath(*parts)
    stage = RemoteStage(
        host="body.box", ssh_port=22, checkout=str(CHECKOUT), record_dir=str(folder), bind=LOCALHOST, adapter="quic"
    )
    head, tail = Transport("quic", LOCALHOST), Transport("quic", LOCALHOST)
    body = RemoteStageProcess.start("body", stage, boxes, tmp_path / "ring" / "body", stop_s=3.0)
    (head_id, head_start, head_end), (body_id, body_start, body_end), (tail_id, tail_start, tail_end) = (
        DEEPSEEK_V4_TINY.partition
    )
    ring = manifest(
        [
            RingStage(node_id=head_id, address=head.address, layer_start=head_start, layer_end=head_end),
            RingStage(node_id=body_id, address=body.address, layer_start=body_start, layer_end=body_end),
            RingStage(node_id=tail_id, address=tail.address, layer_start=tail_start, layer_end=tail_end),
        ]
    )
    body.deliver(write_manifest(ring, tmp_path / "manifest.json"))
    wait_until_serving(tmp_path / "ring" / "body")
    body.close()
    events = [event["event_name"] for event in body.events()]

    assert (events[0], (folder / "events.jsonl").is_file()) == ("engine.process.started", True)
    assert sorted(path.name for path in [*tmp_path.rglob("pwned-*"), *CHECKOUT.glob("pwned-*")]) == []


@pytest.mark.assertion("REMOTE-7")
def test_a_second_launch_on_a_serving_stages_record_folder_is_refused_and_the_stage_serves_on(tmp_path, boxes):
    """A body runs on its box when a second launch names its record folder from another local folder: the second
    launch is refused, the body's process group still runs, and the body then takes its manifest and serves, and
    its own close leaves no process of it. A launch that took on its cleanup before it held the folder would stop the
    stage it was refused beside."""
    head, tail = Transport("quic", LOCALHOST), Transport("quic", LOCALHOST)
    stage = box(tmp_path / "boxes", "body")
    body = RemoteStageProcess.start("body", stage, boxes, tmp_path / "ring" / "body", stop_s=3.0)

    with pytest.raises(StageStartError, match="record folder"):
        RemoteStageProcess.start("body", stage, boxes, tmp_path / "ring" / "again", stop_s=3.0)
    serving = running(Path(stage.record_dir))
    (head_id, head_start, head_end), (body_id, body_start, body_end), (tail_id, tail_start, tail_end) = (
        DEEPSEEK_V4_TINY.partition
    )
    ring = manifest(
        [
            RingStage(node_id=head_id, address=head.address, layer_start=head_start, layer_end=head_end),
            RingStage(node_id=body_id, address=body.address, layer_start=body_start, layer_end=body_end),
            RingStage(node_id=tail_id, address=tail.address, layer_start=tail_start, layer_end=tail_end),
        ]
    )
    body.deliver(write_manifest(ring, tmp_path / "manifest.json"))
    wait_until_serving(tmp_path / "ring" / "body")
    body.close()
    events = [event["event_name"] for event in body.events()]

    assert (serving, events[0], running(Path(stage.record_dir))) == (True, "engine.process.started", False)


@pytest.mark.assertion("REMOTE-7")
@pytest.mark.parametrize(
    ("left", "mark"),
    [("body.claim", "attempt"), ("body", "events.jsonl")],
    ids=["a-claim-another-launch-holds", "a-record-a-stage-left"],
)
def test_a_launch_on_a_record_folder_it_does_not_hold_sends_starts_and_stops_nothing_there(
    tmp_path, boxes, left, mark
):
    """Another launch holds the body's record folder, its claim made and nothing sent yet, or an earlier stage left a
    record there with no claim: the launch is refused before it sends, starts or stops anything there, so no script or
    fence of its stage is on the box and the other launch's claim, or the earlier stage's record, is as it was. Two
    launches that each passed a look at the folder would both start a stage there, and one refused after the other's
    start would stop it."""
    stage = box(tmp_path / "boxes", "body")
    held = Path(stage.record_dir).with_name(left)
    held.mkdir(parents=True)
    (held / mark).write_text("another\n", encoding="utf-8")

    with pytest.raises(StageStartError, match="record folder"):
        RemoteStageProcess.start("body", stage, boxes, tmp_path / "ring" / "body", stop_s=3.0)

    assert sorted(path.name for path in held.parent.glob("body.stage.sh*")) == []
    assert (held / mark).read_text(encoding="utf-8") == "another\n"
