"""The laptop's launcher (`pluralis.cli.launcher`) against placement's stand-in boxes (`stand_in.py`), folders reached
through its ssh and scp, whose `stall` holds each call that names a word, as a box whose call hangs does, and whose
`flood` prints that many bytes before each command's output, as a compromised box's shell may. Each box's checkout
holds a stand-in interpreter (INTERPRETER), so a stage starts, writes its event record and its ready line and serves
until its input ends, while the box's sampler exits at once and a replay at once or a minute later. Each ask is written
as the tail writes it (`mailbox.write_answer`), each record the laptop sends is unpacked by the tail's own half
(`mailbox.MailedStages`), and every detached script still running on a box is ended after the test as the teardown ends
it (`detached.stop_every`).
"""

import contextlib
import dataclasses
import functools
import itertools
import json
import math
import resource
import shutil
import signal
import threading
import time
from collections.abc import Callable, Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import msgspec
import pytest

from pluralis.cli import ring_run, ring_teardown
from pluralis.cli.box import SEND_TRIES
from pluralis.cli.deadline import Deadline
from pluralis.cli.detached import STATUS_SUFFIX, stop_every
from pluralis.cli.launcher import STAGES as COPIES
from pluralis.cli.launcher import Launcher, PlannedTail, Seat, answering
from pluralis.cli.mailbox import (
    ANSWER_BYTES,
    ARCHIVE_SUFFIX,
    CLOSE,
    CLOSED,
    CLOSED_S,
    DELIVERED,
    RECORD_ROOM_BYTES,
    REPLAY,
    REPLAYED,
    START,
    STARTED,
    STARTED_S,
    CloseAsk,
    Closed,
    Delivered,
    MailboxError,
    MailboxLaunch,
    MailedStages,
    ReplayAsk,
    Replayed,
    StartAsk,
    Started,
    write_answer,
    write_answer_bytes,
)
from pluralis.cli.mailbox import MANIFEST as MANIFEST_ASK
from pluralis.cli.path_findings import EGRESS, findings
from pluralis.cli.provider import VAST
from pluralis.cli.remote import RECORD, SCRIPT_SUFFIX, STREAMED_FILE, RecordNotCopiedError, RemoteStage, StartFlags
from pluralis.cli.rental import MANIFEST
from pluralis.cli.ring_cut import DEEPSEEK_V4_TINY, MANIFEST_FILE, even_cut
from pluralis.cli.vast import Vast, VastProvider
from pluralis.contracts.manifest import encode_manifest
from pluralis.contracts.transports import RING_TRANSPORT, manifest_address
from pluralis.telemetry.catalog import EventName
from pluralis.telemetry.sink import EVENTS_FILE, open_sink
from pluralis.testing.manifests import RingStage, manifest

STAGES: Final = ("b1", "b2")
TAIL: Final = "b3"
RUN: Final = "r1"
# why: the key every stand-in stage's ready line gives, at 127.0.0.1:1
ENDPOINT: Final = "0a1b" * 16
# why: the interpreter in each stand-in box's checkout: as `-m pluralis.engine` it writes an event record into its
# record folder, the checkout's `record.jsonl` when a test left one there, and as many empty files beside it as the
# checkout's `empty-files` counts, and its ready line, then reads its input to its end, as a stage serves until its
# input ends; as a replay it adds a line to the checkout's `replays.log`, and while the checkout holds `replay-runs`
# it marks `replay-running` there and runs on for a minute, as a stage's replay runs for minutes; run any other way, as
# the box's sampler or a replay otherwise is, it exits at once
INTERPRETER: Final = f"""#!/bin/sh
[ "$2" = pluralis.testing.stage_replay ] && echo replayed >> replays.log
[ "$2" = pluralis.testing.stage_replay ] && [ -f replay-runs ] && {{ touch replay-running; exec sleep 60; }}
[ "$2" = pluralis.engine ] || exit 0
record='' previous=''
for word do [ "$previous" = --record-dir ] && record=$word; previous=$word; done
mkdir -p "$record" && {{ cp record.jsonl "$record/events.jsonl" 2>/dev/null || echo '{{}}' > "$record/events.jsonl"; }}
[ -f empty-files ] && for i in $(seq "$(cat empty-files)"); do : > "$record/empty-$i"; done
echo "ready {ENDPOINT}@127.0.0.1:1"
exec cat > /dev/null
"""


def ours(node_id: str) -> str | None:
    """The owner read of a stand-in box, a folder here and so this rental's."""
    del node_id
    return None


def backoff_s(failed: int) -> float:
    """The wait before a failed call on a box, read of its owner or send of a record is asked again, 0.05 s however
    many failed in a row, where a run waits 5 s and more, so a test of one failure runs within its budget."""
    del failed
    return 0.05


@pytest.fixture
def net(fake_net: Callable[..., Any]) -> Any:
    """b1, b2 and b3 as placement's fake boxes."""
    return fake_net([*STAGES, TAIL])


@pytest.fixture
def ring(net: Any, tmp_path: Path) -> Iterator[Callable[..., tuple[Launcher, Path, Deadline]]]:
    """A factory of the launcher of b1's and b2's stages before the tail b3, the rental's deadline `lead_s` from now,
    each stage's record given `room_bytes` here, every call on b1 and b2 that names the word of `stall` held for its
    seconds, the stage of each node id `records` names writing those bytes as its record and of each `empty` names that
    many empty files beside it, each box's owner, the tail's too, read through `disowned` (`Box.owner`), and the plan
    advertising the tail at `advertise`: the launcher, the tail's mailbox and the deadline. Each launcher it makes
    keeps its copies in one folder, as a resumed part's launcher does, and asks a failed call, owner read or record
    send again `backoff`'s wait later, 0.05 s by default (`backoff_s`). After the test each launcher ends as its
    answering's end ends it (`Launcher.stop`, then `Launcher.close`), so no stage's record stream outlives the test to
    call a box in a later one, and every detached script left on b1 and b2 is ended."""
    mailbox = net.homes[TAIL] / "ring" / "mailbox"
    (mailbox / RUN).mkdir(parents=True)
    made: list[Launcher] = []

    def make(  # noqa: PLR0913  # why: each of a test launcher's knobs, its pacing among them
        *,
        lead_s: float,
        stall: str = "",
        room_bytes: int = RECORD_ROOM_BYTES,
        records: Mapping[str, bytes] | None = None,
        disowned: Callable[[str], str | None] = ours,
        advertise: str | None = None,
        empty: Mapping[str, int] | None = None,
        backoff: Callable[[int], float] = backoff_s,
    ) -> tuple[Launcher, Path, Deadline]:
        seats = []
        for node_id in STAGES:
            home, box = net.homes[node_id], net.nodes[node_id].box
            (home / "stall").write_text(stall)
            (home / "ring" / "out" / node_id).mkdir(parents=True, exist_ok=True)
            python = home / "checkout" / ".venv" / "bin" / "python"
            python.parent.mkdir(parents=True, exist_ok=True)
            python.write_text(INTERPRETER)
            python.chmod(0o755)
            if node_id in (records or {}):
                (home / "checkout" / "record.jsonl").write_bytes((records or {})[node_id])
            if (count := (empty or {}).get(node_id, 0)) > 0:
                (home / "checkout" / "empty-files").write_text(str(count))
            record_dir = str(home / "ring" / "out" / node_id)
            stage = RemoteStage(
                host=box.host, ssh_port=box.port, checkout=str(home / "checkout"), record_dir=record_dir, bind="0:0"
            )
            owner = functools.partial(disowned, node_id)
            seats.append(Seat(node_id=node_id, box=dataclasses.replace(box, owner=owner), stage=stage))
        deadline = Deadline(hours=1.0, utc=math.floor(time.time() + lead_s), monotonic=time.monotonic() + lead_s)
        run_dir = tmp_path / "laptop"
        run_dir.mkdir(exist_ok=True)
        launcher = Launcher(
            tail=dataclasses.replace(net.nodes[TAIL].box, owner=functools.partial(disowned, TAIL)),
            mailbox=str(mailbox),
            seats=seats,
            planned=PlannedTail(node_id=TAIL, advertise=advertise),
            run_dir=run_dir,
            deadline=deadline,
            room_bytes=room_bytes,
            backoff_s=backoff,
        )
        made.append(launcher)
        return launcher, mailbox, deadline

    yield make

    for launcher in made:
        launcher.stop()
        launcher.close()

    def stop(node_id: str) -> int:
        (net.homes[node_id] / "stall").unlink(missing_ok=True)
        return net.nodes[node_id].box.ssh(stop_every(str(net.homes[node_id] / "ring")), timeout_s=30.0)

    with ThreadPoolExecutor(max_workers=len(STAGES)) as pool:
        list(pool.map(stop, STAGES))


@pytest.mark.model
@pytest.mark.assertion("RINGRUN-1")
@pytest.mark.parametrize(
    ("name", "ask", "stall"),
    [
        (REPLAY, ReplayAsk(run_id=RUN, node_id="b1"), "replay.sh 3"),
        (START, StartAsk(run_id=RUN), "stage.sh 3"),
    ],
    ids=["a-replay-whose-start-hangs", "a-start-whose-claim-hangs"],
)
def test_an_ask_in_flight_at_the_deadline_ends_there_and_answering_returns(ring, name, ask, stall):
    """The tail's mailbox holds a REPLAY of b1's record, or a START of b1's and b2's stages, and each call on those
    boxes that names the replay's or the stage's script hangs for three seconds; the deadline is half a second away
    and the driver's wait ends there: `answering` returns within a second of it. A replay bound only by its own half
    hour, or a start by its ready wait and its stops, would keep every box billing past the deadline before the
    teardown began, the tick in flight holding `answering` until its own bounds ran out."""
    launcher, mailbox, deadline = ring(lead_s=0.5, stall=stall)
    write_answer(mailbox / RUN / name, ask)

    with answering(launcher, every_s=0.05):
        time.sleep(max(deadline.left_s(), 0.0))
        ended = time.monotonic()
    took = time.monotonic() - ended

    assert took < 1.0


@pytest.mark.model
@pytest.mark.assertion("RINGRUN-1")
def test_stages_the_tail_never_closed_are_left_to_the_teardown_at_the_deadline(ring):
    """b1's and b2's stages started at the tail's ask, and the tail never asked for their close, as when its driver
    still serves at the deadline, and each box's call that ends a stage's input hangs for a second: once the deadline
    passes, `answering` returns within half a second, both stages left to the teardown. A launcher that stopped and
    copied each held stage one after another, on no bound but its own, would hold the teardown past the guards'
    grace, which destroys the boxes with their records."""
    # why: room for both stages to start on a loaded machine before the deadline, which their closes then meet
    launcher, mailbox, deadline = ring(lead_s=1.6, stall=".holder 1")
    write_answer(mailbox / RUN / START, StartAsk(run_id=RUN))

    with answering(launcher, every_s=0.05):
        time.sleep(max(deadline.left_s(), 0.0))
        ended = time.monotonic()
    took = time.monotonic() - ended
    started = msgspec.json.decode((mailbox / RUN / STARTED).read_bytes(), type=Started)

    assert (len(started.addresses), took < 0.5) == (2, True)


def interrupted_once(launcher: Launcher, running: Path) -> float:
    """`launcher` answering until `running` appears, ten seconds at most, then the operator's interrupt raised in the
    body, as ^C raises it there: when it was raised, on the monotonic clock, once `answering` has let it through."""
    raised = 0.0
    with contextlib.suppress(KeyboardInterrupt), answering(launcher, every_s=0.05):
        ends = time.monotonic() + 10.0
        while not running.exists() and time.monotonic() < ends:
            time.sleep(0.01)
        raised = time.monotonic()
        raise KeyboardInterrupt
    return raised


@pytest.mark.model
@pytest.mark.assertion("RINGRUN-1")
def test_an_interrupt_while_a_replay_runs_ends_answering_at_once(ring, net):
    """b1's replay of r1's record runs on its box, as a stage's replay runs for minutes, the rental's deadline twenty
    seconds away, and the operator interrupts the run: `answering` returns within a second of the interrupt, the
    replay's wait cut short, so the teardown begins. A launcher whose stop ended only its ticks would hold the teardown
    on the replay in flight until it ended, up to half an hour, or until the deadline, every box billing meanwhile."""
    launcher, mailbox, _ = ring(lead_s=20.0)
    checkout = net.homes["b1"] / "checkout"
    (checkout / "replay-runs").touch()
    write_answer(mailbox / RUN / REPLAY, ReplayAsk(run_id=RUN, node_id="b1"))

    raised = interrupted_once(launcher, checkout / "replay-running")
    took = time.monotonic() - raised

    assert ((checkout / "replay-running").exists(), took < 1.0) == (True, True), took


def clock_while(path: Path, seconds: float) -> Callable[[], float]:
    """This process's monotonic clock, `seconds` on while `path` exists, as it reads once the rental's deadline has
    passed in a step that began writing `path` a moment before it."""
    clock = time.monotonic
    return lambda: clock() + (seconds if path.exists() else 0.0)


def leaping(step_s: float) -> Callable[[], float]:
    """This process's monotonic clock as the calling thread reads it, each read `step_s` on from the one before, as a
    wait of `step_s` passes between two reads; every other thread, a stage's record stream among them, reads it as it
    is."""
    clock, reads, caller = time.monotonic, itertools.count(), threading.get_ident()
    return lambda: clock() + (next(reads) * step_s if threading.get_ident() == caller else 0.0)


@contextlib.contextmanager
def deadline_passing_at(archive: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """The rental's deadline passing the moment `archive` begins to be written."""
    monkeypatch.setattr(time, "monotonic", clock_while(archive, 120.0))
    yield


@contextlib.contextmanager
def files_cut_short(archive: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Every file this process writes held under FILE_CUT_BYTES, a write past it refused with EFBIG rather than the
    signal that would end the process, as a full disk refuses one with ENOSPC; scp's copies onto this machine take
    the same limit, and a stand-in box's own disk none."""
    del archive, monkeypatch
    limit = resource.getrlimit(resource.RLIMIT_FSIZE)
    handler = signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
    resource.setrlimit(resource.RLIMIT_FSIZE, (FILE_CUT_BYTES, limit[1]))
    try:
        yield
    finally:
        resource.setrlimit(resource.RLIMIT_FSIZE, limit)
        signal.signal(signal.SIGXFSZ, handler)


# units: bytes. The most of a file this disk takes in the cut case: a stand-in stage's whole record and every poll's
# answer fit, while a record's archive, a 512-byte header for each entry and tar's closing blocks, never does
FILE_CUT_BYTES: Final = 2048


@pytest.mark.model
@pytest.mark.assertion("RINGRUN-1")
@pytest.mark.parametrize(
    ("cut", "said"),
    [(deadline_passing_at, "while it was packed"), (files_cut_short, "couldn't be packed here")],
    ids=["the-deadline-passing-as-it-is-packed", "this-disk-refusing-its-archive"],
)
def test_a_record_whose_packing_fails_is_named_in_the_closes_answer(ring, tmp_path, monkeypatch, cut, said):
    """b1's and b2's stages started and closed at the tail's asks, and b1's record's packing for the tail fails, the
    rental's deadline passing the moment it begins or this disk refusing its archive: the close's answer names b1 with
    why. A launcher that read the deadline only before packing would pack a record of up to 4 GiB past it, the
    teardown waiting on the pack while every box bills, and one that let the disk's error through would never answer
    the close, so the tail's driver would wait out its bound."""
    launcher, mailbox, _ = ring(lead_s=60.0)
    folder = mailbox / RUN
    write_answer(folder / START, StartAsk(run_id=RUN))
    launcher.tick()
    write_answer(folder / CLOSE, CloseAsk())
    archive = tmp_path / "laptop" / COPIES / RUN / "b1" / f"b1{ARCHIVE_SUFFIX}"

    with cut(archive, monkeypatch):
        launcher.tick()
    uncopied = msgspec.json.decode((folder / CLOSED).read_bytes(), type=Closed).uncopied

    assert said in uncopied.get("b1", ""), uncopied


@pytest.mark.model
@pytest.mark.assertion("MAILBOX-1")
def test_an_answer_the_tail_never_took_is_written_again_and_its_ask_never_worked_twice(ring, tmp_path):
    """b1's and b2's stages started and closed at the tail's asks, each record copied home and sent to the tail, and
    the laptop's first write of CLOSED fails on the tail, as a dropped connection fails it: at its next look the
    laptop writes that same answer, so the tail unpacks both records and keeps neither archive beside them. A laptop
    that worked the CLOSE again would find no stage held and answer that neither record came back, so the run would
    read no stage's history, and a tail that kept each archive would hold every record twice on its disk."""
    launcher, mailbox, _ = ring(lead_s=60.0)
    folder = mailbox / RUN
    write_answer(folder / START, StartAsk(run_id=RUN))
    launcher.tick()
    write_answer(folder / CLOSE, CloseAsk())
    (folder / f"{CLOSED}.part").mkdir()
    launcher.tick()
    (folder / f"{CLOSED}.part").rmdir()
    launcher.tick()
    started = msgspec.json.decode((folder / STARTED).read_bytes(), type=Started)
    stages = MailedStages(folder, STAGES, tmp_path / "tail", started.addresses)

    stages.close()

    assert [handle.record_dir.is_dir() for handle in stages.handles] == [True, True]
    assert sorted(path.name for path in folder.iterdir() if path.suffix == ARCHIVE_SUFFIX) == []


def refusal(path: Path) -> str | None:
    """What the STARTED at `path` refuses, empty when it refuses nothing, and None when no answer is there."""
    return msgspec.json.decode(path.read_bytes(), type=Started).refused or "" if path.is_file() else None


# units: bytes. What the tail's shell prints before each command's output in the flood cases: past one read's bound,
# ANSWER_BYTES and what a box's shell prints first, and past the listing's bound
PAST_A_READ: Final = 4 * ANSWER_BYTES
PAST_A_LISTING: Final = 24 * 2**20


@pytest.mark.model
@pytest.mark.assertion("MAILBOX-1")
@pytest.mark.parametrize(
    ("flood", "answered"),
    [(PAST_A_READ, (False, True)), (PAST_A_LISTING, (True, False))],
    ids=["past-a-reads-bound", "past-the-listings-bound"],
)
def test_a_tail_flooding_the_laptops_reads_is_held_to_their_bounds_and_starts_no_stage(
    ring, net, tmp_path, flood, answered
):
    """The tail's shell prints 4 MiB, or 24 MiB, before every command's output, whatever the command asks, as a
    compromised tail's may, while its mailbox holds a START: one look keeps no file on the laptop over ANSWER_BYTES and
    starts no stage; the START is refused naming its file when only its read outgrows its bound, and goes unanswered
    when the listing's does too. A laptop that kept a read's whole output before judging its size would fill its disk
    and memory with whatever the tail sends."""
    launcher, mailbox, _ = ring(lead_s=60.0)
    (net.homes[TAIL] / "flood").write_text(str(flood))
    write_answer(mailbox / RUN / START, StartAsk(run_id=RUN))

    launcher.tick()
    kept = [path.stat().st_size for path in (tmp_path / "laptop").rglob("*") if path.is_file()]
    refused = refusal(mailbox / RUN / STARTED)
    started = [(net.homes[node_id] / "ring" / "out" / node_id / RUN).exists() for node_id in STAGES]

    assert (max(kept, default=0) <= ANSWER_BYTES, started) == (True, [False, False]), kept
    assert (refused is None, START in (refused or "")) == answered, refused


@pytest.mark.model
@pytest.mark.assertion("MAILBOX-1")
def test_an_ask_in_a_folder_whose_name_holds_a_capital_is_never_read(ring, net):
    """The tail's mailbox holds a START of run Run2 in its own folder, a name a disk that ignores case, as macOS's does
    by default, takes for run2's: one look starts no stage and answers nothing there. A laptop that took capitals would
    keep the copies of two runs whose ids differ only in case in one folder here, and send one run's records at the
    other's close as its history."""
    launcher, mailbox, _ = ring(lead_s=60.0)
    folder = mailbox / "Run2"
    folder.mkdir()
    write_answer(folder / START, StartAsk(run_id="Run2"))

    launcher.tick()
    started = [(net.homes[node_id] / "ring" / "out" / node_id / "Run2").exists() for node_id in STAGES]

    assert (sorted(path.name for path in folder.iterdir()), started) == ([START], [False, False])


@pytest.mark.model
@pytest.mark.assertion("MAILBOX-1")
def test_a_start_naming_another_run_in_a_used_folder_is_refused_before_any_stage_starts(ring, net):
    """Run r1's stages started and closed at the tail's asks, each record sent to the tail, then r1's folder emptied
    and asked again, to start run r2's stages: one look refuses it naming both runs, and no stage of r2 starts on
    either box. A laptop that kept its copies of the records by the folder's name, and the boxes theirs by the run's,
    would start r2's stages beside r1's copies here and send r1's records at r2's close as r2's history."""
    launcher, mailbox, _ = ring(lead_s=60.0)
    folder = mailbox / RUN
    write_answer(folder / START, StartAsk(run_id=RUN))
    launcher.tick()
    write_answer(folder / CLOSE, CloseAsk())
    launcher.tick()
    shutil.rmtree(folder)
    folder.mkdir()
    write_answer(folder / START, StartAsk(run_id="r2"))

    launcher.tick()
    refused = refusal(folder / STARTED) or ""
    started = [(net.homes[node_id] / "ring" / "out" / node_id / "r2").exists() for node_id in STAGES]

    assert ((RUN in refused, "r2" in refused), started) == ((True, True), [False, False]), refused


# units: bytes. The room a stage's record is given on one side, and b1's record, four times that: b2's record, one line
# beside its box's manifest, takes five blocks of a 4 KiB-block disk once unpacked, well inside it
ROOM: Final = 64 * 1024
OVERSIZED: Final = b"{}\n" * (4 * ROOM // 3)
# units: files. Empty files that take no byte of data and a block of the disk each, 40 blocks of 4 KiB past ROOM
EMPTY_FILES: Final = 40


@pytest.mark.model
@pytest.mark.assertion("MAILBOX-2")
@pytest.mark.parametrize(
    ("laptop_room", "tail_room", "record", "empty", "kept"),
    [
        (ROOM, RECORD_ROOM_BYTES, OVERSIZED, 0, (False, False)),
        (RECORD_ROOM_BYTES, ROOM, OVERSIZED, 0, (True, False)),
        (ROOM, RECORD_ROOM_BYTES, b"{}\n", EMPTY_FILES, (False, False)),
    ],
    ids=["past-the-laptops-room", "past-the-tails-room", "past-the-laptops-room-in-empty-files"],
)
def test_a_record_past_its_room_is_refused_naming_its_stage_and_kept_nowhere_past_it(
    ring, tmp_path, laptop_room, tail_room, record, empty, kept
):
    """b1's stage writes a 256 KiB record, or one line beside 40 empty files, and b2's one line, and the laptop, or the
    tail, gives a stage's record 64 KiB: b1's history on the tail is refused naming b1; the side whose room b1's record
    outgrew keeps no copy of it, whole or partial; b1's streamed copy on the laptop stops at the laptop's room, and no
    file the laptop keeps for b1, a pull's answer among them, is past it; and b2's record reaches the tail whole.
    A copy bounded only by its time, or by the bytes of its files' data, which empty files and folders never add to,
    or an unpack bounded by nothing, would let a stage's box fill the laptop's disk with a record of any size, then the
    tail's."""
    launcher, mailbox, _ = ring(lead_s=60.0, room_bytes=laptop_room, records={"b1": record}, empty={"b1": empty})
    folder = mailbox / RUN
    write_answer(folder / START, StartAsk(run_id=RUN))
    launcher.tick()
    write_answer(folder / CLOSE, CloseAsk())
    launcher.tick()
    started = msgspec.json.decode((folder / STARTED).read_bytes(), type=Started)
    stages = MailedStages(folder, STAGES, tmp_path / "tail", started.addresses, room_bytes=tail_room)
    laptop = tmp_path / "laptop" / "stages" / RUN / "b1"

    stages.close()

    with pytest.raises(RecordNotCopiedError, match="the b1 stage's record never came back"):
        stages.handles[0].events()
    assert (any(laptop.glob("*record*")), any((tmp_path / "tail" / "b1").glob("*record*"))) == kept
    sizes = {path.name: path.stat().st_size for path in laptop.rglob("*") if path.is_file()}
    assert STREAMED_FILE in sizes
    assert max(sizes.values()) <= laptop_room, sizes
    assert stages.handles[1].record_dir.is_dir()


@dataclass(frozen=True)
class Placed:
    """The ring's boxes by role in ring order, as the run's end hands them to its findings."""

    boxes: Mapping[str, ring_run.RingBox]


def stage_record(folder: Path, node_id: str, *moved: str) -> bytes:
    """`node_id`'s event record as a stage's own sink writes it: its start, then a watchdog's move on its link from the
    stage before it to each address of `moved`, the endpoint id of whose peer no stage names."""
    path = folder / node_id / EVENTS_FILE
    path.parent.mkdir(parents=True)
    sink = open_sink(path, epoch="1", node_run_id=f"run-{node_id}", ring_id="ring-1")
    started = {"node_id": node_id, "stage_index": STAGES.index(node_id), "layer_start": 0, "layer_end": 1}
    sink.emit(EventName.ENGINE_PROCESS_STARTED, **started, adapter="quic", address=f"{'0a' * 32}@127.0.0.1:1")
    for seen in moved:
        left = {"direction": "inbound", "peer": "0c" * 32, "remote_address": seen, "allowed_addresses": "127.0.0.1"}
        sink.emit(EventName.TRANSPORT_PATH_LEFT, **left, incarnation=1)
    return path.read_bytes()


@pytest.mark.model
@pytest.mark.assertion("RINGRUN-9")
def test_a_move_whose_box_was_lost_before_its_record_came_home_is_said_at_the_runs_end(ring, net, tmp_path):
    """b1's stage records a watchdog's move on its link from the tail, b3, to 10.8.0.4:7000, then every copy of its
    record off its box fails, as a box lost before its close leaves it, the launcher asking no copy again, while its
    record streamed to the laptop as it served; the launcher stops, then a second one over the same folder, as a part
    resumed after a stop makes, starts and stops: the findings over the launchers' folder of copies say one line, the
    move's, naming b3 and b1 and the address seen. A launcher whose streamed copies sat where no run's or part's
    findings read them, or whose stop rewrote what they read from its own asks alone, would drop the findings of every
    box lost mid-run."""
    records = {"b1": stage_record(tmp_path, "b1", "10.8.0.4:7000"), "b2": stage_record(tmp_path, "b2")}
    launcher, mailbox, _ = ring(lead_s=60.0, records=records, backoff=lambda _: math.inf)
    (net.homes["b1"] / "fetch-fails").touch()
    write_answer(mailbox / RUN / START, StartAsk(run_id=RUN))
    launcher.tick()
    write_answer(mailbox / RUN / CLOSE, CloseAsk())
    launcher.tick()
    launcher.close()
    resumed, _, _ = ring(lead_s=60.0, records=records)
    resumed.tick()
    resumed.close()
    boxes = {
        name: ring_run.RingBox(role=name, candidate=net.candidates[name], box=net.nodes[name].box)
        for name in net.nodes
    }

    said = findings([tmp_path / "laptop" / COPIES], Placed(boxes=boxes), tmp_path / EGRESS, ending="run")

    assert len(said) == 1, said
    assert said[0].startswith("failed: the link from the b3"), said[0]
    assert ("the b1" in said[0], "10.8.0.4:7000" in said[0]) == (True, True), said[0]


def closed_by_the_tail(launcher: Launcher, folder: Path) -> str:
    """The tail asks for its stages' close and the laptop answers at one look: what the answer says of b1's record."""
    write_answer(folder / CLOSE, CloseAsk())
    launcher.tick()
    return msgspec.json.decode((folder / CLOSED).read_bytes(), type=Closed).uncopied.get("b1", "")


def stopped_by_the_laptop(launcher: Launcher, folder: Path) -> str:
    """The laptop stops with the stages still held, as when its run ends before the tail asked for their close; it
    answers the tail nothing."""
    del folder
    launcher.close()
    return ""


@pytest.mark.model
@pytest.mark.assertion("RINGRUN-3")
@pytest.mark.parametrize(
    ("ending", "named"),
    [(closed_by_the_tail, "teammate-x"), (stopped_by_the_laptop, "")],
    ids=["at-the-tails-close", "at-the-laptops-own-stop"],
)
def test_a_box_relabelled_while_its_stage_serves_gets_no_stop(ring, net, ending, named):
    """b1's and b2's stages started at the tail's ask, then b1's box relabelled to another owner's while its stage
    serves; the tail asks for the stages' close, or the laptop stops with them held: b2's stage stops while b1's still
    runs, with no manifest of a stop written into its record folder, and a close names b1's box with its owner's
    words. A launcher that read no owner just before a stop would end a process on another owner's box and write into
    its folder."""
    relabelled: dict[str, str] = {}
    launcher, mailbox, _ = ring(lead_s=60.0, disowned=relabelled.get)
    folder = mailbox / RUN
    write_answer(folder / START, StartAsk(run_id=RUN))
    launcher.tick()
    relabelled["b1"] = "carries the label teammate-x"

    said = ending(launcher, folder)
    out = {node_id: net.homes[node_id] / "ring" / "out" / node_id for node_id in STAGES}
    stopped = [(out[node_id] / f"{RUN}{SCRIPT_SUFFIX}{STATUS_SUFFIX}").exists() for node_id in STAGES]

    assert (stopped, (out["b1"] / RUN / MANIFEST).exists(), named in said) == ([False, True], False, True), said


def delivered(net: Any) -> list[bool]:
    """Whether each stage's box holds the ring's manifest in its record folder, b1's then b2's."""
    return [(net.homes[node_id] / "ring" / "out" / node_id / RUN / MANIFEST_FILE).exists() for node_id in STAGES]


def ring_manifest(last: str, tail_at: str) -> bytes:
    """The ring's manifest as its tail's driver writes it, each address read under the transport the stand-in stages
    run (`cross_box.cross_box_ring`): b1 and b2 at the address they gave, then `last` at `tail_at`."""
    texts = (*(f"{ENDPOINT}@127.0.0.1:1" for _ in STAGES), tail_at)
    addresses = [manifest_address(RING_TRANSPORT, text) for text in texts]
    nodes, cuts = (*STAGES, last), even_cut(DEEPSEEK_V4_TINY.layers, len(STAGES) + 1)
    stages = [
        RingStage(node_id=n, address=a, layer_start=c.start, layer_end=c.stop)
        for n, a, c in zip(nodes, addresses, cuts, strict=True)
    ]
    return encode_manifest(manifest(stages))


# why: the address the plan advertises for the tail in the case that holds the manifest to it, and another
PLANNED_AT: Final = "127.0.0.1:40003"
ELSEWHERE: Final = "192.0.2.9:40003"
# why: the address each stand-in stage's ready line gives, which a start's answer names for each
STAGE_AT: Final = f"{ENDPOINT}@127.0.0.1:1"


@pytest.mark.model
@pytest.mark.assertion("MAILBOX-1")
@pytest.mark.parametrize(
    ("last", "tail_at", "relabelled", "named", "reached"),
    [
        (TAIL, f"{ENDPOINT}@{ELSEWHERE}", None, f"not at the plan's {PLANNED_AT}", [False, False]),
        ("b9", f"{ENDPOINT}@{PLANNED_AT}", None, "its last stage is b9, not the plan's tail, b3", [False, False]),
        (TAIL, f"{ENDPOINT}@{PLANNED_AT}", "b1", "teammate-x", [False, True]),
    ],
    ids=["a-tail-dialled-elsewhere", "a-last-stage-not-the-plans-tail", "a-box-relabelled-before-its-delivery"],
)
def test_a_manifest_the_laptop_refuses_reaches_no_stage_it_names(ring, net, last, tail_at, relabelled, named, reached):
    """b1's and b2's stages started at the tail's ask, then a MANIFEST whose last stage is dialled at another address
    than the plan advertises for the tail, or names another node than the plan's tail, or one written after b1's box
    was relabelled to another owner's: the answer refuses it naming why, the first two reach no stage, and the third
    reaches b2 alone. A launcher that took any last entry would point the ring's last hop wherever the tail's file
    says, one that read the tail's address only as QUIC's would refuse every TLS ring's manifest, and one that read no
    owner just before a delivery would write into another owner's box."""
    owners: dict[str, str] = {}
    launcher, mailbox, _ = ring(lead_s=60.0, disowned=owners.get, advertise=PLANNED_AT)
    folder = mailbox / RUN
    write_answer(folder / START, StartAsk(run_id=RUN))
    launcher.tick()
    if relabelled is not None:
        owners[relabelled] = "carries the label teammate-x"
    write_answer_bytes(folder / MANIFEST_ASK, ring_manifest(last, tail_at))

    launcher.tick()
    refused = msgspec.json.decode((folder / DELIVERED).read_bytes(), type=Delivered).refused or ""

    assert (named in refused, delivered(net)) == (True, reached), refused


def asked_alone(launcher: Launcher, folder: Path, name: str, ask: bytes) -> None:
    """The tail writes `ask` in r1's folder as `name`, an ask that needs no stage started."""
    del launcher
    write_answer_bytes(folder / name, ask)


def asked_of_a_ring(launcher: Launcher, folder: Path, name: str, ask: bytes) -> None:
    """b1's and b2's stages started at the tail's ask, then the tail writes `ask` in r1's folder as `name`."""
    write_answer(folder / START, StartAsk(run_id=RUN))
    launcher.tick()
    write_answer_bytes(folder / name, ask)


@pytest.mark.model
@pytest.mark.assertion("MAILBOX-1")
@pytest.mark.parametrize(
    ("asking", "name", "ask", "answered", "expected"),
    [
        (asked_alone, START, msgspec.json.encode(StartAsk(run_id=RUN)), STARTED, Started(addresses=(STAGE_AT,) * 2)),
        (asked_of_a_ring, MANIFEST_ASK, ring_manifest(TAIL, f"{ENDPOINT}@{PLANNED_AT}"), DELIVERED, Delivered()),
        (asked_of_a_ring, CLOSE, msgspec.json.encode(CloseAsk()), CLOSED, Closed()),
        (asked_alone, REPLAY, msgspec.json.encode(ReplayAsk(run_id=RUN, node_id="b1")), REPLAYED, Replayed(status=0)),
    ],
    ids=["a-start", "a-manifest", "a-close", "a-replay"],
)
def test_an_ask_whose_read_drops_once_is_answered_at_the_next_look_as_if_it_never_had(
    ring, net, asking, name, ask, answered, expected
):
    """The tail asks for r1's stages, their manifest's delivery, their close or b1's replay, and the laptop's read of
    the ask drops once, as a connection lost for a moment drops it (ssh's 255): that look answers nothing, and the
    next answers the ask as one whose read never dropped, a close with both records sent. A laptop that took a dropped
    read for the ask's refusal would refuse a close for good, its stages held and its records never sent, so the tail's
    run would end with no stage's history, and refuse a start, a delivery or a replay the same way."""
    launcher, mailbox, _ = ring(lead_s=60.0, advertise=PLANNED_AT)
    folder = mailbox / RUN
    asking(launcher, folder, name, ask)
    (net.homes[TAIL] / "drop").write_text("head 1")

    launcher.tick()
    first = (folder / answered).exists()
    launcher.tick()
    answer = msgspec.json.decode((folder / answered).read_bytes(), type=type(expected))

    assert (first, answer) == (False, expected)


# why: each ask a call on b1's box drops in, with the answer it gets once that call is asked again and goes through
START_R1: Final = ((START, msgspec.json.encode(StartAsk(run_id=RUN))), (STARTED, Started(addresses=(STAGE_AT,) * 2)))
MANIFEST_R1: Final = ((MANIFEST_ASK, ring_manifest(TAIL, f"{ENDPOINT}@{PLANNED_AT}")), (DELIVERED, Delivered()))
CLOSE_R1: Final = ((CLOSE, msgspec.json.encode(CloseAsk())), (CLOSED, Closed()))
REPLAY_B1: Final = ((REPLAY, msgspec.json.encode(ReplayAsk(run_id=RUN, node_id="b1"))), (REPLAYED, Replayed(status=0)))


@pytest.mark.model
@pytest.mark.assertion("MAILBOX-1")
@pytest.mark.parametrize(
    ("fault", "asking", "asked"),
    [
        (("drop", ".claim 1"), asked_alone, START_R1),
        (("lost", ".claim 1"), asked_alone, START_R1),
        (("drop", f"b1/stage.sh {SEND_TRIES}"), asked_alone, START_R1),
        (("drop", f"{COPIES}/{RUN}/{MANIFEST_ASK} {SEND_TRIES}"), asked_of_a_ring, MANIFEST_R1),
        (("drop", ".input 1"), asked_of_a_ring, MANIFEST_R1),
        (("drop", f"{MANIFEST} 1"), asked_of_a_ring, CLOSE_R1),
        (("drop", f".{RECORD}.partial 1"), asked_of_a_ring, CLOSE_R1),
        (("fetch-cut", "1"), asked_of_a_ring, CLOSE_R1),
        (("drop", f"laptop/replays {SEND_TRIES}"), asked_alone, REPLAY_B1),
    ],
    ids=[
        "the-claim-at-a-start",
        "the-claims-answer-at-a-start",
        "every-try-of-the-scripts-send-at-a-start",
        "every-try-of-the-manifests-send",
        "the-write-of-the-manifests-path",
        "the-records-proof-at-a-close",
        "the-records-copy-home-at-a-close",
        "the-records-copy-home-cut-mid-way-at-a-close",
        "every-try-of-a-replays-send",
    ],
)
def test_a_call_on_a_stages_box_that_drops_is_asked_again_and_the_ask_answered_as_if_it_never_had(
    ring, net, fault, asking, asked
):
    """One call on b1's box fails once (ssh's 255, or a copy cut mid-way), as the laptop's network dropping fails it: a
    start's claim, its answer or the script's send, a delivery's manifest send or path write, a close's proof or copy
    home, or a replay's send. Asked again a moment later, the ask is answered as if it never failed. A launcher that
    took one failure for its step's end, or a claim asked again for another launch's, would refuse the start or the
    delivery, leave b1's record uncopied, ending that arm with no history of b1, or count the replay never sent."""
    launcher, mailbox, _ = ring(lead_s=60.0, advertise=PLANNED_AT)
    folder, (kind, dropped), ((name, ask), (answered, expected)) = mailbox / RUN, fault, asked
    (net.homes["b1"] / kind).write_text(dropped)

    asking(launcher, folder, name, ask)
    launcher.tick()
    answer = msgspec.json.decode((folder / answered).read_bytes(), type=type(expected))

    assert (answer, (net.homes["b1"] / kind).read_text().split()[-1]) == (expected, "0")


@pytest.mark.model
@pytest.mark.assertion("MAILBOX-1")
def test_a_record_whose_send_drops_on_every_try_is_sent_again_and_reaches_the_tail(ring, net, tmp_path):
    """b1's and b2's stages started and closed at the tail's asks, and every try of the first send of b1's record to
    the tail drops (ssh's 255), as the laptop's network dropping for a few seconds drops them: the record is sent again
    a moment later, so the close names none uncopied and the tail unpacks both. A launcher that took one send's tries,
    under a second apart, for the record's fate would name b1 uncopied whenever the laptop's connection dropped for
    longer, so the tail's bench would read no history of b1 for that arm."""
    launcher, mailbox, _ = ring(lead_s=60.0)
    folder = mailbox / RUN
    write_answer(folder / START, StartAsk(run_id=RUN))
    launcher.tick()
    write_answer(folder / CLOSE, CloseAsk())
    (net.homes[TAIL] / "drop").write_text(f"b1{ARCHIVE_SUFFIX} {SEND_TRIES}")

    launcher.tick()
    answer = msgspec.json.decode((folder / CLOSED).read_bytes(), type=Closed)
    started = msgspec.json.decode((folder / STARTED).read_bytes(), type=Started)
    stages = MailedStages(folder, STAGES, tmp_path / "tail", started.addresses)
    stages.close()

    assert (answer, [handle.record_dir.is_dir() for handle in stages.handles]) == (Closed(), [True, True])


def stopped_stages(net: Any) -> list[bool]:
    """Whether each stage's script has ended, its status written, b1's then b2's."""
    return [(net.homes[n] / "ring" / "out" / n / f"{RUN}{SCRIPT_SUFFIX}{STATUS_SUFFIX}").exists() for n in STAGES]


@pytest.mark.model
@pytest.mark.assertion("MAILBOX-3")
def test_a_start_the_tail_stopped_waiting_for_starts_no_stage_once_the_laptop_is_back(
    ring, net, tmp_path, monkeypatch
):
    """The tail asks for run r2's stages while the laptop is away, as when it sleeps or its network drops, and stops
    waiting at its bound, which passes between two reads of its clock: the start is refused naming the laptop's
    silence, and the laptop, back afterwards, starts nothing on b1 or b2, their stage folders empty. A laptop that
    worked the ask late would start a ring nobody serves, its stages holding both boxes' cards until the part ended."""
    launcher, mailbox, _ = ring(lead_s=60.0)
    with monkeypatch.context() as patched:
        patched.setattr(time, "monotonic", leaping(STARTED_S))
        with pytest.raises(MailboxError, match="the laptop never answered the start of run r2's stages"):
            MailboxLaunch(folder=mailbox, run_id="r2").start(STAGES, tmp_path / "tail", StartFlags())

    launcher.tick()

    assert [sorted((net.homes[n] / "ring" / "out" / n).iterdir()) for n in STAGES] == [[], []]


@pytest.mark.model
@pytest.mark.assertion("MAILBOX-3")
def test_a_close_the_tail_stopped_waiting_for_sends_it_nothing_and_its_records_come_home(
    ring, net, tmp_path, monkeypatch
):
    """b1's and b2's stages started at the tail's ask, then the laptop is away when the tail asks for their close and
    the tail stops waiting at its bound, which passes between two reads of its clock, as at an arm's end while the
    laptop sleeps: back afterwards, the laptop sends the tail no archive, and once its answering ends (`Launcher.stop`,
    then `Launcher.close`) both stages are stopped and both records are home here. A laptop that worked the close late
    would send each record, up to 4 GiB, over the WAN to a tail no run reads it on; one that let the stages go would
    leave their records on their boxes."""
    launcher, mailbox, _ = ring(lead_s=60.0)
    folder = mailbox / RUN
    write_answer(folder / START, StartAsk(run_id=RUN))
    launcher.tick()
    started = msgspec.json.decode((folder / STARTED).read_bytes(), type=Started)
    with monkeypatch.context() as patched:
        patched.setattr(time, "monotonic", leaping(CLOSED_S))
        MailedStages(folder, STAGES, tmp_path / "tail", started.addresses).close()

    launcher.tick()
    sent = sorted(path.name for path in folder.iterdir() if path.suffix == ARCHIVE_SUFFIX)
    launcher.stop()
    launcher.close()
    home = [(tmp_path / "laptop" / COPIES / RUN / n / RECORD / EVENTS_FILE).is_file() for n in STAGES]

    assert (sent, stopped_stages(net), home) == ([], [True, True], [True, True])


# why: the tail's own refusal of r1's start, as it writes it once it stops waiting for the laptop (`mailbox`)
TAILS_REFUSAL: Final = "the laptop never answered the start of run r1's stages within 570 s, so the run stops here"


@pytest.mark.model
@pytest.mark.assertion("MAILBOX-3")
def test_a_start_the_tail_answered_itself_before_the_laptops_answer_landed_keeps_its_refusal_and_stops_its_stages(
    ring, net
):
    """The tail asks for r1's stages and the laptop starts both, but its answer's write drops, as when the laptop
    sleeps or its network drops mid-write, and meanwhile the tail stops waiting and refuses the start itself: back at
    its next look, the laptop leaves the tail's refusal in place and stops both stages. A laptop that wrote its answer
    over the tail's would hold two stages no run serves on both boxes' cards and ports, so the tail's next arm would
    start its own stages beside them."""
    launcher, mailbox, _ = ring(lead_s=60.0)
    folder = mailbox / RUN
    write_answer(folder / START, StartAsk(run_id=RUN))
    (net.homes[TAIL] / "drop").write_text(f"{STARTED}.part 1")
    launcher.tick()
    write_answer(folder / STARTED, Started(refused=TAILS_REFUSAL))

    launcher.tick()

    assert (refusal(folder / STARTED), stopped_stages(net)) == (TAILS_REFUSAL, [True, True])


def stalling(home: Path) -> bool:
    """Whether a call on the box whose home is `home` began its stall within ten seconds (stand_in.py's `stall`)."""
    ends = time.monotonic() + 10.0
    while not (home / "stalling").exists() and time.monotonic() < ends:
        time.sleep(0.01)
    return (home / "stalling").exists()


@pytest.mark.model
@pytest.mark.assertion("MAILBOX-3")
def test_a_close_the_tail_answered_itself_while_the_laptop_worked_it_gets_no_record_and_keeps_its_answer(
    ring, net, tmp_path, monkeypatch
):
    """b1's and b2's stages started at the tail's ask, then the laptop works the tail's close, each stage's stop held
    for a second, and while it stops them the tail stops waiting at its bound, which passes between two reads of its
    clock, and answers the close itself: the laptop sends the tail no archive, leaves the tail's answer in place, and
    both stages are stopped with their records home here. A laptop that sent each record, up to 4 GiB, after the tail
    answered would push it over the WAN to a tail no run reads it on, and one that wrote its own answer over the
    tail's would leave the tail's folder saying the close was answered."""
    launcher, mailbox, _ = ring(lead_s=60.0)
    folder = mailbox / RUN
    write_answer(folder / START, StartAsk(run_id=RUN))
    launcher.tick()
    started = msgspec.json.decode((folder / STARTED).read_bytes(), type=Started)
    for node_id in STAGES:
        (net.homes[node_id] / "stall").write_text(".holder 1")
    write_answer(folder / CLOSE, CloseAsk())

    with ThreadPoolExecutor(max_workers=1) as pool:
        worked = pool.submit(launcher.tick)
        began = stalling(net.homes["b1"])
        with monkeypatch.context() as patched:
            patched.setattr(time, "monotonic", leaping(CLOSED_S))
            MailedStages(folder, STAGES, tmp_path / "tail", started.addresses).close()
        worked.result()
    sent = sorted(path.name for path in folder.iterdir() if path.suffix == ARCHIVE_SUFFIX)
    answered = msgspec.json.decode((folder / CLOSED).read_bytes(), type=Closed).refused or ""
    home = [(tmp_path / "laptop" / COPIES / RUN / n / RECORD / EVENTS_FILE).is_file() for n in STAGES]

    assert (began, sent, "the laptop never answered" in answered) == (True, [], True), answered
    assert (stopped_stages(net), home) == ([True, True], [True, True])


@pytest.mark.model
@pytest.mark.assertion("MAILBOX-1")
def test_a_close_that_doesnt_decode_is_refused_by_name_and_stops_no_stage(ring, net):
    """b1's and b2's stages started at the tail's ask, then a CLOSE whose file is no CloseAsk, as a stray or hostile
    write on the tail leaves it: the answer refuses it naming the file, and both stages still serve. A launcher that
    stopped the ring at the file's mere presence would end every stage at any write of that name."""
    launcher, mailbox, _ = ring(lead_s=60.0)
    folder = mailbox / RUN
    write_answer(folder / START, StartAsk(run_id=RUN))
    launcher.tick()
    write_answer_bytes(folder / CLOSE, b"[1, 2]\n")

    launcher.tick()
    refused = msgspec.json.decode((folder / CLOSED).read_bytes(), type=Closed).refused or ""

    assert (CLOSE in refused, stopped_stages(net)) == (True, [False, False]), refused


@pytest.mark.model
@pytest.mark.assertion("MAILBOX-1")
def test_a_replay_asked_again_after_its_answer_was_lost_runs_once(ring, net):
    """b1's replay of r1's record runs to its end at the tail's ask, the answer is lost before the tail takes it, and
    a laptop resumed over the same folder works the same ask again, as a part resumed after a stop does: b1's box ran
    the replay once, and the answer gives that run's status. A replay started under a new name at each ask would run
    again beside or over the first one's result."""
    launcher, mailbox, _ = ring(lead_s=60.0)
    folder = mailbox / RUN
    write_answer(folder / REPLAY, ReplayAsk(run_id=RUN, node_id="b1"))
    launcher.tick()
    (folder / REPLAYED).unlink()
    resumed, _, _ = ring(lead_s=60.0)

    resumed.tick()
    replayed = msgspec.json.decode((folder / REPLAYED).read_bytes(), type=Replayed)
    runs = (net.homes["b1"] / "checkout" / "replays.log").read_text().splitlines()

    assert (runs, replayed.status) == (["replayed"], 0)


@pytest.mark.model
@pytest.mark.assertion("RINGRUN-3")
def test_a_tail_relabelled_before_the_close_gets_no_record_and_no_answer(ring, net, capsys):
    """b1's and b2's stages started at the tail's ask, then the tail's box relabelled to another owner's before it asks
    for their close: both stages stop and their records come home, but no archive and no answer reaches the tail, and
    the laptop says once that it writes the tail nothing more. A launcher that read the tail's owner only at the run's
    start would send every stage's history to another owner's box."""
    owners: dict[str, str] = {}
    launcher, mailbox, _ = ring(lead_s=60.0, disowned=owners.get)
    folder = mailbox / RUN
    write_answer(folder / START, StartAsk(run_id=RUN))
    launcher.tick()
    owners[TAIL] = "carries the label teammate-x"
    write_answer(folder / CLOSE, CloseAsk())

    launcher.tick()
    launcher.tick()
    said = capsys.readouterr().out
    sent = sorted(path.name for path in folder.iterdir() if path.suffix == ARCHIVE_SUFFIX)

    assert (sent, (folder / CLOSED).exists(), stopped_stages(net)) == ([], False, [True, True])
    assert said.count("the tail carries the label teammate-x") == 1, said


@pytest.mark.model
@pytest.mark.assertion("RINGRUN-3")
@pytest.mark.parametrize(
    ("role", "start_fails", "close_fails"),
    [(TAIL, "1", "0"), (TAIL, "0", "1"), ("b1", "1", "0"), ("b1", "0", "1")],
    ids=["the-tail-at-the-starts-answer", "the-tail-at-a-records-send", "b1-at-its-start", "b1-at-its-stop"],
)
def test_an_owner_read_that_fails_once_is_read_again_and_the_tail_gets_every_answer_and_record(
    ring, net, tmp_path, capsys, role, start_fails, close_fails
):
    """One box's owner is read from the stand-in vast's API through the run's own read (`ring_teardown.owned`), and
    one read fails, as an API failing for a moment or the laptop's network dropping fails it: the tail's at the answer
    to its start or at a record's send at its close, or b1's at its stage's start or stop. The start is answered with
    no refusal, both records reach the tail, the close names none uncopied, and the laptop never says it writes the
    tail nothing more. A launcher that took an owner it couldn't read for another owner's would write the tail nothing
    for the rest of the run, so every later ask would wait out its bound, or would refuse the ring's start or leave
    b1's stage running with its record uncopied, so the run would end with no history of that arm."""
    candidate, vast = net.candidates[role], tmp_path / "vast"
    (vast / "instances.json").write_text(json.dumps([{"id": candidate.instance_id, "label": candidate.label}]))
    read = functools.partial(
        ring_teardown.owned,
        {VAST: VastProvider(Vast(cli="vastai"))},
        ring_run.RingBox(role=role, candidate=candidate, box=net.nodes[role].box),
    )
    launcher, mailbox, _ = ring(lead_s=60.0, disowned=lambda node_id: read() if node_id == role else None)
    folder = mailbox / RUN
    write_answer(folder / START, StartAsk(run_id=RUN))
    (vast / "show-instances-fails").write_text(start_fails)
    launcher.tick()
    launcher.tick()
    (vast / "show-instances-fails").write_text(close_fails)
    write_answer(folder / CLOSE, CloseAsk())
    launcher.tick()
    closed = folder / CLOSED
    answer = msgspec.json.decode(closed.read_bytes(), type=Closed) if closed.is_file() else None
    said = capsys.readouterr().out

    assert (refusal(folder / STARTED), answer) == ("", Closed())
    assert "writes it nothing more" not in said, said
