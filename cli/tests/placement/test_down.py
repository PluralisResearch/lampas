"""`down`, the command that ends a run, on placement's fake boxes and stand-in vast CLI (`conftest.py`): a run folder
under the user's data folder whose placement is the fake boxes', and a ring record as the ring run writes it. The
teardown, the copies, the release and the lock are the CLI's own code; the box that stops answering is a fake box whose
home holds `unreachable`, which the stand-in ssh refuses with status 255 as a box the laptop lost its route to does.
`down`'s reads of the run folders before it reaches any provider are `test_down_run_folders.py`'s, and `down` run
through the command, with its settings file and its closing lines, `test_down_command.py`'s."""

import json
import math
import os
import shutil
import signal
import subprocess
import sys
import tarfile
import time
from collections.abc import Callable, Iterator, Mapping
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import override

import msgspec
import pytest

from pluralis.cli import down, ring_run, runs
from pluralis.cli.placement import command as placement
from pluralis.cli.placement import records
from pluralis.cli.ring_setup import OUT
from pluralis.testing.clock import FakeClock

NAMES = ("b1", "b2", "b3")
# why: each fake box's role in the ring, b1 the head, and its instance on the stand-in vast
ROLE = {"b1": "head", "b2": "body-1", "b3": "tail"}
INSTANCE = {"b1": 7001, "b2": 7002, "b3": 7003}
RUN = "9f3a"
# why: a box under the owner's label that no run's ownership log holds, beside the run's boxes on the account
UNHELD = {"id": 6000, "label": "erfan-gpu-00000000-1", "actual_status": "running"}
# why: when the tail's last minute pull came home, 18:41 UTC, so its line names that pull
PULLED = datetime(2026, 11, 18, 18, 41, 5, tzinfo=UTC)
FAST = down.Options(lost_copy_s=0.5, retry_s=0.1, pause_s=0.0, holder_wait_s=10.0)
# why: a lost box's window of 10 minutes and a pass every 2 minutes, which the fake clock (`Waited`) waits out at once
PACED = msgspec.structs.replace(FAST, lost_copy_s=600.0, retry_s=120.0)
HOUR = timedelta(hours=1)
# why: a later `down`'s start, two hours after the first's, past every window of 10 minutes
LATER = timedelta(hours=2)
# why: a later `down`'s start, four minutes after the first's, six minutes before a window of 10 minutes ends
WITHIN = timedelta(minutes=4)
NONE_TO_COPY = ("released", "no records to copy")
NO_PULL = ("pulls", "no minute pull came home")
NOT_COPIED = "no records came home; the tail's box ended through its provider before its records could be copied"
# why: the tail's end once its minute pulls stand as its records, their folder written from `<run>` as `ends_in`
# writes a path under the run folder
TO_THE_PULL = ("pulls", "to the Wed 18 Nov, 18:41 UTC pull, in <run>/pulls/tail")
# why: the request line each box's records hold as `served` leaves them, and the tail's once a second one is written
REQUEST = b'{"id": "r1"}\n'
TWO_REQUESTS = REQUEST + b'{"id": "r2"}\n'
# why: the line that gives the tail's copies up, as a `down` whose destroy of the tail then failed leaves it
GAVE_UP = runs.LostMark(
    role="tail", utc=PULLED.isoformat(), why="no copy came home within 600 s of its first mark", event="given_up"
)
# why: the line that marks the tail lost, as a command two hours before a test's `down`, past its window, leaves it
MARKED_HOURS_AGO = runs.LostMark(
    role="tail", utc=(datetime.now(UTC) - LATER).isoformat(), why="its ssh didn't answer (exit 255)"
)
# why: the tail's preservation (`ring_teardown.preserve`) in a process of its own that dies the instant a rename or a
# touch gives a path the name it is passed, or, passed `proven`, the instant its copy is proven whole, before any
# rename or flush after it, as a crash or a power cut there leaves the run folder; any other name dies nowhere. It
# reads the ring as a teardown does, by the boxes it served, since the head and the body are released by then
CRASHING = """import os, pathlib, sys
from pluralis.cli import ring_run, ring_teardown
place, ring, name = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), sys.argv[3]
rename, touch, problems = os.rename, pathlib.Path.touch, ring_teardown.copy_problems
def renamed(source, target, *rest, **options):
    rename(source, target, *rest, **options)
    if pathlib.Path(target).name == name:
        os._exit(9)
def touched(path, *rest, **options):
    touch(path, *rest, **options)
    if path.name == name:
        os._exit(9)
def proven(copy):
    found = problems(copy)
    if not found and name == "proven":
        os._exit(9)
    return found
os.rename, pathlib.Path.touch, ring_teardown.copy_problems = renamed, touched, proven
ring_teardown.preserve(ring_run.placed_ring(place, served=["b1", "b2", "b3"]).boxes["tail"], ring)
"""
# why: a process that holds the run's lock until a signal ends it and writes the run's holder record itself, as `up`
# does for its life, once psutil's own record of the boot time is 30 s stale, as a clock step during `up`'s life leaves
# it on macOS, where psutil then moves every start it reads by the step
HOLDING = (
    "import fcntl, sys, time, psutil; from pathlib import Path; from pluralis.cli import runs; "
    "f = open(sys.argv[1], 'a'); fcntl.flock(f, fcntl.LOCK_EX); "
    "psutil._psplatform.INIT_BOOT_TIME = psutil.boot_time() - 30; runs.write_holder(Path(sys.argv[2])); "
    "print('held', flush=True); time.sleep(60)"
)


@pytest.fixture
def served(fake_net, own_home, tmp_path) -> Callable[[], tuple[Path, Path, dict[str, Path]]]:
    """A factory of the run folder `RUN` of a ring served on the fake boxes b1, b2 and b3, whose command has died,
    under the test's own home and data folders: its placement, its ring record, a request line in each box's records
    and the unheld box beside the run's on the account. The run's folder, the stand-in vast's folder and each box's
    home by name."""

    def make() -> tuple[Path, Path, dict[str, Path]]:
        net = fake_net(list(NAMES))
        vast = tmp_path / "vast"
        run = runs.root() / RUN
        run.mkdir(parents=True)
        (run / runs.PLACE).symlink_to(net.placed(vast))
        placed = ring_run.placed_ring(run / runs.PLACE)
        (run / runs.RING).mkdir()
        ring_run.begun(placed, run / runs.RING)
        for home in net.homes.values():
            (home / OUT / "main").mkdir(parents=True)
            (home / OUT / "main" / "requests.jsonl").write_text('{"id": "r1"}\n', encoding="utf-8")
        listed = json.loads((vast / "instances.json").read_text())
        (vast / "instances.json").write_text(json.dumps([*listed, UNHELD]))
        return run, vast, net.homes

    return make


def archived(run: Path, role: str) -> bytes | None:
    """The request lines the role's copied records hold, None when no copy of them stands in the role's folder."""
    folder = run / runs.RING / "results" / role
    if not folder.is_dir():
        return None
    with tarfile.open(folder / "records.tar.gz") as archive:
        member = archive.extractfile("out/main/requests.jsonl")
        return member.read() if member else b""


def keep_every_box(run: Path, homes: dict[str, Path]) -> None:
    """Every box of the ring answers, as `served` leaves them."""


def pull_came_home(run: Path, folder: str = "pulls/tail", at: datetime = PULLED) -> None:
    """A pull of the tail's records came home at `at` into `folder` under the run folder: by default its last minute
    pull, at PULLED, into the tail's folder of the run's pulls, where `up` pulls it."""
    pull = run / folder / "rounds.jsonl"
    pull.parent.mkdir(parents=True)
    pull.write_text("{}\n", encoding="utf-8")
    os.utime(pull, (at.timestamp(), at.timestamp()))


def no_pull_came_home(run: Path) -> None:
    """None of the tail's minute pulls came home, as `served` leaves the run folder."""


def lose_tail(run: Path, homes: dict[str, Path]) -> None:
    """The tail's box stops answering ssh, and its last minute pull came home at PULLED."""
    (homes["b3"] / "unreachable").touch()
    pull_came_home(run)


def proven_then_released(run: Path, homes: dict[str, Path]) -> None:
    """The process copying the tail's records died the instant their copy was proven, before it renamed it in, and
    placement's release then destroyed the tail and proved it gone, keeping the head and the body."""
    assert crashing(run, "proven") == 9
    release_keeping(run, "b1", "b2")


class Waited(FakeClock):
    """The test kit's fake clock, run ahead at once by each wait `down` asks of it, so a window of minutes keeps its
    schedule of passes and ends in milliseconds; its wall reading moves by `step` once the run marks a box lost, as
    when the laptop's clock is set while `down` waits on that box. `waited_s` is the time `down` waited in all."""

    def __init__(self, run: Path, step: timedelta) -> None:
        super().__init__(start_wall=datetime.now(UTC))
        self.run, self.step, self.waited_s = run, step, 0.0

    @override
    def wall(self) -> datetime:
        return super().wall() + (self.step if (self.run / runs.LOST_FILE).is_file() else timedelta())

    def sleep(self, seconds: float) -> None:
        """Run both clocks ahead by `seconds` at once, by a nanosecond at least for any wait above none."""
        self.waited_s += seconds
        self.advance(ns=math.ceil(seconds * runs.NS_PER_S))


class BackOnWait(Waited):
    """A `Waited` clock with the wall clock steady, at whose first wait the box whose home is `home` answers again, as
    a box whose route comes back while `down` waits on it."""

    def __init__(self, run: Path, home: Path) -> None:
        super().__init__(run, timedelta())
        self.home = home

    @override
    def sleep(self, seconds: float) -> None:
        (self.home / "unreachable").unlink(missing_ok=True)
        super().sleep(seconds)


class Cut(BaseException):
    """A crash or a Ctrl-C that stops `down` while it waits between passes, which no handler in `down` catches."""

    def __init__(self) -> None:
        super().__init__("a Ctrl-C while down waits")


class Paced(FakeClock):
    """The test kit's fake clock from `start`, both readings run ahead at once by each wait `down` asks of it; `at`
    names an action by the wait it comes at, 1 for the first, taken before the clock moves, and an action that raises
    `Cut` stops `down` there."""

    def __init__(self, start: datetime, at: Mapping[int, Callable[[], None]] | None = None) -> None:
        super().__init__(start_wall=start)
        self.waits, self.at = 0, dict(at or {})

    def sleep(self, seconds: float) -> None:
        self.waits += 1
        if (action := self.at.get(self.waits)) is not None:
            action()
        self.advance(ns=math.ceil(seconds * runs.NS_PER_S))


def paced(clock: FakeClock) -> down.Options:
    """`down`'s pace with a window of 10 minutes and a pass every 2, on `clock`."""
    return msgspec.structs.replace(PACED, clock=clock)


def cut() -> None:
    """Stop `down` where it waits."""
    raise Cut


def unreachable(homes: dict[str, Path], name: str) -> None:
    """The box stops answering ssh, as a box the laptop lost its route to."""
    (homes[name] / "unreachable").touch()


def answers(homes: dict[str, Path], name: str) -> None:
    """The box answers ssh again."""
    (homes[name] / "unreachable").unlink(missing_ok=True)


def an_outage(vast: Path, homes: dict[str, Path]) -> None:
    """vast's API fails every call from now on, as in an outage, while each box answers ssh as before."""
    (vast / "api-fails").touch()


def tail_lost(vast: Path, homes: dict[str, Path]) -> None:
    """The tail's box stops answering ssh, as a box the laptop lost its route to."""
    unreachable(homes, "b3")


def back_in_an_outage(vast: Path, homes: dict[str, Path]) -> None:
    """The tail's box answers ssh again as vast's API starts to fail every call."""
    answers(homes, "b3")
    an_outage(vast, homes)


def holds_no_records(homes: dict[str, Path], name: str) -> None:
    """The box's stages wrote no records yet."""
    shutil.rmtree(homes[name] / OUT)


def keeps_its_records(homes: dict[str, Path], name: str) -> None:
    """The box holds its stages' records, as `served` leaves them."""


def one_more_request(homes: dict[str, Path], name: str) -> None:
    """The box's stages write a second request line beside the first."""
    with (homes[name] / OUT / "main" / "requests.jsonl").open("a", encoding="utf-8") as requests:
        requests.write('{"id": "r2"}\n')


def writes_records_it_cant_send(homes: dict[str, Path], name: str, fault: str) -> None:
    """The box's stages write a request line, as a part the run's session sends it does, and every copy off it fails
    from then on, its scp failing (`fetch-fails`) as over a link that drops each scp, or the copy coming back with a
    byte that isn't UTF-8 in its manifest (`fetch-garbled`) as a write into a folder while it's copied leaves it."""
    (homes[name] / OUT / "main").mkdir(parents=True)
    (homes[name] / OUT / "main" / "requests.jsonl").write_bytes(REQUEST)
    (homes[name] / fault).touch()


def crashing(run: Path, name: str) -> int:
    """The exit status of the tail's preservation in a process of its own that dies as CRASHING says."""
    argv = [sys.executable, "-c", CRASHING, str(run / runs.PLACE), str(run / runs.RING), name]
    return subprocess.run(argv, check=False).returncode


def set_aside_then_died(run: Path, homes: dict[str, Path]) -> list[int]:
    """The tail's records came home, its box kept; a later copy of them, a request more, was proven, and the process
    copying it died once it had set the earlier copy aside in its attempt's folder, before it renamed its own in.
    Each preservation's exit status."""
    first = crashing(run, "none of its steps")
    one_more_request(homes, "b3")
    return [first, crashing(run, "replaced")]


def two_proven_then_died(run: Path, homes: dict[str, Path]) -> list[int]:
    """Two copies of the tail's records were each proven, the later a request more, and each process copying one died
    before it renamed it in. Each preservation's exit status."""
    first = crashing(run, "proven")
    one_more_request(homes, "b3")
    return [first, crashing(run, "proven")]


def proven_then_garbled(run: Path, homes: dict[str, Path]) -> list[int]:
    """A copy of the tail's records, a request more, was proven and the process copying it died before it renamed it
    in; a later copy, a request more again, came back with a byte that isn't UTF-8 in its manifest, so it proved
    nothing and stayed in its attempt's folder. Each preservation's exit status."""
    one_more_request(homes, "b3")
    first = crashing(run, "proven")
    one_more_request(homes, "b3")
    (homes["b3"] / "fetch-garbled").touch()
    return [first, crashing(run, "proven")]


def provider_row(vast: Path, name: str, **fields: object) -> None:
    """The stand-in vast's record of the box `name` with `fields` set and each field set to None taken out, or with
    `gone=True` the record dropped, as a provider that no longer has the instance."""
    rows = json.loads((vast / "instances.json").read_text())
    changed = [
        {key: value for key, value in {**row, **fields}.items() if value is not None}
        if row["id"] == INSTANCE[name]
        else row
        for row in rows
        if row["id"] != INSTANCE[name] or not fields.get("gone")
    ]
    (vast / "instances.json").write_text(json.dumps(changed))


def ends_in(run: Path) -> dict[str, tuple[str, str]]:
    """Each box's end and its note in the run's record, by role, a path under the run folder in a note written from
    `<run>`."""
    boxes = json.loads((run / runs.DOWN_FILE).read_text())["boxes"]
    return {box["role"]: (box["end"], box["note"].replace(str(run), "<run>")) for box in boxes}


def given_up_in(run: Path) -> list[str]:
    """The roles of the run's `given_up` lines, in order, read from the file as written."""
    path = run / runs.LOST_FILE
    lines = [json.loads(line) for line in path.read_text().splitlines()] if path.is_file() else []
    return [line["role"] for line in lines if line.get("event") == "given_up"]


def release_keeping(run: Path, *kept: str) -> None:
    """Placement's release of every box the run holds but the boxes `kept` names, each proven gone, as `up`'s
    teardown or the user's `place release` runs it."""
    release = ["release", "--run-dir", str(run / runs.PLACE), "--all", "--vastai", "vastai"]
    keep = [word for name in kept for word in ("--keep", name)]
    placement.release_step(placement.parse_arguments([*release, *keep]), pause_s=0.0)


def user_release(run: Path) -> int:
    """The user's `place release` of every box the run holds, run as its command line runs it; its exit status."""
    return placement.main(["release", "--run-dir", str(run / runs.PLACE), "--all", "--vastai", "vastai"])


def released_by_placement(run: Path, vast: Path) -> None:
    """Placement's release destroyed the tail and proved it gone, keeping the head and the body."""
    release_keeping(run, "b1", "b2")


def pulled_then_released_by_placement(run: Path, vast: Path) -> None:
    """The tail's last minute pull came home, then placement's release destroyed the tail and proved it gone, keeping
    the head and the body."""
    pull_came_home(run)
    release_keeping(run, "b1", "b2")


def destroyed_by_its_guard(run: Path, vast: Path) -> None:
    """The tail's guard destroyed it at its deadline: its provider no longer has the instance, and the run's
    ownership log, which no guard writes, still holds it."""
    provider_row(vast, "b3", gone=True)


def destroyed_by_its_guard_vast_answering_404(run: Path, vast: Path) -> None:
    """The tail's guard destroyed it, and vast answers a read of it by its id with HTTP 404, as its API answers for an
    instance it no longer holds."""
    destroyed_by_its_guard(run, vast)
    (vast / "not-found").touch()


def given_up_by_a_dead_command(run: Path, homes: dict[str, Path]) -> None:
    """The tail stops answering, none of its minute pulls home, and the run's own command marked it lost an hour ago,
    gave its copies up and died before flushing those lines or destroying the box: the lines are in the log as that
    command writes them, on the disk itself only once something flushes them."""
    (homes["b3"] / "unreachable").touch()
    at = (datetime.now(UTC) - HOUR).isoformat()
    marks = [
        runs.LostMark(role="tail", utc=at, why="its ssh didn't answer (exit 255)"),
        runs.LostMark(role="tail", utc=at, why="no copy came home within 600 s of its first mark", event="given_up"),
    ]
    (run / runs.LOST_FILE).write_bytes(b"".join(msgspec.json.encode(mark) + b"\n" for mark in marks))


def as_written(run: Path) -> None:
    """The holder record as the run's command wrote it."""


def an_earlier_process(run: Path) -> None:
    """The holder record names the command's pid with a start 100 s earlier in the same boot: a process that held the
    pid before the command took it, which a clock set back 100 s since would show at the command's own wall-clock
    start."""
    holder = runs.holder(run)
    assert holder is not None
    assert holder.command is not None
    shown = msgspec.structs.replace(holder.command, since_boot_ns=holder.command.since_boot_ns - 100 * runs.NS_PER_S)
    (run / runs.HOLDER_FILE).write_bytes(msgspec.json.encode(runs.Holder(command=shown)))


def leader_runs(leader: subprocess.Popen[bytes]) -> None:
    """The group's leader still runs, as the run's tunnel does once its command died."""


def leader_ended(leader: subprocess.Popen[bytes]) -> None:
    """The group's leader has ended, as the run's tunnel ends when the laptop's network goes with its command."""
    leader.kill()
    leader.wait()


@pytest.fixture
def holding() -> Iterator[Callable[[Path], subprocess.Popen[str]]]:
    """A factory of a process holding a run's lock, each killed after the test if it still runs."""
    started: list[subprocess.Popen[str]] = []

    def make(run: Path) -> subprocess.Popen[str]:
        child = subprocess.Popen(
            [sys.executable, "-c", HOLDING, str(run / ".lock"), str(run)], stdout=subprocess.PIPE, text=True
        )
        started.append(child)
        assert child.stdout is not None
        assert child.stdout.readline() == "held\n"
        return child

    yield make
    for child in started:
        child.kill()
        child.communicate()


@pytest.fixture
def leader() -> Iterator[subprocess.Popen[bytes]]:
    """A process leading a process group of its own, as the run's command starts its tunnel, killed after the test."""
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], start_new_session=True)
    yield child
    child.kill()
    child.communicate()


@pytest.mark.model
@pytest.mark.assertion("DOWN-1")
@pytest.mark.parametrize(
    ("argv", "steps"), [([], []), (["--json"], ["listed", "down", "cost"])], ids=["plain", "json"]
)
def test_down_with_no_run_ends_the_run_whose_command_died_records_first(served, capsys, monkeypatch, argv, steps):
    """A run whose command died still holds its three boxes, and the tail's last minute pull came home, so `down` with
    no run names it as the one live run: each box's request line comes home in its proven archive before the box is
    destroyed, the record names each box's end as its records, the tail's over its pull, every box reads back as gone
    and `down` exits 0; the box under the owner's label that no run holds is listed and stays. vast refuses the first
    listing as too frequent, and stdout holds `--json`'s steps alone, or nothing for plain `down`. A `down` that judged
    liveness by the command's process would find no run, one that destroyed before the copy lost the records, one that
    named the tail's pull over its archive would send the user to part of its records, one that reached for the owner's
    other boxes would destroy a box no run holds, and one that printed the wait out of that limit on stdout broke a
    program reading `--json`'s lines."""
    run, vast, _ = served()
    pull_came_home(run)
    (vast / "show-instances-too-frequent").write_text("1")
    monkeypatch.setattr(time, "sleep", lambda _seconds: None)
    capsys.readouterr()

    status = down.main(argv, options=FAST)
    record = json.loads((run / runs.DOWN_FILE).read_text())
    out, err = capsys.readouterr()

    assert (status, fleet_listed(vast), [archived(run, role) for role in ("head", "body-1", "tail")]) == (
        0,
        [5555, 6000],
        [b'{"id": "r1"}\n'] * 3,
    )
    assert [box["end"] for box in record["boxes"]] == ["records"] * 3
    said = out + err
    assert (f"run {RUN}: 3 of 3 boxes gone, records home" in said, "6000 (erfan-gpu-00000000-1)" in said) == (
        True,
        True,
    )
    assert [json.loads(line)["step"] if line.startswith("{") else line for line in out.splitlines()] == steps


@pytest.mark.model
@pytest.mark.assertion("DOWN-2")
@pytest.mark.parametrize(
    ("step", "pulled_into"),
    [
        (timedelta(), ("pulls/tail",)),
        (-HOUR, ("pulls/tail",)),
        (HOUR, ("pulls/tail",)),
        (timedelta(), ("ring/parts/t0/records-so-far", "ring/parts/t1/records-so-far")),
        (timedelta(), ("ring/parts/t0/records",)),
    ],
    ids=[
        "clock-steady",
        "clock-set-back-an-hour",
        "clock-set-ahead-an-hour",
        "its-newest-minute-pull-in-a-reproduce-part",
        "its-end-pull-of-a-reproduce-part",
    ],
)
def test_a_lost_box_is_destroyed_through_its_provider_once_its_copies_are_given_up(served, capsys, step, pulled_into):
    """The tail stops answering ssh: `down` marks it lost, copies the head's and the body's records and destroys
    their boxes, tries the tail's copy again until the window from its mark has passed, then destroys the tail through
    vast's API, its label read back, and names its newest pull and the folder it's in as where its records end: its
    role's of the run's pulls, or of a `reproduce` run the later part's minute pulls or a part's end pull. With the
    clock set an hour back or ahead as the tail is marked, `down` still waits the window out, by less than a pass's
    spacing past it. A `down` that destroyed the tail at once would cut its window; one that kept it, or timed the
    window by a wall clock set back, would leave it billing until its guard; one that timed it by a wall clock set
    ahead would give its copies up at once; and one that never named the newest pull or its folder, `reproduce`'s
    among them, would hide that its records stop there, or where they are."""
    run, vast, homes = served()
    (homes["b3"] / "unreachable").touch()
    for minutes, folder in enumerate(reversed(pulled_into)):
        pull_came_home(run, folder, PULLED - timedelta(minutes=minutes))
    clock = Waited(run, step)

    status = down.main([RUN], options=msgspec.structs.replace(PACED, clock=clock))
    ends = ends_in(run)

    assert (status, fleet_listed(vast)) == (0, [5555, 6000])
    assert PACED.lost_copy_s <= clock.waited_s < PACED.lost_copy_s + PACED.retry_s
    assert ends["tail"] == ("pulls", f"to the Wed 18 Nov, 18:41 UTC pull, in <run>/{pulled_into[-1]}")
    assert [ends[role][0] for role in ("head", "body-1")] == ["records", "records"]
    assert (
        "the tail's box ended through its provider, its records home to the Wed 18 Nov, 18:41 UTC pull, in "
        f"{run}/{pulled_into[-1]}" in capsys.readouterr().err
    )


@pytest.mark.model
@pytest.mark.assertion("DOWN-2")
@pytest.mark.parametrize(
    ("name", "fault", "earlier", "last_look", "ended"),
    [
        ("b1", ("drop", "ring/export 1"), [], "", (0, [5555, 6000], REQUEST)),
        ("b1", ("drop", "python3 1"), [], "", (0, [5555, 6000], REQUEST)),
        ("b1", ("lost", "python3 1"), [], "", (0, [5555, 6000], REQUEST)),
        ("b1", ("fetch-fails", "1"), [], "", (0, [5555, 6000], REQUEST)),
        ("b1", ("fetch-cut", "1"), [], "", (0, [5555, 6000], REQUEST)),
        ("b3", ("drop", "true 1"), [MARKED_HOURS_AGO], "", (0, [5555, 6000], REQUEST)),
        ("b1", ("fetch-fails", ""), [], "true 1", (3, [5555, 6000, 7001], None)),
    ],
    ids=[
        "the-heads-scp-drops",
        "the-heads-pack-drops",
        "the-heads-pack-answer-is-lost",
        "the-heads-scp-fails-with-exit-1",
        "the-heads-scp-is-cut-mid-copy",
        "the-first-look-at-a-tail-marked-lost-hours-ago-drops",
        "the-last-look-at-a-head-whose-every-copy-fails-drops",
    ],
)
def test_one_unanswered_call_to_a_box_never_decides_its_end(served, name, fault, earlier, last_look, ended):
    """One call to a box gets no answer, and the box answers every call after it: the head's scp of its records home
    drops with ssh's 255, as in run c321, its pack drops or runs with its answer lost, or its scp fails with 1, as a
    lost link fails scp under its legacy protocol, or is cut mid-copy; or a later `down`'s first look at a tail an
    earlier command marked lost two hours ago drops; or the head answers every look while every copy of its records
    fails, as over a path that stalls bulk transfers, until the look at its window's end drops. `down` asks the box
    again on its next pass, on the fake clock, and ends the run, exit 0, the box's records home, or keeps the head
    whose copies always fail, exit 3, its records on it; no `given_up` line either way. A `down` that took the failed
    call for the box's answer would keep the head billing until its guard, exit 3, or destroy the box, records never
    copied."""
    run, vast, homes = served()
    records.append(run, runs.LOST_FILE, earlier)
    (homes[name] / fault[0]).write_text(fault[1], encoding="utf-8")
    # why: the fifth wait of 120 s is the window's last, so from it the box's `drop` fails the look `last_look` names
    clock = Paced(datetime.now(UTC), {5: lambda: (homes[name] / "drop").write_text(last_look, encoding="utf-8")})

    status = down.main([RUN], options=paced(clock))

    assert (status, fleet_listed(vast), archived(run, ROLE[name]), given_up_in(run)) == (*ended, [])


@pytest.mark.model
@pytest.mark.assertion("DOWN-2")
def test_a_lost_box_that_answers_again_holding_no_records_is_released_with_none_to_copy(served):
    """The tail, whose stages wrote no records yet, and the body stop answering ssh; the tail answers again while
    `down` waits and the body never does. `down` marks both lost, finds on its next pass that the tail holds no
    records and destroys it, gives the body's copies up once its window ends and destroys it through vast's API, exit
    0: the record names the tail released with no records to copy and the body ended in its minute pulls. A `down`
    that read every box it marked lost, or every one whose window ended, as given up would name the tail's minute
    pulls as where records end that never existed."""
    run, vast, homes = served()
    shutil.rmtree(homes["b3"] / OUT)
    for home in (homes["b2"], homes["b3"]):
        (home / "unreachable").touch()
    clock = BackOnWait(run, homes["b3"])

    status = down.main([RUN], options=msgspec.structs.replace(PACED, clock=clock))
    ends = {box["role"]: (box["end"], box["note"]) for box in json.loads((run / runs.DOWN_FILE).read_text())["boxes"]}

    assert (status, fleet_listed(vast)) == (0, [5555, 6000])
    assert (ends["tail"], ends["body-1"]) == (
        ("released", "no records to copy"),
        ("pulls", "no minute pull came home"),
    )


@pytest.mark.model
@pytest.mark.assertion("DOWN-2")
def test_a_lost_box_whose_label_reads_back_as_anothers_is_never_destroyed(served, capsys, cli_name):
    """The body's box is relabelled as a teammate's while the run is down: no provider shows it this run's, so it is
    lost and given up after its window, and the release's destroy reads its label back and leaves it alone; `down`
    exits 3 and its last line names the command to run again. A `down` that destroyed a given-up box without reading
    its label back would end another owner's box, and one that exited 0 would hide a box that may bill."""
    _, vast, _ = served()
    listed = json.loads((vast / "instances.json").read_text())
    relabelled = [{**row, "label": "teammate-train-0002"} if row["id"] == 7002 else row for row in listed]
    (vast / "instances.json").write_text(json.dumps(relabelled))

    status = down.main([RUN], options=FAST)
    said = capsys.readouterr().err.splitlines()

    assert (status, fleet_listed(vast)) == (3, [5555, 6000, 7002])
    assert said[-2:] == [
        f"failed: run {RUN} left 1 box that may still bill; rerun once its records can be copied",
        f"fix     {cli_name} down {RUN}",
    ]


@pytest.mark.model
@pytest.mark.assertion("DOWN-2")
@pytest.mark.parametrize(
    ("back", "stays", "stages", "end"),
    [
        ("b3", "b2", holds_no_records, "released"),
        ("b2", "b1", holds_no_records, "released"),
        ("b1", "b3", holds_no_records, "released"),
        ("b3", "b2", keeps_its_records, "records"),
    ],
    ids=["the-tail-held-none", "a-middle-stage-held-none", "the-head-held-none", "the-tails-records-came-home"],
)
def test_a_lost_box_released_in_its_window_is_never_given_up_by_a_later_down(served, back, stays, stages, end):
    """Two boxes stop answering: `back`, and `stays`, whose label reads back as a teammate's, so the run holds it for
    good. `back` answers at the first wait and is released, its records copied home or none to copy, and the first
    `down` exits 3 with `stays` kept. A second `down` two hours later, past `back`'s window, exits 3 the same way,
    leaves `back`'s end as it was and writes no `given_up` line for it. A `down` that gave up every box of the ring
    whose window had ended on its first pass would name `back`'s minute pulls as where records end that came home or
    never existed."""
    run, vast, homes = served()
    stages(homes, back)
    unreachable(homes, back)
    provider_row(vast, stays, label="teammate-train-0002")
    start = datetime.now(UTC)

    first = down.main([RUN], options=paced(Paced(start, {1: lambda: answers(homes, back)})))
    first_end = ends_in(run)[ROLE[back]][0]
    second = down.main([RUN], options=paced(Paced(start + LATER)))

    assert (first, first_end) == (3, end)
    assert (second, ends_in(run)[ROLE[back]][0], ROLE[back] in given_up_in(run)) == (3, end, False)


@pytest.mark.model
@pytest.mark.assertion("DOWN-2")
def test_a_down_cut_short_and_run_again_gives_up_only_the_box_whose_copies_are_still_owed(served):
    """The tail, which holds no records, and the body stop answering. The first `down` releases the tail when it
    answers at the first wait and is cut short at the second, a crash or a Ctrl-C, the body still lost and no record
    written. `down` run again two hours later ends the run, exit 0: the tail released with none to copy and no
    `given_up` line for it, and the body's copies given up, its one line, its end its minute pulls, of which none came
    home. A `down` that gave up every box of the ring whose window had ended would name the tail's minute pulls, and
    one that gave up nothing on its first pass would leave the body billing."""
    run, _, homes = served()
    holds_no_records(homes, "b3")
    unreachable(homes, "b3")
    unreachable(homes, "b2")
    start = datetime.now(UTC)
    with pytest.raises(Cut, match="Ctrl-C"):
        down.main([RUN], options=paced(Paced(start, {1: lambda: answers(homes, "b3"), 2: cut})))

    status = down.main([RUN], options=paced(Paced(start + LATER)))
    ends = ends_in(run)

    assert (status, ends["tail"], ends["body-1"], given_up_in(run)) == (0, NONE_TO_COPY, NO_PULL, ["body-1"])


@pytest.mark.model
@pytest.mark.assertion("DOWN-2")
@pytest.mark.parametrize(
    ("ended_by", "tail", "line", "said"),
    [
        (released_by_placement, NONE_TO_COPY, False, "no records to copy"),
        (pulled_then_released_by_placement, TO_THE_PULL, False, "records home"),
        (destroyed_by_its_guard, NO_PULL, True, NOT_COPIED),
        (destroyed_by_its_guard_vast_answering_404, NO_PULL, True, NOT_COPIED),
    ],
    ids=["by-placements-release", "by-placements-release-after-its-pull", "by-its-guard", "by-its-guard-vast-404"],
)
def test_a_lost_box_another_command_ended_is_given_up_only_while_the_run_holds_it(
    served, capsys, ended_by, tail, line, said
):
    """No box's stages wrote records. The run's own command marked the tail lost, and the tail then ended by a route
    outside `down`; `down` two hours later ends the run, exit 0. Placement's release proved the tail gone, so the run
    no longer holds it: no `given_up` line, and its end released with none to copy, or, when its last minute pull came
    home first, its minute pulls and their folder, the run's line then reading its records home. Its guard's destroy
    left the run's ownership log holding it, and vast answers a read of it by its id with no record or with HTTP 404:
    its copies are given up, its one line, its end its minute pulls, of which none came home, the run's line saying so
    and that its box ended before they could be copied. A `down` that gave up a box the run no longer held would name
    minute pulls for a box placement had released; one that let placement's release hide a pull that came home would
    say the tail had no records to copy; one that took a box its provider no longer lists as released would hide that
    its records were never copied; one that took vast's 404 for a failed read would keep the tail for good, exit 3;
    and a line that took a pull for no records, or a given-up box's for home or none to copy, would mislead users."""
    run, vast, homes = served()
    for name in NAMES:
        holds_no_records(homes, name)
    start = datetime.now(UTC)
    runs.Windows(run, PACED.lost_copy_s, FakeClock(start_wall=start)).mark("tail", "its ssh didn't answer (exit 255)")
    ended_by(run, vast)

    status = down.main([RUN], options=paced(Paced(start + LATER)))

    assert (status, ends_in(run)["tail"], "tail" in given_up_in(run)) == (0, tail, line)
    assert f"run {RUN}: 3 of 3 boxes gone, {said}" in capsys.readouterr().err


@pytest.mark.model
@pytest.mark.assertion("DOWN-2")
@pytest.mark.parametrize(
    ("stages", "fault", "cleared", "tail"),
    [
        (holds_no_records, {"destroy_fails": True}, {"destroy_fails": None}, ("released", None)),
        (holds_no_records, {"undying": True}, {"gone": True}, ("released", None)),
        (keeps_its_records, {"destroy_fails": True}, {"destroy_fails": None}, ("records", REQUEST)),
    ],
    ids=["held-none-its-destroy-failed", "held-none-its-destroy-unproven", "records-home-its-destroy-failed"],
)
def test_a_lost_box_whose_copies_settled_is_never_given_up_by_a_later_down_once_its_destroy_is_proven(
    served, stages, fault, cleared, tail
):
    """The tail stops answering; it answers at the first wait and its pack, its processes stopped, proves it holds no
    records, or its records come home proven, but its destroy fails, the API down, or isn't proven, the instance still
    listed, so the first `down` exits 3 with the tail kept. With its provider well again, the API back or the instance
    dropped, a second `down` two hours later, past the tail's window, ends the run, exit 0: the tail released with none
    to copy, or its end its records with its request line in them, and no `given_up` line for it. A `down` that kept
    the proof of no records in its own memory alone, or took records home for copies still owed, would give the tail's
    copies up on the second run and name its minute pulls."""
    run, vast, homes = served()
    stages(homes, "b3")
    unreachable(homes, "b3")
    provider_row(vast, "b3", **fault)
    start = datetime.now(UTC)

    first = down.main([RUN], options=paced(Paced(start, {1: lambda: answers(homes, "b3")})))
    first_end = ends_in(run)["tail"][0]
    provider_row(vast, "b3", **cleared)
    second = down.main([RUN], options=paced(Paced(start + LATER)))

    assert (first, first_end) == (3, "kept")
    assert (second, ends_in(run)["tail"][0], archived(run, "tail"), "tail" in given_up_in(run)) == (0, *tail, False)


@pytest.mark.model
@pytest.mark.assertion("DOWN-2")
@pytest.mark.parametrize("fault", ["fetch-fails", "fetch-garbled"], ids=["its-scp-fails", "its-copy-comes-garbled"])
def test_a_box_proven_to_hold_no_records_that_then_writes_some_stays_while_their_copy_fails(served, fault):
    """The tail, which holds no records, stops answering, its last minute pull home at 18:41 UTC; it answers at the
    first wait and its pack proves it holds none, but its destroy fails, so `down` keeps it, exit 3. Then its stages
    write a request line, as a part the run's session sends them does, and every copy off it fails from then on, its
    scp failing or each copy left in its attempt's folder with a manifest byte that isn't UTF-8. A second `down` four
    minutes into the tail's window, the API back, packs those records and fails to copy them on every pass, and once
    the window ends the tail still answers, so `down` keeps it, exit 3, with no `given_up` line. A `down` that let the
    proof of no records stand once a pack found records would destroy the tail as holding none, records it never
    copied; one that put a copy it can't prove in the tail's folder would name records home that never came home
    whole; one that gave up a box that still answers once its window ended would destroy it with its records never
    copied; and one that raised on the byte would end no box."""
    run, vast, homes = served()
    holds_no_records(homes, "b3")
    lose_tail(run, homes)
    provider_row(vast, "b3", destroy_fails=True)
    start = datetime.now(UTC)

    first = down.main([RUN], options=paced(Paced(start, {1: lambda: answers(homes, "b3")})))
    writes_records_it_cant_send(homes, "b3", fault)
    provider_row(vast, "b3", destroy_fails=None)
    second = down.main([RUN], options=paced(Paced(start + WITHIN)))

    assert (first, second, ends_in(run)["tail"][0], given_up_in(run)) == (3, 3, "kept", [])


@pytest.mark.model
@pytest.mark.assertion("DOWN-2")
@pytest.mark.parametrize(
    ("before", "at_its_end"),
    [(an_outage, an_outage), (tail_lost, back_in_an_outage)],
    ids=["an-outage-from-the-start", "the-lost-tail-back-in-an-outage"],
)
def test_a_failed_owner_read_gives_no_box_up_and_every_copy_comes_home_once_it_reads(served, before, at_its_end):
    """vast's API fails every call from the start while every box answers ssh, or the tail stops answering, is marked
    lost, and answers again as the API starts to fail at the fifth wait, when its window ends. `down` gives no box up:
    a failed owner read marks none lost, and a lost box whose owner can't be read when its window ends stays
    unreached, so `down` exits 3. Run again two hours later with the API back, it ends the run, exit 0, every box's
    records copied home before its destroy and no `given_up` line ever written. A `down` that took a failed owner read
    for a box that doesn't answer would mark every box lost and give their copies up once the window ended, and one
    that gave up a box whose window had ended without reading whether it answers then would destroy the tail, its
    records never copied, once the API came back."""
    run, vast, homes = served()
    before(vast, homes)
    start = datetime.now(UTC)

    first = down.main([RUN], options=paced(Paced(start, {5: lambda: at_its_end(vast, homes)})))
    (vast / "api-fails").unlink(missing_ok=True)
    second = down.main([RUN], options=paced(Paced(start + LATER)))
    copies = [archived(run, role) for role in ROLE.values()]

    assert (first, second, copies, given_up_in(run)) == (3, 0, [REQUEST] * 3, [])


@pytest.mark.model
@pytest.mark.assertion("DOWN-2")
@pytest.mark.parametrize(
    ("crashed", "statuses"),
    [(set_aside_then_died, [0, 9]), (two_proven_then_died, [9, 9]), (proven_then_garbled, [9, 0])],
    ids=["the-earlier-copy-set-aside", "two-copies-never-renamed-in", "a-later-copy-garbled"],
)
def test_a_copy_a_crash_left_in_its_attempts_folder_is_put_in_place_and_never_given_up(served, crashed, statuses):
    """The tail was marked lost and copies of its records were proven, the later one a request more, but a crash left
    the later one in its attempt's folder: after the process copying it set the earlier copy aside there, or with the
    earlier copy left unrenamed in its own attempt's folder by an earlier crash. Or a crash left the one proven copy
    there, and a later copy, a request more, came back with a byte that isn't UTF-8 in its manifest. `down` two hours
    later, past the tail's window, puts the newest copy that proves whole in the tail's folder and ends the run, exit
    0: the tail's end its records, both requests in them, and no `given_up` line for it. A `down` that read the tail's
    folder alone would give its copies up and name its minute pulls with a copy proven whole on the laptop; one that
    put back the copy set aside, or the earlier attempt's, would drop the later request; one that put back the garbled
    copy would name records it never proved; and one that raised on its byte would end no box."""
    run, _, homes = served()
    start = datetime.now(UTC)
    runs.Windows(run, PACED.lost_copy_s, FakeClock(start_wall=start)).mark("tail", "its ssh didn't answer (exit 255)")
    died = crashed(run, homes)

    status = down.main([RUN], options=paced(Paced(start + LATER)))
    ends = ends_in(run)

    assert (died, status, ends["tail"][0], archived(run, "tail"), given_up_in(run)) == (
        statuses,
        0,
        "records",
        TWO_REQUESTS,
        [],
    )


@pytest.mark.model
@pytest.mark.assertion("DOWN-2")
@pytest.mark.parametrize("before", [[], [GAVE_UP]], ids=["marked-lost", "given-up-first"])
@pytest.mark.parametrize(
    ("stages", "died_at", "entry", "tail"),
    [
        (keeps_its_records, "tail", "tail", ("records", REQUEST)),
        (keeps_its_records, "proven", "tail", ("records", REQUEST)),
        (holds_no_records, "tail.none", "tail.none", ("released", None)),
    ],
    ids=["its-copy-renamed-in", "its-copy-proven", "its-record-of-none-made"],
)
def test_a_box_whose_preservation_died_before_its_flush_is_destroyed_once_its_results_folder_is_on_the_disk(
    served, disk_order, before, stages, died_at, entry, tail
):
    """Placement's release ended the head and the body, and the tail, the run's last box, was marked lost, its copies
    given up too when `before` holds that line, as a `down` whose destroy of the tail failed leaves them; it answered
    again, and the process preserving it died the instant its proven copy was renamed into the results folder, or
    proven before any rename, or its record of no records was made there, before any was flushed. `down` two hours
    later writes no `given_up` line, since the copies read settled, and destroys the tail unreached, exit 0, its end
    its records or released with none to copy, but only once the results folder holding that entry, the proven copy
    put there first, is flushed to the disk itself. A `down` that destroyed the tail on the entry as the system showed
    it, or never read again the copies of a box given up before, would let a power loss after the destroy take the
    entry or the proven copy, the records with it when the box held the only other copy."""
    run, _, homes = served()
    stages(homes, "b3")
    start = datetime.now(UTC)
    release_keeping(run, "b3")
    runs.Windows(run, PACED.lost_copy_s, FakeClock(start_wall=start)).mark("tail", "its ssh didn't answer (exit 255)")
    records.append(run, runs.LOST_FILE, before)
    lines = given_up_in(run)
    died = crashing(run, died_at)

    status = down.main([RUN], options=paced(Paced(start + LATER)))
    flushed = disk_order.entry_on_disk_before_destroy(run / runs.RING / "results" / entry, INSTANCE["b3"])

    assert (died, status, ends_in(run)["tail"][0], archived(run, "tail"), given_up_in(run), flushed) == (
        9,
        0,
        *tail,
        lines,
        True,
    )


@pytest.mark.model
@pytest.mark.assertion("DOWN-2")
@pytest.mark.parametrize(
    ("pulled", "tail"),
    [(no_pull_came_home, NONE_TO_COPY), (pull_came_home, TO_THE_PULL)],
    ids=["none-of-its-pulls-came-home", "its-last-pull-came-home"],
)
def test_a_box_proven_to_hold_no_records_after_its_copies_were_given_up_reads_its_pulls_only_if_one_came_home(
    served, pulled, tail
):
    """The run's own command gave the tail's copies up and died before destroying it, with none of its minute pulls
    home or with its last one home at 18:41 UTC, and the laptop's clock was then set back two hours, so `down` reads
    the tail's window as open and reaches the tail once more: it answers holding no records and is released, exit 0,
    its end released with no records to copy, or its minute pulls and their folder once the pull came home. A record
    that read the `given_up` line over the proof that the tail held none would name minute pulls that never came
    home, and one that let the proof hide the pull would say the tail had no records to copy while the run folder
    holds them."""
    run, _, homes = served()
    given_up_by_a_dead_command(run, homes)
    pulled(run)
    answers(homes, "b3")
    holds_no_records(homes, "b3")

    status = down.main([RUN], options=paced(Paced(datetime.now(UTC) - 2 * HOUR)))

    assert (status, ends_in(run)["tail"]) == (0, tail)


@pytest.mark.model
@pytest.mark.assertion("DOWN-2")
def test_a_release_refused_between_passes_never_gives_up_a_box_released_before(served, monkeypatch):
    """The tail, which holds no records, and the body stop answering; the tail answers at the first wait and is
    released with none to copy. Before the fifth pass the release refuses, the vast key gone from the environment, so
    that pass keeps every box of the ring, the released tail among them; the key is back before the sixth, by which
    both windows have ended. `down` ends the run, exit 0: the tail still released with none to copy and no `given_up`
    line for it, and the body ended in its minute pulls. A `down` that gave up each box a pass kept would name the
    tail's minute pulls."""
    run, _, homes = served()
    holds_no_records(homes, "b3")
    unreachable(homes, "b3")
    unreachable(homes, "b2")
    actions = {
        1: lambda: answers(homes, "b3"),
        4: lambda: monkeypatch.delenv("VAST_API_KEY"),
        5: lambda: monkeypatch.setenv("VAST_API_KEY", "stand-in"),
    }

    status = down.main([RUN], options=paced(Paced(datetime.now(UTC), actions)))
    ends = ends_in(run)

    assert (status, ends["tail"], ends["body-1"], "tail" in given_up_in(run)) == (0, NONE_TO_COPY, NO_PULL, False)


@pytest.mark.model
@pytest.mark.assertion("DOWN-2")
def test_a_place_release_while_down_holds_the_run_is_refused_and_ends_no_box(served):
    """The tail stops answering for good, its last minute pull home at 18:41 UTC. While `down` waits out its window,
    holding the run, the user runs `place release`: it is refused, exit 2, with the tail still listed. Once the window
    ends `down` gives the tail's copies up, its one `given_up` line, destroys it and ends the run, exit 0, its end its
    minute pulls. A release that went ahead could record the tail gone between `down`'s read of the ownership log and
    its `given_up` line, and the run's record would name minute pulls for a box placement released."""
    run, vast, homes = served()
    lose_tail(run, homes)
    tried: list[tuple[int, list[int]]] = []

    def released() -> None:
        tried.append((user_release(run), fleet_listed(vast)))

    status = down.main([RUN], options=paced(Paced(datetime.now(UTC), {1: released})))

    assert (tried, status, ends_in(run)["tail"], given_up_in(run)) == (
        [(2, [5555, 6000, INSTANCE["b3"]])],
        0,
        TO_THE_PULL,
        ["tail"],
    )


@pytest.mark.model
@pytest.mark.assertion("DOWN-2")
@pytest.mark.parametrize(
    "arrange", [lose_tail, given_up_by_a_dead_command], ids=["down-gives-it-up", "a-dead-command-gave-it-up"]
)
def test_each_given_up_line_is_on_the_disk_itself_before_its_box_is_destroyed(served, disk_order, arrange):
    """The tail stops answering for good, and `down` destroys it once its copies are given up, exit 0, its end its
    minute pulls. Whether `down` wrote the `given_up` line or found it where a command that died before flushing it
    left it, the log of lost marks is flushed to the disk itself with that line in it (F_FULLFSYNC on macOS), and the
    run folder that holds the log's entry after it, before the tail's own destroy is asked, whatever destroys of the
    other boxes come before or after it. A `down` that flushed with macOS's fsync, left the folder of a log it made
    unflushed, or destroyed on a line it never flushed would let a power loss after the destroy keep the tail's `gone`
    line and take the line that names its minute pulls, and the run's record would then read the tail released with no
    records to copy."""
    run, _, homes = served()
    arrange(run, homes)

    status = down.main([RUN], options=paced(Paced(datetime.now(UTC))))
    flushed = disk_order.on_disk_before_destroy(run / runs.LOST_FILE, INSTANCE["b3"])

    assert (status, ends_in(run)["tail"][0], flushed) == (0, "pulls", True)


@pytest.mark.model
@pytest.mark.assertion("DOWN-4")
@pytest.mark.parametrize(
    ("arrange", "expected"),
    [(as_written, (0, -15, [5555, 6000])), (an_earlier_process, (3, None, [5555, 6000, 7001, 7002, 7003]))],
    ids=["its-command-is-asked-to-end", "a-pid-the-record-doesnt-name-is-never-signalled"],
)
def test_a_live_command_is_signalled_only_when_its_holder_record_names_it(served, holding, arrange, expected):
    """A process holds the run's lock and writes the run's holder record once psutil's record of the boot time is 30 s
    stale, as a clock step during `up`'s life leaves it. With the record as it wrote it, `down` sends it SIGTERM,
    waits for the lock and ends the run; with the record naming that pid 100 s earlier in the same boot, a process
    that held the pid before it, `down` signals nothing, ends nothing and exits 3. A `down` that named a process by a
    start the clock moves would refuse the run's own command after a clock step and leave its boxes billing, or after
    the clock was set back signal a process that took a dead command's pid at its wall-clock start, and one that ended
    the boxes under a live command's lock would race that command's own teardown."""
    run, vast, _ = served()
    child = holding(run)
    arrange(run)

    status = down.main([RUN], options=FAST)
    ended = child.poll()

    assert (status, ended, fleet_listed(vast)) == expected


@pytest.mark.model
@pytest.mark.assertion("DOWN-4")
@pytest.mark.parametrize(
    ("arrange", "exit_status"),
    [(leader_runs, -signal.SIGTERM), (leader_ended, -signal.SIGKILL)],
    ids=["a-running-leader-is-stopped", "an-ended-leader-is-taken-as-stopped"],
)
def test_each_process_group_its_holder_record_names_ends_before_the_boxes(served, leader, arrange, exit_status):
    """The run's command died and left a process group of its own, as its tunnel: `down` sends the group SIGTERM while
    its leader runs as recorded, takes it as stopped once the leader has ended, and either way ends every box of the
    run, exit 0. A `down` that left the group running would keep the tunnel up after the run, and one that let a dead
    leader's read escape would stop before any box and leave the run's three billing."""
    run, vast, _ = served()
    runs.write_holder(run, groups=[leader.pid])
    arrange(leader)

    status = down.main([RUN], options=FAST)

    assert (status, leader.wait(timeout=10), fleet_listed(vast)) == (0, exit_status, [5555, 6000])


@pytest.mark.model
@pytest.mark.assertion("DOWN-1")
@pytest.mark.parametrize(
    ("arrange", "tail"),
    [
        (keep_every_box, ("records", "<run>/ring/results/tail")),
        (proven_then_released, ("records", "<run>/ring/results/tail")),
        (lose_tail, TO_THE_PULL),
    ],
    ids=["every-box-answered", "its-copy-proven-then-released", "the-tail-was-lost"],
)
def test_a_run_a_crash_cut_short_after_its_destroys_is_released_again_and_its_record_rebuilt(served, arrange, tail):
    """`down` ends the run; then the release's record and `down`'s are removed, as a crash leaves them when it falls
    after the release logged the boxes gone and before it dropped the cloud's rules and wrote its record. `down RUN`
    again runs the release, which records nothing left, and rebuilds its own record from the run folder: the head's
    and the body's records home, and the tail's records home, put in the tail's folder from the attempt's folder where
    a crash left their proven copy before placement's release ended the tail, or, once it was lost, its minute pulls
    to the 18:41 UTC pull in their folder; exit 0. A `down` that took a run holding no box as released would certify
    rules no release dropped, one that read a lost box's end from its own passes alone would name the tail released
    with no records, and one that read only the tail's folder would say the same of records proven on the laptop."""
    run, _, homes = served()
    arrange(run, homes)
    assert down.main([RUN], options=FAST) == 0
    (run / runs.DOWN_FILE).unlink()
    (run / runs.PLACE / records.RELEASE).unlink()

    status = down.main([RUN], options=FAST)
    rebuilt = json.loads((run / runs.DOWN_FILE).read_text())
    release = json.loads((run / runs.PLACE / records.RELEASE).read_text())
    ends = ends_in(run)

    assert (status, rebuilt["status"], release.get("left", {}), release["outstanding"]) == (0, 0, {}, {})
    assert [ends[role][0] for role in ("head", "body-1")] == ["records", "records"]
    assert ends["tail"] == tail


def fleet_listed(vast: Path) -> list[int]:
    """The ids the stand-in vast lists."""
    return sorted(row["id"] for row in json.loads((vast / "instances.json").read_text()))
