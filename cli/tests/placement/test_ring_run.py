"""`tools/ring-run` on a placement's ring (RINGRUN-1 to RINGRUN-4): placement's fake boxes and stand-in vast CLI
(`conftest.py`, `stand_in.py`), placement's records written as its steps write them, and the work the launcher gives
the boxes replaced by short scripts, so no box installs anything. The gate, the copies, the packing, the answers to the
tail's asks for its stages and the release are the launcher's and placement's own code.
"""

import dataclasses
import json
import math
import os
import re
import shlex
import shutil
import signal
import subprocess
import tarfile
import threading
import time
from collections.abc import Callable, Iterator
from functools import partial
from pathlib import Path

import pytest
from msgspec import structs

from pluralis.cli import ring_run, ring_teardown
from pluralis.cli.deadline import Deadline
from pluralis.cli.detached import START, named
from pluralis.cli.placement import fleet, records
from pluralis.cli.placement.records import Choice
from pluralis.cli.plan import write_plan
from pluralis.cli.provision import bundle, claimed, held
from pluralis.cli.rental import PreconditionError, copy_problems
from pluralis.cli.ring_setup import OUT
from pluralis.cli.vast import LIST_PAUSE_S, Vast
from pluralis.contracts.limits import MAX_DRAFT_LENGTH
from pluralis.engine.plugins.mimo_v2.config import MIMO_V2_TINY_ID

NAMES = ("b1", "b2", "b3")
# why: the box work of a ring that serves: the setup leaves the folders the real one leaves, and the driver records
# the keys an agent its session forwarded would hold and one request line, then fails, as a driver stopped mid-run does
SETUP = "mkdir -p ring/mailbox ring/out"
DRIVER = (
    "ssh-add -L > ring/out/agent-keys.txt; mkdir -p ring/out/main; "
    'echo \'{"id": "r1"}\' > ring/out/main/requests.jsonl; exit 1'
)


# units: seconds a test waits for a driver on a box to do what the test waits on
DRIVER_SEEN_S = 5.0
# units: seconds to an unchosen release's deadline (`due`): room to list and destroy the unchosen box first on a
# machine loaded by the whole unit lane, where the listing alone took a second once, inside the test's 2 s budget
UNCHOSEN_DEADLINE_S = 1.2


def seen(happened: Callable[[], bool]) -> bool:
    """Whether `happened` comes true within DRIVER_SEEN_S."""
    end = time.monotonic() + DRIVER_SEEN_S
    while not happened() and time.monotonic() < end:
        time.sleep(0.01)
    return happened()


def due(placed: ring_run.Placed, seconds: float) -> ring_run.Placed:
    """`placed` with the launcher's deadline `seconds` from now, unrounded. A seed's deadline is a whole second, so one
    written a second ahead is anywhere up to a second away once the launcher reads it, and the call a test hangs can
    then come after it, past the deadline, where the teardown's own calls are bounded only on their own."""
    now, clock = time.time(), time.monotonic()
    deadline = Deadline(hours=placed.seed.hours, utc=math.floor(now + seconds), monotonic=clock + seconds)
    return dataclasses.replace(placed, deadline=deadline)


def work(tmp_path: Path, setup: str = SETUP, driver: str = DRIVER) -> ring_run.Work:
    """The box work of a test: the setup and driver scripts given, and a one-line workload."""
    workload = tmp_path / "workload.jsonl"
    workload.write_text('{"id": "r1"}\n', encoding="utf-8")
    return ring_run.Work(setup=setup, driver=driver, workload=workload)


def serve(place_dir: Path, run_dir: Path, box_work: ring_run.Work) -> int:
    """The launcher on the placement in `place_dir`, its gate one connect a hop and its listings no pause apart."""
    run_dir.mkdir()
    (run_dir / "commit.bundle").write_bytes(b"bundle")
    placed = ring_run.placed_ring(place_dir)
    return ring_run.serve_and_release(placed, run_dir, box_work, "vastai", gate_connects=1, pause_s=0.0)


def kept_clocks(_: pytest.MonkeyPatch) -> None:
    """This process's clocks as they are."""


def wall_clock_back(monkeypatch: pytest.MonkeyPatch) -> None:
    """This process's wall clock an hour behind from now on, its monotonic clock as it was, as an NTP step back
    leaves a machine's clocks."""
    wall = time.time
    monkeypatch.setattr(time, "time", lambda: wall() - 3600.0)


# why: an operator's ssh configuration that forwards everything it can to every host, as a configuration written for
# a trusted development box does
FORWARDING_CONFIG = (
    "Host *\n    ForwardAgent yes\n    ForwardX11 yes\n    RemoteForward 9999 localhost:22\n"
    "    LocalForward 8888 localhost:22\n    DynamicForward 7777\n"
)


@pytest.fixture
def operator_agent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    """An ssh agent of this test's own holding one key it made, as the operator's agent holds the operator's keys, its
    socket in SSH_AUTH_SOCK for every process the launcher starts; the key's public line."""
    agent = subprocess.run(["ssh-agent", "-s"], capture_output=True, text=True, check=True)
    found = dict(re.findall(r"(SSH_AUTH_SOCK|SSH_AGENT_PID)=([^;]+);", agent.stdout))
    key = tmp_path / "operator"
    subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-C", "operator", "-f", str(key)], check=True)
    monkeypatch.setenv("SSH_AUTH_SOCK", found["SSH_AUTH_SOCK"])
    subprocess.run(["ssh-add", "-q", str(key)], capture_output=True, check=True)
    try:
        yield key.with_name("operator.pub").read_text(encoding="utf-8").strip()
    finally:
        os.kill(int(found["SSH_AGENT_PID"]), signal.SIGTERM)


def relabel(vast: Path, instance: int, label: object) -> None:
    """The stand-in provider's record of `instance` under another owner's `label`, as a relabel leaves it."""
    rows = json.loads((vast / "instances.json").read_text())
    (vast / "instances.json").write_text(
        json.dumps([row | {"label": label} if row["id"] == instance else row for row in rows])
    )


def listed(vast: Path) -> list[int]:
    """The ids the stand-in provider lists."""
    return sorted(row["id"] for row in json.loads((vast / "instances.json").read_text()))


@pytest.mark.model
@pytest.mark.assertion("RINGRUN-1")
@pytest.mark.parametrize(
    ("setup", "stall", "clock"),
    [("sleep 20", "", kept_clocks), (SETUP, "connects 30", kept_clocks), (SETUP, "connects 30", wall_clock_back)],
    ids=["a-setup-that-hangs", "a-gate-probe-that-hangs", "a-gate-probe-that-hangs-after-the-wall-clock-moves-back"],
)
def test_the_rentals_deadline_cuts_every_step_and_the_teardown_releases_every_box(
    fake_net, tmp_path, monkeypatch, setup, stall, clock
):
    """The launcher reads a deadline three quarters of a second away, and each box's setup would take twenty, or the
    gate's probe on the head's box hangs for thirty, the wall clock as it was or moved back an hour once the deadline
    was read: the setups end at the deadline with 124, or the gate's hop does and the gate fails; the driver never
    starts, and the teardown releases all three boxes, leaving another owner's, so the launcher exits 1 within
    seconds. A step bound only by its own timeout, or by a deadline read again off the wall clock, which takes the
    hour back as an hour more, would keep three boxes billing past the deadline the spend ceiling was priced over."""
    net = fake_net(list(NAMES))
    vast = tmp_path / "vast"
    placed = due(ring_run.placed_ring(net.placed(vast)), 0.75)
    (net.homes["b1"] / "stall").write_text(stall)
    run_dir = tmp_path / "ring"
    run_dir.mkdir()
    (run_dir / "commit.bundle").write_bytes(b"bundle")
    clock(monkeypatch)

    started = time.monotonic()
    box_work = work(tmp_path, setup=setup)
    status = ring_run.serve_and_release(placed, run_dir, box_work, "vastai", gate_connects=1, pause_s=0.0)
    elapsed = time.monotonic() - started
    record = json.loads((run_dir / "ring.json").read_text())

    assert (status, listed(vast), record["kept"], elapsed < 10.0) == (1, [5555], {}, True)
    assert not (net.homes["b3"] / "ring" / "out" / "driver.sh.fence").exists()


@pytest.mark.model
@pytest.mark.assertion("RINGRUN-1")
def test_a_provider_listing_in_flight_at_the_deadline_ends_there(fake_net, tmp_path):
    """The provider hangs for thirty at every listing, the unchosen release's first among them, the launcher's first
    provider call, its deadline a second away: the listing, in flight, ends at the deadline and the release ends in
    seconds, exit 3, naming vast as left with that call. The release runs alone, so no later listing waits out the
    hang. A call bound only by the provider client's own two minutes would hold every box billing past the deadline."""
    net = fake_net(list(NAMES))
    vast = tmp_path / "vast"
    placed = due(ring_run.placed_ring(net.placed(vast)), 1.0)
    (vast / "show-instances-delay-s").write_text("30")

    started = time.monotonic()
    status = ring_run.release_unchosen(placed, "vastai", pause_s=0.0)
    elapsed = time.monotonic() - started
    left = records.read(placed.place_dir, records.RELEASE, records.Released).left

    assert (status, elapsed < 5.0, list(left)) == (3, True, ["vast"])
    assert "vast's listing failed (vastai show instances: no answer within" in left["vast"]


@pytest.mark.model
@pytest.mark.assertion("RINGRUN-1")
def test_an_ownership_read_in_flight_at_the_deadline_ends_there_and_no_box_is_set_up(fake_net, tmp_path):
    """The steps' first provider call, the listing the boxes' owner reads share before the gate, hangs for thirty, its
    deadline half a second away: the read ends at the deadline and the steps fail within seconds with no box set up
    and no key made. The steps run alone, without the unchosen release before them, so the hung read is their first
    call whatever the machine's load. A read bound only by the provider client's own two minutes would hold every box
    billing past the deadline."""
    net = fake_net(list(NAMES))
    vast = tmp_path / "vast"
    placed = due(ring_run.placed_ring(net.placed(vast)), 0.5)
    (vast / "show-instances-delay-s").write_text("30 1")
    run_dir = tmp_path / "ring"
    run_dir.mkdir()

    started = time.monotonic()
    status = ring_run.serve(placed, run_dir, work(tmp_path), "vastai", gate_connects=1)
    elapsed = time.monotonic() - started

    assert (status, elapsed < 10.0) == (1, True)
    assert [name for name, home in net.homes.items() if (home / "ring" / "keys").exists()] == []


@pytest.mark.model
@pytest.mark.assertion("RINGRUN-1")
@pytest.mark.parametrize("clock", [kept_clocks, wall_clock_back], ids=["as-read", "after-the-wall-clock-moves-back"])
def test_the_unchosen_releases_listing_pause_ends_at_the_deadline(fake_net, tmp_path, monkeypatch, clock):
    """Four boxes, b4 outside the ring b1, b2 and b3, the deadline the launcher read 1.2 s away, room for the release
    to list and destroy b4 first on a loaded machine, and the wall clock as it was or moved back an hour since: the
    launcher's unchosen release, its listings the provider client's 20 s apart, destroys b4 and ends within seconds,
    b4 left outstanding as not yet proven gone, for the teardown's release to settle. A pause bound only by its own
    20 s, or a release that read the deadline again off the wall clock, would hold the ring's boxes billing past the
    deadline before the teardown began."""
    net = fake_net([*NAMES, "b4"])
    vast = tmp_path / "vast"
    placed = due(ring_run.placed_ring(net.placed(vast)), UNCHOSEN_DEADLINE_S)
    clock(monkeypatch)

    started = time.monotonic()
    status = ring_run.release_unchosen(placed, "vastai", LIST_PAUSE_S)
    elapsed = time.monotonic() - started
    released = records.read(placed.place_dir, records.RELEASE, records.Released)

    assert (status, listed(vast), elapsed < 5.0) == (3, [5555, 7001, 7002, 7003], True)
    assert (released.destroyed, list(released.outstanding)) == ([], ["7004"])
    assert "deadline has passed" in released.outstanding["7004"]


@pytest.mark.model
@pytest.mark.assertion("RINGRUN-2")
def test_a_sigterm_while_the_driver_runs_ends_the_steps_in_a_teardown_no_later_signal_cuts_short(fake_net, tmp_path):
    """The driver runs on the tail when this process gets SIGTERM, then one every 20 ms until the launcher returns:
    its steps end at the first, the teardown stops the driver, copies every box's records back and releases all three
    boxes, each later signal only noted, and the launcher returns 1 within seconds, its record ended. A launcher that
    left SIGTERM to end Python, its default, would leave the driver running and three boxes billing with no teardown;
    one whose teardown a later signal could cut short would leave some of them."""
    net = fake_net(list(NAMES))
    vast = tmp_path / "vast"
    place_dir = net.placed(vast)
    begun = net.homes["b3"] / f"{ring_run.DRIVER_PATH}.fence" / "start"
    caller, done = threading.get_ident(), threading.Event()

    def terminate() -> None:
        while not begun.exists() and not done.wait(0.01):
            continue
        while not done.is_set():
            signal.pthread_kill(caller, signal.SIGTERM)
            done.wait(0.02)

    # why: a signal the launcher's own handlers no longer take, once it returns, is only counted, so a late one never
    # ends this test's process as SIGTERM's default would
    late: list[int] = []
    previous = signal.signal(signal.SIGTERM, lambda signum, _: late.append(signum))
    helper = threading.Thread(target=terminate)
    helper.start()
    started = time.monotonic()
    try:
        status = serve(place_dir, tmp_path / "ring", work(tmp_path, driver="sleep 30"))
    finally:
        done.set()
        helper.join()
        signal.signal(signal.SIGTERM, previous)
    elapsed = time.monotonic() - started
    record = json.loads((tmp_path / "ring" / "ring.json").read_text())

    assert (status, listed(vast), record["state"], record["kept"], elapsed < 20.0) == (1, [5555], "ended", {}, True)


@pytest.mark.model
@pytest.mark.assertion("RINGRUN-2")
def test_every_boxs_records_are_proven_copied_before_its_release_and_a_box_whose_copy_fails_stays(fake_net, tmp_path):
    """Every box holds what a driver stopped mid-run leaves, the tail one request line and no archive: the teardown
    packs each box's records anyway, the tail's line arrives here inside an archive whose SHA-256 matches its
    manifest, and the head and the tail are released; the body's copy back fails, so the body stays, named in the
    release record, with why. A teardown that needed the driver's archive would destroy the evidence of a run that
    stopped; one that destroyed a box whose copy failed would lose its records."""
    net = fake_net(list(NAMES))
    vast = tmp_path / "vast"
    placed = ring_run.placed_ring(net.placed(vast))
    for home in net.homes.values():
        (home / OUT).mkdir(parents=True)
    (net.homes["b3"] / OUT / "main").mkdir()
    (net.homes["b3"] / OUT / "main" / "requests.jsonl").write_text('{"id": "r1"}\n', encoding="utf-8")
    (net.homes["b2"] / "fetch-fails").touch()
    run_dir = tmp_path / "ring"
    run_dir.mkdir()

    kept, _ = ring_teardown.teardown(placed, run_dir, "vastai", pause_s=0.0)
    released = records.read(placed.place_dir, records.RELEASE, records.Released)
    with tarfile.open(run_dir / "results" / "tail" / "records.tar.gz") as archive:
        line = archive.extractfile("out/main/requests.jsonl")
        request = line.read() if line else b""

    assert (listed(vast), released.kept, sorted(released.destroyed)) == ([5555, 7002], [7002], [7001, 7003])
    assert kept == {"body-1": "copying its records back failed (scp exit 1)"}
    assert request == b'{"id": "r1"}\n'


def typed(line: str) -> int:
    """The command `line` run as the operator types it, tools/ring-run, its listings no pause apart; its exit
    status."""
    words = shlex.split(line)
    commands = {"tools/ring-run": partial(ring_run.main, pause_s=0.0)}
    return commands[words[0]](words[1:])


@pytest.mark.model
@pytest.mark.assertion("RINGRUN-2")
def test_the_command_a_run_prints_at_its_start_copies_every_boxs_records_before_it_releases_one(
    fake_net, tmp_path, capsys
):
    """The launcher began on b1, b2 and b3, said its recovery command and stopped before its teardown, as a SIGKILL
    leaves it, the records its run left on every box, the driver's request line on the tail, nothing copied, every box
    billing; then a later choose picked b1, b2 and b4, b3 the spare. The command it printed, run as typed, copies back
    the records of the boxes the run's record names and proves them whole, b3's line inside the tail's archive, then
    releases every box of the placement, exit 0. A command that released at once, as placement's `release --all`
    does, would destroy the only copy of each box's records, and one that took its ring from the current choice would
    preserve b4, which never served, and destroy b3 with its records."""
    net = fake_net([*NAMES, "b4"])
    vast = tmp_path / "vast"
    place_dir = net.placed(vast)
    run_dir = tmp_path / "ring"
    run_dir.mkdir()
    ring_run.begun(ring_run.placed_ring(place_dir), run_dir)
    line = capsys.readouterr().out.split("if this command stops before its end, run: ")[1].splitlines()[0]
    for name in NAMES:
        (net.homes[name] / OUT).mkdir(parents=True)
    (net.homes["b3"] / OUT / "requests.jsonl").write_text('{"id": "r1"}\n', encoding="utf-8")
    chosen = records.read(place_dir, records.CHOICE, Choice)
    records.write(place_dir, records.CHOICE, structs.replace(chosen, order=["b1", "b2", "b4"], spare="b3"))

    status = typed(line)
    proven = {role: copy_problems(run_dir / "results" / role) for role in ("head", "body-1", "tail")}
    with tarfile.open(run_dir / "results" / "tail" / "records.tar.gz") as archive:
        member = archive.extractfile("out/requests.jsonl")
        request = member.read() if member else b""

    assert (status, listed(vast), proven) == (0, [5555], {"head": [], "body-1": [], "tail": []})
    assert request == b'{"id": "r1"}\n'


@pytest.mark.model
@pytest.mark.assertion("RINGRUN-2")
def test_the_teardown_command_refuses_a_run_folder_whose_record_names_another_placement(fake_net, tmp_path):
    """The run folder given holds the record of a run on another placement: the teardown command refuses, exit 2,
    before it reaches any box, every box still listed. A teardown that took the boxes such a record names would copy
    and release this placement's boxes by another run's roles."""
    net = fake_net(list(NAMES))
    vast = tmp_path / "vast"
    place_dir = net.placed(vast)
    run_dir = tmp_path / "ring"
    run_dir.mkdir()
    ring_run.begun(ring_run.placed_ring(place_dir), run_dir)
    record = json.loads((run_dir / "ring.json").read_text())
    (run_dir / "ring.json").write_text(json.dumps(record | {"placement": str(tmp_path / "elsewhere")}))

    status = ring_run.main(["teardown", "--place-dir", str(place_dir), "--run-dir", str(run_dir)], pause_s=0.0)

    assert (status, listed(vast)) == (2, [5555, 7001, 7002, 7003])


@pytest.mark.model
@pytest.mark.assertion("RINGRUN-2")
def test_the_teardown_command_reads_a_placement_whose_deadline_has_passed(fake_net, tmp_path):
    """A run's placement whose rental's deadline passed with its three boxes still held: the teardown command reads it
    anyway, finds no records on the boxes and releases all three, exit 0. A teardown refused at the deadline, as every
    step before it is, would leave the boxes billing with no command to end them."""
    net = fake_net(list(NAMES))
    vast = tmp_path / "vast"
    place_dir = net.placed(vast, seconds=-1.0)
    (tmp_path / "ring").mkdir()
    ring_run.begun(ring_run.placed_ring(place_dir, served=NAMES), tmp_path / "ring")

    status = ring_run.main(
        ["teardown", "--place-dir", str(place_dir), "--run-dir", str(tmp_path / "ring")], pause_s=0.0
    )

    assert (status, listed(vast)) == (0, [5555])


@pytest.mark.model
@pytest.mark.assertion("RINGRUN-2")
def test_every_version_of_the_runs_record_is_put_in_place_whole_and_on_the_disk(fake_net, tmp_path, disk_order):
    """A run whose unchosen release refuses a choice changed since the launcher read it ends in its teardown: the
    run's record is put in place twice, at the run's start and at its end, each version written whole beside it and
    renamed over it, its bytes on the disk itself before the rename and the folder's entry after it, before the next
    command reaches a box or the next destroy. A record written over in place could be cut short by a crash or a
    full disk mid-write, and the teardown command the run printed would then name no box."""
    net = fake_net(list(NAMES))
    place_dir = net.placed(tmp_path / "vast")
    placed = ring_run.placed_ring(place_dir)
    chosen = records.read(place_dir, records.CHOICE, Choice)
    records.write(place_dir, records.CHOICE, structs.replace(chosen, problems=["a later choose found no ring"]))
    run_dir = tmp_path / "ring"
    run_dir.mkdir()

    ring_run.serve_and_release(placed, run_dir, work(tmp_path), "vastai", gate_connects=1, pause_s=0.0)

    assert disk_order.versions(run_dir / "ring.json") == ["whole", "whole"]


@pytest.mark.model
@pytest.mark.assertion("RINGRUN-2")
def test_the_results_folder_is_on_the_disk_itself_once_a_boxs_copy_is_proven(fake_net, tmp_path, disk_order):
    """The tail's box holds its run's records; its preservation, the teardown's first, makes the run's results folder
    for the copy back and proves the copy whole, so the teardown may destroy the box: by then the run folder holding
    results was flushed after results was made. Copies whose own files and folders are flushed, under a results
    folder whose entry is not, could vanish in a power loss with the boxes that held the only other copies."""
    net = fake_net(list(NAMES))
    placed = ring_run.placed_ring(net.placed(tmp_path / "vast"))
    (net.homes["b3"] / OUT).mkdir(parents=True)
    (net.homes["b3"] / OUT / "requests.jsonl").write_text('{"id": "r1"}\n', encoding="utf-8")
    run_dir = tmp_path / "ring"
    run_dir.mkdir()

    why = ring_teardown.preserve(placed.boxes["tail"], run_dir)

    assert (why, disk_order.lost([run_dir / "results"])) == (None, [])


@pytest.mark.model
@pytest.mark.assertion("RINGRUN-2")
def test_a_results_folder_a_teardown_left_unflushed_is_flushed_in_before_its_copy_is_proven(
    fake_net, tmp_path, disk_order
):
    """A teardown made the run's results folder and stopped before it flushed the run folder that holds it, as a crash
    between the two leaves it; the next preservation of the tail, finding the folder made, flushes the run folder
    before the copy it proves lets the box go. A preservation that took a folder it found for one on the disk would
    let a power loss take the results after the box was destroyed."""
    net = fake_net(list(NAMES))
    placed = ring_run.placed_ring(net.placed(tmp_path / "vast"))
    (net.homes["b3"] / OUT).mkdir(parents=True)
    (net.homes["b3"] / OUT / "requests.jsonl").write_text('{"id": "r1"}\n', encoding="utf-8")
    run_dir = tmp_path / "ring"
    run_dir.mkdir()
    (run_dir / "results").mkdir()

    why = ring_teardown.preserve(placed.boxes["tail"], run_dir)

    assert (why, disk_order.lost([run_dir / "results"])) == (None, [])


@pytest.mark.model
@pytest.mark.assertion("RINGRUN-2")
def test_the_teardown_command_run_again_after_a_copy_cut_short_ends_every_box(fake_net, tmp_path, capsys):
    """The launcher began and stopped before its teardown, records on every box, the tail's request line among them.
    Its command, run as typed, releases the head and the body, whose copies it proved, but the tail's copy back is cut
    short, part of its archive here, so the tail stays, exit 3. Run again once the connection is back, the command
    copies the tail's records again, proves them whole at the tail's folder, the line inside, and releases it, exit
    0, not counting the head and the body, gone since the first run, as kept; the placement's record of the run stands
    until that second teardown, which leaves no box, clears it. A retry that copied into the folder the
    cut copy left would keep proving the cut copy and the tail would bill on; one that counted boxes gone since as
    kept would exit 3 with nothing left to end."""
    net = fake_net(list(NAMES))
    vast = tmp_path / "vast"
    place_dir = net.placed(vast)
    run_dir = tmp_path / "ring"
    run_dir.mkdir()
    ring_run.begun(ring_run.placed_ring(place_dir), run_dir)
    line = capsys.readouterr().out.split("if this command stops before its end, run: ")[1].splitlines()[0]
    for home in net.homes.values():
        (home / OUT).mkdir(parents=True)
    (net.homes["b3"] / OUT / "requests.jsonl").write_text('{"id": "r1"}\n', encoding="utf-8")
    (net.homes["b3"] / "fetch-cut").touch()
    cut = (typed(line), listed(vast), (place_dir / "ring-run.json").exists())
    (net.homes["b3"] / "fetch-cut").unlink()

    status = typed(line)
    with tarfile.open(run_dir / "results" / "tail" / "records.tar.gz") as archive:
        member = archive.extractfile("out/requests.jsonl")
        request = member.read() if member else b""

    assert (cut, status, listed(vast), (place_dir / "ring-run.json").exists()) == (
        (3, [5555, 7003], True),
        0,
        [5555],
        False,
    )
    assert (copy_problems(run_dir / "results" / "tail"), request) == ([], b'{"id": "r1"}\n')


@pytest.mark.model
@pytest.mark.assertion("RINGRUN-2")
def test_a_failure_while_copying_back_keeps_every_box_not_yet_proven(fake_net, tmp_path):
    """Every box holds records and the copy back raises before any is proven (the results folder cannot be made):
    each box is kept with the error as its reason, and the release keeps all three, destroying none. The teardown runs
    alone, on the records a run leaves. A teardown that released on any exit would destroy records nobody copied."""
    net = fake_net(list(NAMES))
    vast = tmp_path / "vast"
    placed = ring_run.placed_ring(net.placed(vast))
    for home in net.homes.values():
        (home / OUT).mkdir(parents=True)
    run_dir = tmp_path / "ring"
    run_dir.mkdir()
    (run_dir / "results").write_text("a file where the results folder goes")

    kept, release_status = ring_teardown.teardown(placed, run_dir, "vastai", pause_s=0.0)
    released = records.read(placed.place_dir, records.RELEASE, records.Released)

    assert (release_status, listed(vast), sorted(released.kept), released.destroyed) == (
        0,
        [5555, 7001, 7002, 7003],
        [7001, 7002, 7003],
        [],
    )
    assert [why.startswith("its teardown raised FileExistsError") for why in kept.values()] == [True, True, True]


@pytest.mark.model
@pytest.mark.assertion("RINGRUN-2")
@pytest.mark.assertion("RINGRUN-3")
def test_no_box_holds_a_private_key_and_no_session_forwards_the_operators_credentials(
    fake_net, tmp_path, operator_agent, monkeypatch
):
    """While the operator's ssh configuration forwards an agent, an X11 display and three ports to every host, a run
    whose driver records the keys its session's agent holds ends with no private key on any box, nothing attached
    through the provider's API, and no session to a box, the launcher's looks at the tail's mailbox among them,
    forwarding any of them, so the driver's session carries no agent while the operator's holds a key. A launcher that
    made a key on a box, attached one to an instance, or left an agent's or a port's forwarding to the operator's
    configuration would hand a box a root credential, or a way back into this machine, it was never to hold."""
    net = fake_net(list(NAMES))
    vast = tmp_path / "vast"
    placed = ring_run.placed_ring(net.placed(vast))
    config = tmp_path / "ssh_config"
    config.write_text(FORWARDING_CONFIG, encoding="utf-8")
    monkeypatch.setenv("STAND_IN_SSH_CONFIG", str(config))
    held = subprocess.run(["ssh-add", "-L"], capture_output=True, text=True, check=False).stdout.strip()
    run_dir = tmp_path / "ring"
    run_dir.mkdir()
    (run_dir / "commit.bundle").write_bytes(b"bundle")

    ring_run.serve(placed, run_dir, work(tmp_path), "vastai", gate_connects=1)
    agent = (net.homes["b3"] / "ring" / "out" / "agent-keys.txt").read_text()
    files = [path for home in net.homes.values() for path in home.rglob("*") if path.is_file()]
    forwarded = set((net.homes["b1"].parent / "forwarded.log").read_text().splitlines())

    assert (held, agent, forwarded) == (operator_agent, "", {""})
    assert ([path for path in files if b"PRIVATE KEY" in path.read_bytes()], (vast / "attached").exists()) == (
        [],
        False,
    )


@pytest.mark.model
@pytest.mark.assertion("RINGRUN-3")
def test_a_box_another_owner_relabelled_gets_no_setup_and_no_key_and_is_left_alone(fake_net, tmp_path):
    """The provider shows the body's instance under another owner's label once the launcher has read the placement:
    no box is gated or set up, no key is attached, the release leaves the body alone, and the launcher exits 3 with
    the body still listed. A launcher that trusted the placement's records would run commands on a box another owner
    holds and give it a root credential."""
    net = fake_net(list(NAMES))
    vast = tmp_path / "vast"
    place_dir = net.placed(vast)
    relabel(vast, 7002, net.other["label"])

    status = serve(place_dir, tmp_path / "ring", work(tmp_path))

    assert (status, listed(vast), (vast / "attached").exists()) == (3, [5555, 7002], False)
    assert not (place_dir / records.GATES).exists()
    assert [name for name, home in net.homes.items() if (home / "ring").exists()] == []


def group_runs(group: int) -> bool:
    """Whether a process of the process group `group` still runs, zombies aside, on this machine, where every fake
    box's processes run."""
    listed = subprocess.run(["/bin/ps", "-A", "-o", "pgid=,stat="], capture_output=True, text=True, check=True).stdout
    return any(int(pgid) == group and not stat.startswith("Z") for pgid, stat in map(str.split, listed.splitlines()))


@pytest.mark.model
@pytest.mark.assertion("RINGRUN-3")
def test_the_teardown_sends_no_command_to_a_box_another_owner_holds(fake_net, tmp_path):
    """The body's instance carries another owner's label while its old key still works, and its records folder holds
    that owner's detached script, still running, beside a file of theirs: the launcher sets nothing up, and its
    teardown reads the body's label before any command and sends it none, so the script runs on, no stop barrier and
    no archive appear on the body, and the body stays, listed and kept by name, while the head and the tail are
    released, exit 3. A teardown that stopped and packed before it read the label would end another owner's work and
    take its records."""
    net = fake_net(list(NAMES))
    vast = tmp_path / "vast"
    place_dir = net.placed(vast)
    body = net.homes["b2"]
    (body / "ring" / "out").mkdir(parents=True)
    (body / "ring" / "out" / "theirs.txt").write_text("their record\n", encoding="utf-8")
    (body / "ring" / "out" / "theirs.sh").write_text("sleep 60\n", encoding="utf-8")
    box = fleet.box_of(net.candidates["b2"], place_dir)
    assert box.ssh(named(START, "ring/out/theirs.sh"), timeout_s=10.0) == 0
    marker = body / "ring" / "out" / "theirs.sh.fence" / "start"
    assert seen(marker.exists)
    group = int(marker.read_text(encoding="utf-8").splitlines()[0])
    relabel(vast, 7002, net.other["label"])
    try:
        status = serve(place_dir, tmp_path / "ring", work(tmp_path))
        runs = group_runs(group)
    finally:
        if group_runs(group):
            os.killpg(group, signal.SIGKILL)
    record = json.loads((tmp_path / "ring" / "ring.json").read_text())

    assert (status, listed(vast), runs) == (3, [5555, 7002], True)
    assert sorted(path.name for path in (body / "ring").iterdir()) == ["out"]
    assert sorted(path.name for path in (body / "ring" / "out").iterdir()) == [
        "theirs.sh",
        "theirs.sh.fence",
        "theirs.sh.log",
        "theirs.txt",
    ]
    assert record["kept"]["body-1"].startswith(f"instance 7002 carries the label {net.other['label']!r}")


@pytest.mark.model
@pytest.mark.assertion("RINGRUN-3")
def test_a_box_relabelled_while_the_gate_ran_gets_no_setup(fake_net, tmp_path, capsys):
    """The body's instance is relabelled to another owner's after the ring's owners were read and while its hops were
    gated, its ssh still answering: the body's setup sends it neither the bundle nor the setup script and runs nothing
    there, exit 1, the label it carries said. A setup that trusted the owners as read before the gate would write
    files and run commands as root on another owner's box."""
    net = fake_net(list(NAMES))
    vast = tmp_path / "vast"
    placed = ring_run.placed_ring(net.placed(vast))
    run_dir = tmp_path / "ring"
    run_dir.mkdir()
    (run_dir / ring_run.BUNDLE_FILE).write_bytes(b"bundle")
    (run_dir / ring_run.SETUP_FILE).write_text("touch set-up\n", encoding="utf-8")
    relabel(vast, 7002, net.other["label"])
    body = net.homes["b2"]

    providers = ring_teardown.ring_providers(placed.seed, Vast(cli="vastai", deadline=placed.deadline))
    status = ring_run.set_up(placed.boxes["body-1"], run_dir, placed.deadline, providers)
    files = [(body / name).exists() for name in (ring_run.BUNDLE_FILE, ring_run.SETUP_FILE, "set-up")]

    assert (status, files, str(net.other["label"]) in capsys.readouterr().out) == (1, [False, False, False], True)


@pytest.mark.model
@pytest.mark.assertion("RINGRUN-3")
def test_a_tail_relabelled_after_its_setup_gets_no_work(fake_net, tmp_path):
    """The tail's instance is relabelled to another owner's once the boxes were set up, its ssh still answering: the
    driver's step sends it no plan, workload or driver and fails. A step that trusted the tail's owner as read before
    the setup would hand another owner's box the run's work, and its asks for the stages before it."""
    net = fake_net(list(NAMES))
    vast = tmp_path / "vast"
    placed = ring_run.placed_ring(net.placed(vast))
    tail = net.homes["b3"]
    for folder in ("ring/mailbox", "ring/out"):
        (tail / folder).mkdir(parents=True)
    run_dir = tmp_path / "ring"
    run_dir.mkdir()
    (run_dir / "plan.json").write_text("{}", encoding="utf-8")
    (run_dir / "driver.sh").write_text("exit 0\n", encoding="utf-8")
    relabel(vast, 7003, net.other["label"])

    status = ring_run.drive(placed, run_dir, work(tmp_path).workload, Vast(cli="vastai", deadline=placed.deadline))

    assert status == 1
    assert ((tail / "ring/plan.json").exists(), (tail / "ring/out/driver.sh").exists()) == (False, False)


# why: an ask for the run r1's stages, as the tail's driver writes it (`mailbox.MailboxLaunch`)
ASK = b'{"run_id": "r1"}\n'


@pytest.mark.model
@pytest.mark.assertion("RINGRUN-3")
@pytest.mark.assertion("MAILBOX-1")
@pytest.mark.parametrize(
    ("relabelled", "asked", "answer", "expected"),
    [
        pytest.param(True, ("start.json", ASK), "started.json", "the body-1's box instance 7002 carries", id="theirs"),
        pytest.param(False, ("start.json", b"not json"), "started.json", "its start.json is no StartAsk", id="no-ask"),
        pytest.param(
            False, ("start.json", b'{"run_id": "../r1"}'), "started.json", "is no StartAsk", id="a-run-id-climbing-out"
        ),
        pytest.param(
            False, ("start.json", b'{"run_id": "r\xff1"}'), "started.json", "is no StartAsk", id="a-byte-not-utf-8"
        ),
        pytest.param(
            False,
            ("start.json", b'{"run_id": "r1", "nsys_nodes": ["b9"], "nsys_delay_s": 1, "nsys_duration_s": 1}'),
            "started.json",
            "it names no stage of this ring for a capture: ['b9']",
            id="a-capture-of-no-stage",
        ),
        pytest.param(
            False, ("manifest.json", b"{}"), "delivered.json", "no stage of this ring is held here", id="never-started"
        ),
        pytest.param(False, ("close.json", b"{}"), "closed.json", "no stage of this ring is held here", id="no-close"),
        pytest.param(
            True,
            ("replay.json", b'{"run_id": "r1", "node_id": "body-1"}'),
            "replayed.json",
            "the body-1's box instance 7002 carries",
            id="a-replay-on-theirs",
        ),
    ],
)
def test_an_ask_the_laptop_cant_serve_is_answered_with_why_and_starts_no_stage(
    fake_net, tmp_path, relabelled, asked, answer, expected
):
    """The tail's mailbox holds an ask once the boxes were set up: for the run's stages, or a replay on the body's box,
    while the body's instance has been relabelled to another owner's, or one that isn't an ask, holds a byte that isn't
    UTF-8 in a string, names a run id climbing out of its folder, or asks a capture of a stage the ring lacks, or a
    manifest or a close for stages this machine never started. One look at the mailbox answers it in the ask's folder,
    naming why, and starts no stage on any box and sends no replay. A launcher that read no owner just before a start
    or a replay would run the run's stage or its replay as root on another owner's box; one that trusted the tail's
    file would build a box's paths and the engine's flags from it, one whose decode raised on a byte that isn't UTF-8
    would stop answering every ask, and one that took a manifest or a close for stages it doesn't hold would leave the
    driver waiting out its bound."""
    net = fake_net(list(NAMES))
    vast = tmp_path / "vast"
    placed = ring_run.placed_ring(net.placed(vast))
    mailbox_dir = net.homes["b3"] / "ring" / "mailbox"
    run_dir = tmp_path / "ring"
    run_dir.mkdir()
    write_plan(structs.replace(ring_run.plan_of(placed), mailbox=str(mailbox_dir)), run_dir / "plan.json")
    (mailbox_dir / "r1").mkdir(parents=True)
    name, data = asked
    (mailbox_dir / "r1" / name).write_bytes(data)
    if relabelled:
        relabel(vast, 7002, net.other["label"])

    ring_run.launcher_of(placed, run_dir, Vast(cli="vastai", deadline=placed.deadline), run_dir).tick()
    answered = (mailbox_dir / "r1" / answer).read_text(encoding="utf-8")

    made = [(run_dir / name).exists() for name in ("stages", "replays")]
    assert (expected in answered, made) == (True, [False, False])


@pytest.mark.model
@pytest.mark.assertion("RINGRUN-2")
def test_a_step_refused_after_the_run_began_exits_with_what_its_teardown_left(fake_net, tmp_path):
    """Once the launcher has read the placement, a later choose records a failed choice, so the unchosen release, the
    first step to read the choice again, refuses, and the provider fails the body's destroy: the launcher returns 3,
    the box-left status, with the body still listed and the head and the tail released. A launcher that let the
    refusal reach the operator as nothing rented would hide a box that still bills."""
    net = fake_net(list(NAMES))
    vast = tmp_path / "vast"
    place_dir = net.placed(vast)
    rows = json.loads((vast / "instances.json").read_text())
    (vast / "instances.json").write_text(
        json.dumps([r | {"destroy_fails": True} if r["id"] == 7002 else r for r in rows])
    )
    run_dir = tmp_path / "ring"
    run_dir.mkdir()
    (run_dir / "commit.bundle").write_bytes(b"bundle")
    placed = ring_run.placed_ring(place_dir)
    chosen = records.read(place_dir, records.CHOICE, Choice)
    records.write(place_dir, records.CHOICE, structs.replace(chosen, problems=["a later choose found no ring"]))

    status = ring_run.serve_and_release(placed, run_dir, work(tmp_path), "vastai", gate_connects=1, pause_s=0.0)

    assert (status, listed(vast)) == (3, [5555, 7002])


@pytest.mark.model
@pytest.mark.assertion("RINGRUN-4")
@pytest.mark.parametrize(
    ("changes", "refusal"),
    [
        ({"model_id": MIMO_V2_TINY_ID}, rf"^refused: {MIMO_V2_TINY_ID} is not a model this command serves"),
        ({"seconds": -1.0}, r"^refused: the deadline \S+ has passed"),
    ],
    ids=["a-model-it-has-no-setup-for", "a-deadline-that-has-passed"],
)
def test_a_placement_the_launcher_cannot_serve_is_refused_before_any_step(fake_net, tmp_path, changes, refusal):
    """A placement of a model the launcher has no setup for, or one whose deadline has passed, is refused
    by name before anything reaches a box, the refusal saying `refused:` once and then why. A launcher that served it
    would set up boxes that cannot run the model, or bill past the ceiling's hours."""
    net = fake_net(list(NAMES))
    place_dir = net.placed(tmp_path / "vast", **changes)

    with pytest.raises(PreconditionError, match=refusal):
        ring_run.placed_ring(place_dir)


def git_whose_clone(tmp_path: Path, does: str) -> Path:
    """A folder to put first on PATH, holding a stand-in git that runs `does` for a clone and the real git for every
    other command."""
    folder = tmp_path / "git-stand-in"
    folder.mkdir()
    (folder / "git").write_text(f'#!/bin/sh\ncase "$1" in clone) {does};; esac\nexec {shutil.which("git")} "$@"\n')
    (folder / "git").chmod(0o755)
    return folder


@pytest.mark.model
@pytest.mark.assertion("RINGRUN-4")
def test_a_commit_whose_bundle_fails_is_refused_before_any_step_naming_the_placements_release(
    fake_net, tmp_path, monkeypatch, capsys, cli_name
):
    """At a commit holding the mailbox in the test kit's package, from before it moved, the local git fails the bundle:
    the run is refused, exit 2, before any step, its record never written, its line naming the release that destroys
    the placement's boxes, every box still listed. A launcher that let the failure go up as a traceback would name no
    command ending the boxes that bill on; one reading the mailbox at this checkout's path alone would refuse it."""
    net = fake_net(list(NAMES))
    vast = tmp_path / "vast"
    place_dir = net.placed(vast)
    run_dir = tmp_path / "ring"
    workload = work(tmp_path).workload
    command = ["run", "--place-dir", str(place_dir), "--run-dir", str(run_dir), "--workload", str(workload)]
    command += ["--draft-length", "3"]  # why: the tiny V4's plugin names no K of its own, so a run names one
    command += ["--commit", "9bb2f0fcd13a2b2ae0db338dda943bf521cd1f37"]
    monkeypatch.setenv("PATH", f"{git_whose_clone(tmp_path, 'exit 128')}{os.pathsep}{os.environ['PATH']}")

    status = ring_run.main(command, pause_s=0.0)
    said = capsys.readouterr().out

    assert (status, (run_dir / "ring.json").exists(), net.listed(vast)) == (2, False, [5555, 7001, 7002, 7003])
    assert f"{cli_name} place release --run-dir {place_dir} --all" in said


@pytest.mark.model
@pytest.mark.assertion("RINGRUN-4")
def test_a_commit_before_the_mailbox_is_refused_in_one_line_before_any_step(fake_net, tmp_path, capsys):
    """A `--commit` of the repository's first commit, which holds no mailbox: refused, exit 2, before any step, in one
    line naming it and asking for a later one, the run's record never written and every box still listed. A launcher
    that took it would bill every box's setup there before the tail refused the plan."""
    listed = subprocess.run(("git", "rev-list", "--max-parents=0", "HEAD"), capture_output=True, text=True, check=True)
    first_commit = listed.stdout.split()[0]
    net = fake_net(list(NAMES))
    vast = tmp_path / "vast"
    place_dir = net.placed(vast)
    run_dir = tmp_path / "ring"
    command = ["run", "--place-dir", str(place_dir), "--run-dir", str(run_dir), "--workload"]
    command += [str(work(tmp_path).workload), "--draft-length", "3", "--commit", first_commit]

    status = ring_run.main(command, pause_s=0.0)
    said = capsys.readouterr().out.splitlines()

    assert (status, (run_dir / "ring.json").exists(), net.listed(vast)) == (2, False, [5555, 7001, 7002, 7003])
    refusal = f"{first_commit} predates the mailbox, so a tail set up there would refuse this run's plan"
    assert [line.split(" ", 1)[1] for line in said] == [f"refused: {refusal}; give a later --commit"], said


@pytest.mark.model
@pytest.mark.assertion("RINGRUN-4")
def test_a_bundle_whose_git_stalls_ends_at_its_bound(tmp_path, monkeypatch):
    """The local git's clone hangs: the bundle raises TimeoutExpired once its bound passes, its git killed, so the
    launcher's refusal comes within the placement's deadline. A bundle without a bound would hold the run there, the
    placement's boxes billing, until the operator gave up."""
    monkeypatch.setenv("PATH", f"{git_whose_clone(tmp_path, 'exec sleep 30')}{os.pathsep}{os.environ['PATH']}")
    start = time.monotonic()

    with pytest.raises(subprocess.TimeoutExpired, match="timed out after"):
        bundle("HEAD", tmp_path / "commit.bundle", timeout_s=0.3)

    assert time.monotonic() - start < 1.5


def another_run(run_dir: Path) -> None:
    """Another launcher's start in `run_dir`: its claim on the folder, then its run's record."""
    with held(run_dir, claim=True):
        (run_dir / "ring.json").write_text("another run's record", encoding="utf-8")


@pytest.mark.model
@pytest.mark.assertion("RINGRUN-4")
def test_of_two_launchers_that_find_one_run_folder_empty_only_the_first_to_claim_it_writes(
    fake_net, tmp_path, after_look, capsys
):
    """This launcher finds its run folder empty, and right after it looked another launcher, on another placement,
    claims the folder and writes its run's record there: this one is refused, exit 2, its line naming the other's
    claim, and the other's record is as it wrote it. A launcher that only looked would write its bundle and record
    over the other run's, losing the record that names the other run's boxes."""
    net = fake_net(list(NAMES))
    place_dir = net.placed(tmp_path / "vast")
    run_dir = tmp_path / "ring"
    run_dir.mkdir()
    after_look(run_dir, partial(another_run, run_dir))
    workload = work(tmp_path).workload
    command = ["run", "--place-dir", str(place_dir), "--run-dir", str(run_dir), "--workload", str(workload)]
    command += ["--draft-length", "3"]  # why: the tiny V4's plugin names no K of its own, so a run names one

    status = ring_run.main(command, pause_s=0.0)

    assert (status, (run_dir / "ring.json").read_text(encoding="utf-8")) == (2, "another run's record")
    assert f"refused: another rental claimed {run_dir.resolve()} first" in capsys.readouterr().out


@pytest.mark.model
@pytest.mark.assertion("RINGRUN-4")
def test_a_run_folder_an_earlier_launcher_made_and_never_flushed_is_on_the_disk_once_claimed(tmp_path, disk_order):
    """An earlier launcher made a run folder two new folders deep and stopped before it flushed any of the three, as
    a crash between its mkdir and its flush leaves them: once a launcher claims the folder (`provision.claimed`), each
    of the three folders' entries was flushed in the folder that holds it after it was made. A claim that flushed only
    the folder's own entry would leave the two above it, with the run's record and copies under them, to a power
    loss."""
    (tmp_path / "a" / "b" / "ring").mkdir(parents=True)

    with claimed(tmp_path / "a" / "b" / "ring") as run_dir:
        lost = disk_order.lost([tmp_path / "a", tmp_path / "a" / "b", run_dir])

    assert lost == []


@pytest.mark.model
@pytest.mark.assertion("RINGRUN-4")
def test_a_second_launcher_on_a_placement_another_holds_is_refused_before_it_reaches_a_box(fake_net, tmp_path):
    """Another launcher holds the placement as it serves: this one is refused naming the placement, before it writes
    its run's record or reaches a box, and every box stays listed. A launcher that ran beside the other on one
    placement would set up over its checkout, and its teardown would release the other's boxes mid-run."""
    net = fake_net(list(NAMES))
    vast = tmp_path / "vast"
    run_dir = tmp_path / "ring"
    run_dir.mkdir()
    placed = ring_run.placed_ring(net.placed(vast))

    with held(placed.place_dir, command="tools/ring-run"), pytest.raises(PreconditionError, match="tools/ring-run"):
        ring_run.serve_and_release(placed, run_dir, work(tmp_path), "vastai", gate_connects=1, pause_s=0.0)

    assert (list(run_dir.iterdir()), listed(vast)) == ([], [5555, 7001, 7002, 7003])
    assert [name for name, home in net.homes.items() if (home / "ring").exists()] == []


@pytest.mark.unit
@pytest.mark.assertion("RINGRUN-4")
@pytest.mark.parametrize(
    ("words", "named"),
    [
        (["--draft-length", "0"], "--draft-length"),
        (["--draft-length", "-1"], "--draft-length"),
        (["--draft-length", str(MAX_DRAFT_LENGTH + 1)], "--draft-length"),
        (["--max-new-tokens", "0"], "--max-new-tokens"),
        (["--max-new-tokens", "-3"], "--max-new-tokens"),
    ],
    ids=["no-drafts", "negative-drafts", "drafts-past-the-frame-format", "no-tokens", "negative-tokens"],
)
def test_a_draft_length_or_token_limit_the_driver_cannot_serve_is_refused_before_any_step(
    tmp_path, capsys, words, named
):
    """A draft length of 0, below 0 or past the frame format's most, or a token limit under 1, exits 2 at parse
    naming the option, before a placement record is read, a run folder made or a box reached. Taken as given, each
    would rent nothing new but set up, key and drive the placed ring before the driver refused it there, and a draft
    length of 0 fails the identity check's drafting run by construction."""
    argv = ["run", "--place-dir", str(tmp_path / "place"), "--run-dir", str(tmp_path / "ring")]
    argv += ["--workload", str(tmp_path / "workload.jsonl"), *words]

    with pytest.raises(SystemExit, match=r"^2$"):
        ring_run.main(argv)

    assert f"argument {named}: invalid" in capsys.readouterr().err
    assert not (tmp_path / "ring").exists()


@pytest.mark.model
@pytest.mark.assertion("RINGRUN-4")
def test_a_choice_replaced_by_another_that_passed_is_refused_before_the_gate_probes_a_hop(fake_net, tmp_path):
    """Once the launcher has read the placement, a later choose records another ring that passed, the body and the
    tail swapped: the gate refuses the changed choice before it probes a hop, and no box is set up. A gate that read
    the choice again would pass hops the driver never sends over, leaving the plan's own hops untested."""
    net = fake_net(list(NAMES))
    place_dir = net.placed(tmp_path / "vast")
    placed = ring_run.placed_ring(place_dir)
    chosen = records.read(place_dir, records.CHOICE, Choice)
    records.write(place_dir, records.CHOICE, structs.replace(chosen, order=["b1", "b3", "b2"]))
    run_dir = tmp_path / "ring"
    run_dir.mkdir()

    with pytest.raises(records.StepRefusedError, match=r"choice\.json changed since the command running this step"):
        ring_run.serve(placed, run_dir, work(tmp_path), "vastai", gate_connects=1)

    assert not (place_dir / records.GATES).exists()
    assert [name for name, home in net.homes.items() if (home / "ring").exists()] == []


@pytest.mark.model
@pytest.mark.assertion("RINGRUN-4")
def test_a_choice_replaced_by_another_that_passed_is_refused_before_the_unchosen_release_destroys_a_box(
    fake_net, tmp_path
):
    """Once the launcher has read the placement, a later choose records another ring that passed but leaves the tail
    out: the unchosen release refuses it before any destroy, so only the teardown destroys the tail, after its
    records' preservation, and the launcher exits 1 with every box released. A release that read the choice again
    would destroy the box the launcher's plan runs its driver on."""
    net = fake_net(list(NAMES))
    vast = tmp_path / "vast"
    place_dir = net.placed(vast)
    placed = ring_run.placed_ring(place_dir)
    chosen = records.read(place_dir, records.CHOICE, Choice)
    records.write(place_dir, records.CHOICE, structs.replace(chosen, order=["b1", "b2"]))
    run_dir = tmp_path / "ring"
    run_dir.mkdir()
    (run_dir / "commit.bundle").write_bytes(b"bundle")

    status = ring_run.serve_and_release(placed, run_dir, work(tmp_path), "vastai", gate_connects=1, pause_s=0.0)
    released = records.read(place_dir, records.RELEASE, records.Released)

    assert (status, listed(vast)) == (1, [5555])
    assert (released.scope, sorted(released.destroyed)) == ("all", [7001, 7002, 7003])
