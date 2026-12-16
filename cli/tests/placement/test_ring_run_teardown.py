"""The cross-box ring's teardown on boxes whose run left processes behind (RINGRUN-5), beside a preservation that
raises (RINGRUN-2), a vast CLI that isn't there, refused before a run begins (RINGRUN-4) and with no owner read
once it began (RINGRUN-3), and the operator's ^C while uvx looks for the pinned vast CLI (RENTAL-29): placement's fake
boxes and stand-in vast CLI (`conftest.py`), the driver replaced by short scripts. The stops, the packing, the copies
and the release are the launcher's, `pluralis.cli.detached`'s and placement's own code."""

import json
import os
import shlex
import signal
import subprocess
import sys
import tarfile
import time
from collections.abc import Callable
from functools import partial
from pathlib import Path

import pytest

from pluralis.cli import ring_run, ring_teardown
from pluralis.cli.box import Box
from pluralis.cli.detached import START, named
from pluralis.cli.placement import records
from pluralis.cli.ring_serving import serving
from pluralis.cli.ring_setup import OUT
from pluralis.cli.vast import PIN

NAMES = ("b1", "b2", "b3")
# units: seconds a test waits for a driver on a box to do what the test waits on
DRIVER_SEEN_S = 5.0
# why: a driver's writer of its own, appending a request line every 50 ms for 20 s at most, so a teardown that cannot
# end it leaves no writer on this machine long after its test; WAITING_WRITER's driver waits on it, as a bench run's
# driver does while its requests are still written, and LEFT_WRITER's exits at once and leaves it running, as a
# driver that crashed mid-run does
WRITES = (
    "mkdir -p ring/out/main; "
    """(for i in $(seq 400); do echo '{"id": "r1"}' >> ring/out/main/requests.jsonl; sleep 0.05; done) &"""
)
WAITING_WRITER = f"{WRITES} wait; exit 1"
LEFT_WRITER = f"{WRITES} exit 1"
# why: uvx asked where the pinned vast CLI is, as slow as on a cold cache: it marks `looking` beside it and waits for
# `go` there, 10 s at most, then names the stand-in vast CLI on PATH as the one in the environment it made
SLOW_UVX = f"""#!{sys.executable} -S
import pathlib, shutil, sys, time
here = pathlib.Path(sys.argv[0]).parent
(here / "looking").touch()
for _ in range(1000):
    if (here / "go").exists():
        break
    time.sleep(0.01)
print(shutil.which("vastai"))
"""
# why: the teardown command in a process of its own, its listings no pause apart, with ^C at Python's default as a
# terminal's shell starts its foreground job, whatever this test's runner ignores
TEARDOWN = """
import signal, sys
from pluralis.cli import ring_run
signal.signal(signal.SIGINT, signal.default_int_handler)
sys.exit(ring_run.main(sys.argv[1:], pause_s=0.0))
"""


def arms(head: Box, count: int) -> str:
    """A driver that starts `count` arms on the head 50 ms apart, each a detached script under a name of its own in
    the head's records folder, as the bench driver starts each arm's stages, and counts each try in its own records
    first; an arm leaves a `.ran` file beside its script."""
    tries = []
    for index in range(count):
        arm = f"ring/out/arm-{index}"
        start = f"printf 'touch {arm}.ran\\n' > {arm}.sh && {named(START, f'{arm}.sh')}"
        call = shlex.join(["ssh", "-p", str(head.port), f"root@{head.host}", start])
        tries.append(f"echo {index} >> ring/out/tried; {call} < /dev/null; sleep 0.05")
    return "\n".join(tries) + "\n"


def work(tmp_path: Path) -> ring_run.Work:
    """Box work that sets nothing up and drives nothing, with a one-line workload, for a run no box is reached in."""
    workload = tmp_path / "workload.jsonl"
    workload.write_text('{"id": "r1"}\n', encoding="utf-8")
    return ring_run.Work(setup="mkdir -p ring/mailbox ring/out", driver="exit 0", workload=workload)


def seen(happened: Callable[[], bool]) -> bool:
    """Whether `happened` comes true within DRIVER_SEEN_S."""
    end = time.monotonic() + DRIVER_SEEN_S
    while not happened() and time.monotonic() < end:
        time.sleep(0.01)
    return happened()


def ended(pid: int) -> bool:
    """Whether the process `pid` has ended and been reaped."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    return False


@pytest.mark.model
@pytest.mark.assertion("RINGRUN-5")
def test_the_teardown_stops_every_process_of_the_run_before_it_packs_the_records(fake_net, tmp_path):
    """The tail's driver, started as the launcher starts it, waits on a writer of its own appending a request line
    every 50 ms: the teardown ends the driver's whole process group and only then packs the tail's records, so the
    archive holds every line the box holds once the teardown has returned, and every box is released. A teardown that
    packed while the writer still wrote would release the box with lines its archive never held."""
    net = fake_net(list(NAMES))
    vast = tmp_path / "vast"
    placed = ring_run.placed_ring(net.placed(vast))
    run_dir = tmp_path / "ring"
    run_dir.mkdir()
    tail = net.homes["b3"]
    (tail / OUT).mkdir(parents=True)
    (tail / ring_run.DRIVER_PATH).write_text(WAITING_WRITER, encoding="utf-8")
    requests = tail / OUT / "main" / "requests.jsonl"
    assert placed.boxes["tail"].box.ssh(named(START, ring_run.DRIVER_PATH), timeout_s=10.0) == 0
    assert seen(requests.exists)

    kept, released = ring_teardown.teardown(placed, run_dir, "vastai", pause_s=0.0)
    held = requests.read_bytes()
    with tarfile.open(run_dir / "results" / "tail" / "records.tar.gz") as archive:
        member = archive.extractfile("out/main/requests.jsonl")
        archived = member.read() if member else b""

    assert (kept, released, net.listed(vast)) == ({}, 0, [5555])
    assert (bool(archived), archived == held) == (True, True)


@pytest.mark.model
@pytest.mark.assertion("RINGRUN-5")
def test_a_tail_whose_crashed_driver_left_its_writer_stays_named_with_the_commands_that_end_it(
    fake_net, tmp_path, capsys, cli_name
):
    """The tail's driver exits at once and leaves its writer appending request lines, as a driver that crashed mid-run
    does, and the teardown runs once the group's leader has ended. With the leader gone nothing shows the writer is
    the run's (`detached.STOP`), so the teardown signals nothing, packs nothing and keeps the tail, naming its instance
    and the commands that end it, the run's teardown to copy its records first or the placement's release to destroy
    it without them; the head and the body are released. A teardown that signalled the group could end another
    session's processes, one that packed would release a box whose records still change, and one that kept the box
    unnamed would leave the operator no command to end it."""
    net = fake_net(list(NAMES))
    vast = tmp_path / "vast"
    placed = ring_run.placed_ring(net.placed(vast))
    run_dir = tmp_path / "ring"
    run_dir.mkdir()
    tail = net.homes["b3"]
    (tail / OUT).mkdir(parents=True)
    (tail / ring_run.DRIVER_PATH).write_text(LEFT_WRITER, encoding="utf-8")
    requests = tail / OUT / "main" / "requests.jsonl"
    start = tail / f"{ring_run.DRIVER_PATH}.fence" / "start"
    assert placed.boxes["tail"].box.ssh(named(START, ring_run.DRIVER_PATH), timeout_s=10.0) == 0
    assert seen(requests.exists)
    assert seen(start.is_file)
    group = int(start.read_text(encoding="utf-8").splitlines()[0])
    assert seen(partial(ended, group))
    try:
        kept, released = ring_teardown.teardown(placed, run_dir, "vastai", pause_s=0.0)
        size = requests.stat().st_size
        writing = seen(lambda: requests.stat().st_size > size)
    finally:
        os.killpg(group, signal.SIGKILL)
    said = capsys.readouterr().out
    place = placed.place_dir

    assert (list(kept), released, net.listed(vast), writing, (run_dir / "results" / "tail").exists()) == (
        ["tail"],
        0,
        [5555, 7003],
        True,
        False,
    )
    assert (
        "instance 7003" in said,
        f"tools/ring-run teardown --place-dir {place} --run-dir {run_dir}" in said,
        f"{cli_name} place release --run-dir {place} --all" in said,
    ) == (True, True, True)


@pytest.mark.model
@pytest.mark.assertion("RINGRUN-5")
def test_a_driver_the_teardown_cannot_stop_starts_nothing_on_a_box_after_its_records_are_packed(fake_net, tmp_path):
    """The tail's driver starts an arm on the head every 50 ms, and the operator loses its route to the tail while the
    tail still reaches the head: the tail stays, its records not packed, and the head's teardown bars every later
    start there before it packs, so each arm the driver starts after the head's release ran never runs, and every
    `.ran` file on the head is in its archive. A teardown that packed the head beside a driver it could not stop
    would release a box whose later records no archive holds."""
    net = fake_net(list(NAMES))
    vast = tmp_path / "vast"
    placed = ring_run.placed_ring(net.placed(vast))
    run_dir = tmp_path / "ring"
    run_dir.mkdir()
    head, tail = net.homes["b1"], net.homes["b3"]
    for home in (head, tail):
        (home / "ring" / "out").mkdir(parents=True)
    (tail / ring_run.DRIVER_PATH).write_text(arms(placed.boxes["head"].box, 100), encoding="utf-8")
    tried = tail / "ring" / "out" / "tried"
    assert placed.boxes["tail"].box.ssh(named(START, ring_run.DRIVER_PATH), timeout_s=10.0) == 0
    try:
        assert seen((head / "ring" / "out" / "arm-0.ran").exists)
        (tail / "unreachable").touch()

        kept, released = ring_teardown.teardown(placed, run_dir, "vastai", pause_s=0.0)
        after = len(tried.read_text().split())
        assert seen(lambda: len(tried.read_text().split()) >= after + 2)
    finally:
        if (start := tail / f"{ring_run.DRIVER_PATH}.fence" / "start").is_file():
            os.killpg(int(start.read_text(encoding="utf-8").splitlines()[0]), signal.SIGKILL)
    ran = sorted(path.name for path in (head / "ring" / "out").glob("*.ran"))
    with tarfile.open(run_dir / "results" / "head" / "records.tar.gz") as archive:
        archived = sorted(Path(name).name for name in archive.getnames() if name.endswith(".ran"))

    assert (list(kept), released, net.listed(vast)) == (["tail"], 0, [5555, 7003])
    assert (bool(ran), ran == archived) == (True, True)


@pytest.mark.model
@pytest.mark.assertion("RINGRUN-2")
@pytest.mark.parametrize(
    ("raises", "expected"),
    [
        ("tail", (3, [5555, 7003], [7001, 7002], ["head", "body-1"], ["kept: the tail box (b3, instance 7003)"])),
        ("head", (3, [5555, 7001], [7002, 7003], ["body-1", "tail"], ["kept: the head box (b1, instance 7001)"])),
    ],
    ids=["the-tails-preservation-raises", "the-heads-preservation-raises"],
)
def test_a_preservation_that_raises_keeps_its_own_box_and_every_proven_box_is_released(
    fake_net, tmp_path, capsys, raises, expected
):
    """Every box holds a request line, and one box's pack log is a folder, so opening it raises on this machine: the
    teardown command still proves every other box's copy and releases it, keeps that one box, says it in one `kept:`
    line naming the error and the command that ends it, and exits 3. The tail is the first group alone; the head
    shares the second group with the body, ahead of it in the ring's order. A teardown that stopped at the first error
    would leave every later box billing with its records proven or never copied, and one that exited as if every box
    were gone would hide the one that bills on."""
    net = fake_net(list(NAMES))
    vast = tmp_path / "vast"
    placed = ring_run.placed_ring(net.placed(vast))
    for home in net.homes.values():
        (home / OUT / "main").mkdir(parents=True)
        (home / OUT / "main" / "requests.jsonl").write_text('{"id": "r1"}\n', encoding="utf-8")
    run_dir = tmp_path / "ring"
    (run_dir / f"pack-{raises}.log").mkdir(parents=True)
    ring_run.begun(placed, run_dir)
    command = ["teardown", "--place-dir", str(placed.place_dir), "--run-dir", str(run_dir)]

    status = ring_run.main(command, pause_s=0.0)
    destroyed = sorted(records.read(placed.place_dir, records.RELEASE, records.Released).destroyed)
    copied = [role for role in placed.boxes if (run_dir / "results" / role / "records.tar.gz").is_file()]
    said = [line.partition(" ")[2] for line in capsys.readouterr().out.splitlines() if " kept: " in line]
    ends = f"tools/ring-run teardown --place-dir {placed.place_dir} --run-dir {run_dir}"

    assert (status, net.listed(vast), destroyed, copied, [line.partition(", since ")[0] for line in said]) == expected
    assert ("its teardown raised IsADirectoryError" in said[0], f"pack-{raises}.log" in said[0], ends in said[0]) == (
        True,
        True,
        True,
    )


@pytest.mark.model
@pytest.mark.assertion("RENTAL-29")
def test_a_ctrl_c_while_uvx_looks_for_the_vast_cli_leaves_the_teardown_to_end_every_box(fake_net, tmp_path):
    """The teardown command, in a process group of its own as a terminal runs it, runs the pinned vast CLI through
    uvx, as a seed run with no vast CLI on PATH records it, and the operator's ^C reaches the group while uvx looks for
    that CLI before the tail's owner read: the teardown notes the signal, copies every box's records home, the tail's
    among them, and releases all three, exit 0. A lookup in the command's own group died of the ^C, so the tail's owner
    went unread and the tail stayed billing, exit 3."""
    net = fake_net(list(NAMES))
    vast = tmp_path / "vast"
    placed = ring_run.placed_ring(net.placed(vast))
    for home in net.homes.values():
        (home / OUT / "main").mkdir(parents=True)
        (home / OUT / "main" / "requests.jsonl").write_text('{"id": "r1"}\n', encoding="utf-8")
    run_dir = tmp_path / "ring"
    run_dir.mkdir()
    ring_run.begun(placed, run_dir)
    uvx = tmp_path / "lookup" / "uvx"
    uvx.parent.mkdir()
    uvx.write_text(SLOW_UVX, encoding="utf-8")
    uvx.chmod(0o755)
    command = ["teardown", "--place-dir", str(placed.place_dir), "--run-dir", str(run_dir), "--vastai", PIN]
    env = os.environ | {"PATH": os.pathsep.join((str(uvx.parent), os.environ["PATH"]))}

    with subprocess.Popen(
        [sys.executable, "-c", TEARDOWN, *command], env=env, stdout=subprocess.PIPE, start_new_session=True
    ) as teardown:
        assert seen((uvx.parent / "looking").exists)
        os.killpg(teardown.pid, signal.SIGINT)
        (uvx.parent / "go").touch()
        said = teardown.communicate(timeout=60)[0].decode()
    copied = [role for role in placed.boxes if (run_dir / "results" / role / "records.tar.gz").is_file()]

    assert (teardown.returncode, net.listed(vast), copied, "signal 2 noted" in said) == (
        0,
        [5555],
        ["head", "body-1", "tail"],
        True,
    )


@pytest.mark.model
@pytest.mark.assertion("RINGRUN-3")
def test_a_run_whose_vast_cli_is_gone_once_its_steps_began_reaches_no_box_and_names_every_box_kept(
    fake_net, tmp_path, capsys
):
    """The run's vast CLI is no executable file once its steps begin, as a CLI removed after the launcher found it
    leaves it: no owner can be read and no release can run, so no box gets a command and none is released, each of
    the three is said in one `kept:` line with its instance and why, its release keeping the other two by name, and
    the run's record ends with all three kept, exit 3. A teardown that raised there would name no box that bills on,
    one that released without reading an owner could destroy another owner's box, and one whose line offered the
    release of every box would destroy the other kept boxes, records and all."""
    net = fake_net(list(NAMES))
    vast = tmp_path / "vast"
    placed = ring_run.placed_ring(net.placed(vast))
    run_dir = tmp_path / "ring"
    run_dir.mkdir()
    (run_dir / "commit.bundle").write_bytes(b"bundle")
    gone = str(tmp_path / "gone" / "vastai")

    status = ring_run.serve_and_release(placed, run_dir, work(tmp_path), gone, gate_connects=1, pause_s=0.0)
    record = json.loads((run_dir / "ring.json").read_text())
    said = [line.partition(" ")[2] for line in capsys.readouterr().out.splitlines() if " kept: " in line]

    assert (status, net.listed(vast), record["state"], sorted(record["kept"])) == (
        3,
        [5555, 7001, 7002, 7003],
        "ended",
        ["body-1", "head", "tail"],
    )
    assert [name for name, home in net.homes.items() if (home / "ring").exists()] == []
    assert [line.partition(", since ")[0] for line in said] == [
        "kept: the head box (b1, instance 7001)",
        "kept: the body-1 box (b2, instance 7002)",
        "kept: the tail box (b3, instance 7003)",
    ]
    assert ["nothing was released (refused: the vast CLI" in line for line in said] == [True, True, True]
    assert [line.rpartition(" --all")[2].partition(",")[0] for line in said] == [
        " --keep b2 --keep b3",
        " --keep b1 --keep b3",
        " --keep b1 --keep b2",
    ]


@pytest.mark.model
@pytest.mark.assertion("RINGRUN-4")
def test_a_vast_cli_that_is_not_there_is_refused_before_the_run_begins(fake_net, tmp_path, capsys):
    """`--vastai` names no executable file: the run is refused, exit 2, before its record or the placement's record of
    it is written, its one line saying `refused:` and naming the path, and every box still listed. A launcher that
    began the run would reach its teardown with no CLI to read an owner or release a box with."""
    net = fake_net(list(NAMES))
    vast = tmp_path / "vast"
    place_dir = net.placed(vast)
    run_dir = tmp_path / "ring"
    gone = str(tmp_path / "gone" / "vastai")
    workload = work(tmp_path).workload
    command = ["run", "--place-dir", str(place_dir), "--run-dir", str(run_dir), "--workload", str(workload)]
    command += ["--draft-length", "3"]  # why: the tiny V4's plugin names no K of its own, so a run names one

    status = ring_run.main([*command, "--vastai", gone], pause_s=0.0)
    said = [line.partition(" ")[2] for line in capsys.readouterr().out.splitlines()]

    assert (status, (run_dir / "ring.json").exists(), serving(place_dir), net.listed(vast)) == (
        2,
        False,
        None,
        [5555, 7001, 7002, 7003],
    )
    assert ([line.startswith("refused: ") for line in said], gone in said[0]) == ([True], True)


@pytest.mark.model
@pytest.mark.assertion("RINGRUN-4")
def test_the_teardown_command_refuses_a_vast_cli_that_is_not_there_before_it_reaches_a_box(fake_net, tmp_path, capsys):
    """A run began and its teardown command names a vast CLI that is no executable file: the command is refused, exit
    2, before it reaches a box, its one line saying `refused:` and naming the path, every box still listed. A teardown
    command that went on would read no owner and keep every box, exit 3, where the operator only needs to name the
    CLI."""
    net = fake_net(list(NAMES))
    vast = tmp_path / "vast"
    placed = ring_run.placed_ring(net.placed(vast))
    run_dir = tmp_path / "ring"
    run_dir.mkdir()
    ring_run.begun(placed, run_dir)
    capsys.readouterr()
    gone = str(tmp_path / "gone" / "vastai")
    command = ["teardown", "--place-dir", str(placed.place_dir), "--run-dir", str(run_dir), "--vastai", gone]

    status = ring_run.main(command, pause_s=0.0)
    said = [line.partition(" ")[2] for line in capsys.readouterr().out.splitlines()]

    assert (status, net.listed(vast), [line.startswith("refused: ") for line in said], gone in said[0]) == (
        2,
        [5555, 7001, 7002, 7003],
        [True],
        True,
    )
