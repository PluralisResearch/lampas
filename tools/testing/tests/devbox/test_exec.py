"""exec's run on a kept box: the command's words at the commit, with its out/ brought back (DEVBOX-7), the setup
without CUDA on a box without a GPU (GPURUN-8), a network that drops mid-command (RENTAL-16), the box's lock told apart
from a command exiting 75 (DEVBOX-8) and the box's cut (DEVBOX-9). The kept box is `conftest.py`'s. Every expected
value is written by hand."""

import fcntl
import json
import math
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest

from pluralis.cli.box import Box
from pluralis.cli.detached import Pacing
from pluralis.cli.pack import FLOOR_MAX_GIB, FLOOR_VARIABLE
from pluralis.cli.rental import MANIFEST
from pluralis.testing import devbox, gpu_run

# why: polls 50 ms apart and a failed call asked again after 50 ms, doubled up to 200 ms, so an exec ends fast
FAST = Pacing(poll_s=0.05, call_s=10.0, retry_s=0.05, retry_cap_s=0.2)


def recorded_execs(run_dir: Path) -> list[dict[str, object]]:
    """The execs the kept box's record holds."""
    return json.loads((run_dir / "rental.json").read_text(encoding="utf-8"))["execs"]


def recorded_states(run_dir: Path) -> list[tuple[object, object]]:
    """Each exec the kept box's record holds, by number, with its state."""
    return [(entry["exec"], entry["state"]) for entry in recorded_execs(run_dir)]


@pytest.mark.model
@pytest.mark.assertion("DEVBOX-7")
@pytest.mark.usefixtures("no_vast_cli_on_path")
def test_exec_runs_the_commands_words_at_the_commit_and_brings_its_out_back(kept):
    """exec ships the commit to a box set up at an older one, checks it out there, sets the box up at it, runs the
    command's words exactly as given and brings out/ back whole with the command's own status: a command that writes
    its arguments and its checkout and exits 3 makes exec exit 1 with both files here. An exec that ran another commit,
    split or expanded a word, dropped the command or its status, or lost out/ would pass a broken check as run."""
    script = 'printf "%s|" "$@" > out/args; git rev-parse HEAD > out/head; exit 3'
    words = ["sh", "-c", script, "sh", "two words", "it's", "$HOME"]

    exit_status = gpu_run.main(["exec", "--run-dir", str(kept.run_dir), "--commit", kept.commit, "--", *words])

    out = kept.run_dir / "exec-1" / "out"
    assert exit_status == 1
    assert (out / "args").read_text(encoding="utf-8") == "two words|it's|$HOME|"
    assert (out / "head").read_text(encoding="utf-8") == f"{kept.commit}\n"
    assert (kept.home / "set-up-at").read_text(encoding="utf-8") == f"{kept.commit}\n"
    assert [(entry["commit"], entry["status"]) for entry in recorded_execs(kept.run_dir)] == [(kept.commit, 3)]


@pytest.mark.model
@pytest.mark.assertion("GPURUN-8")
@pytest.mark.usefixtures("no_vast_cli_on_path")
@pytest.mark.parametrize(("gpus", "words"), [(1, ""), (0, "--no-gpu")], ids=["a-box-with-a-gpu", "a-box-without-one"])
def test_an_exec_sets_a_box_without_a_gpu_up_without_cudas_steps(kept, gpus, words):
    """exec sets the box up at the commit with tools/gpu-setup --no-gpu when its record counts no GPU, as a
    c4d-highcpu-32's does, and with no word on a box with one. Without the flag, the setup on a box with no card
    fails at CUDA's toolkit and the device's architecture, so no command ever runs there; with it on a GPU box, the
    CUDA kernels the gpu lane needs would never be built."""
    record = json.loads((kept.run_dir / "rental.json").read_text(encoding="utf-8")) | {"gpus": gpus}
    (kept.run_dir / "rental.json").write_text(json.dumps(record), encoding="utf-8")

    exit_status = gpu_run.main(["exec", "--run-dir", str(kept.run_dir), "--commit", kept.commit, "--", "true"])

    assert (exit_status, (kept.home / "set-up-with").read_text(encoding="utf-8")) == (0, words)


@pytest.mark.model
@pytest.mark.assertion("RENTAL-16")
def test_an_exec_whose_network_drops_mid_command_runs_to_its_end(kept):
    """An exec's run line starts detached on the box and is polled, so a network drop in the middle of its command,
    the call in flight and the next two failing, never ends it: the run packs its out/ on the box and its line ends
    with status 0. An exec held its command in one ssh session, and a drop hung the command up with the session."""
    work = kept.run_dir / "exec-1"
    work.mkdir()
    record = json.loads((kept.run_dir / "rental.json").read_text(encoding="utf-8"))
    command = ["sh", "-c", 'echo 3 > "$HOME/drops"; sleep 0.3; printf a > out/a']
    box = Box(host="127.0.0.1", port=2222, run_dir=kept.run_dir)

    ended = devbox.run_exec(
        box, work, commit=kept.commit, kept=record, command=command, deadline=record["deadline"], pacing=FAST
    )

    assert ended == 0
    assert (kept.home / "exec-1-out" / MANIFEST).is_file()


def arrived(out: Path) -> dict[str, str]:
    """The files an exec's out/ holds here, by name."""
    return {path.name: path.read_text(encoding="utf-8") for path in out.iterdir()} if out.is_dir() else {}


@contextmanager
def nothing(_: Path) -> Iterator[None]:
    """Nothing holds the box."""
    yield


@contextmanager
def another_exec(home: Path) -> Iterator[None]:
    """Another exec holds the box's lock, as flock(1) holds it."""
    with (home / "exec.lock").open("a") as held:
        fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


@pytest.mark.model
@pytest.mark.assertion("DEVBOX-8")
@pytest.mark.usefixtures("no_vast_cli_on_path")
@pytest.mark.parametrize(
    ("holder", "exit_status", "files", "entry"),
    [
        pytest.param(nothing, 1, {"result": "valuable"}, ("whole", 75), id="a-command-that-exits-75"),
        pytest.param(another_exec, 3, {}, ("pending", None), id="another-exec-holds-the-box"),
    ],
)
def test_the_box_lock_and_a_command_exiting_75_are_told_apart(kept, holder, exit_status, files, entry):
    """A command that writes out/ and exits 75, the status flock gives while another exec holds the box, ran: exec
    brings its out/ back and records it whole with status 75. An exec the box's lock refuses leaves no folder on the
    box, which proves nothing, so it stays pending, exit 3, with no status. exec took 75 for the lock, so it recorded
    such a command as never run and left its only results on the box for destroy to drop."""
    words = ["sh", "-c", "printf valuable > out/result; exit 75"]

    with holder(kept.home):
        status = gpu_run.main(["exec", "--run-dir", str(kept.run_dir), "--commit", kept.commit, "--", *words])

    assert status == exit_status
    assert arrived(kept.run_dir / "exec-1" / "out") == files
    assert [(entry["state"], entry["status"]) for entry in recorded_execs(kept.run_dir)] == [entry]


# units: seconds. A deadline in whole seconds an hour away, so the cut, EXEC_MARGIN_S before it, is a time written
# here to the digit
DEADLINE_IN_S = 3600


def kept_until(kept, deadline: int) -> float:
    """The kept box's record with `deadline`, in UTC epoch seconds; the cut, EXEC_MARGIN_S before it."""
    path = kept.run_dir / "rental.json"
    record = json.loads(path.read_text(encoding="utf-8")) | {"deadline": deadline}
    path.write_text(json.dumps(record), encoding="utf-8")
    return deadline - devbox.EXEC_MARGIN_S


def set_box_clock(home: Path, *, cut: float, from_cut_s: float | None) -> None:
    """The box's clock reads `from_cut_s` seconds after `cut`, or cannot be read when that is None."""
    if from_cut_s is None:
        (home / "clock-fails").touch()
    else:
        (home / "clock-at").write_text(f"{cut + from_cut_s:.6f}", encoding="utf-8")


# why: the box reads 0.7 s left before the cut, and its setup must end inside them; beside other tests on a busy
# machine the setup outlasts them, so the command never starts and the case proves nothing
@pytest.mark.serial
@pytest.mark.model
@pytest.mark.assertion("DEVBOX-9")
@pytest.mark.usefixtures("no_vast_cli_on_path")
def test_the_box_stops_a_command_at_the_cut_and_still_brings_its_out_back(kept):
    """A command that writes out/ and then outlasts the cut, EXEC_MARGIN_S before the deadline, ignoring HUP, is
    stopped on the box at the cut, here 0.7 s after the box reads its clock, and what it wrote is packed and
    brought back, recorded as stopped. Only this machine's ssh was bounded, so the command ran on toward the deadline
    unpacked and the guard destroyed its out/."""
    cut = kept_until(kept, math.floor(time.time()) + DEADLINE_IN_S)
    set_box_clock(kept.home, cut=cut, from_cut_s=-0.7)
    words = ["sh", "-c", 'trap "" HUP; printf partial > out/result; exec sleep 30']
    started = time.monotonic()

    status = gpu_run.main(["exec", "--run-dir", str(kept.run_dir), "--commit", kept.commit, "--", *words])

    assert time.monotonic() - started < 10.0
    assert status == 1
    assert arrived(kept.run_dir / "exec-1" / "out") == {"result": "partial"}
    assert [(entry["state"], entry["ended"]) for entry in recorded_execs(kept.run_dir)] == [("whole", "stopped")]


def exec_argv(kept, *words: str) -> list[str]:
    """The exec command line that runs `words` on the kept box at its commit."""
    return ["exec", "--run-dir", str(kept.run_dir), "--commit", kept.commit, "--", *words]


@pytest.mark.model
@pytest.mark.assertion("DEVBOX-9")
@pytest.mark.usefixtures("no_vast_cli_on_path")
@pytest.mark.parametrize(
    "box_clock_from_cut_s",
    [
        pytest.param(3000.0, id="past-its-cut"),
        pytest.param(-0.0004, id="under-a-millisecond-before-its-cut"),
        pytest.param(None, id="a-clock-it-cannot-read"),
    ],
)
def test_the_box_never_starts_a_run_that_reaches_it_at_its_cut(kept, box_clock_from_cut_s):
    """The box counts the time left until the cut, which it gets as a UTC time, by its own clock just before the run,
    as its guard counts the deadline. An exec that reaches the box with its clock past the cut, as a dispatch late by
    that much would find it, or less than a millisecond before it, or on a box that cannot read its clock, never
    starts its command, and its empty out/ is packed and brought back, recorded as stopped. The box timed the run from
    when this machine sent the exec, so a late dispatch ran the command into the time kept for the copy back; a
    duration printed as zero turns coreutils' timeout off, and one counted from an empty reading outlasts the box."""
    cut = kept_until(kept, math.floor(time.time()) + DEADLINE_IN_S)
    set_box_clock(kept.home, cut=cut, from_cut_s=box_clock_from_cut_s)

    status = gpu_run.main(exec_argv(kept, "sh", "-c", ': > "$HOME/ran"; printf partial > out/result'))

    assert (status, arrived(kept.run_dir / "exec-1" / "out")) == (1, {})
    assert [(entry["state"], entry["ended"]) for entry in recorded_execs(kept.run_dir)] == [("whole", "stopped")]
    assert not (kept.home / "ran").exists()


@pytest.mark.model
@pytest.mark.assertion("DEVBOX-17")
@pytest.mark.usefixtures("no_vast_cli_on_path")
def test_exec_under_a_floor_with_nothing_free_above_it_leaves_its_out_on_the_box(kept, monkeypatch, capsys):
    """exec copies its pack back only into what this disk has free above the floor this machine names, so under a
    floor of 1 PiB, with nothing free above it, its out/ stays on the box and the exec pending, with the line that
    names the room, exit 3. A floor read and never applied would let a copy back and its unpack take every free byte
    of this disk."""
    monkeypatch.setenv(FLOOR_VARIABLE, str(FLOOR_MAX_GIB))

    exit_status = gpu_run.main(["exec", "--run-dir", str(kept.run_dir), "--commit", kept.commit, "--", "true"])

    said = capsys.readouterr().out
    assert (exit_status, recorded_states(kept.run_dir)) == (3, [(1, "pending")])
    assert "needs more than the 0.0 GiB this disk has room for" in said
    assert not (kept.run_dir / "exec-1" / "out").exists()
