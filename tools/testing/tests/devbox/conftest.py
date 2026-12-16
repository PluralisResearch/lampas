"""The kept box the development box's tests run against, and the processes they run beside it. The rented box itself
cannot run here, so a kept box is a home folder here whose script runs for real through the stand-ins of
`../stand_in.py`, and the vast CLI is the stand-in of `../conftest.py`. A command a test runs beside its own calls, or
kills, runs in a process the `processes` fixture owns and ends after the test. The deadline guard's own tests, and
keep's reading of its word (DEVBOX-3), are `../test_guard.py`. A test module can't import this file, so each module
here holds the constants and helpers its own tests use.
"""

import fcntl
import json
import os
import signal
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from contextlib import suppress
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import pytest

from pluralis.cli.vast import Vast

INSTANCE_ID = 58020251


COMMIT = "63d61b8a3e21327c94e79d3a9c80c49682c58660"


GUARD_LABEL = "erfan-gpu-dev-1a2b3c4d"


# why: the record the provider shows for a kept box that runs, with a direct ssh port
KEPT_RUNNING: dict[str, object] = {
    "id": INSTANCE_ID,
    "label": GUARD_LABEL,
    "actual_status": "running",
    "intended_status": "running",
    "status_msg": "Successfully loaded nvidia/cuda:13.0.3-devel-ubuntu24.04",
    "public_ipaddr": "127.0.0.1",
    "ports": {"22/tcp": [{"HostPort": "2222"}]},
}


def kept_record(run_dir: Path, cli: Vast, *, deadline_in_s: int, execs: list[dict[str, object]]) -> None:
    """The record of a kept box whose deadline is `deadline_in_s` from now, as keep and the execs write it."""
    record = {"label": GUARD_LABEL, "commit": COMMIT, "instance": INSTANCE_ID, "state": "kept", "vastai": cli.cli}
    record |= {"kind": "kept", "deadline": int(time.time()) + deadline_in_s, "profile": False, "execs": execs}
    run_dir.mkdir(exist_ok=True)
    (run_dir / "rental.json").write_text(json.dumps(record), encoding="utf-8")


@dataclass(frozen=True, slots=True, kw_only=True)
class KeptBox:
    """A kept box run here: its home folder, its run folder on this machine, the commit an exec ships and the ids the
    stand-in vast CLI lists."""

    home: Path
    run_dir: Path
    commit: str
    listed: Callable[[], list[int]]


@pytest.fixture
def kept(tmp_path: Path, repository: Path, stand_in, program: Path, box_home: Path) -> KeptBox:
    """A box as keep leaves it, run here: its home holds the checkout of the repository's first commit, its record is
    a kept box's two hours from its deadline, and the provider shows it running. The repository then gains the commit
    an exec ships, whose tools/gpu-setup records the commit it ran at."""
    subprocess.run(("git", "clone", "-q", str(repository), str(box_home / "work")), check=True)
    (repository / "tools").mkdir()
    (repository / "tools" / "gpu-setup").symlink_to(program)
    git = ("git", "-c", "user.name=Test", "-c", "user.email=test@example.invalid")
    for step in (("add", "tools/gpu-setup"), ("commit", "-q", "-m", "the commit an exec ships")):
        subprocess.run((*git, *step), check=True)
    commit = subprocess.run(("git", "rev-parse", "HEAD"), check=True, capture_output=True, text=True).stdout.strip()
    cli = stand_in(tmp_path / "cli", [KEPT_RUNNING])
    kept_record(tmp_path / "run", cli.vast, deadline_in_s=7200, execs=[])
    return KeptBox(home=box_home, run_dir=tmp_path / "run", commit=commit, listed=cli.listed)


# units: seconds. How long a test waits for a step of an exec it runs beside another
STEP_WAIT_S = 10.0


def wait_until(happened: Callable[[], bool]) -> bool:
    """Whether `happened` comes true within STEP_WAIT_S."""
    end = time.monotonic() + STEP_WAIT_S
    while not happened() and time.monotonic() < end:
        time.sleep(0.01)
    return happened()


def session_groups(session: int) -> set[int]:
    """The process groups of the live processes in the session `session`, zombies left out. A command a test starts
    leads a session of its own, and every process it starts stays in that session, coreutils' timeout and the group
    it moves to included, so its session holds all of them however their parents ended."""
    listing = subprocess.run(("ps", "-A", "-o", "pid=,pgid=,stat="), capture_output=True, text=True, check=True)
    groups: set[int] = set()
    for line in listing.stdout.splitlines():
        pid, group, state = line.split()
        # why: macOS's ps prints 0 for every session, so each process's session is read from the kernel, and a
        # process can end between the listing and that read
        with suppress(ProcessLookupError):
            if not state.startswith("Z") and os.getsid(int(pid)) == session:
                groups.add(int(group))
    return groups


def killed(session: int) -> bool:
    """Whether the session `session` holds no live process, after each of its process groups is sent SIGKILL."""
    groups = session_groups(session)
    for group in groups:
        # why: a group can end between the listing and the signal, and macOS refuses a signal to a group whose
        # processes have all exited before their parents reap them
        with suppress(ProcessLookupError, PermissionError):
            os.killpg(group, signal.SIGKILL)
    return not groups


def lock_free(lock: Path) -> bool:
    """Whether no process holds the box's lock file `lock`, which an exec's run holds from flock(1) down."""
    with lock.open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
    return True


type Started = subprocess.Popen[bytes]


class Processes:
    """Box commands a test runs beside it in processes of their own, as a second terminal runs one. Each
    leads a new session, which holds every process of the run it starts on the box run here, coreutils' timeout's own
    process group included, and that run goes on when the test kills the command. `end` releases every wait of that
    box, then waits for each session to empty and for the box's lock, which every process of an exec's run holds from
    flock(1) down. It kills every process group of a session still running STEP_WAIT_S later, past the bound of every
    command these tests run on the box, so nothing the test started outlives it."""

    def __init__(self, home: Path) -> None:
        self.home = home
        self.started: list[subprocess.Popen[bytes]] = []

    def start(self, argv: list[str], *, driver: tuple[str, ...] = ("-m", "pluralis.cli", "box")) -> Started:
        """The box group's command `argv`, run by `driver`, the CLI itself unless a test names another, its input
        closed and its output dropped."""
        command = (sys.executable, *driver, *argv)
        process = subprocess.Popen(
            command, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, start_new_session=True
        )
        self.started.append(process)
        return process

    def ended(self, process: subprocess.Popen[bytes]) -> bool:
        """Whether `process`, reaped, and every other process of its session end within STEP_WAIT_S."""
        return wait_until(lambda: process.poll() is not None and not session_groups(process.pid))

    def end(self) -> list[str]:
        """Release every wait of the box run here, then wait for each session and for the box's lock; what still ran
        STEP_WAIT_S later, every process group of its session killed."""
        (self.home / "release").touch()
        for hold in ("hold", "hold-mkdir"):
            (self.home / hold).unlink(missing_ok=True)
        running = [process for process in self.started if not self.ended(process)]
        for process in running:
            wait_until(partial(killed, process.pid))
            process.wait()
        left = [f"the session of {process.args} was killed" for process in running]
        return left if wait_until(lambda: lock_free(self.home / "exec.lock")) else [*left, "the box's lock is held"]


@pytest.fixture
def processes(box_home: Path) -> Iterator[Processes]:
    """The processes the test starts beside it, ended after the test however it ended. One still running past the
    bound fails the test, since it would have outlived it."""
    started = Processes(box_home)
    yield started
    assert started.end() == []


@pytest.fixture
def stand_in_mkdir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, program: Path) -> None:
    """The stand-in mkdir first on PATH, and so on the box's, where it holds the box's script while it makes the folder
    `hold-mkdir` in the box's home names, or fails to make the one `fail-mkdir` names."""
    folder = tmp_path / "held-tools"
    folder.mkdir()
    (folder / "mkdir").symlink_to(program)
    monkeypatch.setenv("PATH", os.pathsep.join((str(folder), os.environ["PATH"])))
