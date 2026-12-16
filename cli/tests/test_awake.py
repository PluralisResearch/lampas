"""What keeps `up` going when its user walks away (UP-4): a hangup reaches neither the command nor the
processes it starts, and the laptop's sleep inhibitor holds while the run lasts and ends with it. Real processes and
signals; the inhibitor is a stand-in program on PATH, since the real one would keep the test machine awake."""

import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from pluralis.cli import awake

# units: seconds a test waits for the stand-in inhibitor to write what it was given
STARTED_S = 5.0
HANGUP_CHILD = "import os, signal; os.kill(os.getpid(), signal.SIGHUP); print('child')"
# why: the process runs as `up` does, with a thread already running when the hangup is ignored, as numpy's BLAS pool
# runs once loaded on Linux, and the command's stops and shield around a step's own stops (`up.run_in`); inside them
# the process, and a child it starts after, each send themselves SIGHUP, as a closed terminal sends it
HANGUP = f"""
import os, signal, subprocess, sys, threading
from pluralis.cli.awake import hangup_ignored
from pluralis.cli.stops import interrupts, shielded
threading.Thread(target=threading.Event().wait, daemon=True).start()
hangup_ignored()
with interrupts(), shielded(), interrupts():
    os.kill(os.getpid(), signal.SIGHUP)
    subprocess.run([sys.executable, "-c", {HANGUP_CHILD!r}], check=True)
    print("parent")
"""


@pytest.mark.model
@pytest.mark.assertion("UP-4")
def test_a_hangup_reaches_neither_the_command_nor_what_it_starts():
    """A process with a thread already running ignores the hangup, sets `up`'s stops around a step, sends itself
    SIGHUP and starts a child that sends itself one too; each carries on to print its line. A hangup blocked in the
    main thread alone still reaches the running thread, and a stop's handler set over the ignore takes it back; either
    ends the run when the terminal closes."""
    done = subprocess.run([sys.executable, "-c", HANGUP], capture_output=True, text=True, timeout=30, check=False)
    assert (done.returncode, done.stdout) == (0, "child\nparent\n")


@pytest.mark.model
@pytest.mark.assertion("UP-4")
def test_the_sleep_inhibitor_holds_for_this_process_while_the_run_lasts_and_ends_with_it(tmp_path, monkeypatch):
    """On macOS, `caffeinate -i -w PID` runs for this process while the block runs and has ended once it returns; an
    inhibitor left running would keep the laptop awake after the run, and one given another pid would stop watching
    the run."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    stand_in = bin_dir / "caffeinate"
    stand_in.write_text(f'#!/bin/sh\necho "$$ $*" > {tmp_path}/given\nexec /bin/sleep 600\n', encoding="utf-8")
    stand_in.chmod(0o755)
    monkeypatch.setenv("PATH", str(bin_dir))
    given = tmp_path / "given"
    with awake.kept_awake("darwin") as line:
        until = time.monotonic() + STARTED_S
        while not given.is_file() and time.monotonic() < until:
            time.sleep(0.01)
        pid, words = given.read_text(encoding="utf-8").split(" ", 1)
    assert (line, words) == ("this laptop stays awake until the run ends", f"-i -w {os.getpid()}\n")
    with pytest.raises(ProcessLookupError, match="No such process"):
        os.kill(int(pid), 0)


@pytest.mark.unit
@pytest.mark.assertion("UP-4")
@pytest.mark.parametrize(
    ("platform", "line"),
    [
        (
            "linux",
            "this laptop can't keep itself awake (systemd-inhibit isn't installed); keep it awake until the run ends",
        ),
        ("win32", "this laptop can't keep itself awake here; keep it awake until the run ends"),
    ],
    ids=["inhibitor not installed", "platform with none"],
)
def test_a_run_without_an_inhibitor_says_so_and_goes_on(tmp_path: Path, monkeypatch, platform, line):
    """Where no inhibitor can run, the run goes on and its line tells the user to keep the laptop awake; a run that
    stopped there, or said nothing, would leave the user to find out from a ring that died with the laptop's sleep."""
    monkeypatch.setenv("PATH", str(tmp_path))
    with awake.kept_awake(platform) as said:
        pass
    assert said == line


@pytest.mark.unit
@pytest.mark.assertion("UP-4")
def test_the_linux_inhibitor_watches_this_process():
    """On Linux, systemd-inhibit holds while GNU tail waits on this process's pid; a pid left as its placeholder makes
    tail exit at once and the inhibitor with it."""
    words = awake.inhibitor("linux", pid=4321)
    assert words is not None
    assert "--pid=4321" in words
