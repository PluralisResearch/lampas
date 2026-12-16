"""What keeps a run going when its user walks away from the laptop: closing the terminal doesn't end it, and the
laptop doesn't sleep while it runs.

`hangup_ignored` ignores the hangup signal (SIGHUP) in the whole process, as `nohup` does, so the kernel drops it
whichever thread it would go to, threads a library started as it loaded among them (numpy's BLAS pool on Linux), the
steps' stops leave it ignored (`pluralis.cli.stops`), and every child inherits the ignore at exec. A closed
terminal makes a write to it fail, so the run's lines go to its log alone from then on (`console.Lines`). `kept_awake`
holds the platform's sleep inhibitor for as long as its block runs and for no longer than this process lives:
`caffeinate -i -w PID` on macOS, and on Linux `systemd-inhibit` round GNU tail's wait for this process. Unverified: it
starts in a session of its own, so no key typed at the terminal ends it before the run ends: a ^C that sends the run's
steps to their teardown, which still needs the laptop awake, reaches this process alone, as it does the tunnel and the
box calls. A platform with neither, or one whose inhibitor isn't installed, runs without one, and the line says so.
"""

import os
import signal
import subprocess
import sys
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from typing import Final

from pluralis.cli import stops
from pluralis.cli.names import command

# why: the inhibitor's command line by platform, PID standing for this process's id and WHO for the command's name,
# each ending once the process dies
INHIBITORS: Final = {
    "darwin": ("caffeinate", "-i", "-w", "PID"),
    "linux": (
        "systemd-inhibit",
        "--what=sleep:idle",
        "--who=WHO",
        "--why=a ring is serving",
        "--mode=block",
        "tail",
        "--pid=PID",
        "-f",
        "/dev/null",
    ),
}
# units: seconds an inhibitor has to end once asked
INHIBITOR_STOP_S: Final = 5.0
# units: seconds after its start at which an inhibitor still running is taken to hold; one given a bad command line
# ends before then
INHIBITOR_SETTLE_S: Final = 0.2


def hangup_ignored() -> None:
    """Ignore SIGHUP in this process, so it and its children outlive a closed terminal. The ignore is the process's
    own, where a signal mask is a thread's: a mask set in the main thread leaves each thread already running free to
    take the hangup, and Python runs the handler a later step set for it all the same."""
    signal.signal(signal.SIGHUP, signal.SIG_IGN)


def inhibitor(platform: str = sys.platform, pid: int | None = None) -> Sequence[str] | None:
    """The sleep inhibitor's command line on `platform` for the process `pid`, this one by default; None for a
    platform with none."""
    words = INHIBITORS.get(platform)
    if words is None:
        return None
    given = str(os.getpid() if pid is None else pid)
    return [word.replace("PID", given).replace("WHO", command()) for word in words]


@contextmanager
def kept_awake(platform: str = sys.platform) -> Generator[str]:
    """The platform's sleep inhibitor held while the block runs, ended when it ends; the block gets the line that says
    which inhibitor holds, or that none does."""
    words = inhibitor(platform)
    if words is None:
        yield "this laptop can't keep itself awake here; keep it awake until the run ends"
        return
    try:  # boundary: the inhibitor is another program, which may not be installed
        process = subprocess.Popen(  # noqa: S603  # why: a fixed command line, no shell
            words,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
    except OSError:
        yield f"this laptop can't keep itself awake ({words[0]} isn't installed); keep it awake until the run ends"
        return
    stops.pause(INHIBITOR_SETTLE_S)
    if process.poll() is not None:
        yield f"this laptop can't keep itself awake ({words[0]} ended at once); keep it awake until the run ends"
        return
    try:  # why: the inhibitor ends however the block ends
        yield "this laptop stays awake until the run ends"
    finally:
        process.terminate()
        try:  # boundary: an inhibitor that doesn't end when asked is killed
            process.wait(INHIBITOR_STOP_S)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
