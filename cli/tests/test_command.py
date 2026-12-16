"""The command as a user runs it: the console script the package installs, found beside this interpreter, and its entry
point with stderr a pseudo-terminal."""

import contextlib
import fcntl
import functools
import os
import pty
import select
import struct
import subprocess
import sys
import termios
import threading
import time
import tomllib
from collections.abc import Callable
from pathlib import Path

import pytest

from pluralis.cli import views
from pluralis.cli.console import RICH_MIN_COLUMNS, SPINNER_AFTER_S, screen, spinning
from pluralis.cli.dispatch import main, say

MANIFEST = Path(__file__).parents[1] / "pyproject.toml"
PROJECT = tomllib.loads(MANIFEST.read_text(encoding="utf-8"))["project"]
((NAME, _target),) = PROJECT["scripts"].items()
# why: the modules the help and the version answer without: those that call a provider, and Rich, which only a
# stream in the rich form loads
UNLOADED = (
    "pluralis.testing",
    "pluralis.cli.accounts",
    "pluralis.cli.aws",
    "pluralis.cli.gcp",
    "pluralis.cli.provider",
    "pluralis.cli.vast",
    "rich",
)
# units: columns. The pseudo-terminal's width unless a case sets COLUMNS: the narrowest the rich form draws on
COLUMNS = RICH_MIN_COLUMNS
# units: seconds between two reads of what the pseudo-terminal holds while the command writes to it
DRAIN_EVERY_S = 0.01
# why: what Rich writes for the terminal's own red, green, cyan and dim, and at a style's end
RED, GREEN, CYAN, DIM, END = "\x1b[31m", "\x1b[32m", "\x1b[36m", "\x1b[2m", "\x1b[0m"
# why: the terminal's control that erases the line the cursor is on, which ends a live region's frame
ERASE = "\x1b[2K"
# why: what `down gone` says after its outcome word, `{runs}` the folder that holds the runs
GONE = "no run is named gone in {runs}; give a run's name, or none for the live one\n"
# units: seconds the spinner case's step runs: past the spinner's delay by three of its redraws
STEP_S = SPINNER_AFTER_S + 3 * views.REDRAW_S
# why: the help as a user reads it with Flash's, Pro's and MiMo's records published: the one command a user runs, then
# the rerun's example, the records with Flash the default and Pro's and MiMo's note on their 11 and 8 cards, the
# options and the setup
HELP = f"""\
{NAME} reproduce [RECORD]                     rerun a published result beside ours

{NAME} reproduce deepseek-v4-flash --dry-run  check your setup, plan and price a rerun of a record, rent nothing

records  deepseek-v4-flash (the default); deepseek-v4-pro and mimo-v2.6-pro-rl need 11
         and 8 cards close together, so vast seats them less often
options  --dry-run      check only, rent nothing      --version      print the version
         --candidates   machines the search rents     -h             print this help
setup    VAST_API_KEY in the environment or ~/.config/{NAME}/.env, which only you
         may read; {NAME.upper()}_OWNER names the machines' owner, your user name by default
"""


@pytest.mark.model
@pytest.mark.assertion("COMMAND-1")
def test_the_installed_command_runs_the_package_entry_point():
    """A console script whose target the package doesn't hold installs a command that fails on every call, so the
    installed command must answer `-h` with its help, a command under its own name first, and a command line with
    nothing to run with its usage and exit 2."""
    command = Path(sys.executable).parent / NAME
    helped = subprocess.run([command, "-h"], capture_output=True, text=True, check=False)
    bare = subprocess.run([command], capture_output=True, text=True, check=False)
    assert (helped.returncode, helped.stdout.startswith(f"{NAME} reproduce ")) == (0, True)
    assert (bare.returncode, bare.stderr.startswith(f"usage: {NAME}")) == (2, True)


@pytest.mark.model
@pytest.mark.assertion("COMMAND-2")
def test_each_operator_group_runs_its_own_commands_and_only_help_operator_lists_them(tmp_path):
    """`box` and `place` hand the rest of the line to gpu-run's and placement's own parsers, whose exit status is the
    command's: each group's `-h` prints that parser's usage under the group's command line, a box destroy refused for
    a folder that holds no rental exits 2 as gpu-run does, `help operator` lists both groups and exits 0, and the
    user's `-h` names neither. A group word that reached no parser, or a status the hand-off dropped, would break every
    rental and placement an operator runs and every command a line tells them to copy. `help operator` also lists a
    preregistration's run, which the user's `-h` leaves out, so a user never reads a form that refuses them."""
    ((name, _target),) = tomllib.loads(MANIFEST.read_text(encoding="utf-8"))["project"]["scripts"].items()
    command = Path(sys.executable).parent / name
    box, place, listed, user, refused = (
        subprocess.run([command, *words], capture_output=True, text=True, check=False)
        for words in (
            ["box", "-h"],
            ["place", "-h"],
            ["help", "operator"],
            ["-h"],
            ["box", "destroy", "--run-dir", str(tmp_path)],
        )
    )
    rows = [line.split()[:2] for line in listed.stdout.splitlines()[1:3]]
    prereg = f"{name} reproduce PREREG.json"
    assert (box.returncode, box.stdout.startswith(f"usage: {name} box ")) == (0, True)
    assert (place.returncode, place.stdout.startswith(f"usage: {name} place ")) == (0, True)
    assert (listed.returncode, rows, prereg in listed.stdout) == (0, [[name, "box"], [name, "place"]], True)
    assert [form in user.stdout for form in (f"{name} box", f"{name} place", prereg)] == [False, False, False]
    assert (refused.returncode, "holds no rental's record" in refused.stdout) == (2, True)


@pytest.mark.model
@pytest.mark.assertion("COMMAND-3")
@pytest.mark.parametrize(
    ("word", "said"),
    [("-h", HELP), ("--version", f"{NAME} {PROJECT['version']}\n")],
    ids=["help", "version"],
)
def test_the_help_and_the_version_import_no_provider(monkeypatch, word, said):
    """`-h` and `--version` answer with no provider and no Rich and exit 0, in plain text on a terminal that takes
    colour: a provider's module or Rich imported on the way would make them as slow as its import, and the version is
    the installed package's. The help leads with the one command a user runs, `reproduce`, with neither `up` nor
    `down`, which only `help operator` lists, then a rerun of the default model's published record, and lists the
    published records with the default first; a help that named another command would send a first-time user past the
    one this release offers, and one that named no default, or a stage count models.json doesn't hold, would send a
    user to a ring vast seats less often than they think. The read keeps up with the write, so a help past 1,024 bytes,
    what macOS's terminal holds unread, never blocks on it."""
    script = (
        "import sys\nfrom pluralis.cli.dispatch import main\ncode = main([sys.argv[1]])\n"
        f"sys.stderr.write(repr((int(code), sorted(m for m in sys.modules if m.startswith({UNLOADED!r})))))"
    )
    # why: on_terminal makes this process's stderr the terminal, which the child takes as its stdout
    done, drawn = on_terminal(
        lambda: subprocess.run(
            [sys.executable, "-c", script, word], stdout=sys.stderr, stderr=subprocess.PIPE, text=True, check=True
        ),
        monkeypatch,
        {"TERM": "xterm-256color"},
    )
    assert (drawn, done.stderr) == (said, "(0, [])")


def on_terminal[T](run: Callable[[], T], monkeypatch: pytest.MonkeyPatch, env: dict[str, str]) -> tuple[T, str]:
    """What `run` returns, the command's entry point, one of its line printers or a child interpreter, run under `env`
    with stderr a pseudo-terminal as wide as `env`'s COLUMNS, or else COLUMNS, and what was written there, each line
    ending in a newline alone. The terminal is read while `run` writes and once it returns, so a writer past what a
    terminal holds unread, 1,024 bytes on macOS, never blocks on it."""
    for name in ("NO_COLOR", "FORCE_COLOR", "COLUMNS"):
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    leader, follower = pty.openpty()
    fcntl.ioctl(follower, termios.TIOCSWINSZ, struct.pack("HHHH", 24, int(env.get("COLUMNS", COLUMNS)), 0, 0))
    os.set_blocking(leader, False)
    chunks: list[bytes] = []
    ran = threading.Event()

    def drained() -> None:
        """What the terminal holds, read whenever it has some until `run` returns."""
        while not ran.is_set():
            select.select([leader], [], [], DRAIN_EVERY_S)
            with contextlib.suppress(BlockingIOError):
                while chunk := os.read(leader, 65536):
                    chunks.append(chunk)

    # why: the output is read before the terminal closes, since macOS drops what's unread once its last writer closes
    with open(follower, "w", encoding="utf-8") as stderr, contextlib.redirect_stderr(stderr):
        reader = threading.Thread(target=drained)
        reader.start()
        try:  # why: the reader ends however `run` does
            status = run()
        finally:
            ran.set()
            reader.join()
        with contextlib.suppress(BlockingIOError):
            while chunk := os.read(leader, 65536):
                chunks.append(chunk)
    os.close(leader)
    return status, b"".join(chunks).decode().replace("\r\n", "\n")


@pytest.mark.model
@pytest.mark.assertion("COMMAND-4")
@pytest.mark.parametrize(
    ("run", "setting", "code", "said"),
    [
        (functools.partial(main, ["down", "gone"]), {}, 2, f"{RED}refused{END}: {GONE}"),
        (functools.partial(main, ["down"]), {}, 0, f"{DIM}down{END}    no run is live\n"),
        # why: a step's line, since Rich drops a colour under NO_COLOR by itself but keeps dim
        (functools.partial(main, ["down"]), {"NO_COLOR": "1"}, 0, "down    no run is live\n"),
        # why: the form chosen, since Rich draws no escape on a dumb terminal by itself, nor its live footer
        (lambda: screen(sys.stderr).rich, {"TERM": "dumb"}, False, ""),
        (functools.partial(main, ["down", "gone"]), {"COLUMNS": str(COLUMNS - 1)}, 2, f"refused: {GONE}"),
        (functools.partial(main, ["down", "--json", "gone"]), {}, 2, f"refused: {GONE}"),
        (
            functools.partial(say, "verdict", "reproduced: 3 of 3 prompt classes within bounds of the record"),
            {},
            None,
            f"{DIM}verdict{END} {GREEN}reproduced{END}: 3 of 3 prompt classes within bounds of the record\n",
        ),
        (
            functools.partial(say, "verdict", "not reproduced: prose is 18.4% under the record's rate"),
            {},
            None,
            f"{DIM}verdict{END} not reproduced: prose is 18.4% under the record's rate\n",
        ),
        (
            functools.partial(say, "kept", "b3 stays, since copying its records back failed (scp exit 1)"),
            {},
            None,
            f"{DIM}kept{END}    b3 stays, since copying its records back failed (scp exit 1)\n",
        ),
        (
            functools.partial(say, "price", "about 40 USD to the 2 h deadline"),
            {},
            None,
            f"{DIM}price{END}   about 40 USD to the 2 h deadline\n",
        ),
    ],
    ids=[
        "a refusal",
        "a step",
        "a step under NO_COLOR",
        "the form under TERM=dumb",
        "a refusal a column too narrow",
        "a refusal under --json",
        "reproduced",
        "not reproduced",
        "failed mid-clause",
        "two quantities",
    ],
)
def test_the_command_colours_its_lines_only_on_a_terminal_that_takes_colour(
    monkeypatch, tmp_path, run, setting, code, said
):
    """On a terminal RICH_MIN_COLUMNS wide, a refusal's outcome word is the terminal's red, `reproduced` opening a
    verdict its green and a step's word its dim, and nothing else is coloured: not `not reproduced`, not `failed`
    inside a clause, and no quantity in a line that holds two. Under NO_COLOR or TERM=dumb, a column narrower, or
    under `down --json`, the same terminal takes the plain form, its lines with no escape byte. `down` with no run
    reaches no provider, so it runs whole here. A colour on the wrong word would tell the user a step failed when it
    didn't, or that a record reproduced when it didn't; an escape under NO_COLOR would break a terminal or a log that
    asked for none, a dumb terminal never draws the rich form's live footer, so a serving run would show no status, a
    narrower terminal has no room for the ring table, and a program reading `--json`'s stderr would find escapes in
    the line it parses."""
    env = {"HOME": str(tmp_path), "XDG_DATA_HOME": str(tmp_path), "TERM": "xterm-256color", **setting}
    assert on_terminal(run, monkeypatch, env) == (code, said.format(runs=tmp_path / NAME / "runs"))


@pytest.mark.model
@pytest.mark.assertion("COMMAND-4")
def test_a_step_that_outlasts_its_spinners_delay_leaves_its_own_line_where_the_spinner_drew(monkeypatch):
    """A step that runs past SPINNER_AFTER_S shows its word, a spinner and the time it has run, `1 s` in cyan, and
    when it ends the spinner's line is erased and the step's own line takes its place, its one quantity in cyan, so
    the scrollback holds the step's line alone, as the plain form does. A spinner left behind would put a stale
    frame above every long step's line, and one that never drew would leave a long step looking stuck."""

    def step() -> None:
        with spinning(screen(sys.stderr), "probe"):
            time.sleep(STEP_S)
        say("probe", "105 links, median RTT 5.8 ms")

    _, drawn = on_terminal(step, monkeypatch, {"TERM": "xterm-256color"})
    frames, _, last = drawn.rpartition(ERASE)
    assert (f"{DIM}probe{END}   " in frames, f"{CYAN}1 s{END}" in frames, last) == (
        True,
        True,
        f"{DIM}probe{END}   105 links, median RTT {CYAN}5.8 ms{END}\n",
    )
