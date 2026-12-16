"""A tool that uvx runs, found once a process: the executable in the environment uvx makes for the tool's requirement,
asked of the uvx on PATH once and kept by that uvx's path, so every call after starts the tool directly. A uvx that a
call starts resolves the requirement again and writes uv's cache, about half a second a start, and two such starts at
once race there (uv's "Failed to write to the client cache"). The vast CLI runs this way where none is on PATH
(`pluralis.cli.vast.command`), so the lookup is a process's first vast call's first step, and uvx runs in a session of
its own as that call does (`pluralis.cli.vast.Vast.call`): neither the operator's ^C at the terminal nor a closed
terminal's hangup reaches it, so a teardown that only notes them (`pluralis.cli.stops.shielded`) still reads its boxes.
"""

import os
import shutil
import subprocess
import threading
import time
from collections.abc import Collection, Sequence
from pathlib import Path
from typing import Final

from pluralis.cli.deadline import communicated
from pluralis.cli.stops import ended_with_session, held

PROGRAM: Final = "uvx"
# why: what the environment's interpreter runs, given the tool's name: the path of that executable among the
# environment's scripts, or None
WHERE: Final = "import shutil, sys, sysconfig; print(shutil.which(sys.argv[1], path=sysconfig.get_path('scripts')))"
# units: characters of uv's own words a reason keeps
SAID_LIMIT: Final = 300

# why: the executable each uvx found for a requirement and a name, asked once a process, and the lock that holds the
# calls that ask at once to one uvx between them
_FOUND: Final[dict[tuple[str, str, str], tuple[str]]] = {}
_FINDING: Final = threading.Lock()


def executable(
    requirement: str, name: str, *, options: Sequence[str], bound_s: float, hidden: Collection[str] = ()
) -> tuple[str] | str:
    """The words that run `name`, the executable in the environment the uvx on PATH makes for `requirement` with
    `options`, asked of that uvx once a process (WHERE) and kept; the calls that ask while it is asked wait for its
    answer. uvx runs in a session of its own, and one this call leaves running, at `bound_s` or on an interrupt of this
    process, in a pool's worker its pool's stop among them (`pluralis.cli.deadline.communicated`), is killed with the
    session, the Python it runs WHERE in among it; a stop that lands while uvx starts waits until it can be killed
    (`pluralis.cli.stops.held`). The environment's variables `hidden` names stay out of uvx's.
    Why not, kept for no later call, when no uvx is on PATH, or uvx fails, takes past `bound_s` or names no executable
    file."""
    if (uvx := shutil.which(PROGRAM)) is None:
        return f"no {PROGRAM} is on PATH"
    with _FINDING:
        if (uvx, requirement, name) not in _FOUND:
            argv = (uvx, *options, "--from", requirement, "python", "-c", WHERE, name)
            env = {variable: value for variable, value in os.environ.items() if variable not in hidden}
            with (
                held() as release,
                subprocess.Popen(  # noqa: S603  # why: the uvx found on PATH, its arguments a list, no shell
                    argv,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    env=env,
                    start_new_session=True,
                ) as child,
            ):
                try:  # why: uvx past its bound, or left running by a stop, is killed with its session and reaped
                    release()
                    end = time.monotonic() + bound_s
                    read = communicated(child, lambda: end - time.monotonic())
                finally:
                    ended_with_session(child)
            # why: uvx past its bound finds nothing, and the next call asks it again
            if read is None:
                return f"{PROGRAM} gave no {requirement} within {bound_s:.1f} s"
            out, err = read
            path = out.decode(errors="replace").strip()
            if child.returncode != 0 or not Path(path).is_absolute() or not os.access(path, os.X_OK):
                said = " ".join(err.decode(errors="replace").split())[:SAID_LIMIT] or f"it printed {path!r:.100}"
                return f"{PROGRAM} gave no {requirement} (exit {child.returncode}: {said})"
            _FOUND[uvx, requirement, name] = (path,)
        return _FOUND[uvx, requirement, name]
