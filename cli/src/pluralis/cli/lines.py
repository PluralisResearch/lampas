"""The operator's lines for the commands that rent and run boxes (the CLI's `box` and `place` groups) and land pull
requests (`tools/land`): one line each, and the start of every command a line asks the operator to run. A line stdout
refuses, as a closed terminal or a pipe no one reads refuses it, is dropped (`written`), so no line ends the work that
says it, a release's destroys among them. `written` serves every stream the CLI's lines go to, the console's and
`down`'s too, and sits here so a module that only says a line never imports the console."""

from collections.abc import Callable
from datetime import UTC, datetime
from typing import Final

from pluralis.cli.names import BOX, PLACE, command

# why: the operator groups as an operator types them, so a line's command to copy runs as printed
BOX_COMMAND: Final = f"{command()} {BOX}"
PLACE_COMMAND: Final = f"{command()} {PLACE}"


def say(message: str) -> None:
    """One line for the operator, with the time."""
    tell(f"{datetime.now(UTC).isoformat(timespec='seconds')} {message}")


def tell(message: str) -> None:
    """One bare line for the operator, for a command whose lines are read by their first word (`tools/land`)."""
    written(lambda: print(message, flush=True))


def written(draw: Callable[[], object]) -> bool:
    """Run `draw`, one write to a stream; whether the stream still takes writes."""
    try:  # boundary: a terminal or pipe that closed, or a log on a full disk, fails the write; the other takes lines
        draw()
    except OSError:
        return False
    return True
