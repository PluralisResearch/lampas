"""The command's name and the names its settings take from it, read with the standard library alone, so `-h` and
`--version` import no provider.

The command's name is the key of the package's one console script, read back from the installed package's metadata,
so it is defined once, in `pyproject.toml`. The owner's variable and the settings file's folder are named after it.
"""

import os
from functools import cache
from importlib.metadata import distribution
from pathlib import Path
from typing import Final

# why: the distribution this package installs as, whose metadata holds the command's name and version
DISTRIBUTION: Final = "pluralis-cli"
# why: the words that start the operator groups, which every line that names a command to run spells after the
# command's name
BOX: Final = "box"
PLACE: Final = "place"


@cache
def command() -> str:
    """The command's name, the key of the package's one console script."""
    (script,) = (entry for entry in distribution(DISTRIBUTION).entry_points if entry.group == "console_scripts")
    return script.name


def version() -> str:
    """The installed package's version."""
    return distribution(DISTRIBUTION).version


def owner_variable() -> str:
    """The environment variable that names the owner every label of a run carries."""
    return f"{command().upper()}_OWNER"


def settings_file() -> Path:
    """The settings file, `.env` in the command's folder under `~/.config`, read where the environment lacks a
    setting."""
    return Path.home() / ".config" / command() / ".env"


def state_dir() -> Path:
    """The command's folder under `$XDG_STATE_HOME`, `~/.local/state` when it's unset or empty, which holds what the
    command keeps between runs on this machine: each run's box keys and its placement history."""
    return Path(os.environ.get("XDG_STATE_HOME") or Path.home() / ".local" / "state") / command()


def shown(path: Path) -> str:
    """`path` as a message names it: from `~` when it sits under the home folder."""
    home = Path.home()
    return f"~/{path.relative_to(home)}" if path.is_relative_to(home) else str(path)
