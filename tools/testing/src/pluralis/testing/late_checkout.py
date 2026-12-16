"""A checkout whose stage builds late (`late_checkout`): a ring's stage started from it reads its input, and so its
manifest, LATE_S seconds after its neighbours read theirs, as a stage on a slower box ends its build that much later.
LATE_S is past the link-open wait, so its neighbours give up on it before it is built unless every stage opens its
links only once all are built (`pluralis.cli.barrier`).

The checkout holds one file, its interpreter (LATE_PYTHON), which runs the real checkout's interpreter for every
command but a stage process (`-m pluralis.engine`), whose input reaches it through a pipe that starts copying late.
"""

import shlex
from pathlib import Path
from typing import Final

from pluralis.engine.config import LINK_OPEN_TIMEOUT_S

# units: seconds, the link-open wait and 5 more
LATE_S: Final = LINK_OPEN_TIMEOUT_S.value + 5.0
LATE_PYTHON: Final = """#!/bin/sh
case " $* " in
*" pluralis.engine "*) { sleep @LATE@; exec cat; } | @REAL@ "$@"; exit $? ;;
esac
exec @REAL@ "$@"
"""


def late_checkout(folder: Path, checkout: Path, late_s: float) -> Path:
    """`checkout` itself for a `late_s` of 0; else `folder`, made a checkout that runs `checkout`'s interpreter, except
    that a stage process it starts reads its input `late_s` seconds late."""
    if not late_s:
        return checkout
    python = folder / ".venv" / "bin" / "python"
    python.parent.mkdir(parents=True)
    real = shlex.quote(str(checkout / ".venv" / "bin" / "python"))
    python.write_text(LATE_PYTHON.replace("@LATE@", f"{late_s:g}").replace("@REAL@", real), encoding="utf-8")
    python.chmod(0o755)
    return folder
