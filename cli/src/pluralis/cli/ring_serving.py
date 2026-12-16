"""The placement's record of the cross-box ring run it serves (`pluralis.cli.ring_run`). The launcher writes it
whole and on the disk itself as a run begins, before any step, and only that run's teardown clears it, once it leaves
no box behind. While it stands, no other run on the placement starts and no other run's teardown acts on its boxes,
since only that run's teardown knows which boxes hold its records: a later run, or the teardown of an earlier one,
would preserve its own boxes and release the rest. It also holds the operator's commands that end what a run leaves,
and the part of a run's own record that its teardown reads back (`ring_run.begun`, `ring_run.recover`).
"""

import shlex
from collections.abc import Collection, Generator
from contextlib import contextmanager
from pathlib import Path
from typing import Final

import msgspec

from pluralis.cli import names
from pluralis.cli.durable import flushed, replaced
from pluralis.cli.names import PLACE
from pluralis.cli.placement.records import StepRefusedError
from pluralis.cli.provider import BoxId
from pluralis.cli.provision import held

SERVING_FILE: Final = "ring-run.json"


class Serving(msgspec.Struct, frozen=True, kw_only=True):
    """The run a placement serves: its run folder and the command that ends what it leaves."""

    run_dir: str
    teardown: str


def serving(place_dir: Path) -> Serving | None:
    """The run the placement serves, or None when no run's record stands there."""
    path = place_dir / SERVING_FILE
    return msgspec.json.decode(path.read_bytes(), type=Serving) if path.is_file() else None


@contextmanager
def unserved(place_dir: Path, *, command: str) -> Generator[None]:
    """The placement held for the block as `provision.held` holds it, `command` naming the commands that hold it, and
    refused while it serves a run, since a session's part runs on the run's boxes without holding the placement
    (`ring_session.ran`), so a step that would release or judge those boxes never reaches them."""
    with held(place_dir, command=command):
        if (other := serving(place_dir)) is not None:
            reason = f"refused: {place_dir} serves the run in {other.run_dir}; end it first: {other.teardown}"
            raise StepRefusedError(reason)
        yield


def began(place_dir: Path, run_dir: Path, teardown: str) -> None:
    """Record, whole and on the disk itself, that the placement serves the run in `run_dir`, ended by `teardown`."""
    replaced(place_dir / SERVING_FILE, msgspec.json.encode(Serving(run_dir=str(run_dir), teardown=teardown)).decode())


def ended(place_dir: Path, run_dir: Path) -> None:
    """Clear the placement's record of the run in `run_dir`, on the disk itself; a record of another run stays."""
    if (found := serving(place_dir)) is not None and found.run_dir == str(run_dir):
        (place_dir / SERVING_FILE).unlink()
        flushed(place_dir)


class RunRecord(msgspec.Struct, frozen=True, kw_only=True):
    """What a teardown reads back of a run's record (`begun`): its placement and, by role, each box's name and id."""

    placement: str
    boxes: dict[str, tuple[str, BoxId | None]]


def recovery(place_dir: Path, run_dir: Path) -> str:
    """The operator's command that ends what a run left on its boxes, its records preserved first (`recover`)."""
    return shlex.join(["tools/ring-run", "teardown", "--place-dir", str(place_dir), "--run-dir", str(run_dir)])


def destroyed(place_dir: Path, keep: Collection[str] = ()) -> str:
    """The operator's command that destroys every box the placement still holds but the candidates `keep` names,
    whatever records they hold."""
    kept = [word for name in keep for word in ("--keep", name)]
    return shlex.join([names.command(), PLACE, "release", "--run-dir", str(place_dir), "--all", *kept])
