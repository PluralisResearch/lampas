"""The stage's control interface with the program that starts a ring, version CONTROL_VERSION: the readiness a stage
reports once it is built, and the go it waits for before it opens its successor's link.

The links form a ring, so a stage whose neighbour is still building would spend its link-open wait on that neighbour's
load and captures. A stage started with `hold_for_go_s` (the CLI's `--hold-for-go SECONDS`) builds, loading its layers
and warming its first slot (on a GPU, capturing that slot's graphs) and on the tail loading and warming its drafter,
then emits `stage.ready` with its ring epoch, its build's wall time in milliseconds and its live graphs, and holds
before it opens its successor's link until the launcher writes GO_FILE into the stage's record folder: a `Go` record
naming this version and the manifest's ring epoch. The launcher writes it with `write_go` once every stage has
reported ready, so every link-open wait starts with every stage built. A go of another version or epoch is refused by
name, and so is a file that is no go record: one past MAX_GO_BYTES, refused before it is read whole, or bytes msgspec
can't decode as one, invalid UTF-8 among them. No go within the seconds the launcher gave ends the stage: the launcher
knows how long its slowest stage's build may take at the ring's session count, so it sizes the wait. The stage's stop
ends the hold within WAIT_POLL_S, and the stage then ends as stopped with no link opened. A stage started without the
hold opens its link at once.
Precedent: Kubernetes' readiness gate, a pod that reports ready and receives traffic only once an outside controller
marks the gate passed. Left out: a go over the network, since the launcher already reaches each stage's record folder;
and the warm-up of every slot after the first and of the sampler's graphs before ready that the decision "Warm all
before ready" asks for, so those are still made at their first use. A V4 or MiMo stage's first slot runs every step it
can meet at load, its prompt and verify chunks included, which builds every kernel its frames launch.
"""

import threading
import time
from enum import StrEnum
from pathlib import Path
from typing import Final

import msgspec

from pluralis.engine.config import WAIT_POLL_S

# why: the version of the readiness event's fields and the go record, which a launcher and a stage must share
CONTROL_VERSION: Final = 1
# why: the file a launcher writes into a held stage's record folder to let it open its successor's link
GO_FILE: Final = "go.json"
# units: bytes. why: a go record is two integers in under 64 bytes, so a file past this bound is refused unread
MAX_GO_BYTES: Final = 4_096
_PARTIAL: Final = ".tmp"


# why: in the engine, beside the stage's command line and ready line, until the daemon's workload contract package
# holds the launcher's control interface
class Go(msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True):
    """The launcher's go for one stage: the control version it speaks and the ring epoch it starts."""

    version: int
    ring_epoch: int


class GoFault(StrEnum):
    """Why a held stage refuses to open its link."""

    MISMATCH = "go_mismatch"
    TIMEOUT = "go_timeout"


class GoRefusedError(RuntimeError):
    """A held stage's go that names another control version or ring epoch, is not a go record, or never came."""

    def __init__(self, fault: GoFault, detail: str) -> None:
        self.fault = fault
        super().__init__(f"{fault.value}: {detail}")


def write_go(record_dir: Path, ring_epoch: int) -> Path:
    """Write the go for the stage whose record folder is `record_dir`, at ring epoch `ring_epoch`, under a partial name
    first and then renamed, so a stage never reads half of it; the path written."""
    path = record_dir / GO_FILE
    partial = path.with_name(GO_FILE + _PARTIAL)
    partial.write_bytes(msgspec.json.encode(Go(version=CONTROL_VERSION, ring_epoch=ring_epoch)))
    partial.replace(path)
    return path


def wait_for_go(record_dir: Path, ring_epoch: int, halt: threading.Event, *, wait_s: float) -> Go | None:
    """The go in `record_dir`, read once it exists, polled every WAIT_POLL_S for at most `wait_s` seconds; None once
    `halt`, the stage's stop, is set first. A file past MAX_GO_BYTES or that isn't a go record, or a go that names
    another control version or ring epoch, raises `GoRefusedError` (MISMATCH), and none within `wait_s` raises it with
    TIMEOUT."""
    path = record_dir / GO_FILE
    deadline = time.monotonic() + wait_s
    while not path.exists():
        if time.monotonic() >= deadline:
            raise GoRefusedError(GoFault.TIMEOUT, f"no {GO_FILE} in {record_dir} within {wait_s} s")
        if halt.wait(WAIT_POLL_S.value):
            return None
    with path.open("rb") as file:
        data = file.read(MAX_GO_BYTES + 1)
    if len(data) > MAX_GO_BYTES:
        raise GoRefusedError(GoFault.MISMATCH, f"{path} is not a go record: it holds more than {MAX_GO_BYTES} bytes")
    # why: msgspec reports a malformed record as a DecodeError, and bytes inside a string that are not UTF-8 as a
    # UnicodeDecodeError
    try:  # boundary: the launcher's file is outside input, refused by name when it isn't a go record
        go = msgspec.json.decode(data, type=Go)
    except (msgspec.DecodeError, UnicodeDecodeError) as error:
        raise GoRefusedError(GoFault.MISMATCH, f"{path} is not a go record: {error}") from error
    if (go.version, go.ring_epoch) != (CONTROL_VERSION, ring_epoch):
        detail = (
            f"{path} names version {go.version}, epoch {go.ring_epoch}; this stage {CONTROL_VERSION}, {ring_epoch}"
        )
        raise GoRefusedError(GoFault.MISMATCH, detail)
    return go
