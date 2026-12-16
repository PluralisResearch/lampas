"""The ring's start barrier: every stage before the tail starts held (`remote.StartFlags.hold_for_go_s`), so it builds,
reports `stage.ready` in its event record and opens no link until its go (`pluralis.engine.control`), and `release`
lets them all open their links only once every one is built, the tail's own build already over, so no stage's
link-open wait spans a neighbour's build, a skew that runs past that wait on mixed boxes.

`release` waits for every held stage's `stage.ready`, all at once, each read from the copy of its event record that
streams here while it runs (`remote.STREAMED_FILE`), so the wait makes no call of its own, within BUILD_S. It then
reads every box's owner (`Box.refusal`), the tail's among them when the laptop answers it after the gos, all at once,
and only once every one is the run's writes every stage's go into its record folder on its box (GO), all at once, so a
provider's slow or refused owner read holds every stage, the gos land within one write of each other and the tail's
answer one write after them, or a look later when that write drops, on the same read (`Launcher._put`). It says in one
line each stage's build time, or which stage wasn't built, whose box isn't the run's or which took no go, and why. A
cross-box ring's tail asks the laptop for the release through the mailbox (RELEASE, which the laptop answers with
RELEASED, `released`), since only the laptop reaches the boxes; a one-box ring's driver releases its stages itself. A
record's line is read by the bytes the events sink writes (`json.dumps` with no spaces), so a line that isn't one of
its events says nothing of the build. Precedent: Kubernetes' readiness gate, as the engine's half names it. Left out: a
stage whose process ends with no event, which the wait gives up on only at BUILD_S.
"""

import re
import shlex
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Annotated, Final

import msgspec

from pluralis.cli.box import Box, unread
from pluralis.cli.detached import filled
from pluralis.cli.lines import say
from pluralis.cli.remote import PACING, PULL_BYTES, STREAM_S, STREAMED_FILE, RemoteStageProcess
from pluralis.cli.stops import Threads

RELEASE, RELEASED = "release.json", "released.json"
# units: seconds a held stage's build may take from its release's start before it is given up on. The setup budget the
# decision "a cold load against the link-open wait" set puts a stage's load and warm-up at about 25 s to 2 min, so this
# holds the slowest of it three and a half times over, room for a box at half the budgeted speed
BUILD_S: Final = 420.0
# units: seconds between two looks at a held stage's streamed record, a quarter of a pull's period
READY_POLL_S: Final = STREAM_S / 4
# units: seconds. A go's write is one call, asked again within its wait when its answer never came back
GO_S: Final = 2 * PACING.call_s
# why: the go a held stage waits for in its record folder and the version of it the stage speaks, as the engine's
# control interface (`pluralis.engine.control`) names them, which this package can't import; a ring whose two copies
# differ never serves, which the ring lane's rings started over ssh show
GO_FILE: Final = "go.json"
CONTROL_VERSION: Final = 1
# why: a held stage's go, written under a partial name in its record folder and then renamed, as the engine's own
# `write_go` writes one, so the stage never reads half of one
GO: Final = "printf '%s' @GO@ > @PARTIAL@ && mv -f @PARTIAL@ @PATH@"
# why: the events the wait reads and the two fields it reads of them, as the sink writes each, and the word a refusal
# says for each event that ends a stage before its `stage.ready`
READY_EVENT: Final = b'"event_name":"stage.ready"'
UNBUILT: Final = {
    b'"event_name":"engine.process.failed"': "failed",
    b'"event_name":"engine.process.stopped"': "stopped",
}
WARM_MS: Final = re.compile(rb'"warm_ms":(\d+)')
REASON: Final = re.compile(rb'"reason":"([^"\\]*)"')
NOT_HELD: Final = "no stage of this ring is held here; the laptop process that started them stopped"


class ReleaseAsk(msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True):
    """Every held stage let open its links at the ring's epoch `ring_epoch` once each is built, the tail built in
    `build_ms` milliseconds."""

    ring_epoch: Annotated[int, msgspec.Meta(ge=0)]
    build_ms: Annotated[int, msgspec.Meta(ge=0)]


class Released(msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True):
    """Every held stage was built and took its go, or why not."""

    refused: str | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class Held:
    """A stage before the tail started held: its node id, its box as its launch reaches it, its record folder there,
    and its process here, beside whose local record its event record streams."""

    node_id: str
    box: Box
    record_dir: str
    process: RemoteStageProcess


def ready(held: Held) -> int | str:
    """The held stage's build time in milliseconds once its streamed record holds its `stage.ready`, looked at every
    READY_POLL_S from where the last look's whole lines ended; why not when the record shows the stage failed or
    stopped first, or when BUILD_S passes first, the box's stop and the rental's deadline ending the wait at once."""
    wait, streamed, offset = held.box.wait(BUILD_S), held.process.record_dir.with_name(STREAMED_FILE), 0
    while True:
        lines, offset = _whole_lines(streamed, offset)
        for line in lines:
            if (seen := _readiness(line)) is not None:
                return seen
        if wait.pause(READY_POLL_S):
            return "was never built: the launcher stopped" if wait.stopped else f"wasn't built within {BUILD_S:g} s"


def go(held: Held, ring_epoch: int) -> str | None:
    """Write the held stage's go at `ring_epoch` into its record folder on its box (GO), its box's owner read just
    before (`release`), a write whose answer never came back asked again within GO_S (`Box.tried`); why not, else
    None."""
    path = f"{held.record_dir}/{GO_FILE}"
    record = msgspec.json.encode({"version": CONTROL_VERSION, "ring_epoch": ring_epoch}).decode()
    words = {"@GO@": record, "@PARTIAL@": f"{path}.tmp", "@PATH@": path}
    command = filled(GO, {marker: shlex.quote(value) for marker, value in words.items()})
    wait, what = held.box.wait(GO_S), f"the go of the {held.node_id} stage"
    status = held.box.tried(lambda: held.box.ssh(command, timeout_s=wait.left_s()), wait, what=what, again=unread)
    return None if status == 0 else f"the {held.node_id} stage took no go on its box (exit {status})"


def release(held: Sequence[Held], ring_epoch: int, *, tail_build_s: float, tail: Box | None = None) -> str | None:
    """Let the ring's held stages, `held` in ring order, open their links at `ring_epoch`, the tail built in
    `tail_build_s` seconds by then, in three steps, each over every stage at once: every build waited for (`ready`),
    every box's owner read (`Box.refusal`), the `tail`'s too when the caller answers it after the gos, then every go
    written (`go`), so the gos land within one write of each other and the tail's answer one write after them. Said in
    one line: each stage's build time, or each stage that wasn't built, each box that isn't the run's or each stage
    that took no go, and why, the stages then left for the caller to stop. Why the ring can't serve, else None."""
    built = _each(ready, held)
    refusals = [
        f"the {stage.node_id} stage {why}" for stage, why in zip(held, built, strict=True) if isinstance(why, str)
    ]
    if not refusals:
        # why: the tail's box among them, so the answer that starts the tail's links, written after the gos, makes no
        # owner read of its own while the stages' link-open waits run (`Launcher._released`)
        boxes = {f"the {stage.node_id}'s box": stage.box for stage in held} | (
            {} if tail is None else {"the tail": tail}
        )
        owners = _each(Box.refusal, list(boxes.values()))
        refusals = [f"{name} {why}" for name, why in zip(boxes, owners, strict=True) if why is not None]
    if not refusals:
        refusals = [why for why in _each(partial(go, ring_epoch=ring_epoch), held) if why is not None]
    if refusals:
        why = "; ".join(refusals)
        say(f"failed: {why}; the ring's stages stop and their records come home")
        return why
    builds = [
        f"{stage.node_id} {ms / 1000:.1f} s" for stage, ms in zip(held, built, strict=True) if isinstance(ms, int)
    ]
    builds.append(f"the tail {tail_build_s:.1f} s")
    say(f"released: every stage is built ({', '.join(builds)}); each opens its links")
    return None


def released(
    ask: ReleaseAsk | str,
    seats: Sequence[tuple[str, Box, str]],
    processes: Sequence[RemoteStageProcess] | None,
    tail: Box,
) -> Released:
    """The laptop's answer to a RELEASE: each stage of `seats`, its node id, its box and its record folder there, held
    in `processes`, released at the ask's epoch, `tail`'s owner read with theirs (`release`); why not when `ask` is why
    it isn't one, or no stage of its ring is held here (`processes` None)."""
    if isinstance(ask, str) or processes is None:
        return Released(refused=ask if isinstance(ask, str) else NOT_HELD)
    held = [
        Held(node_id=node_id, box=box, record_dir=record_dir, process=process)
        for (node_id, box, record_dir), process in zip(seats, processes, strict=True)
    ]
    return Released(refused=release(held, ask.ring_epoch, tail_build_s=ask.build_ms / 1000, tail=tail))


def _each[T, R](act: Callable[[T], R], items: Sequence[T]) -> list[R]:
    """`act` on every one of `items` at once, a thread each, the results in their order."""
    with Threads(max(len(items), 1)) as pool:
        return list(pool.map(act, items))


def _readiness(line: bytes) -> int | str | None:
    """What one line of a held stage's record says of its build: its time in milliseconds for its `stage.ready`, why
    not for its failure or stop, and None for any other line."""
    if READY_EVENT in line and (warm := WARM_MS.search(line)) is not None:
        return int(warm.group(1))
    for event, ended in UNBUILT.items():
        if event in line:
            found = REASON.search(line)
            reason = "no reason" if found is None else found.group(1).decode(errors="replace")
            return f"{ended} before it was built ({reason})"
    return None


def _whole_lines(path: Path, offset: int) -> tuple[list[bytes], int]:
    """The whole lines of the file at `path` from byte `offset` on, read no further than PULL_BYTES, and the offset
    past the last of them; none while the file isn't there."""
    if not path.is_file():
        return [], offset
    with path.open("rb") as record:
        record.seek(offset)
        data = record.read(PULL_BYTES)
    whole = data[: data.rfind(b"\n") + 1]
    return whole.splitlines(), offset + len(whole)
