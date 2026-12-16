"""The tail's half of a cross-box ring whose stages before the tail the laptop starts and stops over each box's own key
(`pluralis.cli.launcher`), so the driver on the tail holds no key to another box and reaches none.

A stage process serves one manifest, so each benchmark run starts a ring of its own (`pluralis.testing.bench`), and the
tail asks the laptop for its stages through a mailbox: a folder on the tail's own box, which the plan names
(`plan.RingPlan.mailbox`) and the laptop reads over the tail's own key while it polls the driver or a part. Each ask
gets a folder of its own there, named by the run's id, which no other run shares, and every file in it is written whole
under its final name, so a reader never sees half of one: the tail's by one rename (`durable.replaced`), and the
laptop's answers by one link that takes the name only while it is free, so none replaces the tail's own. A ring's ask
goes in four steps, the tail writing the odd files and the laptop the even ones: START (which run, and the engine's
flags every stage takes), STARTED (each stage's address, the head first, or why none started), MANIFEST (the ring's
epoch manifest, which the tail builds from those addresses and its own), DELIVERED (each stage reads it, or why not),
then CLOSE once the tail's node has closed its links, and CLOSED once the laptop has stopped every stage, proven each
record it copied home and put each in an archive here, `<node id>.tar`, naming each record that never came back with
why, or why it refused the CLOSE, its stages then still held. A stage's replay (`pluralis.testing.ring_replay`) is one
more ask, REPLAY, which REPLAYED answers with the replay's exit status on the stage's own box, or why the laptop sent
none, as for a box whose owner it reads as another's.

Between DELIVERED and CLOSE, once its own build is over, the tail asks RELEASE (the ring's epoch and its build time),
which the laptop answers with RELEASED once every stage, each started held, is built and has its go
(`pluralis.cli.barrier`), or with why not, so no stage's link-open wait spans a neighbour's build.

The tail waits for each answer within a bound derived from the laptop's steps for it, each bounded in turn, so a laptop
still within its steps is never given up on. Past it the run stops at that ask, refused by name (`MailboxError`), as
when the laptop sleeps or its network drops, since only the laptop starts and stops a ring's stages. The tail then
writes the answer itself, a refusal saying so, and the run's stop in the mailbox (`ring_setup.RUN_STOPPED`), so its
driver runs no later step and asks no replay, and a laptop back later never works an answered ask, so it starts no
stage for a run that has stopped, and a close's stages stay held until its answering ends, which stops each and brings
its record home (`launcher.answering`), the tail sent nothing. The run then resumes from its records. It reads an
answer no further than ANSWER_BYTES. A stage's record takes at most RECORD_ROOM_BYTES at either end: the laptop's copy
of it off its box is held to that room (`Box.room_bytes`), and the tail unpacks it only once its members would take no
more than that here (`pack.unpacked_bytes`), with tarfile's `data` filter, which refuses a path outside the folder, a
link out of it and a device file; it is read as the stage's history only once it is proven whole against the manifest
its box wrote (`stage_history.proven_history`), and its archive is removed once unpacked or refused, so the mailbox
keeps no second copy of any record. Left out: a laptop that restarts mid-ring, which holds none of the stages an
earlier one started, so it refuses the ring's later asks, and the stages stay for the teardown to end.
"""

import os
import re
import secrets
import shutil
import tarfile
import time
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Final, Literal

import msgspec

from pluralis.cli import stops
from pluralis.cli.aws import AWS_TIMEOUT_S
from pluralis.cli.barrier import BUILD_S, GO_S, RELEASE, RELEASED, ReleaseAsk, Released
from pluralis.cli.box import COPY_TIMEOUT_S
from pluralis.cli.durable import replaced
from pluralis.cli.gcp import GCP_TIMEOUT_S
from pluralis.cli.nsight import NsysWindow
from pluralis.cli.pack import unpacked_bytes
from pluralis.cli.remote import PACING, RECORD, REMOTE_READY_TIMEOUT_S, RecordNotCopiedError, StartFlags
from pluralis.cli.rental import copy_problems
from pluralis.cli.ring_setup import RUN_STOPPED
from pluralis.cli.stage_history import proven_history
from pluralis.cli.stage_records import STOP_TIMEOUT_S
from pluralis.cli.vast import VAST_TIMEOUT_S
from pluralis.contracts.scalars import Identifier
from pluralis.telemetry.sink import EVENTS_FILE

START, STARTED, MANIFEST, DELIVERED = "start.json", "started.json", "manifest.json", "delivered.json"
CLOSE, CLOSED, REPLAY, REPLAYED = "close.json", "closed.json", "replay.json", "replayed.json"
ARCHIVE_SUFFIX: Final = ".tar"
# why: a replay's status when its script never reached its box, as ssh's own failure
NOT_SENT: Final = 255
# units: seconds between two looks for an answer, about the laptop's own period (`launcher.TICK_S`)
POLL_S: Final = 0.5
# units: seconds. The laptop's tick takes an ask within its period, reads it and writes its answer within
# ANSWER_SLACK_S, and works it within the bounds of its steps below, every stage's at once, so the tail's wait for an
# answer is their sum and never ends while the laptop is still within them. One owner read, which the laptop makes
# before each act on a box, is one call of the box's provider (`Provider.owner_refusal`), and a stage's box reads one
# that failed again while OWNER_READ_S lasts (`Box.unread_s`); one call on a box is CALL_S; a stage's stop takes its
# two waits, STOP_TIMEOUT_S each; a refused start's or delivery's cleanup reads the owner, stops the stage and reads
# the end of its log
ANSWER_SLACK_S: Final = 120.0
OWNER_READ_S: Final = max(VAST_TIMEOUT_S, AWS_TIMEOUT_S, GCP_TIMEOUT_S)
CALL_S: Final = PACING.call_s
REFUSAL_S: Final = OWNER_READ_S + STOP_TIMEOUT_S + CALL_S
# units: seconds. A delivery to a stage, after its owner read: the manifest's send and the write of its path, one wait
DELIVER_S: Final = 2 * CALL_S
# units: seconds. A start: the owner read, the claim, then the script's send, its start and its ready line
STARTED_S: Final = OWNER_READ_S + CALL_S + REMOTE_READY_TIMEOUT_S + REFUSAL_S + ANSWER_SLACK_S
DELIVERED_S: Final = OWNER_READ_S + DELIVER_S + REFUSAL_S + ANSWER_SLACK_S
# units: seconds. A release: every held stage's build, all at once, then each one's owner read and its go
RELEASED_S: Final = BUILD_S + OWNER_READ_S + GO_S + ANSWER_SLACK_S
# units: seconds. A close: the owner read, the end of the input and the stop's two waits; the last pull; the owner read
# and the record's proof on its box; the copy home and its proof here within one copy's bound; then the tail's owner
# read and the record's packing and sends within another
CLOSED_S: Final = 3 * OWNER_READ_S + 3 * CALL_S + 2 * STOP_TIMEOUT_S + 2 * COPY_TIMEOUT_S + ANSWER_SLACK_S
# units: bytes. An answer is a few addresses or reasons; a manifest is the contracts' document bound
ANSWER_BYTES: Final = 1 << 20
# units: bytes. The most of a disk a stage's record takes, on the laptop and on the tail: its event record, samples and
# frame digests, and the frame payloads or Nsight capture a run may ask for, as much as a part's pull of records may
# bring home (`part_pull.Pulling`); a record past it stays on its box for the teardown
RECORD_ROOM_BYTES: Final = 4 * 2**30

# why: a run's id names its record folder on every box and an ask's folder here and on the laptop, so it holds no
# slash and no leading dot, and no capital, since two ids that differ only in case name one folder on a disk that
# ignores case, as macOS's does by default
ASK_ID: Final = re.compile(r"[a-z0-9][a-z0-9._-]{0,127}")
type RunId = Annotated[str, msgspec.Meta(pattern=rf"^{ASK_ID.pattern}(?!\n)$")]
type Seconds = Annotated[float, msgspec.Meta(gt=0, le=86_400)]
# why: the random bytes of a run's id beside its folder's name, so two runs whose folders share a name never share
# a record folder on a box
RUN_ID_BYTES: Final = 4
# why: what of a folder's name a run's id keeps, lowercased, every other character `-`, so the id is one the mailbox
# takes (ASK_ID), whose 128 characters hold the kept name, a `-` and the random hex
RUN_ID_KEPT: Final = re.compile(r"[^a-z0-9._-]")
RUN_ID_NAME_CHARS: Final = 128 - 1 - 2 * RUN_ID_BYTES


def run_id_of(name: str) -> str:
    """A run's id from its output folder's `name`, one no other run shares: the name lowercased, each character a run
    id can't hold made `-` and the leading ones a run id can't start with dropped, `run` when none is left, cut to its
    room, then a `-` and RUN_ID_BYTES of random hex; a run id that differs from another only in case would name the
    same folder on a disk that ignores case."""
    kept = RUN_ID_KEPT.sub("-", name.lower()).lstrip("._-")[:RUN_ID_NAME_CHARS] or "run"
    return f"{kept}-{secrets.token_hex(RUN_ID_BYTES)}"


class MailboxError(RuntimeError):
    """An ask the laptop refused, or one it never answered within its bound."""


class StartAsk(msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True):
    """A ring's stages before the tail, started for the run `run_id` with the engine's own flags: each stage's frame
    digests, frame payloads and frame timings, a test ring's stages unless `test_ring` is False, the stages of
    `nsys_nodes` under the Nsight Systems window that starts `nsys_delay_s` after each starts and lasts
    `nsys_duration_s`, the decode keep-warm on or off, the production switch when None, each stage held once built
    for its go at most `hold_for_go_s` seconds, none when None, and the activation codec's coder, the model's own when
    None."""

    run_id: RunId
    frame_digests: bool = False
    frame_payloads: bool = False
    profile: bool = False
    test_ring: bool = True
    nsys_nodes: tuple[Identifier, ...] = ()
    nsys_delay_s: Seconds | None = None
    nsys_duration_s: Seconds | None = None
    decode_keep_warm: bool | None = None
    hold_for_go_s: Seconds | None = None
    activation_coder: Literal["table_ans", "nvcomp"] | None = None

    @classmethod
    def of(cls, run_id: str, flags: StartFlags) -> "StartAsk":
        """The ask for the run `run_id`'s stages with `flags`."""
        window = flags.nsys
        return cls(
            run_id=run_id,
            frame_digests=flags.frame_digests,
            frame_payloads=flags.frame_payloads,
            profile=flags.profile,
            test_ring=flags.test_ring,
            nsys_nodes=tuple(sorted(flags.nsys_nodes)) if window is not None else (),
            nsys_delay_s=None if window is None else window.delay_s,
            nsys_duration_s=None if window is None else window.duration_s,
            decode_keep_warm=flags.decode_keep_warm,
            hold_for_go_s=flags.hold_for_go_s,
            activation_coder=flags.activation_coder,
        )

    def flags(self) -> StartFlags:
        """The engine's flags the ask names, its capture window None unless it names both of its bounds."""
        window = (
            None
            if self.nsys_delay_s is None or self.nsys_duration_s is None
            else NsysWindow(delay_s=self.nsys_delay_s, duration_s=self.nsys_duration_s)
        )
        return StartFlags(
            frame_digests=self.frame_digests,
            frame_payloads=self.frame_payloads,
            profile=self.profile,
            test_ring=self.test_ring,
            nsys=window,
            nsys_nodes=frozenset(self.nsys_nodes),
            decode_keep_warm=self.decode_keep_warm,
            hold_for_go_s=self.hold_for_go_s,
            activation_coder=self.activation_coder,
        )


class ReplayAsk(msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True):
    """The stage `node_id` of the run `run_id` replayed on its own box from the record that run left there."""

    run_id: RunId
    node_id: Identifier


class CloseAsk(msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True):
    """Every stage of the ring stopped, the tail's links already closed, and each record sent here."""


class Started(msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True):
    """Each stage's address in ring order, the head first, or why no stage serves the ask."""

    addresses: tuple[str, ...] = ()
    refused: str | None = None


class Delivered(msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True):
    """Every stage reads the manifest, or why not."""

    refused: str | None = None


# why: `refused` is written only when set, as Replayed's is
class Closed(msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True, omit_defaults=True):
    """Every stage stopped, each record that never came back here named by node id with why; or why the laptop refused
    the CLOSE, its stages then still held, so none of their records came back."""

    uncopied: dict[Identifier, str] = msgspec.field(default_factory=dict[str, str])
    refused: str | None = None


# why: `refused` is written only when set, since a tail set up at an earlier commit through `run --commit` takes the
# status alone and refuses any other field, so a replay that ran would read there as never sent
class Replayed(msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True, omit_defaults=True):
    """The replay's exit status on the stage's box, or why it was never sent."""

    status: int
    refused: str | None = None


def write_answer(path: Path, answer: msgspec.Struct) -> None:
    """`answer` as JSON at `path`, whole under its name or not there (`durable.replaced`)."""
    replaced(path, msgspec.json.encode(answer).decode() + "\n")


def _answer[T](
    path: Path, kind: type[T], bound_s: float, *, what: str, instead: Callable[[str], msgspec.Struct]
) -> T | str:
    """The answer at `path` once the laptop writes it, decoded as `kind`, or why there is none: one that is over
    ANSWER_BYTES or no `kind`, or none within `bound_s`, `instead(why)` then written there in the laptop's stead and
    the run's stop beside every ask (RUN_STOPPED)."""
    end = time.monotonic() + bound_s
    while not path.is_file():
        if time.monotonic() >= end:
            why = f"the laptop never answered {what} within {bound_s:.0f} s, so the run stops here, its records kept"
            write_answer(path, instead(why))
            # why: an ask's folder sits in the mailbox's, where the driver and a later replay read the run's stop
            replaced(path.parent.parent / RUN_STOPPED, why + "\n")
            return why
        stops.pause(POLL_S)
    with path.open("rb") as answer:
        data = answer.read(ANSWER_BYTES + 1)
    if len(data) > ANSWER_BYTES:
        return f"the laptop's answer to {what} is over {ANSWER_BYTES} bytes"
    try:  # boundary: a file the laptop wrote, refused by name when it is not the answer asked for
        return msgspec.json.decode(data, type=kind)
    # why: msgspec reports bytes inside a string that aren't UTF-8 as a UnicodeDecodeError beside its DecodeError
    except (msgspec.DecodeError, UnicodeDecodeError) as error:
        return f"the laptop's answer to {what} is no {kind.__name__}: {error}"


@dataclass(frozen=True, slots=True, kw_only=True)
class MailboxLaunch:
    """The stages before the tail of a run, asked of the laptop through the mailbox in `folder`."""

    folder: Path
    run_id: str

    def start(self, node_ids: Sequence[str], record_dir: Path, flags: StartFlags) -> "MailedStages":
        """Ask the laptop to start the stages `node_ids`, the head first, with `flags`, each recording here under
        `record_dir / <node id>` once its record comes back, and wait for their addresses; `MailboxError` when the
        laptop refuses or never answers, or answers with another count of addresses."""
        folder = self.folder / self.run_id
        folder.mkdir(parents=True, exist_ok=False)
        write_answer(folder / START, StartAsk.of(self.run_id, flags))
        what = f"the start of run {self.run_id}'s stages"
        started = _answer(folder / STARTED, Started, STARTED_S, what=what, instead=lambda why: Started(refused=why))
        if isinstance(started, str) or started.refused is not None:
            why = f"no stage of run {self.run_id} started: {started if isinstance(started, str) else started.refused}"
            raise MailboxError(why)
        if len(started.addresses) != len(node_ids):
            why = f"the laptop gave {len(started.addresses)} addresses for {len(node_ids)} stages of run {self.run_id}"
            raise MailboxError(why)
        return MailedStages(folder, tuple(node_ids), record_dir, started.addresses)


class MailedStages:
    """A ring's stages before the tail, started by the laptop at one ask: their addresses, a handle a ring stops each
    by (`ring.StageHandle`), the manifest's delivery, their release, and one close for all of them."""

    def __init__(
        self,
        folder: Path,
        node_ids: tuple[str, ...],
        record_dir: Path,
        addresses: tuple[str, ...],
        *,
        room_bytes: int = RECORD_ROOM_BYTES,
    ) -> None:
        self._folder = folder
        self._room_bytes = room_bytes
        self._record_dir = record_dir
        self._ids = node_ids
        self._closed: Closed | None = None
        self.addresses = addresses
        self.handles = tuple(MailedStage(self, node_id, record_dir / node_id) for node_id in node_ids)

    def deliver(self, manifest_path: Path) -> None:
        """Give every stage the manifest at `manifest_path` through the laptop; `MailboxError` when one doesn't take
        it."""
        write_answer_bytes(self._folder / MANIFEST, manifest_path.read_bytes())
        delivered = _answer(
            self._folder / DELIVERED,
            Delivered,
            DELIVERED_S,
            what="the ring's manifest",
            instead=lambda why: Delivered(refused=why),
        )
        refused = delivered if isinstance(delivered, str) else delivered.refused
        if refused is not None:
            why = f"the ring's manifest reached no stage: {refused}"
            raise MailboxError(why)

    def release(self, ring_epoch: int, build_s: float) -> None:
        """Ask the laptop to let every stage open its links at `ring_epoch` once each is built (`barrier.release`),
        the tail built in `build_s` seconds; `MailboxError` when one wasn't built or took no go, or no answer came."""
        write_answer(self._folder / RELEASE, ReleaseAsk(ring_epoch=ring_epoch, build_ms=round(build_s * 1000)))
        released = _answer(
            self._folder / RELEASED,
            Released,
            RELEASED_S,
            what="the release of the ring's stages",
            instead=lambda why: Released(refused=why),
        )
        refused = released if isinstance(released, str) else released.refused
        if refused is not None:
            why = f"the ring's stages never opened their links: {refused}"
            raise MailboxError(why)

    def close(self) -> None:
        """Ask the laptop to stop every stage, once, and unpack each record it sent; a record that never came back
        keeps why, which its stage's `events` raises."""
        if self._closed is not None:
            return
        if not (self._folder / CLOSE).exists():
            write_answer(self._folder / CLOSE, CloseAsk())
        what = "the stop of the ring's stages"
        closed = _answer(self._folder / CLOSED, Closed, CLOSED_S, what=what, instead=lambda why: Closed(refused=why))
        # why: a laptop that never answers, or refused the close, leaves every record unknown, which each stage's
        # `events` says
        if isinstance(closed, Closed) and closed.refused is not None:
            closed = f"the laptop refused the stop of the ring's stages: {closed.refused}"
        self._closed = closed if isinstance(closed, Closed) else Closed(uncopied=dict.fromkeys(self._ids, closed))
        for handle in self.handles:
            archive = self._folder / f"{handle.node_id}{ARCHIVE_SUFFIX}"
            if handle.node_id not in self._closed.uncopied:
                handle.unpack(archive, room_bytes=self._room_bytes)
            archive.unlink(missing_ok=True)

    def uncopied(self, node_id: str) -> str:
        """Why the stage `node_id`'s record never came back."""
        if self._closed is None:
            return "the stage was never closed"
        return self._closed.uncopied.get(node_id, "its archive never unpacked whole")


def write_answer_bytes(path: Path, data: bytes) -> None:
    """`data` at `path`, whole under its name or not there."""
    replaced(path, data.decode("utf-8"))


class MailedStage:
    """One stage before the tail that the laptop started: closed with its ring's other stages, its record read from
    the copy the laptop sent."""

    def __init__(self, stages: MailedStages, node_id: str, local_dir: Path) -> None:
        self._stages = stages
        self.node_id = node_id
        self._local_dir = local_dir

    @property
    def record_dir(self) -> Path:
        """The local copy of the stage's record folder, there once the laptop has sent it whole."""
        return self._local_dir / RECORD

    def close(self) -> None:
        """Stop the stage with every other stage of its ring (`MailedStages.close`)."""
        self._stages.close()

    def events(self) -> list[dict[str, object]]:
        """Every event of the stage's record as the laptop sent it, read as its whole history; `RecordNotCopiedError`
        when none came back, with why."""
        if not self.record_dir.is_dir():
            raise RecordNotCopiedError(self._local_dir, self._stages.uncopied(self.node_id))
        return proven_history(self._local_dir, self.record_dir)

    def unpack(self, archive: Path, *, room_bytes: int) -> None:
        """The record in `archive` unpacked as this stage's, under another name that takes `record_dir`'s only once
        it is proven whole against its box's manifest; an archive whose members would take more than `room_bytes`
        here is refused before anything of it is written, and a partial unpack is removed."""
        self._local_dir.mkdir(parents=True, exist_ok=True)
        partial = self._local_dir / f".{RECORD}.{uuid.uuid4().hex}"
        block_bytes = os.statvfs(self._local_dir).f_frsize
        try:  # boundary: an archive the laptop sent, refused whole when tarfile's data filter refuses one member
            with tarfile.open(archive) as members:
                if unpacked_bytes(members, block_bytes=block_bytes, room_bytes=room_bytes) > room_bytes:
                    return
                members.extractall(partial, filter="data")
        except (OSError, tarfile.TarError):
            shutil.rmtree(partial, ignore_errors=True)
            return
        if copy_problems(partial, required=(EVENTS_FILE,)):
            shutil.rmtree(partial, ignore_errors=True)
            return
        partial.rename(self.record_dir)


def replay(folder: Path, run_id: str, node_id: str, *, replay_s: float) -> int | str:
    """The exit status of the stage `node_id`'s replay of run `run_id` on its own box, which the laptop runs at this
    ask within `replay_s`, or why no status came back or the laptop sent no replay; none is asked once the run has
    stopped at an ask the laptop never answered (RUN_STOPPED)."""
    if (folder / RUN_STOPPED).is_file():
        return "the run stopped at an earlier ask the laptop never answered"
    ask = folder / f"replay-{uuid.uuid4().hex}"
    ask.mkdir(parents=True)
    write_answer(ask / REPLAY, ReplayAsk(run_id=run_id, node_id=node_id))
    replayed = _answer(
        ask / REPLAYED,
        Replayed,
        replay_s + ANSWER_SLACK_S,
        what=f"{node_id}'s replay",
        instead=lambda why: Replayed(status=NOT_SENT, refused=why),
    )
    if isinstance(replayed, str):
        return replayed
    return replayed.status if replayed.refused is None else replayed.refused
