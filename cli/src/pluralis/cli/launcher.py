"""The laptop's half of a cross-box ring whose driver runs on the tail (`pluralis.cli.mailbox`): every stage before
the tail started, given its manifest, stopped and copied home here over that box's own key at the tail's asks, so no
box holds a key to another and the tail reaches no box.

`answering` runs one `Launcher` on a thread of its own while the driver or a part runs on the tail, and stops it,
however the body ends, once the stages it holds are stopped. At each tick the launcher lists the mailbox on the tail
over the tail's own key, one call, and works each ask in the order its folder sorts, one at a time: a START it decodes
within bounds, starts every stage of its seats at once (`remote.RemoteStageProcess.start_on`), each with its record
folder on its box named by the run's id, and answers with each one's address, the head first, or why none started, the
ones that did then stopped; a MANIFEST it decodes as an epoch manifest (`contracts.manifest.decode_manifest`) whose
stages are its seats' at the addresses they gave and then the plan's tail, by its node id and the address the plan
advertises for it, in that order, and delivers to every stage at once (`mailbox.DELIVER_S`); a CLOSE it decodes within
bounds stops every stage, the tail's links already closed, copies each record home proven whole
(`RemoteStageProcess.close`), packs each into an archive sent to the mailbox, and answers with each one that never came
back; a REPLAY replays that stage's record on its own box under the ask's own name (`box_replay.replay_on`), so an ask
worked again never runs a second replay. An ask whose stages it never started, which an earlier launcher may have, is
refused by name, and an answer whose write to the tail failed is written again at the next look, its ask never worked
twice. A read of an ask lost on the way (UNREAD) answers nothing, and the ask is read again at the next look. An ask
the tail answered itself, once it stopped waiting for this machine (`mailbox`), is never worked, so a laptop back from
a sleep starts nothing for a run that has stopped, and the stages of a close answered so stay held until `answering`
ends, which stops each and brings its record home. An answer this machine writes takes its name only while it is free,
so the tail's own answer to an ask this machine was still working stays: a start's stages are then stopped at once, and
a close sends no more records. Every ask is untrusted: the tail names only a run id, which names a folder, the engine's
own flags and one of the seats, so nothing it writes reaches a box's shell, and an ask it can't decode is refused by
name, a CLOSE's leaving its stages held. Each call and wait is bounded as the stage launcher's are and ends by the
rental's deadline, which every box the launcher reaches carries (`Box.wait`), and the tick takes no ask once it has
passed. Each seat's box carries the room a stage's record may take here too (`mailbox.RECORD_ROOM_BYTES`), so a record
that outgrows it is refused by name and kept nowhere, and the archive of a record sent to the tail is removed once
sent, or once its packing fails. The copies of each stage's event record, the one brought home whole and the one
streamed while its stage served, stay in the launcher's folder (STAGES), where the run's and the part's findings read
them in place beside the boxes' archives (`path_findings`), since a stage whose box was lost has its history here
alone; its stop packs nothing, so nothing it does here holds the teardown, and a launcher resumed over the same folder
leaves an earlier one's copies. A RELEASE it answers once every stage is built and has its go (`barrier.released`).

Every read of the tail is held here to its bound (`Box.output`), the mailbox's listing to LISTING_BYTES and a file of
it to ANSWER_BYTES and what a box's shell prints first, so a tail that prints more fills neither this machine's disk
nor its memory. A START whose run id isn't its folder's name is refused by name, since the copies here are kept by the
folder and the records on the boxes by the run. A record's packing and its sends to the tail share one wait, a failed
send sent again while it lasts. Every box the launcher reaches carries its stop (`Box.stop`): once the launcher stops
(`Launcher.stop`), at the run's end or the operator's interrupt, every call of the tick under way ends at once, a
start's, a delivery's, a replay's wait, a record's packing and its send among them, and the launcher takes no more asks
and writes no more answers; the stops of the stages it still holds (`Launcher.close`) end by the deadline alone. Every
act on a box reads that box's owner just before it (`Box.refusal`): each start, delivery, stop, proof and replay on a
stage's box, so a stage on a box relabelled since an earlier read is left running there for its owner and named, and
each answer and archive written to the tail, so a tail read as another's gets nothing more, the launcher saying so once
and taking no more asks; a passed release's answer is written on the read the release made before its gos, at every
look, so no link-open wait spans a provider's call (`barrier.release`). An owner its provider couldn't show
(`box.OwnerUnread`) is read again, on a stage's box within one owner read's bound (`Box.unread_s`), and on the tail at
the next look for an answer, within an archive's wait or in a release's owner read.

Precedent: `ring_run.drive`, which polls the tail's driver from here, and `part_pull.meanwhile`, whose thread this
repeats for the tail's asks.
"""

import io
import shlex
import tarfile
import threading
from collections.abc import Buffer, Callable, Generator, Sequence
from concurrent.futures import Future
from contextlib import contextmanager
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from typing import Final, override

import msgspec

from pluralis.cli.barrier import RELEASE, RELEASED, ReleaseAsk, released
from pluralis.cli.box import COPY_TIMEOUT_S, UNREAD, Box, GaveUp, NotOursError, OwnerUnread
from pluralis.cli.box_replay import NOT_SENT, replay_on
from pluralis.cli.deadline import Deadline, Wait
from pluralis.cli.detached import PACING
from pluralis.cli.lines import say
from pluralis.cli.mailbox import (
    ANSWER_BYTES,
    ARCHIVE_SUFFIX,
    ASK_ID,
    CLOSE,
    CLOSED,
    DELIVER_S,
    DELIVERED,
    MANIFEST,
    OWNER_READ_S,
    RECORD_ROOM_BYTES,
    REPLAY,
    REPLAYED,
    START,
    STARTED,
    CloseAsk,
    Closed,
    Delivered,
    ReplayAsk,
    Replayed,
    StartAsk,
    Started,
)
from pluralis.cli.plan import RingPlan
from pluralis.cli.remote import PULL_SLACK_BYTES, RemoteStage, RemoteStageProcess
from pluralis.cli.stage_records import StageStartError
from pluralis.cli.stops import Threads
from pluralis.contracts.errors import ContractError
from pluralis.contracts.manifest import decode_manifest
from pluralis.contracts.transports import StageAddress, dial_address, host_port

# units: seconds between two looks at the tail's mailbox, about the tail's own wait for an answer (`mailbox.POLL_S`)
TICK_S: Final = 1.0
LISTED: Final = "listed:"
READ_MARK: Final = "mailbox:"
STAGES: Final = "stages"
# why: the status of an answer's write that found the tail's own answer under its name, which it never replaces
TAKEN: Final = 3
# units: bytes. The mailbox's listing is read here no further than LISTING_BYTES: a line of at most 152 bytes for each
# of its files, its mark, an ask's id and a file's name, so room for over 100,000 files, far past any run's asks, and
# for what the tail's shell prints first
LISTING_BYTES: Final = 16 * 2**20


@dataclass(frozen=True, slots=True, kw_only=True)
class Seat:
    """A stage before the tail as the laptop starts it: its node id, its box over that box's own key, and where it
    runs there."""

    node_id: str
    box: Box
    stage: RemoteStage


def seats_of(plan: RingPlan, boxes: Sequence[Box]) -> tuple[Seat, ...]:
    """The plan's stages before the tail, each on its box of `boxes` (`RingPlan.stage_on`), in ring order."""
    *before, _ = plan.partition
    return tuple(
        Seat(node_id=node_id, box=box, stage=plan.stage_on(index, box.host, box.port))
        for index, ((node_id, _, _), box) in enumerate(zip(before, boxes, strict=True))
    )


class PackingCutError(RuntimeError):
    """A record's packing for the tail ended before its end, once its wait ended, by the launcher's stop, the rental's
    deadline or the copy's bound, which its message names."""

    def __init__(self, *, stopped: bool) -> None:
        super().__init__(
            "the launcher stopped" if stopped else "its wait ran out, at the rental's deadline or its bound"
        )


class _Packing(io.FileIO):
    """The archive a record is packed into, each write refused (PackingCutError) once `wait` has ended, so no record,
    up to RECORD_ROOM_BYTES, is packed past the launcher's stop, the rental's deadline or the copy's bound."""

    def __init__(self, path: Path, *, wait: Wait) -> None:
        super().__init__(path, "wb")
        self._wait = wait

    @override
    def write(self, b: Buffer, /) -> int:
        if self._wait.left_s() <= 0:
            raise PackingCutError(stopped=self._wait.stopped)
        return super().write(b)


@dataclass(frozen=True, slots=True, kw_only=True)
class PlannedTail:
    """The tail as the plan places it: its node id, and the address its peers dial, `ip:port`, which the epoch
    manifest's last entry must name with the key the tail's own ready line gives; None for a plan that advertises
    none, whose tail is then checked by its node id alone, its addresses its ready line's."""

    node_id: str
    advertise: str | None


class Launcher:
    """The tail's asks answered here, each stage started and stopped over its own box's key, each box's owner read
    through the box (`Box.refusal`) just before each act on it but a passed release's answer, each stage's record
    taking at most `room_bytes` here, the manifest's last entry held to `planned`, the plan's tail, and an owner read
    or a record's send that failed asked again `backoff_s` of the failures in a row later (PACING's)."""

    def __init__(  # noqa: PLR0913  # why: eight separate inputs, each keyword-only and named at its call
        self,
        *,
        tail: Box,
        mailbox: str,
        seats: Sequence[Seat],
        planned: PlannedTail,
        run_dir: Path,
        deadline: Deadline,
        room_bytes: int = RECORD_ROOM_BYTES,
        backoff_s: Callable[[int], float] = PACING.backoff_s,
    ) -> None:
        # why: set by `stop`, from the thread that ends the answering; every box the tick reaches carries it, so a
        # call of the tick in flight ends at once
        self._stopping = threading.Event()
        # why: the tail's unread owner is read again at an answer's next look or within an archive's wait, never
        # inside one read (`_tail_refusal`), which would hold the tick, but in a release's, which holds it already
        self._tail = replace(tail, deadline=deadline, stop=self._stopping, unread_s=0.0, backoff_s=backoff_s)
        self._mailbox = mailbox
        bounds = {"deadline": deadline, "room_bytes": room_bytes, "stop": self._stopping, "backoff_s": backoff_s}
        self._seats = tuple(replace(seat, box=replace(seat.box, unread_s=OWNER_READ_S, **bounds)) for seat in seats)
        self._planned = planned
        self._backoff_s = backoff_s
        self._run_dir = run_dir
        self._deadline = deadline
        self._held: dict[str, tuple[RemoteStageProcess, ...]] = {}
        # why: by its ask, an answer the tail never took, its file's name, its text and `read`, so it is written again
        # as at first, never worked again: a lost CLOSED worked twice would find no stage held and say so
        self._unwritten: dict[str, tuple[str, str, bool]] = {}
        # why: why the tail's owner, read at an answer's or an archive's write, is another's, after which the launcher
        # writes it nothing more; a close's stages read it at once, so the first to find it so sets it under the lock
        self._tail_lost: str | None = None
        self._losing = threading.Lock()

    def tick(self) -> None:
        """One look at the mailbox and every ask in it worked, in its folder's order, unless the deadline passed, the
        launcher stopped or the tail is read as another's, which ends the look before its next ask; each answer an
        earlier write lost is written first, and its ask isn't worked again."""
        if self._stopping.is_set() or self._deadline.bound(PACING.call_s) == 0 or self._tail_lost is not None:
            return
        for ask_id, (name, text, read) in list(self._unwritten.items()):
            self._put(ask_id, name, text, read=read)
        listing = self._listed()
        for ask_id in sorted(listing.keys() - self._unwritten.keys()):
            if self._stopping.is_set() or self._tail_lost is not None:
                return
            files = listing[ask_id]
            if START in files and STARTED not in files:
                self._started(ask_id)
            elif MANIFEST in files and DELIVERED not in files:
                self._delivered(ask_id)
            elif RELEASE in files and not files & {RELEASED, CLOSE}:
                self._released(ask_id)
            elif CLOSE in files and CLOSED not in files:
                self._closed(ask_id)
            elif REPLAY in files and REPLAYED not in files:
                self._replayed(ask_id)

    def stop(self) -> None:
        """End every call of the tick under way at once, a start's, a delivery's, a replay's wait, a record's packing
        and its send to the tail among them, and take no ask and write no answer after it, as the run's end or the
        operator's interrupt asks; `close` then stops the stages still held."""
        self._stopping.set()

    def close(self) -> None:
        """Stop every stage still held, as a tail that never asked for their close, or stopped waiting for it, leaves
        them, each record copied home, all at once and within the rental's deadline, which a stop alone ends, each
        box's owner read just before its stop (`_stop`), so a stage whose stop or copy can't end by then is left to the
        teardown, which stops it and packs its box's records, and a stage on a box read as another's is left running
        there; each copy of a record already here stays where the findings read it."""
        held = [pair for processes in self._held.values() for pair in zip(self._seats, processes, strict=True)]
        self._held.clear()
        self._stop_all(held)

    def _stop_all(self, held: Sequence[tuple[Seat, RemoteStageProcess]]) -> None:
        """Stop the stage of each seat in `held` all at once (`_stop`)."""
        if held:
            with Threads(len(held)) as pool:
                list(pool.map(self._stop, [seat for seat, _ in held], [process for _, process in held]))

    def _listed(self) -> dict[str, set[str]]:
        """Every answered or unanswered file of the mailbox, by its ask's folder, a folder whose name is no run's id
        left out, since it names a folder here too; none when the listing fails or runs past LISTING_BYTES, as far
        as it is read here."""
        folder = shlex.quote(self._mailbox)
        command = (
            f'cd {folder} 2>/dev/null || exit 0; for f in */*.json; do [ -f "$f" ] && printf \'{LISTED} %s\\n\' "$f"; '
            "done; true"
        )
        listing = self._tail.output(command, timeout_s=PACING.call_s, max_bytes=LISTING_BYTES)
        if isinstance(listing, int):
            return {}
        found: dict[str, set[str]] = {}
        for line in listing.decode("utf-8", errors="replace").splitlines():
            word, _, path = line.partition(" ")
            ask_id, _, name = path.partition("/")
            if word == LISTED and ASK_ID.fullmatch(ask_id) and "/" not in name:
                found.setdefault(ask_id, set()).add(name)
        return found

    def _fetched(self, ask_id: str, name: str) -> bytes | str | None:
        """The bytes of the file `name` of the ask `ask_id`, at most ANSWER_BYTES, why they can't be had, or None when
        the read never reached the tail or never came back (UNREAD), so the ask waits for the next look; the tail's
        answer is read here no further than those bytes, their mark and what a box's shell prints first
        (`remote.PULL_SLACK_BYTES`), so a tail that sends more is refused by name."""
        path = shlex.quote(f"{self._mailbox}/{ask_id}/{name}")
        command = f"printf '%s\\n' {READ_MARK}; head -c {ANSWER_BYTES + 1} {path}"
        mark = f"{READ_MARK}\n".encode()
        limit = PULL_SLACK_BYTES + len(mark) + ANSWER_BYTES + 1
        data = self._tail.output(command, timeout_s=PACING.call_s, max_bytes=limit)
        if isinstance(data, int):
            why = f"over {limit} bytes came back" if data == GaveUp.FULL else f"exit {data}"
            return None if data in UNREAD else f"its {name} couldn't be read from the tail ({why})"
        body = data[data.find(mark) + len(mark) :] if mark in data else b""
        return f"its {name} is over {ANSWER_BYTES} bytes" if len(body) > ANSWER_BYTES else body

    def _read[T](self, ask_id: str, name: str, kind: type[T]) -> T | str | None:
        """The file `name` of the ask `ask_id`, decoded as `kind` within ANSWER_BYTES, why it can't be, or None when
        the read never reached the tail or never came back (`_fetched`)."""
        body = self._fetched(ask_id, name)
        if body is None or isinstance(body, str):
            return body
        try:  # boundary: a file the tail wrote is untrusted bytes, refused by name when it isn't the ask
            return msgspec.json.decode(body, type=kind)
        # why: msgspec reports bytes inside a string that aren't UTF-8 as a UnicodeDecodeError beside its DecodeError
        except (msgspec.DecodeError, UnicodeDecodeError) as error:
            return f"its {name} is no {kind.__name__}: {error}"

    def _write(self, ask_id: str, name: str, answer: msgspec.Struct, *, read: bool = True) -> None:
        """`answer` into the ask's folder on the tail under `name`, whole or not at all (`_put`)."""
        self._put(ask_id, name, msgspec.json.encode(answer).decode() + "\n", read=read)

    def _put(self, ask_id: str, name: str, text: str, *, read: bool = True) -> None:
        """`text` into the ask's folder on the tail under `name`, whole or not at all, only while the name is free, so
        the tail's own answer stays (TAKEN; `cmp` finds this same text after a write whose status was lost), the owner
        read just before (`_tail_refusal`) unless the caller read it (`read`); else the next look does."""
        target = shlex.quote(f"{self._mailbox}/{ask_id}/{name}")
        command = (
            f"cat > {target}.part || exit 1; ln {target}.part {target} 2>/dev/null; cmp -s {target}.part {target}; "
            f"same=$?; rm -f {target}.part; [ $same = 0 ] && exit 0; [ $same = 1 ] && exit {TAKEN}; exit 1"
        )
        ours = not read or self._tail_refusal() is None
        status = self._tail.ssh(command, timeout_s=PACING.call_s, script=text) if ours else 1
        if status == 0:
            self._unwritten.pop(ask_id, None)
        elif status == TAKEN:
            self._taken(ask_id, name)
        else:
            self._unwritten[ask_id] = (name, text, read)

    def _taken(self, ask_id: str, name: str) -> None:
        """Let go of an ask the tail answered itself, once it stopped waiting for this machine, while this machine
        worked it: its answer stays, and a start's stages, which no run serves now, are stopped at once (`_stop`)."""
        self._unwritten.pop(ask_id, None)
        if name == STARTED and (held := self._held.pop(ask_id, None)) is not None:
            self._stop_all(list(zip(self._seats, held, strict=True)))

    def _tail_refusal(self, wait: Wait | None = None) -> str | None:
        """Why the tail can't be written to now, its owner read just before (`Box.refusal`), or None while it is this
        run's. An owner its provider couldn't show (`OwnerUnread`) refuses this write alone, read again within `wait`,
        `backoff_s` apart, until it shows or the wait ends. An owner read as another's ends every write to the tail
        and every ask's work, said once, whichever of a close's stages read it first."""
        failed = 0
        while self._tail_lost is None and (why := self._tail.refusal()) is not None:
            if not isinstance(why, OwnerUnread):
                with self._losing:
                    if self._tail_lost is None:
                        self._tail_lost = why
                        say(f"the tail {why}; the laptop writes it nothing more and answers no more of its asks")
                break
            failed += 1
            if failed == 1 and wait is not None:
                say(f"failed: a read of the tail's owner ({why}); reading it again for up to {wait.left_s():.0f} s")
            if wait is None or wait.pause(self._backoff_s(failed)):
                return why
        return self._tail_lost

    def _started(self, ask_id: str) -> None:
        """Answer a START: every seat's box's owner read, and no stage started anywhere while one isn't this run's;
        then every seat's stage started at once, each with its record folder on its box named by the run's id, which
        names the ask's folder too, and their addresses, or why none started, the ones that did then stopped
        (`_stop`); a START whose read never came back waits for the next look."""
        if (ask := self._read(ask_id, START, StartAsk)) is None:
            return
        if isinstance(ask, str):
            self._write(ask_id, STARTED, Started(refused=ask))
            return
        # why: the copies here are kept by the ask's folder and the records on the boxes by the run, so a folder used
        # again for another run would start its stages beside an earlier run's copies and send those at its close
        if ask.run_id != ask_id:
            self._write(ask_id, STARTED, Started(refused=f"it names run {ask.run_id} in the folder of run {ask_id}"))
            return
        if unknown := sorted(set(ask.nsys_nodes) - {seat.node_id for seat in self._seats}):
            self._write(ask_id, STARTED, Started(refused=f"it names no stage of this ring for a capture: {unknown}"))
            return
        flags = ask.flags()
        # why: every seat's owner is read before any stage starts, so a ring holding one box that isn't this run's
        # starts nothing anywhere; each start then reads its own box's owner again at its claim (`start_on`)
        with Threads(len(self._seats)) as pool:
            reads = zip(self._seats, list(pool.map(Box.refusal, [seat.box for seat in self._seats])), strict=True)
        if theirs := [f"the {seat.node_id}'s box {why}" for seat, why in reads if why is not None]:
            self._write(ask_id, STARTED, Started(refused="; ".join(theirs)))
            return

        def one(seat: Seat) -> RemoteStageProcess | str:
            stage = replace(seat.stage, record_dir=f"{seat.stage.record_dir}/{ask.run_id}")
            local = self._run_dir / STAGES / ask_id / seat.node_id
            # boundary: a box read as another's at the start, and a stage that never wrote its ready line, are this
            # ask's refusal, the box's log beside the stage's
            try:
                return RemoteStageProcess.start_on(seat.node_id, stage, seat.box, local, flags=flags)
            except NotOursError as error:
                return f"the {seat.node_id}'s box {error.why}"
            except StageStartError as error:
                return f"the {seat.node_id} stage {str(error).splitlines()[0].removeprefix('the stage process ')}"

        with Threads(len(self._seats)) as pool:
            outcomes = list(pool.map(one, self._seats))
        if refusals := [outcome for outcome in outcomes if isinstance(outcome, str)]:
            for seat, outcome in reversed(list(zip(self._seats, outcomes, strict=True))):
                if isinstance(outcome, RemoteStageProcess) and (why := self._stop(seat, outcome)) is not None:
                    refusals.append(f"the {seat.node_id}'s box {why}, so its stage was left running there")
            self._write(ask_id, STARTED, Started(refused="; ".join(refusals)))
            return
        processes = tuple(outcome for outcome in outcomes if isinstance(outcome, RemoteStageProcess))
        self._held[ask_id] = processes
        self._write(ask_id, STARTED, Started(addresses=tuple(process.address for process in processes)))

    def _delivered(self, ask_id: str) -> None:
        """Answer a MANIFEST: the ring's manifest, once it names this ring's stages at the addresses they gave and the
        tail after them, given to every stage, or why not; one whose read was lost waits for the next look."""
        held = self._held.get(ask_id)
        if (data := self._fetched(ask_id, MANIFEST)) is None:
            return
        refused = (
            "no stage of this ring is held here; the laptop process that started them stopped"
            if held is None
            else data
            if isinstance(data, str)
            else self._manifest_problem(data, held)
        )
        if refused is not None or held is None or isinstance(data, str):
            self._write(ask_id, DELIVERED, Delivered(refused=refused))
            return
        local = self._run_dir / STAGES / ask_id / MANIFEST
        local.write_bytes(data)

        def one(seat: Seat, process: RemoteStageProcess) -> str | None:
            # boundary: a box read as another's at the delivery, and a stage that can't take its manifest, are this
            # ask's refusal; the tail then closes the ring
            try:
                process.deliver(local, timeout_s=DELIVER_S)
            except NotOursError as error:
                return f"the {seat.node_id}'s box {error.why}"
            except StageStartError as error:
                return str(error).splitlines()[0]
            return None

        with Threads(len(held)) as pool:
            refusals = [why for why in pool.map(one, self._seats, held) if why is not None]
        self._write(ask_id, DELIVERED, Delivered(refused="; ".join(refusals) if refusals else None))

    def _released(self, ask_id: str) -> None:
        """Answer a RELEASE while its run's CLOSE isn't there (`barrier.released`), a passed one on its owner read."""
        if (ask := self._read(ask_id, RELEASE, ReleaseAsk)) is not None:
            seats = [(seat.node_id, seat.box, f"{seat.stage.record_dir}/{ask_id}") for seat in self._seats]
            answer = released(ask, seats, self._held.get(ask_id), replace(self._tail, unread_s=OWNER_READ_S))
            self._write(ask_id, RELEASED, answer, read=answer.refused is not None)

    def _manifest_problem(self, data: bytes, held: Sequence[RemoteStageProcess]) -> str | None:
        """Why `data` is no manifest of this ring: not an epoch manifest, its stages not the seats' at the addresses
        they gave, each as its transport dials it (`transports.dial_address`), or its last not the plan's tail
        (`_planned_tail`)."""
        try:  # boundary: the tail's manifest is untrusted bytes, refused by its contract's own error
            manifest = decode_manifest(data)
        except ContractError as error:
            return f"it is no epoch manifest ({error})"
        seats = [(seat.node_id, process.address) for seat, process in zip(self._seats, held, strict=True)]
        named = [(stage.node_id, dial_address(stage.address)) for stage in manifest.stages]
        if len(named) != len(seats) + 1 or named[: len(seats)] != seats:
            return "its stages are not this ring's at the addresses they gave, with the tail after them"
        tail = manifest.stages[-1]
        return self._planned_tail(tail.node_id, tail.address)

    def _planned_tail(self, node_id: str, address: StageAddress) -> str | None:
        """Why the manifest's last entry, `node_id` at `address`, is not the plan's tail: another node id, or, for a
        plan that advertises the tail's address, any other address it listens on (`transports.host_port`), so the
        last hop goes only where placement traced it; the key is the tail's own, which its ready line gives at
        runtime."""
        planned = self._planned
        if node_id != planned.node_id:
            return f"its last stage is {node_id}, not the plan's tail, {planned.node_id}"
        if planned.advertise is not None and (listens := host_port(address)) != planned.advertise:
            return f"its tail is dialled at {listens}, not at the plan's {planned.advertise}"
        return None

    def _stop(self, seat: Seat, process: RemoteStageProcess) -> str | None:
        """Stop the stage of `seat` (`RemoteStageProcess.close`), its box's owner read just before; when the box is
        another's by then, leave the stage running there (`RemoteStageProcess.leave`), its record with it, and say
        why its box is another's."""
        try:  # boundary: a box relabelled since its stage started is another owner's, whose processes this never ends
            process.close()
        except NotOursError as error:
            process.leave()
            return error.why
        return None

    def _closed(self, ask_id: str) -> None:
        """Answer a CLOSE: every stage stopped at once, each box's owner read just before (`_stop`), the tail's links
        closed first, each record copied home proven whole, packed and sent to the mailbox, and each one that never
        came back named with why, a stage left running on a box read as another's among them; at once, so the answer
        comes within one stage's stop and copies (`mailbox.CLOSED_S`) whatever the ring's length. A CLOSE that doesn't
        decode as one within ANSWER_BYTES is refused by name, its stages still held, so no file's mere presence stops
        a ring, and one whose read never came back waits for the next look."""
        if (ask := self._read(ask_id, CLOSE, CloseAsk)) is None:
            return
        if isinstance(ask, str):
            self._write(ask_id, CLOSED, Closed(refused=ask))
            return
        held = self._held.pop(ask_id, None)
        if held is None:
            why = "no stage of this ring is held here; the laptop process that started them stopped"
            self._write(ask_id, CLOSED, Closed(uncopied={seat.node_id: why for seat in self._seats}))
            return

        def one(seat: Seat, process: RemoteStageProcess) -> tuple[str, str | None]:
            if (why := self._stop(seat, process)) is not None:
                return seat.node_id, f"its box {why}, so its stage was left running there"
            return seat.node_id, self._sent(ask_id, seat.node_id, process)

        with Threads(len(held)) as pool:
            outcomes = list(pool.map(one, self._seats, held))
        self._write(ask_id, CLOSED, Closed(uncopied={node_id: why for node_id, why in outcomes if why is not None}))

    def _sent(self, ask_id: str, node_id: str, process: RemoteStageProcess) -> str | None:
        """The stage's record, copied home, packed and sent into the ask's folder on the tail, the packing and the
        sends within one wait of COPY_TIMEOUT_S on the tail's box, which its stop and the rental's deadline end too
        (`_Packing`), each send only while the tail's owner, read just before within that wait, is this run's
        (`_tail_refusal`) and the tail hasn't answered the close, and a failed one, whose own tries outlast no outage
        (`Box.send`), sent again `backoff_s` later while the wait lasts; why not, else None. An archive whose packing
        fails, by its wait or this disk, is removed, as one sent is."""
        if (missing := process.missing()) is not None:
            return f"its record never came home: {missing}"
        wait = self._tail.wait(COPY_TIMEOUT_S)
        if wait.left_s() == 0:
            return "its record came home, but the rental's deadline passed or the launcher stopped before it was sent"
        archive = process.record_dir.parent / f"{node_id}{ARCHIVE_SUFFIX}"
        if (unpacked := _packed(process.record_dir, archive, wait)) is not None:
            return f"its record came home, but {unpacked}"
        target, closed = f"{self._mailbox}/{ask_id}/{node_id}{ARCHIVE_SUFFIX}", f"{self._mailbox}/{ask_id}/{CLOSED}"
        look, failed = partial(self._tail.ssh, f"test ! -e {shlex.quote(closed)}"), 0
        # why: a tail that answered the close itself reads no record sent to it; a failed look is left to the send
        while (why := self._tail_refusal(wait)) is None and look(timeout_s=min(PACING.call_s, wait.left_s())) != 1:
            status, failed = self._tail.send(archive, target, timeout_s=wait.left_s()), failed + 1
            if status == 0 or wait.left_s() <= self._backoff_s(failed):
                archive.unlink()
                return None if status == 0 else f"its record came home but never reached the tail (scp exit {status})"
            say(f"failed: {node_id}'s record didn't reach the tail; sending it again in {self._backoff_s(failed):g} s")
            wait.pause(self._backoff_s(failed))
        archive.unlink()
        return f"its record came home, but the tail {why or 'answered the close itself'}, so it was never sent"

    def _replayed(self, ask_id: str) -> None:
        """Answer a REPLAY: the stage's record replayed on its own box under the ask's own name, its owner read just
        before (`box_replay.replay_on`), and the replay's exit status, or why it was never sent; the launcher's stop
        ends the replay's wait at once; a REPLAY whose read never came back waits for the next look."""
        if (ask := self._read(ask_id, REPLAY, ReplayAsk)) is None:
            return
        seat = None if isinstance(ask, str) else next((s for s in self._seats if s.node_id == ask.node_id), None)
        if isinstance(ask, str) or seat is None:
            refused = ask if isinstance(ask, str) else f"it names no stage of this ring: {ask.node_id}"
            self._write(ask_id, REPLAYED, Replayed(status=NOT_SENT, refused=refused))
            return
        record = f"{seat.stage.record_dir}/{ask.run_id}"
        arm = self._run_dir / "replays" / ask_id
        try:  # boundary: a box relabelled since its stage started would take the replay's script and run it as root
            status = replay_on(seat.box, seat.stage, seat.node_id, record, arm, key=ask_id)
        except NotOursError as error:
            self._write(ask_id, REPLAYED, Replayed(status=NOT_SENT, refused=f"the {seat.node_id}'s box {error.why}"))
            return
        self._write(ask_id, REPLAYED, Replayed(status=status))


def _packed(record_dir: Path, archive: Path, wait: Wait) -> str | None:
    """`record_dir` packed into `archive` within `wait` (`_Packing`); why it wasn't, the archive then removed, else
    None."""
    # boundary: a record of up to RECORD_ROOM_BYTES packed here, cut by its wait, or refused by this disk
    try:
        with _Packing(archive, wait=wait) as out, tarfile.open(fileobj=out, mode="w") as packed:
            packed.add(record_dir, arcname=".")
    except PackingCutError as cut:
        archive.unlink(missing_ok=True)
        return f"{cut} while it was packed"
    except OSError as error:
        archive.unlink(missing_ok=True)
        return f"it couldn't be packed here ({error})"
    return None


@contextmanager
def answering(launcher: Launcher, *, every_s: float = TICK_S) -> Generator[Future[None]]:
    """`launcher` ticking in a thread of its own while the body runs, every `every_s`, stopped once the body ends,
    however it ends: the tick under way ends first, a replay's wait and a record's packing at once (`Launcher.stop`)
    and any other step by its own bound and the rental's deadline at the latest, and the stages the launcher still
    holds are then stopped (`Launcher.close`). It gives the thread's future, whose `result()` raises a fault of the
    ticks, so the caller reads it once the body's work is done."""
    stop = threading.Event()

    def ticks() -> None:
        while not stop.is_set():
            launcher.tick()
            stop.wait(every_s)

    with Threads(1) as pool:
        future = pool.submit(ticks)
        try:  # why: the thread stops however the body ends, so the pool's shutdown waits for one tick, never the run
            yield future
        finally:
            stop.set()
            launcher.stop()
            future.exception()
            launcher.close()
