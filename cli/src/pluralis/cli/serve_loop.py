"""A served ring's loop, the middle of `up` (`pluralis.cli.up`): each LOOK_S, the minute pulls' stops, the spend so far
against the run's cap less CAP_MARGIN_H of the ring's hourly price, when it has one (`extensions.cap_usd`), the tunnel
kept, the serving driver looked at, a lost tail and a box's dead pulls each told from this machine's own network going
down (`lost_tail`, `dead_pull`), and the footer's numbers, all read from the tail's records the minute pulls bring home
(`pluralis.cli.part_pull`). The spend is `costs.spent_usd`'s: the pulls' bytes as their copies landed here
(`part_pull.Tally`), and each stage's weights as its fetch recorded them, from each GPU box's fetch record pulled home
once the setup has passed (`weights_fetched`, `costs.fetched_bytes`).

Each look also counts the sessions the tail's pulled events show admitted and not yet finished (`Sessions`), which
`up`'s chat shows as other clients' requests, says when those events show the ring stalled and when it caught up
(`Stalls`, which `reproduce`'s watch reads too), and warns once when the serving's end or the cap's stop at the ring's
price is within END_WARN_S (`end_warning`).

The footer's rate is the benchmark's tokens per second per sequence (`metrics.interval_rate`): each request's committed
tokens after its first delivery over the seconds from its first delivery to its last, its median over the requests
served so far that have two deliveries. A delivery is a round's committed tokens for one session, which the coordinator
hands that session's stream as it records the round, so the tail's round records give each request's deliveries at the
coordinator's completion stamps; the client gets each one a tunnel's one-way time later, the same for every delivery,
so the intervals hold. `bench_report` reads deliveries from round records the same way. E[C] beside it is the committed
tokens per row of the decode rounds, and the share accepted their drafts kept over drafts offered.
"""

import contextlib
import math
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import Future
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from functools import partial
from pathlib import Path
from typing import Annotated, Final

import msgspec

from pluralis.cli import costs, down, models, stops
from pluralis.cli.bench_results import REQUESTS_FILE, RequestRecord
from pluralis.cli.console import Lines, Status, clock_time, duration
from pluralis.cli.detached import PACING, looked
from pluralis.cli.gpu_stage import FETCH_RECORDS, MODELS
from pluralis.cli.metrics import Delivery, interval_rate, quantile
from pluralis.cli.part_pull import PULLING, SO_FAR, Pulling, Tally, meanwhile, pulled
from pluralis.cli.placement.extensions import cap_usd
from pluralis.cli.provider import Provider
from pluralis.cli.ring_cut import TAIL
from pluralis.cli.ring_run import Placed
from pluralis.cli.tunnel import Tunnel
from pluralis.cli.waiting import Waiting
from pluralis.contracts.errors import ContractError
from pluralis.contracts.plan import Operation
from pluralis.contracts.round_record import RoundRecord, decode_round_record
from pluralis.telemetry.catalog import EventName
from pluralis.telemetry.sink import EVENTS_FILE

SERVE: Final = "serve"
ROUND_RECORDS_FILE: Final = models.engine().round_records_file
# why: the folder in the ring's folder each box's fetch record comes home to, a folder for each role
FETCHED: Final = "fetched"
# units: hours of the ring's price kept back under the cap, so the copy and the destroy still fit
CAP_MARGIN_H: Final = 0.25
# units: seconds between the serving loop's looks, the minute pulls' own period
LOOK_S: Final = 60.0
# why: the looks in a row whose poll of the tail fails before the loop asks every box whether it answers; three keep a
# lost tail's ring billing about three minutes past its loss, and a link that drops for a minute outlasts none
LOST_LOOKS: Final = 3
# why: the failed minute pulls in a row of one box, over as many looks in a row that reached the ring, at which the
# serving ends, since the spend checked against the cap then stands where the last pull left it; three keep a box's
# records at most three minutes behind
DEAD_PULLS: Final = 3
# why: the share of the minute pull's per-file cap at which a record copied here stops the serving, before the pull
# leaves the file on the tail and the spend would price its traffic as it stood
PULL_BOUND_SHARE: Final = 0.9
# units: seconds before the serving's end or the cap's stop, at the ring's hourly price, at which the loop warns once;
# ten minutes leave a chat's user time to finish a reply and copy what they need
END_WARN_S: Final = 600.0
# units: Clock32 microseconds, after which the coordinator's stamps wrap
CLOCK_WRAP_US: Final = 2**32
US_PER_S: Final = 1e6
MIB: Final = 2**20


@dataclass(slots=True, kw_only=True)
class Deliveries:
    """The tail's deliveries as its round records come home: the bytes of each file read so far, whole lines only;
    each session's deliveries, in seconds from its first on a clock unwrapped from the coordinator's Clock32 stamps,
    and its last stamp; and the decode rows' count with their committed tokens and drafts offered and kept."""

    read: dict[Path, int] = field(default_factory=dict[Path, int])
    sessions: dict[str, list[Delivery]] = field(default_factory=dict[str, list[Delivery]])
    last_us: dict[str, int] = field(default_factory=dict[str, int])
    rows: int = 0
    committed: int = 0
    drafted: int = 0
    accepted: int = 0

    def take(self, so_far: Path) -> None:
        """Read the whole lines the serving's round records in the tail's pulled `so_far` gained since the last call; a
        line that doesn't decode counts nothing, and a line still being written waits for the next call."""
        for line in new_lines(sorted(so_far.glob(f"**/{ROUND_RECORDS_FILE}")), self.read):
            if (record := _decoded(decode_round_record, line)) is not None:
                self._add(record)

    def _add(self, record: RoundRecord) -> None:
        """One round's deliveries, and a decode round's counts."""
        for row in record.rows:
            if row.committed_count:
                self._delivered(row.session_id, record.completed_us, row.committed_count)
            if record.operation is Operation.DECODE:
                self.rows += 1
                self.committed += row.committed_count
                self.drafted += row.draft_count
                self.accepted += row.accepted_count

    def _delivered(self, session: str, stamp_us: int, tokens: int) -> None:
        """A delivery of `tokens` to `session` at the coordinator's `stamp_us`; a session's deliveries come a round
        or so apart, far inside the Clock32 wrap, so the span from its last is taken modulo the wrap."""
        held = self.sessions.setdefault(session, [])
        at_s = held[-1].at_s + (stamp_us - self.last_us[session]) % CLOCK_WRAP_US / US_PER_S if held else 0.0
        held.append(Delivery(at_s=at_s, tokens=tokens))
        self.last_us[session] = stamp_us

    def rate(self) -> tuple[float | None, int]:
        """The median of the requests' tok/s per sequence (`metrics.interval_rate`), None before any request has two
        deliveries, and how many requests it is over."""
        rates = [rate for held in self.sessions.values() if (rate := interval_rate(held)) is not None]
        return quantile(rates, 0.5), len(rates)


def new_lines(paths: Sequence[Path], read: dict[Path, int]) -> list[bytes]:
    """The whole lines each of `paths` gained past the bytes `read` holds for it, which move to the end of its last
    whole line, so a line still being written waits for the next call."""
    lines: list[bytes] = []
    for path in paths:
        start = read.get(path, 0)
        with path.open("rb") as handle:
            handle.seek(start)
            data = handle.read()
        whole = data.rfind(b"\n") + 1
        read[path] = start + whole
        lines += data[:whole].splitlines()
    return lines


class _SessionEvent(msgspec.Struct, frozen=True):
    """The two fields of an event line that `Sessions` reads; every other field is passed over."""

    event_name: str = ""
    session_id: str = ""


_SESSION_EVENT: Final = msgspec.json.Decoder(_SessionEvent)
ADMITTED: Final = EventName.SESSION_REQUEST_ADMITTED.value
FINISHED: Final = EventName.SESSION_REQUEST_FINISHED.value


@dataclass(slots=True, kw_only=True)
class Sessions:
    """The sessions the tail's events show admitted and not yet finished, as its event records come home: the bytes of
    each file read so far, whole lines only, and the sessions open."""

    read: dict[Path, int] = field(default_factory=dict[Path, int])
    open: set[str] = field(default_factory=set[str])

    def take(self, so_far: Path) -> None:
        """Read the whole lines the tail's event records in its pulled `so_far` gained since the last call; a line that
        isn't a session's event counts nothing."""
        for line in new_lines(sorted(so_far.glob(f"**/{EVENTS_FILE}")), self.read):
            event = _session_event(line)
            if event.event_name == ADMITTED and event.session_id:
                self.open.add(event.session_id)
            elif event.event_name == FINISHED:
                self.open.discard(event.session_id)


# why: a box's records are untrusted, and a span of a day at most keeps the clock arithmetic on it in range
type _Span = Annotated[int, msgspec.Meta(ge=0, le=86_400_000)]


class _StallEvent(msgspec.Struct, frozen=True):
    """The fields of an event line that `Stalls` reads, in the units the coordinator writes them; every other field is
    passed over."""

    event_name: str = ""
    ts: datetime | None = None
    waited_ms: _Span = 0
    deadline_ms: _Span = 0
    stalled_ms: _Span = 0


_STALL_EVENT: Final = msgspec.json.Decoder(_StallEvent)
STALLED: Final = EventName.ENGINE_RING_STALLED.value
RESUMED: Final = EventName.ENGINE_RING_RESUMED.value
_MS_PER_S: Final = 1000


@dataclass(slots=True, kw_only=True)
class Stalls:
    """The ring's stalls as the tail's event records come home, said in the user's words: `ends`, what happens once the
    coordinator gives up, and `work`, what was in flight. It holds the bytes of each file read so far, whole lines
    only."""

    ends: str
    work: str
    read: dict[Path, int] = field(default_factory=dict[Path, int])

    def take(self, so_far: Path) -> list[tuple[str, str]]:
        """The step lines, word and text, for the stalls the tail's event records in its pulled `so_far` gained since
        the last call: a `waiting` line for a stall still open, saying since when and until when the ring waits, and a
        `resumed` line once the ring caught up, alone for a stall that began and ended between two calls."""
        said: list[tuple[str, str]] = []
        waiting: tuple[str, str] | None = None
        for line in new_lines(sorted(so_far.glob(f"**/{EVENTS_FILE}")), self.read):
            event = _decoded(_STALL_EVENT.decode, line)
            if event is None or event.ts is None:
                continue
            if event.event_name == STALLED:
                waiting = ("waiting", self._waiting(event.ts, event.waited_ms, event.deadline_ms))
            elif event.event_name == RESUMED:
                waiting = None
                said.append(("resumed", self._resumed(event.stalled_ms)))
        return [*said, *([waiting] if waiting is not None else [])]

    def _waiting(self, at: datetime, waited_ms: int, deadline_ms: int) -> str:
        """The waiting line's text for a stall recorded at `at`, its oldest plan then `waited_ms` old, which the
        coordinator ends `deadline_ms` after that plan's issue."""
        since = at - timedelta(milliseconds=waited_ms)
        until = clock_time(since + timedelta(milliseconds=deadline_ms))
        return (
            f"no result from the ring since {clock_time(since)}: a link inside it, or one of its machines, is slow or "
            f"stopped answering; it waits until {until}, then {self.ends}"
        )

    def _resumed(self, stalled_ms: int) -> str:
        """The resumed line's text for a stall that lasted `stalled_ms`."""
        stalled = duration(stalled_ms / _MS_PER_S)
        return f"the ring caught up after a {stalled} stall; {self.work} in flight took that much longer"


def _session_event(line: bytes) -> _SessionEvent:
    """The fields `Sessions` reads of one event line, none for a line that isn't a JSON object of them."""
    found = _decoded(_SESSION_EVENT.decode, line)
    return found if found is not None else _SessionEvent()


# why: one decoder for every line of the requests' records a part's minute pulls bring home
_SERVED: Final = msgspec.json.Decoder(RequestRecord)


def served_requests(so_far: Path, read: dict[Path, int]) -> list[RequestRecord]:
    """The requests whose records the tail's pulled `so_far` gained since the last call, whole lines only (`new_lines`,
    with `read`); a line that doesn't decode as one counts nothing."""
    lines = new_lines(sorted(so_far.glob(f"**/{REQUESTS_FILE}")), read)
    return request_records(lines)


def request_records(lines: Iterable[bytes]) -> list[RequestRecord]:
    """The request records among whole lines from a held workload, a minute pull or an archive."""
    return [found for line in lines if (found := _decoded(_SERVED.decode, line)) is not None]


def _decoded[T](decode: Callable[[bytes], T], line: bytes) -> T | None:
    """One record line as `decode` reads it, None for one that doesn't decode."""
    try:  # boundary: a record line from a rented box, untrusted; one that doesn't decode counts nothing
        return decode(line)
    except (msgspec.DecodeError, UnicodeDecodeError, ContractError):
        return None


@dataclass(frozen=True, slots=True, kw_only=True)
class Pull:
    """One box's minute pulls as the serving holds them: the folder they come home to, their tally, and the thread
    that runs them (`part_pull.meanwhile`), whose end, while the serving runs, is a fault."""

    folder: Path
    tally: Tally
    thread: Future[None]


@dataclass(slots=True, kw_only=True)
class Serving:
    """A ring as it serves: its placement and the providers its boxes sit on, the run's folders, when the serving ends,
    its tunnel and lap, the bytes each stage's fetch downloaded by its box's name, each box's minute pulls by its role
    and their per-file cap, the deliveries read so far, and the seconds between the loop's looks."""

    placed: Placed
    providers: Mapping[str, Provider]
    place_dir: Path
    ring_dir: Path
    ends_s: float
    tunnel: Tunnel
    lap_ms: float
    weight_bytes: Mapping[str, int]
    pulls: Mapping[str, Pull]
    copy_bytes: int
    deliveries: Deliveries = field(default_factory=Deliveries)
    sessions: Sessions = field(default_factory=Sessions)
    stalls: Stalls = field(default_factory=partial(Stalls, ends="the ring shuts down", work="requests"))
    look_s: float = LOOK_S


def minute_pulls(
    stack: contextlib.ExitStack[bool | None],
    ring: Placed,
    folder: Path,
    copy_bytes: int,
    pulling: Pulling = PULLING,
    *,
    serving: bool = True,
) -> dict[str, Pull]:
    """Each box's minute pulls (`part_pull.meanwhile`), started in `stack`, which stops them as it closes, each into
    its role's folder in `folder`: the tail's serving records (the part SERVE), unless `serving` is False, as for
    `reproduce`, which pulls each part's on the tail while it runs (`ring_part.polled`), and each other box's stage
    records (the part its role names), so a lost box loses at most its last minute."""
    pulls: dict[str, Pull] = {}
    for role, ring_box in ring.boxes.items():
        if role == TAIL and not serving:
            continue
        (into := folder / role).mkdir(parents=True)
        part, tally = SERVE if role == TAIL else role, Tally()
        box_pulls = meanwhile(
            ring_box.box, ring.deadline, into, part, copy_bytes=copy_bytes, pulling=pulling, tally=tally
        )
        pulls[role] = Pull(folder=into, tally=tally, thread=stack.enter_context(box_pulls))
    return pulls


def weights_fetched(ring: Placed, ring_dir: Path, copy_bytes: int) -> dict[str, int] | str:
    """The bytes each box's fetch downloaded, by the box's name (`costs.fetched_bytes`), its fetch record pulled home
    (`part_pull.pulled`) into FETCHED in `ring_dir`, each file at most `copy_bytes`, a pull that fails asked again
    within one pull's bound (`Box.tried`); none for a model whose boxes fetch nothing (`gpu_stage.MODELS`). Why a box's
    can't be priced, a pull that didn't come home or a record it lacks, instead of the bytes."""
    if ring.model.model_id not in MODELS:
        return {}
    sizes: dict[str, int] = {}
    for role, ring_box in ring.boxes.items():
        folder = ring_dir / FETCHED / role
        folder.mkdir(parents=True, exist_ok=True)
        box = ring_box.box
        pull = partial(pulled, box, ring.deadline, folder, FETCH_RECORDS, copy_bytes=copy_bytes, pulling=PULLING)
        why = box.tried(
            pull, box.wait(ring.deadline.bound(PULLING.call_s)), what=f"the pull of the {role}'s fetch record"
        )
        events = folder / SO_FAR / EVENTS_FILE
        if why is not None or not events.is_file():
            return f"the {role}'s fetch record didn't come home ({why or 'the box holds none'})"
        sizes[ring_box.candidate.name] = costs.fetched_bytes(costs.lines_of([events]))
    return sizes


def fetch_seconds(ring: Placed, ring_dir: Path) -> dict[str, float]:
    """The seconds each box's fetch took, by the box's name (`costs.fetched_seconds`), from the fetch record
    `weights_fetched` brought home; none for a box whose record didn't come home."""
    return {
        ring_box.candidate.name: costs.fetched_seconds(
            costs.lines_of([ring_dir / FETCHED / role / SO_FAR / EVENTS_FILE])
        )
        for role, ring_box in ring.boxes.items()
        if (ring_dir / FETCHED / role / SO_FAR / EVENTS_FILE).is_file()
    }


def pull_stop(serving: Serving) -> str | None:
    """Why the serving must stop for the minute pulls, else None: a file the tail's last proven pull left there for
    holding more than the pull's cap, or a copy here at PULL_BOUND_SHARE of it. Past the cap the pulls bring no more
    of a file, so the spend would price its traffic as it last stood."""
    cap, tail = f"{serving.copy_bytes / MIB:.1f} MiB", serving.pulls[TAIL]
    if tail.tally.over:
        name, size = min(tail.tally.over.items())
        return f"stopped: the tail's {name} reached {size / MIB:.1f} MiB, past the minute pull's {cap} cap"
    for path in sorted((tail.folder / SO_FAR).rglob("*")):
        if path.is_file() and (size := path.stat().st_size) >= PULL_BOUND_SHARE * serving.copy_bytes:
            return f"stopped: the tail's {path.name} reached {size / MIB:.1f} MiB, near the minute pull's {cap} cap"
    return None


def spend_now(serving: Serving, now: datetime, waits: Waiting | None = None) -> float:
    """The run's spend to `now` (`costs.spent_usd`): the boxes' hours, the search's transfer, each stage's weights,
    the bytes the minute pulls' copies landed, and the serving traffic the tail's records pulled home show; the ring
    and that traffic go to the run's waiting view `waits` too, so its run line prices the same (`Waiting.served`)."""
    so_far, boxes = serving.pulls[TAIL].folder / SO_FAR, serving.placed.boxes
    events = costs.lines_of(sorted(so_far.glob(f"**/{EVENTS_FILE}")))
    rounds = len(costs.lines_of(sorted(so_far.glob(f"**/{ROUND_RECORDS_FILE}"))))
    order = [ring_box.candidate.name for ring_box in boxes.values()]
    pulled = {boxes[role].candidate.name: pull.tally.copied_bytes for role, pull in serving.pulls.items()}
    served = costs.traffic(events, rounds, pulled_bytes=pulled, weight_bytes=serving.weight_bytes)
    if waits is not None:
        waits.served(order, served)
    return costs.spent_usd(serving.place_dir, order, served, now)


def status_now(serving: Serving, spent: float, hourly: float, left_s: float) -> Status:
    """The footer's and the chat's numbers, once the round records and events the pulls brought home since the last
    look are read: a stage is up while its box's last minute pull reached it."""
    deliveries, so_far = serving.deliveries, serving.pulls[TAIL].folder / SO_FAR
    deliveries.take(so_far)
    serving.sessions.take(so_far)
    tok_s, requests = deliveries.rate()
    return Status(
        tok_s=tok_s,
        requests=requests,
        e_c=deliveries.committed / deliveries.rows if deliveries.rows else None,
        accepted=deliveries.accepted / deliveries.drafted if deliveries.drafted else None,
        lap_ms=serving.lap_ms,
        spent_usd=spent,
        minutes_left=left_s / 60,
        usd_per_hour=hourly,
        stages=len(serving.pulls),
        stages_up=sum(pull.tally.failed == 0 for pull in serving.pulls.values()),
        in_flight=frozenset(serving.sessions.open),
    )


def end_warning(cap: float | None, held_usd: float, hourly: float, left_s: float) -> str | None:
    """The line that warns that the serving stops within END_WARN_S, at its end `left_s` away or at the stop at the
    run's `cap`, if it has one, `held_usd` being the spend and the cap's margin, at the ring's `hourly` price; None
    while neither is near."""
    to_cap_s = (cap - held_usd) / hourly * 3600 if cap is not None and hourly > 0 else math.inf
    stop_s = min(left_s, to_cap_s)
    if stop_s > END_WARN_S:
        return None
    minutes = f"{max(math.ceil(stop_s / 60), 1)} min"
    at = clock_time(datetime.fromtimestamp(time.time() + stop_s, UTC), datetime.now(UTC))
    where = f"at {at}" if left_s <= to_cap_s else f"at the cap's stop, {at} at {hourly:.2f} USD/h"
    return f"the serving ends in {minutes}, {where}; then the records come home and every box is destroyed"


def served(lines: Lines, serving: Serving, script: str) -> str | None:
    """Serve until the run's end: each look, the pulls' stops (`pull_stop`), the spend checked against the run's cap,
    when it has one (`extensions.cap_usd`), less CAP_MARGIN_H of the ring, the tunnel kept, the serving driver looked
    at, the pulls' health (`dead_pull`), and the status shown. A driver that ended ends the serving, naming the boxes
    that don't answer; so does a tail whose polls fail LOST_LOOKS looks in a row while another box answers, since a
    stage lost ends a ring with no spare, and a box whose pulls fail while the looks reach the ring. With no box
    answering this machine's own network is down, so the loop waits on, the cap checked against the boxes' hours and
    the traffic the pulls last brought home. None at the planned end; otherwise the line that says why it ended
    early."""
    seed = serving.placed.seed
    order = [ring_box.candidate.name for ring_box in serving.placed.boxes.values()]
    hourly = costs.ring_usd_per_hour(seed, order)
    margin = CAP_MARGIN_H * hourly
    tail = serving.placed.boxes["tail"]
    failed = reached = 0
    warned = False
    while (left_s := serving.ends_s - time.time()) > 0:
        if (full := pull_stop(serving)) is not None:
            return f"{full}; the records so far are copied and the boxes destroyed"
        spent, cap = spend_now(serving, costs.now_utc(), lines.waits), cap_usd(serving.place_dir, seed)
        if cap is not None and spent + margin >= cap:
            return f"stopped: the spend reached {spent:.2f} USD, within {margin:.2f} of the {cap:g} cap"
        if not warned and (warning := end_warning(cap, spent + margin, hourly, left_s)) is not None:
            warned = True
            lines.step("warn", warning)
        if not serving.tunnel.kept():
            lines.step("tunnel", "the tunnel to the tail dropped and is being opened again")
        poll = looked(tail.box, serving.ring_dir, script, call_s=PACING.call_s)
        failed = 0 if poll is not None else failed + 1
        # why: a look reaches the ring when the tail answers it or a box's last minute pull reached that box; none does
        # while this machine's own connection is down, which fails every box's polls and pulls at once
        pulled_one = any(pull.tally.failed == 0 for pull in serving.pulls.values())
        reached = reached + 1 if poll is not None or pulled_one else 0
        if poll is not None and poll[0] is not None:
            quiet = silent(serving)
            named = f"; not answering: {', '.join(quiet)}" if quiet else ""
            return f"failed: the ring stopped serving (the tail's driver ended with exit {poll[0]}){named}"
        if failed >= LOST_LOOKS and (lost := lost_tail(lines, serving, failed)) is not None:
            return lost
        if (dead := dead_pull(serving, reached)) is not None:
            return dead
        for word, text in serving.stalls.take(serving.pulls[TAIL].folder / SO_FAR):
            lines.step(word, text)
        lines.status(status_now(serving, spent, hourly, left_s), time.monotonic())
        stops.pause(min(serving.look_s, max(left_s, 0.0)))
    return None


def dead_pull(serving: Serving, reached: int) -> str | None:
    """Why the serving ends for a box's minute pulls, else None: their thread ended, or their last DEAD_PULLS pulls
    failed while the last DEAD_PULLS looks each reached the ring, `reached` of them in a row, since the spend checked
    against the cap then stands where the last pull left it. A look and a pull each come once a minute, so those looks
    span the failed pulls. Pulls that fail while this machine's own connection is down, as every box's do then, end
    nothing, and a box's count from that time gives way to its next pull before the looks reach DEAD_PULLS again. The
    teardown that follows copies every box's records home before it destroys the box."""
    for role, pull in serving.pulls.items():
        name, unchecked = f"{serving.placed.boxes[role].candidate.name} ({role})", "so the cap can't be checked"
        if pull.thread.done():
            fault = pull.thread.exception()
            why = f"{type(fault).__name__}: {fault}" if fault is not None else "with no fault"
            return f"failed: the minute pulls of {name} stopped ({why}), {unchecked}"
        if pull.tally.failed >= DEAD_PULLS and reached >= DEAD_PULLS:
            return f"failed: the last {pull.tally.failed} minute pulls of {name} failed, {unchecked}"
    return None


def silent(serving: Serving) -> list[str]:
    """Each box of the ring that doesn't answer as `down` judges one (`down.unanswered`), which admits this machine's
    address first and proves nothing of a box whose admission failed or whose owner can't be read, each as its name
    and role in ring order."""
    boxes = serving.placed.boxes
    found = down.unanswered(serving.placed, serving.providers, list(boxes))
    return [f"{box.candidate.name} ({role})" for role, box in boxes.items() if role in found]


def lost_tail(lines: Lines, serving: Serving, failed: int) -> str | None:
    """Why the serving ends once `failed` polls of the tail in a row have failed: its line when the tail doesn't answer
    and another box does (`silent`); None when no box answers, since this machine's network is then the one down,
    which a line says once a run of failures, and None when the tail answers or nothing proves it doesn't."""
    found = silent(serving)
    tail = serving.placed.boxes["tail"]
    if len(found) == len(serving.placed.boxes):
        if failed == LOST_LOOKS:
            lines.step("network", "no box answers, so this machine's network may be down; serving on until it's back")
        return None
    if f"{tail.candidate.name} ({tail.role})" not in found:
        return None
    return f"failed: the tail {tail.candidate.name} stopped answering for {failed} looks while the others answer"
