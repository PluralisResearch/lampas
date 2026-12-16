"""The records ring placement keeps in its run folder, one JSON file per step, each written whole so an interruption
leaves the previous record or the new one, and each read back strictly, so a later step never acts on a record it
cannot parse. Every record names each box by its candidate name and the vast instance and address it measured.

A record is valid only for the records it was made from. Each carries their digests as its `inputs`, those they were
made from included, so one comparison with the files now in the run folder shows any change upstream. The seed, check,
probe and burst records hold entries, each one box's or one directed pair's (`Entried`), and a record made from one
names its terms and each entry it read apart, `<record>#terms` and `<record>#<entry>`, so a release, which leaves
every record as written, or an add, which appends candidates to the seed, stales no entry it didn't touch. A step that
later steps read records its outcome as its `problems`, empty when it passed, for every outcome: refused before its
own work, it records that refusal alone over any older record of its own. A later step reads it only through
`Reading`, which refuses a record that did not pass or whose inputs have changed, so no step acts on a failed step,
on an older record a refused rerun replaced, or on a record made from a rerun's predecessor. What the run owns is its
ownership log (`OWNED`), one line per sighting, only ever appended to, by one writer at a time under its lock.
"""

import contextlib
import fcntl
import hashlib
import re
from collections.abc import Collection, Generator, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Final, Literal, NoReturn, Self

import msgspec
from msgspec import structs

from pluralis.cli.deadline import Deadline
from pluralis.cli.durable import flushed
from pluralis.cli.placement import choice, entries
from pluralis.cli.placement.entries import ENTRY_MARK, Entried, pair
from pluralis.cli.placement.origin import Origin
from pluralis.cli.placement.seed_records import Seed
from pluralis.cli.provider import BoxId

SEED, CHECK, PROBE, BURST = "seed.json", "check.json", "probe.json", "burst.json"
CHOICE, RELEASE = "choice.json", "release.json"
GATES, TRACES, CENSUS, QUALIFIES = "gates", "traces", "census", "qualifies"
# why: the trace step names each record under TRACES for its UTC instant to the microsecond, so its names sort in time
# order; the ring launcher reads the newest of the names this format gives and no other; the census names its records
# and listings under CENSUS the same way, and qualify each record under QUALIFIES, every one of which choose reads
TRACE_STAMP: Final = "%Y%m%dT%H%M%S%fZ"
TRACE_NAME: Final = re.compile(r"\d{8}T\d{12}Z\.json")
OWNED = "owned.jsonl"
HUNT = "hunt.jsonl"


class Step(msgspec.Struct, frozen=True, kw_only=True):
    """The base of a step's record that later steps read: the SHA-256 of every record it was made from, directly or
    through another, by record name, and why the step failed, empty when it passed. A step refused before its own
    work records this alone."""

    inputs: dict[str, str]
    problems: list[str]


class HostCheck(msgspec.Struct, frozen=True, kw_only=True, omit_defaults=True):
    """One candidate's host check: the instance and address checked, whether ssh answered, the egress the trace
    saw, the proxies, tunnels and card, the ports this step picked (a TLS ring's link's too), every problem that
    excludes it, the origin AS of its public address, None in a record written before the check looked it up, why
    its deadline guard did not read back armed, its ssh's failure among them, None when it did, and whether its
    problems only suspect the box, as this machine's connection dropping fails its calls too (`network.host_check`),
    so the check checks it again before it refuses it (`faults.settle_checks`), and whether the check refused the box
    for them as a fault of its own (`pinned`, `faults.check_drops`)."""

    name: str
    instance_id: BoxId | None
    public_ip: str | None
    ssh: bool
    egress_ip: str | None
    egress_loc: str | None
    colo: str | None
    warp: str | None
    proxy_vars: list[str]
    tunnels: list[str]
    gpu: str | None
    nproc: int | None
    loadavg: list[float]
    probe_port: int | None
    burst_port: int | None
    problems: list[str]
    origin: Origin | None = None
    ring_port: int | None = None
    unguarded: str | None = None
    suspected: bool = False
    pinned: bool = False

    @property
    def direct(self) -> bool:
        """No problem excludes it."""
        return not self.problems


class Check(Step, frozen=True, kw_only=True):
    """The host checks, by candidate, and why the step failed: its direct boxes seat no ring (`sites.unseated`)."""

    trace_url: str
    hosts: list[HostCheck]

    def entries(self) -> dict[str, HostCheck]:
        """Each host check by its candidate's name."""
        return {host.name: host for host in self.hosts}

    def only(self, keys: Collection[str]) -> Self:
        """The record with only the host checks `keys` names."""
        return structs.replace(self, hosts=[host for host in self.hosts if host.name in keys])


class Visit(msgspec.Struct, frozen=True, kw_only=True):
    """One directed pair's connects from its source: why the visit was refused, None when it measured, the samples,
    the failures by error, the warm-up apart, the connects asked for and the source's load."""

    src: str
    dst: str
    round: int
    refused: str | None
    samples_ms: list[float]
    failures: list[str]
    warmup_ms: list[float]
    requested: int
    loadavg: list[float]


class Probe(Step, frozen=True, kw_only=True):
    """The edge matrix: connects per directed pair and their pause, why each listener was refused (None when it
    ran) and every visit."""

    connects: int
    pause_s: float
    listeners: dict[str, str | None]
    visits: list[Visit]

    def entries(self) -> dict[str, str | Visit | None]:
        """Each listener's outcome by its box's name and each visit by its pair's."""
        return {**self.listeners, **{pair(visit.src, visit.dst): visit for visit in self.visits}}

    def only(self, keys: Collection[str]) -> Self:
        """The record with only the listeners and visits `keys` names."""
        listeners = {name: why for name, why in self.listeners.items() if name in keys}
        visits = [visit for visit in self.visits if pair(visit.src, visit.dst) in keys]
        return structs.replace(self, listeners=listeners, visits=visits)


class BurstEdge(msgspec.Struct, frozen=True, kw_only=True, omit_defaults=True):
    """One directed edge's burst: whether its sender connected, the frames it sent and the socket error it named, and
    the frames its receiver logged and kept after the warm-up, each as that end's own message says, None where the
    message was refused or named no error; the window's summary, or why the window leaves the edge unmeasured; and a
    completed window's mean and slowest delivery after the warm-up, from its receiver's per-frame log, None where no
    log was read."""

    src: str
    dst: str
    connected: bool | None
    sent: int | None
    sender_error: str | None = None
    logged: int | None
    frames: int | None
    read_ms_p50: float | None
    read_ms_p95: float | None
    mbit_s_p50: float | None
    problem: str | None
    mean_delivery_ms: float | None = None
    slowest_delivery_ms: float | None = None


class Burst(Step, frozen=True, kw_only=True):
    """The bursts: the frame's bytes, the period, the frames each edge carried, each directed edge burst, scp's exit
    for the per-frame logs of each receiver the bursts ran into, and why the step failed: logs that never arrived."""

    frame_bytes: int
    period_s: float
    frames: int
    edges: list[BurstEdge]
    copies: dict[str, int]

    def entries(self) -> dict[str, int | BurstEdge]:
        """scp's exit for each receiver's logs by its name and each edge's burst by its pair's."""
        return {**self.copies, **{pair(edge.src, edge.dst): edge for edge in self.edges}}

    def only(self, keys: Collection[str]) -> Self:
        """The record with only the copies and edges `keys` names."""
        copies = {name: code for name, code in self.copies.items() if name in keys}
        return structs.replace(self, copies=copies, edges=[e for e in self.edges if pair(e.src, e.dst) in keys])


class EdgeRow(msgspec.Struct, frozen=True, kw_only=True, omit_defaults=True):
    """One directed edge the choice read, each figure the slowest reading of it (`placement.edges`): its connect and
    burst statistics, mean and slowest frame delivery (None where no burst or lap holds one), cost as a wide and as
    the closing hop, single stream in Mbit/s and the kind of reading it came from, a burst, a ring survey's one-stream
    run or a lap's frames (None where none ran), and at a fill's hop the pair whose figures it takes where no reading
    of its own gives one."""

    src: str
    dst: str
    rtt_ms: float | None
    rtt_p95_ms: float | None
    n: int
    failed: int
    retransmits: int
    unreachable: bool
    mbit_s: float | None
    jitter_ms: float | None
    drain_ms: float | None
    wide_ms: float | None
    closing_ms: float | None
    mean_delivery_ms: float | None = None
    slowest_delivery_ms: float | None = None
    stream_mbit_s: float | None = None
    stream_from: Literal["burst", "survey", "lap"] | None = None
    read_from: tuple[str, str] | None = None


class Place(msgspec.Struct, frozen=True, kw_only=True):
    """One place of the ring, head first: its site (`sites.site_of`) and its box, None for a fill the run lacks."""

    site: str
    box: str | None


class Choice(Step, frozen=True, kw_only=True, omit_defaults=True):
    """The ring in order, head first, empty while it needs fills, its modelled lap both ways and each hop, the spare
    and its substitutions, the candidates excluded with why, each candidate's site and network by one of its members,
    every edge read, why the step failed (no ring, no spare, or the fills it needs), the operator's fixed body seat and
    head (`choose --body`, `--head`), each None when unfixed, whether the seed's alternation rule (`--alternate`) chose
    it, each place's site and box, None at a fill, each site's count of those fills, and the ring's modelled p95 time
    to first token in s, None without a first-token model for its model and stages. An older record holds no networks,
    places, fills or time to first token."""

    order: list[str]
    lap_ms: float | None
    hops_ms: list[float]
    reverse_lap_ms: float | None
    spare: str | None
    spare_laps_ms: list[float]
    excluded: dict[str, list[str]]
    sites: dict[str, str]
    frame_bytes: int
    edges: list[EdgeRow]
    networks: dict[str, str] = msgspec.field(default_factory=dict[str, str])
    body: str | None = None
    head: str | None = None
    alternate: bool = False
    places: list[Place] = msgspec.field(default_factory=list[Place])
    fills: dict[str, int] = {}
    ttft_s: float | None = None


class LapHop(msgspec.Struct, frozen=True, kw_only=True, omit_defaults=True):
    """One wide hop of a lap as the relay at its end timed the frames into it after the lap's warm-up: how many, their
    mean and slowest delivery in ms after the first byte, the rate in Mbit/s at that mean, None at a mean of 0, and the
    delivery in ms the choice modelled for it, None where the choice holds no row of it."""

    src: str
    dst: str
    frames: int
    mean_delivery_ms: float
    slowest_delivery_ms: float
    mbit_s: float | None
    modelled_ms: float | None = None


class Lap(msgspec.Struct, frozen=True, kw_only=True):
    """One orientation's lap: its order, the head's laps, the expected lap, every problem (a refused head or relay,
    what the judgement found, its slow hops), and each wide hop as the relay at its end timed it (`LapHop`)."""

    order: list[str]
    lap_ms: list[float]
    lap_ms_p50: float | None
    lap_ms_p95: float | None
    expected_ms: float | None
    problems: list[str]
    hops: list[LapHop]


class Qualify(msgspec.Struct, frozen=True, kw_only=True):
    """The laps both ways at the ring's period, and whether the forward lap qualifies the ring; and the digests of
    the records it was made from."""

    inputs: dict[str, str]
    utc: str
    period_s: float
    seconds: float
    forward: Lap
    reverse: Lap
    passed: bool


class GateHop(msgspec.Struct, frozen=True, kw_only=True):
    """One hop's gate probe from its source box: why the probe was refused (None when it measured), the connects,
    failures, slow ones and median, the bound it was held to, and whether it passed."""

    src: str
    dst: str
    refused: str | None
    connects: int
    failed: int
    slow: int
    median_ms: float | None
    qualified_ms: float
    healthy: bool


class Gate(msgspec.Struct, frozen=True, kw_only=True):
    """One gate before a measured pass: every hop of the ring, the closing one included, and whether all passed; the
    digests of the records it was made from; and the seed's settings that decide whether the run's rates may be
    reported (`metrics.run_label`): its bar, whether it placed a smoke ring, and each stage's cluster by its address
    (`sites.staged`). An older gate reads with the decided bar, no smoke ring and None for its clusters."""

    inputs: dict[str, str]
    utc: str
    hops: list[GateHop]
    passed: bool
    bar: choice.Bar = msgspec.field(default_factory=choice.Bar)
    smoke: bool = False
    clusters: dict[str, str] | None = None


class RouteHop(msgspec.Struct, frozen=True, kw_only=True):
    """One TTL of a traced route: the addresses that answered, none for a row of stars, and their round trips in ms."""

    ttl: int
    addresses: list[str]
    rtt_ms: list[float]


class ProbedRoute(msgspec.Struct, frozen=True, kw_only=True):
    """One probe method's route of a trace (`route.PROBES`): the method, each TTL, traceroute's lines as it printed
    them, why it was cut short (None when it ran to its end, the only route the proof reads), and the AS numbers it
    passes in order, each at its first answer, the target's last."""

    probe: str
    route: list[RouteHop]
    printed: list[str]
    refused: str | None
    as_path: list[int]


class TracedHop(msgspec.Struct, frozen=True, kw_only=True):
    """One direction of a ring hop, the route from `src`'s box to `dst`'s public address: the address `src` sends from
    (`route.source_toward`), None when unknown; why the trace was refused (None when it ran), its route by each probe
    method, every answering address's origin AS (None for one no AS announces, as a private address), the probe
    methods whose route shows an address outside `src`'s network answering before the destination (`trace.shown_by`),
    and whether the hop is proven (`trace.unproven`): its two ends sit in two networks, and each direction is shown by
    one probe or the other. Both directions hold the same verdict, which no reader trusts: the trace step and launcher
    judge it again from the routes (`trace.refusals`)."""

    src: str
    dst: str
    target: str
    source: str | None
    refused: str | None
    routes: list[ProbedRoute]
    origins: dict[str, Origin | None]
    shown_by: list[str]
    proven: bool


class Traced(Step, frozen=True, kw_only=True):
    """The chosen ring's routes, every hop and the closing one traced both ways, from each end's box at `utc`: the
    evidence that each hop crosses between two networks over the public internet, a hop whose routes don't show it
    recorded unproven; and why the step failed: a trace refused, a hop's end with no origin AS, or a hop of the ring
    not proven, which refuses the ring."""

    utc: str
    hops: list[TracedHop]


class Released(msgspec.Struct, frozen=True, kw_only=True, omit_defaults=True):
    """One release: every box the run held when it began, its ownership log joined with the providers' listings, by
    the text of its id (`box_key`) with its label, since a JSON object's key is text and a vast id written as one reads
    back as text; those it kept and those it destroyed and proved gone, by id; every one not proven gone, by the text
    of its id, with why; what a provider was left with, by provider, with why (`fleet.Release`); and the digests of the
    records it was made from."""

    inputs: dict[str, str]
    utc: str
    scope: str
    held: dict[str, str]
    kept: list[BoxId]
    destroyed: list[BoxId]
    outstanding: dict[str, str]
    left: dict[str, str] = {}


def box_key(box_id: BoxId) -> str:
    """The text of a box's id as a record's object key holds it: vast's integer in decimal, a cloud's id whole."""
    return str(box_id)


class Swept(msgspec.Struct, frozen=True, kw_only=True):
    """One sweep: the owner and purpose it swept, the age past which a box counted as a lost run's, the instances it
    set out to destroy, those it destroyed and proved gone, and every one not proven gone or left alone, with why, by
    instance."""

    utc: str
    owner: str
    purpose: str
    older_than_s: float
    targets: dict[int, str]
    destroyed: dict[int, str]
    outstanding: dict[int, str]


class Sighting(msgspec.Struct, frozen=True, kw_only=True):
    """One line of the run's ownership log: a box under one of the run's labels, by its provider's id
    (`provider.BoxId`), and how the run came to know of it: a create's reply named it (`created`), a listing showed it
    under the run's label (`listed`), or a destroy proved it gone by consecutive listings (`gone`)."""

    utc: str
    instance: BoxId
    label: str
    event: Literal["created", "listed", "gone"]


class StepRefusedError(ValueError):
    """A step refused before its own work: a record it needs is missing, did not pass or was made from records that
    have changed since, or the rental's deadline has passed."""


def digest(data: bytes) -> str:
    """A record's SHA-256, as a record's `inputs` name it."""
    return hashlib.sha256(data).hexdigest()


# why: the records a later step reads entry by entry (`Entried`), by name, each with the kind its entries decode as
ENTRIES: Final[Mapping[str, type[Seed | Check | Probe | Burst]]] = {
    SEED: Seed,
    CHECK: Check,
    PROBE: Probe,
    BURST: Burst,
}


@dataclass(frozen=True, slots=True, kw_only=True)
class Pinned:
    """What a command that runs steps over a placement fixed as it began, which every step it runs keeps to: the
    digests of the records it read, and the rental's deadline it read once, on this machine's monotonic clock."""

    digests: Mapping[str, str]
    deadline: Deadline


class Reading:
    """The records one run of a step reads, and the digests its own record carries as `inputs`: each record read,
    with every digest that record carries, one digest a record, or for a record of entries (`ENTRIES`) one for its
    terms and one for each entry the step read. A record is read only when current: present, passed, made from
    exactly the records and entries now in the run folder that the step reads from, and from the very versions of them
    this step read, so every record a step reads belongs to one snapshot of the run folder. A step refused before its
    work records that refusal over its own record, `writes`, when later steps read that record. A command that runs
    steps over the snapshot it read itself gives each step that snapshot's digests and the deadline it fixed as
    `pinned` (`Pinned`): a record found at another digest is refused, so every step it runs acts on the records it
    read, and the step's waits end at that `deadline`, never one read again off the wall clock, which a step run alone
    reads from the seed."""

    def __init__(self, run_dir: Path, *, writes: str | None = None, pinned: Pinned | None = None) -> None:
        self.run_dir = run_dir
        self.writes = writes
        self.inputs: dict[str, str] = {}
        self.pinned: dict[str, str] = dict(pinned.digests) if pinned is not None else {}
        self.deadline = None if pinned is None else pinned.deadline

    def root[T: msgspec.Struct](self, name: str, kind: type[T]) -> T:
        """The record `name`, decoded strictly as `kind`, whatever its outcome: the seed, a trace. Its digest is noted,
        or a record of entries' terms' alone, each entry's once the step reads it (`read_entries`)."""
        data = self._bytes(name)
        record = msgspec.json.decode(data, type=kind)
        self._note(entries.digests(name, record.only(())) if isinstance(record, Entried) else {name: digest(data)})
        return record

    def read_entries[E: Entried](self, name: str, record: E, held: Collection[str]) -> E:
        """`record`, the record `name` of entries as `root` read it, with only its entries over the boxes `held`, each
        one's digest noted beside its terms', since the step reads them."""
        read = entries.within(record, held)
        self._note(entries.digests(name, read))
        return read

    def current[T: Step](self, name: str, kind: type[T], *, held: Collection[str] | None = None) -> T:
        """The record `name`, decoded strictly as `kind` once its outcome shows it passed, every digest it carries over
        the boxes `held`, every one when None, is that of the file, or the entry, now under that name, and, read over
        `held`, the records it was made from now hold no entry over them it wasn't made from, as they do once a box
        joins the run after it or a pair of them is measured since (`entries.why_stale`); so no entry upstream over
        other boxes stales it. Its digest and those it carries over `held` are noted, and a record of entries gives
        only its entries over `held`, its terms' digest and theirs noted."""
        data = self._bytes(name)
        outcome = msgspec.json.decode(data, type=Step)
        if outcome.problems:
            self.refuse(f"{name} records a step that did not pass: {'; '.join(outcome.problems)}")
        record = msgspec.json.decode(data, type=kind)
        made, needed = {name: digest(data)}, entries.read_over(outcome.inputs, held)
        if isinstance(record, Entried):
            record = record if held is None else entries.within(record, held)
            made = entries.digests(name, record)
        if why := entries.why_stale(name, needed, self._now(needed), held):
            self.refuse(why)
        self._note({**needed, **made})
        return record

    def earlier[R: Step](self, name: str, terms: R) -> R:
        """What this step keeps of its own record `name` before it measures again: in a record of `terms`, the step's
        terms with no entries, every entry its earlier record holds whose inputs are those now in the run folder, each
        of them noted; no entry when there is no earlier record, it holds a refusal, which has none, or it was made on
        other terms, whose entries measured something else. A failed entry is kept too, for the record's readers, but
        the step counts only a measurement as done, so it measures a failed one again."""
        path = self.run_dir / name
        held = entries.on_terms(path.read_bytes(), terms) if path.is_file() else None
        if not isinstance(held, Entried):
            return terms
        now = self._now(held.inputs)
        stale = [entries.boxes(source) for source, was in held.inputs.items() if now.get(source) != was]
        kept = held.only([key for key in held.entries() if not any(named <= entries.over(key) for named in stale)])
        self._note({key: was for key, was in entries.relevant(held.inputs, kept).items() if now.get(key) == was})
        return structs.replace(kept, inputs={}, problems=[])

    def refuse(self, why: str) -> NoReturn:
        """Record the step's refusal over its own record, when it has one later steps read, and raise it."""
        if self.writes is not None:
            write(self.run_dir, self.writes, Step(inputs=self.inputs, problems=[why]))
        raise StepRefusedError(why)

    def _note(self, digests: Mapping[str, str]) -> None:
        """Note each record's digest, refused when this step noted another for that record: it read one version and a
        record it read since was made from another, so its own record could claim a version it never used; or when
        the command running this step pinned another, since the record changed after that command read it."""
        torn = sorted(name for name, held in digests.items() if self.inputs.get(name, held) != held)
        if torn:
            self.refuse(f"{' and '.join(torn)} changed while this step read its inputs; run it again")
        moved = sorted(name for name, held in digests.items() if self.pinned.get(name, held) != held)
        if moved:
            self.refuse(f"{' and '.join(moved)} changed since the command running this step read it; run it again")
        self.inputs |= digests

    def _bytes(self, name: str) -> bytes:
        path = self.run_dir / name
        if not path.is_file():
            self.refuse(f"no {name}: the step that writes it has not run here")
        return path.read_bytes()

    def _now(self, sources: Iterable[str]) -> dict[str, str]:
        """The digest of each record `sources` names as the run folder holds it now, and of a record of entries' terms
        and each of its entries, by input key; none for a record or an entry it lacks."""
        found: dict[str, str] = {}
        for name in {source.partition(ENTRY_MARK)[0] for source in sources}:
            if (path := self.run_dir / name).is_file():
                found[name] = digest(data := path.read_bytes())
                kind = ENTRIES.get(name)
                if kind is not None and isinstance(record := entries.decoded(data, kind), Entried):
                    found |= entries.digests(name, record)
        return found


def write(run_dir: Path, name: str, record: msgspec.Struct | Sequence[object]) -> Path:
    """Write `record`, or a provider's parsed reply, to `run_dir/name` whole, as JSON, through a temporary file and a
    rename."""
    path = run_dir / name
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_bytes(msgspec.json.format(msgspec.json.encode(record), indent=1) + b"\n")
    temporary.replace(path)
    return path


def read[T: msgspec.Struct](run_dir: Path, name: str, kind: type[T]) -> T:
    """The record in `run_dir/name`, decoded strictly as `kind`."""
    return msgspec.json.decode((run_dir / name).read_bytes(), type=kind)


class LogDamagedError(ValueError):
    """A line of an append-only log, before its last, that is not a whole entry: damage no interrupted append leaves,
    so the log cannot say everything it holds."""

    def __init__(self, name: str, number: int, error: msgspec.DecodeError) -> None:
        super().__init__(f"{name} line {number} is not a whole entry: {error}")


@contextlib.contextmanager
def appending(run_dir: Path, name: str) -> Generator[BinaryIO]:
    """The log `run_dir/name` open for appending under an exclusive lock held until the block ends, so one writer at a
    time repairs and extends it, and a line no writer finished is one whose writer died, never one being written."""
    with (run_dir / name).open("a+b") as log:
        fcntl.flock(log, fcntl.LOCK_EX)
        yield log


def append(run_dir: Path, name: str, entries: Sequence[msgspec.Struct]) -> None:
    """Append `entries` to the log `run_dir/name` under its lock (`appending`), one JSON line each ending with its
    newline, the log and its entry in `run_dir` on the disk itself (`durable.flushed`) before the lock is released,
    so a crash or a power loss after the call keeps every entry. A final line without its newline is an append whose
    writer died before finishing it, which `lines` leaves out; it is cut off first, so this append starts its own."""
    with appending(run_dir, name) as log:
        log.seek(0)
        log.truncate(log.read().rfind(b"\n") + 1)
        log.write(b"".join(msgspec.json.encode(entry) + b"\n" for entry in entries))
        log.flush()
        flushed(run_dir / name, run_dir)


def lines[T: msgspec.Struct](run_dir: Path, name: str, kind: type[T]) -> list[T]:
    """Every whole line of the log `run_dir/name`, each decoded strictly as `kind`; none before its first entry. What
    follows the last newline is an append cut short and never acknowledged, so it is left out; any other line that
    does not decode is damage no interruption leaves, and the log is refused naming it (`LogDamagedError`)."""
    data = (run_dir / name).read_bytes() if (run_dir / name).is_file() else b""
    decoder = msgspec.json.Decoder(kind)
    return [_entry(decoder, name, number, row) for number, row in enumerate(data.split(b"\n")[:-1], start=1)]


def _entry[T](decoder: msgspec.json.Decoder[T], name: str, number: int, row: bytes) -> T:
    try:  # boundary: a log's bytes on the disk; a line msgspec refuses becomes the log's refusal, naming the line
        return decoder.decode(row)
    except msgspec.DecodeError as error:
        raise LogDamagedError(name, number, error) from error
