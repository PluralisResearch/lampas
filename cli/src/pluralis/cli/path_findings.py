"""What the end of a ring run or a session part finds about the ring's paths: each box's egress read again from the
trace placement's host check read at the start (`egress_at_end`), the lines for a box that sent from another address
than the one its hops were traced to, or gave no answer (`egress_lines`), and every finding's line (`findings`). A
box's address is static on a rented box, so a link's path is proven while its box's egress stays the address its hops
were traced from; an address that changes and changes back within one run stays unseen.

`findings` reads the stages' event records inside the archives the launcher brought home, through `tarfile` without
unpacking them, and in the laptop's launcher's folder of copies (`launcher.STAGES`) in place: a refused start check and
a watchdog's move (`transport.path.checked`, `transport.path.left`) are recorded while the ring runs, and their lines
are said once the boxes are released. A stage's record comes home in up to four copies, in its box's archive, in the
tail's as the copy the laptop sent its driver, in a part's archive, and in the launcher's folder as the copy it brought
home with the streamed copy beside it, so each event is kept once by its `node_run_id` and `offset`, and a streamed
copy, a prefix pulled every few seconds that may end inside a line, is read only for a stage run no other copy holds,
as for a box lost before its record came home. One that holds no stage run is read as nothing when a whole copy sits
beside it, since it's a prefix of that copy, and is otherwise that stage run's only copy home, so its damage is named.
A stage run's role is its `engine.process.started`'s `node_id`, or the role the folder holding its record names for the
tail, which runs in the driver's process and records none, and a peer's role is the stage whose `address` holds its
endpoint id, or else the neighbour the ring's order gives the link's direction; so a finding names both boxes of its
hop by role and host, and the two ends of one hop, which may both record one move, give one line. A record is untrusted
bytes from a box, read a line at a time and kept only for the events `findings` reads, within a bound for each record
and for each archive or folder, on its records, its bytes and the events kept from it, each text of an event bounded
too: a line that doesn't decode as an event, which a stop's KILL or a cut stream can leave at a record's end, is
skipped and its record named, a line from before the stage bound its correlation ids holds no finding, and every
address a line says is read as an IP first.
"""

import io
import ipaddress
import re
import shlex
import tarfile
import zlib
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path, PurePosixPath
from typing import IO, Annotated, Final, Literal, Protocol

import msgspec

from pluralis.cli.box import Box
from pluralis.cli.deadline import Deadline
from pluralis.cli.durable import made, replaced
from pluralis.cli.placement import records
from pluralis.cli.placement.messages import Trace
from pluralis.cli.placement.network import SLACK_S, TOOL, ask
from pluralis.cli.placement.seed_records import Candidate
from pluralis.cli.remote import RECORD, STREAMED_FILE
from pluralis.cli.stops import Threads
from pluralis.telemetry.catalog import EVENTS, EventName
from pluralis.telemetry.sink import EVENTS_FILE

EGRESS: Final = "egress.json"
# why: the start checks a stage's sink records as routine, `admitted`, which hold no finding
ROUTINE: Final = EVENTS[EventName.TRANSPORT_PATH_CHECKED].info_reasons
# why: an endpoint id is the hex of its 32-byte public key, the only text of a peer a line names; both ends of a
# link record their peer by the id alone
ENDPOINT_ID: Final = re.compile(r"[0-9a-f]{64}")
# units: bytes. A stage's event record grows with its rounds (a V4 Flash tail's held 1.35 MB over 30 requests); a
# member past this isn't a record a stage wrote, and isn't read
RECORD_BYTES: Final = 256 * 1024 * 1024
# why: a tail's archive holds, for each bench run, its own record and two copies of each other stage's (26 for a
# three-stage ring's five runs, about 109 for V4 Pro's eleven stages), and the records of a long run stay under 4 GiB;
# past either, the rest of an archive isn't read, so a box can't hold the run's end on records no stage wrote
ARCHIVE_RECORDS: Final = 4096
ARCHIVE_BYTES: Final = 4 * 1024 * 1024 * 1024
# why: a stage run records a start check per incarnation of each of its two links and at most one move per link, so
# a V4 Pro tail's archive keeps a few hundred events and stage runs; past this many of both, the rest of an archive
# isn't read, so one 256 MiB record of a million path lines can't make the reader keep gigabytes. Measured with
# tracemalloc, a stage's path event keeps 543 B and one with every text at TEXT_CHARS 1,443 B, so at the bound an
# archive keeps about 36 MB, and at most about 95 MB
KEPT_EVENTS: Final = 65_536
# units: characters. The longest text a kept field holds is a stage's address, its 64-character endpoint id and its
# sockets, at most 134 for an IPv4 and an IPv6 one; a line with a longer one doesn't decode as an event
TEXT_CHARS: Final = 256
MAX_PORT: Final = 0xFFFF


class RingBox(Protocol):
    """A ring box as the launcher holds it (`ring_run.RingBox`): the box and its placement candidate."""

    @property
    def box(self) -> Box: ...

    @property
    def candidate(self) -> Candidate: ...


class Ring(Protocol):
    """The ring's boxes by role in ring order, as the launcher holds them (`ring_run.Placed`)."""

    @property
    def boxes(self) -> Mapping[str, RingBox]: ...


class PlacedRing(Ring, Protocol):
    """The placement a run or session serves on, as the launcher holds it (`ring_run.Placed`): its folder, its boxes
    by role in ring order and the rental's deadline."""

    @property
    def place_dir(self) -> Path: ...

    @property
    def deadline(self) -> Deadline: ...


class Egress(msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True):
    """One box's egress at the end: its placement name, the address its hops were traced to, the address the trace
    saw it send from, None when there is no answer, and why there is none."""

    name: str
    traced: str | None
    seen: str | None
    why: str | None


def egress_at_end(placed: PlacedRing, out: Path) -> frozenset[str]:
    """Every box's egress, read at once by the box's half of placement (`place-probe.py egress`) from the trace URL
    the placement's check recorded, each call within SLACK_S and the rental's deadline: written to `out` as one object
    of each role's `Egress`, and the roles whose egress isn't their traced address. A box that gives no answer is
    written with its reason and is never among them."""
    url = records.read(placed.place_dir, records.CHECK, records.Check).trace_url
    command = f"python3 {TOOL} egress --trace-url {shlex.quote(url)}"
    logs = made(out.parent / "egress-logs")

    def seen(role: str) -> Egress:
        ring_box = placed.boxes[role]
        name, traced = ring_box.candidate.name, ring_box.candidate.public_ip
        bound = placed.deadline.bound(SLACK_S)
        answer = ask(ring_box.box, command, Trace, timeout_s=bound, log=logs / f"{role}.log")
        if isinstance(answer, str):
            return Egress(name=name, traced=traced, seen=None, why=answer)
        return Egress(name=name, traced=traced, seen=answer.ip, why=answer.error)

    roles = list(placed.boxes)
    with Threads(len(roles)) as pool:
        found = dict(zip(roles, pool.map(seen, roles), strict=True))
    replaced(out, msgspec.json.format(msgspec.json.encode(found), indent=1).decode() + "\n")
    return moved(out)


def moved(egress: Path) -> frozenset[str]:
    """The roles `egress` (`egress_at_end`'s record) names as seen sending from another address than their traced
    one; a box that gave no answer is never among them."""
    found = msgspec.json.decode(egress.read_bytes(), type=dict[str, Egress])
    return frozenset(role for role, box in found.items() if box.seen not in {None, box.traced})


def egress_lines(egress: Path, ending: Literal["run", "part"]) -> list[str]:
    """One line for each box in `egress` (`egress_at_end`'s record) whose egress at the end of the run or part wasn't
    its traced address, and one for each that gave no answer, in ring order."""
    found = msgspec.json.decode(egress.read_bytes(), type=dict[str, Egress])
    lines: list[str] = []
    for box in found.values():
        if box.seen is None:
            lines.append(
                f"failed: {box.name}'s egress check at the {ending}'s end got no answer ({box.why}), so its hops are "
                f"proven at the {ending}'s start only; mark them so in the {ending}'s README"
            )
        elif box.seen != box.traced:
            lines.append(
                f"failed: {box.name} sent from {box.seen} when the {ending} ended, not from its traced {box.traced}, "
                f"so the {ending}'s hops through it aren't proven; place and trace the ring again"
            )
    return lines


def _ip(text: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address:
    """The IP `text` names, an IPv6 one with or without its brackets; `ValueError` for anything else, a zone among
    them, since no ring path carries one."""
    ip = ipaddress.ip_address(text.removeprefix("[").removesuffix("]"))
    if isinstance(ip, ipaddress.IPv6Address) and ip.scope_id is not None:
        detail = f"{text} names a zone"
        raise ValueError(detail)
    return ip


@dataclass(frozen=True, slots=True, kw_only=True)
class ReadBound:
    """How much of one archive `findings` reads: up to `records` copies of a stage's record, `archive_bytes` of them
    in all, each of at most `record_bytes`, and up to `kept_events` of what it keeps from them, each event it reads
    and each stage run a line names."""

    records: int = ARCHIVE_RECORDS
    archive_bytes: int = ARCHIVE_BYTES
    record_bytes: int = RECORD_BYTES
    kept_events: int = KEPT_EVENTS


READ_BOUND: Final = ReadBound()
# why: every text `findings` keeps from a line, so a kept event's size has a bound beside the kept events' count
type _Text = Annotated[str, msgspec.Meta(max_length=TEXT_CHARS)]


class _Envelope(msgspec.Struct, frozen=True):
    """The fields of a line of a stage's event record that `findings` keys it by. A line written before the stage
    bound its correlation ids, as a tail's build events are, has its `offset` but no `node_run_id`, and holds no
    finding."""

    event_name: str
    offset: Annotated[int, msgspec.Meta(ge=0)]
    node_run_id: _Text | None = None


class _Started(msgspec.Struct, frozen=True):
    """A stage run's `engine.process.started`: its role and its address, `<endpoint id>@<addresses>` on QUIC."""

    node_id: _Text
    address: _Text


class _Path(msgspec.Struct, frozen=True):
    """One end of a link's path finding: the peer's endpoint id, the IP path seen as `ip:port` and the allowed IPs
    joined by commas, each read as what it names, so no other text reaches a line."""

    direction: Literal["outbound", "inbound"]
    peer: _Text
    remote_address: _Text
    allowed_addresses: _Text

    def __post_init__(self) -> None:
        host, _, port = self.remote_address.rpartition(":")
        for text in (host, *self.allowed_addresses.split(",")):
            _ip(text)
        if not (port.isdigit() and int(port) <= MAX_PORT and ENDPOINT_ID.fullmatch(self.peer)):
            detail = f"{self.remote_address} is no IP path, or {self.peer} names no endpoint id"
            raise ValueError(detail)


class _Checked(_Path, frozen=True):
    """A start check (`transport.path.checked`) and its reason, `admitted` or a refusal's code."""

    reason: _Text


class _Left(_Path, frozen=True):
    """A watchdog's move (`transport.path.left`)."""


type _Payload = _Started | _Checked | _Left | None
_PAYLOADS: Final[dict[str, type[_Started | _Checked | _Left]]] = {
    EventName.ENGINE_PROCESS_STARTED: _Started,
    EventName.TRANSPORT_PATH_CHECKED: _Checked,
    EventName.TRANSPORT_PATH_LEFT: _Left,
}
# why: the order of a hop's lines, the dialler's refusal, the acceptor's, then a move
KINDS: Final = ("outbound", "inbound", "left")


@dataclass(frozen=True, slots=True, kw_only=True)
class _Copy:
    """One copy of a stage's event record: its member in its archive and the folders above it, whether it's a streamed
    copy, the events `findings` reads by stage run and offset, every stage run it names and the last, the number of its
    whole lines that don't decode, and whether it ends inside a line."""

    member: str
    folders: tuple[str, ...]
    streamed: bool
    events: list[tuple[str, int, _Started | _Checked | _Left]]
    runs: frozenset[str]
    last: str | None
    bad: int
    cut: bool

    def role(self, placed: Ring) -> str | None:
        """The ring role the nearest folder above the record names: a box's `<role>/<arm>`, the driver's
        `<role>/record` and the folder of a streamed copy or of the tail's own record."""
        return next((folder for folder in reversed(self.folders) if folder in placed.boxes), None)


def _event(line: bytes) -> tuple[_Envelope, _Payload] | None:
    """The line as an event, its payload read when `findings` uses it, or None when it doesn't decode as one."""
    try:  # boundary: a stage's record copied from a rented box; a line that isn't an event is counted and skipped
        envelope = msgspec.json.decode(line, type=_Envelope)
        kind = _PAYLOADS.get(envelope.event_name)
        return envelope, None if kind is None else msgspec.json.decode(line, type=kind)
    # why: msgspec reports bytes inside a string that aren't UTF-8 as a UnicodeDecodeError, and a value nested past
    # the interpreter's depth as a RecursionError, beside its DecodeError
    except (msgspec.DecodeError, UnicodeDecodeError, RecursionError):
        return None


def _lines(stream: IO[bytes], size: int) -> Iterator[bytes]:
    """The lines of `stream`, none past its first `size` bytes, so a record read here takes no more than its size."""
    left = size
    while left > 0 and (line := stream.readline(left)):
        left -= len(line)
        yield line


def _members(path: Path) -> Iterator[tuple[PurePosixPath, int, Callable[[], IO[bytes]]]]:
    """Each copy of a stage's record at `path`, an archive or the launcher's folder of copies (`launcher.STAGES`):
    its name, the folder's own name first for a folder's, its size and how to open it; a folder's copies are its
    regular files at `<ask>/<role>/` as the launcher writes them, a link among them left out."""
    if path.is_dir():
        found = (*path.glob(f"*/*/{STREAMED_FILE}"), *path.glob(f"*/*/{RECORD}/{EVENTS_FILE}"))
        inside = path.resolve()
        for copy in sorted(found):
            if not copy.is_symlink() and copy.is_file() and copy.resolve().is_relative_to(inside):
                name = PurePosixPath(copy.relative_to(path.parent).as_posix())
                yield name, copy.stat().st_size, partial(copy.open, "rb")
        return
    # why: the teardown packs with gzip (`ring_setup.PACK_SCRIPT`), so any other compression is refused as a TarError
    # rather than read by a decoder whose errors no handler here names
    with tarfile.open(path, "r:gz") as archive:
        for member in archive:
            if member.isfile() and PurePosixPath(member.name).name in {EVENTS_FILE, STREAMED_FILE}:
                yield PurePosixPath(member.name), member.size, partial(_member, archive, member)


def _member(archive: tarfile.TarFile, member: tarfile.TarInfo) -> IO[bytes]:
    """The bytes of `member`, a regular file of `archive`, which tarfile opens for any regular file."""
    return archive.extractfile(member) or io.BytesIO()


def _copy(lines: Iterator[bytes], path: PurePosixPath, shown: str, room: int) -> tuple[_Copy, bool]:
    """The record `path`, its `lines` read one at a time and kept only for the events `findings` reads and the stage
    runs its lines name, up to `room` of them in all, shown in lines as `shown`; and whether it stopped at a line that
    would keep more, leaving the rest of the record unread."""
    events: list[tuple[str, int, _Started | _Checked | _Left]] = []
    runs: dict[str, None] = {}
    bad, cut, full = 0, False, False
    for line in lines:
        if not line.endswith(b"\n"):
            cut = True
        elif (event := _event(line)) is None:
            bad += 1
        elif (run := event[0].node_run_id) is not None:
            if len(events) + len(runs) + (run not in runs) + (event[1] is not None) > room:
                full = True
                break
            runs[run] = None
            if event[1] is not None:
                events.append((run, event[0].offset, event[1]))
    last = next(reversed(runs), None)
    copy = _Copy(
        member=shown,
        folders=path.parent.parts,
        streamed=path.name == STREAMED_FILE,
        events=events,
        runs=frozenset(runs),
        last=last,
        bad=bad,
        cut=cut,
    )
    return copy, full


def _copies(path: Path, bound: ReadBound) -> tuple[list[_Copy], list[str]]:
    """Every copy of a stage's event record in the archive or the launcher's folder at `path`, within `bound`, and a
    line for the archive or folder, a record in it past its bytes or the rest of it, that isn't read."""
    copies: list[_Copy] = []
    unread: list[str] = []
    taken = kept = 0
    past = f"past {bound.records} records, {bound.archive_bytes} B or {bound.kept_events} kept events"
    rest = _unread_line(f"the rest of {path}", f"{past}, more than a ring's stages write")
    try:  # boundary: an archive copied from a rented box, proven against that box's own manifest, or a copy here
        for name, size, opened in _members(path):
            shown = str(name) if str(name).isprintable() else ascii(str(name))
            if size > bound.record_bytes:
                unread.append(_unread_line(f"{path}'s {shown}", f"{size} B, past what a stage writes"))
                continue
            if len(copies) == bound.records or taken + size > bound.archive_bytes:
                unread.append(rest)
                break
            taken += size
            with opened() as stream:
                copy, full = _copy(_lines(stream, size), name, shown, bound.kept_events - kept)
            copies.append(copy)
            kept += len(copy.events) + len(copy.runs)
            if full:
                unread.append(rest)
                break
    # why: tarfile raises a ValueError for a header's number that isn't one, as a PAX sparse size can be
    except (OSError, EOFError, ValueError, tarfile.TarError, zlib.error) as error:
        unread.append(_unread_line(str(path), f"{type(error).__name__}: {error}"))
    return copies, unread


def findings(
    archives: Sequence[Path],
    placed: Ring,
    egress: Path,
    *,
    ending: Literal["run", "part"],
    bound: ReadBound = READ_BOUND,
) -> list[str]:
    """The lines of a run's or a part's end, `ending`, from the stages' event records in `archives`, each an archive or
    the launcher's folder of copies, read within `bound`, and from `egress`, the run's or part's `egress.json`
    (`egress_at_end`), which a run that stopped before its driver doesn't have: one for each start check a stage
    refused and one for each hop a watchdog closed, by hop in ring order of the dialling box, then one for each record
    cut inside a line or holding lines that don't decode, one for each archive, folder or record that isn't read, and
    one for each box `egress_lines` names. An archive or folder that isn't there gives none, since its box's records
    stayed and the teardown said so, and a finding of a stage run that isn't one of the ring's roles, such as a
    warm-up's, is no hop of the ring. It raises on nothing it reads."""
    read = [_copies(path, bound) for path in archives if path.exists()]
    copies, unread = [copy for got, _ in read for copy in got], [line for _, lines in read for line in lines]
    # why: the stage runs a whole copy holds, which a streamed copy of them only repeats
    held = {run for copy in copies if not copy.streamed for run in copy.runs}
    # why: the folders holding a whole copy of a stage's record, beside which a streamed copy is its prefix
    beside = {copy.folders[:-1] for copy in copies if not copy.streamed and copy.folders[-1:] == (RECORD,)}
    events: dict[tuple[str, int], _Started | _Checked | _Left] = {}
    roles: dict[str, str] = {}
    used: list[_Copy] = []
    for copy in sorted(copies, key=lambda copy: copy.streamed):
        fresh = copy.runs - held if copy.streamed else copy.runs
        if not copy.streamed or fresh or not (copy.runs or copy.folders in beside):
            used.append(copy)
        events |= {(run, offset): payload for run, offset, payload in copy.events if run in fresh}
        roles |= {run: role for run in fresh if run not in roles and (role := copy.role(placed)) is not None}
    started = {run: payload for (run, _), payload in events.items() if isinstance(payload, _Started)}
    roles |= {run: event.node_id for run, event in started.items() if event.node_id in placed.boxes}
    # why: a stage's own endpoint id is in its `engine.process.started`; the tail, which runs in the driver's process,
    # records none, so a peer no stage names is the neighbour the ring's order gives its link's direction
    by_id = {event.address.partition("@")[0]: roles[run] for run, event in started.items() if run in roles}
    order = list(placed.boxes)
    found = [
        (run, payload)
        for (run, _), payload in sorted(events.items())
        if isinstance(payload, _Left | _Checked)
        and run in roles
        and not (isinstance(payload, _Checked) and payload.reason in ROUTINE)
    ]
    hops: dict[tuple[int, int, str, str], str] = {}
    for run, path in sorted(found, key=lambda event: event[1].direction != "outbound"):
        own = roles[run]
        peer = by_id.get(path.peer) or _neighbour(order, own, path.direction)
        dialler, acceptor = (own, peer) if path.direction == "outbound" else (peer, own)
        kind = path.direction if isinstance(path, _Checked) else "left"
        names = _named(placed, dialler), _named(placed, acceptor)
        hops.setdefault((order.index(dialler), KINDS.index(kind), dialler, acceptor), _hop_line(kind, *names, path))
    damaged: dict[str, str] = {}
    for copy in (copy for copy in used if copy.bad or copy.cut):
        role = (roles.get(copy.last) if copy.last else None) or copy.role(placed)
        damaged.setdefault(copy.last or copy.member, _cut_line(_named(placed, role) if role else "a stage", copy))
    ended = egress_lines(egress, ending) if egress.is_file() else []
    return [*(hops[key] for key in sorted(hops)), *damaged.values(), *unread, *ended]


def _neighbour(order: list[str], role: str, direction: str) -> str:
    """The role a link of `role` reaches in ring order: its successor for a link it dials, its predecessor for one
    it accepts."""
    at = order.index(role)
    return order[(at + 1) % len(order)] if direction == "outbound" else order[at - 1]


def _unread_line(what: str, why: str) -> str:
    """The line for an archive, or a record in one, that can't be read here."""
    return f"failed: {what} can't be read here ({why}), so the path findings it holds aren't shown; open it by hand"


def _named(placed: Ring, role: str) -> str:
    """A box by its role, placement name and host."""
    ring_box = placed.boxes[role]
    return f"the {role} ({ring_box.candidate.name} at {ring_box.box.host})"


def _hop_line(kind: str, dialler: str, acceptor: str, path: _Path) -> str:
    """The line of a refused start check at the dialler (`outbound`) or the acceptor (`inbound`), the acceptor's for
    an address that isn't public naming the acceptor's provider, or of a watchdog's move (`left`)."""
    seen, ips = path.remote_address, path.allowed_addresses.replace(",", ", ")
    if kind == "outbound":
        return (
            f"refused: the link from {dialler} to {acceptor} started on {seen}, which the manifest doesn't name for "
            f"{acceptor} ({ips}); check that the two machines share no private network or VPN, then place the ring "
            "again"
        )
    if kind == "inbound" and _ip(seen.rpartition(":")[0]).is_global:
        return (
            f"refused: the link from {dialler} to {acceptor} came from {seen}, but the manifest names {ips} for "
            f"{dialler}; give {dialler} one public address for traffic in and out, then place the ring again"
        )
    if kind == "inbound":
        return (
            f"refused: {acceptor} sees the link from {dialler} as coming from {seen}, a private address, so the "
            f"provider of {acceptor} rewrites the source of incoming packets; place the ring without {acceptor}"
        )
    return (
        f"failed: the link from {dialler} to {acceptor} moved to {seen}, outside its traced addresses {ips}; check "
        "that the two machines share no private network or VPN, then start the ring again"
    )


def _cut_line(who: str, copy: _Copy) -> str:
    """The line of a record that ends inside a line, or that holds whole lines that don't decode as events."""
    what = "ends inside a line" if not copy.bad else f"holds {copy.bad + copy.cut} lines that don't decode as events"
    return (
        f"failed: the event record of {who} ({copy.member}) {what}, so its path findings may be incomplete; its "
        "whole lines were read"
    )
