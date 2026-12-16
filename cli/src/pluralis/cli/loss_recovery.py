"""Which hops of a ring fell into TCP loss recovery by the end of a part that ended short, read from the box samples
(`stage_records.SAMPLES_FILE`) its records bring home, and the site those hops lead into: the reason a user reads, and
the site's machines refused in the user's placement history (`history.Refused`), so the next search passes over them.

A vast site's shared ingress can start losing packets mid-run, at any load and after passing every measurement
placement takes, and keep losing them for minutes. Every hop into the site falls into loss recovery at once, its
window cut from hundreds of segments to a few, a frame crawls through each such hop in turn, and the coordinator's
result deadline ends the part, which on the laptop only ends short.

A second is in loss recovery for a hop when one of its sender's connections to the receiver's ring address resent a
segment in it, its `retrans_total` above the sample before's, while its window stood under INITIAL_WINDOW: an idle
connection restarts at its initial window and never under it, so only repeated loss, or a retransmission timeout,
which sets the window to one segment, holds a window under it. A hop is in loss recovery at the part's end when at
least LOSS_SECONDS of the last WINDOW_S seconds that sampled a ring connection were. A hop's loss may be its sender's
link, its receiver's or the path between, so the loss is placed on a receiving site only when the site's hops in loss
recovery come from senders on WITNESSES other sites or more, as `localized` places a box's fault only by the clean
links of other boxes. When one site is placed, the ring's machines on it are refused for `history.REFUSED_FOR`; when
none is, or more than one, the reason says what the samples show and nothing is refused. The user is told of the
network only when a hop is in loss recovery, since the rule counts no resend at a full window and no hop under
LOSS_SECONDS, so a part with none may still have lost packets; when no sample is read, the part's record and the run's
log say why.
"""

import gzip
import tarfile
import zlib
from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path, PurePosixPath
from typing import IO, Final

import msgspec

from pluralis.cli.console import counted
from pluralis.cli.names import state_dir
from pluralis.cli.part_resume import ARCHIVE_MEMBERS, Capped
from pluralis.cli.placement import history, sites
from pluralis.cli.placement.localized import WITNESSES
from pluralis.cli.placement.seed_records import Candidate
from pluralis.cli.record import said
from pluralis.cli.rental import PreconditionError
from pluralis.cli.ring_part import PART_COPY_BYTES, RECORDS
from pluralis.cli.ring_setup import ARCHIVE
from pluralis.cli.run_said import joined, place_of
from pluralis.cli.stage_records import SAMPLES_FILE

# units: segments. Linux's initial window (TCP_INIT_CWND, RFC 6928), the least an idle connection restarts at under
# tcp_slow_start_after_idle, which every ring box's sampler reads as set
INITIAL_WINDOW: Final = 10
# units: s. A frame the coordinator gave up on waited out its result deadline, at least 30 s, and in both parts a
# site's ingress stalled, the hops that held it had been losing packets for 50 to 90 s by the end
WINDOW_S: Final = 60
# why: over five parts of two V4 Pro rings and MiMo's, about 3 h of samples, a healthy hop resent at a window under
# the initial one in at most 5 s of any minute, and the hops that carried frames into a stalled site did in 16 to 46
LOSS_SECONDS: Final = 10
# units: s. Inside each of those stalls the site's hops paused their loss for at most 10 s, and before each they had
# been clean for over 160 s, so a longer pause ends the stretch that says when the loss began
PAUSE_S: Final = 30
# why: the file each arm of a part writes beside its stages' records, naming each stage's ring address
MANIFEST: Final = "manifest.json"

type Hop = tuple[str, str]
# why: each hop's seconds in loss recovery, and the last second any box sampled a connection to the ring
type Losses = tuple[dict[Hop, set[int]], int]


class _Address(msgspec.Struct, frozen=True):
    """A stage's ring address in a manifest."""

    host: str
    port: int


class _Stage(msgspec.Struct, frozen=True):
    """A stage in a manifest: its role and its ring address."""

    node_id: str
    address: _Address


class _Manifest(msgspec.Struct, frozen=True):
    """The stages an arm of a part ran."""

    stages: list[_Stage]


class _Connection(msgspec.Struct, frozen=True):
    """A TCP connection as a sample lists it: its two addresses, its window in segments and the segments it resent in
    all, which ss leaves out while there are none."""

    local: str
    peer: str
    cwnd: int | None = None
    retrans_total: int | None = None


class _Line(msgspec.Struct, frozen=True):
    """A line of a box's samples: its instant and its connections, None on a line that lists none."""

    ts: datetime
    connections: list[_Connection] | None = None


@dataclass(frozen=True, slots=True)
class Found:
    """What a part that ended short says of its ring's network: `said`, the reason a user reads after its `ended
    short`, in a general user's words, none when no hop is in loss recovery, and `detail`, the reason its record keeps
    and its log notes, with the vast host, the addresses and each hop's seconds in loss recovery, or why no sample was
    read."""

    said: tuple[str, ...] = ()
    detail: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True, kw_only=True)
class _Stall:
    """The loss a part's samples show at its end: each hop in loss recovery by role in ring order with its seconds of
    the last WINDOW_S, the hops `named` among them, those into the placed site or every one when none is placed,
    when their loss began, whether a site is `placed`, and its ring machines refused."""

    seconds: dict[Hop, int]
    named: list[Hop]
    began: int
    placed: bool
    machines: list[int]


def ended_short(
    folder: Path, boxes: Mapping[str, Candidate], room_bytes: int, note: Callable[[str, str], None]
) -> Found:
    """What a part that ran to its end and ended short, `folder` its folder and `boxes` its ring's by role in ring
    order, says of its ring's network (`Found`), its records read within `room_bytes`, the most they may hold
    (`part_bytes.Bounds`), and its detail also noted in the log, which says why when no box sample of a ring connection
    reads within that. The placed site's machines are refused in the user's placement history as of the last second
    sampled."""
    archive = folder / RECORDS / ARCHIVE
    read = _read(archive, boxes, room_bytes) if archive.is_file() else "the part's end pull didn't bring it home"
    if isinstance(read, str):
        found = Found(detail=(f"no box samples read from {archive}: {read}",))
    else:
        found = _found(*read, boxes)
    note("part", found.detail[0])
    return found


def _found(losses: dict[Hop, set[int]], last: int, boxes: Mapping[str, Candidate]) -> Found:
    """What each hop's seconds in loss recovery, `losses`, sampled up to the second `last`, say of the ring of `boxes`:
    the hops in loss recovery, the site they're placed on, whose ring machines are refused in the user's placement
    history as of `last`, and when their loss began."""
    order = list(boxes)
    counts = {hop: sum(last - WINDOW_S < second <= last for second in lost) for hop, lost in losses.items()}
    hops = [hop for hop in sorted(counts, key=lambda hop: order.index(hop[0])) if counts[hop] >= LOSS_SECONDS]
    site = _placed(hops, boxes)
    named = [hop for hop in hops if site in {None, sites.site_of(boxes[hop[1]])}]
    on_site = {box.machine_id for box in boxes.values() if site is not None and sites.site_of(box) == site}
    machines = sorted(machine for machine in on_site if machine is not None)
    if machines:
        refused = [history.Refused(machine=machine, utc=_utc(last), step="ingress_loss") for machine in machines]
        history.append(state_dir(), history.History(version=1, hosts={}, sites={}, pairs=[], refused=refused))
    began = _began(second for hop in named for second in losses[hop])
    if began is None:
        # why: the rule counts no resend at a full window and no hop under LOSS_SECONDS, so the line can't call the
        # network lossless and says nothing of it
        return Found(detail=(f"no hop in TCP loss recovery in the last {WINDOW_S} s",))
    seconds = {hop: counts[hop] for hop in hops}
    stall = _Stall(seconds=seconds, named=named, began=began, placed=site is not None, machines=machines)
    return Found((_said(stall, boxes),), (_detail(stall, boxes),))


def _said(stall: _Stall, boxes: Mapping[str, Candidate]) -> str:
    """The reason a user reads: when the network into the machines the stall's named hops lead into began dropping
    packets, the country of those machines, at one vast host when the loss is placed on its site, and the machines the
    next search skips, by count; never a host id, an address or a role."""
    receivers = [boxes[receiver] for _, receiver in stall.named]
    # why: one vast machine may hold several of the ring's boxes at places apart, and the search skips machines
    received = {box.name if box.machine_id is None else box.machine_id for box in receivers}
    places = joined(sorted({place_of(box, {}) for box in receivers}))
    where = f"at one vast host in {places}" if stall.placed else f"in {places}"
    into = f"{len(received)} of the ring's machines, {where}"
    lost = f"from {_utc(stall.began):%H:%M:%S} UTC the network into {into}, kept dropping packets"
    if not stall.machines:
        return f"{lost}{'' if stall.placed else '; that points to no one host'}, so no machine is skipped"
    count = len(stall.machines)
    those = f"those {count} machines" if count > 1 else "that machine"
    skipped = those if received == set(stall.machines) else f"that host's {counted(count, 'machine')}"
    return f"{lost}; the next search skips {skipped} for {history.REFUSED_FOR // timedelta(hours=1)} h"


def _detail(stall: _Stall, boxes: Mapping[str, Candidate]) -> str:
    """The reason the part's record keeps and its log notes: when the loss began, the addresses the named hops lead
    into, with their vast host when the loss is placed on its site, each hop in loss recovery by role with its seconds
    of the last WINDOW_S, and the machines refused by id."""
    receivers = [boxes[receiver] for _, receiver in stall.named]
    listed = joined(sorted({sites.address_of(box) or box.name for box in receivers}))
    into = f"vast host {receivers[0].host_id} at {listed}" if stall.placed else listed
    hops = ", ".join(f"{sender}->{receiver} {seconds} s" for (sender, receiver), seconds in stall.seconds.items())
    if stall.machines:
        refused = f"machines {joined([str(machine) for machine in stall.machines])} refused"
    else:
        refused = "nothing refused" if stall.placed else "no one site placed, nothing refused"
    began = f"{_utc(stall.began):%H:%M:%S} UTC"
    return f"TCP loss recovery into {into} from {began}, seconds of the last {WINDOW_S} s: {hops}; {refused}"


def _utc(second: int) -> datetime:
    """The UTC instant of a second since the epoch."""
    return datetime.fromtimestamp(second, UTC)


def _placed(hops: Iterable[Hop], boxes: Mapping[str, Candidate]) -> str | None:
    """The one site the loss of `hops` is placed on, whose hops among them come from senders on WITNESSES other sites
    or more; None when no site's do, or more than one site's."""
    senders: defaultdict[str, set[str]] = defaultdict(set)
    for sender, receiver in hops:
        senders[sites.site_of(boxes[receiver])].add(sites.site_of(boxes[sender]))
    placed = [site for site, sent in senders.items() if len(sent - {site}) >= WITNESSES]
    return placed[0] if len(placed) == 1 else None


def _began(seconds: Iterable[int]) -> int | None:
    """The first of `seconds` in the stretch that reaches their last with no pause over PAUSE_S; None for none."""
    stretch: list[int] = []
    for second in sorted(set(seconds), reverse=True):
        if stretch and stretch[-1] - second > PAUSE_S:
            break
        stretch.append(second)
    return stretch[-1] if stretch else None


def _read(archive: Path, boxes: Mapping[str, Candidate], room_bytes: int) -> Losses | str:
    """Each hop's seconds in loss recovery in the box samples of the gzip tar `archive`, by the ring roles of `boxes`,
    and the last second a box sampled a connection to the ring, read in one pass within `room_bytes` and
    ARCHIVE_MEMBERS, each file within PART_COPY_BYTES, a box's samples matched to the manifest of its arm; why none
    was read when the archive holds no connection to the ring or can't be read whole."""
    addresses: dict[PurePosixPath, dict[str, str]] = {}
    seen: dict[tuple[PurePosixPath, str], tuple[dict[str, set[int]], dict[str, int]]] = {}
    refusal = f"it unpacks to more than {room_bytes} B, the most the part's records may hold"
    try:  # boundary: an archive a rented box wrote, read within the bounds a part's records are unpacked by
        with (
            gzip.open(archive, "rb") as raw,
            tarfile.open(fileobj=Capped(raw, room_bytes, refusal), mode="r|") as packed,
        ):
            for index, member in enumerate(packed):
                arm, role = _arm(PurePosixPath(member.name), boxes)
                kind = PurePosixPath(member.name).name
                if index == ARCHIVE_MEMBERS:
                    return f"it holds more than {ARCHIVE_MEMBERS} members, the most a record reads"
                if kind not in {MANIFEST, SAMPLES_FILE} or not member.isfile() or member.size > PART_COPY_BYTES:
                    continue
                stream = packed.extractfile(member)
                if stream is not None and kind == MANIFEST:
                    addresses[arm] = _addresses(stream.read(), boxes)
                elif stream is not None and role is not None:
                    seen[arm, role] = _seen(_lines(stream))
    except (PreconditionError, OSError, EOFError, tarfile.TarError, zlib.error) as error:
        return said(error)
    losses: defaultdict[Hop, set[int]] = defaultdict(set)
    lasts: list[int] = []
    for (arm, sender), (lost, last) in seen.items():
        for peer, receiver in addresses.get(arm, {}).items():
            if peer in last:
                losses[sender, receiver] |= lost.get(peer, set())
                lasts.append(last[peer])
    return (dict(losses), max(lasts)) if lasts else "it holds no sample of a connection between the ring's stages"


def _arm(path: PurePosixPath, boxes: Mapping[str, Candidate]) -> tuple[PurePosixPath, str | None]:
    """The folder of the arm the archive's member at `path` is in, which holds its stages' record folders, and the
    ring role whose folder nearest the member holds it; for a member in no role's folder, its own folder and None."""
    for at in range(len(path.parts) - 2, -1, -1):
        if path.parts[at] in boxes:
            return PurePosixPath(*path.parts[:at]), path.parts[at]
    return path.parent, None


def _addresses(data: bytes, boxes: Mapping[str, Candidate]) -> dict[str, str]:
    """Each ring role of `boxes` the manifest `data` names, by its ring address as a sample names its peer, an IPv6
    host in brackets; none for a manifest that doesn't decode."""
    manifest = _decoded(data, _Manifest)
    return {
        (f"[{host}]" if ":" in (host := stage.address.host) else host) + f":{stage.address.port}": stage.node_id
        for stage in (manifest.stages if manifest is not None else [])
        if stage.node_id in boxes
    }


def _lines(stream: IO[bytes]) -> Iterator[_Line]:
    """Each line of a box's samples in `stream` that decodes as one, no more than PART_COPY_BYTES of it read."""
    left = PART_COPY_BYTES
    while left > 0 and (line := stream.readline(left)):
        left -= len(line)
        if (decoded := _decoded(line, _Line)) is not None:
            yield decoded


def _decoded[T](data: bytes, kind: type[T]) -> T | None:
    """`data` as JSON of `kind`; None when it doesn't decode as one, as the last line a stop's KILL cuts doesn't."""
    try:  # boundary: a file a rented box wrote; what doesn't decode holds nothing this reads
        return msgspec.json.decode(data, type=kind)
    except (msgspec.DecodeError, UnicodeDecodeError, RecursionError):
        return None


def _seen(lines: Iterable[_Line]) -> tuple[dict[str, set[int]], dict[str, int]]:
    """By each peer address the connections of `lines` reach: the seconds in which one of them resent a segment with
    its window under INITIAL_WINDOW, and the last second one was sampled. ss leaves a total of none out."""
    lost: defaultdict[str, set[int]] = defaultdict(set)
    last: dict[str, int] = {}
    totals: dict[tuple[str, str], int] = {}
    for line in lines:
        second = int(line.ts.timestamp())
        for connection in line.connections or []:
            key, total = (connection.local, connection.peer), connection.retrans_total or 0
            before, totals[key] = totals.get(key), total
            if before is not None and total > before and (connection.cwnd or INITIAL_WINDOW) < INITIAL_WINDOW:
                lost[connection.peer].add(second)
            last[connection.peer] = second
    return dict(lost), last
