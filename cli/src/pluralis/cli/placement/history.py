"""The placement history: what earlier placements measured of each host, site and pair, read before anything rents so
a search can rank what to scout and predict a pair's round trip.

The starter history ships beside this module (STARTER_FILE), built from the placements we ran. Each of a user's own
placements adds one line to USER_FILE in the command's state folder as it ends, in the same schema (`history_line`,
`append`), and `read` puts the lines over the starter: counts add, lists extend, and a host's last outcome is the
newest. A site is keyed by its vast host id and the AS number that announces its address, or by its GCP region
(`site_key`), so no key holds an address, a /24 or an instance id, and the schema refuses any other key. A key is
coarser than a placement's site, so the history ranks and predicts and proves no hop.

A qualify or a gate that refuses a ring by hops that localize a fault to a vast box adds a line of its own, the box's
machine refused at the measurement's instant (`localized.remember`), and so does a part that ended short with its hops
into one site in TCP loss recovery, for each of the ring's machines on that site (`loss_recovery.ended_short`). A
placement's own line adds each machine it refused for a cause that is the machine's own (`history_line`): a box that
never answered ssh, or whose check found its traffic leaving from another address or country than its listing's, or a
tunnel interface. Every search passes over a machine refused within REFUSED_FOR (`refused_machines`), since the fault
stays with the machine, or with its site's shared ingress, whatever box is rented on it, once SILENT_TRIES placements
found its box silent where one is, since a box that never answers only suspects its machine; and over every dark host
(`dark_hosts`), one whose traceroutes drew no answer past its gateway and that no trace has proved a hop of, since the
trace refuses every hop it's on, so no ring can seat it.

The predictor (`rtt_ms`) takes the pair's own median, else a line through distance fitted on the measured pairs,
raised to the median of the pairs between the same two networks where that is higher. Only a pair's own two sites show
it runs under the line: the other pairs between its two networks stand on other hosts, at other places, so their median
shows how the two networks route, not how close these two sites sit, and the plan's ring, which seats the lowest hops
it is given, would seat each such median that errs low. Scored out of sample, the pair's own median errs by a median of
0.14 ms and the line by 5.6 ms. The plan's modelled ring prices every hop with it (`modelled_ring.ring`).

An offer vast refused at create with no box made, as no longer listed, joins the history at once with the start of the
listing it was taken from (`Gone`, `remember_gone`): vast's search goes on listing an offer it no longer rents,
from the same start, for minutes after the offer is taken, and refuses each create of it, so every search passes over
it while vast lists it from that start, within REFUSED_FOR (`gone_offers`), and takes it again once vast lists it anew.
"""

import functools
import itertools
import statistics
from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Annotated, Final, Literal

import msgspec

from pluralis.cli.gcp import GCP
from pluralis.cli.placement import places, records
from pluralis.cli.placement.places import Place
from pluralis.cli.provider import VAST

STARTER_FILE: Final = Path(__file__).with_name("history.json")
USER_FILE: Final = "placement-history.jsonl"
# units: ms, and ms a great-circle km between two places' cities: the line fitted on the measured site pairs
LINE_MS: Final = 9.5
LINE_MS_PER_KM: Final = 0.0219
# why: the share of boxes that never answered ssh, by their host's last rental: a host whose last box never answered
# failed again 2 times in 3, one whose last box answered never failed in 18 (held at 0.05), and a host's first box
# failed 0.17 of the time
SILENT_AFTER: Final = {"failed": 0.67, "answered": 0.05}
SILENT_NEW: Final = 0.17
# why: the longest the laps saw one machine's fault last, from the rental whose laps first timed it slow to a later
# rental of the same machine whose laps timed it slow again, was 3 h 14 min, and a site whose ingress lost packets to
# the end of one part carried another ring's hops clean under 7 h later; a day passes over a fault that long several
# times over and lets a mended machine back the next day; a check's refusal of a machine's own setup or silence takes
# the same day
REFUSED_FOR: Final = timedelta(hours=24)
# why: a box that never answered ssh only suspects its machine, as a call that got no answer does (`faults.pins`),
# since this computer's link may have dropped through the wait; another placement's box on the machine that never
# answers either is the second try that refuses it, as a second try that fails refuses a suspect (`faults.settle`), so
# a machine whose box never answers is refused for a day only after a second silent placement
SILENT_TRIES: Final = 2

# why: a key names a vast host or a GCP region, and a site key adds the host's network, so none can hold an address
type HostKey = Annotated[str, msgspec.Meta(pattern=r"\A(vast:[0-9]+|gcp:[a-z]+-[a-z]+[0-9]+)\Z")]
type SiteKey = Annotated[str, msgspec.Meta(pattern=r"\A(vast:[0-9]+/AS[0-9]+|gcp:[a-z]+-[a-z]+[0-9]+)\Z")]
type Day = Annotated[str, msgspec.Meta(pattern=r"\A[0-9]{4}-[0-9]{2}-[0-9]{2}\Z")]
# why: a site's ISO 3166-1 country and its Cloudflare site's IATA code, empty when its check read none, which a line's
# writer matches too, so a box's odd reply drops that fact alone and never the line (`history_line`)
COUNTRY: Final = r"\A[A-Z]{2}\Z"
COLO: Final = r"\A([A-Z]{3})?\Z"
type Count = Annotated[int, msgspec.Meta(ge=0)]
type Rung = Literal["pair", "networks", "line"]


class HostOutcome(msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True):
    """One host's rentals: the boxes rented, those that never answered ssh, failed their host check or answered no
    traceroute past their gateway, and whether its last box answered, on the day it was rented."""

    rented: Count
    silent: Count
    check_failed: Count
    trace_silent: Count
    last: Literal["answered", "failed"]
    last_day: Day


class SiteFacts(msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True):
    """One site's ISO 3166-1 country and the IATA code of the Cloudflare site its host check reached, empty if none."""

    country: Annotated[str, msgspec.Meta(pattern=COUNTRY)]
    colo: Annotated[str, msgspec.Meta(pattern=COLO)]


class PairOrderError(ValueError):
    """A pair whose two site keys aren't in order, which would split one pair's runs between two entries."""

    def __init__(self, a: str, b: str) -> None:
        super().__init__(f"a pair's sites are two keys in order, not {a} and {b}")


class Pair(msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True):
    """Two sites, their keys sorted, and what each probe run measured between them: its round trip in ms, the mean of
    its two directions' median connects; the connects resent after 1 s and all connects; each burst's median rate in
    Mbit/s and p95 frame delivery in ms, each way; the hops traces proved and refused; and the days it was measured."""

    a: SiteKey
    b: SiteKey
    rtt_ms: Annotated[list[float], msgspec.Meta(min_length=1)]
    resent_syns: Count
    connects: Count
    burst_a_to_b: list[tuple[int, float]]
    burst_b_to_a: list[tuple[int, float]]
    traces_proven: Count
    traces_refused: Count
    days: list[Day]

    def __post_init__(self) -> None:
        if self.a >= self.b:
            raise PairOrderError(self.a, self.b)


class Refused(msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True):
    """A vast machine the hops by which a measurement refused a seated ring localized a fault to
    (`localized.remember`), one on the site whose ingress held a part that ended short
    (`loss_recovery.ended_short`), or one a placement refused for a cause of its own (`history_line`): its id, the UTC
    instant of the measurement or of the placement's seed, and what refused it: a qualify, a gate, the part's hops into
    the site in loss recovery (`ingress_loss`), its box never answering ssh (`no_answer`), or its check finding its
    traffic leaving from another address or country than its listing's (`egress`) or a tunnel interface (`tunnel`)."""

    machine: Count
    utc: Annotated[datetime, msgspec.Meta(tz=True)]
    step: Literal["qualify", "gate", "ingress_loss", "no_answer", "egress", "tunnel"]


class Gone(msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True):
    """A vast offer refused at create with no box made, as no longer listed: its id, the start of the listing it was
    taken from in UTC epoch seconds (`rental.Offer.listed_utc`), None when the listing gave none, and the UTC instant
    vast refused it."""

    offer: Count
    listed_utc: Annotated[float, msgspec.Meta(ge=0)] | None
    utc: Annotated[datetime, msgspec.Meta(tz=True)]


class History(msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True, dict=True):
    """The hosts, sites and pairs earlier placements measured, by key, the machines their measurements refused and the
    offers vast refused as no longer listed."""

    version: Literal[1]
    about: str = ""
    hosts: dict[HostKey, HostOutcome]
    sites: dict[SiteKey, SiteFacts]
    pairs: list[Pair]
    refused: list[Refused] = msgspec.field(default_factory=list[Refused])
    gone: list[Gone] = msgspec.field(default_factory=list[Gone])

    @functools.cached_property
    def medians(self) -> dict[tuple[str, str], float]:
        """Each pair's round trip in ms, the median of its runs, by its two keys."""
        return {(p.a, p.b): statistics.median(p.rtt_ms) for p in self.pairs}

    @functools.cached_property
    def between(self) -> dict[tuple[str, str], float]:
        """The median of the pairs' round trips in ms between two networks, by the two networks sorted."""
        found: dict[tuple[str, str], list[float]] = {}
        for (a, b), ms in self.medians.items():
            found.setdefault(_networks(a, b), []).append(ms)
        return {networks: statistics.median(values) for networks, values in found.items()}

    @functools.cached_property
    def measured(self) -> frozenset[str]:
        """Every site key, and every site's network (`_network`), that a measured pair holds."""
        return frozenset(itertools.chain.from_iterable((a, b, _network(a), _network(b)) for a, b in self.medians))


@dataclass(frozen=True, slots=True, kw_only=True)
class End:
    """One end of a pair the predictor prices: its site's key (`site_key`) and the place it sits at."""

    site: str
    place: Place


def site_key(host_id: int | None, asn: int | None, zone: str | None) -> str | None:
    """The key of a box's site: `gcp:<region>` for a GCP box in `zone`, else a vast host's (`vast_site`); None for a
    vast box whose AS number isn't known."""
    if zone is not None:
        return host_key(None, zone)
    return None if host_id is None or asn is None else vast_site(host_id, asn)


def host_key(host_id: int | None, zone: str | None) -> str | None:
    """The key of a box's host: `gcp:<region>` for a GCP box in `zone`, a region being its own host and site, else
    `vast:<host id>`; None for a vast box whose host isn't known."""
    if zone is not None:
        return f"{GCP}:{zone.rsplit('-', 1)[0]}"
    return None if host_id is None else f"{VAST}:{host_id}"


def vast_site(host_id: int, asn: int) -> str:
    """The key of vast host `host_id`'s site whose address the AS number `asn` announces: `vast:<host id>/AS<asn>`."""
    return f"{VAST}:{host_id}/AS{asn}"


def read(state_dir: Path) -> History:
    """The starter history with the user's own lines from `state_dir`'s USER_FILE over it, in the order written, a
    final line its writer never finished left out (`records.lines`)."""
    found = msgspec.json.decode(STARTER_FILE.read_bytes(), type=History)
    for line in records.lines(state_dir, USER_FILE, History):
        found = _over(found, line)
    return found


def append(state_dir: Path, line: History) -> None:
    """`line` added to `state_dir`'s USER_FILE whole and on the disk itself (`records.append`), once it decodes under
    the schema `read` reads, so no line written makes every later read fail; the folder made first, as a user's first
    placement finds none."""
    msgspec.json.decode(msgspec.json.encode(line), type=History)
    state_dir.mkdir(parents=True, exist_ok=True)
    records.append(state_dir, USER_FILE, [line])


def remember_gone(state_dir: Path, offer: int, listed_utc: float | None) -> None:
    """Offer `offer`, which vast refused at create as no longer listed, added to `state_dir`'s USER_FILE as gone at
    this instant with `listed_utc`, the start of the listing it came from (`Gone`), so every later search passes over
    it while vast lists it from that start (`gone_offers`)."""
    gone = Gone(offer=offer, listed_utc=listed_utc, utc=datetime.now(UTC).replace(microsecond=0))
    append(state_dir, History(version=1, hosts={}, sites={}, pairs=[], gone=[gone]))


def refused_machines(history: History, now: datetime) -> frozenset[int]:
    """The machines `history` holds refused within REFUSED_FOR before `now`: each refused for a fault its box answered
    with or a ring's measurement found, and each whose boxes never answered ssh (`no_answer`) in SILENT_TRIES
    placements, each placement known by its instant."""
    held = [refused for refused in history.refused if now - refused.utc < REFUSED_FOR]
    silent = Counter(machine for machine, _ in {(r.machine, r.utc) for r in held if r.step == "no_answer"})
    return frozenset(
        {r.machine for r in held if r.step != "no_answer"}
        | {m for m, tries in silent.items() if tries >= SILENT_TRIES}
    )


@dataclass(frozen=True, slots=True, kw_only=True)
class Skips:
    """What every search passes over by the user's placement history (`skips`): the vast hosts it holds dark, the
    machines it holds refused and the offers it holds gone, each by its id and the start of its listing."""

    hosts: frozenset[int]
    machines: frozenset[int]
    offers: frozenset[tuple[int, float | None]]


def skips(history: History, now: datetime) -> Skips:
    """What every search passes over at `now` by `history`: each host it holds dark (`dark_hosts`) and each machine it
    holds refused within REFUSED_FOR (`refused_machines`), since no box on either can pass the check, and each offer
    it holds gone (`gone_offers`), since vast refuses its create."""
    return Skips(hosts=dark_hosts(history), machines=refused_machines(history, now), offers=gone_offers(history, now))


def gone_offers(history: History, now: datetime) -> frozenset[tuple[int, float | None]]:
    """Each offer `history` holds gone within REFUSED_FOR before `now`, by its id and the start of the listing vast
    refused it from, so a listing from a later start offers it again."""
    return frozenset((gone.offer, gone.listed_utc) for gone in history.gone if now - gone.utc < REFUSED_FOR)


def dark_hosts(history: History) -> frozenset[int]:
    """The vast hosts `history` holds dark: a box on one drew no traceroute answer past its gateway
    (`HostOutcome.trace_silent`), and no trace has proved a hop of any of its sites (`Pair.traces_proven`), which
    takes an answer from outside its network."""
    proven = {key.partition("/")[0] for pair in history.pairs if pair.traces_proven for key in (pair.a, pair.b)}
    return frozenset(
        int(key.removeprefix(f"{VAST}:"))
        for key, seen in history.hosts.items()
        if seen.trace_silent and key.startswith(f"{VAST}:") and key not in proven
    )


def rtt_ms(history: History, a: End, b: End) -> tuple[float, Rung]:
    """The round trip predicted between `a` and `b` in ms, and the rung that gave it: the pair's own median, else the
    line through the km between their places, or the median of the pairs between their two networks where that is
    higher."""
    key = (min(a.site, b.site), max(a.site, b.site))
    if (ms := history.medians.get(key)) is not None:
        return ms, "pair"
    line = LINE_MS + LINE_MS_PER_KM * places.km(a.place, b.place)
    if (ms := history.between.get(_networks(a.site, b.site), 0.0)) > line:
        return ms, "networks"
    return line, "line"


def measured_as(history: History, site: str) -> str | None:
    """What `rtt_ms` tells `site` apart by beyond its place: the site itself when `history` measured a pair of it, else
    its network when it measured a pair of that network, else None, since the line through distance alone prices it.
    Two sites at one place alike in this predict alike to every other site."""
    if site in history.measured:
        return site
    network = _network(site)
    return network if network in history.measured else None


def silent_chance(history: History, host: str) -> float:
    """The chance a box on `host`, a host's key or one of its sites', never answers ssh, by its host's last box."""
    seen = history.hosts.get(host.partition("/")[0])
    return SILENT_NEW if seen is None else SILENT_AFTER[seen.last]


def _networks(a: str, b: str) -> tuple[str, str]:
    """The networks of two site keys, sorted (`_network`)."""
    return min(_network(a), _network(b)), max(_network(a), _network(b))


def _network(site: str) -> str:
    """The network a site key names: a vast host's AS number, or the cloud, whose regions share its ASes."""
    provider, _, rest = site.partition(":")
    return rest.partition("/")[2] if provider == VAST else provider


def _over(base: History, line: History) -> History:
    """`line` over `base`: each host's and pair's counts added and lists extended (`host_over`, `_pair_over`), a
    site's facts the line's, and its refused machines and gone offers after `base`'s."""
    hosts = dict(base.hosts)
    for key, seen in line.hosts.items():
        hosts[key] = seen if (old := hosts.get(key)) is None else host_over(old, seen)
    pairs = {(p.a, p.b): p for p in base.pairs}
    for p in line.pairs:
        pairs[p.a, p.b] = p if (old := pairs.get((p.a, p.b))) is None else _pair_over(old, p)
    return History(
        version=base.version,
        about=base.about,
        hosts=hosts,
        sites=base.sites | line.sites,
        pairs=list(pairs.values()),
        refused=[*base.refused, *line.refused],
        gone=[*base.gone, *line.gone],
    )


def host_over(old: HostOutcome, new: HostOutcome) -> HostOutcome:
    """A host's rentals of `old` and `new` together, its last outcome the later day's, `new`'s on the same day."""
    last = new if new.last_day >= old.last_day else old
    return HostOutcome(
        rented=old.rented + new.rented,
        silent=old.silent + new.silent,
        check_failed=old.check_failed + new.check_failed,
        trace_silent=old.trace_silent + new.trace_silent,
        last=last.last,
        last_day=last.last_day,
    )


def _pair_over(old: Pair, new: Pair) -> Pair:
    """A pair's runs of `old` and `new` together, `old`'s first."""
    return Pair(
        a=old.a,
        b=old.b,
        rtt_ms=old.rtt_ms + new.rtt_ms,
        resent_syns=old.resent_syns + new.resent_syns,
        connects=old.connects + new.connects,
        burst_a_to_b=old.burst_a_to_b + new.burst_a_to_b,
        burst_b_to_a=old.burst_b_to_a + new.burst_b_to_a,
        traces_proven=old.traces_proven + new.traces_proven,
        traces_refused=old.traces_refused + new.traces_refused,
        days=sorted({*old.days, *new.days}),
    )
