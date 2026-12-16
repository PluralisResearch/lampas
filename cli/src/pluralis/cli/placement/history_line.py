"""The line a placement adds to the user's placement history as it ends, ring or not (`history.append`): what its
records measured of each host, site and pair, in the history's own schema, so the next plan ranks and predicts from it.
The records are read as the starter file's rebuild reads ours, whatever each step's outcome, since a step that failed
still measured what it measured.

- A host's rentals are its candidates whose boxes answered ssh or never did (`grow.NEVER_ANSWERED`); a box still
  starting when the placement ended says nothing of its host, and an AWS box has no key in the schema. A box the check
  found dark, whose own traceroutes drew no answer outside its network (`trace.dark_problem`), answered no traceroute
  past its gateway; one with any other problem failed its check.
- A site is its host with the origin AS its check looked up, its country the one its listing names and its colo the
  Cloudflare site its check reached, each left out where it doesn't fit the schema (`history.COUNTRY`,
  `history.COLO`), so a box's odd reply never costs the line.
- A pair of two sites holds the probe's round trip, the mean of its directions' median connects, the connects at
  `choice.RETRANSMIT_MS` or past it, each completed burst window's median rate and p95 frame delivery each way, the
  burst record's and each kept before a burst ran again (`edges.kept_bursts`), and each direction of a trace that ran
  both ways, proven or refused as the trace step judges it from the routes (`trace.unproven`). A fill has no pair of
  its own, since probe and burst skip it.
- A vast machine is refused, at the instant its seed rented, when the cause is the machine's own: its check refused
  its box for its traffic leaving from another address or country than its listing's, or a tunnel interface, as the
  check judges a fault over the boxes its pass reached (`_own_setup`); or its box never answered ssh while no other box
  on it did, judged over the boxes its wait reached, none of them held once most went unanswered at once
  (`faults.pins`). The next search passes over a machine its check refused for `history.REFUSED_FOR`, and over a
  silent one once a second placement finds it so (`history.SILENT_TRIES`); a dark host needs no refusal, since its
  host's count of traceroutes with no answer keeps it out (`history.dark_hosts`).

The ring survey's iperf3 runs and datagram rounds and a qualify's laps stay out. A pair holds a connect's round trip
and a burst's frame rate, which neither measures; they cover only the ring's own hops, whose round trips the probe
already holds; and choose reads them from the run's own records.
"""

import re
import statistics
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Final, Literal

import msgspec

from pluralis.cli.gcp import GCP
from pluralis.cli.placement import choice, edges, entries, faults, fleet, grow, history, records, trace
from pluralis.cli.placement.history import History, HostOutcome, Pair, Refused, SiteFacts
from pluralis.cli.placement.records import Check, HostCheck, Probe, Traced
from pluralis.cli.placement.seed_records import Candidate, Seed
from pluralis.cli.provider import VAST, provider_of

# why: the decimals a pair's round trips and frame deliveries keep in ms, as the starter file's do
DECIMALS: Final = 2
type SitePair = tuple[str, str]
# why: a machine's own cause a placement refuses it for (`Refused.step`)
type Cause = Literal["no_answer", "egress", "tunnel"]


@dataclass(slots=True)
class _Measured:
    """What one placement measured of a pair of sites: each direction's median connect in ms, by its two boxes; the
    connects resent and all connects; each burst's rate and p95 delivery each way; and the trace directions proven and
    refused."""

    medians: dict[tuple[str, str], float] = field(default_factory=dict[tuple[str, str], float])
    resent_syns: int = 0
    connects: int = 0
    a_to_b: list[tuple[int, float]] = field(default_factory=list[tuple[int, float]])
    b_to_a: list[tuple[int, float]] = field(default_factory=list[tuple[int, float]])
    proven: int = 0
    refused: int = 0


def line_of(place_dir: Path) -> History | None:
    """The history line of the placement in `place_dir`: its hosts, sites and pairs on the day its seed rented, and
    the machines it refused for a cause of their own (`_refused`); None when it rented no box whose outcome is known,
    so it adds nothing."""
    seed = _decoded(place_dir / records.SEED, Seed)
    if seed is None:
        return None
    check = _decoded(place_dir / records.CHECK, Check)
    day, checked = seed.created_utc[:10], check.entries() if check is not None else {}
    hosts, sites, site_of = _hosts(seed, checked, day)
    if not hosts:
        return None
    measured = _measured(place_dir, site_of)
    pairs = [
        Pair(
            a=a,
            b=b,
            rtt_ms=[round(statistics.fmean(m.medians.values()), DECIMALS)],
            resent_syns=m.resent_syns,
            connects=m.connects,
            burst_a_to_b=m.a_to_b,
            burst_b_to_a=m.b_to_a,
            traces_proven=m.proven,
            traces_refused=m.refused,
            days=[day],
        )
        for (a, b), m in sorted(measured.items())
        if m.medians
    ]
    return History(version=1, hosts=hosts, sites=sites, pairs=pairs, refused=_refused(seed, checked))


def _refused(seed: Seed, checked: Mapping[str, HostCheck]) -> list[Refused]:
    """Each vast machine of `seed` the placement refused for a cause of its own, once a cause, at the instant its seed
    rented: its check in `checked` refused its box for its own setup (`_own_setup`), or its box never answered ssh
    while no box of the placement on it did (`_silent`), which only suspects the machine until another placement finds
    it so (`history.SILENT_TRIES`)."""
    utc = datetime.fromisoformat(seed.created_utc).replace(microsecond=0)
    made = [candidate for candidate in seed.candidates if candidate.instance_id is not None]
    setups: dict[str, Cause] = {c.name: why for c in made if (why := _own_setup(c, checked.get(c.name))) is not None}
    causes = _silent(made) | setups
    found: dict[tuple[int, Cause], Refused] = {}
    for candidate in made:
        machine, box = candidate.machine_id, candidate.instance_id
        if machine is not None and box is not None and provider_of(box) == VAST and candidate.name in causes:
            cause = causes[candidate.name]
            found[machine, cause] = Refused(machine=machine, utc=utc, step=cause)
    return list(found.values())


def _silent(made: Sequence[Candidate]) -> dict[str, Cause]:
    """Each box of `made` that never answered ssh while no box of the placement on its machine did, judged over the
    boxes its wait reached at once (`Candidate.waited_utc`), never across waits: none of them once more than one, and
    most, went unanswered (`faults.pins`), as this computer's connection dropping through one wait leaves them all."""
    working = {candidate.machine_id for candidate in made if candidate.state == fleet.ANSWERING}
    waits: defaultdict[str | msgspec.UnsetType, list[Candidate]] = defaultdict(list)
    for candidate in made:
        waits[candidate.waited_utc].append(candidate)
    found: dict[str, Cause] = {}
    for boxes in waits.values():
        silent: dict[str, Cause] = {
            c.name: "no_answer" for c in boxes if c.state in grow.NEVER_ANSWERED and c.machine_id not in working
        }
        lost = {name: faults.Fault(why=why, suspected=False) for name, why in silent.items()}
        found |= {name: silent[name] for name in faults.pins(lost, [c.name for c in boxes])}
    return found


def _own_setup(candidate: Candidate, host_check: HostCheck | None) -> Literal["egress", "tunnel"] | None:
    """What of the machine's own setup `host_check` found keeping `candidate`'s box out, once the check refused the box
    for a fault of its own, judged over the boxes its pass reached (`HostCheck.pinned`, `faults.check_drops`): a
    tunnel interface, or its traffic leaving from another address than its public one or in another country than its
    listing names (`network.host_check`); None for none, a box the check didn't refuse so, or no check."""
    if host_check is None or not host_check.pinned:
        return None
    if host_check.tunnels:
        return "tunnel"
    country = candidate.location.rpartition(",")[2].strip()
    moved = bool(country) and host_check.egress_loc not in {None, country}
    return "egress" if host_check.egress_ip not in {None, host_check.public_ip} or moved else None


def _decoded[R: msgspec.Struct](path: Path, kind: type[R]) -> R | None:
    """The record at `path` decoded strictly as `kind`, None where its step never wrote it or wrote its refusal
    alone."""
    return entries.decoded(path.read_bytes(), kind) if path.is_file() else None


def _hosts(
    seed: Seed, checked: Mapping[str, HostCheck], day: str
) -> tuple[dict[str, HostOutcome], dict[str, SiteFacts], dict[str, str]]:
    """Each host's rentals in `seed`, each rented on `day`, the facts of each site its checks in `checked` place, and
    each candidate's site by its name."""
    hosts: dict[str, HostOutcome] = {}
    sites: dict[str, SiteFacts] = {}
    site_of: dict[str, str] = {}
    for candidate in seed.candidates:
        host_check = checked.get(candidate.name)
        if (ends := _ends(candidate, host_check)) is None or (seen := _seen(candidate, host_check, day)) is None:
            continue
        host, site = ends
        hosts[host] = seen if (earlier := hosts.get(host)) is None else history.host_over(earlier, seen)
        if site is not None:
            site_of[candidate.name] = site
            if host_check is not None and (facts := _facts(candidate, host_check)) is not None:
                sites[site] = facts
    return hosts, sites, site_of


def _ends(candidate: Candidate, host_check: HostCheck | None) -> tuple[str, str | None] | None:
    """The keys of `candidate`'s host and site, the site None where no check looked up its address's origin AS; None
    for a box the schema has no key for: one never made, an AWS box, or a vast box whose host isn't known."""
    box = candidate.instance_id
    if box is None or (provider := provider_of(box)) not in {VAST, GCP}:
        return None
    zone = str(box).split(":")[1] if provider == GCP else None
    asn = host_check.origin.asn if host_check is not None and host_check.origin is not None else None
    host = history.host_key(candidate.host_id, zone)
    return None if host is None else (host, history.site_key(candidate.host_id, asn, zone))


def _seen(candidate: Candidate, host_check: HostCheck | None, day: str) -> HostOutcome | None:
    """`candidate`'s one rental of its host, rented on `day`: whether its box never answered ssh, failed its check or
    was found dark at it; None while its box was still starting, which says nothing of its host."""
    silent = candidate.state in grow.NEVER_ANSWERED
    if not silent and candidate.state != fleet.ANSWERING:
        return None
    problems = host_check.problems if host_check is not None else []
    dark = trace.dark_problem(problems)
    return HostOutcome(
        rented=1,
        silent=int(silent),
        check_failed=int(bool(problems) and not dark),
        trace_silent=int(dark),
        last="failed" if silent else "answered",
        last_day=day,
    )


def _facts(candidate: Candidate, host_check: HostCheck) -> SiteFacts | None:
    """The country `candidate`'s listing names, its last part, and the Cloudflare site `host_check` reached, empty
    where it doesn't fit the schema; None where the country doesn't."""
    country = candidate.location.rpartition(",")[2].strip()
    if re.search(history.COUNTRY, country) is None:
        return None
    colo = host_check.colo or ""
    return SiteFacts(country=country, colo=colo if re.search(history.COLO, colo) else "")


def _measured(place_dir: Path, site_of: Mapping[str, str]) -> dict[SitePair, _Measured]:
    """What the probe, every burst and every trace in `place_dir` measured of each pair of two sites in `site_of`."""
    found: defaultdict[SitePair, _Measured] = defaultdict(_Measured)
    probe = _decoded(place_dir / records.PROBE, Probe)
    for visit in probe.visits if probe is not None else []:
        if visit.samples_ms and (key := _key(site_of, visit.src, visit.dst)) is not None:
            found[key].medians[visit.src, visit.dst] = statistics.median(visit.samples_ms)
            found[key].resent_syns += sum(sample >= choice.RETRANSMIT_MS for sample in visit.samples_ms)
            found[key].connects += len(visit.samples_ms)
    current = edges.burst_of(path) if (path := place_dir / records.BURST).is_file() else None
    for burst in [*edges.kept_bursts(place_dir), *([current] if current is not None else [])]:
        for edge in burst.edges:
            key = _key(site_of, edge.src, edge.dst)
            if key is not None and edge.mbit_s_p50 is not None and edge.read_ms_p95 is not None:
                way = found[key].a_to_b if site_of[edge.src] == key[0] else found[key].b_to_a
                way.append((round(edge.mbit_s_p50), round(edge.read_ms_p95, DECIMALS)))
    traced = sorted(path.name for path in (place_dir / records.TRACES).glob("*.json"))
    for name in (name for name in traced if records.TRACE_NAME.fullmatch(name)):
        hops = {(hop.src, hop.dst): hop for hop in records.read(place_dir, f"{records.TRACES}/{name}", Traced).hops}
        for (src, dst), there in hops.items():
            back = hops.get((dst, src))
            if back is None or there.refused is not None or back.refused is not None:
                continue
            if (key := _key(site_of, src, dst)) is not None:
                proven = trace.unproven(there, back) is None
                found[key].proven += int(proven)
                found[key].refused += int(not proven)
    return dict(found)


def _key(site_of: Mapping[str, str], src: str, dst: str) -> SitePair | None:
    """The two sites of boxes `src` and `dst`, sorted; None when either has none or both share one, which is no
    pair."""
    a, b = site_of.get(src), site_of.get(dst)
    return None if a is None or b is None or a == b else (min(a, b), max(a, b))
