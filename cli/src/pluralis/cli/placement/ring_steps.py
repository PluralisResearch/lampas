"""The placement steps that work on the chosen ring: `choose` seats it over the measured edges, `trace` shows each of
its hops crossing the public internet, `qualify` laps it both ways, and `gate` probes each hop before a measured pass.
The step table, the usage and the exit codes are `placement.command`'s.
"""

import argparse
import dataclasses
import itertools
import math
import statistics
from collections import Counter
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final

from msgspec import structs

from pluralis.cli.lines import PLACE_COMMAND, say
from pluralis.cli.placement import (
    alternation,
    attribution,
    choice,
    first_token,
    localized,
    network,
    readings,
    records,
    refusals,
    sites,
    trace,
    walk,
)
from pluralis.cli.placement.edges import (
    connect_edges,
    edge_rows,
    kept_bursts,
    measured_edges,
    own_readings,
    priced,
    qualifies,
    sided,
)
from pluralis.cli.placement.messages import Forwarded
from pluralis.cli.placement.seed_records import Candidate, Seed, Site
from pluralis.cli.placement.walk import Pair
from pluralis.cli.provider import provider_of
from pluralis.cli.provision import EXIT_FAIL, EXIT_FILLS, EXIT_PASS

# why: a box's priced hops out or in, each by the box at its other end, which a site's boxes share to stand as one node
type _Hops = frozenset[tuple[str, choice.Edge]]
# why: the reason a choice with a ring and no spare records
NO_SPARE: Final = (
    "no candidate outside the ring's sites can take every position between two other networks, so the ring has no "
    "spare"
)


@dataclass(frozen=True, slots=True, kw_only=True)
class _Held:
    """What choose reads of the run: the candidates it may seat, fills among them, and those it excludes with why,
    each one's site, cluster and network, its origin, its kind under the alternation rule (None for a seed made without
    --alternate), every edge measured, each priced from the slowest reading of it (`edges.priced`), each pair of the
    candidates' edge so priced, a fill's from its own readings and else its scout's, the hops each pair may take, each
    bar that took hops out of the pool with the edges a refusal gives them back as (`attribution.bars`), the exact
    choose's pool over the nodes they stand on, each node's boxes in the order its places take them, each box's node,
    and each fill's scout."""

    hosts: list[str]
    excluded: dict[str, list[str]]
    site_of: dict[str, str]
    cluster_of: dict[str, str]
    network_of: dict[str, str]
    providers: dict[str, str] | None
    edges: dict[Pair, choice.Edge]
    filled: dict[Pair, choice.Edge]
    usable: dict[Pair, choice.Edge]
    barred: list[attribution.Bar]
    pool: walk.Pool
    members: dict[str, list[str]]
    node_of: dict[str, str]
    scouts: dict[str, str]


@dataclass(frozen=True, slots=True, kw_only=True)
class _Outcome:
    """The ring choose seats and each of its places' box, None at a fill the run doesn't hold, and its modelled p95
    TTFT in s, None without a first-token model for it; or why none is seated."""

    ring: choice.Ring | None
    boxes: list[str | None] = field(default_factory=list[str | None])
    ttft_s: float | None = None
    why: str = ""
    refused: walk.Refused | None = None


def _filled[E](found: Mapping[Pair, E], scouts: Mapping[str, str], boxes: Collection[str]) -> dict[Pair, E]:
    """What `found` holds for each directed pair of `boxes`, a fill's (`scouts`, by fill) its scout's in its place,
    since probe and burst never measure a fill: its own where `found` holds one."""
    scout = {box: scouts.get(box, box) for box in boxes}
    taken = {(a, b): found[scout[a], scout[b]] for a in boxes for b in boxes if (scout[a], scout[b]) in found}
    return taken | {(a, b): value for (a, b), value in found.items() if a in scout and b in scout}


def _nodes(
    held: Sequence[Candidate], usable: Mapping[Pair, choice.Edge], seats: Collection[str]
) -> dict[str, list[str]]:
    """Each node's boxes, `seats` first, by the node's name, its first box's, so a seat (`choose --head`, `--body`)
    names its node: a site's boxes whose hops are priced alike, a scout and its fills, apart from any box with a hop
    of its own, one a trace refused, which reaches other boxes than they do, or one its own readings price apart."""
    groups: dict[tuple[str, _Hops, _Hops], list[str]] = {}
    for candidate in held:
        name = candidate.name
        outs = frozenset((b, edge) for (a, b), edge in usable.items() if a == name)
        ins = frozenset((a, edge) for (a, b), edge in usable.items() if b == name)
        groups.setdefault((candidate.scout or name, outs, ins), []).append(name)
    ordered = (sorted(boxes, key=lambda box: box not in seats) for boxes in groups.values())
    return {boxes[0]: boxes for boxes in ordered}


def _held(args: argparse.Namespace, reading: records.Reading, seed: Seed) -> _Held:
    """What choose reads, its seats refused, exit 2, when they can't be held, two seats in one cluster among them;
    each node on its site, with the site's listed uplink (`Seed.sites`), which every node of the site shares however
    its boxes' own readings split them, its site's free cards among the places of the node that holds its scout, whose
    fills they would be, but under --held, and in its cluster, joined over every candidate the seed holds
    (`sites.clusters`), of which the ring seats one place."""
    named = [candidate.name for candidate in readings.held(reading, seed)]
    checks = reading.current(records.CHECK, records.Check, held=named).hosts
    # why: probe and burst never measure a fill, so their records are read over the boxes they do measure, and a fill
    # rented after them leaves them current
    timed = sites.measured(seed, named)
    probe = reading.current(records.PROBE, records.Probe, held=timed)
    # why: a kept burst is a copy no step writes again, so the choice notes no digest of it
    kept = kept_bursts(reading.run_dir)
    measured = measured_edges(probe, reading.current(records.BURST, records.Burst, held=timed), kept)
    excluded = {c.name: c.problems for c in checks if c.problems}
    unlooked = [c.name for c in checks if c.origin is None and not c.problems]
    excluded |= {name: ["its host check holds no origin AS; run check again"] for name in unlooked}
    excluded |= {name: [*excluded.get(name, []), "excluded by the operator"] for name in args.exclude}
    seated = [c for c in seed.candidates if any(h.name == c.name for h in checks) and c.name not in excluded]
    hosts = [c.name for c in seated]
    site_of, host_of = {c.name: sites.site_of(c) for c in seated}, {c.name: sites.host_of(c) for c in seated}
    names, cluster_of = [c.name for c in seed.candidates], sites.clusters(seated)
    if refused := choice.seat_refusal(
        args.body, args.head, names, excluded, hosts, seed.stages, cluster_of=cluster_of
    ):
        reading.refuse(refused)
    network_of = sites.sites(hosts, sites.network_keys(checks, hosts))
    own, burst_pairs = own_readings(reading), frozenset(measured)
    scouts = {c.name: c.scout for c in seated if c.scout is not None}
    # why: a fill takes its scout's priced edges, then whatever its own ring surveys and laps read of each of its hops
    filled = priced(_filled(priced(measured, own, burst_pairs), scouts, hosts), own, burst_pairs)
    # why: then each hop on a side the laps found at fault, of a box or of a box on its machine, takes that side's
    # slowest readings; a fill copied its scout's figures before that, so a fill on another machine keeps them
    own = sided(own, localized.of_laps(qualifies(reading), seed.candidates), filled)
    edges, filled = priced(measured, own, burst_pairs), priced(filled, own, burst_pairs)
    # why: every pair a ring may join, measured or not, so a refusal can name what took each unmeasured one out
    pairs = [(a, b) for a in hosts for b in hosts if host_of[a] != host_of[b] and network_of[a] != network_of[b]]
    apart = {pair: filled[pair] for pair in pairs if pair in filled}
    usable = trace.unrefused(reading, apart)
    origins = {c.name: c.origin for c in checks if c.origin and c.name in hosts}
    # why: the alternation rule's kind of each host is the cloud whose organisation announces its address, so a vast
    # host on a cloud's network stands where that cloud's box would, or else the provider that rents it out
    providers = (
        {c.name: origins[c.name].cloud or provider_of(c.instance_id) for c in seated if c.instance_id is not None}
        if seed.alternate
        else None
    )
    seats = [name for name in (args.head, args.body) if name is not None]
    members = _nodes(seated, usable, seats)
    node_of = {box: node for node, boxes in members.items() for box in boxes}
    nodes: dict[str, walk.Node] = {}
    for node, boxes in members.items():
        listed = seed.sites.get(site_of[node], Site())
        free = len(listed.cards) if not args.held and any(box not in scouts for box in boxes) else 0
        nodes[node] = walk.Node(
            host=host_of[node],
            network=network_of[node],
            cards=len(boxes) + free,
            uplink_mbit_s=listed.uplink_mbit_s,
            site=site_of[node],
            cluster=cluster_of[node],
        )
    pool = walk.pool_of(nodes, usable, seed.verify_bytes, seed.bar.ceiling_ms)
    return _Held(
        hosts=hosts,
        excluded=excluded,
        site_of=site_of,
        cluster_of={name: cluster_of[name] for name in hosts},
        network_of=network_of,
        providers=providers,
        edges=edges,
        filled=filled,
        usable=usable,
        barred=attribution.bars(pairs, filled, usable, seed.bar, seed.verify_bytes),
        pool=pool,
        members=members,
        node_of=node_of,
        scouts=scouts,
    )


def _seat_words(args: argparse.Namespace) -> str:
    """The seats named, as a refusal names them."""
    seats = [f"{args.head} at its head"] if args.head is not None else []
    seats += [f"{args.body} between its head and its tail"] if args.body is not None else []
    return f" with {' and '.join(seats)}," if seats else ""


def _ring_of(args: argparse.Namespace, seed: Seed, held: _Held) -> _Outcome:
    """The ring: the exact choose's over the nodes (`walk.cheapest`), each place given its node's next box, or, for a
    seed made with --alternate, the alternation rule's over the boxes."""
    if held.providers is None:
        found = walk.cheapest(
            held.pool, seed.stages, bar=seed.bar, model_id=seed.model_id, head=args.head, body=args.body
        )
        if isinstance(found, walk.Refused):
            return _Outcome(ring=None, why=found.why, refused=found)
        return _Outcome(
            ring=choice.Ring(order=found.order, cost_ms=found.lap_ms, hops_ms=found.hops_ms),
            boxes=_boxes(found.order, held.members),
            ttft_s=found.ttft_s,
        )
    ring = choice.alternating(
        held.hosts,
        held.usable,
        seed.stages,
        seed.verify_bytes,
        held.cluster_of,
        seed.bar,
        network_of=held.network_of,
        providers=held.providers,
        body=args.body,
        head=args.head,
    )
    if ring is not None:
        ttft_s = walk.ttft_s(held.pool, [held.node_of[box] for box in ring.order], seed.model_id)
        return _Outcome(ring=ring, boxes=list(ring.order), ttft_s=ttft_s)
    why = alternation.shortfall(held.providers, held.cluster_of, seed.stages) or (
        f"no {seed.stages}-stage ring{_seat_words(args)} in distinct clusters, each hop between two networks and a "
        f"vast box between every two cloud boxes, within {seed.bar}, passes the edge rules"
    )
    return _Outcome(ring=None, why=why)


def _restored(held: _Held, seed: Seed, given: Mapping[Pair, choice.Edge]) -> _Held:
    """`held` with the hops `given`, which bars took out of the pool, among the hops its pairs may take again, each as
    its edge in `given`, over the same nodes."""
    usable = {**held.usable, **given}
    pool = walk.pool_of(held.pool.nodes, usable, seed.verify_bytes, seed.bar.ceiling_ms)
    return dataclasses.replace(held, usable=usable, barred=[], pool=pool)


def _boxes(order: Sequence[str], members: Mapping[str, Sequence[str]]) -> list[str | None]:
    """Each place's box round the node order `order`: a node's boxes over its places in turn, the seats first, None at
    each place past them, a fill the run doesn't hold."""
    taken: Counter[str] = Counter()
    found: list[str | None] = []
    for node in order:
        found.append(members[node][taken[node]] if taken[node] < len(members[node]) else None)
        taken[node] += 1
    return found


def _fills_problem(run_dir: Path, fills: Mapping[str, int]) -> str:
    """Why a ring that takes `fills`, each site's cards the run doesn't hold, isn't seated yet, and the add that rents
    them."""
    total, each = sum(fills.values()), [f"{n} on {site}" for site, n in sorted(fills.items())]
    where = each[0] if len(each) == 1 else f"{', '.join(each[:-1])} and {each[-1]}"
    noun = "fill" if total == 1 else "fills"
    return f"the ring needs {total} {noun}, {where}; run {PLACE_COMMAND} add --run-dir {run_dir} --fill"


def _seated_rows(order: Sequence[str], held: _Held, frame_bytes: int, ceiling_ms: float) -> list[records.EdgeRow]:
    """A row for each hop of the seated ring `order` with a fill at either end, both ways, under its two boxes' names,
    with the measures of the pair of their scouts (`EdgeRow.read_from`), since no step measures a fill's hops."""

    def scout(box: str) -> str:
        return held.scouts.get(box, box)

    ring = itertools.pairwise((*order, order[0]))
    hops = {hop for a, b in ring for hop in ((a, b), (b, a)) if a in held.scouts or b in held.scouts}
    read = {hop: (scout(hop[0]), scout(hop[1])) for hop in hops}
    found = {hop: held.filled[hop] for hop in hops if hop in held.filled}
    rows = edge_rows(found, frame_bytes, ceiling_ms)
    return [structs.replace(row, read_from=read[row.src, row.dst]) for row in rows]


def choose_step(args: argparse.Namespace) -> int:
    """The ring with the lowest modelled lap within the seed's bar over the candidates the run holds and each site's
    free cards (`walk.cheapest`), each on its site's host and network with no two neighbours on one host or in one
    network, one place a cluster (`sites.clusters`) and, for a model the first-token data times, its modelled p95 time
    to first token within that model's budget; with --head's candidate at its head and --body's between its head and
    its tail when named, and its spare unless the seed names none. A ring that takes a site's free card is planned,
    exit 4 (EXIT_FILLS), its places naming no box at each fill and each site's count of them (`Choice.fills`), for
    `place add --fill` to rent; under --held, no free card counts. A seated ring with fills holds a row for each hop at
    a fill, both ways, from its scouts' pair. A seat names its box's node, which seats that box first, and a seat it
    can't hold is refused, exit 2. For a seed made with --alternate (`Seed.alternate`), the alternation rule's ring,
    one box a cluster, a vast host on a cloud's network that cloud's box. The spare stands in a cluster that holds no
    place of the ring. No hop a trace in the run folder refused is chosen until a later trace proves it, and each hop's
    frame delivery and stream are the slowest readings of its own connections the run holds, its bursts', its ring
    surveys' and its laps', a fill's hop taking its scouts' pair's for each that no reading of its own gives. The
    reverse lap is modelled without the hop ceiling, since it seats nothing. A choose that seats no ring writes why for
    the run command (`_refusal`)."""
    run_dir = args.run_dir.resolve()
    reading = records.Reading(run_dir, writes=records.CHOICE)
    seed = readings.seed(reading)
    held = _held(args, reading, seed)
    seated = _ring_of(args, seed, held)
    found, cap = seated.ring, seed.bar.ceiling_ms
    places = (
        [
            records.Place(site=held.site_of[box or node], box=box)
            for node, box in zip(found.order, seated.boxes, strict=True)
        ]
        if found
        else []
    )
    fills = Counter(place.site for place in places if place.box is None)
    seats = [box for box in seated.boxes if box is not None]
    ring = dataclasses.replace(found, order=tuple(seats)) if found and len(seats) == len(found.order) else None
    spare = (
        choice.spare(
            ring,
            held.hosts,
            held.usable,
            seed.verify_bytes,
            held.cluster_of,
            cap,
            network_of=held.network_of,
            providers=held.providers,
        )
        if ring and seed.spare
        else None
    )
    back = [ring.order[0], *reversed(ring.order[1:])] if ring else None
    reverse = choice.hop_costs(back, held.usable, seed.verify_bytes, math.inf) if back else None
    if found is None:
        problems = [seated.why]
    elif ring is None:
        problems = [_fills_problem(run_dir, fills)]
    else:
        problems = [NO_SPARE] if spare is None and seed.spare else []
    rows = edge_rows(held.edges, seed.verify_bytes, cap)
    chosen = records.Choice(
        inputs=reading.inputs,
        order=list(ring.order) if ring else [],
        lap_ms=round(found.cost_ms, 3) if found else None,
        hops_ms=[round(h, 3) for h in found.hops_ms] if found else [],
        reverse_lap_ms=round(sum(reverse), 3) if reverse else None,
        spare=spare.name if spare else None,
        spare_laps_ms=[round(x, 3) for x in spare.laps_ms] if spare else [],
        excluded=held.excluded,
        sites=held.site_of,
        frame_bytes=seed.verify_bytes,
        edges=[*rows, *(_seated_rows(ring.order, held, seed.verify_bytes, cap) if ring else [])],
        problems=problems,
        networks=held.network_of,
        body=args.body,
        head=args.head,
        alternate=seed.alternate,
        places=places,
        fills=dict(sorted(fills.items())),
        ttft_s=round(seated.ttft_s, 4) if seated.ttft_s is not None else None,
    )
    records.write(run_dir, records.CHOICE, chosen)
    if found is None and (refusal := _refusal(args, seed, held, seated)) is not None:
        refusals.refused(run_dir, refusal)
    summary = f", {seed.bar.summary(choice.ring_rtts(ring.order, held.usable))}" if ring else ""
    ttft = f", modelled p95 TTFT {chosen.ttft_s} s" if chosen.ttft_s is not None else ""
    excluded = sorted(held.excluded)
    order = chosen.order or [place.box or f"a fill on {place.site}" for place in places]
    say(f"ring {order}, lap {chosen.lap_ms} ms{summary}{ttft}; spare {chosen.spare}; excluded {excluded}")
    say(f"problems: {problems}")
    return EXIT_FILLS if found and not ring else EXIT_FAIL if problems else EXIT_PASS


def _refusal(args: argparse.Namespace, seed: Seed, held: _Held, seated: _Outcome) -> refusals.Refusal | None:
    """The run command's refusal for a choose that seats no ring (`seated`), for what keeps the ring out. Each bar's
    hops (`_Held.barred`) are given back in turn, beside those of the bars before it, and the first bar whose hops
    seat a ring names its reason, with that ring's hops and how many of them it barred. Else the rule that binds once
    every bar's hops are back (`walk.Refused.rule`), so no rule is named for hops a measurement removed: the mean
    bar's, with the mean hop round trip of the cheapest ring seated without it only when a connect timed every hop
    given back, so no figure holds a best case (`attribution.BEST_CASE_RTT_MS`); the first-token budget's; or the
    count's, the boxes held too few to seat the stages each on its own host and network within the hop ceiling. None
    when a guard closed first, or for the alternation rule's choice that no bar keeps out, since it has no rule."""
    found, given = seated, dict[Pair, choice.Edge]()
    # why: a walk its guard closed proved nothing, so only a walk that proved no ring seats, or the alternation rule's,
    # runs again with the barred hops given back, and a guard that closes on one ends the search for the cause
    bars = held.barred if seated.refused is None or seated.refused.rule is not None else []
    for reason, edges in bars:
        if not edges:
            continue
        given |= edges
        found = _ring_of(args, seed, _restored(held, seed, given))
        if (ring := found.ring) is not None:
            hops = list(itertools.pairwise((*ring.order, ring.order[0])))
            barred = sum(hop in edges for hop in hops)
            return refusals.Refusal(reason=reason, step="choose", hops=len(hops), barred=barred)
        if found.refused is not None and found.refused.rule is None:
            break
    refused, bar = found.refused, seed.bar
    match None if refused is None else refused.rule:
        case "mean":
            untimed = any(attribution.timed_rtt_ms(hop, held.filled) is None for hop in given)
            mean_ms = None if refused is None or untimed else refused.mean_ms
            return refusals.Refusal(
                reason=refusals.Reason.ROUND_TRIPS, step="choose", limit_ms=bar.mean_ms, mean_ms=mean_ms
            )
        case "budget":
            return refusals.Refusal(reason=refusals.Reason.TTFT, step="choose", gate_s=first_token.gate_s())
        case "count":
            return refusals.Refusal(
                reason=refusals.Reason.TOO_FEW,
                step="choose",
                passed=len(held.hosts),
                stages=seed.stages,
                ceiling_ms=bar.ceiling_ms,
            )
        case _:
            return None


def trace_step(args: argparse.Namespace) -> int:
    """Each hop of the chosen ring, the closing one included, traced both ways, from each end's box to the other end's
    public address within the rental's deadline, with the origin AS of every address that answered and whether the
    hop is proven to cross (`placement.trace`), kept under `traces/` with the time; each trace's line names why its
    hop is unproven. Exit 1 when a trace was refused, a target has no origin AS, or a hop of the ring is not proven
    (`trace.refusals`), each such hop among the record's problems, so the ring launcher refuses the ring too; exit 2
    when a box of the ring is gone from the run (`readings.chosen`)."""
    run_dir = args.run_dir.resolve()
    reading = records.Reading(run_dir)
    nodes = readings.nodes(reading, seed := readings.seed(reading))
    chosen = readings.chosen(reading, nodes)
    left_s = readings.deadline(reading, seed).left_s
    routed = trace.routes(nodes, chosen.order, logs=readings.logs(run_dir, "trace"), left_s=left_s)
    hops = trace.traced_hops(routed, {name: node.ip for name, node in nodes.items()}, server=args.whois)
    refused = trace.refusals(chosen.order, hops)
    problems = [*trace.problems(hops), *refused]
    traced = records.Traced(inputs=reading.inputs, utc=readings.now().isoformat(), hops=hops, problems=problems)
    records.write(run_dir, f"{records.TRACES}/{readings.now().strftime(records.TRACE_STAMP)}.json", traced)
    for hop, why in zip(hops, trace.verdicts(hops), strict=True):
        verdict = hop.refused or ("proven" if why is None else f"unproven: {why}")
        paths = ", ".join(
            f"{p.probe} {p.as_path}" if p.refused is None else f"{p.probe} cut short" for p in hop.routes
        )
        shown = f"; shown by {' and '.join(hop.shown_by)}" if hop.shown_by else ""
        say(f"{hop.src}->{hop.dst} ({hop.target}): AS path {paths or 'none'}{shown}; {verdict}")
    if refused:
        unproven = refusals.Refusal(
            reason=refusals.Reason.ROUTE, step="trace", hops=len(chosen.order), barred=len(refused)
        )
        refusals.refused(run_dir, unproven)
        say(f"the ring is refused: {'; '.join(refused)}; {trace.next_steps(run_dir, chosen)}")
    return EXIT_FAIL if traced.problems else EXIT_PASS


def _lap_hops(
    order: Sequence[str], relays: Mapping[str, Forwarded | str], frame_bytes: int, modelled: Mapping[Pair, float]
) -> list[records.LapHop]:
    """Each wide hop of a lap round `order` as the relay at its end timed it, over its frames after the first
    LAP_WARMUP, which grew the connections' windows as the head's first laps do, with the delivery `modelled` for it;
    none for a relay that was refused or forwarded no frame past them."""
    hops: list[records.LapHop] = []
    for src, dst in itertools.pairwise(order):
        relay = relays[dst]
        kept = [] if isinstance(relay, str) else relay.read_ms[choice.LAP_WARMUP :]
        if kept:
            mean = statistics.fmean(kept)
            rate = round(frame_bytes * 8 / (mean * 1e3), 3) if mean > 0 else None
            hops.append(
                records.LapHop(
                    src=src,
                    dst=dst,
                    frames=len(kept),
                    mean_delivery_ms=round(mean, 3),
                    slowest_delivery_ms=max(kept),
                    mbit_s=rate,
                    modelled_ms=modelled.get((src, dst)),
                )
            )
    return hops


def _slow_problems(hops: Sequence[records.LapHop]) -> list[str]:
    """The slow hops of a lap that missed, each against the delivery the choice modelled for it (`choice.slow_hops`),
    as one problem; none when no hop's frames took longer than that."""
    named = choice.slow_hops(
        {f"{h.src}->{h.dst}": (h.mean_delivery_ms, h.modelled_ms) for h in hops if h.modelled_ms is not None}
    )
    return [f"slow hops: {'; '.join(named)}"] if named else []


def qualify_step(args: argparse.Namespace) -> int:
    """The chosen ring lapped both ways at the ring's period, each lap judged against what its edges predict and each
    wide hop's frames timed by the relay at its end, a lap that misses naming the hops slower than their model; only
    the forward lap, the direction the ring runs, refuses. Each qualify is kept under QUALIFIES with its time, and
    choose prices every hop a lap timed by its frames. Once the forward lap misses, the machine of each box its slow
    hops localize a fault to goes to the user's placement history (`localized.remember`). A ring with a box gone from
    the run is refused (`readings.chosen`)."""
    run_dir = args.run_dir.resolve()
    reading = records.Reading(run_dir)
    seed = readings.seed(reading)
    nodes = readings.nodes(reading, seed)
    chosen = readings.chosen(reading, nodes)
    logs = readings.logs(run_dir, "qualify")
    # why: a wide hop's modelled delivery is its cost as one less half its round trip
    modelled = {
        (r.src, r.dst): r.wide_ms - r.rtt_ms / 2
        for r in chosen.edges
        if r.wide_ms is not None and r.rtt_ms is not None
    }
    laps: dict[str, records.Lap] = {}
    for name, order, expected in (
        ("forward", chosen.order, chosen.lap_ms),
        ("reverse", [chosen.order[0], *reversed(chosen.order[1:])], chosen.reverse_lap_ms),
    ):
        lapped, relays = network.lap(
            nodes,
            order,
            frame_bytes=seed.verify_bytes,
            plan_bytes=seed.plan_bytes,
            period_s=args.period_s,
            seconds=args.seconds,
            logs=logs / name,
        )
        lap_ms = [] if isinstance(lapped, str) else lapped.lap_ms
        kept = sorted(lap_ms[choice.LAP_WARMUP :])
        hops = _lap_hops(order, relays, seed.verify_bytes, modelled)
        problems = [f"the head was refused: {lapped}"] if isinstance(lapped, str) else []
        problems += [f"relay {relay} was refused: {why}" for relay, why in relays.items() if isinstance(why, str)]
        missed = choice.judge_lap(lap_ms, expected)
        problems += [*missed, *(_slow_problems(hops) if missed else [])]
        laps[name] = records.Lap(
            order=list(order),
            lap_ms=lap_ms,
            lap_ms_p50=kept[len(kept) // 2] if kept else None,
            lap_ms_p95=kept[min(len(kept) - 1, int(0.95 * len(kept)))] if kept else None,
            expected_ms=expected,
            problems=problems,
            hops=hops,
        )
    passed, now = not laps["forward"].problems, readings.now()
    qualified = records.Qualify(
        inputs=reading.inputs,
        utc=now.isoformat(),
        period_s=args.period_s,
        seconds=args.seconds,
        forward=laps["forward"],
        reverse=laps["reverse"],
        passed=passed,
    )
    records.write(run_dir, f"{records.QUALIFIES}/{now.strftime(records.TRACE_STAMP)}.json", qualified)
    localized.remember(qualified, seed.candidates)
    for name, value in laps.items():
        say(f"{name} lap p50 {value.lap_ms_p50} ms against {value.expected_ms} ms modelled; {value.problems or 'ok'}")
    return EXIT_PASS if passed else EXIT_FAIL


def gate_step(args: argparse.Namespace, *, pinned: records.Pinned | None = None) -> int:
    """Every hop of the chosen ring probed from its source box within the rental's deadline, each against the median
    the matrix measured, a fill's hop against its scouts' pair's in the choice's row (`EdgeRow.read_from`); the records
    read at the digests a caller's `pinned` gives and within its deadline, and a ring with a box gone from the run, or
    a hop with no median, refused (`readings.chosen`). The gate records each stage's cluster by its public address
    (`sites.staged`), which the run's label reads (`metrics.run_label`). The machine of each box its unhealthy hops
    localize a fault to goes to the user's placement history (`localized.remember`)."""
    run_dir = args.run_dir.resolve()
    reading = records.Reading(run_dir, pinned=pinned)
    nodes = readings.nodes(reading, seed := readings.seed(reading))
    chosen = readings.chosen(reading, nodes)
    probe = reading.current(records.PROBE, records.Probe, held=sites.measured(seed, nodes))
    qualified = {pair: edge.rtt_ms for pair, edge in connect_edges(probe).items()}
    qualified |= {(r.src, r.dst): r.rtt_ms for r in chosen.edges if r.read_from is not None and r.rtt_ms is not None}
    ring = itertools.pairwise((*chosen.order, chosen.order[0]))
    if unmeasured := [f"{a}->{b}" for a, b in ring if (a, b) not in qualified]:
        hops = f"{'hop' if len(unmeasured) == 1 else 'hops'} {', '.join(unmeasured)}"
        reading.refuse(
            f"refused: the choice holds no median for the {hops}; run {PLACE_COMMAND} choose --run-dir {run_dir}"
        )
    gate_logs, left_s = readings.logs(run_dir, "gate"), readings.deadline(reading, seed).left_s
    hops = network.gate(nodes, chosen.order, qualified, connects=args.connects, logs=gate_logs, left_s=left_s)
    passed, now = all(h.healthy for h in hops), readings.now()
    boxes = seed.entries()
    gate = records.Gate(
        inputs=reading.inputs,
        utc=now.isoformat(),
        hops=hops,
        passed=passed,
        bar=seed.bar,
        smoke=seed.smoke,
        clusters=sites.staged([boxes[name] for name in chosen.order]),
    )
    records.write(run_dir, f"{records.GATES}/{now.strftime('%Y%m%dT%H%M%S%fZ')}.json", gate)
    localized.remember(gate, seed.candidates)
    for hop in hops:
        say(
            f"{hop.src}->{hop.dst}: median {hop.median_ms} ms (qualified {hop.qualified_ms:.3f}), "
            f"failed {hop.failed}, slow {hop.slow}: {'healthy' if hop.healthy else 'unhealthy'}"
        )
    return EXIT_PASS if gate.passed else EXIT_FAIL
