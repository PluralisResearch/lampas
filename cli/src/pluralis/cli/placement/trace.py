"""The operator's half of ring placement's trace (`place trace`): each hop of the chosen ring, the closing hop
included, traced both ways, from each end's box to the other end's public address, and the origin AS of every address
that answered, so the run keeps the evidence that each hop crosses between two networks over the public internet.

Precedent: the v4ring harness's `netprobe.py`, which ran a traceroute over every pair and recorded it without deciding
anything from it. Changed: only the chosen ring's hops are traced, both ways, each box's traces in turn and the boxes
in parallel, the box's half (`placement.route`) copied there first and traceroute installed where the box has none,
and each address that answered is looked up for its origin AS (`placement.origin`) in one query. Each trace runs by UDP
and by ICMP probes at once (`route.PROBES`), since some networks' routers answer only one of the two. A hop is proven
when its two ends sit in two networks and each of its two traces, by one probe or the other, shows an address outside
its own source's network answering before the destination (`unproven`): a transit between the two, the other end's own
network where the two peer directly, or a listed exchange's peering LAN where the two meet there
(`placement.exchanges`). A hop whose routes don't show it, as through routers that drop both probes or answer only from
an address no AS announces, is recorded unproven, and the step prints why. The step fails on a trace that did not run,
on an end no AS announces, and on a hop of the ring not proven (`refusals`), which the ring launcher refuses too, so no
ring serves on a hop not shown to cross. Choose, run again, skips every hop a trace refused (`unrefused`), so it never
seats that hop again until a later trace proves it.

The check step traces from each direct box too, before any hop is chosen (`unanswered`): toward a few other candidates
in networks not its own, by both probes. A box none of whose routes leaves its network by either probe is dark: every
hop it would serve fails the trace, so placement releases it at check rather than at the trace step. The verdict waits
on every one of the box's traces counting (`counted`), each run to its end by both probes with each public address on
its routes placed by the origin lookup, so a box stays when one trace doesn't count (it can't run a probe, a trace was
refused, or the lookup failed or left a router out) or it has no target outside its network, since its routes then
say nothing of the routers past its network.

Each trace also records the address its source box's kernel sends from toward the target (`route.source_toward`), and
the launcher binds each box's QUIC endpoint there, so the one address a box offers its peers is the one its hops'
traces leave from. A box whose outgoing traces name no source, the unspecified address, which names no interface, or
two, since one socket can't serve two, is refused (`unbound`).

The rule holds for test rings, since their results are the evidence for inference over the public internet, and a hop
inside one network would measure that network instead. A ring deployed for use should take the fastest connection
between each pair of boxes, a local network included, so it isn't held to the rule.
"""

import collections
import ipaddress
import itertools
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from msgspec import structs

from pluralis.cli.box import COPY_TIMEOUT_S, Box
from pluralis.cli.lines import PLACE_COMMAND, say
from pluralis.cli.placement import exchanges, origin, records, route, seed_records
from pluralis.cli.placement.messages import ProbedRoute, Routed
from pluralis.cli.placement.network import INSTALL_S, SLACK_S, Node, ask
from pluralis.cli.provision import UBUNTU_ARCHIVE
from pluralis.cli.stops import Threads

TOOL: Final = "place-route.py"
INSTALL_TRACEROUTE: Final = (
    f"command -v traceroute >/dev/null 2>&1 || {{ {UBUNTU_ARCHIVE}; apt-get update -qq && "
    "DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends traceroute >/dev/null; }"
)
# why: traceroute's default TTL limit, past every public route's length; each TTL's probes wait ROUTE_WAIT_S seconds
MAX_HOPS: Final = 30
ROUTE_WAIT_S: Final = 2.0
# why: the hosts a box traces toward at check, each in a network of its own and none the box's, so where the pool holds
# several other networks no one of them whose edge drops both probes decides alone: of about 100 recorded routes from
# boxes some route of which left their network, 4 showed nothing outside it
CHECK_TARGETS: Final = 3
# why: the opening of the problem a dark box's check records (`dark_line`), the same words for the same cause, by which
# a reader of the check's record tells that verdict from its other problems (`dark_problem`)
DARK_OPENING: Final = "no router outside its network answered its"


def both_ways(order: Sequence[str]) -> list[tuple[str, str]]:
    """Every hop of the ring in `order`, the closing one too, in the ring's direction and then back, each directed
    pair once, since a two-stage ring's closing hop is its first hop's way back."""
    hops = [*itertools.pairwise(order), (order[-1], order[0])]
    return list(dict.fromkeys([*hops, *((dst, src) for src, dst in hops)]))


def traced_from(
    box: Box, src: str, targets: Sequence[tuple[str, str]], *, logs: Path, left_s: Callable[[], float]
) -> list[Routed | str]:
    """The route from `src`'s box to each of `targets`, by name and address, or why it was refused, in their order:
    the route tool copied once and the traces run in turn, so the first installs traceroute before the next needs it
    and no two installs contend for the box's package lock, each logged under `logs` by its two ends. The copy and
    every trace take at most what `left_s()`, the time left before the rental's deadline, gives them."""
    if box.send(Path(route.__file__), TOOL, timeout_s=min(COPY_TIMEOUT_S, max(left_s(), 0.0))) != 0:
        return ["the copy of the route tool failed"] * len(targets)
    bound_s = INSTALL_S + MAX_HOPS * route.ROUTE_PROBES * ROUTE_WAIT_S + SLACK_S
    found: list[Routed | str] = []
    for dst, address in targets:
        command = f"{INSTALL_TRACEROUTE} && python3 {TOOL} {address} --max-hops {MAX_HOPS} --wait-s {ROUTE_WAIT_S:g}"
        timeout_s = min(bound_s, max(left_s(), 0.0))
        found.append(ask(box, command, Routed, timeout_s=timeout_s, log=logs / f"{src}-{dst}.log"))
    return found


def routes(
    nodes: Mapping[str, Node], order: Sequence[str], *, logs: Path, left_s: Callable[[], float]
) -> list[tuple[str, str, Routed | str]]:
    """Every hop of the ring in `order`, the closing one too, traced both ways (`both_ways`), each from its source box
    to the other end's public address: each trace's route, or why it was refused, in `both_ways`' order. The boxes
    trace in parallel, each its own traces in turn (`traced_from`), within what `left_s()`, the time left before the
    rental's deadline, gives them."""
    pairs = both_ways(order)
    peers: dict[str, list[str]] = {}
    for src, dst in pairs:
        peers.setdefault(src, []).append(dst)

    def trace_from(src: str) -> list[Routed | str]:
        targets = [(dst, nodes[dst].ip) for dst in peers[src]]
        return traced_from(nodes[src].box, src, targets, logs=logs, left_s=left_s)

    with Threads(len(peers)) as pool:
        by_source = dict(zip(peers, pool.map(trace_from, peers), strict=True))
    by_pair = {(src, dst): got for src, dsts in peers.items() for dst, got in zip(dsts, by_source[src], strict=True)}
    return [(src, dst, by_pair[src, dst]) for src, dst in pairs]


def answered_before(trace: records.TracedHop, route: Sequence[records.RouteHop]) -> list[str]:
    """The public addresses (never a private, reserved or shared one, whatever the lookup said of it) that answered on
    `route`, one of the trace's routes, before the destination, in the rows before the first that holds the
    destination's own address, each once."""
    target = ipaddress.ip_address(trace.target)
    before = itertools.takewhile(lambda row: target not in map(ipaddress.ip_address, row.addresses), route)
    found = (address for row in before for address in row.addresses if ipaddress.ip_address(address).is_global)
    return list(dict.fromkeys(found))


def leaves(trace: records.TracedHop, route: Sequence[records.RouteHop], source: origin.Origin) -> bool:
    """Whether an address outside `source`'s network, the network of the trace's source box, answered on `route`, one
    of the trace's routes, before the destination (`answered_before`): one on a listed exchange's peering LAN
    (`exchanges.exchange_of`), whatever the lookup said of it, or one whose origin AS shares no network key with
    `source` (`Origin.network_keys`, the AS number and organisation `sites.sites` groups hosts by), and never another
    with no origin."""
    keys = source.network_keys()
    return any(
        exchanges.exchange_of(address) is not None
        or ((answered := trace.origins.get(address)) is not None and not answered.network_keys() & keys)
        for address in answered_before(trace, route)
    )


def shown_by(trace: records.TracedHop, source: origin.Origin) -> list[str]:
    """The probe methods whose route shows the trace leaving `source`'s network (`leaves`), of those that ran to their
    end, in the trace's order: a direction one probe shows is shown, whatever the other found; none when the trace was
    refused."""
    if trace.refused is not None:
        return []
    return [probed.probe for probed in trace.routes if probed.refused is None and leaves(trace, probed.route, source)]


def unproven(there: records.TracedHop, back: records.TracedHop) -> str | None:
    """Why the hop between `there`'s two ends isn't shown to cross the public internet, from its two traces, `there`
    from its source and `back` the other way, or None when it is: both traces ran, both ends' addresses have an origin
    AS, the two sit in two networks (they share no network key), and each trace leaves its own source's network by one
    probe or another (`shown_by`). A trace no probe shows names every probe it ran and why each cut short didn't
    count. When its routes drew answers that no AS announces and no listed exchange's LAN holds, it names them and says
    a TCP traceroute run by hand can prove the hop, since those probes may get answers from routers whose network the
    lookup knows."""
    for trace in (there, back):
        if trace.refused is not None:
            return f"the trace {trace.src}->{trace.dst} was refused"
    source, destination = back.origins.get(back.target), there.origins.get(there.target)
    if source is None or destination is None:
        missing = [name for name, end in ((there.src, source), (there.dst, destination)) if end is None]
        return f"no origin AS for the address of {' and '.join(missing)}"
    if source.network_keys() & destination.network_keys():
        return f"{there.src} and {there.dst} sit in one network"
    for trace, start in ((there, source), (back, destination)):
        if not shown_by(trace, start):
            probes = " or ".join(probed.probe for probed in trace.routes) or "no"
            why = (
                f"no address outside {trace.src}'s network answered on the route {trace.src}->{trace.dst} "
                f"to {probes} probes"
            )
            if cut := [f"{probed.probe} cut short: {probed.refused}" for probed in trace.routes if probed.refused]:
                why += f" ({', '.join(cut)})"
            ran = (probed.route for probed in trace.routes if probed.refused is None)
            answered = dict.fromkeys(address for path in ran for address in answered_before(trace, path))
            if unknown := [address for address in answered if trace.origins.get(address) is None]:
                why += (
                    f", and {', '.join(unknown)} answered with no origin AS and on no listed exchange's peering LAN, "
                    "so a TCP traceroute run by hand can prove the hop"
                )
            return why
    return None


def verdicts(hops: Sequence[records.TracedHop]) -> list[str | None]:
    """Each trace's verdict, in `hops`' order: why its hop is unproven (`unproven`, the trace with its way back), or
    None when the hop is proven. `hops` holds every hop both ways (`routes`)."""
    back = {(hop.src, hop.dst): hop for hop in hops}
    return [unproven(hop, back[hop.dst, hop.src]) for hop in hops]


def cut_short(routed: Routed) -> str | None:
    """Why the trace a box answered with is refused: what kept every probe from running (`Routed.error`), or, when no
    probe ran to its end, each probe's error by its method; None when one did, so a box whose ICMP is barred still
    traces by UDP."""
    if routed.error is not None or any(probed.error is None for probed in routed.routes):
        return routed.error
    return "; ".join(f"{probed.probe} {probed.error}" for probed in routed.routes) or "the route tool ran no probe"


def probed_route(probed: ProbedRoute, origins: Mapping[str, origin.Origin | None], target: str) -> records.ProbedRoute:
    """One probe method's route as the trace records it, with the AS numbers it passes in order, each at its first
    answer, then the target's, from `origins`."""
    addresses = [*(address for row in probed.hops for address in row.addresses), target]
    return records.ProbedRoute(
        probe=probed.probe,
        route=[records.RouteHop(ttl=row.ttl, addresses=row.addresses, rtt_ms=row.rtt_ms) for row in probed.hops],
        printed=probed.printed,
        refused=probed.error,
        as_path=list(dict.fromkeys(o.asn for a in addresses if (o := origins[a]) is not None)),
    )


def answered_on(results: Iterable[Routed | str]) -> list[str]:
    """Every address that answered on any probe's route among `results`, the traces a box answered with; a trace
    refused before its box answered holds none."""
    ran = (probed for result in results if not isinstance(result, str) for probed in result.routes)
    return [address for probed in ran for row in probed.hops for address in row.addresses]


def recorded(
    src: str, dst: str, target: str, result: Routed | str, found: Mapping[str, origin.Origin | str]
) -> records.TracedHop:
    """The record of the trace from `src` to `dst`'s address `target`, before its verdict: the address its box sends
    from toward the target, why it was refused (`cut_short`, None when it ran), its route by each probe method
    (`probed_route`), and the origin of its target and of every address that answered on any of them as `found` holds
    it, None for one no AS announces."""
    by_probe = [] if isinstance(result, str) else result.routes
    addresses = [*answered_on([result]), target]
    origins = {a: o if isinstance(o := found.get(a), origin.Origin) else None for a in addresses}
    return records.TracedHop(
        src=src,
        dst=dst,
        target=target,
        source=None if isinstance(result, str) else result.source,
        refused=result if isinstance(result, str) else cut_short(result),
        routes=[probed_route(probed, origins, target) for probed in by_probe],
        origins=origins,
        shown_by=[],
        proven=False,
    )


def traced_hops(
    routed: Sequence[tuple[str, str, Routed | str]], address_of: Mapping[str, str], *, server: tuple[str, int]
) -> list[records.TracedHop]:
    """Each trace's record (`recorded`), its origins from one query to `server` that asks the boxes' public addresses
    too, with the probe methods that show it leaving its source's network (`shown_by`) and whether its hop is proven
    (`verdicts`), the same verdict on both of a hop's traces. `routed` holds every hop both ways (`routes`)."""
    answered = answered_on(result for _, _, result in routed)
    found = origin.lookup([*address_of.values(), *answered], server=server)
    starts = {name: o if isinstance(o := found.get(a), origin.Origin) else None for name, a in address_of.items()}
    hops = [recorded(src, dst, address_of[dst], result, found) for src, dst, result in routed]
    return [
        structs.replace(
            hop, shown_by=[] if (start := starts[hop.src]) is None else shown_by(hop, start), proven=why is None
        )
        for hop, why in zip(hops, verdicts(hops), strict=True)
    ]


def problems(hops: Sequence[records.TracedHop]) -> list[str]:
    """Why the trace fails: a trace that was refused, or a target with no origin AS, each target named once though
    two traces end at it."""
    refused = [f"the trace {h.src}->{h.dst} was refused: {h.refused}" for h in hops if h.refused]
    unknown = [f"{h.dst}'s address {h.target} has no origin AS" for h in hops if h.origins[h.target] is None]
    return refused + list(dict.fromkeys(unknown))


def targets_of(start: origin.Origin, hosts: Sequence[records.HostCheck]) -> list[tuple[str, str]]:
    """Up to CHECK_TARGETS of `hosts`, in their order, by name and public address, each with an origin in a network
    neither `start`'s nor an earlier target's (`Origin.network_keys`)."""
    taken = start.network_keys()
    targets: list[tuple[str, str]] = []
    for host in hosts:
        if host.public_ip is None or host.origin is None or host.origin.network_keys() & taken:
            continue
        targets.append((host.name, host.public_ip))
        taken |= host.origin.network_keys()
    return targets[:CHECK_TARGETS]


def counted(trace: records.TracedHop) -> bool:
    """Whether `trace`, one of a box's traces at check, counts toward the box's dark verdict: it ran to its end by
    every probe method (`route.PROBES`), and each public address that answered on its routes before the destination
    has an origin AS, its box's own network's included. A probe the box couldn't run, a refused trace and a lookup that
    failed or left an address out are no evidence, so none reads as no router outside the network."""
    ran = [probed for probed in trace.routes if probed.refused is None]
    if trace.refused is not None or not {probed.probe for probed in ran} >= {probe for probe, _ in route.PROBES}:
        return False
    answered = (address for probed in ran for address in answered_before(trace, probed.route))
    return all(trace.origins.get(address) is not None for address in answered)


def dark(start: origin.Origin, hops: Sequence[records.TracedHop]) -> bool:
    """Whether the box in `start`'s network drew no answer from outside it on its traces `hops`, one toward each of its
    targets: every one of them counts (`counted`), and no probe's route on any of them leaves the box's network
    (`shown_by`). One trace that doesn't count holds the verdict back, since its routers may be the ones that answer:
    a probe the box couldn't run, as NIX.CZ's routers answer ICMP probes and drop UDP ones, a refused trace, or a
    router the lookup couldn't place."""
    return all(map(counted, hops)) and not any(shown_by(hop, start) for hop in hops)


def dark_line(hops: Sequence[records.TracedHop]) -> str:
    """The problem that keeps a dark box (`dark`) out of the ring, naming the targets of its traces `hops`, each of
    which counted by every probe method (`route.PROBES`)."""
    probes = " and ".join(probe.upper() for probe, _ in route.PROBES)
    return (
        f"{DARK_OPENING} {probes} traceroutes toward {', '.join(h.dst for h in hops)}, "
        "so no hop from it can be shown to cross the public internet; it can serve once its network's routers answer "
        "either probe"
    )


def dark_problem(problems: Sequence[str]) -> bool:
    """Whether a host check's `problems` hold the dark verdict (`dark_line`), which the check adds to a box it found
    direct, so the box had no other problem."""
    return any(problem.startswith(DARK_OPENING) for problem in problems)


def unanswered(
    hosts: Sequence[records.HostCheck],
    boxes: Mapping[str, Box],
    *,
    logs: Path,
    left_s: Callable[[], float],
    server: tuple[str, int],
) -> dict[str, str]:
    """Each direct host of `hosts` with a box in `boxes` whose own traceroutes drew no answer from outside its network
    (`dark`), by name, with the problem that keeps it out of the ring: each traced from that box toward its targets
    among `hosts` (`targets_of`), the boxes in parallel and each in turn (`traced_from`), logged under `logs`, then the
    origins of the targets and of every address that answered looked up in one query to `server`. A host with no
    target outside its network isn't traced, so it is never dark, nor is one with a trace that doesn't count
    (`counted`)."""
    starts = {h.name: h.origin for h in hosts if h.direct and h.origin is not None and h.name in boxes}
    targets = {name: picked for name, start in starts.items() if (picked := targets_of(start, hosts))}
    if not targets:
        return {}

    def trace_from(name: str) -> list[Routed | str]:
        return traced_from(boxes[name], name, targets[name], logs=logs, left_s=left_s)

    with Threads(len(targets)) as pool:
        results = dict(zip(targets, pool.map(trace_from, targets), strict=True))
    addresses = [address for picked in targets.values() for _, address in picked]
    found = origin.lookup([*addresses, *answered_on(r for got in results.values() for r in got)], server=server)
    lines: dict[str, str] = {}
    for name, got in results.items():
        hops = [recorded(name, dst, at, result, found) for (dst, at), result in zip(targets[name], got, strict=True)]
        if dark(starts[name], hops):
            lines[name] = dark_line(hops)
    return lines


def refusals(order: Sequence[str], hops: Sequence[records.TracedHop]) -> list[str]:
    """Why no ring in `order` serves on the traces `hops`: each trace `hops` holds more than once, since only one of
    them would be judged; and each hop of the ring, the closing one too, in the ring's direction, that `hops` holds no
    trace of one way or the other, or whose two traces don't prove it crosses the public internet (`unproven`), one
    line each naming the hop and why; empty when every hop is proven. Each hop is judged here from its traces' routes
    and origins, never from their `proven`, so a record an older tool wrote, or one edited by hand, is held to the
    proof a new trace is."""
    lines = [
        f"the record holds {count} traces {src}->{dst}, where the trace step writes one"
        for (src, dst), count in collections.Counter((hop.src, hop.dst) for hop in hops).items()
        if count > 1
    ]
    traced = {(hop.src, hop.dst): hop for hop in hops}
    for src, dst in [*itertools.pairwise(order), (order[-1], order[0])]:
        missing = [f"no trace {a}->{b}" for a, b in ((src, dst), (dst, src)) if (a, b) not in traced]
        why = f"the record holds {' and '.join(missing)}" if missing else unproven(traced[src, dst], traced[dst, src])
        if why is not None:
            lines.append(f"the hop {src}->{dst} is not shown to cross the public internet: {why}")
    return lines


def unrefused[E](reading: records.Reading, edges: Mapping[tuple[str, str], E]) -> dict[tuple[str, str], E]:
    """`edges` without each hop, both ways, that the run folder's trace records refuse, saying which in one line, each
    by its two ends in the direction its record traced first, with why it isn't shown to cross the public internet
    (`unproven`). Of the records under the names the trace step gives (`records.TRACE_NAME`), which sort in time, the
    newest that holds both of a hop's traces decides, so a later trace that proves the hop lets it back in. Each
    record is judged from its routes and origins, never from its outcome or its `proven`, whatever ring it traced, and
    its digest is noted (`Reading.root`), so the choice names every trace it was made from."""
    paths = (reading.run_dir / records.TRACES).glob("*.json")
    verdicts: dict[frozenset[str], tuple[tuple[str, str], str | None]] = {}
    for name in sorted(path.name for path in paths if records.TRACE_NAME.fullmatch(path.name)):
        traced = {(hop.src, hop.dst): hop for hop in reading.root(f"{records.TRACES}/{name}", records.Traced).hops}
        judged: set[frozenset[str]] = set()
        for (src, dst), there in traced.items():
            if (back := traced.get((dst, src))) is not None and (pair := frozenset((src, dst))) not in judged:
                judged.add(pair)
                verdicts[pair] = ((src, dst), unproven(there, back))
    refused = {hop: why for hop, why in verdicts.values() if why is not None}
    if refused:
        say(f"skipping the hops a trace refused: {', '.join(f'{a}-{b} ({why})' for (a, b), why in refused.items())}")
    return {(a, b): edge for (a, b), edge in edges.items() if (a, b) not in refused and (b, a) not in refused}


def unbound(order: Sequence[str], hops: Sequence[records.TracedHop]) -> tuple[dict[str, str], list[str]]:
    """Each box of the ring in `order` by name, with the source address its outgoing traces, to its successor and to
    its predecessor, route from, which its QUIC endpoint binds; and why a box has none, one line each: a trace from it
    that recorded no source or the unspecified address, which names no interface and would bind every address of the
    box, or two traces that name two, since one socket offers its peers one address. A two-stage
    ring's box has one outgoing trace, since its predecessor is its successor. Sources compare as addresses, so two
    spellings of one are one. A trace `hops` lacks is `refusals`' to name, so the sources cover every box only when
    these lines and `refusals`' are both empty. ValueError for a source that is no address."""
    traced = {(hop.src, hop.dst): hop for hop in hops}
    sources: dict[str, str] = {}
    lines: list[str] = []
    for index, box in enumerate(order):
        neighbours = dict.fromkeys([order[(index + 1) % len(order)], order[index - 1]])
        outgoing = [traced[box, peer] for peer in neighbours if (box, peer) in traced]
        lines += [
            f"the trace from {box} toward {hop.dst} recorded no source address ({hop.refused or 'no error recorded'})"
            for hop in outgoing
            if hop.source is None
        ]
        named = [(hop, ipaddress.ip_address(hop.source)) for hop in outgoing if hop.source is not None]
        lines += [
            f"the trace from {box} toward {hop.dst} names the unspecified {address} as its source"
            for hop, address in named
            if address.is_unspecified
        ]
        found = list(dict.fromkeys(address for _, address in named if not address.is_unspecified))
        if len(found) > 1:
            lines.append(
                f"{box} routes to its predecessor from {found[-1]} and to its successor from {found[0]}; give the "
                "machine one interface that reaches both"
            )
        elif found:
            sources[box] = str(found[0])
    return sources, lines


@dataclass(frozen=True, slots=True, kw_only=True)
class LaunchCheck:
    """What the ring launcher reads from its placement's newest trace record: why the ring doesn't serve on it, empty
    when the record proves every hop and names each box's one source; and each box's source address by name, which its
    QUIC endpoint binds (`unbound`), empty when the ring is refused."""

    refusals: list[str]
    sources: dict[str, str]


def launch_check(reading: records.Reading, ring: Sequence[seed_records.Candidate]) -> LaunchCheck:
    """Why the ring of `ring`'s candidates, in its order, doesn't serve on its placement's newest trace record, which
    the ring launcher asks before any step, and each box's source when it does: the placement holds none under a name
    the trace step gives (`records.TRACE_NAME`); the record did not pass or was made from records that have changed
    since (`Reading.current`), or names no choice it was made from, so it may trace another ring; it doesn't decode
    strictly, as a trace without its `proven`, or holds a string that is no address; a trace went to another address
    than its destination's in the seed, which the trace step traces to; it doesn't prove a hop of the ring
    (`refusals`); or a box's outgoing traces name no source address, the unspecified one, or two (`unbound`). The lines
    name the record and end with what to do next (`next_steps`), with the head and body seat of the choice, which it
    reads through `Reading.current` and so refuses, raising `StepRefusedError`, when the choice has changed since the
    caller read it."""
    traces = (reading.run_dir / records.TRACES).glob("*.json")
    newest = max((path for path in traces if records.TRACE_NAME.fullmatch(path.name)), default=None)
    chosen = reading.current(records.CHOICE, records.Choice)
    if newest is None:
        held = f"the placement holds no trace record under {records.TRACES}/ by a name the trace step gives"
        return LaunchCheck(refusals=[held, next_steps(reading.run_dir, chosen)], sources={})
    name = f"{records.TRACES}/{newest.name}"
    address_of = {candidate.name: candidate.public_ip for candidate in ring if candidate.public_ip is not None}
    order = [candidate.name for candidate in ring]
    sources: dict[str, str] = {}
    try:  # boundary: a trace record on the disk, which an older tool or a hand may have written
        record = reading.current(name, records.Traced)
        unmade = [] if records.CHOICE in record.inputs else [f"it names no {records.CHOICE} it was made from"]
        moved = [
            f"its trace {hop.src}->{hop.dst} went to {hop.target}, not to {hop.dst}'s address {address_of[hop.dst]}"
            for hop in record.hops
            if hop.dst in address_of and ipaddress.ip_address(hop.target) != ipaddress.ip_address(address_of[hop.dst])
        ]
        hops = refusals(order, record.hops)
        sources, sourceless = unbound(order, record.hops)
        refused = [f"{name}: {why}" for why in [*unmade, *moved, *hops, *sourceless]]
    except records.StepRefusedError as error:
        refused = [str(error)]
    except ValueError as error:  # why: msgspec's DecodeError, and ipaddress's refusal of a string that is no address
        refused = [f"{name} is not a trace record the launcher can read: {error}"]
    if refused:
        return LaunchCheck(refusals=[*refused, next_steps(reading.run_dir, chosen)], sources={})
    return LaunchCheck(refusals=[], sources=sources)


def next_steps(run_dir: Path, chosen: records.Choice) -> str:
    """What the operator does with a ring the trace refuses: trace it again, since a route whose routers drop the
    probes shows nothing, or choose again, which skips each hop a trace refused (`unrefused`), with the head and body
    seat `chosen` fixed seated again and any candidate to bar excluded, and trace that, or end the set."""
    seats = (("--head", chosen.head), ("--body", chosen.body))
    seat = "".join(f" {option} {name}" for option, name in seats if name is not None)
    return (
        f"trace the ring ({PLACE_COMMAND} trace --run-dir {run_dir}), or choose again, which skips each hop a trace "
        f"refused ({PLACE_COMMAND} choose --run-dir {run_dir}{seat}, with --exclude NAME to bar a candidate too), and "
        f"trace that; to end the set, run {PLACE_COMMAND} release --run-dir {run_dir} --all"
    )
