"""The rules a ring's edges, its bar and its spare keep, the alternation rule's ring, and the judgements of the
ring's lap and each hop's health before a measured pass; the exact choose that seats the plain ring is
`placement.walk`'s.

Precedent: the v4ring harness's `placement.py` (the edge rules), `qualify.py` (the lap's expectation and judgement)
and `meshllm/netgate.py` (the gate's health rule). A round is a sum over hops, so the objective is the ring's total
time, not its worst edge: INTELLECT-1 maximises bottleneck bandwidth, the wrong variable here, and SkipPipe's TSP over
latency plus bytes over bandwidth is the shape this follows. A wide hop carries one verify frame and costs its one-way
latency, half its median connect round trip, plus the frame's delivery in the slowest reading the run holds of it, a
burst's or a lap's mean, or the frame's bytes at a ring survey's one-stream rate, so a slow or uneven hop is priced by
the time its frames take on average rather than refused at a rate or a spread; a record that holds no mean prices the
frame's bytes over the burst's median rate. The closing hop
from the tail back to the head carries only the next round's plan and costs its one-way latency alone. An edge carries
no hop, wide or closing, when its round trip is over the bar's hop ceiling (`Bar`), lossy (more than MAX_RETRANSMITS
connects waited on a resent SYN, which a frame of about 140 packets would keep meeting), unreachable (its burst never
connected, or closed before its receiver logged every frame it sent) or stalled (a frame took over STALL_MS, or a
reading of it measured 0 Mbit/s), and an edge no burst measured only closes the ring.
Every hop crosses the public internet: its two ends, the closing hop's included, sit on two hosts and in two networks
(`placement.origin`), so no hop can stay inside one operator's network. A network bars only adjacency: two boxes of one
network may share a ring when a box of another network sits between them. A site is a vast host's boxes on one public
/24, and a cloud box is a site of its own (`sites.site_of`).

Changed: the spare, which the precedent left to the operator, is the candidate outside every ring member's site whose
worst substitution into the ring is cheapest, so it can stand in for whichever stage fails. Added: under the
alternation rule for the reported ring (`placement.alternation`), one box a site, no two cloud boxes are neighbours,
and the ring with the fewest AWS boxes, then the most cloud boxes, then the lowest lap is found by an exact program.
Left out: the discovery choice that priced unmeasured edges at a floor rate, since every usable edge is burst before
the choice.
"""

import argparse
import itertools
import statistics
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import Final, Literal, override

from pluralis.cli.placement import alternation
from pluralis.cli.provider import VAST

# units: ms of median connect round trip. A ring's bar: its hops' mean at most MEAN_HOP_MS, which `seed --mean-hop-ms`
# changes, and no hop, the closing one included, over MAX_HOP_MS; a smoke ring, whose figures are never a rate, may
# lift the ceiling to SMOKE_MAX_HOP_MS
MEAN_HOP_MS: Final = 15.0
MAX_HOP_MS: Final = 25.0
SMOKE_MAX_HOP_MS: Final = 120.0
# units: ms of one burst frame's delivery after its first byte. A frame slower than this waited out a retransmission
# timeout, a stall the burst's mean would price as a merely slow hop, so it bars the hop, wide or closing: the closing
# hop's one-packet plan frame has no later packet to start a fast retransmit, so every loss there waits the timeout
STALL_MS: Final = 1000.0
# why: connects a pair may lose to a resent SYN before it carries no hop; a connect at RETRANSMIT_MS or past it
# waited on the kernel's first SYN resend, at 1 s
MAX_RETRANSMITS: Final = 1
RETRANSMIT_MS: Final = 1000.0
# why: a lap's median may exceed what its edges predict by LAP_MEDIAN_FACTOR plus LAP_SLACK_MS, the relays' own time
# and the clock's grain; its halves' medians may differ by the larger of LAP_DRIFT_MS and LAP_DRIFT_SHARE of the
# prediction before the network counts as moving during the lap; the first LAP_WARMUP laps grow the windows
LAP_MEDIAN_FACTOR: Final = 1.2
LAP_SLACK_MS: Final = 10.0
LAP_DRIFT_MS: Final = 10.0
LAP_DRIFT_SHARE: Final = 0.10
LAP_WARMUP: Final = 4
# why: a lap that misses names each hop whose frames took longer than LAP_MEDIAN_FACTOR times their modelled delivery
# plus HOP_SLACK_MS, the clock's grain and a relay's wakeup, which the lap's slack holds for every hop at once
HOP_SLACK_MS: Final = 1.0
# why: the gate passes a hop whose median connect is at most GATE_FACTOR times its qualified one, with no failed
# connect and at most GATE_MAX_SLOW waiting on a resent SYN (the mesh-llm ring's gate)
GATE_FACTOR: Final = 2.0
GATE_MAX_SLOW: Final = 1
# why: a ring needs a head and a tail, and a body seat a stage between them
MIN_RING: Final = 2
# why: what a cluster is, in the words every line about one uses (`sites.clusters`). A ring seats one place a cluster:
# during a prefill every hop sends at once, so stages sharing a site's link or a provider's fault domain carry every
# hop into and out of them together, while the search prices each hop at its rate measured alone
CLUSTER: Final = "a vast host, a /24 network or a cloud zone"
MIN_BODY_RING: Final = MIN_RING + 1


@dataclass(frozen=True, slots=True, kw_only=True)
class Edge:
    """One directed edge's measurements (`placement.edges`): the probe's median connect round trip and its connects
    that waited on a resent SYN; whether the burst record's burst never connected or closed before its receiver logged
    every frame; and each the slowest reading the run holds of it, from the burst windows that completed, the rate at
    the median frame delivery, the delivery's spread (p95 minus median) and median; its frame's mean delivery and the
    slowest frame's, from those windows and its laps, None where no reading timed its frames; and the slowest rate in
    Mbit/s its own connections measured, with the kind of reading that gave it, a burst's median, a ring survey's
    one-stream run or a lap's frames, None where only its scouts' pair's bursts measured it. A fill's hop takes its own
    readings in place of its scouts' pair's, faster or slower, since its own connections gave them (`edges.priced`)."""

    rtt_ms: float
    retransmits: int = 0
    unreachable: bool = False
    mbit_s: float | None = None
    jitter_ms: float | None = None
    drain_ms: float | None = None
    mean_delivery_ms: float | None = None
    slowest_delivery_ms: float | None = None
    own_mbit_s: float | None = None
    own_from: Literal["burst", "survey", "lap"] | None = None

    @property
    def lossy(self) -> bool:
        """More connects waited on a resent SYN than MAX_RETRANSMITS allows."""
        return self.retransmits > MAX_RETRANSMITS

    @property
    def stalled(self) -> bool:
        """A frame took longer than STALL_MS to deliver, or a rate it measured is 0 Mbit/s, as a box records any rate
        under 0.05, so no frame on it has a finite time."""
        slow = self.slowest_delivery_ms is not None and self.slowest_delivery_ms > STALL_MS
        return slow or any(rate is not None and rate <= 0 for rate in (self.mbit_s, self.own_mbit_s))

    @property
    def stream_mbit_s(self) -> float | None:
        """Its single stream in Mbit/s: the slowest rate its own connections measured, else the burst's median rate."""
        return self.mbit_s if self.own_mbit_s is None else self.own_mbit_s


@dataclass(frozen=True, slots=True, kw_only=True)
class Bar:
    """A ring's bar in ms of median connect round trip, which the seed records and every later step reads: its hops'
    mean at most `mean_ms` and each hop, the closing one included, at most `ceiling_ms`. `choose` seats no ring that
    misses it, and a run's rates are reported only when its gate's hops meet it and it is the decided bar or a stricter
    one (`metrics.run_label`)."""

    mean_ms: float = MEAN_HOP_MS
    ceiling_ms: float = MAX_HOP_MS

    @classmethod
    def of(cls, args: argparse.Namespace) -> "Bar":
        """The bar a seed's parsed words give (`--mean-hop-ms`, `--max-hop-ms`)."""
        return cls(mean_ms=args.mean_hop_ms, ceiling_ms=args.max_hop_ms)

    @override
    def __str__(self) -> str:
        return f"a {self.mean_ms:g} ms mean hop round trip with no hop over {self.ceiling_ms:g} ms"

    def misses(self, rtts: Mapping[str, float]) -> list[str]:
        """Why a ring whose hops have these round trips, each by its hop's name, misses the bar: each hop over the
        ceiling, then the mean over its bar; empty when the ring meets it."""
        ceiling = f"over the {self.ceiling_ms:g} ms hop ceiling"
        over = [f"{hop} {ms:g} ms, {ceiling}" for hop, ms in rtts.items() if ms > self.ceiling_ms]
        if rtts and (mean := statistics.fmean(rtts.values())) > self.mean_ms:
            over.append(f"a {mean:.2f} ms mean hop round trip, over the {self.mean_ms:g} ms bar")
        return over

    def raised(self) -> list[str]:
        """Each of the bar's two figures over the decided one, MEAN_HOP_MS or MAX_HOP_MS, with both values; empty for
        the decided bar or a stricter one."""
        figures = (("mean hop bar", self.mean_ms, MEAN_HOP_MS), ("hop ceiling", self.ceiling_ms, MAX_HOP_MS))
        return [
            f"a {ms:g} ms {name}, over the decided {decided:g} ms" for name, ms, decided in figures if ms > decided
        ]

    def summary(self, rtts: Mapping[str, float]) -> str:
        """A ring's hops' mean and worst round trip against the bar, for a step's line."""
        return f"mean hop {statistics.fmean(rtts.values()):.2f} ms, worst {max(rtts.values()):g} ms, within {self}"

    @property
    def any_ring_ms(self) -> float:
        """The round trip at or under which a hop keeps every ring of such hops within the bar."""
        return min(self.mean_ms, self.ceiling_ms)


# why: the decided bar, every ring's unless its seed names another
DEFAULT_BAR: Final = Bar()


def ring_rtts(order: Sequence[str], edges: Mapping[tuple[str, str], Edge]) -> dict[str, float]:
    """Each hop's median connect round trip round `order`, the closing hop last, by its name `src->dst`."""
    return {f"{a}->{b}": edges[a, b].rtt_ms for a, b in itertools.pairwise((*order, order[0]))}


@dataclass(frozen=True, slots=True, kw_only=True)
class Ring:
    """A cycle in ring order, head first, its modelled lap and each hop's cost, the closing hop last."""

    order: tuple[str, ...]
    cost_ms: float
    hops_ms: tuple[float, ...]


@dataclass(frozen=True, slots=True, kw_only=True)
class Spare:
    """The spare and its modelled lap in each ring position it could take, in ring order."""

    name: str
    laps_ms: tuple[float, ...]

    @property
    def worst_ms(self) -> float:
        """Its dearest substitution."""
        return max(self.laps_ms)


def ceiling_refusal(ceiling_ms: float, *, smoke: bool) -> str | None:
    """Why a ring may not take the hop ceiling `ceiling_ms`, None when it may: a smoke ring takes up to
    SMOKE_MAX_HOP_MS, and every other ring, measured or serving, no more than MAX_HOP_MS."""
    limit = SMOKE_MAX_HOP_MS if smoke else MAX_HOP_MS
    if ceiling_ms <= limit:
        return None
    ring = "a smoke ring's" if smoke else "a ring's that is not a smoke ring (--smoke)"
    return f"--max-hop-ms {ceiling_ms:g} is past {ring} hop ceiling of {limit:g} ms"


def closing_cost_ms(edge: Edge | None, ceiling_ms: float = MAX_HOP_MS) -> float | None:
    """The closing hop's cost, its one-way latency, or None when the edge is missing, its round trip over the hop
    ceiling `ceiling_ms`, lossy, unreachable or stalled, which bars it as a wide hop too."""
    if edge is None or edge.lossy or edge.unreachable or edge.stalled or edge.rtt_ms > ceiling_ms:
        return None
    return edge.rtt_ms / 2


def _frame_ms(frame_bytes: int, mbit_s: float) -> float:
    """The frame's bytes at `mbit_s`, in ms."""
    return frame_bytes * 8 / (mbit_s * 1e6) * 1e3


def wide_cost_ms(edge: Edge | None, frame_bytes: int, ceiling_ms: float = MAX_HOP_MS) -> float | None:
    """A wide hop's cost, one-way latency plus the frame's slowest delivery the run's readings give: its mean delivery
    (`Edge.mean_delivery_ms`), or its bytes over the burst's median rate where the edge holds no mean, and its bytes at
    the slowest rate a ring survey or a lap measured (`Edge.own_mbit_s`), whichever is longer; None when the edge
    cannot close the ring either or no burst measured it."""
    if closing_cost_ms(edge, ceiling_ms) is None or edge is None or edge.mbit_s is None:
        return None
    frame_ms = edge.mean_delivery_ms if edge.mean_delivery_ms is not None else _frame_ms(frame_bytes, edge.mbit_s)
    # why: a burst's own rate is its median frame's, which its mean delivery already prices
    if edge.own_mbit_s is not None and edge.own_from != "burst":
        frame_ms = max(frame_ms, _frame_ms(frame_bytes, edge.own_mbit_s))
    return edge.rtt_ms / 2 + frame_ms


def hop_costs(
    order: Sequence[str], edges: Mapping[tuple[str, str], Edge], frame_bytes: int, ceiling_ms: float = MAX_HOP_MS
) -> list[float] | None:
    """Each hop's cost round `order`, the closing hop last, or None when a hop cannot carry what it must."""
    wide = [wide_cost_ms(edges.get(pair), frame_bytes, ceiling_ms) for pair in itertools.pairwise(order)]
    hops = [*wide, closing_cost_ms(edges.get((order[-1], order[0])), ceiling_ms)]
    return None if None in hops else [hop for hop in hops if hop is not None]


def share_refusal(networks: Mapping[str, int], stages: int) -> str | None:
    """Why boxes in these networks, by network with each one's count, can't hold a ring of `stages`: one network holds
    more than half the stages, rounded down, since the chooser drops every hop inside one network, or the boxes left
    once each network is held to that share can't fill the ring, as two networks can't close an odd one. None when
    they can."""
    share = stages // 2
    if over := sorted(name for name, count in networks.items() if count > share):
        named = ", ".join(f"{networks[name]} on {name}" for name in over)
        return f"refused: {named}, over the {share} of one network a {stages}-stage ring holds; rent at most {share}"
    if (room := sum(min(count, share) for count in networks.values())) < stages:
        return f"refused: these networks hold {room} of a {stages}-stage ring's stages; rent in more networks"
    return None


def crossing(edges: Mapping[tuple[str, str], Edge], network_of: Mapping[str, str]) -> dict[tuple[str, str], Edge]:
    """The edges whose two ends sit in two known networks (`network_of`, by host); an edge inside one network, or from
    or to a host of no known network, carries no hop, wide or closing."""
    return {
        (a, b): edge
        for (a, b), edge in edges.items()
        if a in network_of and b in network_of and network_of[a] != network_of[b]
    }


def apart(edges: Mapping[tuple[str, str], Edge], providers: Mapping[str, str]) -> dict[tuple[str, str], Edge]:
    """The edges with a vast box at one end or both (`providers`, each host's kind under the alternation rule); an edge
    between two cloud boxes, or from or to a host of no known kind, carries no hop, wide or closing, so a vast box sits
    between every two cloud boxes."""
    return {
        (a, b): edge
        for (a, b), edge in edges.items()
        if a in providers and b in providers and VAST in (providers[a], providers[b])
    }


def alternating(  # noqa: PLR0913  # why: the hosts, edges and frame, the ring's size, sites and bar, its networks, rule and seats
    hosts: Sequence[str],
    edges: Mapping[tuple[str, str], Edge],
    size: int,
    frame_bytes: int,
    site_of: Mapping[str, str],
    bar: Bar = DEFAULT_BAR,
    *,
    network_of: Mapping[str, str],
    providers: Mapping[str, str],
    body: str | None = None,
    head: str | None = None,
) -> Ring | None:
    """The alternation rule's ring of `size` hosts within `bar`, or None when no ring passes the per-edge rules, the
    bar and the rule: at most one host of each site (`site_of`, by host), the two ends of every hop in two networks
    (`network_of`, by host), a vast box between every two cloud boxes, each host's kind (vast, gcp or aws) the cloud
    whose organisation announces its address or else its provider (`providers`), and of those rings the one with the
    fewest AWS boxes, then the most cloud boxes, then the lowest lap. With `body`, only rings that seat that host
    between the head and the tail; with `head`, only rings that start at that host; None when a seat is no host, or the
    head shares the body's site."""
    if size < (MIN_RING if body is None else MIN_BODY_RING) or (body is not None and body not in hosts):
        return None
    if head is not None and (
        head not in hosts or (body is not None and site_of.get(head, head) == site_of.get(body, body))
    ):
        return None
    edges = apart(crossing(edges, network_of), providers)
    cap = bar.ceiling_ms
    wide = {pair: ms for pair, edge in edges.items() if (ms := wide_cost_ms(edge, frame_bytes, cap)) is not None}
    close = {pair: ms for pair, edge in edges.items() if (ms := closing_cost_ms(edge, cap)) is not None}
    trips = {pair: edge.rtt_ms for pair, edge in edges.items()}
    found = alternation.cheapest(
        hosts,
        wide,
        close,
        size,
        site_of=site_of,
        providers=providers,
        round_trips=trips,
        mean_ms=bar.mean_ms,
        body=body,
        head=head,
    )
    hops = hop_costs(found[1], edges, frame_bytes, cap) if found else None
    return Ring(order=found[1], cost_ms=sum(hops), hops_ms=tuple(hops)) if found and hops else None


def seat_refusal(
    body: str | None,
    head: str | None,
    candidates: Sequence[str],
    excluded: Mapping[str, list[str]],
    hosts: Collection[str],
    stages: int,
    *,
    cluster_of: Mapping[str, str],
) -> str | None:
    """Why the seats an operator fixes (`choose --body` and `--head`) can't be held, in the form of a refusal the
    operator acts on, or None: a ring of `stages` has no stage between its head and its tail, whatever the body's name;
    a seat's name is no candidate, or the candidate is excluded or has no host check (not among `hosts`), in the same
    words for both seats; the head is the body's candidate, which sits between the head and the tail; or the head
    stands in the body's cluster (`cluster_of`, by candidate, `sites.clusters`), of which a ring seats one place."""
    if body is not None and stages < MIN_BODY_RING:
        return (
            f"refused: --body {body} needs a stage between the head and the tail, which a {stages}-stage ring lacks; "
            "choose without --body"
        )
    pick = f"name one of {', '.join(hosts)}" if hosts else "run check again, since no candidate can be chosen"
    for option, name in ((option, name) for option, name in (("--body", body), ("--head", head)) if name is not None):
        if name not in candidates:
            return f"refused: {option} {name} names no candidate of this run; {pick}"
        if name not in hosts:
            why = "; ".join(excluded.get(name, ["it has no host check"]))
            return f"refused: {option} {name} can't be chosen ({why}); {pick}, or clear what keeps it out"
    if head is not None and head == body:
        return f"refused: --head {head} is also --body, which sits between the head and the tail; name another head"
    if head is not None and body is not None and cluster_of[head] == cluster_of[body]:
        return (
            f"refused: --head {head} shares a cluster ({cluster_of[head]}) with --body {body}, and a ring seats one "
            "place a cluster; name a head in another cluster"
        )
    return None


def spare(  # noqa: PLR0913  # why: the ring, hosts, edges and frame, the sites and ceiling, and the networks and rule
    ring: Ring,
    hosts: Sequence[str],
    edges: Mapping[tuple[str, str], Edge],
    frame_bytes: int,
    site_of: Mapping[str, str],
    ceiling_ms: float = MAX_HOP_MS,
    *,
    network_of: Mapping[str, str],
    providers: Mapping[str, str] | None = None,
) -> Spare | None:
    """The host outside every ring member's site that can take each ring position, in a network apart from both its
    neighbours' there (`network_of`, by host), the one whose dearest substitution is cheapest, the lower name first
    at one cost; None when no host can take them all. With `providers`, each host's kind under the alternation rule,
    a cloud box takes no position beside a cloud box, so only a vast box stands in for every stage of a ring that
    holds one."""
    edges = crossing(edges, network_of)
    if providers is not None:
        edges = apart(edges, providers)
    taken = {site_of.get(host, host) for host in ring.order}
    best: Spare | None = None
    for host in sorted(hosts):
        if site_of.get(host, host) in taken:
            continue
        laps: list[float] = []
        for position in range(len(ring.order)):
            order = (*ring.order[:position], host, *ring.order[position + 1 :])
            hops = hop_costs(order, edges, frame_bytes, ceiling_ms)
            if hops is None:
                break
            laps.append(sum(hops))
        if len(laps) == len(ring.order) and (best is None or max(laps) < best.worst_ms):
            best = Spare(name=host, laps_ms=tuple(laps))
    return best


def judge_lap(lap_ms: Sequence[float], expected_ms: float | None) -> list[str]:
    """Why a lap does not match what its edges predict, after its warm-up: no prediction, no lap timed, a median over
    LAP_MEDIAN_FACTOR times the prediction plus LAP_SLACK_MS, or halves whose medians drifted apart by more than the
    larger of LAP_DRIFT_MS and LAP_DRIFT_SHARE of the prediction. Its spread is recorded, never judged: a lap crosses
    every hop, each with rare spikes, so no hop's p95 bounds the sum's."""
    if expected_ms is None:
        return ["no modelled lap this way"]
    kept = list(lap_ms[LAP_WARMUP:])
    if not kept:
        return [f"no lap past the first {LAP_WARMUP}"]
    problems: list[str] = []
    median = statistics.median(kept)
    if median > LAP_MEDIAN_FACTOR * expected_ms + LAP_SLACK_MS:
        problems.append(f"median {median:.2f} ms against {expected_ms:.2f} ms the edges predict")
    if len(kept) >= 2 * LAP_WARMUP:
        first, second = statistics.median(kept[: len(kept) // 2]), statistics.median(kept[len(kept) // 2 :])
        if abs(second - first) > max(LAP_DRIFT_MS, LAP_DRIFT_SHARE * expected_ms):
            problems.append(f"drifted from {first:.2f} to {second:.2f} ms between the lap's halves")
    return problems


def slow_hop(mean_ms: float, modelled_ms: float) -> bool:
    """Whether a hop's frames, at a mean delivery of `mean_ms` in a lap, took longer than LAP_MEDIAN_FACTOR times the
    delivery modelled for it, `modelled_ms`, plus HOP_SLACK_MS."""
    return mean_ms > LAP_MEDIAN_FACTOR * modelled_ms + HOP_SLACK_MS


def slow_hops(delivered: Mapping[str, tuple[float, float]]) -> list[str]:
    """Each hop, by its name `src->dst` with its frames' mean delivery in a lap and its modelled delivery in ms, that
    is slow (`slow_hop`), as `src->dst at M ms a frame against N ms modelled`."""
    return [
        f"{hop} at {mean:.2f} ms a frame against {modelled:.2f} ms modelled"
        for hop, (mean, modelled) in delivered.items()
        if slow_hop(mean, modelled)
    ]


def healthy(median_ms: float | None, failed: int, slow: int, qualified_ms: float) -> bool:
    """A hop passes the gate when no connect failed, at most GATE_MAX_SLOW waited on a resent SYN, and its median is
    at most GATE_FACTOR times the median it qualified with."""
    return failed == 0 and slow <= GATE_MAX_SLOW and median_ms is not None and median_ms <= GATE_FACTOR * qualified_ms
