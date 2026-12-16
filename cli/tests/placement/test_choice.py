"""Ring placement's choice and its judgements, on hand-written edges and on the edges the V4 Flash ring's second
placement window measured. Frames here are 125,000 bytes, one megabit, so a frame's time on an edge is 1,000 over the
edge's rate in Mbit/s, in ms: 1 ms at 1,000 Mbit/s, 2.5 ms at 400. A wide hop costs half its round trip plus that, a
closing hop half its round trip.

The base edges: a -> b and b -> c at a 2 ms round trip and 1,000 Mbit/s (each 1 + 1 = 2 ms wide, 1 ms closing),
c -> a at 2 ms and 400 Mbit/s (3.5 ms wide, 1 ms closing), and a second ring a -> d -> c at a 10 ms round trip and
1,000 Mbit/s (6 ms wide each, 5 ms closing). Ring a, b, c laps 2 + 2 + 1 = 5 ms; its other heads lap 6.5 (b first:
2 + 3.5 + 1; c first: 3.5 + 2 + 1). Ring a, d, c laps 6 + 6 + 1 = 13 ms. No other edge exists. The plain choice is
the exact choose's (`walk.cheapest`), each host a node of one card on its own host unless a case says otherwise, and
with no model, so no first-token budget, except in the two properties at the end, which time their pools on the
first-token model's rings.
"""

import dataclasses
import itertools
import math
from collections import Counter
from collections.abc import Mapping, Sequence

import pytest
from hypothesis import given
from hypothesis import strategies as st
from msgspec import structs

from pluralis.cli.lines import PLACE_COMMAND
from pluralis.cli.placement import first_token, walk
from pluralis.cli.placement.choice import (
    DEFAULT_BAR,
    Bar,
    Edge,
    Ring,
    healthy,
    judge_lap,
    share_refusal,
    spare,
)
from pluralis.cli.placement.edges import measured_edges
from pluralis.cli.placement.frame import frame_sizes
from pluralis.cli.placement.localized import localized
from pluralis.cli.placement.records import Burst, BurstEdge, Probe, Visit
from pluralis.cli.placement.seed_records import Candidate
from pluralis.cli.placement.sites import barred, net24, site_of
from pluralis.engine.plugins.deepseek_v4.config import FLASH_0731_ID, PRO_0813_ID
from pluralis.engine.plugins.mimo_v2.config import MIMO_V26_PRO_RL_ID

FRAME = 125_000
BASE = {
    ("a", "b"): Edge(rtt_ms=2.0, mbit_s=1000.0, jitter_ms=0.1),
    ("b", "c"): Edge(rtt_ms=2.0, mbit_s=1000.0, jitter_ms=0.1),
    ("c", "a"): Edge(rtt_ms=2.0, mbit_s=400.0, jitter_ms=0.1),
    ("a", "d"): Edge(rtt_ms=10.0, mbit_s=1000.0, jitter_ms=0.1),
    ("d", "c"): Edge(rtt_ms=10.0, mbit_s=1000.0, jitter_ms=0.1),
}
HOSTS = ("a", "b", "c", "d")
# why: each host its own network, so the adjacency rule leaves every ring the other rules pass
APART = {host: host for host in ("a", "b", "c", "d", "e", "f02", "f03", "f05", "f07", "f08")}


def choose(  # noqa: PLR0913  # why: the hosts, edges and size, and each rule a case may change
    hosts: Sequence[str],
    edges: Mapping[tuple[str, str], Edge],
    size: int,
    *,
    frame: int = FRAME,
    host_of: Mapping[str, str] | None = None,
    network_of: Mapping[str, str] = APART,
    bar: Bar = DEFAULT_BAR,
    head: str | None = None,
    body: str | None = None,
) -> Ring | None:
    """The exact choose's ring over `hosts` as `place choose` builds its pool: each host a node of one card on the host
    `host_of` names, its own by default, and in the network `network_of` names, a host of no known network left out;
    None when it seats none."""
    nodes = {
        name: walk.Node(host=(host_of or {}).get(name, name), network=network_of[name])
        for name in hosts
        if name in network_of
    }
    pool = walk.pool_of(nodes, edges, frame, bar.ceiling_ms)
    found = walk.cheapest(pool, size, bar=bar, model_id=None, head=head, body=body)
    return (
        Ring(order=found.order, cost_ms=found.lap_ms, hops_ms=found.hops_ms)
        if isinstance(found, walk.Seated)
        else None
    )


def one_host(pairs: Sequence[tuple[str, str]]) -> dict[str, str]:
    """Each host of `pairs` on one shared host."""
    return {host: "shared" for pair in pairs for host in pair}


@pytest.mark.unit
@pytest.mark.assertion("PLACE-1")
@pytest.mark.parametrize(
    ("changed", "same_host", "expected_order", "expected_ms"),
    [
        pytest.param({}, (), ("a", "b", "c"), 5.0, id="lowest-lap-with-the-frame-off-the-closing-hop"),
        pytest.param(
            {("b", "c"): Edge(rtt_ms=14.0, mbit_s=1000.0, jitter_ms=0.1)},
            (),
            ("a", "b", "c"),
            11.0,
            id="lowest-total-over-a-smaller-worst-hop",
        ),
        pytest.param(
            {
                ("a", "d"): Edge(rtt_ms=2.0, mbit_s=1000.0),
                ("b", "c"): Edge(rtt_ms=2.0, mbit_s=100.0, mean_delivery_ms=22.0),
                ("d", "c"): Edge(rtt_ms=2.0, mbit_s=50.0, mean_delivery_ms=20.0),
                ("c", "a"): Edge(rtt_ms=2.0),
            },
            (),
            ("a", "d", "c"),
            24.0,
            id="a-mean-12-ms-over-its-median-loses-to-a-median-10-ms-slower",
        ),
        pytest.param(
            {pair: Edge(rtt_ms=2.0) for pair in (("a", "b"), ("b", "c"))},
            (),
            ("a", "d", "c"),
            13.0,
            id="two-unburst-edges-leave-no-closing-hop-for-one",
        ),
        pytest.param(
            {("b", "c"): Edge(rtt_ms=2.0, retransmits=2, mbit_s=1000.0, jitter_ms=0.1)},
            (),
            ("a", "d", "c"),
            13.0,
            id="lossy-edge-carries-nothing",
        ),
        pytest.param(
            {("b", "c"): Edge(rtt_ms=2.0, unreachable=True, mbit_s=1000.0, jitter_ms=0.1)},
            (),
            ("a", "d", "c"),
            13.0,
            id="unreachable-direction-carries-nothing",
        ),
        pytest.param(
            {("b", "c"): Edge(rtt_ms=52.0, mbit_s=1000.0, jitter_ms=0.1), ("a", "d"): None},
            (),
            None,
            None,
            id="only-ring-crosses-the-hop-ceiling",
        ),
        pytest.param(
            {
                ("a", "b"): Edge(rtt_ms=20.0, mbit_s=1000.0, jitter_ms=0.1),
                ("b", "c"): Edge(rtt_ms=20.0, mbit_s=1000.0, jitter_ms=0.1),
                ("c", "a"): Edge(rtt_ms=6.0, mbit_s=100.0, jitter_ms=0.1),
                ("a", "d"): Edge(rtt_ms=18.0, mbit_s=300.0, jitter_ms=0.1),
                ("d", "c"): Edge(rtt_ms=18.0, mbit_s=300.0, jitter_ms=0.1),
            },
            (),
            ("a", "d", "c"),
            83 / 3,
            id="a-dearer-ring-within-the-mean",
        ),
        pytest.param({}, (("a", "b"),), ("a", "d", "c"), 13.0, id="no-hop-joins-one-host"),
        pytest.param({("c", "a"): None}, (), None, None, id="no-ring-passes"),
    ],
)
def test_choice_takes_the_lowest_lap_over_edges_that_can_carry_each_hop(
    changed, same_host, expected_order, expected_ms
):
    """The ring is the cycle with the lowest summed lap, head first, each wide hop able to carry a frame and the
    closing hop the plan: a choice by the worst hop (INTELLECT-1's) picks a, d, c at 13 ms over a, b, c at 11; a
    frame charged on the closing hop costs a, b, c 7.5; each wide hop's frame costs its mean delivery, so d -> c at
    50 Mbit/s, its frames averaging their 20 ms median, takes a, d, c at 24 ms (2 + 21 + 1) over b -> c at 100 Mbit/s,
    its frames averaging 22 ms, 12 over its median, where the median's prices would take a, b, c at 14 (2 + 11 + 1),
    c -> a closing both unburst; a lossy, unreachable or over-the-ceiling edge taken, or a and b on one host side by
    side, puts a ring through a hop that stalls or inside one machine (b -> c at a 52 ms round trip would close a, b,
    c at 30).
    Where a, b, c laps 25 ms at a 15.33 ms mean hop, over the 15 ms bar, the ring is a, d, c at 27.67 ms and a 14 ms
    mean (9 + 3.33 + 9 + 3.33 + 3 at 300 Mbit/s, c -> a closing both), so a choice that refused the lowest lap and
    looked no further would seat no ring."""
    edges = {pair: edge for pair, edge in (BASE | changed).items() if edge is not None}

    ring = choose(HOSTS, edges, 3, host_of=one_host(same_host))

    assert (ring.order if ring else None) == expected_order
    assert (ring.cost_ms if ring else None) == (pytest.approx(expected_ms, abs=1e-9) if expected_ms else None)


@pytest.mark.unit
@pytest.mark.assertion("PLACE-28")
@pytest.mark.parametrize(
    ("hosts", "body", "changed", "same_host", "expected"),
    [
        pytest.param(HOSTS, "b", {}, (), (("a", "b", "c"), 5.0), id="the-cheapest-ring-seats-it-already"),
        pytest.param(HOSTS, "a", {}, (), (("c", "a", "b"), 6.5), id="a-dearer-rotation-seats-it"),
        pytest.param(HOSTS, "d", {}, (), (("a", "d", "c"), 13.0), id="a-cheaper-ring-leaves-it-out"),
        pytest.param(HOSTS, "a", {}, (("a", "b"),), (("c", "a", "d"), 14.5), id="its-host-mate-stays-out"),
        pytest.param(
            HOSTS,
            "a",
            {("c", "a"): Edge(rtt_ms=2.0)},
            (),
            None,
            id="no-ring-seats-it-between-head-and-tail",
        ),
        pytest.param(("a", "b", "c"), "d", {}, (), None, id="a-host-outside-the-candidates"),
    ],
)
def test_a_fixed_body_seat_keeps_only_rings_that_seat_its_host_between_head_and_tail(
    hosts, body, changed, same_host, expected
):
    """b already sits between a and c in the cheapest ring, at 5 ms. a heads that ring, so seated as the body it takes
    the cheapest ring with a between head and tail, c, a, b at 6.5 ms (3.5 + 2 + 1), and not b, c, a, which laps the
    same with a at the tail. d sits in no ring as cheap as a, b, c, so seated it takes a, d, c at 13 ms (6 + 6 + 1).
    With b on a's host, b stays out and a's ring is c, a, d at 14.5 ms (3.5 + 6 + 5), the only one left with a in the
    middle. With c -> a never burst every ring with a in the middle needs c -> a as a wide hop, so none passes,
    where without the seat a, b, c closes on it at 5 ms; and d, measured but no candidate, seats nothing, where a, d, c
    would lap 13 ms. A choice that ignored the seat would put the box the run hunted for at the head; one that let it
    end the path would put it at the tail; one that only kept it off the ends would leave it out of the ring; one that
    let a host-mate stand beside it would seat the mate or fail on it; one that seated a host it wasn't given would
    place a box the operator excluded."""
    edges = {pair: edge for pair, edge in (BASE | changed).items() if edge is not None}

    ring = choose(hosts, edges, 3, host_of=one_host(same_host), body=body)

    assert ((ring.order, ring.cost_ms) if ring else None) == (
        (expected[0], pytest.approx(expected[1], abs=1e-9)) if expected else None
    )


@pytest.mark.unit
@pytest.mark.assertion("PLACE-38")
@pytest.mark.parametrize(
    ("hosts", "head", "body", "same_host", "expected"),
    [
        pytest.param(HOSTS, "b", None, (), (("b", "c", "a"), 6.5), id="a-dearer-rotation-starts-at-it"),
        pytest.param(HOSTS, "c", None, (("b", "c"),), (("c", "a", "d"), 14.5), id="its-host-mate-stays-out"),
        pytest.param(("a", "b", "c"), "d", None, (), None, id="a-host-outside-the-candidates"),
        pytest.param(HOSTS, "a", "b", (("a", "b"),), None, id="on-the-bodys-host-in-three-places"),
    ],
)
def test_a_fixed_head_keeps_only_rings_that_start_at_its_host(hosts, head, body, same_host, expected):
    """a, b, c laps 5 ms from a; started at b it laps 6.5 (2 + 3.5 + 1). With b on c's host, the cheapest ring is
    a, d, c at 13 ms, and the only one that starts at c without b is c, a, d at 14.5 (3.5 + 6 + 5). d, measured but no
    candidate, starts nothing, where d, c, a would lap 14.5; and a head on the body's host leaves no three-place ring,
    where every place neighbours the other two. A choice that searched every start would take the cheaper rotation;
    one that let a host-mate stand beside the head would fail on it or seat the mate; one that seated a host it wasn't
    given would place a box the operator excluded; one that held both seats on one host side by side would run a hop
    inside one machine."""
    ring = choose(hosts, BASE, 3, host_of=one_host(same_host), head=head, body=body)

    assert ((ring.order, ring.cost_ms) if ring else None) == (
        (expected[0], pytest.approx(expected[1], abs=1e-9)) if expected else None
    )


@pytest.mark.unit
@pytest.mark.assertion("PLACE-1")
def test_a_smoke_rings_raised_ceiling_lets_a_hop_past_the_bar_close_the_ring():
    """With the hop ceiling at 60 ms of round trip, as a smoke ring may take it, and the mean raised with it, b -> c at
    52 ms carries its frame, so the ring a, b, c closes at 30 ms (2 + 27 + 1), where the 25 ms ceiling passes no ring
    (the row only-ring-crosses-the-hop-ceiling). A choice that ignored the seed's ceiling would place no smoke ring the
    bar refuses."""
    changed = {("b", "c"): Edge(rtt_ms=52.0, mbit_s=1000.0, jitter_ms=0.1), ("a", "d"): None}
    edges = {pair: edge for pair, edge in (BASE | changed).items() if edge is not None}

    ring = choose(HOSTS, edges, 3, bar=Bar(mean_ms=60.0, ceiling_ms=60.0))

    assert (ring.order if ring else None, ring.cost_ms if ring else None) == (("a", "b", "c"), pytest.approx(30.0))


# why: a and b 20 ms apart, and c and d, with no hop between the two pairs
PAIRS = {
    pair: Edge(rtt_ms=20.0, mbit_s=1000.0, jitter_ms=0.1) for pair in (("a", "b"), ("b", "a"), ("c", "d"), ("d", "c"))
}


@pytest.mark.unit
@pytest.mark.assertion("PLACE-1")
@pytest.mark.parametrize(
    ("edges", "why"),
    [
        pytest.param(
            PAIRS,
            (
                "no 4-stage ring seats the boxes held with each hop between two hosts and two networks, no hop over "
                "25 ms, one place a cluster (a vast host, a /24 network or a cloud zone) and no network in more than "
                f"2 places; run {PLACE_COMMAND} add for boxes in other clusters and networks"
            ),
            id="two-pairs-with-no-hop-between-them",
        ),
    ],
)
def test_a_choice_that_seats_no_ring_names_the_rule_that_binds(edges, why):
    """Four places over a, b, c and d at the 15 ms mean bar seat no ring when only a and b, and c and d, are joined,
    20 ms apart, and none seats at any mean, since every ring of four needs a hop between the pairs, so the refusal
    names the count. Without the mean bar the cheapest walk is the pairs' two smaller rings at 80 ms of round trip: a
    choose that read a walk in parts as a ring would name the mean bar and send the operator to boxes nearer the
    others."""
    nodes = {name: walk.Node(host=name, network=name) for name in ("a", "b", "c", "d")}
    pool = walk.pool_of(nodes, edges, FRAME, DEFAULT_BAR.ceiling_ms)

    found = walk.cheapest(pool, 4, bar=DEFAULT_BAR, model_id=None)

    assert (found.why if isinstance(found, walk.Refused) else found) == why


CYCLE = (("a", "b"), ("b", "c"), ("c", "a"))
# why: a burst row whose receiver's message was refused holds no count, summary or delivery of its own
REFUSED_RECEIVER = dict.fromkeys(
    ("logged", "frames", "read_ms_p50", "read_ms_p95", "mbit_s_p50", "mean_delivery_ms", "slowest_delivery_ms")
)


@pytest.mark.unit
@pytest.mark.assertion("PLACE-1")
@pytest.mark.parametrize(
    ("closing", "kept", "expected"),
    [
        pytest.param(
            {"mean_delivery_ms": 3.0, "slowest_delivery_ms": 3.5},
            {},
            (("a", "b", "c"), 5.0),
            id="every-frame-within-1-s",
        ),
        pytest.param({"mean_delivery_ms": 47.1, "slowest_delivery_ms": 1203.4}, {}, None, id="a-frame-over-1-s"),
        pytest.param(
            {}, {"mean_delivery_ms": 47.1, "slowest_delivery_ms": 1203.4}, None, id="a-frame-over-1-s-in-a-kept-burst"
        ),
        pytest.param(
            {"logged": 17, "frames": 13, "problem": "the receiver logged 17 of 30 frames sent"},
            {},
            None,
            id="a-burst-closed-before-its-receiver-logged-every-frame",
        ),
        pytest.param(
            REFUSED_RECEIVER
            | {"sent": 7, "sender_error": "timed out", "problem": "the sender stopped after 7 frames sent: timed out"},
            {},
            None,
            id="a-sender-that-stopped-short-beside-a-refused-receiver",
        ),
        pytest.param(
            {"sender_error": "ECONNRESET", "mean_delivery_ms": None, "slowest_delivery_ms": None}
            | {"problem": "the sender stopped after 30 frames sent: ECONNRESET"},
            {},
            None,
            id="a-sender-that-failed-after-every-frame-its-receiver-logged",
        ),
        pytest.param(
            REFUSED_RECEIVER
            | {"connected": False, "sent": 0, "sender_error": "ECONNREFUSED"}
            | {"problem": "the sender never connected: ECONNREFUSED"},
            {},
            None,
            id="a-sender-that-never-connected-beside-a-refused-receiver",
        ),
    ],
)
def test_a_stalled_or_closed_burst_carries_no_hop_wide_or_closing(closing, kept, expected):
    """a, b and c sit 2 ms apart and burst at 1,000 Mbit/s, each frame in 1 ms, with c -> a's burst as `closing`
    changes it, and in a burst kept before it, which bursts the cycle again, as `kept` changes it; the one cycle runs
    a -> b -> c -> a, so every ring takes c -> a, closing a, b, c or as a wide hop of either other rotation. At a 3 ms
    mean c -> a closes a, b, c at 5 ms (2 + 2 + 1). One frame at 1,203 ms in either burst, a burst closed after 17 of
    its 30 frames, or a sender that names an error, having stopped after 7 or never connected beside a refused receiver
    or failed after its 30th frame beside a receiver that logged all 30, bars c -> a both ways, so no ring seats. A
    choice that priced the stall at its 47.1 ms mean, barred it as a wide hop alone or priced a pair by its newest
    burst would close the ring on a path that waits out a retransmission timeout, and one that read a closed or stopped
    burst as unmeasured would close it on a path that drops its connection."""
    visits = [
        Visit(
            src=a,
            dst=b,
            round=1,
            refused=None,
            samples_ms=[2.0] * 3,
            failures=[],
            warmup_ms=[],
            requested=3,
            loadavg=[],
        )
        for a, b in CYCLE
    ]
    probe = Probe(inputs={}, problems=[], connects=3, pause_s=0.0, listeners={}, visits=visits)
    rows = [
        BurstEdge(
            src=a,
            dst=b,
            connected=True,
            sent=30,
            logged=30,
            frames=26,
            read_ms_p50=1.0,
            read_ms_p95=1.0,
            mbit_s_p50=1000.0,
            problem=None,
            mean_delivery_ms=1.0,
            slowest_delivery_ms=1.2,
        )
        for a, b in CYCLE
    ]
    burst = Burst(inputs={}, problems=[], frame_bytes=FRAME, period_s=0.5, frames=30, edges=rows, copies={})
    earlier = structs.replace(burst, edges=[*rows[:-1], structs.replace(rows[-1], **kept)])
    burst = structs.replace(burst, edges=[*rows[:-1], structs.replace(rows[-1], **closing)])
    hosts = ("a", "b", "c")

    ring = choose(hosts, measured_edges(probe, burst, [earlier]), 3)

    assert ((ring.order, ring.cost_ms) if ring else None) == (
        (expected[0], pytest.approx(expected[1])) if expected else None
    )


# why: every directed edge the V4 Flash ring's second placement window measured on hosts in Sofia, Prague and Belgrade:
# (src, dst, median connect round trip in ms, burst rate in Mbit/s, p95 minus median delivery in ms)
W2 = [
    ("f02", "f03", 2.4185, 910.9, 0.061),
    ("f03", "f02", 2.4185, 904.1, 0.174),
    ("f07", "f08", 10.6695, 850.8, 0.261),
    ("f08", "f07", 10.6695, 895.3, 0.11),
    ("f03", "f08", 9.6715, 768.6, 0.087),
    ("f08", "f03", 9.6715, 915.1, 0.084),
    ("f05", "f07", 38.928, 1822.8, 0.054),
    ("f07", "f05", 38.928, 2393.4, 0.276),
    ("f02", "f08", 16.092, 249.1, 1.27),
    ("f08", "f02", 16.092, 858.7, 12.814),
    ("f03", "f05", 22.195, 2832.5, 0.16),
    ("f05", "f03", 22.195, 2938.2, 0.239),
    ("f02", "f07", 2.7665, 899.9, 0.119),
    ("f07", "f02", 2.7665, 881.3, 0.397),
    ("f05", "f08", 16.171, 848.5, 0.069),
    ("f08", "f05", 16.171, 109.1, 0.431),
    ("f02", "f05", 32.8735, 148.0, 0.195),
    ("f05", "f02", 32.8735, 890.8, 0.13),
    ("f03", "f07", 3.019, 1859.4, 0.171),
    ("f07", "f03", 3.019, 2651.3, 0.294),
]


@pytest.mark.unit
@pytest.mark.assertion("PLACE-1")
def test_choice_on_a_recorded_window_takes_the_ring_the_flash_run_measured():
    """On the five Sofia, Prague and Belgrade hosts window w2 measured, at V4 Flash's 196,859-byte frame, the choice
    is f07, f03, f02 at 6.438 ms, the ring the Flash run on the previous harness qualified and measured: f07 -> f03
    at 1.5095 + 196,859 x 8 / 2,651.3 Mbit/s = 2.1035 ms, f03 -> f02 at 1.20925 + 1.74192 = 2.95117 ms, and f02 ->
    f07 closing at 1.38325 ms. A port that dropped an edge or misread a rate would choose another ring or cost it
    otherwise."""
    edges = {(a, b): Edge(rtt_ms=rtt, mbit_s=rate, jitter_ms=spread) for a, b, rtt, rate, spread in W2}
    hosts = sorted({a for a, *_ in W2})

    ring = choose(hosts, edges, 3, frame=196_859)

    assert ring is not None
    assert ring.order == ("f07", "f03", "f02")
    assert ring.cost_ms == pytest.approx(6.43792, abs=1e-5)


# why: four hosts and three four-stage cycles over these edges, no other: a, b, c, d at 7 ms (2 + 2 + 2 + 1, d -> a
# closing at 1 ms, where as a wide hop at 400 Mbit/s it would cost 3.5); a, b, d, c at 19 (2 + 6 + 6 + 5, c -> a
# closing at 5 ms, 7.5 wide); a, c, b, d at 21 (7 + 7 + 6 + 1). Any other head of a cycle costs more
NETWORK_EDGES = {
    ("a", "b"): Edge(rtt_ms=2.0, mbit_s=1000.0, jitter_ms=0.1),
    ("b", "c"): Edge(rtt_ms=2.0, mbit_s=1000.0, jitter_ms=0.1),
    ("c", "d"): Edge(rtt_ms=2.0, mbit_s=1000.0, jitter_ms=0.1),
    ("d", "a"): Edge(rtt_ms=2.0, mbit_s=400.0, jitter_ms=0.1),
    ("b", "d"): Edge(rtt_ms=10.0, mbit_s=1000.0, jitter_ms=0.1),
    ("d", "c"): Edge(rtt_ms=10.0, mbit_s=1000.0, jitter_ms=0.1),
    ("c", "a"): Edge(rtt_ms=10.0, mbit_s=400.0, jitter_ms=0.1),
    ("a", "c"): Edge(rtt_ms=12.0, mbit_s=1000.0, jitter_ms=0.1),
    ("c", "b"): Edge(rtt_ms=12.0, mbit_s=1000.0, jitter_ms=0.1),
}


@pytest.mark.unit
@pytest.mark.assertion("PLACE-19")
@pytest.mark.parametrize(
    ("network_of", "expected_order", "expected_ms"),
    [
        pytest.param(APART, ("a", "b", "c", "d"), 7.0, id="every-host-its-own-network"),
        pytest.param(APART | {"c": "a"}, ("a", "b", "c", "d"), 7.0, id="one-network-with-a-stage-between"),
        pytest.param(APART | {"b": "a"}, ("a", "c", "b", "d"), 21.0, id="lowest-lap-puts-one-network-side-by-side"),
        pytest.param(APART | {"d": "a"}, ("a", "b", "d", "c"), 19.0, id="closing-hop-inside-one-network"),
        pytest.param(APART | {"b": "a", "d": "a"}, None, None, id="no-order-keeps-one-network-apart"),
        pytest.param({"a": "a", "b": "b", "c": "c"}, None, None, id="a-host-of-no-known-network"),
    ],
)
def test_no_hop_of_the_ring_stays_inside_one_network(network_of, expected_order, expected_ms):
    """Over NETWORK_EDGES at four stages, the ring is the cheapest cycle whose every hop, the closing one included,
    joins two networks: a and c in one network still lap a, b, c, d at 7 ms, b sitting between them; a and b in one
    network take a, c, b, d at 21, the only cycle that never puts them side by side; d and a in one network, joined
    only by the 7 ms ring's closing hop, take a, b, d, c at 19; a, b and d in one network, or d in none known, leave
    no ring. A choice that judged only the wide hops would close a, b, c, d inside one network, and one that barred a
    network's second member outright would refuse the 7 ms ring two AWS boxes a stage apart can run."""
    hosts = ("a", "b", "c", "d")

    ring = choose(hosts, NETWORK_EDGES, 4, network_of=network_of)

    assert (ring.order if ring else None) == expected_order
    assert (ring.cost_ms if ring else None) == (pytest.approx(expected_ms, abs=1e-9) if expected_ms else None)


SPARE_EDGES = BASE | {
    (x, y): Edge(rtt_ms=rtt, mbit_s=1000.0, jitter_ms=0.1)
    for spare_host, rtt in (("d", 10.0), ("e", 4.0))
    for member in ("a", "b", "c")
    for x, y in ((spare_host, member), (member, spare_host))
}


@pytest.mark.unit
@pytest.mark.assertion("PLACE-2")
@pytest.mark.parametrize(
    ("changed", "shared", "network_of", "expected"),
    [
        pytest.param({}, (), APART, ("e", (7.0, 7.0, 7.0)), id="cheapest-worst-substitution"),
        pytest.param({}, (("e", "b"),), APART, ("d", (13.0, 13.0, 13.0)), id="never-on-a-ring-members-site"),
        pytest.param({}, (), APART | {"e": "b"}, ("d", (13.0, 13.0, 13.0)), id="never-beside-its-own-network"),
        pytest.param({("e", "b"): None}, (), APART, ("d", (13.0, 13.0, 13.0)), id="must-take-every-position"),
        pytest.param({("e", "b"): None, ("d", "b"): None}, (), APART, None, id="none-takes-every-position"),
    ],
)
def test_spare_can_take_any_stage_of_the_ring_at_the_lowest_worst_lap(changed, shared, network_of, expected):
    """With ring a, b, c chosen at 5 ms, the spare is the host that can stand in for each stage: e, 2 ms one way from
    each member, laps 3 + 2 + 2, 3 + 3 + 1 and 2 + 3 + 2 = 7 ms in the three positions; d, 5 ms from each, laps 6 +
    2 + 5, 6 + 6 + 1 and 2 + 6 + 5 = 13 ms. A spare on a member's site would put two stages in one datacenter; e in
    b's network would sit beside b standing in for a or c, a hop inside one network; and a spare that cannot reach b
    cannot head the ring, so the run that loses a would have no stand-in."""
    edges = {pair: edge for pair, edge in (SPARE_EDGES | changed).items() if edge is not None}
    hosts = ("a", "b", "c", "d", "e")
    sites = {host: host for host in hosts} | {host: "shared" for pair in shared for host in pair}
    ring = choose(hosts, edges, 3, host_of=sites, network_of=network_of)
    assert ring is not None

    chosen = spare(ring, hosts, edges, FRAME, sites, network_of=network_of)

    assert ring.order == ("a", "b", "c")
    assert (chosen.name, chosen.laps_ms) == expected if chosen else expected is None


def candidate(name: str, *, host_id: int | None, address: str, instance_id: str | int | None = 7001) -> Candidate:
    """A rented candidate on vast host `host_id` at public `address`, a cloud box when `instance_id` names one."""
    return Candidate(
        name=name,
        label=f"erfan-place-0a1b2c3d-{name}",
        offer_id=None,
        instance_id=instance_id,
        host_id=host_id,
        machine_id=None,
        location="Testland, XX",
        listed_ip=address,
        usd_per_hour=0.1,
        usd_per_download_gb=0.001,
        state="answering",
        public_ip=address,
    )


@pytest.mark.unit
@pytest.mark.assertion("PLACE-2")
@pytest.mark.parametrize(
    ("first", "second", "same"),
    [
        pytest.param((11, "192.31.196.1"), (11, "192.31.196.2"), True, id="one-vast-host-on-one-24-one-site"),
        pytest.param((11, "192.31.196.1"), (11, "192.52.193.1"), False, id="one-vast-host-on-two-24s-two-sites"),
        pytest.param((11, "192.31.196.1"), (12, "192.31.196.2"), False, id="two-vast-hosts-on-one-24-two-sites"),
        pytest.param((None, "192.31.196.1"), (None, "192.31.196.2"), False, id="two-cloud-boxes-on-one-24-two-sites"),
    ],
)
def test_a_site_is_one_vast_hosts_boxes_on_one_public_24(first, second, same):
    """A vast box's site is its host on its public /24, so two boxes of one host on one /24 share a site, and a host's
    boxes on two /24s, two hosts on one /24, and two cloud boxes, each a site of its own, don't. A site keyed by the
    /24 alone would make two hosts of one provider one site, and one keyed by the host alone would take a host's boxes
    behind two /24s, whose measured hops differ, for one site's interchangeable cards."""
    cloud = ("aws:us-east-1:i-0a1b2c3d4e5f60718", "aws:us-east-1:i-0f9e8d7c6b5a40312")
    boxes = [
        candidate(name, host_id=host_id, address=address, instance_id=cloud[n] if host_id is None else 7001 + n)
        for n, (name, (host_id, address)) in enumerate((("a", first), ("b", second)))
    ]

    assert (site_of(boxes[0]) == site_of(boxes[1])) is same


@pytest.mark.unit
@pytest.mark.assertion("PLACE-2")
@pytest.mark.parametrize(
    ("address", "expected"),
    [
        pytest.param("192.31.196.77", "192.31.196.0/24", id="public"),
        pytest.param("10.1.2.3", None, id="private-says-nothing-of-the-site"),
        pytest.param("2001:4860::1", None, id="ipv6-has-no-24"),
    ],
)
def test_net24_names_only_a_public_ipv4_network(address, expected):
    """A private address joins nothing: two boxes behind one provider's 10.x NAT are not one site by that alone."""
    assert net24(address) == expected


GOOGLE = {"as 15169", "org google llc, us"}
AMAZON = {"as 14618", "org amazon.com, inc., us"}
CLOUD_POOL = [*(f"g{n}" for n in range(1, 6)), *(f"a{n}" for n in range(1, 6))]


@pytest.mark.unit
@pytest.mark.assertion("PLACE-39")
@pytest.mark.parametrize(
    ("networks", "keys", "expected"),
    [
        pytest.param({"g1": GOOGLE, "g2": GOOGLE}, {}, 0, id="two-gcp-boxes"),
        pytest.param(
            {"v1": AMAZON, "a1": AMAZON}, {"v1": {"machine 1"}}, 0, id="a-vast-host-on-amazon-and-an-aws-box"
        ),
        pytest.param(
            {"v1": {"as 64496"}, "v2": {"as 64496"}},
            {"v1": {"machine 1"}, "v2": {"machine 2"}},
            0,
            id="two-vast-hosts-in-one-network",
        ),
        pytest.param(
            {"v1": {"as 64496"}, "v2": {"as 64497"}},
            {"v1": {"host 11"}, "v2": {"host 11"}},
            0,
            id="two-boxes-of-one-vast-host",
        ),
        pytest.param(
            {"v1": {"as 64496"}, "v2": {"as 64497"}},
            {"v1": {"host 11"}, "v2": {"host 12"}},
            2,
            id="two-vast-hosts-on-one-24",
        ),
        pytest.param({"v1": {"as 64496"}, "g1": GOOGLE}, {"v1": {"machine 1"}}, 2, id="a-vast-host-and-a-gcp-box"),
        pytest.param({"g1": GOOGLE}, {"x": {"machine 3"}}, 2, id="a-host-of-no-known-network"),
        pytest.param(
            {"g1": {"as 64496"}, "g2": {"org example, xx"}, "g3": {"as 64496", "org example, xx"}},
            {},
            2,
            id="a-network-joined-only-through-a-third-host",
        ),
        pytest.param(
            {"v1": {"as 64496"}, "v2": {"as 64497"}}
            | dict.fromkeys(CLOUD_POOL[:5], GOOGLE)
            | dict.fromkeys(CLOUD_POOL[5:], AMAZON),
            {"v1": {"machine 1"}, "v2": {"machine 2"}},
            92,
            id="2-vast-5-gcp-5-aws-92-of-132",
        ),
    ],
)
def test_only_pairs_that_can_carry_a_hop_are_probed_and_burst(networks, keys, expected):
    """The directed pairs the probe times and the burst runs, out of every pair: none between two boxes of one cloud,
    nor between an AWS box and a vast host Amazon announces, nor two vast hosts in one network, nor two boxes of one
    vast host; two vast hosts on one /24, a vast host and a cloud box, a host of no known network, and two hosts a
    network joins only through a third, both ways; and in the plan's pool of 2 vast, 5 GCP and 5 AWS candidates, the
    132 directed pairs less the 40 inside GCP or AWS. A rule that timed two hosts no hop can join spends the pool's
    box-hours on edges no ring uses; one that dropped a pair it can't prove barred, such as two hosts joined only
    through a third, which `choose --exclude` can drop, would refuse a hop the full probe admits."""
    hosts = sorted({*networks, *keys})

    timed = sum(not barred(a, b, networks, keys) for a, b in itertools.permutations(hosts, 2))

    assert timed == expected


@pytest.mark.unit
@pytest.mark.assertion("PLACE-3")
@pytest.mark.parametrize(
    ("model", "drafts", "stages", "verify_bytes", "plan_bytes"),
    [
        pytest.param(FLASH_0731_ID, 5, 3, 197_241, 380, id="flash-k5-three-stages"),
        pytest.param(FLASH_0731_ID, 3, 3, 131_691, 366, id="flash-k3-three-stages"),
        pytest.param(FLASH_0731_ID, 5, 4, 197_317, 380, id="flash-k5-four-stages"),
        pytest.param(MIMO_V26_PRO_RL_ID, 7, 8, 197_734, 394, id="mimo-k7-eight-stages"),
    ],
)
def test_frame_sizes_come_from_the_models_positions_and_the_frame_header(
    model, drafts, stages, verify_bytes, plan_bytes
):
    """V4 Flash's verify frame at K drafts is K + 1 positions of four hyper-connection streams of 4,096 bf16 values
    (196,608 bytes at K = 5, 131,072 at K = 3), the 14-byte prefix and the largest canonical header (619 bytes with two
    stamps, 695 with three, 605 at K = 3, by an independent sorted, compact json.dumps of the same header, whose row
    starts six digits in, at the served 262,144 positions less its own, and marks every position's taps); MiMo's at
    K = 7 is 8 positions of a hidden row and a running sum of DFlash's taps, 6,144 bf16 values each (196,608 bytes),
    behind a header of 1,112 bytes with seven stamps and the `taps` tensor's descriptor; the plan frame is the prefix
    and its header alone. A burst sized from `dim` without the streams, at K positions, without the header, or from
    MiMo's hidden rows without its taps would understate every hop's drain."""
    sizes = frame_sizes(model, drafts, stages)

    assert (sizes.verify_bytes, sizes.plan_bytes) == (verify_bytes, plan_bytes)


@pytest.mark.unit
@pytest.mark.assertion("PLACE-4")
@pytest.mark.parametrize(
    ("laps", "expected"),
    [
        pytest.param([50.0] * 4 + [10.0] * 12, [], id="on-model-after-the-warm-up"),
        pytest.param([10.0] * 4 + [22.5] * 12, ["median"], id="median-over-the-model"),
        pytest.param([10.0] * 4 + [10.0] * 6 + [21.0] * 6, ["drifted"], id="halves-drifted"),
        pytest.param([10.0] * 4 + [10.0] * 6 + [19.0] * 6, [], id="halves-within-the-drift"),
        pytest.param([10.0] * 4, ["no"], id="no-lap-past-the-warm-up"),
    ],
)
def test_lap_judgement_refuses_a_ring_slower_than_its_edges_or_moving(laps, expected):
    """Against a 10 ms model a lap passes at a median of at most 1.2 x 10 + 10 = 22 ms, with its halves' medians
    within the larger of 10 ms and 1 ms: a median of 22.5 is latency no edge showed; halves at 10 and 21 ms (a median
    of 15.5) are a network that moved during the lap, and 10 and 19 are not; the four warm-up laps never count, so
    warm-up laps of 50 ms pass and a lap of warm-up only has nothing to judge."""
    problems = judge_lap(laps, 10.0)

    assert [problem.split()[0] for problem in problems] == expected


@pytest.mark.unit
@pytest.mark.assertion("PLACE-5")
@pytest.mark.parametrize(
    ("median_ms", "failed", "slow", "expected"),
    [
        pytest.param(3.0, 0, 0, True, id="at-twice-the-qualified-median"),
        pytest.param(3.1, 0, 0, False, id="over-twice-the-qualified-median"),
        pytest.param(1.5, 1, 0, False, id="one-failed-connect"),
        pytest.param(1.5, 0, 1, True, id="one-resent-syn"),
        pytest.param(1.5, 0, 2, False, id="two-resent-syns"),
        pytest.param(None, 0, 0, False, id="no-connect-measured"),
    ],
)
def test_gate_passes_a_hop_only_while_it_looks_as_it_qualified(median_ms, failed, slow, expected):
    """A hop qualified at a 1.5 ms median passes the gate up to 3 ms, with no failed connect and one resent SYN at
    most: the Sofia head's link that lost a fifth of its packets for half an hour showed connects of a second or more
    and medians five times their qualified ones, and a pass through it measured the loss."""
    assert healthy(median_ms, failed, slow, 1.5) is expected


# why: the wide hops a qualify's two laps time round the ring h, x, a, b, y, c, forward then back from the head, each
# its sender then its receiver
LAPPED = ("hx", "xa", "ab", "by", "yc", "hc", "cy", "yb", "ba", "ax")


@pytest.mark.unit
@pytest.mark.assertion("PLACE-49")
@pytest.mark.parametrize(
    ("slow", "found"),
    [
        pytest.param({"hx", "ax"}, {"x": ["in"], "m": ["in"]}, id="two-clean-boxes-time-it-slow-in"),
        pytest.param({"hx", "xa"}, {"x": ["in", "out"], "m": ["in", "out"]}, id="slow-in-and-out"),
        pytest.param({"hx"}, {}, id="one-hop-whose-path-may-hold-it"),
        pytest.param({"hx", "ax", "ba"}, {}, id="a-box-timing-it-slow-elsewhere-too"),
        pytest.param({"hx", "ax", "by", "cy"}, {}, id="two-places-of-one-site-slow-in"),
    ],
)
def test_a_lap_pins_a_fault_on_a_box_two_boxes_clean_elsewhere_time_alone_of_its_site(slow, found):
    """x and y sit on one site, host 11's /24, and m, outside the ring, on x's machine. Two hops into x from h and a,
    each clean on every other hop, pin x's link in, and m's with it, as 76ba's first qualify did c15's; slow in and
    out, as a719's gate saw c14, both sides. One slow hop pins nothing, since its path alone may hold the fault; nor
    does a hop from a box slow on another hop too; nor do two places of one site each slow in, the site's shared
    uplink loaded, as 169f's part 2 saw. A rule that counted hops and not boxes, took any box as a witness, or pinned
    a site's places one by one would refuse machines no fault of their own slowed."""
    # why: each box's vast host, public address and machine; a site needs a globally routed /24, which the
    # documentation ranges aren't
    boxes = {
        "h": (1, "192.52.193.1", 21),
        "a": (2, "192.52.193.2", 22),
        "b": (3, "192.52.193.3", 23),
        "c": (4, "192.52.193.4", 24),
        "x": (11, "192.31.196.1", 31),
        "y": (11, "192.31.196.2", 32),
        "m": (11, "192.31.196.3", 31),
    }
    candidates = [
        structs.replace(candidate(name, host_id=host, address=address, instance_id=None), machine_id=machine)
        for name, (host, address, machine) in boxes.items()
    ]

    pinned = localized({(hop[0], hop[1]): hop in slow for hop in LAPPED}, candidates)

    assert {box: sorted(sides) for box, sides in pinned.items()} == found


@pytest.mark.unit
@pytest.mark.assertion("PLACE-27")
@pytest.mark.parametrize(
    ("networks", "stages", "refusal"),
    [
        pytest.param({"aws": 2, "vast 1": 1, "vast 2": 1}, 3, "refused: 2 on aws, over the 1", id="past-half"),
        pytest.param({"aws": 1, "gcp": 1}, 3, "refused: these networks hold 2 of", id="odd-on-two"),
        pytest.param({"aws": 1, "gcp": 1, "vast 1": 1}, 3, "passes", id="odd-on-three"),
        pytest.param({"aws": 2, "gcp": 2}, 4, "passes", id="even-on-two"),
    ],
)
def test_the_share_count_refuses_networks_that_cannot_hold_the_ring(networks, stages, refusal):
    """A ring of L stages holds at most L // 2 boxes of one network, since the chooser drops every hop inside one, so
    two AWS boxes in a 3-stage ring are refused, and so are one AWS and one GCP box for it, which two networks can't
    close; three networks hold a 3-stage ring, and two networks of two each a 4-stage one. A count that let a network
    past half rents boxes no ring can place; one that refused an even ring on two networks turns away a ring that
    alternates them."""
    assert (share_refusal(networks, stages) or "passes").startswith(refusal)


def _shared_ttft_s(model: str, pool: walk.Pool, order: Sequence[str]) -> float:
    """The first-token model's p95 TTFT of `order` over `pool` in s, each hop at half its round trip and each wide
    hop's chunk on its stream, at most its site's listed uplink shared by the wide hops out of the site's nodes, a
    node naming no site its own."""
    hops = [*itertools.pairwise(order), (order[-1], order[0])]
    site = {name: node.site or name for name, node in pool.nodes.items()}
    sending = Counter(site[a] for a, _ in hops[:-1])
    bounds = first_token.bounds(model)
    assert bounds is not None
    spans = []
    for a, b in hops[:-1]:
        stream, uplink = pool.hops[a, b].stream_mbit_s or math.inf, pool.nodes[a].uplink_mbit_s
        spans.append(bounds.span_ms(stream if uplink is None else min(stream, uplink / sending[site[a]])))
    found = first_token.ttft_s(model, [pool.hops[hop].rtt_ms / 2 for hop in hops], spans)
    assert found is not None
    return found


def _lowest_lap(model: str, pool: walk.Pool, places: int, bar: Bar) -> float | None:
    """The lowest lap of every order of `places` over the pool's nodes, enumerated whole, that keeps the rules: no two
    neighbours, the closing pair included, on one host or in one network; one place a cluster, a node naming none a
    cluster of its own, whatever cards it holds; each host and network within half the places; every hop within the
    ceiling and the hops' round trips within the mean; every hop but the closing one wide; and the first-token
    model's p95 TTFT within the budget in that order."""
    half, rings = places // 2, list[tuple[float, tuple[str, ...]]]()
    cluster = {name: node.cluster or name for name, node in pool.nodes.items()}

    def fits(order: tuple[str, ...], name: str) -> bool:
        node, last = pool.nodes[name], pool.nodes[order[-1]]
        hop = pool.hops.get((order[-1], name))
        return (
            node.host != last.host
            and node.network != last.network
            and hop is not None
            and hop.wide_ms is not None
            and hop.rtt_ms <= bar.ceiling_ms
            and all(cluster[n] != cluster[name] for n in order)
            and sum(pool.nodes[n].host == node.host for n in order) < half
            and sum(pool.nodes[n].network == node.network for n in order) < half
        )

    grown = [(name,) for name in pool.nodes]
    while grown:
        order = grown.pop()
        if len(order) < places:
            grown += [(*order, name) for name in pool.nodes if fits(order, name)]
            continue
        hops = [*itertools.pairwise(order), (order[-1], order[0])]
        head, tail = pool.nodes[order[0]], pool.nodes[order[-1]]
        closing = pool.hops.get(hops[-1])
        if closing is None or closing.rtt_ms > bar.ceiling_ms or head.host == tail.host:
            continue
        if head.network == tail.network or sum(pool.hops[h].rtt_ms for h in hops) > bar.mean_ms * places:
            continue
        rings.append((sum(pool.hops[h].wide_ms or 0.0 for h in hops[:-1]) + closing.closing_ms, order))
    budget = first_token.budget_s(model)
    assert budget is not None
    return next((lap for lap, order in sorted(rings) if _shared_ttft_s(model, pool, order) <= budget), None)


# why: a listed uplink 1.5 times the model's one-hop floor shares out below it at a second wide hop, one 2.5 times it
# at a third, and one 20 or 80 times it never on these pools' rings
UPLINK_FLOORS = (1.5, 2.5, 20.0, 80.0)


@st.composite
def small_pools(draw: st.DrawFn) -> tuple[str, walk.Pool]:
    """A pool timed on V4 Flash's 3 stages over 3 to 5 nodes with 1 to 3 cards each, or on MiMo's 8 over 8 with 2 or 3,
    enough clusters for its rings to compete in order: each node on a host and in a network of its own, MiMo's in one
    of two networks by turn so that a whole enumeration of its orders stays small, with a listed uplink UPLINK_FLOORS
    times the model's floor, the first with two cards and none listed; but from the third node on, one in four stands
    on the second's site, on its host and network and sharing its uplink, as its own readings split a fill from its
    scout, and of the rest one in four is on the second's host and, on Flash, one in four in its network; each
    directed hop at a round trip of 1 to 24 ms, wide
    nine times in ten at 0.3 to 6 ms past its one-way latency, its stream within 1 Mbit/s of the model's floor one time
    in six, else 1.5 to 8 times it."""
    model = draw(st.sampled_from([FLASH_0731_ID, MIMO_V26_PRO_RL_ID]))
    flash = model == FLASH_0731_ID
    count = draw(st.integers(3, 5)) if flash else 8
    floor = first_token.floor_mbit_s(model)
    assert floor is not None

    def shared(own: str, other: str, n: int) -> str:
        return other if n >= 2 and not draw(st.integers(0, 3)) else own

    nodes: dict[str, walk.Node] = {}
    for n in range(count):
        cards = 2 if n == 0 else draw(st.integers(1 if flash else 2, 3))
        if n >= 2 and not draw(st.integers(0, 3)):
            nodes[f"s{n}"] = dataclasses.replace(nodes["s1"], cards=cards, site="s1")
            continue
        nodes[f"s{n}"] = walk.Node(
            host=shared(f"h{n}", "h1", n),
            network=shared(f"n{n}", "n1", n) if flash else f"n{n % 2}",
            cards=cards,
            uplink_mbit_s=None if n == 0 else floor * draw(st.sampled_from(UPLINK_FLOORS)),
        )
    hops: dict[tuple[str, str], walk.Hop] = {}
    for pair in itertools.permutations(nodes, 2):
        rtt = draw(st.floats(1.0, 24.0))
        wide = rtt / 2 + draw(st.floats(0.3, 6.0)) if draw(st.integers(0, 9)) else None
        near = not draw(st.integers(0, 5))
        stream = draw(st.floats(floor - 1.0, floor + 1.0) if near else st.floats(1.5 * floor, 8.0 * floor))
        hops[pair] = walk.Hop(rtt_ms=rtt, closing_ms=rtt / 2, wide_ms=wide, stream_mbit_s=stream)
    return model, walk.Pool(nodes=nodes, hops=hops)


@pytest.mark.model
@pytest.mark.assertion("PLACE-1")
@pytest.mark.assertion("PLACE-45")
@given(drawn=small_pools())
def test_the_exact_choose_laps_as_low_as_every_order_enumerated_whole(drawn):
    """On small pools with several cards a site, the exact choose's lap equals the lowest lap of every order meeting
    the rules with its p95 TTFT within the budget in that order, and it seats none exactly when no order does. A cut
    that dropped a feasible walk, a walk judged by one order of its hops, a node taking a second place for its cards,
    or a floor that dropped a hop one place admits would seat a dearer ring, a ring that breaks the rules, or none."""
    model, pool = drawn
    places = first_token.stages(model)
    assert places is not None

    found = walk.cheapest(pool, places, bar=Bar(), model_id=model)

    expected = _lowest_lap(model, pool, places, Bar())
    assert (found.lap_ms if isinstance(found, walk.Seated) else None) == (
        pytest.approx(expected, abs=1e-6) if expected is not None else None
    )


@st.composite
def cycles(draw: st.DrawFn) -> tuple[str, walk.Pool, tuple[str, ...]]:
    """One ring's hops alone, on V4 Flash's 3 places, MiMo's 8 or Pro's 11: each node its own host and network with
    one card and a listed uplink of 300 to 8,400 Mbit/s, each hop round the cycle at a round trip of 0.5 to 25 ms, a
    frame 0.3 to 6 ms past its one-way latency and a stream of 60 to 3,000 Mbit/s."""
    model = draw(st.sampled_from([FLASH_0731_ID, MIMO_V26_PRO_RL_ID, PRO_0813_ID]))
    places = first_token.stages(model)
    assert places is not None
    order = tuple(f"s{n}" for n in range(places))
    nodes = {name: walk.Node(host=name, network=name, uplink_mbit_s=draw(st.floats(300.0, 8400.0))) for name in order}
    hops: dict[tuple[str, str], walk.Hop] = {}
    for pair in [*itertools.pairwise(order), (order[-1], order[0])]:
        rtt = draw(st.floats(0.5, 25.0))
        wide = rtt / 2 + draw(st.floats(0.3, 6.0))
        hops[pair] = walk.Hop(
            rtt_ms=rtt, closing_ms=rtt / 2, wide_ms=wide, stream_mbit_s=draw(st.floats(60.0, 3000.0))
        )
    return model, walk.Pool(nodes=nodes, hops=hops), order


@pytest.mark.model
@pytest.mark.assertion("PLACE-45")
@given(drawn=cycles())
def test_no_bound_row_refuses_a_ring_the_first_token_budget_allows(drawn):
    """Over one cycle's hops alone, the exact choose seats the cheapest of its rotations whose p95 TTFT the first-token
    model puts within the budget, and none when no rotation is within it. A window, stage or hop bound that exceeded
    the simulation, or a floor above the stream one rotation needs, would refuse a rotation the budget allows."""
    model, pool, order = drawn
    bar = Bar(mean_ms=25.0, ceiling_ms=25.0)
    rotations = [(*order[n:], *order[:n]) for n in range(len(order))]
    budget = first_token.budget_s(model)
    assert budget is not None

    found = walk.cheapest(pool, len(order), bar=bar, model_id=model)

    allowed = [
        sum(pool.hops[hop].wide_ms or 0.0 for hop in itertools.pairwise(turn))
        + pool.hops[turn[-1], turn[0]].closing_ms
        for turn in rotations
        if _shared_ttft_s(model, pool, turn) <= budget
    ]
    assert (found.lap_ms if isinstance(found, walk.Seated) else None) == (
        pytest.approx(min(allowed), abs=1e-6) if allowed else None
    )
