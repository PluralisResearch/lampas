"""The alternating ring's choice against every ring enumerated whole, on small pools of vast, GCP and AWS boxes. A ring
passes when no two cloud boxes are neighbours, its closing hop included, every hop runs between two networks, it holds
at most one box a site, its body seat, when named, between its head and its tail, its head, when named, first, its
hops' mean round trip is within the pool's bar, and each hop can carry what it must: a frame on every hop but the
closing one, which needs only its round trip. Rings rank by the fewest AWS boxes, then the most cloud boxes, then the
lowest lap. Frames are 125,000 bytes, one megabit, so a frame's time on an edge is 1,000 over its rate in Mbit/s, in
ms.
"""

import itertools
from collections.abc import Sequence
from dataclasses import dataclass

import pytest
from hypothesis import given
from hypothesis import strategies as st

from pluralis.cli.placement.alternation import compositions
from pluralis.cli.placement.choice import Bar, Edge, alternating, closing_cost_ms, wide_cost_ms

FRAME = 125_000


@dataclass(frozen=True, slots=True, kw_only=True)
class Pool:
    """A small pool: each host's provider, network and site, the measured edges, the ring's size, its body seat, its
    head and its mean hop bar."""

    providers: dict[str, str]
    network_of: dict[str, str]
    site_of: dict[str, str]
    edges: dict[tuple[str, str], Edge]
    size: int
    body: str | None
    head: str | None
    mean_ms: float


@st.composite
def pools(draw: st.DrawFn) -> Pool:
    """Three or four vast hosts, each its own network but the first two sometimes one AS, and the second and third
    sometimes one site; up to two GCP boxes in Google's network and two AWS boxes in Amazon's; each directed edge
    lossy, unmeasured by a burst, or carrying frames at 250, 500 or 1,000 Mbit/s, at a round trip of 0.5 to 20 ms, so
    every cost and sum is exact in binary; a ring of three to five, which with four vast boxes can split into two
    cycles; a body seat half the time; a head other than the body half the time; and a mean hop bar of 4, 8 or 15 ms,
    so some rings that rank first by lap miss it."""
    vast = [f"v{n}" for n in range(draw(st.integers(3, 4)))]
    gcp = [f"g{n}" for n in range(draw(st.integers(0, 2)))]
    aws = [f"a{n}" for n in range(draw(st.integers(0, 2)))]
    hosts = [*vast, *gcp, *aws]
    providers = dict.fromkeys(vast, "vast") | dict.fromkeys(gcp, "gcp") | dict.fromkeys(aws, "aws")
    network_of = {host: host for host in vast} | dict.fromkeys(gcp, "google") | dict.fromkeys(aws, "amazon")
    if len(vast) > 1 and draw(st.booleans()):
        network_of["v1"] = "v0"
    site_of = {host: host for host in hosts}
    if draw(st.booleans()):  # why: the third vast host is the one that can share
        site_of["v2"] = "v1"
    edge = st.builds(
        Edge,
        rtt_ms=st.integers(1, 40).map(lambda half: half / 2),
        retransmits=st.sampled_from([0, 0, 0, 2]),
        mbit_s=st.sampled_from([None, 250.0, 500.0, 1000.0]),
        jitter_ms=st.just(0.1),
    )
    edges = {pair: draw(edge) for pair in itertools.permutations(hosts, 2)}
    size = draw(st.integers(3, min(5, len(hosts))))
    body = draw(st.sampled_from(hosts)) if draw(st.booleans()) else None  # why: a body needs three
    head = draw(st.sampled_from([host for host in hosts if host != body])) if draw(st.booleans()) else None
    mean_ms = draw(st.sampled_from([4.0, 8.0, 15.0]))
    return Pool(
        providers=providers,
        network_of=network_of,
        site_of=site_of,
        edges=edges,
        size=size,
        body=body,
        head=head,
        mean_ms=mean_ms,
    )


def rank(order: Sequence[str], pool: Pool) -> tuple[int, int, float] | None:
    """A ring's rank, its AWS boxes, its cloud boxes negated and its lap in ms, or None when it breaks a rule."""
    hops = [*itertools.pairwise(order), (order[-1], order[0])]
    cloud = [pool.providers[host] != "vast" for host in order]
    costs = [wide_cost_ms(pool.edges.get(pair), FRAME) for pair in hops[:-1]]
    costs.append(closing_cost_ms(pool.edges.get(hops[-1])))
    broken = (
        len({pool.site_of[host] for host in order}) < len(order)
        or (pool.body is not None and pool.body not in order[1:-1])
        or (pool.head is not None and order[0] != pool.head)
        or any(cloud[n] and cloud[n - 1] for n in range(len(order)))
        or any(pool.network_of[a] == pool.network_of[b] for a, b in hops)
        or None in costs
        or sum(pool.edges[pair].rtt_ms for pair in hops) > pool.mean_ms * len(order)
    )
    if broken:
        return None
    aws = sum(pool.providers[host] == "aws" for host in order)
    return aws, -sum(cloud), sum(cost for cost in costs if cost is not None)


def best(pool: Pool) -> tuple[int, int, float] | None:
    """The best rank of every ring of the pool's size, enumerated whole: every order grown one box at a time, an order
    dropped once its last two boxes can't carry a frame between them, since no ring holds it."""
    ranks: list[tuple[int, int, float]] = []
    grown: list[tuple[str, ...]] = [(host,) for host in pool.providers]
    while grown:
        order = grown.pop()
        if len(order) == pool.size and (found := rank(order, pool)) is not None:
            ranks.append(found)
        elif len(order) < pool.size:
            nexts = (host for host in pool.providers if host not in order)
            grown += [(*order, host) for host in nexts if wide_cost_ms(pool.edges.get((order[-1], host)), FRAME)]
    return min(ranks, default=None)


@pytest.mark.model
@pytest.mark.assertion("PLACE-37")
@pytest.mark.assertion("PLACE-38")
@given(pool=pools())
def test_the_alternating_choice_ranks_first_among_every_ring_enumerated_whole(pool):
    """The ring the alternation rule chooses passes every rule and ranks exactly as the best ring of its size does,
    and it chooses none exactly when no ring passes. A choice that let two cloud boxes meet, ran a hop inside one
    network, seated two boxes of a site, started anywhere but a named head or ranked rings before holding them to the
    mean breaks a rule; one that took an AWS box where vast and GCP boxes filled the ring, or a vast-to-vast hop where
    a GCP box fitted, or a dearer ring of the same kinds, ranks below the best."""
    expected = best(pool)

    ring = alternating(
        list(pool.providers),
        pool.edges,
        pool.size,
        FRAME,
        pool.site_of,
        Bar(mean_ms=pool.mean_ms),
        network_of=pool.network_of,
        body=pool.body,
        head=pool.head,
        providers=pool.providers,
    )

    found = rank(ring.order, pool) if ring else None
    assert found == expected
    assert ring is None or (found is not None and ring.cost_ms == found[2])


@pytest.mark.unit
@pytest.mark.assertion("PLACE-37")
@pytest.mark.parametrize(
    ("vast", "gcp", "aws", "expected"),
    [
        pytest.param(3, 2, 2, [(2, 0), (2, 1), (2, 2)], id="gcp-fills-both-cloud-seats-first"),
        pytest.param(4, 1, 2, [(1, 0), (2, 1), (1, 1), (2, 2)], id="a-vast-to-vast-hop-before-an-aws-box"),
        pytest.param(3, 1, 2, [(2, 1), (2, 2)], id="aws-only-when-vast-and-gcp-cannot-fill"),
        pytest.param(5, 0, 0, [(0, 0)], id="all-vast"),
        pytest.param(2, 3, 3, [], id="no-ring-on-two-vast-sites"),
    ],
)
def test_a_five_stage_rings_compositions_come_in_the_rules_order(vast, gcp, aws, expected):
    """The (cloud boxes, AWS boxes) a five-stage ring may take from these sites, in the order tried: every composition
    without an AWS box first, and among one count of AWS boxes the most cloud boxes first, never more than two, since
    three would put two cloud boxes side by side, and never fewer vast boxes than the sites hold. An order that tried
    AWS first would rent it where vast and GCP filled the ring; one that capped nothing would try rings the sites
    can't hold."""
    tried = [(c.clouds, c.aws) for c in compositions(5, vast=vast, gcp=gcp, aws=aws)]

    assert tried == expected


@pytest.mark.unit
@pytest.mark.assertion("PLACE-37")
def test_two_tight_pairs_of_vast_hosts_join_into_one_ring():
    """Four vast hosts in two pairs, a1 and a2 at a 1 ms round trip, b1 and b2 at 1 ms, the pairs 20 ms apart, every
    edge at 1,000 Mbit/s: the four-stage ring crosses between the pairs twice and laps 0.5 + 0.5 + 10 + 10 ms one way
    plus 1 ms of frame on each of its three wide hops, 24 ms. The program's first solution is the two pairs as two
    cycles of 5 ms in all; a choice that never cut them would return no ring, or two rings."""
    hosts = ("a1", "a2", "b1", "b2")
    edges = {
        (a, b): Edge(rtt_ms=1.0 if a[0] == b[0] else 20.0, mbit_s=1000.0, jitter_ms=0.1)
        for a, b in itertools.permutations(hosts, 2)
    }
    apart = {host: host for host in hosts}

    ring = alternating(hosts, edges, 4, FRAME, apart, network_of=apart, providers=dict.fromkeys(hosts, "vast"))

    assert ring is not None
    assert (sorted(ring.order), ring.cost_ms) == (list(hosts), 24.0)
