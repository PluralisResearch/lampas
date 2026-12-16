"""The burst's batches (`placement.colouring`) over the directed edges a placement bursts. Two bounds set the fewest
batches any schedule needs: a box with d edges is in d batches, and a batch over m boxes holds at most m // 2 edges.
"""

import itertools
from collections import Counter

import pytest
from hypothesis import given
from hypothesis import strategies as st

from pluralis.cli.placement.colouring import batches

type Edge = tuple[str, str]


def complete(count: int) -> list[Edge]:
    """Every directed pair among `count` candidates, as a pool within the cap and with nothing lossy bursts them."""
    return list(itertools.permutations([f"c{n:02d}" for n in range(1, count + 1)], 2))


VAST, GCP, AWS = ("v1", "v2"), tuple(f"g{n}" for n in range(1, 6)), tuple(f"a{n}" for n in range(1, 6))
# why: the plan's mixed pool once pairs inside one network are skipped: every pair but those inside GCP or inside AWS
MIXED = [
    edge
    for edge in itertools.permutations(VAST + GCP + AWS, 2)
    if not (set(edge) <= set(GCP) or set(edge) <= set(AWS))
]
BOXES = tuple(f"b{n}" for n in range(1, 9))


@pytest.mark.unit
@pytest.mark.assertion("PLACE-40")
@pytest.mark.parametrize(
    ("edges", "expected"),
    [
        pytest.param(complete(23), 46, id="23-candidates-46-batches-where-greedy-packing-took-54"),
        pytest.param(complete(24), 46, id="24-candidates-46"),
        pytest.param(complete(4), 6, id="4-candidates-6"),
        pytest.param(MIXED, 22, id="2-vast-5-gcp-5-aws-no-pair-inside-a-cloud-22"),
        pytest.param([("a", "b"), ("b", "c"), ("c", "a")], 3, id="a-one-way-cycle-3"),
    ],
)
def test_the_bursts_run_in_the_fewest_batches_the_bounds_allow(edges, expected):
    """Every edge in exactly one batch, no box in two edges of a batch, and the bound in batches: 23 candidates send
    506 edges, at most 11 a batch, so 46, where greedy packing took 54; 24 and 4 candidates put 46 and 6 edges at each
    box; in the mixed pool a vast box sends and takes 22; three boxes hold one edge a batch. A packing above the bound
    rents every candidate for a burst window more, 65 s a batch; one that put a box in two edges of a batch measures
    two bursts sharing its link."""
    found = batches(edges)

    assert sorted(edge for batch in found for edge in batch) == sorted(edges)
    assert all(len({box for edge in batch for box in edge}) == 2 * len(batch) for batch in found)
    assert len(found) == expected


@pytest.mark.unit
@pytest.mark.assertion("PLACE-40")
@given(st.sets(st.sampled_from(list(itertools.permutations(BOXES, 2)))))
def test_any_usable_edges_split_into_batches_no_box_twice_within_the_pairs_bound(edges):
    """Over any directed edges among eight boxes: every edge in exactly one batch, no batch holding a box twice, and
    at most twice one more batch than the most pairs at one box, Misra and Gries's bound on the pairs' colouring with
    each colour run both ways. A colouring that dropped or repeated an edge leaves a hop unmeasured or bursts it twice;
    one that opened colours past the bound rents the pool for windows the pairs' colouring never needs."""
    pairs = Counter(box for pair in {frozenset(edge) for edge in edges} for box in pair)

    found = batches(edges)

    assert sorted(edge for batch in found for edge in batch) == sorted(edges)
    assert all(len({box for edge in batch for box in edge}) == 2 * len(batch) for batch in found)
    assert len(found) <= 2 * (max(pairs.values(), default=0) + 1)
