"""Phase 5's measurement rules against values worked out by hand: the run's label (BENCH-7), the paired comparison and
its sizing (BENCH-8), the block plan (BENCH-9), the first token by bucket (BENCH-10), the round's attribution
(BENCH-12) and the deliveries' offsets (DELIVER-1).

Each expected value is derived in the test's docstring or its table from the definitions in `metrics.py`,
`blocks.py` and `attribution.py`, never by the code under test.
"""

import json

import msgspec
import pytest

from pluralis.cli import attribution, metrics
from pluralis.cli.attribution import Attribution, UnattributedError
from pluralis.cli.blocks import Arm, BlockPlanError, plan_blocks, read_block_plan
from pluralis.cli.placement.choice import Bar
from pluralis.cli.placement.records import Gate, GateHop
from pluralis.cli.workload import WorkloadRequest
from pluralis.contracts.plan import Operation
from pluralis.contracts.profile import DraftingRule
from pluralis.contracts.round_record import ROUND_RECORD_VERSION, RoundRecord, RoundRow
from pluralis.contracts.stamps import StageStamp
from pluralis.engine.coordinator.delivery import Delivered
from pluralis.testing.bench import DeliveryError, delivered

PUBLIC = ("11.2.3.4:7000", "5.6.7.8:7000", "9.9.9.9:7000")
# why: each of PUBLIC's hosts in a cluster of its own, as a gate records the stages' clusters (`Gate.clusters`)
RECORDED = {"11.2.3.4": "host 1", "5.6.7.8": "host 2", "9.9.9.9": "host 3"}
# why: MiMo's measured eight-stage ring in ring order and its gate's medians in ms, a 11.145 ms mean and a 23.157 ms
# worst hop
MIMO = ("c9", "c16", "c1", "c3", "c6", "c13", "c14", "c11")
MIMO_MEDIANS = (16.807, 11.209, 14.926, 1.807, 1.911, 2.508, 16.832, 23.157)
MIMO_ADDRESSES = tuple(f"192.0.2.{n}:7000" for n in range(1, 9))
# why: V4 Pro's measured eleven-stage ring in ring order and its gate's medians in ms, a 11.811 ms mean and a 21.865 ms
# worst hop, placed under a seed's bound of two stages an address
PRO = ("c1", "c8", "c3", "c14", "c2", "c12", "c6", "c10", "c4", "c11", "c7")
PRO_MEDIANS = (11.914, 10.562, 13.367, 9.131, 9.006, 18.347, 17.923, 1.177, 1.173, 21.865, 15.455)


def gate(
    *medians: float | None,
    names: tuple[str, ...] = ("head", "body", "tail"),
    mean_ms: float = 15.0,
    ceiling_ms: float = 25.0,
    smoke: bool = False,
    clusters: dict[str, str] | None = None,
) -> Gate:
    """A gate over the ring `names` as a reader decodes its record, its hops' median connect round trips `medians` in
    ms, under the seed's bar of `mean_ms` and `ceiling_ms`, from a smoke ring's seed when `smoke`, with each stage's
    cluster by its address as `clusters` records it, by default PUBLIC's three hosts each a cluster of its own, and
    `{}` for a gate written before gates recorded them."""
    pairs = zip(names, (*names[1:], names[0]), strict=True)
    hops = [
        GateHop(src=s, dst=d, refused=None, connects=8, failed=0, slow=0, median_ms=m, qualified_ms=3.0, healthy=True)
        for (s, d), m in zip(pairs, medians, strict=True)
    ]
    bar = Bar(mean_ms=mean_ms, ceiling_ms=ceiling_ms)
    written = {"inputs": {}, "utc": "2026-11-04T00:00:00+00:00", "hops": hops, "passed": True, "bar": bar}
    seed = {"smoke": smoke, "clusters": RECORDED if clusters is None else clusters}
    return msgspec.json.decode(msgspec.json.encode({**written, **seed}), type=Gate)


def pro(*hosts: int) -> tuple[str, ...]:
    """Pro's stages in ring order on the documentation hosts 198.51.100.`hosts`, each on a port of its own."""
    return tuple(f"198.51.100.{host}:{7000 + place}" for place, host in enumerate(hosts))


PRO_GATE = gate(*PRO_MEDIANS, names=PRO)


@pytest.mark.unit
@pytest.mark.assertion("BENCH-7")
@pytest.mark.parametrize(
    ("found", "addresses", "label", "reason"),
    [
        (gate(14.9, 2.4, 3.0), PUBLIC, metrics.Label.VALIDATION, None),
        (gate(14.9, 2.4, 3.0, mean_ms=12.0), PUBLIC, metrics.Label.VALIDATION, None),
        (gate(14.9, 2.4, 3.0, mean_ms=5.0), PUBLIC, metrics.Label.WORKING_CHECK, "over the 5 ms bar"),
        (
            gate(*MIMO_MEDIANS, names=MIMO, clusters={f"192.0.2.{n}": f"host {n}" for n in range(1, 9)}),
            MIMO_ADDRESSES,
            metrics.Label.VALIDATION,
            None,
        ),
        (gate(2.4, 25.0, 3.0), PUBLIC, metrics.Label.VALIDATION, None),
        (gate(2.4, 25.2, 3.0), PUBLIC, metrics.Label.WORKING_CHECK, "body->tail 25.2 ms, over the 25 ms hop ceiling"),
        (
            gate(16.0, 16.0, 14.0),
            PUBLIC,
            metrics.Label.WORKING_CHECK,
            "a 15.33 ms mean hop round trip, over the 15 ms",
        ),
        (
            gate(16.0, 16.0, 14.0, mean_ms=16.0),
            PUBLIC,
            metrics.Label.WORKING_CHECK,
            "a 16 ms mean hop bar, over the decided 15 ms",
        ),
        (
            gate(40.0, 2.0, 2.0, ceiling_ms=60.0),
            PUBLIC,
            metrics.Label.WORKING_CHECK,
            "a 60 ms hop ceiling, over the decided 25 ms",
        ),
        (gate(2.4, 2.4, 3.0, smoke=True), PUBLIC, metrics.Label.WORKING_CHECK, "a smoke ring's"),
        (gate(2.4, None, 3.0), PUBLIC, metrics.Label.WORKING_CHECK, "body->tail unmeasured"),
        (None, PUBLIC, metrics.Label.WORKING_CHECK, "no gate record"),
        (
            gate(14.9, 2.4, 3.0, clusters={}),
            PUBLIC,
            metrics.Label.WORKING_CHECK,
            "its gate records no cluster for head, body-1 and tail",
        ),
        (gate(2.4, 2.4, 3.0), (*PUBLIC[:2], "127.0.0.1:0"), metrics.Label.WORKING_CHECK, "127.0.0.1 is loopback"),
        (gate(2.4, 2.4, 3.0), (*PUBLIC[:2], "11.2.3.4:7001"), metrics.Label.WORKING_CHECK, "head and tail share"),
        (
            gate(2.4, 2.4, 3.0, clusters={"11.2.3.4": "host 1", "11.2.3.5": "host 2", "9.9.9.9": "host 3"}),
            (PUBLIC[0], "11.2.3.5:7000", PUBLIC[2]),
            metrics.Label.WORKING_CHECK,
            "head and body-1 share one cluster (host 1; host 2)",
        ),
        (
            gate(2.4, 2.4, 3.0, clusters={"11.2.3.4": "host 9", "9.9.9.9": "host 9"}),
            PUBLIC,
            metrics.Label.WORKING_CHECK,
            "head and tail share one cluster (host 9)",
        ),
        (
            PRO_GATE,
            pro(1, 2, 3, 4, 5, 6, 7, 8, 9, 8, 11),
            metrics.Label.WORKING_CHECK,
            "body-7 and body-9 share one cluster (198.51.100.8)",
        ),
        (
            PRO_GATE,
            pro(1, 2, 3, 4, 5, 8, 7, 8, 9, 8, 11),
            metrics.Label.WORKING_CHECK,
            "body-5, body-7 and body-9 share one cluster",
        ),
    ],
    ids=[
        "every-hop-under-15",
        "a-stricter-mean-the-hops-meet",
        "a-stricter-mean-the-hops-miss",
        "mimos-eight-stage-ring",
        "a-hop-at-the-ceiling",
        "a-hop-over-the-ceiling",
        "a-mean-over-15",
        "a-mean-the-seed-raised",
        "a-ceiling-the-seed-raised",
        "a-smoke-ring-at-the-default-ceiling",
        "a-hop-unmeasured",
        "no-gate",
        "a-gate-written-before-gates-recorded-clusters",
        "loopback",
        "the-tail-and-the-head-on-one-address",
        "two-addresses-in-one-24",
        "two-addresses-the-gate-records-in-one-cluster",
        "pros-ring-two-places-apart-on-one-address",
        "three-places-on-one-address",
    ],
)
def test_a_run_is_a_validation_only_within_its_seeds_bar_on_boxes_of_their_own(found, addresses, label, reason):
    """Hops of 14.9, 2.4 and 3.0 ms under the decided bar (a 15 ms mean, no hop over 25 ms) or a seed's stricter 12 ms
    mean, MiMo's eight-stage ring at a 11.145 ms mean with a 23.157 ms worst hop, and a hop at the 25 ms ceiling, a
    10.13 ms mean, make a validation with no reason. A working check names why: those first hops' 6.77 ms mean under a
    seed's 5 ms mean, a hop at 25.2 ms, hops of 16, 16 and 14 ms (a 15.33 ms mean over the 15 ms default), the same
    hops under a seed's mean raised to 16 ms, a seed's ceiling raised to 60 ms, a smoke ring's seed at the default
    ceiling, whose figures are never a rate, an unmeasured hop, no gate, a gate that records no stage's cluster, which
    shows no host or zone apart, a loopback stage, or two stages in one cluster: the tail and the head on one address,
    two addresses in one public /24 though the gate records their hosts apart, or two addresses the gate records in one
    cluster. Pro's eleven-stage ring at a 11.811 ms mean is a working check with body-7 and body-9 on one address,
    body-8 between them, or with body-5, body-7 and body-9 on one. A rule that reports a slow, unmeasured, smoke or
    one-box ring's rate as a measurement, or one held to a looser bar than the decided one, refuses a stricter bar its
    hops meet, holds a ring to another bar than its seed's, or lets two stages share a cluster, fails."""
    got, reasons = metrics.run_label(found, addresses)

    assert got is label
    assert reasons == () if reason is None else any(reason in why for why in reasons)


@pytest.mark.unit
@pytest.mark.assertion("BENCH-8")
@pytest.mark.parametrize(
    ("blocks", "verdict", "ratio", "low", "high"),
    [
        (
            [[(1.0, 1.0)] * 18 + [(100.0, 1.0)] * 18 + [(101.0, 101.0)] * 14],
            metrics.Verdict.INFERIOR,
            -0.99,
            -0.99,
            -0.99,
        ),
        ([[(10.0, 10.2)] * 10, [(10.0, 10.2)] * 10], metrics.Verdict.NON_INFERIOR, 0.02, 0.02, 0.02),
        ([[(10.0, 9.0)] * 5 + [(10.0, 10.5)] * 5], metrics.Verdict.INCONCLUSIVE, -0.025, -0.1, 0.05),
        ([], metrics.Verdict.INCONCLUSIVE, None, None, None),
    ],
    ids=["a-reviews-pairs", "two-percent-faster", "split", "no-pairs"],
)
def test_the_comparison_bounds_the_ratio_of_medians_over_resamples_within_blocks(blocks, verdict, ratio, low, high):
    """A review's 50 (control, treatment) pairs, 18 x (1, 1), 18 x (100, 1) and 14 x (101, 101), have a median paired
    difference of 0 but medians of 100 and 1, a ratio of 1 / 100 - 1 = -0.99, and a resample's treatment median stays 1
    unless 25 of its 50 draws are 101 (each 0.28), so both percentiles sit near -0.99: inferior. Two blocks of
    (10, 10.2) give 0.02 in every resample: non-inferior. Ten pairs at a control of 10 with five treatments at 9 and
    five at 10.5 resample to a median of 9 when six or more of ten draws are 9 (P = 0.377, so the 5th percentile is
    9 / 10 - 1 = -0.1) and of 10.5 as often (the 95th, 0.05), a bound crossing -0.05: inconclusive, the point ratio
    9.75 / 10 - 1 = -0.025. No pair is inconclusive. A statistic of paired differences passes the review's pairs."""
    found = metrics.paired_comparison(blocks, seed=7)

    assert found.verdict is verdict
    assert (found.ratio, found.lower_bound, found.upper_bound) == pytest.approx((ratio, low, high), abs=0.011)


@pytest.mark.unit
@pytest.mark.assertion("BENCH-8")
@pytest.mark.parametrize(
    ("pairs", "needed"), [([(1.0, 1.1), (1.0, 0.9)], 49), ([(1.0, 1.1)], None)], ids=["two-pairs", "one-pair"]
)
def test_a_class_is_sized_from_its_first_blocks_paired_spread(pairs, needed):
    """Relative differences of +0.1 and -0.1 have a sample standard deviation of 0.1414, so the rule asks for
    ceil((1.96 x 1.25 x 0.1414 / 0.05)^2) = ceil(48.02) = 49 prompts; one pair has no spread. A wrong z, inflation or
    margin sizes the class wrongly."""
    assert metrics.required_pairs(pairs) == needed


def requests(count: int) -> list[WorkloadRequest]:
    return [
        WorkloadRequest(id=f"p{i:03d}", gates_label="prose", prompt_ids=(1,), seed=i, max_new=8, temp=1.0, top_p=1.0)
        for i in range(count)
    ]


ARMS = (Arm(name="wan-pp", draft_length=5), Arm(name="ring", draft_length=5, drafting_rule=DraftingRule.POINT_MASS))


@pytest.mark.unit
@pytest.mark.assertion("BENCH-9")
def test_the_plan_cuts_first_occurrences_into_blocks_each_running_every_arm_once_in_alternating_order():
    """430 first occurrences in 4 blocks are 107, 107, 108 and 108 in workload order, the larger last, and the two
    arms run AB, BA, AB, BA, so each runs first in half the blocks. A plan that runs an arm twice in a block, or one
    first every block, reads drift as that arm's effect."""
    plan = plan_blocks(requests(430), ARMS, control="wan-pp", count=4, why="experiment 1")

    assert [len(block) for block in plan.blocks] == [107, 107, 108, 108]
    assert plan.blocks[0][0] == "p000"
    assert plan.blocks[3][-1] == "p429"
    assert plan.orders == (("wan-pp", "ring"), ("ring", "wan-pp"), ("wan-pp", "ring"), ("ring", "wan-pp"))


@pytest.mark.unit
@pytest.mark.assertion("BENCH-9")
@pytest.mark.parametrize(
    ("change", "match"),
    [
        ({"orders": [["wan-pp", "wan-pp"], ["ring", "wan-pp"]]}, r"block 1 runs \['wan-pp', 'wan-pp'\]"),
        ({"blocks": [["p000", "p001"], ["p001", "p002"]]}, r"p001 is in more than one block"),
        ({"control": "nobody"}, r"the control nobody is no arm"),
    ],
    ids=["an-arm-twice-in-a-block", "a-prompt-in-two-blocks", "no-such-control"],
)
def test_a_plan_that_cannot_pair_its_arms_is_refused(tmp_path, change, match):
    """A block that runs one arm twice, a prompt in two blocks, or a control that is no arm is refused naming it. A
    plan read as it is would pair a prompt with itself or leave a block without its control."""
    plan = {
        "arms": [{"name": "wan-pp", "draft_length": 5}, {"name": "ring", "draft_length": 5}],
        "control": "wan-pp",
        "blocks": [["p000"], ["p001"]],
        "orders": [["wan-pp", "ring"], ["ring", "wan-pp"]],
        "why": "test",
    }
    (tmp_path / "plan.json").write_text(json.dumps(plan | change), encoding="utf-8")

    with pytest.raises(BlockPlanError, match=match):
        read_block_plan(tmp_path / "plan.json")


@pytest.mark.unit
@pytest.mark.assertion("BENCH-10")
def test_the_first_token_is_summarised_per_bucket_of_uncached_tokens():
    """Prompts of 10 and 1,024 tokens are the 1,024 bucket, p50 (0.5 + 1.5) / 2 = 1.0, p95 0.5 + 0.95 x 1.0 = 1.45 s
    and p99 0.5 + 0.99 x 1.0 = 1.49 s; 1,025 and 4,096 the 4,096 bucket, 2.5, 2.95 and 2.99; 5,000 and 8,192 the
    8,192 bucket, 5.0, 5.9 and 5.98; 9,000 tokens, a 30 s warm-up of 1,024 and a request with no first token none.
    A bucket edge read as exclusive, or a request past 8,192, a warm-up's cold start or a missing time counted,
    moves a request into a bucket it isn't in, and a tail read at another quantile moves its figure."""
    measured = [(10, 0.5), (1024, 1.5), (1025, 2.0), (4096, 3.0), (5000, 4.0), (8192, 6.0), (9000, 9.0)]
    times = [*[("prose", n, s) for n, s in measured], ("warmup-1k", 1024, 30.0), ("prose", 2000, None)]

    found = metrics.first_tokens(times)

    assert {b: (f.requests, f.p50_s, f.p95_s, f.p99_s) for b, f in found.items()} == {
        1024: pytest.approx((2, 1.0, 1.45, 1.49), abs=1e-12),
        4096: pytest.approx((2, 2.5, 2.95, 2.99), abs=1e-12),
        8192: pytest.approx((2, 5.0, 5.9, 5.98), abs=1e-12),
    }


def record(operation: Operation, wrap: int = 0) -> RoundRecord:
    """A three-stage decode round of 40 ms on the coordinator's clock: the head waits 0.5 ms across its clock's wrap
    and computes and sends for 10, the body computes and sends for 10, the tail computes for 10, verifies for 2 and
    drafts for 5, which leaves 2.5 ms of network; a prefill record with a 400 ms round when `operation` says so."""
    stamps = (
        StageStamp(arrival_us=2**32 - 200, started_us=300, departure_us=10_300),
        StageStamp(arrival_us=100, started_us=100, departure_us=10_100),
        StageStamp(arrival_us=0, started_us=0, departure_us=10_000),
    )
    row = RoundRow(
        session_id="s-1",
        session_epoch=1,
        start_position=10,
        position_count=6,
        draft_count=5,
        accepted_count=2,
        committed_count=3,
    )
    span = 40_000 if operation is Operation.DECODE else 400_000
    return RoundRecord(
        version=ROUND_RECORD_VERSION,
        ring_epoch=1,
        fencing_token=1,
        plan_id=7 + wrap,
        operation=operation,
        rows=(row,),
        stage_stamps=stamps,
        issued_us=1_000,
        completed_us=1_000 + span,
        verify_us=2_000,
        draft_us=5_000,
    )


HEAD_TIMED = {"receive": 0.1, "queue": 0.4, "compute": 8.0, "encode": 1.0, "credit_wait": 0.5, "egress": 0.5}


@pytest.mark.unit
@pytest.mark.assertion("BENCH-12")
@pytest.mark.parametrize(
    ("head_timing", "head_parts"),
    [
        ({}, {"head.queue": 0.5, "head.compute_and_send": 10.0}),
        ({(1, 1, 7): HEAD_TIMED}, {f"head.{part}": ms for part, ms in HEAD_TIMED.items()}),
    ],
    ids=["stamps", "head-timing-events"],
)
def test_each_part_of_the_round_is_named_and_the_network_is_what_they_leave(head_timing, head_parts):
    """The decode round of `record` attributes 40 ms: the head 0.5 queued across its clock's wrap and 10 computing and
    sending, or its six timing parts summing to the same 10.5 when its event record holds them, the body 0 and 10,
    the tail 0 and 10, verify 2, draft 5 and network 2.5; the prefill round's 400 ms is left out. An attribution that
    drops a part blames its time on the network, as a stage's compute blamed on QUIC."""
    records = [record(Operation.DECODE), record(Operation.PREFILL, wrap=1)]

    found = attribution.ring_attribution("ring", records, [head_timing, {}, {}])

    assert found is not None
    assert (found.rounds, found.round_ms) == (1, pytest.approx(40.0))
    assert found.parts_ms == pytest.approx(
        head_parts
        | {"body-1.queue": 0.0, "body-1.compute_and_send": 10.0, "tail.queue": 0.0, "tail.compute": 10.0}
        | {"tail.verify": 2.0, "tail.draft": 5.0, "network": 2.5}
    )


@pytest.mark.unit
@pytest.mark.assertion("BENCH-12")
def test_an_attribution_whose_parts_leave_a_millisecond_unnamed_is_refused():
    """Parts of 38.9 ms for a 40 ms round leave 1.1 ms unnamed, past the 1 ms tolerance, and are refused. An
    attribution read as it is would let a gap pass with no part to name it."""
    with pytest.raises(UnattributedError, match=r"the parts sum to 38\.900 ms of a 40\.000 ms round"):
        Attribution(engine="wan-pp", rounds=1, round_ms=40.0, round_p50_ms=40.0, parts_ms={"head.compute": 38.9})


@pytest.mark.unit
@pytest.mark.assertion("DELIVER-1")
@pytest.mark.parametrize(
    ("deliveries", "match"),
    [
        ([(0, (5, 6)), (2, (7,))], None),
        ([(0, (5, 6)), (1, (6, 7))], "a delivery at offset 1 after 2 tokens"),
        ([(0, (5,)), (2, (7,))], "a delivery at offset 2 after 1 tokens"),
        ([(1, (5,))], "a delivery at offset 1 after 0 tokens"),
    ],
    ids=["in-order", "a-repeated-token", "a-skipped-token", "not-from-0"],
)
def test_the_deliveries_offsets_run_from_0_once_each(deliveries, match):
    """Deliveries at offsets 0 and 2 of two and one tokens give the three tokens; a delivery at offset 1 after two
    tokens repeats one, one at offset 2 after one skips one, and a first at offset 1 starts late: each stops the run
    naming the offset. A driver that concatenates deliveries passes a duplicated or withdrawn token."""
    events = [Delivered(offset=offset, token_ids=tokens) for offset, tokens in deliveries]

    if match is None:
        assert delivered("s-1", events) == (5, 6, 7)
    else:
        with pytest.raises(DeliveryError, match=match):
            delivered("s-1", events)
