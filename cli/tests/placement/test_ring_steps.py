"""Ring placement's steps on the chosen ring as the operator runs them, over records in the shape the earlier steps
write and over three real runs' records (`run_records/`, each as its folder stood when choose ran, each host's own
address mapped to a documentation one (RFC 5737) and its traces' routers kept, and no laptop path kept but where gcloud
is installed, in two seeds): choose
seats the ring within the seed's bar and the first-token budget, every hop between two hosts and two networks, records
its outcome, and skips each hop a trace refused, qualify and gate act on a choice only when it passed, the gate
records the seed's settings the run's label reads, and a gate or a lap that refuses the ring refuses the machine of
the box its hops pin.
"""

import functools
import itertools
import json
import shutil
from collections.abc import Sequence
from pathlib import Path

import pytest
from msgspec import structs

from pluralis.cli import metrics, names
from pluralis.cli.lines import PLACE_COMMAND
from pluralis.cli.placement import command, entries, fleet, history, records, trace
from pluralis.cli.placement.choice import Bar, Edge
from pluralis.cli.placement.edges import connect_edges, edge_rows
from pluralis.cli.placement.messages import Bulk
from pluralis.cli.placement.origin import Origin
from pluralis.cli.placement.records import Burst, Check, Probe, ProbedRoute, RouteHop, Traced, TracedHop
from pluralis.cli.placement.seed_records import Seed
from pluralis.cli.placement.survey_records import SURVEYS, IperfRun, SurveyHop, SurveyRing
from pluralis.cli.rental import rental_label
from pluralis.testing.placement_runs import ADDRESSES, ASNS, NAMES, burst, origin, run_folder

# why: an AWS box's id, the provider's form of it (`provider.BoxId`)
AWS_BOX = "aws:us-east-1:i-0a1b2c3d4e5f60718"
RUN_RECORDS = Path(__file__).parent / "run_records"
# units: bytes. A verify frame that takes at least 20 ms to cross a 50 Mbit/s link and 5 ms a 200 Mbit/s one, each
# slow against the 2 ms a frame a 500 Mbit/s hop models, and a lap predicted at 15 ms, whose 28 ms bar two 20 ms hops
# miss and two 5 ms hops keep; the plan frame the tail answers each lap with, which holds the lap's sequence; laps
# 60 ms apart for 0.45 s, 4 after the warm-up
FRAME = 125_000
PLAN = 364
LAP = ["--seconds", "0.45", "--period-s", "0.06"]


@pytest.mark.model
@pytest.mark.assertion("PLACE-15")
@pytest.mark.assertion("PLACE-1")
@pytest.mark.parametrize(
    ("mean_ms", "rerun", "problem"),
    [
        (
            2.0,
            ["--exclude", "c4"],
            (
                "no candidate outside the ring's sites can take every position between two other networks, so the "
                "ring has no spare"
            ),
        ),
        (
            1.5,
            [],
            (
                "no 3-stage ring keeps a 1.5 ms mean hop round trip with no hop over 25 ms, though one seats above "
                f"that mean; run {PLACE_COMMAND} add for boxes nearer the others"
            ),
        ),
    ],
    ids=["its-spare-excluded", "its-mean-over-the-seeds-bar"],
)
def test_a_choice_without_its_spare_or_bar_fails_and_no_later_step_acts_on_it(tmp_path, mean_ms, rerun, problem):
    """The first choice, under a seed whose mean hop bar is 2 ms, places c1 to c3, each hop a 2 ms round trip, with c4
    as the spare and passes. Rerun with c4 excluded, no candidate is left to stand in; rerun under a 1.5 ms bar, the
    ring's mean misses it. Either way choose exits 1 and records why, with no spare, over the passing record, and
    qualify and gate refuse it with exit 2 before acting. A placement without its spare would lose the run with its
    first lost stage, a choose that held each hop to the ceiling alone would seat a ring whose rates its bar refuses,
    one that read the bar as strictly under would refuse the first ring, and a step that read the earlier choice would
    lap and gate a placement the operator had just refused."""
    run_folder(tmp_path)
    choose = ["choose", "--run-dir", str(tmp_path)]
    seed = records.read(tmp_path, records.SEED, Seed)
    records.write(tmp_path, records.SEED, structs.replace(seed, bar=Bar(mean_ms=2.0)))

    first = command.main(choose)
    spare = records.read(tmp_path, records.CHOICE, records.Choice).spare
    records.write(tmp_path, records.SEED, structs.replace(seed, bar=Bar(mean_ms=mean_ms)))
    second = command.main([*choose, *rerun])
    failed = records.read(tmp_path, records.CHOICE, records.Choice)
    qualify = command.main(["qualify", "--run-dir", str(tmp_path)])
    gate = command.main(["gate", "--run-dir", str(tmp_path)])

    assert (first, spare) == (0, "c4")
    assert (second, failed.spare, failed.problems) == (1, None, [problem])
    assert (qualify, gate) == (2, 2)


@pytest.mark.model
@pytest.mark.assertion("BENCH-7")
def test_a_gate_records_the_seeds_bar_smoke_flag_and_clusters_for_the_runs_label(fake_net, tmp_path):
    """The gate over the fake boxes of a smoke seed whose mean is raised to 16 ms, all three rented on b1's host 101
    and behind the one address the fake boxes share, records all three, so the run behind it is a working check
    naming each, its three stages in host 101's cluster. A gate step that left one out of its record would have that
    run's rates labelled by another rule."""
    seed = records.read(place_dir := fake_net(["b1", "b2", "b3"]).placed(tmp_path / "vast"), records.SEED, Seed)
    moved = [structs.replace(c, host_id=101) for c in seed.candidates]
    records.write(place_dir, records.SEED, structs.replace(seed, smoke=True, bar=Bar(mean_ms=16.0), candidates=moved))

    status = command.main(["gate", "--run-dir", str(place_dir), "--connects", "1"])
    gate = max((place_dir / records.GATES).glob("*.json"))
    found = records.read(gate.parent, gate.name, records.Gate)
    _, reasons = metrics.run_label(found, [f"{c.public_ip}:7000" for c in moved])

    assert status == 0
    assert reasons == (
        "a 16 ms mean hop bar, over the decided 15 ms",
        "its seed is a smoke ring's (--smoke)",
        "127.0.0.1 is loopback",
        "head, body-1 and tail share one cluster (host 101)",
    )


@pytest.mark.model
@pytest.mark.assertion("PLACE-19")
def test_a_candidate_of_the_heads_organisation_under_another_as_number_is_no_spare(tmp_path):
    """c1 in AS64496 and c4 in AS64499 under one organisation, Example Cloud, are one network: the ring c1 to c3
    stands, but c4 standing in for c2 or c3 would sit beside c1, so choose exits 1 with no spare and records c1 and
    c4 in one network, where c4 is the spare when its organisation is its own. Networks by AS number alone would
    let a stand-in run a hop inside one cloud, as AWS's AS14618 and AS16509 are one."""
    run_folder(tmp_path)
    check = records.read(tmp_path, records.CHECK, Check)
    cloud = {"c1": origin(64496, "Example Cloud, XX"), "c4": origin(64499, "Example Cloud, XX")}
    hosts = [structs.replace(h, origin=cloud.get(h.name, h.origin)) for h in check.hosts]
    records.write(tmp_path, records.CHECK, structs.replace(check, hosts=hosts))

    status = command.main(["choose", "--run-dir", str(tmp_path)])
    chosen = records.read(tmp_path, records.CHOICE, records.Choice)

    assert (status, chosen.spare, len(chosen.order)) == (1, None, 3)
    assert chosen.networks["c1"] == chosen.networks["c4"] != chosen.networks["c2"]


@pytest.mark.model
@pytest.mark.assertion("PLACE-15")
def test_a_seed_that_names_no_spare_passes_its_choice_with_only_the_rings_boxes(tmp_path):
    """A seed made with `--no-spare` passes choose with no spare, on c1, c2 and c3 alone and on c1 to c4, where c4
    could stand in, and the same three under a seed that keeps its spare fail it, so a run gives up the spare only by
    naming it. A choice that recorded c4 anyway would have the release of the unchosen keep it billing through the
    serving, a box nothing re-forms onto."""
    trio = ("c1", "c2", "c3")
    named, pool, kept = tmp_path / "named", tmp_path / "pool", tmp_path / "kept"
    run_folder(named, trio, spare=False)
    run_folder(pool, spare=False)
    run_folder(kept, trio)

    passed = command.main(["choose", "--run-dir", str(named)])
    pooled = command.main(["choose", "--run-dir", str(pool)])
    failed = command.main(["choose", "--run-dir", str(kept)])

    assert (passed, records.read(named, records.CHOICE, records.Choice).spare) == (0, None)
    assert (pooled, records.read(pool, records.CHOICE, records.Choice).spare) == (0, None)
    assert failed == 1


def as_cloud(run_dir: Path, boxes: dict[str, tuple[str, str]], near_ms: float | None) -> None:
    """Make each of `boxes` in the run folder a cloud box with its id and public address and no vast offer, host,
    machine or listed address; with `near_ms`, c1 and c2's connects take that long both ways."""
    seed = records.read(run_dir, records.SEED, Seed)
    candidates = [
        structs.replace(
            c,
            instance_id=boxes[c.name][0],
            public_ip=boxes[c.name][1],
            offer_id=None,
            host_id=None,
            machine_id=None,
            listed_ip=None,
        )
        if c.name in boxes
        else c
        for c in seed.candidates
    ]
    records.write(run_dir, records.SEED, structs.replace(seed, candidates=candidates))
    if near_ms is not None:
        probe = records.read(run_dir, records.PROBE, Probe)
        pair = {"c1", "c2"}
        visits = [structs.replace(v, samples_ms=[near_ms] * 3) if {v.src, v.dst} == pair else v for v in probe.visits]
        records.write(run_dir, records.PROBE, structs.replace(probe, visits=visits))


# why: an AWS box's origin and a vast host's whose /24 Amazon announces, two AS numbers of one organisation
AMAZON = ("Amazon.com, Inc., US", 16509, 14618)


@pytest.mark.model
@pytest.mark.assertion("PLACE-2")
@pytest.mark.parametrize(
    ("boxes", "near_ms", "origins", "expected"),
    [
        pytest.param(
            {"c1": (AWS_BOX, ADDRESSES[0]), "c2": ("gcp:us-east4-c:4213902934582018", ADDRESSES[1])},
            0.4,
            {},
            (True, True, True),
            id="aws-and-gcp-0.4-ms-apart-two-sites",
        ),
        pytest.param(
            {"c1": (AWS_BOX, ADDRESSES[0])}, 0.4, {}, (True, True, True), id="aws-box-and-vast-host-0.4-ms-apart"
        ),
        pytest.param(
            {"c1": (AWS_BOX, "192.31.196.1"), "c2": ("aws:us-east-1:i-0f9e8d7c6b5a40312", "192.31.196.2")},
            None,
            {},
            (True, True, False),
            id="two-aws-boxes-in-one-24-two-sites-one-cluster",
        ),
        pytest.param({}, 0.4, {}, (True, True, True), id="two-vast-hosts-0.4-ms-apart-two-sites"),
        pytest.param(
            {"c1": (AWS_BOX, ADDRESSES[0])},
            None,
            {"c1": origin(AMAZON[1], AMAZON[0]), "c2": origin(AMAZON[2], AMAZON[0])},
            (True, False, False),
            id="an-aws-box-on-as16509-and-a-vast-host-on-as14618-one-network",
        ),
    ],
)
def test_no_round_trip_decides_a_site_and_an_organisation_joins_a_network(tmp_path, boxes, near_ms, origins, expected):
    """On a three-stage seed with no spare, c1 to c3 sit 1 ms one way apart and c4 10 ms from each, every candidate in
    a network of its own. An AWS box and a GCP box 0.4 ms apart, as two clouds' boxes in one metro can be, an AWS box
    and a vast host 0.4 ms apart, two AWS boxes in one public /24, and two vast hosts 0.4 ms apart are each a site of
    their own, so choose seats c1 and c2 with c3, the cheapest ring, but the two AWS boxes, one cluster by their /24
    and region, take one place, so the ring holds one of the two. An AWS box on AS16509 and a vast host on AS14618,
    both Amazon's, are one network, so no hop joins them and the ring holds one of the two. A choose that merged boxes
    by round trip would put two hosts in one metro in one site; one that keyed a network by its AS number alone would
    run a hop inside Amazon's network."""
    run_folder(tmp_path, spare=False)
    as_cloud(tmp_path, boxes, near_ms)
    check = records.read(tmp_path, records.CHECK, Check)
    hosts = [structs.replace(h, origin=origins.get(h.name, h.origin)) for h in check.hosts]
    records.write(tmp_path, records.CHECK, structs.replace(check, hosts=hosts))

    status = command.main(["choose", "--run-dir", str(tmp_path)])
    chosen = records.read(tmp_path, records.CHOICE, records.Choice)

    assert status == 0
    assert (
        chosen.sites["c1"] != chosen.sites["c2"],
        chosen.networks["c1"] != chosen.networks["c2"],
        {"c1", "c2"} <= set(chosen.order),
    ) == expected


SHORT_OF_VAST = (
    "no 3-stage ring seats a vast box between every two cloud boxes: it needs 2 vast boxes on distinct sites and the "
    "candidates stand on 1; seed more vast candidates"
)


def ring_survey(run_dir: Path, stalled: Sequence[tuple[str, str]]) -> None:
    """Part C's 04:09 ring survey over the ring c3, c1, c4, none for no `stalled` hop, its hops one for each directed
    hop of `stalled`, whose one-stream iperf3 run completed with 0.0 Mbit/s received, as a path that stalls while its
    control connection stays open gives."""
    if not stalled:
        return
    template = records.read(RUN_RECORDS / "part-c" / SURVEYS, "20261124T040948633806Z-ring.json", SurveyRing)
    run = IperfRun(streams=1, refused=None, bulk=Bulk(streams=1, sent_mbit_s=0.0, received_mbit_s=0.0, retransmits=0))
    hops = [
        SurveyHop(src=a, dst=b, target=ADDRESSES[NAMES.index(b)], round=1, iperf=[run], datagrams=[])
        for a, b in stalled
    ]
    survey = structs.replace(template, inputs={}, order=["c3", "c1", "c4"], hops=hops)
    records.write(run_dir, f"{SURVEYS}/20261126T000000000000Z-ring.json", survey)


@pytest.mark.model
@pytest.mark.assertion("PLACE-37")
@pytest.mark.assertion("PLACE-1")
@pytest.mark.parametrize(
    ("boxes", "origins", "stalled", "expected"),
    [
        pytest.param(
            {"c1": ("gcp:us-south1-a:4213902934582018", ADDRESSES[0]), "c2": (AWS_BOX, ADDRESSES[1])},
            {},
            (),
            (0, ["c1", "c3", "c4"], 24.156, [], True),
            id="a-gcp-box-between-two-vast-hosts-and-no-aws-box",
        ),
        pytest.param(
            {"c1": ("gcp:us-south1-a:4213902934582018", ADDRESSES[0])},
            {"c2": origin(14618, "Amazon.com, Inc., US")},
            (),
            (0, ["c1", "c3", "c4"], 24.156, [], True),
            id="a-vast-host-on-amazons-network-counts-as-an-aws-box",
        ),
        pytest.param(
            {
                "c1": ("gcp:us-south1-a:4213902934582018", ADDRESSES[0]),
                "c2": ("gcp:us-south1-a:4213902934582019", ADDRESSES[1]),
                "c3": (AWS_BOX, ADDRESSES[2]),
            },
            {},
            (),
            (
                1,
                [],
                None,
                [SHORT_OF_VAST],
                True,
            ),
            id="three-cloud-boxes-and-one-vast-host-refused",
        ),
        pytest.param(
            {"c1": ("gcp:us-south1-a:4213902934582018", ADDRESSES[0]), "c2": (AWS_BOX, ADDRESSES[1])},
            {},
            (("c1", "c3"), ("c3", "c1")),
            (0, ["c2", "c3", "c4"], 24.156, [], True),
            id="a-pair-its-ring-survey-measured-at-0-mbit-s-carries-no-hop",
        ),
    ],
)
def test_choose_alternate_puts_a_vast_box_between_cloud_boxes_and_aws_last(
    tmp_path, boxes, origins, stalled, expected
):
    """On a three-stage seed with no spare, c1 to c3 1 ms one way apart and c4 10 ms from each: with c1 a GCP box and
    c2 an AWS box, the plain choice's ring c1, c2, c3 puts two cloud boxes side by side, so a seed made with
    --alternate seats c1 between c3 and c4 and leaves the AWS box out, lapping 1 + 10 + 10 ms one way plus two
    197,225-byte frames at 1,000 Mbit/s, 24.156 ms; so it does when c2 is a vast host whose address Amazon's AS14618
    announces, which counts as an AWS box; with c1 to c3 all cloud boxes, one vast host can't stand between them, so
    choose exits 1 and names the two vast boxes the ring needs. Each choice records the rule. A choice that let the
    rule's flag drop, took the AWS box when a vast host fitted, or counted a vast host on Amazon's network as vast
    would report the plain ring. Once a ring survey measured c1 and c3's one-stream runs at 0.0 Mbit/s both ways, that
    pair carries no hop, so the only ring left is the AWS box c2 with c3 and c4, at the same 24.156 ms; a choose that
    timed a prompt chunk on that stream would end in a traceback, and one that kept the pair would seat c1 beside a
    path that carries nothing."""
    run_folder(tmp_path, spare=False, alternate=True)
    as_cloud(tmp_path, boxes, None)
    ring_survey(tmp_path, stalled)
    check = records.read(tmp_path, records.CHECK, Check)
    hosts = [structs.replace(h, origin=origins.get(h.name, h.origin)) for h in check.hosts]
    records.write(tmp_path, records.CHECK, structs.replace(check, hosts=hosts))

    status = command.main(["choose", "--run-dir", str(tmp_path)])
    chosen = records.read(tmp_path, records.CHOICE, records.Choice)

    assert (status, sorted(chosen.order), chosen.lap_ms, chosen.problems, chosen.alternate) == expected


@pytest.mark.model
@pytest.mark.assertion("PLACE-28")
def test_choose_with_a_body_seats_that_candidate_between_head_and_tail_and_records_it(tmp_path):
    """c1 to c3 sit 1 ms apart, so the ring is the three of them, each rotation at one lap, and choose alone records
    no body. With --body c1 it seats c1 between the head and the tail at the same lap, 6.156 ms (two wide hops of
    1 ms plus a 197,225-byte frame at 1,000 Mbit/s, 1.5778 ms, and a 1 ms closing hop), keeps c4 as the spare and
    records c1 as the body. A choose that dropped --body could put the box the run hunted for at the head or the
    tail; one that didn't record it would leave the choice without the constraint that made it."""
    run_folder(tmp_path)
    choose = ["choose", "--run-dir", str(tmp_path)]

    free = command.main(choose)
    unseated = records.read(tmp_path, records.CHOICE, records.Choice)
    seated = command.main([*choose, "--body", "c1"])
    chosen = records.read(tmp_path, records.CHOICE, records.Choice)

    assert (free, sorted(unseated.order), unseated.lap_ms, unseated.body) == (0, ["c1", "c2", "c3"], 6.156, None)
    assert (seated, len(chosen.order), chosen.order[1], chosen.lap_ms) == (0, 3, "c1", 6.156)
    assert (chosen.spare, chosen.body) == ("c4", "c1")


@pytest.mark.model
@pytest.mark.assertion("PLACE-28")
@pytest.mark.parametrize(
    ("options", "stages", "reason"),
    [
        pytest.param(["--body", "c9"], 3, "names no candidate of this run", id="no-such-candidate"),
        pytest.param(
            ["--body", "c4", "--exclude", "c4"],
            3,
            "(excluded by the operator); name one of c1, c2, c3, or",
            id="an-excluded-one",
        ),
        pytest.param(["--body", "c9"], 2, "a 2-stage ring lacks", id="any-name-on-a-ring-with-no-body-seat"),
    ],
)
def test_a_body_the_ring_cannot_seat_is_refused_before_any_choice(tmp_path, options, stages, reason):
    """--body naming no candidate, a candidate the operator excluded, or any name on a two-stage ring, which has no
    stage between its head and its tail, is refused with exit 2 and the refusal recorded as the choice, naming why and
    the candidates that can be chosen. A choose without these refusals finds no ring and fails with exit 1, blaming the
    edge rules, which sends the operator to the probes over a mistyped name, an excluded box or a seed of two stages;
    one that offered every candidate would send them to the excluded one, and one that judged the name first would
    refuse a two-stage seed twice."""
    run_folder(tmp_path, stages=stages)

    status = command.main(["choose", "--run-dir", str(tmp_path), *options])
    problems = records.read(tmp_path, records.CHOICE, records.Step).problems

    assert (status, len(problems)) == (2, 1)
    assert problems[0].startswith(f"refused: --body {options[1]} ")
    assert reason in problems[0]


def skew(run_dir: Path) -> None:
    """Make c2 -> c1's connects take 10 ms and c3 -> c1 carry frames at 500 Mbit/s, so the two directions round c1,
    c2 and c3 lap differently and so do the heads of one direction, as the cross-cloud ring's do."""
    probe = records.read(run_dir, records.PROBE, Probe)
    slow = [structs.replace(v, samples_ms=[10.0] * 3) if (v.src, v.dst) == ("c2", "c1") else v for v in probe.visits]
    records.write(run_dir, records.PROBE, structs.replace(probe, visits=slow))
    rates = records.read(run_dir, records.BURST, Burst)
    narrow = [structs.replace(e, mbit_s_p50=500.0) if (e.src, e.dst) == ("c3", "c1") else e for e in rates.edges]
    records.write(run_dir, records.BURST, structs.replace(rates, edges=narrow))


@pytest.mark.model
@pytest.mark.assertion("PLACE-38")
@pytest.mark.parametrize(
    ("options", "expected"),
    [
        pytest.param([], (["c1", "c2", "c3"], 6.156, None, None), id="unpinned-the-cheapest-head-is-c1"),
        pytest.param(["--head", "c2"], (["c2", "c3", "c1"], 7.733, "c2", None), id="c2-heads-at-a-dearer-lap"),
        pytest.param(
            ["--head", "c1", "--body", "c3"],
            (["c1", "c3", "c2"], 10.156, "c1", "c3"),
            id="c1-heads-with-c3-in-the-body-seat",
        ),
        pytest.param(["--head", "c4"], (["c4", "c2", "c3"], 6.156, "c4", None), id="c1s-fill-heads-in-its-place"),
    ],
)
def test_choose_with_a_head_starts_the_ring_at_that_candidate_and_records_it(tmp_path, options, expected):
    """On c1, c2 and c3, 1 ms one way apart, with c2 -> c1 at 5 ms one way and c3 -> c1 at 500 Mbit/s, a
    197,225-byte frame costs 1.5778 ms at 1,000 Mbit/s and 3.1556 at 500; c4, a fill of c1's site, takes c1's hops,
    and a three-stage ring seats one box of a site. Unpinned, choose seats c1 at the head of c1, c2, c3, closing on
    the slow c3 -> c1 at 6.156 ms (2.5778 + 2.5778 + 1). With --head c2 it seats c2, c3, c1 at 7.733 ms (2.5778 +
    4.1556 + 1), the dearer rotation, over c2, c1, c3 at 10.156 (6.5778 + 2.5778 + 1); with --head c1 and --body c3,
    c1, c3, c2 at 10.156 (2.5778 + 2.5778 + 5), where --body c3 alone takes c2, c3, c1 at 7.733; with --head c4 it
    seats c4, c2, c3 at c1's 6.156 ms. Each choice records its head. A choose that dropped --head would seat c1 first,
    as the cross-cloud run's would seat its AWS box; one that kept every start would take the cheaper rotation; one
    that let a body seat override the head would take the body's own cheapest ring; one that sought a fill's seat
    among the nodes by their scouts' names would find none and refuse every ring; one that didn't record the head
    would leave the choice without the constraint that made it."""
    run_folder(tmp_path, ("c1", "c2", "c3"), spare=False)
    skew(tmp_path)
    held_fills(tmp_path, {"c4": ("c1", 0)})

    status = command.main(["choose", "--run-dir", str(tmp_path), *options])
    chosen = records.read(tmp_path, records.CHOICE, records.Choice)

    assert (status, (chosen.order, chosen.lap_ms, chosen.head, chosen.body)) == (0, expected)


@pytest.mark.model
@pytest.mark.assertion("PLACE-38")
@pytest.mark.parametrize(
    ("options", "moved", "reason", "alternate"),
    [
        pytest.param(
            ["--head", "c9"], {}, "names no candidate of this run; name one of c1, c2, c3, c4", False, id="no-such-one"
        ),
        pytest.param(
            ["--head", "c4", "--exclude", "c4"],
            {},
            "can't be chosen (excluded by the operator); name one of c1, c2, c3, or",
            False,
            id="an-excluded-one",
        ),
        pytest.param(["--head", "c1", "--body", "c1"], {}, "is also --body", False, id="the-body-seats-one"),
        pytest.param(
            ["--head", "c1", "--body", "c2"],
            {"host_id": 1, "public_ip": "192.31.196.2"},
            "with --body c2, and a ring seats one place a cluster; name a head in another cluster",
            True,
            id="in-the-bodys-cluster",
        ),
    ],
)
def test_a_head_the_ring_cannot_seat_is_refused_before_any_choice(tmp_path, options, moved, reason, alternate):
    """--head naming no candidate, a candidate the operator excluded, or the --body candidate is refused with exit 2
    and the refusal recorded as the choice, naming why and, for a name no ring can take, the candidates that can be
    chosen; so is a head in the body's cluster, with c2 moved onto c1's host and /24 (`moved`), since a ring seats one
    place a cluster. A choose without these refusals finds no ring and fails with exit 1, naming
    the rules a ring keeps, which sends the operator to the boxes over a mistyped name, an excluded box or two seats
    that can't both be held."""
    run_folder(tmp_path, alternate=alternate)
    seed = records.read(tmp_path, records.SEED, Seed)
    candidates = [structs.replace(c, **moved) if c.name == "c2" else c for c in seed.candidates]
    records.write(tmp_path, records.SEED, structs.replace(seed, candidates=candidates))

    status = command.main(["choose", "--run-dir", str(tmp_path), *options])
    problems = records.read(tmp_path, records.CHOICE, records.Step).problems

    assert (status, len(problems)) == (2, 1)
    assert problems[0].startswith(f"refused: --head {options[1]} ")
    assert reason in problems[0]


@pytest.mark.model
@pytest.mark.assertion("PLACE-15")
@pytest.mark.parametrize(
    ("chosen", "then", "rerun", "choice_problems"),
    [
        pytest.param(
            (*NAMES, "c5"),
            functools.partial(burst, lost=("c5",)),
            ["choose"],
            ["burst.json records a step that did not pass: the per-frame logs of c5 never arrived (scp exit 1)"],
            id="choose-rerun-and-refused",
        ),
        pytest.param((*NAMES, "c5"), functools.partial(burst, lost=("c5",)), [], [], id="choose-never-rerun"),
        pytest.param(NAMES, run_folder, [], [], id="c5-added-checked-probed-and-burst-after-the-choice"),
    ],
)
def test_a_choice_older_than_its_burst_is_refused_before_any_step_acts_on_it(
    fake_net, tmp_path, chosen, then, rerun, choice_problems
):
    """A first choice places c1 to c3 with c4 as the spare and passes. A burst rerun then loses c5's per-frame logs.
    Whether choose is rerun, refused with exit 2 and its refusal recorded over the passing choice, or never rerun,
    qualify and gate exit 2 and release of the unchosen is refused, each before acting, so c5, whose box holds the
    only copy of those logs, is still listed. A step that read the older choice would lap and gate a ring that
    another burst measured, and its release would destroy c5 with the evidence on it. The same holds when c5 joins
    the run after the choice, checked, probed and burst, so the choice was made without it."""
    names = (*NAMES, "c5")
    run_dir, vast = tmp_path / "placement", tmp_path / "vast"
    run_folder(run_dir, chosen)
    rows = [{"id": 7000 + n, "label": f"erfan-place-0a1b2c3d-{n}", "actual_status": "running"} for n in range(1, 6)]
    (vast / "instances.json").write_text(json.dumps(rows))
    first = command.main(["choose", "--run-dir", str(run_dir)])
    then(run_dir, names)

    reruns = [command.main([step, "--run-dir", str(run_dir)]) for step in rerun]
    choice = records.read(run_dir, records.CHOICE, records.Step)
    qualify = command.main(["qualify", "--run-dir", str(run_dir)])
    gate = command.main(["gate", "--run-dir", str(run_dir)])
    with pytest.raises(records.StepRefusedError, match=r"choice\.json"):
        command.release_step(
            command.parse_arguments(["release", "--run-dir", str(run_dir), "--unchosen"]), pause_s=0.0
        )

    assert first == 0
    assert reruns == [2] * len(rerun)
    assert choice.problems == choice_problems
    assert (qualify, gate) == (2, 2)
    assert sorted(row["id"] for row in json.loads((vast / "instances.json").read_text())) == [
        7001,
        7002,
        7003,
        7004,
        7005,
    ]


@pytest.mark.model
@pytest.mark.assertion("PLACE-15")
def test_trace_refuses_a_ring_whose_box_was_released_after_the_choice_and_names_it(fake_net, tmp_path, capsys):
    """The ring b1, b2, b3 is chosen and traced, then b2 released, the ownership log proving it gone. Trace exits 2
    before it reaches a box, naming b2 and the choose that seats a ring of the boxes the run holds, and writes no
    record. A trace that took the choice's boxes as given would trace hops into a box the run no longer holds."""
    run_dir = fake_net(["b1", "b2", "b3"]).placed(tmp_path / "vast")
    fleet.Holdings(run_dir, "erfan-place-0a1b2c3d").saw({7002: "erfan-place-0a1b2c3d-2"}, "gone")

    status = command.main(["trace", "--run-dir", str(run_dir)])
    printed = capsys.readouterr().out

    assert (status, printed.count("\n"), len(list((run_dir / records.TRACES).iterdir()))) == (2, 1, 1)
    choose = f"{PLACE_COMMAND} choose --run-dir {run_dir.resolve()}"
    assert printed.endswith(f" refused: b2 of the chosen ring is gone from the run; run {choose}\n")


# why: a Cogent router (AS174), the public address outside every candidate's network that a crossing route shows
# before its destination
ROUTER = "154.54.45.177"
COGENT = Origin(asn=174, prefix="154.54.0.0/16", country="US", registry="arin", name="COGENT")


def traced(run_dir: Path, hour: int, ring: tuple[str, ...], silent: str | None = None) -> None:
    """The trace record the trace step writes at `hour` of every hop of `ring` both ways, each route showing the
    Cogent router before its destination but those from `silent`, whose routers answer nothing, so that each hop at
    `silent` is unproven and the record failed."""
    address: dict[str, str] = dict(zip((*NAMES, "c5"), ADDRESSES, strict=True))
    hops = [
        TracedHop(
            src=src,
            dst=dst,
            target=address[dst],
            source=address[src],
            refused=None,
            routes=[
                ProbedRoute(
                    probe="udp",
                    route=[] if src == silent else [RouteHop(ttl=1, addresses=[ROUTER], rtt_ms=[1.0])],
                    printed=[],
                    refused=None,
                    as_path=[ASNS[dst]] if src == silent else [COGENT.asn, ASNS[dst]],
                )
            ],
            origins={ROUTER: COGENT, address[dst]: origin(ASNS[dst], f"Example Network {dst}, XX")},
            shown_by=[] if src == silent else ["udp"],
            proven=silent not in (src, dst),
        )
        for src, dst in trace.both_ways(ring)
    ]
    problems = [] if silent is None else [f"the hops at {silent} are not shown to cross the public internet"]
    record = Traced(inputs={}, problems=problems, utc=f"2026-11-23T{hour:02d}:00:00+00:00", hops=hops)
    records.write(run_dir, f"{records.TRACES}/20261123T{hour:02d}0000000000Z.json", record)


@pytest.mark.model
@pytest.mark.assertion("PLACE-23")
def test_choose_skips_each_hop_a_trace_refused_until_a_later_trace_proves_it(tmp_path, capsys):
    """c2's routes show no router, as a box's do behind routers that drop the probes, so the trace of the ring of c1,
    c2 and c3 refuses both its hops at c2. Choose then seats c1, c3 and c4, the cheapest ring without them, with c5 the
    spare, since c2 beside c1 or c3 would run a refused hop, and names each skipped hop with why. It still does after a
    trace of that ring, which holds neither hop, and seats c1 to c3 again, c4 the spare, once a later trace proves
    both. A choose that read no trace would seat the refused ring again, one that read only the newest record would
    seat it after the second trace, and one that never let a proven hop back would keep c2 out for good."""
    run_folder(tmp_path, (*NAMES, "c5"))
    choose = ["choose", "--run-dir", str(tmp_path)]

    traced(tmp_path, 1, ("c1", "c2", "c3"), silent="c2")
    skipped = command.main(choose)
    said = capsys.readouterr().out
    around = records.read(tmp_path, records.CHOICE, records.Choice)
    traced(tmp_path, 2, ("c1", "c3", "c4"))
    held = command.main(choose)
    still = records.read(tmp_path, records.CHOICE, records.Choice)
    traced(tmp_path, 3, ("c1", "c2", "c3"))
    lifted = command.main(choose)
    back = records.read(tmp_path, records.CHOICE, records.Choice)

    assert (skipped, sorted(around.order), around.spare) == (0, ["c1", "c3", "c4"], "c5")
    assert (
        "skipping the hops a trace refused: c1-c2 (no address outside c2's network answered on the route c2->c1 to "
        "udp probes), c2-c3 (no address outside c2's network answered on the route c2->c3 to udp probes)"
    ) in said
    assert (held, sorted(still.order), still.spare) == (0, ["c1", "c3", "c4"], "c5")
    assert (lifted, sorted(back.order), back.spare) == (0, ["c1", "c2", "c3"], "c4")


@pytest.mark.model
@pytest.mark.assertion("PLACE-1")
@pytest.mark.assertion("PLACE-2")
@pytest.mark.assertion("PLACE-35")
@pytest.mark.assertion("PLACE-45")
@pytest.mark.parametrize(
    ("case", "words", "expected", "places", "stream", "sites"),
    [
        pytest.param(
            "part-c",
            [],
            (
                0,
                ["c5", "c9", "c6", "c10", "c7", "c8", "c3", "c1"],
                [],
                pytest.approx(69.915, abs=0.005),
                pytest.approx(1.20, abs=0.005),
            ),
            [
                ("c5", "c5"),
                ("c9", "c9"),
                ("c6", "c6"),
                ("c10", "c10"),
                ("c7", "c7"),
                ("c8", "c8"),
                ("c3", "c3"),
                ("c1", "c1"),
            ],
            (pytest.approx(26.3, abs=0.05), "survey"),
            {},
            id="mimo-held-at-0415-after-its-ring-surveys",
        ),
        pytest.param(
            "listing-0107",
            ["--held"],
            (
                0,
                ["c5", "c3", "c1", "c2", "c7", "c8", "c10", "c11"],
                [],
                pytest.approx(85.99, abs=0.005),
                pytest.approx(1.42, abs=0.005),
            ),
            [
                ("c5", "c5"),
                ("c3", "c3"),
                ("c1", "c1"),
                ("c2", "c2"),
                ("c7", "c7"),
                ("c8", "c8"),
                ("c10", "c10"),
                ("c11", "c11"),
            ],
            (pytest.approx(87.8, abs=0.05), "burst"),
            {},
            id="mimo-held-at-0200",
        ),
        pytest.param(
            "pro-0553",
            ["--held"],
            (
                1,
                [],
                [
                    (
                        "no 11-stage ring seats the boxes held with each hop between two hosts and two networks, no "
                        "hop over 25 ms, one place a cluster (a vast host, a /24 network or a cloud zone) and no "
                        f"network in more than 5 places; run {PLACE_COMMAND} add for boxes in other clusters and "
                        "networks"
                    )
                ],
                None,
                None,
            ),
            [],
            (pytest.approx(5149.1, abs=0.05), "burst"),
            {"c2": "c2", "c7": "c7"},
            id="pros-11-held-boxes-in-10-clusters",
        ),
    ],
)
def test_choose_over_three_runs_records_seats_the_ring_the_program_finds(
    tmp_path, case, words, expected, places, stream, sites
):
    """Over MiMo's place-2 records as held at 04:15, choose seats c5, c9, c6, c10, c7, c8, c3, c1 at a 69.92 ms lap and
    a 1.20 s modelled p95 TTFT, each wide frame at the slower of its mean delivery and its bytes at the slowest
    one-stream rate a ring survey measured, so c8 -> c10, burst at 5,464.9 Mbit/s and surveyed at 551.9, costs 12.46 ms
    where its burst alone priced 9.89, and the 03:31 ring leaves; it reads c1 -> c10's stream as the 26.3 Mbit/s of the
    03:31 survey, under MiMo's 89 Mbit/s floor, the slowest of that survey, the 04:09 one, which measured no c1 -> c10,
    and its burst at 479. Over MiMo's first placement held at 02:00 it seats c5, c3, c1, c2, c7, c8, c10, c11 at 85.99
    ms and 1.42 s, each wide frame at its mean delivery, and c1 -> c10 at its 87.8 Mbit/s burst, since no survey ran.
    Over Pro's 11 boxes held at 05:53 it seats none, since c9 and c10 stand in one GCP zone, europe-west10-b, so the 11
    make 10 clusters, and its refusal names the rule of one place a cluster; c2 and c7, 0.949 ms apart in AS 8251 and
    AS 25512, stand as two sites, and c1 -> c10 runs at its 5,149.1 Mbit/s burst, which the 05:52 survey didn't
    measure. Each place records its site and its box. No host's address here has a public /24, so each site is its
    box's name and no seed records a site's uplink; the one-place-a-cluster rows over public addresses (PLACE-51) hold
    a vast box's site to its host and /24. A choose that read the burst over the survey, priced a frame at its median
    or seated two boxes of one zone would seat another ring or refuse in other words."""
    shutil.copytree(RUN_RECORDS / case, tmp_path, dirs_exist_ok=True)
    status, order, problems, lap_ms, ttft_s = expected

    choose = command.main(["choose", "--run-dir", str(tmp_path), *words])
    chosen = records.read(tmp_path, records.CHOICE, records.Choice)

    hop = next(row for row in chosen.edges if (row.src, row.dst) == ("c1", "c10"))
    problems = [problem.format(run_dir=tmp_path.resolve()) for problem in problems]
    assert (choose, chosen.order, chosen.problems, chosen.lap_ms, chosen.ttft_s) == (
        status,
        order,
        problems,
        lap_ms,
        ttft_s,
    )
    assert [(place.site, place.box) for place in chosen.places] == places
    assert (hop.stream_mbit_s, hop.stream_from) == stream
    assert {box: chosen.sites[box] for box in sites} == sites


def held_fills(run_dir: Path, fills: dict[str, tuple[str, int]]) -> None:
    """The run in `run_dir` once each of `fills` is rented and checked, as add --fill and check leave it: its
    candidate its scout's with an address of its own on the scout's /24, and recorded as the scout's fill, its card
    gone from its site's free cards, its host check its scout's at that address and its box in the ownership log;
    the check made from the seed as it then stands, and the probe and the burst as they were, since neither measures
    a fill."""
    seed = records.read(run_dir, records.SEED, Seed)
    check = records.read(run_dir, records.CHECK, Check)
    scouts, hosts = {c.name: c for c in seed.candidates}, {h.name: h for h in check.hosts}
    label, made, checked = rental_label(seed.owner, seed.purpose, seed.run), [], []
    for name, (scout, _) in fills.items():
        address, number = f"192.31.196.{200 + int(name[1:])}", int(name[1:])
        made.append(
            structs.replace(
                scouts[scout],
                name=name,
                label=f"{label}-{number}",
                instance_id=62470000 + number,
                listed_ip=address,
                public_ip=address,
                fill_of=scout,
            )
        )
        checked.append(
            structs.replace(
                hosts[scout], name=name, instance_id=62470000 + number, public_ip=address, egress_ip=address
            )
        )
    taken = {card for _, card in fills.values()}
    free = {
        site: structs.replace(listing, cards=sorted(set(listing.cards) - taken))
        for site, listing in seed.sites.items()
    }
    seed = structs.replace(seed, candidates=[*seed.candidates, *made], sites=free)
    check = structs.replace(check, hosts=[*check.hosts, *checked], inputs=entries.digests(records.SEED, seed))
    records.write(run_dir, records.SEED, seed)
    records.write(run_dir, records.CHECK, check)
    fleet.Holdings(run_dir, label).saw({c.instance_id: c.label for c in made}, "created")


# why: c2's address moved onto c1's /24, as two vast hosts in one data centre share a network, and why a ring of 3
# can't stand on c1 to c3 then, every one of its places in its own cluster
SHARED_24 = {"public_ip": "192.31.196.2", "listed_ip": "192.31.196.2"}
ONE_A_CLUSTER = (
    "no 3-stage ring seats the boxes held with each hop between two hosts and two networks, no hop over 25 ms, one "
    "place a cluster (a vast host, a /24 network or a cloud zone) and no network in more than 1 places; run "
    f"{PLACE_COMMAND} add for boxes in other clusters and networks"
)


@pytest.mark.model
@pytest.mark.assertion("PLACE-51")
@pytest.mark.parametrize(
    ("names", "expected"),
    [
        pytest.param(
            NAMES,
            (0, ["c3", "c4"], 24.156, [], ["3@192.175.48", "4@192.88.99"]),
            id="the-slower-ring-past-two-hosts-on-one-24",
        ),
        pytest.param(NAMES[:3], (1, [], None, [ONE_A_CLUSTER], []), id="two-clusters-for-three-places-refused"),
    ],
)
def test_choose_seats_one_place_a_cluster_so_two_hosts_on_one_24_take_one_place(tmp_path, names, expected):
    """c1 to c3 sit 1 ms one way apart and c4 10 ms from each, every candidate on a host and in a network of its own,
    and c2's address moves onto c1's /24, so c1 and c2, two hosts, are one cluster. Choose seats one of the two with c3
    and c4, lapping 1 + 10 + 10 ms one way plus two 197,225-byte frames at 1,000 Mbit/s, 24.156 ms, over the 6.156 ms
    ring of c1, c2 and c3, and records c3's and c4's places at their sites, each its vast host and /24, 3@192.175.48
    and 4@192.88.99; with c4 gone, c1 to c3 stand in two clusters, so it seats no ring, exit 1, naming the rule of one
    place a cluster. A choose that joined no cluster across hosts would seat c1 and c2 side by side at 6.156 ms, two
    stages sharing one site's uplink, and one that recorded a box's name for its site would mislabel the places the
    report reads."""
    run_folder(tmp_path, names, spare=False)
    seed = records.read(tmp_path, records.SEED, Seed)
    moved = [structs.replace(c, **SHARED_24) if c.name == "c2" else c for c in seed.candidates]
    records.write(tmp_path, records.SEED, structs.replace(seed, candidates=moved))

    status = command.main(["choose", "--run-dir", str(tmp_path)])
    chosen = records.read(tmp_path, records.CHOICE, records.Choice)

    sites = sorted(place.site for place in chosen.places)[1:]
    assert (status, sorted(chosen.order)[1:], chosen.lap_ms, chosen.problems, sites) == expected


@pytest.mark.model
@pytest.mark.assertion("PLACE-48")
@pytest.mark.parametrize(
    ("rows", "expected"),
    [
        pytest.param([("b2", "b4"), ("b4", "b3")], (0, ""), id="each-fills-hop-from-its-row"),
        pytest.param(
            [("b2", "b4")],
            (2, "refused: the choice holds no median for the hop b4->b3; run {place} choose --run-dir {run_dir}"),
            id="a-hop-with-no-row-refused",
        ),
    ],
)
def test_the_gate_judges_a_fills_hops_by_its_scouts_median_and_refuses_one_without(
    fake_net, tmp_path, capsys, rows, expected
):
    """The ring b1, b2, b4, b3 seats b4 as a fill of b1's site, with no probe entry of its own. With a row for each of
    b4's hops carrying b1's pair's median, the gate probes them from b4 and passes; with b4 -> b3's row missing, it
    refuses, exit 2, naming that hop and the choose that writes it. A gate that read a fill's hop from the probe record
    would find no median for it and raise in place of a refusal."""
    ring = ["b1", "b2", "b4", "b3"]
    run_dir = fake_net(ring).placed(tmp_path / "vast", ring=ring)
    seed = records.read(run_dir, records.SEED, Seed)
    filled = [structs.replace(c, fill_of="b1") if c.name == "b4" else c for c in seed.candidates]
    records.write(run_dir, records.SEED, structs.replace(seed, candidates=filled))
    probe = records.read(run_dir, records.PROBE, Probe)
    visits = [visit for visit in probe.visits if "b4" not in (visit.src, visit.dst)]
    records.write(run_dir, records.PROBE, structs.replace(probe, visits=visits))
    chosen = records.read(run_dir, records.CHOICE, records.Choice)
    measured = {(r.src, r.dst): r for r in edge_rows(connect_edges(probe), 1, 25.0)}
    scout = {"b2": "b2", "b4": "b1", "b3": "b3"}
    read = [
        structs.replace(measured[scout[a], scout[b]], src=a, dst=b, read_from=(scout[a], scout[b])) for a, b in rows
    ]
    records.write(run_dir, records.CHOICE, structs.replace(chosen, edges=read))
    capsys.readouterr()

    status = command.main(["gate", "--run-dir", str(run_dir), "--connects", "1"])
    printed = capsys.readouterr().out

    code, refusal = expected
    assert status == code
    assert printed.rstrip().endswith(refusal.format(place=PLACE_COMMAND, run_dir=run_dir.resolve()))


@pytest.mark.model
@pytest.mark.assertion("PLACE-49")
@pytest.mark.parametrize(
    ("step", "faults", "expected"),
    [
        (["gate", "--connects", "1"], {"probe": {"b2": ("closed", 0), "b3": ("closed", 0)}}, (1, [("b2", "gate")])),
        (["qualify", *LAP], {"burst": {"b2": ("throttle", 50.0), "b3": ("throttle", 50.0)}}, (1, [("b2", "qualify")])),
        (["qualify", *LAP], {"burst": {"b2": ("throttle", 200.0), "b3": ("throttle", 200.0)}}, (0, [])),
        (["qualify", *LAP], {"burst": {"b2": ("throttle", 200.0)}}, (0, [])),
    ],
    ids=[
        "a-gate-fails-b2s-hops-in-and-out",
        "a-missed-lap-names-b2s-hops-in-and-out",
        "a-lap-inside-its-bar-times-b2s-hops-in-and-out-slow",
        "laps-inside-their-bar-time-b2s-hops-in-slow",
    ],
)
def test_the_machine_a_gate_or_a_missed_lap_pins_is_refused_and_laps_that_pass_refuse_none(
    fake_net, tmp_path, step, faults, expected
):
    """The ring b1, b2, b3, b4, each box on a machine of its own, under a choice that models every hop at 2 ms a frame
    and the lap at 15 ms. The stand-in holds back only what flows into a box, so b3's link in stands for b2's link out.
    With nothing answering on b2's and b3's probe ports, the gate fails b1->b2 and b2->b3 while b1 and b3 pass their
    other hops, as a719's gate found c14's: it exits 1 and the user's placement history holds b2's machine refused by
    the gate. With what flows into b2 and b3 held to 50 Mbit/s, the forward lap misses and names b1->b2 and b2->b3: the
    qualify exits 1 and the history holds b2's machine refused by it. Held to 200 Mbit/s, the forward lap times b2's
    hops in and out slow inside its bar, and with b2 alone held, each lap times one hop into b2 slow, as a719's 10:28
    qualify timed c12's: both qualifies pass and the history holds nothing. A step that kept its refusal in its own
    record would let the next search rent the machine again, as 169f's seed rented c14's three minutes after a719's
    gate, and one that refused a machine on laps that passed would keep it from every search for a day."""
    ring = ["b1", "b2", "b3", "b4"]
    net = fake_net(ring, **faults)
    run_dir = net.placed(tmp_path / "vast", ring=ring)
    seed = records.read(run_dir, records.SEED, Seed)
    records.write(run_dir, records.SEED, structs.replace(seed, verify_bytes=FRAME, plan_bytes=PLAN))
    # why: every hop a 2 ms round trip at 500 Mbit/s, so a frame's delivery is modelled at 2 ms and a hop at 3 ms
    edges = {pair: Edge(rtt_ms=2.0, mbit_s=500.0) for pair in itertools.permutations(ring, 2)}
    chosen = records.read(run_dir, records.CHOICE, records.Choice)
    records.write(run_dir, records.CHOICE, structs.replace(chosen, lap_ms=15.0, edges=edge_rows(edges, FRAME, 25.0)))
    box_of = {candidate.machine_id: name for name, candidate in net.candidates.items()}

    status = command.main([step[0], "--run-dir", str(run_dir), *step[1:]])
    refused = [(box_of[entry.machine], entry.step) for entry in history.read(names.state_dir()).refused]

    assert (status, refused) == expected
