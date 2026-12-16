"""Ring placement's steps as the operator runs them, over records in the shape the earlier steps write: each step
records its outcome, and a later step reads an earlier one only when it passed, so no step acts on a failed step or
on an older record a failed rerun superseded.
"""

import hashlib
import itertools
import json
from collections.abc import Mapping
from pathlib import Path

import pytest
from msgspec import structs

from pluralis.cli import names
from pluralis.cli.box import RETRY_S
from pluralis.cli.placement import command, entries, fleet, history, hunt, readings, records, sites
from pluralis.cli.placement.edges import delivery, measured_edges
from pluralis.cli.placement.network import Node
from pluralis.cli.placement.records import Burst, Check, HostCheck, Probe, Qualify, Visit
from pluralis.cli.placement.seed_records import Candidate, Seed
from pluralis.testing.placement_runs import origin, run_folder

# why: the run's labels, `<owner>-<purpose>-<run>`, under which the ownership log names its boxes
LABEL = "erfan-place-0a1b2c3d"
# units: seconds. The bound of a burst's copy of a receiver's logs, past the pause before a box asks a failed copy
# again (`box.paced`), so a copy that failed once lands on its next try and one that fails every try fails twice,
# where the 600 s a real copy gets would outlast the test
COPY_S = RETRY_S + 1.0


def net_run(
    run_dir: Path,
    nodes: Mapping[str, Node],
    candidates: list[Candidate],
    asns: dict[str, int],
    trace_url: str = "http://127.0.0.1/",
    gpu_fails: tuple[str, ...] = (),
    checked: bool = True,
) -> None:
    """The seed of a two-stage ring over the fake net's boxes `nodes` as `candidates`, the ownership log naming each
    one's box, and, when `checked`, their host checks made from that seed, each box direct with its probe and burst
    ports but those of `gpu_fails`, whose card did not answer, in the network of its documentation AS in `asns`, or
    of none known, checked against `trace_url`."""
    seed = Seed(
        run="0a1b2c3d",
        owner="erfan",
        model_id="deepseek-ai/DeepSeek-V4-Flash-0731",
        drafts=5,
        stages=2,
        verify_bytes=197_225,
        plan_bytes=364,
        gpu_names=["RTX 3060"],
        location="Testland, XX",
        max_usd=1.0,
        hours=1.0,
        estimate_usd=0.4,
        created_utc="2026-10-30T00:00:00+00:00",
        deadline_utc="2099-01-01T00:00:00+00:00",
        vastai="vastai",
        refused={},
        candidates=candidates,
    )
    hosts = [
        HostCheck(
            name=c.name,
            instance_id=None,
            public_ip="127.0.0.1",
            ssh=True,
            egress_ip="127.0.0.1",
            egress_loc="XX",
            colo="TST",
            warp="off",
            proxy_vars=[],
            tunnels=[],
            gpu="card",
            nproc=8,
            loadavg=[],
            probe_port=nodes[c.name].probe_port,
            burst_port=nodes[c.name].burst_port,
            problems=["the card did not answer nvidia-smi (exit 1)"] if c.name in gpu_fails else [],
            origin=origin(asns[c.name], f"Example Network {asns[c.name]}, XX") if c.name in asns else None,
        )
        for c in candidates
    ]
    records.write(run_dir, records.SEED, seed)
    fleet.Holdings(run_dir, LABEL).saw({c.instance_id or 0: c.label for c in candidates}, "created")
    if checked:
        check = Check(inputs=entries.digests(records.SEED, seed), trace_url=trace_url, hosts=hosts, problems=[])
        records.write(run_dir, records.CHECK, check)


@pytest.mark.model
@pytest.mark.assertion("PLACE-15")
@pytest.mark.assertion("PLACE-10")
@pytest.mark.usefixtures("measured_boxes")
@pytest.mark.parametrize(
    ("names", "faults", "links", "expected"),
    [
        pytest.param(
            ("b1", "b2"),
            {"b2": ("fetch-fails", "1")},
            {},
            (0, {"b1": 0, "b2": 0}, [], [("b1", "b2"), ("b2", "b1")], []),
            id="a-receiver-whose-first-log-copy-fails",
        ),
        pytest.param(
            ("b1", "b2"),
            {"b2": ("fetch-fails", "")},
            {},
            (1, {"b1": 0, "b2": 1}, ["the per-frame logs of b2 never arrived (scp exit 1)"], [("b2", "b1")], []),
            id="a-receiver-whose-logs-never-arrive",
        ),
        pytest.param(
            ("b1", "b2", "b3"),
            {},
            {},
            (0, {"b1": 0, "b2": 0}, [], [("b1", "b2"), ("b2", "b1")], []),
            id="a-candidate-no-burst-reaches",
        ),
        pytest.param(
            ("b1", "b2"),
            {"b2": ("lost", "place-probe.py 2")},
            {},
            (0, {"b1": 0, "b2": 0}, [], [], []),
            id="a-box-whose-two-burst-calls-lose-their-answers",
        ),
        pytest.param(
            ("b1", "b2"),
            {},
            {"b2": ("cut", 1_000_000)},
            (0, {"b1": 0, "b2": 0}, [], [("b2", "b1")], [("b1", "b2")]),
            id="a-connection-into-b2-that-closes-mid-burst",
        ),
    ],
)
def test_burst_asks_for_frame_logs_only_from_its_receivers_and_copies_each_home(
    fake_net, names, faults, links, expected
):
    """b1 and b2 burst both ways and measure, and each edge whose receiver's log arrived reads its mean and slowest
    delivery from it. When the first copy of b2's per-frame logs off it fails, as a link lost for a moment fails scp,
    the step copies them again, records the copy that landed and passes, b2 still held; when every copy fails within
    the copy's bound, the step fails naming b2's logs and keeps b2, whose box holds the only record of b1 -> b2, while
    b2 -> b1 reads its delivery from b1's. When b3's connects all failed,
    so no burst runs into or out of it and it never writes a log, the step asks only b1 and b2 for logs and passes. A
    step that refused b2 on one failed copy destroyed the only record of b1 -> b2 with its box; one that asked every
    candidate failed on b3's missing folder and kept choose from a ring the others hold; one that never read the logs
    priced every hop at its median and let a frame over 1 s close the ring, as one that passed without b2's logs let
    choose price b1 -> b2 unchecked for such a frame. When b2's two burst calls exit 255 after
    every frame, neither edge measures or is unreachable; a step that read the lost answers as zero barred both. When
    b1 -> b2's connection closes mid-burst, the edge is unreachable, where ends that crashed left it unmeasured."""
    net = fake_net(list(names), burst=links)
    for name, (fault, words) in faults.items():
        (net.homes[name] / fault).write_text(words)
    net_run(net.run_dir, net.nodes, list(net.candidates.values()), {})
    visits = [
        Visit(
            src=a,
            dst=b,
            round=1,
            refused=None,
            samples_ms=[] if "b3" in (a, b) else [0.1] * 3,
            failures=["ECONNREFUSED"] * 3 if "b3" in (a, b) else [],
            warmup_ms=[],
            requested=3,
            loadavg=[],
        )
        for a, b in itertools.permutations(names, 2)
    ]
    probe = Probe(inputs={}, connects=3, pause_s=0.0, listeners=dict.fromkeys(names), visits=visits, problems=[])
    records.write(net.run_dir, records.PROBE, probe)

    arguments = command.parse_arguments(
        ["burst", "--run-dir", str(net.run_dir), "--frames", "24", "--period-s", "0.01"]
    )
    status = command.burst_step(arguments, copy_s=COPY_S)
    burst = records.read(net.run_dir, records.BURST, Burst)

    delivered = [(edge.src, edge.dst) for edge in burst.edges if edge.slowest_delivery_ms is not None]
    unreachable = [pair for pair, edge in measured_edges(probe, burst).items() if edge.unreachable]
    assert [(edge.src, edge.dst) for edge in burst.edges] == [("b1", "b2"), ("b2", "b1")]
    assert (status, burst.copies, burst.problems, delivered, unreachable) == expected
    assert held_boxes(net.run_dir) == sorted(names)


# why: a receiver's per-frame log of 24 frames as the probe writes it: the 4 warm-up frames at 40 to 10 ms, then 20
# kept at 7 ms, 3 ms and 2 ms for the rest, so the kept mean is 2.3 ms (46 over 20) and the slowest kept frame 7 ms. A
# cut one frame early reads 2.667 and 10 ms, one frame late 2.053 and 3 ms, and every frame 6.083 and 40 ms
FRAME_READS = "".join(
    json.dumps({"seq": seq, "read_ms": ms}) + "\n"
    for seq, ms in enumerate([40.0, 30.0, 20.0, 10.0, 7.0, 3.0, *[2.0] * 18])
)


@pytest.mark.unit
@pytest.mark.assertion("PLACE-15")
@pytest.mark.parametrize(
    ("log", "expected"),
    [
        pytest.param(FRAME_READS, pytest.approx((2.3, 7.0)), id="the-frames-after-the-warm-up"),
        pytest.param(
            FRAME_READS + '{"seq": 24, "read_', "line 25: the command printed no message", id="a-last-line-cut-short"
        ),
    ],
)
def test_a_receivers_frame_log_gives_its_mean_and_slowest_delivery_after_the_warm_up(tmp_path, log, expected):
    """A receiver's per-frame log gives the mean and the slowest delivery of the 20 frames after its 4 warm-up frames,
    2.3 and 7 ms, and the same log with a last line cut short gives none, naming the line. A cut one frame early or
    late, or a mean or a slowest frame taken over the warm-up, would price the hop and judge its stall from frames the
    burst's summary leaves out; a reader that skipped the cut line would price the hop from a log the box never
    finished."""
    (tmp_path / "b1-b2.jsonl").write_text(log)

    assert delivery(tmp_path / "b1-b2.jsonl") == expected


BOXES = ("b1", "b2", "b3", "b4", "b5")
PROBE = ["--connects", "2", "--warmup", "0", "--pause-s", "0.001"]
BURST = ["--frames", "24", "--period-s", "0.01"]
# why: a route that leaves its box's network through NIX.CZ's peering LAN on its way to the stand-in boxes' address,
# where the stand-in traceroute's own route shows no public router, so a box that traces it isn't released as dark
CROSSING = """traceroute to 127.0.0.1 (127.0.0.1), 30 hops max, 60 byte packets
 1  172.17.0.1  0.036 ms *  0.006 ms
 2  91.210.16.31  0.457 ms  0.467 ms  0.469 ms
 3  127.0.0.1  0.509 ms  0.511 ms  0.512 ms
"""


def measured(run_dir: Path) -> list[dict[str, object]]:
    """Each host check by its box, and each visit and burst edge by its pair, `<src>-><dst>`, as the run's records
    hold them."""
    return [
        {host.name: host for host in records.read(run_dir, records.CHECK, Check).hosts},
        {f"{visit.src}->{visit.dst}": visit for visit in records.read(run_dir, records.PROBE, Probe).visits},
        {f"{edge.src}->{edge.dst}": edge for edge in records.read(run_dir, records.BURST, Burst).edges},
    ]


@pytest.mark.model
@pytest.mark.assertion("PLACE-15")
def test_a_release_after_the_probe_leaves_it_current_and_the_burst_reaches_only_the_boxes_held(fake_net):
    """Five boxes are probed, then b4 and b5 released, the ownership log proving both gone. The burst runs between b1,
    b2 and b3 alone, both ways, and passes on probe.json as written, with no check or probe run again. A burst that
    took its boxes from the check record would dial the released boxes, and a record current only as a whole file
    would have every pair measured again after a release."""
    net = fake_net(list(BOXES))
    net_run(net.run_dir, net.nodes, list(net.candidates.values()), {})
    probed = command.main(["probe", "--run-dir", str(net.run_dir), *PROBE])
    probe = (net.run_dir / records.PROBE).read_bytes()
    fleet.Holdings(net.run_dir, LABEL).saw({7004: f"{LABEL}-4", 7005: f"{LABEL}-5"}, "gone")

    burst = command.main(["burst", "--run-dir", str(net.run_dir), *BURST])

    assert (probed, burst, (net.run_dir / records.PROBE).read_bytes() == probe) == (0, 0, True)
    assert sorted(measured(net.run_dir)[2]) == ["b1->b2", "b1->b3", "b2->b1", "b2->b3", "b3->b1", "b3->b2"]


@pytest.mark.model
@pytest.mark.assertion("PLACE-15")
def test_an_add_after_the_burst_has_check_probe_and_burst_measure_only_the_added_boxes(fake_net, trace_url, whois):
    """b1, b2 and b3, each in a network of its own, are probed and burst; b4 and b5 then join the seed and the
    ownership log, as an add leaves them. The check checks b4 and b5 alone, each in the network the whois gives this
    machine's address and tracing toward the first three through NIX.CZ, the probe and the burst measure only their
    pairs with the first three, both ways, since b4 and b5 share a network, and every earlier host check, visit and
    edge stays as written. A step that read its record as one file would measure all five boxes again after every
    add."""
    net = fake_net(list(BOXES))
    for name in ("b4", "b5"):
        (net.homes[name] / "routes").mkdir()
        (net.homes[name] / "routes" / "127.0.0.1").write_text(CROSSING)
    held = [net.candidates[name] for name in BOXES[:3]]
    net_run(net.run_dir, net.nodes, held, {"b1": 64496, "b2": 64497, "b3": 64498}, trace_url)
    run = ["--run-dir", str(net.run_dir)]
    first = [command.main(["probe", *run, *PROBE]), command.main(["burst", *run, *BURST])]
    earlier = measured(net.run_dir)
    seed = records.read(net.run_dir, records.SEED, Seed)
    records.write(net.run_dir, records.SEED, structs.replace(seed, candidates=list(net.candidates.values())))
    fleet.Holdings(net.run_dir, LABEL).saw({7004: f"{LABEL}-4", 7005: f"{LABEL}-5"}, "created")

    check = ["check", *run, "--trace-url", trace_url, "--echo-wait-s", "0.05", "--whois", whois]
    again = [command.main(check), command.main(["probe", *run, *PROBE]), command.main(["burst", *run, *BURST])]
    later = measured(net.run_dir)

    pairs = [f"{a}->{b}" for a, b in itertools.permutations(BOXES, 2) if len({"b4", "b5"} & {a, b}) == 1]
    assert (first, again) == ([0, 0], [0, 0, 0])
    assert [{key: now[key] for key in old} for now, old in zip(later, earlier, strict=True)] == earlier
    assert [sorted(now.keys() - old.keys()) for now, old in zip(later, earlier, strict=True)] == [
        ["b4", "b5"],
        pairs,
        pairs,
    ]


def held_boxes(run_dir: Path) -> list[str]:
    """The boxes the run holds by its ownership log, each by its label's number, `b<n>`."""
    return sorted(f"b{label.rsplit('-', 1)[1]}" for label in fleet.Holdings(run_dir, LABEL).held().values())


def probed(run_dir: Path, names: tuple[str, ...]) -> None:
    """A probe record on PROBE's terms that timed every pair of `names` both ways into listeners that ran, as a probe
    before an add leaves it."""
    visits = [
        Visit(
            src=a,
            dst=b,
            round=1,
            refused=None,
            samples_ms=[0.1] * 2,
            failures=[],
            warmup_ms=[],
            requested=2,
            loadavg=[],
        )
        for a, b in itertools.permutations(names, 2)
    ]
    probe = Probe(inputs={}, connects=2, pause_s=0.001, listeners=dict.fromkeys(names), visits=visits, problems=[])
    records.write(run_dir, records.PROBE, probe)


# why: b4's and b5's ends close each listener's ssh session once it has run, as two Prague hosts' networks did
CLOSED = {"b4": ("lost", "listen 1"), "b5": ("lost", "listen 1")}
# why: b4's and b5's networks refuse every ssh call from here, as a network that drops every connection does
UNREACHABLE = {"b4": ("unreachable", ""), "b5": ("unreachable", "")}


@pytest.mark.model
@pytest.mark.assertion("PLACE-52")
@pytest.mark.parametrize(
    ("faults", "timed", "stages", "expected"),
    [
        pytest.param(CLOSED, (), 2, ([0, 0, 0, 0], [*BOXES[:3]]), id="two-networks-that-close-each-session"),
        pytest.param(
            dict.fromkeys(BOXES, ("lost", "listen 1")), (), 2, ([1, 0, 0, 0], [*BOXES]), id="every-session-at-once"
        ),
        pytest.param(UNREACHABLE, (), 3, ([1, 1, 2, 2], [*BOXES[:3]]), id="too-few-left-for-the-ring"),
        pytest.param(
            {"b4": ("drop", "connects 1"), "b5": ("drop", "connects 1")},
            BOXES[:4],
            2,
            ([0, 0, 0, 0], [*BOXES]),
            id="one-rounds-visits-lost-here-after-an-add",
        ),
        pytest.param(
            {"b5": ("drop", "listen 2"), "b1": ("drop", "listen 1 1")},
            BOXES[:4],
            2,
            ([1, 0, 0, 0], [*BOXES]),
            id="a-second-try-lost-here-too",
        ),
        pytest.param(
            dict.fromkeys(BOXES, ("drop", "listen 2")),
            (),
            2,
            ([1, 0, 0, 0], [*BOXES]),
            id="every-listener-lost-here-twice",
        ),
    ],
)
def test_a_probe_settles_each_box_it_times_before_it_ends(fake_net, faults, timed, stages, expected):
    """Run 2700's probe, its 15 boxes scaled to 5: b4's and b5's ends close each listener's ssh session once it has
    run, as two Prague hosts' networks did, which this machine's connection dropping never does, while b1 to b3 answer.
    The probe releases b4 and b5 and passes, since b1 to b3 seat the two-stage ring and its spare, and its rerun, burst
    and choose then seat a ring of them. When b4's and b5's networks refuse every ssh call under a three-stage seed,
    their second try fails too while b1 to b3 answer, so the probe releases them and fails, b1 to b3 seating no ring
    and spare, as does its rerun, and burst and choose refuse the failed probe. When every box's listener session
    closes at once, the probe keeps all five and fails, and its rerun times their pairs again and passes. After an
    add, b1 to b4 timed and b5 added, the first round holds b4 -> b5 and back alone, and when both visits get no
    answer, as this machine's link dropping as the round starts fails them, the probe times that pair again, which
    answers, so it keeps all five and passes. When b5's listener gets no answer twice and b1's fails in the second try
    beside it, the probe keeps all five and fails, and its rerun times their pairs again and passes; so it does when
    every box's listener gets no answer twice, no box then answering beside the others. A probe that failed on two
    refusals, or kept a box that answered a later call and failed for a rerun, ended a run that still held a ring, as
    2700's did; one that released every box once this machine lost its connection destroyed a healthy pool; one that
    judged a second try without its controls destroyed b5 for this machine's fault; and a rerun that judged only the
    boxes it released itself passed a run too short for its ring."""
    net = fake_net(list(BOXES))
    for name, (fault, words) in faults.items():
        (net.homes[name] / fault).write_text(words)
    net_run(net.run_dir, net.nodes, list(net.candidates.values()), {n: 64496 + i for i, n in enumerate(BOXES)})
    seed = structs.replace(records.read(net.run_dir, records.SEED, Seed), stages=stages)
    checked = structs.replace(
        records.read(net.run_dir, records.CHECK, Check), inputs=entries.digests(records.SEED, seed)
    )
    records.write(net.run_dir, records.SEED, seed)
    records.write(net.run_dir, records.CHECK, checked)
    if timed:
        probed(net.run_dir, timed)
    run = ["--run-dir", str(net.run_dir)]

    exits = [
        command.main(["probe", *run, *PROBE]),
        command.main(["probe", *run, *PROBE]),
        command.main(["burst", *run, *BURST]),
        command.main(["choose", *run]),
    ]

    assert (exits, held_boxes(net.run_dir)) == expected


@pytest.mark.model
@pytest.mark.assertion("PLACE-52")
@pytest.mark.parametrize(
    ("fills", "faults", "held", "pinned"),
    [
        pytest.param(("b5",), {}, [*BOXES], [], id="a-fill-that-passes"),
        pytest.param(
            ("b5",), {"udp_closed": ("b5",)}, [*BOXES[:4]], ["b5"], id="a-lone-fill-whose-udp-port-maps-to-nothing"
        ),
        pytest.param(
            ("b5", "b6"), {"gpu_fails": ("b5", "b6")}, [*BOXES[:4]], ["b5", "b6"], id="two-fills-whose-cards-both-fail"
        ),
    ],
)
def test_a_fill_rounds_check_judges_its_fills_beside_the_boxes_held_so_choose_runs(
    fake_net, trace_url, whois, fills, faults, held, pinned
):
    """Run a991's fill round, its 16 boxes scaled to 5: b1 to b3 passed their checks, and b4's host check call gets no
    answer, as this machine's link dropping for a moment fails it, so the check checks b4 again beside b1, which
    passes and stands as its entry. Probe and burst measure b1 to b4; the fills then join on b1's site, as add --fill
    leaves them, and the check after the add checks them alone. A fill that passes stays and choose seats its ring. A
    lone fill whose UDP port maps to a host port nothing answers on fails its second check while b1, checked again
    beside it, passes; and two fills whose cards both fail are judged beside b1 and b2, checked again. The check
    releases those fills, its record marking each refused for a fault of its own, which the placement history then
    remembers, and passes, and choose seats a ring of b1 to b4. A check that kept b4 with its failed entry checked it
    again after the add, its new entry staling the probe, so choose refused the run, as a991's did; one that judged
    the fills beside none but themselves kept them and failed, which ends `up` with every box released; and one whose
    record didn't say which boxes it refused so left the history to judge them again without b1 and b2."""
    net = fake_net([*BOXES[:4], *fills], **faults)
    (net.homes["b4"] / "drop").write_text("hostcheck 1")
    for name in ("b4", *fills):
        (net.homes[name] / "routes").mkdir()
        (net.homes[name] / "routes" / "127.0.0.1").write_text(CROSSING)
    scout, before = net.candidates["b1"], [net.candidates[name] for name in BOXES[:4]]
    joined = [
        structs.replace(net.candidates[name], host_id=scout.host_id, machine_id=scout.machine_id, fill_of="b1")
        for name in fills
    ]
    net_run(net.run_dir, net.nodes, before, {"b1": 64500, "b2": 64497, "b3": 64498}, trace_url)
    checked = records.read(net.run_dir, records.CHECK, Check)
    records.write(net.run_dir, records.CHECK, structs.replace(checked, hosts=checked.hosts[:3]))
    run = ["--run-dir", str(net.run_dir)]
    check = ["check", *run, "--trace-url", trace_url, "--echo-wait-s", "0.05", "--whois", whois]

    first = [command.main(check), command.main(["probe", *run, *PROBE]), command.main(["burst", *run, *BURST])]
    after_check = held_boxes(net.run_dir)
    seed = records.read(net.run_dir, records.SEED, Seed)
    records.write(net.run_dir, records.SEED, structs.replace(seed, candidates=[*before, *joined]))
    added = {c.instance_id: c.label for c in joined if c.instance_id is not None}
    fleet.Holdings(net.run_dir, LABEL).saw(added, "created")
    again = [command.main(check), command.main(["choose", *run])]
    marked = [host.name for host in records.read(net.run_dir, records.CHECK, Check).hosts if host.pinned]

    assert (first, after_check, again, held_boxes(net.run_dir)) == ([0, 0, 0], [*BOXES[:4]], [0, 0], held)
    assert marked == pinned
    assert records.read(net.run_dir, records.CHOICE, records.Choice).order


# why: the fields a burst leaves empty on an edge whose per-frame log gave no delivery, its window complete and its
# receiver's logs copied home
NO_DELIVERY = {"mean_delivery_ms": None, "slowest_delivery_ms": None}


@pytest.mark.model
@pytest.mark.assertion("PLACE-15")
@pytest.mark.parametrize(
    ("first", "cleared", "then", "rerun", "expected"),
    [
        pytest.param(
            "send 1", {}, "", ["burst", *BURST], ([0, 0], 0, [[], [], []]), id="a-rerun-after-b2s-send-failed"
        ),
        pytest.param(
            "", NO_DELIVERY, "", ["burst", *BURST], ([0, 0], 0, [[], [], []]), id="a-rerun-after-no-delivery"
        ),
        pytest.param(
            "", {}, "send 1", ["burst", *BURST, "--again"], ([0, 0], 0, [[], ["b2->b1"], []]), id="burst-again"
        ),
        pytest.param(
            "", {}, "connects 2", ["probe", *PROBE, "--again"], ([0, 0], 1, [["b2->b1"], [], ["b2"]]), id="probe-again"
        ),
    ],
)
def test_a_rerun_measures_each_entry_that_failed_again_and_again_measures_every_pair(
    fake_net, first, cleared, then, rerun, expected
):
    """b1 and b2 are probed and burst, then probed or burst again, b2's ssh calls holding a word failing as a
    connection lost for a moment fails them. When b2's send failed in the first burst, a plain rerun bursts that edge
    again and measures it, and when the first burst's record holds no delivery on either edge, as a burst whose
    per-frame logs gave none leaves it, a plain rerun bursts both again and reads their deliveries. Under --again, the
    probe or the burst measures both directions anew, so b2's visit or send failing now is what its record holds; the
    burst keeps b2, and the probe, b2's visit failing its second try too while b1 answers, releases it, b1 alone then
    seating no ring. A burst that kept a failed edge as done would leave it unmeasured on every rerun, a hop choose
    never weighs, and one
    that kept an edge with no delivery would have choose price it at its median rate, unchecked for a frame over 1 s;
    a step that ignored --again would keep the numbers a failed qualify asked to be measured again."""
    net = fake_net(["b1", "b2"])
    net_run(net.run_dir, net.nodes, list(net.candidates.values()), {})
    run, drop = ["--run-dir", str(net.run_dir)], net.homes["b2"] / "drop"
    drop.write_text(first)
    measures = [command.main(["probe", *run, *PROBE]), command.main(["burst", *run, *BURST])]
    burst = records.read(net.run_dir, records.BURST, Burst)
    records.write(
        net.run_dir, records.BURST, structs.replace(burst, edges=[structs.replace(e, **cleared) for e in burst.edges])
    )
    drop.write_text(then)

    status = command.main([*rerun, *run])
    visits = records.read(net.run_dir, records.PROBE, Probe).visits
    edges = records.read(net.run_dir, records.BURST, Burst).edges

    failed = [
        sorted(f"{v.src}->{v.dst}" for v in visits if v.refused),
        sorted(f"{e.src}->{e.dst}" for e in edges if e.problem or e.mean_delivery_ms is None),
        sorted({"b1", "b2"} - {*held_boxes(net.run_dir)}),
    ]
    assert (measures, status, failed) == expected


# units: bytes. A verify frame that crosses a 50 Mbit/s link in about 20 ms and a 200 Mbit/s one in about 5 ms, the
# first over the lap's 10 ms slack, so a lap that prices the 50 Mbit/s hop at a localhost burst's fraction of a ms
# misses; with each lap 0.04 s apart, 7 laps of 0.3 s, 3 after the warm-up
FRAME = 125_000
LAP = ["--seconds", "0.3", "--period-s", "0.04"]


@pytest.mark.model
@pytest.mark.assertion("PLACE-49")
@pytest.mark.parametrize(
    "others", [("b", "c"), ("b", "c", "d")], ids=["every box beside f lapped", "a box beside f no lap timed"]
)
def test_a_box_whose_laps_time_its_link_in_slow_takes_no_wide_hop_in(fake_net, others):
    """s and its fill f, on another machine of s's host, are one cluster, so the ring seats f with s excluded and e,
    another host of their network, in s's place, and b, c and in the second case d sit in networks of their own; the
    ring has a stage for each box but s and no spare. What flows into f runs at 50 Mbit/s, which probe and burst never
    read, since f takes s's pairs, and into b at 200, which the burst reads, so the first choice seats b at the head,
    its closing hop carrying only the plan, and a wide hop into f priced at s's figures. Its qualify misses, naming a
    hop into f at about 20 ms a frame, and the two laps time one hop into f each, from two boxes clean on every other
    hop, so the fault is f's link in: choose --held prices every hop into f at its slowest and seats f at the head,
    where the hop into it carries only the plan, a ring that qualifies. The missed lap named one hop into f, which its
    path alone may hold, and the reverse lap refuses nothing, so the user's placement history holds no machine, as
    after 76ba's and 169f's first qualifies. A choose that priced only the hops the laps timed would seat f behind the
    box beside it no lap timed, at s's figures, whose lap misses again; one that priced f by its scout's pairs alone
    would seat a wide hop into f in either ring; and a qualify that refused a machine on the reverse lap's hops would
    keep f's from every search for a day on one hop each lap timed."""
    net = fake_net(["s", "f", "e", *others], burst={"f": ("throttle", 50.0), "b": ("throttle", 200.0)})
    scout = net.candidates["s"]
    fill = structs.replace(net.candidates["f"], host_id=scout.host_id, fill_of="s")
    asns = {"s": 64496, "f": 64496, "e": 64496} | {name: 64497 + index for index, name in enumerate(others)}
    net_run(net.run_dir, net.nodes, [scout, fill, *(net.candidates[name] for name in ("e", *others))], asns)
    seed = records.read(net.run_dir, records.SEED, Seed)
    seed = structs.replace(seed, stages=len(others) + 2, spare=False, verify_bytes=FRAME)
    check = records.read(net.run_dir, records.CHECK, Check)
    records.write(net.run_dir, records.SEED, seed)
    records.write(net.run_dir, records.CHECK, structs.replace(check, inputs=entries.digests(records.SEED, seed)))
    run, apart = ["--run-dir", str(net.run_dir)], ["--exclude", "s"]

    statuses = [
        command.main(["probe", *run, *PROBE]),
        command.main(["burst", *run, *BURST]),
        command.main(["choose", *run, *apart]),
        command.main(["qualify", *run, *LAP]),
        command.main(["choose", *run, *apart, "--held"]),
        command.main(["qualify", *run, *LAP]),
    ]
    first = sorted((net.run_dir / "qualifies").glob("*.json"))[:1]
    named = [p for path in first for p in records.read(path.parent, path.name, Qualify).forward.problems]
    refused = [(entry.machine, entry.step) for entry in history.read(names.state_dir()).refused]

    head = records.read(net.run_dir, records.CHOICE, records.Choice).order[0]
    assert (statuses, head, any("->f at" in problem for problem in named), refused) == (
        [0, 0, 0, 1, 0, 0],
        "f",
        True,
        [],
    )


def act(net, words: str) -> int:
    """`words` acted on the run, and its exit: `check` or `seed` and the boxes then held, checked or as an add leaves
    them, each marked `!` failing (`net_run`); or a place step on its terms and the options after it, `probe!` one
    with every connect failed."""
    verb, *marked = words.split()
    if verb in {"check", "seed"}:
        boxes = [net.candidates[name.rstrip("!")] for name in marked]
        failing = tuple(name[:-1] for name in marked if "!" in name)
        net_run(net.run_dir, net.nodes, boxes, {}, gpu_fails=failing, checked=verb == "check")
        return 0
    step = verb.rstrip("!")
    terms = {"probe": PROBE, "burst": BURST}.get(step, [])
    status = command.main([step, "--run-dir", str(net.run_dir), *terms, *marked])
    if verb == "probe!":
        probe = records.read(net.run_dir, records.PROBE, Probe)
        visits = [structs.replace(v, samples_ms=[], failures=["ECONNREFUSED"] * v.requested) for v in probe.visits]
        records.write(net.run_dir, records.PROBE, structs.replace(probe, visits=visits))
    return status


@pytest.mark.model
@pytest.mark.assertion("PLACE-15")
@pytest.mark.parametrize(
    ("acts", "refusal", "expected"),
    [
        ("check b1 b2!|probe|check b1 b2|burst|choose", "probe.json was made from a check.json#b2", [0, 0, 0, 2, 2]),
        ("check b1|seed b1 b2|probe|choose", "check.json was made without b2", [0, 0, 2, 2]),
        ("check b1|probe|check b1 b2|burst|choose", "probe.json was made without b2", [0, 0, 0, 2, 2]),
        ("check b1|probe|burst|check b1 b2|probe|choose", "burst.json was made without b2", [0, 0, 0, 0, 0, 2]),
        ("check b1 b2|probe!|burst|probe|choose", "burst.json was made from a probe.json#b1>b2", [0, 0, 0, 0, 2]),
        ("check b1 b2|burst|probe|burst --again|choose", "no probe.json", [0, 2, 0, 0, 1]),
    ],
    ids=["check-rerun", "add-no-check", "add-no-probe", "add-no-burst", "probe-rerun", "burst-refused-then-again"],
)
def test_a_step_refuses_a_record_made_without_a_box_or_pair_the_run_holds(fake_net, capsys, acts, refusal, expected):
    """b1 and b2 are checked, probed and burst in six orders. A step exits 2 naming the record it reads when it was
    made before a check rerun found b2 direct, before b2 joined as an add leaves it, or before a probe rerun timed the
    pair. A burst refused before any probe records its refusal, which the burst under --again after the probe keeps as
    no burst, so choose reads the run and fails only as these checks' boxes, with no origin AS, leave it. A record
    held only to the inputs over its own entries read as current in each, and a refusal kept as a burst refuses every
    choose after it."""
    net = fake_net(["b1", "b2"])

    exits = [act(net, words) for words in acts.split("|")]

    assert (exits, capsys.readouterr().out.count(refusal)) == (expected, expected.count(2))


@pytest.mark.model
@pytest.mark.assertion("PLACE-39")
def test_probe_and_burst_skip_the_pairs_no_ring_can_hop_between(fake_net):
    """b2 sits on b1's vast machine, and b3 in b1's network on a machine of its own. The probe and the burst run only
    b2 to b3 and back, since no hop joins b1 with b2, on one host, or b1 with b3, in one network, and no round trip
    decides a site. A probe that timed b1 with b2 or b3, or a burst of either pair, spends the pool's box-hours on
    edges no ring can use."""
    net = fake_net(["b1", "b2", "b3"])
    machine = net.candidates["b1"].machine_id
    candidates = [structs.replace(c, machine_id=machine) if c.name == "b2" else c for c in net.candidates.values()]
    net_run(net.run_dir, net.nodes, candidates, {"b1": 64496, "b2": 64497, "b3": 64496})
    run = ["--run-dir", str(net.run_dir)]

    probed = command.main(["probe", *run, "--connects", "2", "--warmup", "0", "--pause-s", "0.001"])
    burst = command.main(["burst", *run, "--frames", "24", "--period-s", "0.01"])
    visits = records.read(net.run_dir, records.PROBE, Probe).visits
    edges = records.read(net.run_dir, records.BURST, Burst).edges

    assert (probed, sorted((v.src, v.dst) for v in visits)) == (0, [("b2", "b3"), ("b3", "b2")])
    assert (burst, sorted((e.src, e.dst) for e in edges)) == (0, [("b2", "b3"), ("b3", "b2")])


@pytest.mark.model
@pytest.mark.assertion("PLACE-39")
@pytest.mark.parametrize(
    ("moved", "expected"),
    [
        pytest.param({}, [("c1", "c2"), ("c1", "c3"), ("c2", "c3")], id="each-its-own-site"),
        pytest.param({"machine_id": 1001}, [("c1", "c3"), ("c2", "c3")], id="two-on-one-vast-machine"),
        pytest.param({"host_id": 1}, [("c1", "c3"), ("c2", "c3")], id="two-on-one-vast-host"),
        pytest.param(
            {"public_ip": "192.31.196.2"},
            [("c1", "c2"), ("c1", "c3"), ("c2", "c3")],
            id="two-hosts-in-one-public-24",
        ),
    ],
)
def test_the_probe_never_times_two_vast_candidates_on_one_machine_or_host(tmp_path, moved, expected):
    """A run's seed of three vast candidates, each in a network of its own and on a vast machine, host and public /24
    of its own, has the probe time all three pairs. Moved onto c1's machine (1001) or host (1), c2 shares c1's host,
    which no hop joins to itself, so the probe times only c3 with each; moved into c1's /24 at 192.31.196.2, c2 is
    still another host, so the probe times all three. Host keys that dropped the machine or the host would time and
    burst two candidates no hop joins, and ones that kept the /24 would lose a hop between two hosts the ring can
    seat side by side."""
    run_folder(tmp_path, ("c1", "c2", "c3"))
    seed = records.read(tmp_path, records.SEED, Seed)
    candidates = [structs.replace(c, **moved) if c.name == "c2" else c for c in seed.candidates]
    records.write(tmp_path, records.SEED, structs.replace(seed, candidates=candidates))
    reading = records.Reading(tmp_path)

    assert sites.timed_pairs(reading, readings.seed(reading), ("c1", "c2", "c3")) == expected


SEED = ["seed", "--owner", "erfan", "--max-usd", "1.0", "--hours", "1.0", "--stages", "2"]
CLOUD = [*SEED, "--no-outside-guard", "--cloud"]
# why: any file that exists stands for an approved prereg at parse, which reads only that it is a file
GCP = [*SEED, "--prereg", __file__, "--cloud"]
# why: an 11-stage ring's seed with one AWS box beside its GCP boxes, whose share each row names last
ELEVEN = [*GCP[:-1], "--no-outside-guard", "--stages", "11", "--cloud", "aws:us-east-1=1", "--cloud"]
# why: four GCP boxes, one a zone, since a ring seats one stage a cloud zone
FOUR_ZONES = [
    "gcp:us-east4-b=1",
    "--cloud",
    "gcp:us-east4-c=1",
    "--cloud",
    "gcp:us-east5-a=1",
    "--cloud",
    "gcp:us-east5-b=1",
]


@pytest.mark.unit
@pytest.mark.assertion("PLACE-17")
@pytest.mark.parametrize(
    ("argv", "refusal"),
    [
        pytest.param(["burst", "--frames", "23"], "'23' is under 24", id="frames-short-of-a-window"),
        pytest.param(["burst", "--frames", "0"], "'0' is under 24", id="no-frames"),
        pytest.param(["burst", "--period-s", "0"], "'0' is not a finite number above zero", id="no-period"),
        pytest.param(["qualify", "--seconds", "nan"], "'nan' is not a finite", id="lap-window-not-a-number"),
        pytest.param(["probe", "--connects", "0"], "'0' is under 1", id="no-connects"),
        pytest.param(["probe", "--warmup", "-1"], "'-1' is under 0", id="negative-warm-up"),
        pytest.param(["probe", "--pause-s", "inf"], "'inf' is not a finite", id="endless-pause"),
        pytest.param(["gate", "--connects", "0"], "'0' is under 1", id="gate-without-connects"),
        pytest.param(
            [*SEED, "--stages", "3", "--count", "3"],
            "--count 3 is under 4, the fewest clusters that seat the 3-stage ring and its spare",
            id="no-spare",
        ),
        pytest.param([*SEED, "--count", "0"], "'0' is under 2", id="no-candidates"),
        pytest.param([*SEED, "--stages", "44"], "43 layers make no ring of 44 stages", id="stages-past-the-layers"),
        pytest.param([*SEED, "--hours", "0"], "'0' is not a finite", id="no-hours"),
        pytest.param([*SEED, "--max-usd", "inf"], "'inf' is not a finite", id="no-spend-ceiling"),
        pytest.param([*SEED, "--max-download-usd-per-gb", "0"], "'0' is not a finite", id="no-paid-download-passes"),
        pytest.param([*SEED, "--max-download-usd-per-gb", "inf"], "'inf' is not a finite", id="any-download-passes"),
        pytest.param([*SEED, "--drafts", "-1"], "'-1' is under 0", id="negative-drafts-shrink-every-frame-priced"),
        pytest.param([*SEED, "--drafts", "33"], "'33' is over 32", id="drafts-past-what-a-round-carries"),
        pytest.param([*SEED, "--transport", "tcp"], "invalid choice: 'tcp'", id="links-that-prove-no-key"),
        pytest.param(["check", "--echo-wait-s", "1e308"], "'1e308' is over 60.0 s", id="an-echo-that-never-ends"),
        pytest.param(["check", "--echo-wait-s", "61"], "'61' is over 60.0 s", id="a-wait-no-echo-needs"),
        pytest.param(
            [*SEED, "--max-hop-ms", "40"],
            "--max-hop-ms 40 is past a ring's that is not a smoke ring (--smoke) hop ceiling of 25 ms",
            id="a-raised-ceiling-on-a-ring-that-is-not-a-smoke-ring",
        ),
        pytest.param(
            [*SEED, "--smoke", "--max-hop-ms", "121"],
            "--max-hop-ms 121 is past a smoke ring's hop ceiling of 120 ms",
            id="a-smoke-ring-past-its-own-ceiling",
        ),
        pytest.param([*SEED, "--mean-hop-ms", "0"], "'0' is not a finite", id="no-mean-a-ring-meets"),
        pytest.param([*SEED, "--machine", "150468"], "--machine needs --machine-wait-s", id="a-hunt-without-a-bound"),
        pytest.param(
            [*SEED, "--machine", "150468@61", "--machine-wait-s", "60"],
            "joins after the hunt's end",
            id="a-machine-the-hunt-never-looks-at",
        ),
        pytest.param([*SEED, "--machine-wait-s", "60"], "bounds a hunt only --machine starts", id="a-bound-alone"),
        pytest.param(
            [*SEED, "--machine", "150468@60s", "--machine-wait-s", "60"],
            "names no vast machine",
            id="a-time-with-a-unit",
        ),
        pytest.param([*SEED, "--machine", "150468", "--machine-wait-s", "86401"], "more than 24", id="past-a-day"),
        pytest.param(
            [*SEED, "--machine", "150468", "--machine-wait-s", "1e3"], "no number of seconds", id="no-digits"
        ),
        pytest.param(
            [*SEED, "--machine", "150468", "--machine", "150468@30", "--machine-wait-s", "60"],
            "--machine 150468 is named twice",
            id="a-machine-named-twice",
        ),
        pytest.param([*SEED, "--machine", "dallas", "--machine-wait-s", "60"], "names no vast machine", id="no-id"),
        pytest.param(
            [*CLOUD, "aws:us-east-1=1", "--machine", "150468", "--machine-wait-s", "60"],
            "a seed that hunts a --machine rents no cloud boxes yet",
            id="aws-beside-a-hunt",
        ),
        pytest.param([*SEED, "--cloud", "aws:us-east-1=1"], "pass --no-outside-guard", id="aws-with-no-outside-guard"),
        pytest.param([*CLOUD, "aws:us-west-2=1"], "is not aws:<region>=<n>", id="aws-region-no-guard-covers"),
        pytest.param([*CLOUD, "aws:us-east-1=0"], "is not aws:<region>=<n>", id="no-aws-boxes"),
        pytest.param(
            [*CLOUD, "aws:us-east-1=1", "--cloud", "aws:us-east-1=1"], "names a place twice", id="a-region-twice"
        ),
        pytest.param([*SEED, "--cloud", "gcp:us-east4-a=1"], "or gcp:<zone>=<n>", id="a-zone-with-no-g4"),
        pytest.param(
            [*SEED, "--cloud", "gcp:us-east4-c=1"],
            "refused: a GCP box rents only under an approved prereg, and no --prereg is named",
            id="gcp-with-no-prereg",
        ),
        pytest.param(
            [*SEED, "--prereg", "no-such/prereg.md", "--cloud", "gcp:us-east4-c=1"],
            "--prereg no-such/prereg.md is no file",
            id="gcp-under-a-prereg-that-is-no-file",
        ),
        pytest.param(
            [*GCP, "gcp:us-east4-c=1", "--cloud", "gcp:europe-west4-a=1"],
            "2 on gcp, over the 1 of one network a 2-stage ring holds",
            id="gcp-past-half-the-stages-over-two-zones",
        ),
        pytest.param(
            [*CLOUD, "aws:us-east-1=1", "--cloud", "aws:eu-west-2=1"],
            "2 on aws, over the 1 of one network a 2-stage ring holds",
            id="aws-past-half-the-stages-over-two-regions",
        ),
        pytest.param(
            [*GCP, "gcp:us-east4-c=2"],
            "--cloud gcp:us-east4-c=2 rents more than one box in one cloud zone or AWS region",
            id="two-boxes-in-one-zone",
        ),
        pytest.param(
            [*CLOUD, "aws:us-east-1=1", "--stages", "10", "--count", "20"],
            "20 members need 63 rules in a security group, over its 60",
            id="more-members-than-a-group-admits",
        ),
        pytest.param(
            [*ELEVEN, *FOUR_ZONES, "--count", "12", "--alternate"],
            "an alternating 11-stage ring and its spare need 8 vast boxes beside 4 GCP boxes, and the seed rents 7",
            id="an-alternating-seed-whose-aws-box-leaves-no-vast-spare",
        ),
        pytest.param(
            [*ELEVEN, *FOUR_ZONES, "--cloud", "gcp:us-east5-c=1", "--count", "11", "--no-spare", "--alternate"],
            "an alternating 11-stage ring needs 6 vast boxes beside 5 cloud boxes, and the seed rents 5",
            id="an-alternating-seed-whose-clouds-together-leave-a-vast-seat-empty",
        ),
    ],
)
def test_a_bound_out_of_its_range_is_refused_at_the_command_line(tmp_path, capsys, argv, refusal):
    """Every count out of its range (frames under the 4 warm-up frames and the 20 a window's summary needs, no
    connects, a negative warm-up, candidates under the sites that seat the ring and its spare, stages past V4 Flash's
    43 layers, which no cut holds, drafts under 0 or over the 32 a round carries, since K sizes the frames every box
    is priced for) and every money, time or distance bound
    that is not a finite number above zero exits 2 at parse, naming why, before a record is read or a box is reached,
    and so does a hop ceiling past 25 ms of round trip on a ring that is not a smoke ring, or past 120 ms on a smoke
    ring, a mean hop bar of 0, and a seed's hunt that cannot run as named: no bound, a bound with no machine, a machine
    joining after its end, a time with a unit, a wait past a day or not in digits, one named twice, or no machine id.
    So does a seed's AWS share before any AWS call: one beside a hunt, one without --no-outside-guard while the guard's
    role doesn't exist, one in a region no guard queue covers or of no box, a region named twice, AWS boxes over half
    the stages across its regions, which are one network, and more members than one security group's 60 rules admit at
    four a member and two for the operator; and a GCP share before any GCP call: a zone that offers no G4, one with no
    --prereg or one naming no file, and GCP boxes over half the stages across two zones, which are one network; and an
    alternating seed whose vast boxes, its count less every cloud box, can't seat the ring beside its GCP boxes and
    keep a vast spare, or with no spare beside its GCP and AWS boxes, before any rental, and a seed whose ring's links
    would prove no key. Read as given, zero frames left a burst's summary empty and failed on the box, a raised ceiling
    on a measured ring would place it over hops the bar refuses, a mean bar of 0 would refuse every ring, a hunt with
    no bound would never end, a hunt beside AWS boxes would bound their calls by a deadline its find then moves and
    rent them though its machine's create was refused, an AWS box rented without its outside guard's role named bills
    past the laptop's death without the prereg that allows it, a GCP box rented with no prereg would run before the
    live check has seen its guards fire, a share past half rents boxes no ring can place, a negative K prices each
    box's frames under what it moves, so a set past the ceiling passes it, an alternating seed short of vast boxes
    rents a ring choose refuses, stages past the layers rent boxes for a ring the launcher can't cut, and a ring on
    plain TCP would send its frames across the internet to whoever answers at a stage's address, since its links prove
    no key."""
    with pytest.raises(SystemExit, match=r"^2$"):
        command.main([argv[0], "--run-dir", str(tmp_path), *argv[1:]])

    assert refusal in capsys.readouterr().err


@pytest.mark.unit
@pytest.mark.assertion("PLACE-16")
def test_a_record_that_does_not_read_is_refused_in_one_line(tmp_path, capsys, monkeypatch):
    """A release over a seed record whose first box id is vast's 7001 written as text exits 2 with one line that says
    it was refused and what to do, and no traceback. A command that let the decode error out would end in a traceback
    and exit 1, with the operator left to read the stack for which record broke."""
    monkeypatch.setenv("VAST_API_KEY", "stand-in")
    seed = json.loads((Path(__file__).with_name("goldens") / records.SEED).read_text())
    seed["candidates"][0]["instance_id"] = "7001"
    (tmp_path / records.SEED).write_text(json.dumps(seed))

    status = command.main(["release", "--run-dir", str(tmp_path), "--all"])
    printed = capsys.readouterr()

    assert (status, printed.out.count("\n"), printed.err) == (2, 1, "")
    assert (
        "refused: a record in the run folder does not read" in printed.out,
        "candidates[0].instance_id" in printed.out,
    ) == (True, True)


@pytest.mark.unit
@pytest.mark.assertion("PLACE-17")
@pytest.mark.parametrize(
    ("argv", "field", "value"),
    [
        pytest.param(["burst", "--frames", "24"], "frames", 24, id="the-frames-a-window-needs"),
        pytest.param([*SEED, "--count", "3"], "count", 3, id="the-stages-and-their-spare"),
        pytest.param(
            [*SEED, "--stages", "8", "--no-spare", "--count", "8"], "count", 8, id="eight-stages-on-8-clusters"
        ),
        pytest.param(SEED, "count", 5, id="twice-the-stages-and-a-spare-by-default"),
        pytest.param(["probe", "--warmup", "0"], "warmup", 0, id="no-warm-up"),
        pytest.param(
            [*SEED, "--machine", "150468@60", "--machine-wait-s", "60"],
            "machine",
            [hunt.Wanted(machine=150468, joins_s=60.0)],
            id="a-machine-joining-at-the-hunts-last-look",
        ),
        pytest.param(
            [*ELEVEN, *FOUR_ZONES, "--count", "13", "--alternate"],
            "count",
            13,
            id="an-alternating-seed-with-a-vast-box-for-every-seat-gcp-leaves-and-a-spare",
        ),
        pytest.param(
            [*ELEVEN, *FOUR_ZONES, "--count", "11", "--no-spare", "--alternate"],
            "count",
            11,
            id="an-alternating-seed-with-no-spare-whose-aws-box-takes-a-cloud-seat",
        ),
        pytest.param([*ELEVEN, *FOUR_ZONES, "--count", "12"], "count", 12, id="the-same-seed-not-alternating"),
    ],
)
def test_a_bound_at_its_floor_is_taken_as_given(tmp_path, argv, field, value):
    """The fewest frames a window's summary needs (24), the stages and their spare as the candidate count, the eight
    clusters that seat MiMo's 8 stages with no spare, one a cluster, no warm-up
    connects and a machine joining the hunt at its last look parse as given, and the count is twice the stages and a
    spare when none is given. So does an alternating 11-stage seed beside 4 GCP boxes and 1 AWS box with 8 vast boxes,
    7 for the seats GCP leaves and a spare, or with no spare 6, its AWS box taking the fifth cloud seat, and the same
    seed with 7 vast boxes that isn't alternating. A floor one too high would refuse the smallest run that can place a
    ring."""
    args = command.parse_arguments([argv[0], "--run-dir", str(tmp_path), *argv[1:]])

    assert getattr(args, field) == value


@pytest.mark.unit
@pytest.mark.assertion("PLACE-15")
def test_a_step_refuses_a_record_made_from_another_version_of_one_it_read(tmp_path):
    """Choose reads the probe record; another process then publishes a newer probe record and a burst made from it,
    and choose reads that burst. It refuses, naming the probe, and records the refusal over the choice, since no one
    snapshot of the run folder holds both records it read. A step that took the burst's digests in place of its own
    would record a choice made from the newer probe while it computed with the older one, and a lossy edge the newer
    probe marked could still close the ring."""
    run_folder(tmp_path)
    reading = records.Reading(tmp_path, writes=records.CHOICE)
    reading.current(records.PROBE, Probe)
    older = records.read(tmp_path, records.PROBE, Probe)
    records.write(tmp_path, records.PROBE, structs.replace(older, pause_s=0.5))
    terms = b'{"connects":3,"pause_s":0.5,"listeners":{},"visits":[]}'
    burst = records.read(tmp_path, records.BURST, Burst)
    records.write(
        tmp_path, records.BURST, structs.replace(burst, inputs={"probe.json#terms": hashlib.sha256(terms).hexdigest()})
    )

    with pytest.raises(records.StepRefusedError, match=r"probe\.json#terms changed while this step read its inputs"):
        reading.current(records.BURST, Burst)

    assert records.read(tmp_path, records.CHOICE, records.Step).problems == [
        "probe.json#terms changed while this step read its inputs; run it again"
    ]
