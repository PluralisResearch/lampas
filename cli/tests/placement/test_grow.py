"""`place seed --partial` and `place add` (PLACE-44) on the stand-in vast and the fake boxes (`conftest.py`): a pool
grown after its seed under the seed's terms, and checked whole."""

import json
import re
from datetime import UTC, datetime
from pathlib import Path

import pytest
from msgspec import structs

from pluralis.cli.lines import PLACE_COMMAND
from pluralis.cli.placement import command, extensions, fleet, grow, records, seed_records
from pluralis.testing.fleet_stand_in import (
    ADDRESSES,
    OTHER,
    chose,
    instance,
    listed,
    listing,
    offer,
    provider,
    seed_args,
)

# why: the deadline and label the on-start hands the deadline guard it starts
GUARD_ARGUMENTS = re.compile(r"/root/deadline-guard\.sh (\d+) (\S+) ")
# units: seconds each TCP probe of a TLS ring's port waits for its echo, a loopback round trip's many times over
TCP_WAIT_S = 1.0
# why: the GCP box's address and the added vast box's, documentation ones the stand-in ssh reaches by port alone
GCP_ADDRESS, ADDED_ADDRESS = "192.0.2.20", "192.0.2.44"


def said(capsys: pytest.CaptureFixture[str]) -> list[str]:
    """The lines printed since the last read, each without its time."""
    return [line.split(" ", 1)[1] for line in capsys.readouterr().out.splitlines()]


@pytest.mark.model
@pytest.mark.assertion("PLACE-44")
def test_a_partial_seed_grows_by_add_into_one_pool_the_check_reads_whole(fake_net, tmp_path, capsys, trace_url, whois):
    """A two-stage ring and its spare need three candidates, but vast lists two offers apart, so `seed --partial` rents
    c1 and c2 and fails, naming the one more and the add that rents it. vast then lists offer 3 on a third host beside
    offer 4, cheaper but on c1's host and machine at another /24, a site apart that seats no spare. A box at 0.10 USD
    an hour costs about 0.139 USD to its guard, so an add under the seed's 0.35 USD cap is refused at about 0.42 before
    any create; with --max-usd 0.6, and the key folder c3 a create whose answer was lost left, it rents c4 on offer 3
    under the seed's label, its guard armed for the run's guard instant, logs that cap with c4's spend, and passes, c4
    naming its own wait for ssh answers apart from c1's and c2's, and the check then passes all three hosts. A seed
    that refused the short area or named no add, an add that rented past the cap or on c1's host, reused a number or a
    key folder, armed another instant or left its spend unlogged, one whose boxes named no wait, which leaves the
    placement history judging an add's silent boxes beside the seed's answering ones, and a check of the seed's two
    alone each fail here."""
    net = fake_net(["b1", "b2", "b3"])
    vast, run_dir = tmp_path / "vast", tmp_path / "placement"
    listed = [offer(n, 0.1, n, ADDRESSES[n - 1], "Testland, XX") for n in (1, 2, 3)]
    beside = offer(4, 0.05, 1, ADDRESSES[3], "Testland, XX")
    made = {str(n): instance(net.candidates[f"b{n}"], n) for n in (1, 2, 3)}
    (vast / "created.json").write_text(json.dumps(made | {"4": instance(net.candidates["b3"], 4)}))
    (vast / "offers.json").write_text(json.dumps(listed[:2]))
    add = ["add", "--run-dir", str(run_dir)]

    seeded = command.seed_step(seed_args(run_dir, 3, "--partial", "--max-usd", "0.35"), pause_s=0.0)
    seed_said = said(capsys)
    (vast / "offers.json").write_text(json.dumps([*listed, beside]))
    capped = command.main(add)
    cap_said = said(capsys)
    (run_dir / fleet.BOXES / "c3").mkdir()
    added = grow.add_step(command.parse_arguments([*add, "--max-usd", "0.6"]), pause_s=0.0)
    grown = records.read(run_dir, records.SEED, seed_records.Seed)
    guard_utc = fleet.guard_deadline(int(datetime.fromisoformat(grown.deadline_utc).timestamp()))
    for c in grown.candidates:
        armed = f"armed: instance {c.instance_id} labelled {c.label} destroys itself at {guard_utc}"
        (net.homes[f"b{c.host_id}"] / "deadline-guard.log").write_text(f"2026-11-24T00:00:00Z {armed}\n")
    check = ["check", "--run-dir", str(run_dir), "--trace-url", trace_url, "--echo-wait-s", str(TCP_WAIT_S)]
    checked = command.check_step(command.parse_arguments([*check, "--whois", whois]), pause_s=0.0)
    hosts = records.read(run_dir, records.CHECK, records.Check).hosts
    onstarts = [json.loads(line) for line in (vast / "onstarts.jsonl").read_text().splitlines()]
    label = f"erfan-place-{grown.run}"

    short = (
        "failed: the sites of 2 answering candidates seat the 2-stage ring but no spare in a cluster apart from it; "
        "add 1 more, then check the pool"
    )
    assert (seeded, seed_said[-2:]) == (
        1,
        [short, f"next {PLACE_COMMAND} add --run-dir {run_dir.resolve()} --count 1"],
    )
    refused = r"refused: adding 1 would bring the run's estimate to about 0\.42 USD .*, over its 0\.35 USD cap; .*"
    assert (capped, re.fullmatch(refused, cap_said[-1]) is not None) == (2, True)
    assert [(c.name, c.label, c.offer_id, c.state) for c in grown.candidates] == [
        (f"c{n}", f"{label}-{n}", offer, "answering") for n, offer in ((1, 1), (2, 2), (4, 3))
    ]
    seed_wait, c2_wait, add_wait = (c.waited_utc for c in grown.candidates)
    assert (c2_wait, isinstance(add_wait, str), add_wait != seed_wait) == (seed_wait, True, True)
    (line,) = extensions.additions(run_dir)
    assert (line.names, line.guard_utc, line.max_usd, line.estimate_usd) == (
        ["c4"],
        guard_utc,
        0.6,
        pytest.approx(0.139, abs=0.002),
    )
    assert [GUARD_ARGUMENTS.findall(row["onstart"]) for row in onstarts] == [
        [(str(guard_utc), f"{label}-{n}")] for n in (1, 2, 4)
    ]
    assert (added, checked, [(h.name, h.problems) for h in hosts]) == (0, 0, [(f"c{n}", []) for n in (1, 2, 4)])


@pytest.mark.model
@pytest.mark.assertion("PLACE-44")
@pytest.mark.parametrize(
    ("fault", "settled"),
    [
        pytest.param({}, ("answering", [7001, 7002, 7005]), id="its-box-answers"),
        pytest.param({"intended_status": "stopped"}, ("destroyed", [7001, 7002]), id="its-box-never-runs"),
    ],
)
def test_a_stopped_add_logged_its_replacement_first_and_its_rerun_settles_it_before_refusing(
    fake_net, tmp_path, capsys, fault, settled
):
    """After a partial seed of c1 and c2, vast lists offer 3 at 0.10 USD an hour and offer 5 at 0.30, refuses the
    create on offer 3 as an offer it no longer has, and refuses to attach c3's key once offer 5's box is made. So add
    moves c3 to offer 5 and stops, exit 3, naming the rerun, its log holding c3's 0.139 USD as picked and, written
    before offer 5's create, the 0.236 more it costs. vast then lists nothing apart from the run's boxes, and the rerun
    of add --count 2 first waits on c3: answering, it's kept; never running, it's destroyed and its host passed over.
    Only then is it refused, exit 2, for the one more it can't rent. An add that logged the replacement after its last
    create left the run's estimate short of its spend once that create's call failed; a rerun that rented or refused
    before its waits left c3 created and billing, which no check reads; one that skipped no host whose box never ran
    would rent offer 5 again."""
    net = fake_net(["b1", "b2", "b3"])
    vast, run_dir = tmp_path / "vast", tmp_path / "placement"
    pool = [offer(n, 0.1, n, ADDRESSES[n - 1], "Testland, XX") for n in (1, 2)]
    dearer = offer(5, 0.3, 5, ADDRESSES[3], "Testland, XX")
    made = {str(n): instance(net.candidates[f"b{n}"], n) for n in (1, 2)}
    c3_box = instance(net.candidates["b3"], 5) | {"attach_refused": True} | fault
    (vast / "created.json").write_text(json.dumps(made | {"5": c3_box}))
    (vast / "offers.json").write_text(json.dumps(pool))
    add = ["add", "--run-dir", str(run_dir), "--max-usd", "1.0"]
    command.seed_step(seed_args(run_dir, 3, "--partial"), pause_s=0.0)
    (vast / "offers.json").write_text(json.dumps([*pool, offer(3, 0.1, 3, ADDRESSES[2], "Testland, XX"), dearer]))
    said(capsys)

    stopped = command.main(add)
    stop_said = said(capsys)
    (vast / "offers.json").write_text(json.dumps([*pool, dearer]))
    rerun = command.main([*add, "--count", "2"])
    rerun_said = said(capsys)
    record = records.read(run_dir, records.SEED, seed_records.Seed)

    assert (stopped, stop_said[-1].endswith(f"a box may exist: {grow.AGAIN}")) == (3, True)
    assert [(line.names, line.estimate_usd) for line in extensions.additions(run_dir)] == [
        (["c3"], pytest.approx(0.139, abs=0.002)),
        (["c3"], pytest.approx(0.236, abs=0.002)),
    ]
    assert (rerun, rerun_said[-1].startswith("refused: no offer in 'Testland, XX' passes the seed's rule")) == (
        2,
        True,
    )
    assert ([(c.name, c.offer_id) for c in record.candidates], (record.candidates[2].state, listed(vast))) == (
        [("c1", 1), ("c2", 2), ("c3", 5)],
        settled,
    )


# why: an add's offers in Testland, each on a host of its own: 1 to 4 at 0.10 USD an hour, and 7 at 0.50, a second
# card of c1's machine listing a 300 Mbit/s uplink on c1's site, the lowest any read lists there, which every row's
# record keeps; and two listings at the refusal of an offer vast no longer has: once it made c3's
# box on offer 3 and refused 4, 4 beside 12, a card at 0.10 on a host of its own at c1's /24, and two cards at 0.30 on
# host 5's machine, 5 and 6, but no longer 3, as vast stops listing an offer once it's rented, nor 7; and once it
# refused 3, 4 beside 8, a card at 0.30 on c1's machine at 4's /24, which joins 4 to c1's cluster and vouches for 7,
# and 9 at 0.30 on a host and network of its own; and 4 at 0.68 listing a 900 Mbit/s uplink on its site
ONE, TWO, THREE, FOUR = (offer(n, 0.1, n, ADDRESSES[n - 1], "Testland, XX") for n in (1, 2, 3, 4))
SEVEN = offer(7, 0.5, 1, "192.31.196.70", "Testland, XX") | {"inet_up": 300.0}
C1_UPLINK = {"1@192.31.196": seed_records.Site(uplink_mbit_s=300.0)}
PAST_FOUR = [
    FOUR,
    offer(12, 0.1, 12, "192.31.196.12", "Testland, XX"),
    *(offer(n, 0.3, 5, "192.88.99.15", "Testland, XX") for n in (5, 6)),
]
PAST_THREE = [FOUR, offer(8, 0.3, 1, "192.88.99.88", "Testland, XX"), offer(9, 0.3, 9, "192.0.2.9", "Testland, XX")]
OVER_CAP = [FOUR | {"dph_total": 0.68, "inet_up": 900.0}]
# units: USD. An add prices the time remaining to the deadline, so its displayed estimate falls as the seed runs.
CAP_LINE = r"stopped renting: the run's estimate at vast's latest prices is about {} USD, over its 1\.00 USD cap"


@pytest.mark.model
@pytest.mark.assertion("PLACE-42")
@pytest.mark.parametrize(
    ("seed_options", "then", "boxes", "expected"),
    [
        pytest.param(
            (),
            PAST_FOUR,
            {3: "b3", 5: "b4", 12: "b4"},
            (
                0,
                [(3, "answering", 0.1), (5, "answering", 0.3)],
                {**C1_UPLINK, "5@192.88.99": seed_records.Site(cards=[6])},
                "",
            ),
            id="the-next-offer-vast-lists-takes-its-place",
        ),
        pytest.param(
            (),
            PAST_THREE,
            {9: "b3", 4: "b4"},
            (0, [(9, "answering", 0.3), (4, "not_created", 0.1)], C1_UPLINK, ""),
            id="a-pick-the-listing-joins-to-a-held-box-has-no-box",
        ),
        pytest.param(
            (),
            [FOUR, PAST_THREE[1] | {"public_ipaddr": "192.175.48.88"}, PAST_THREE[2]],
            {3: "b3", 9: "b4"},
            (0, [(3, "answering", 0.1), (9, "answering", 0.3)], C1_UPLINK, ""),
            id="a-box-the-listing-joins-to-a-held-box-still-seats-with-the-refill",
        ),
        pytest.param(
            (),
            OVER_CAP,
            {4: "b4"},
            (1, [(3, "not_created", 0.1), (4, "not_created", 0.68)], C1_UPLINK, CAP_LINE.format(r"1\.(08|09|10)")),
            id="the-read-prices-the-run-past-its-cap",
        ),
        pytest.param(
            ("--no-spare",),
            OVER_CAP,
            {4: "b4"},
            (0, [(3, "not_created", 0.1), (4, "not_created", 0.68)], C1_UPLINK, CAP_LINE.format(r"1\.0[789]")),
            id="a-price-stop-keeps-the-ring-that-already-answers",
        ),
    ],
)
def test_an_add_whose_offer_vast_no_longer_has_rents_the_next_offer_vast_lists_at_the_refusal(
    fake_net, tmp_path, capsys, seed_options, then, boxes, expected
):
    """After a partial seed rents c1 and c2 on offers 1 and 2, vast lists offers 3 and 4 at 0.10 USD an hour and 7, a
    card of c1's machine, at 0.50, and add --count 2 picks 3 and 4 under the run's 1.00 USD cap. When vast makes c3's
    box on offer 3, refuses offer 4 as an offer it no longer has and at the refusal lists 4 beside a card at 0.10 on
    c1's /24 and two cards at 0.30 on host 5's machine, 5 and 6, the add passes over the card in c1's cluster and moves
    c4 to offer 5, exit 0, and the record lists host 5's site with its other card free. When vast refuses offer 3 and
    then lists 4 beside an offer on c1's machine at 4's /24 and 9 at 0.30 on its own, c3 moves to offer 9 and c4 has
    no box, since 4 then stands in c1's cluster, exit 0; that read lists c1's machine, so 7, which it no longer lists,
    judges the plan alone, and c1's site keeps no free card. If vast creates c3 and refuses c4, a card on c1's host at
    c3's /24 joins those boxes. Their cluster still seats the ring and spare with c2 and offer 9, so c4 rents 9, exit
    0. Every record keeps c1's site at 300 Mbit/s, 7's uplink, though the last read lists nothing there. An add that
    moved c4 by its own read found only offer 7 there, past the cap, and left c4 with no box; one whose rule at the
    refusal knew that read's offers alone crashed on c3's box; one whose record kept its own read's sites left host 5's
    free card out of the ring's places; one that kept a move apart from the add's own picks alone rented a second box
    in c1's cluster; one that kept 4 as the read it was picked from judged it rented a second box in c1's cluster; and
    one that read a site's uplink from its last read alone dropped c1's. With only 4 left at 0.68 USD/h, its 0.825
    USD brings the run to 1.10 USD, over its 1.00 cap, and the two answering boxes lack a spare, exit 1. With
    --no-spare the two boxes seat the ring. Its estimate still passes the cap, about 1.08 USD after counting the
    cheapest box only to its release, so the add stops renting and exits 0. An add that failed solely on the stop would
    give up a usable ring. Charging the whole estimate to the remaining candidate gives the operator the wrong price.
    Both adds record c4 at 0.68 so a later add can credit the unused hours at the rate the estimate holds, and neither
    records the site whose 900 Mbit/s uplink 4 lists, since the run made no box there. A record that took a vouched
    row as listed would show 7 free on c1's site, and one that counted c4 as a box would record a site the run never
    rented."""
    net = fake_net(["b1", "b2", "b3", "b4"])
    vast, run_dir = tmp_path / "vast", tmp_path / "placement"
    rows = {row["id"]: row for row in [ONE, TWO, THREE, FOUR, SEVEN, *then]}
    made = {
        str(n): instance(net.candidates[b], n) | {"public_ipaddr": rows[n]["public_ipaddr"]}
        for n, b in ({1: "b1", 2: "b2"} | boxes).items()
    }
    (vast / "created.json").write_text(json.dumps(made))
    (vast / "offers.json").write_text(json.dumps([ONE, TWO]))
    command.seed_step(seed_args(run_dir, 3, "--partial", *seed_options), pause_s=0.0)
    (vast / "offers.json").write_text(json.dumps([THREE, FOUR, SEVEN]))
    (vast / "offers-next.json").write_text(json.dumps([then]))
    status, placed, sites, stop_line = expected

    added = command.main(["add", "--run-dir", str(run_dir), "--count", "2"])
    record = records.read(run_dir, records.SEED, seed_records.Seed)

    stops = [line for line in said(capsys) if line.startswith("stopped renting")]
    assert added == status
    assert [(c.offer_id, c.state, c.usd_per_hour) for c in record.candidates] == [
        (1, "answering", 0.1),
        (2, "answering", 0.1),
        *placed,
    ]
    assert record.sites == sites
    assert re.fullmatch(stop_line, "\n".join(stops)) is not None


def gcp_seeded(net, project: Path, trace_url: str, catalog_url: str, tmp_path: Path) -> Path:
    """The seed of c1 and c2 on vast offers 1 and 2 beside c3, one GCP box in us-east4-c at GCP_ADDRESS, for a
    two-stage ring and its spare under a cap of 5.00 USD, after which vast lists offer 3, whose box answers at
    ADDED_ADDRESS: the run's folder."""
    vast, run_dir = tmp_path / "vast", tmp_path / "placement"
    made = {str(n): instance(net.candidates[f"b{n}"], n) for n in (1, 2, 3)}
    (vast / "created.json").write_text(json.dumps(made | {"3": made["3"] | {"public_ipaddr": ADDED_ADDRESS}}))
    (vast / "offers.json").write_text(json.dumps([offer(n, 0.1, n, ADDRESSES[n - 1], "Testland, XX") for n in (1, 2)]))
    (tmp_path / "boxes-home" / "22").mkdir()
    (project / "state.json").write_text(
        json.dumps(json.loads((project / "state.json").read_text()) | {"address": GCP_ADDRESS})
    )
    (tmp_path / "prereg.md").write_text("the run's approved prereg\n")
    argv = ["seed", "--run-dir", str(run_dir), "--owner", "erfan", "--max-usd", "5.00", "--hours", "1", "--count", "3"]
    argv += ["--stages", "2", "--gpu", "RTX 3060", "--cloud", "gcp:us-east4-c=1", "--gcloud", str(project / "gcloud")]
    argv += ["--catalog-url", catalog_url, "--trace-url", trace_url, "--prereg", str(tmp_path / "prereg.md")]
    command.seed_step(command.parse_arguments(argv), pause_s=0.0)
    (vast / "offers.json").write_text(
        json.dumps([offer(n, 0.1, n, ADDRESSES[n - 1], "Testland, XX") for n in (1, 2, 3)])
    )
    return run_dir


# why: the refusal of an add whose run would pass its 4.50 USD cap by the GCP box's deletion; it adds one box, so it
# names no fewer to add, which --count refuses
OVER_AT_DELETION = (
    "refused: adding 1 would bring the run's estimate to about 4.56 USD by GCP's deletion of its boxes at {deletion} "
    "with the boxes outside its ring released once it's chosen, over its 4.50 USD cap; raise it with --max-usd"
)
POOL_RULE = ["127.0.0.1/32", f"{GCP_ADDRESS}/32"]


@pytest.mark.model
@pytest.mark.assertion("PLACE-44")
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(
            ([], 0, "next {place} check --run-dir {run}", ["c4"], [*POOL_RULE, f"{ADDED_ADDRESS}/32"]),
            id="grown-by-a-vast-box-its-gcp-rule-admits",
        ),
        pytest.param(
            (["--max-usd", "4.5"], 2, OVER_AT_DELETION, [], POOL_RULE), id="refused-for-its-spend-at-gcps-deletion"
        ),
    ],
)
def test_a_seed_with_a_gcp_box_grows_by_a_vast_box_priced_on_to_gcps_deletion(
    fake_net, gcp_project, trace_url, catalog_url, tmp_path, capsys, case
):
    """c3's GCP box is deleted at the seed's cap's limit, 2,554 s past the guards' instant, so the run's spend runs to
    about 4.42 USD: the 3.13 the seed priced to the guards' instant and c3's 1.824627 USD an hour on to its deletion.
    Under the seed's 5.00 cap, add --count 1 rents c4 on offer 3 for about 0.14 more and passes, and the run's GCP
    ring rule then admits c4's address beside the pool's; under --max-usd 4.5 it's refused before any create, naming
    GCP's deletion and the 4.56 USD there, and no addition is logged. An add that refused every seed with a cloud box
    would leave a ring that mixes vast and GCP boxes to a new seed; one that priced c3 only to the guards' instant
    would pass the cap at GCP's deletion; and one that left the run's rules as the seed set them would seat c4 where
    c3's firewall drops its frames."""
    cap, status, line, names, members = case
    run_dir = gcp_seeded(fake_net(["b1", "b2", "b3"]), gcp_project, trace_url, catalog_url, tmp_path)
    said(capsys)

    added = command.main(["add", "--run-dir", str(run_dir), "--count", "1", *cap])
    last = said(capsys)[-1]
    seed = records.read(run_dir, records.SEED, seed_records.Seed)
    rules = json.loads((gcp_project / "state.json").read_text())["rules"]

    deletion = datetime.fromtimestamp(seed.limit_utc or 0, UTC).isoformat()
    assert (added, last) == (status, line.format(place=PLACE_COMMAND, run=run_dir.resolve(), deletion=deletion))
    assert [n for addition in extensions.additions(run_dir) for n in addition.names] == names
    assert sorted(rules[f"erfan-place-{seed.run}-ring"]["sourceRanges"]) == members


@pytest.mark.model
@pytest.mark.assertion("PLACE-44")
@pytest.mark.parametrize(
    ("status", "settled"),
    [
        pytest.param("RUNNING", ("answering", [], POOL_RULE), id="its-box-answers"),
        pytest.param("TERMINATED", ("destroyed", ["c4"], []), id="its-box-was-preempted"),
    ],
)
def test_an_add_settles_a_gcp_box_a_stopped_seed_left_as_it_settles_a_vast_one(
    fake_net, gcp_project, trace_url, catalog_url, tmp_path, status, settled
):
    """A seed that stops once GCP has made c3 leaves it created in its record. add --count 1 then waits on c3 as on a
    vast box: running, it answers and counts toward the one asked for, so nothing is rented and the run's GCP ring rule
    admits it beside c1 and c2; preempted, GCP lists it TERMINATED, so it's destroyed, c4 is rented in its place, and
    the run's GCP rules, which none of its boxes needs then, are deleted. Each passes, exit 0. An add that kept every
    cloud box whatever its state rented c4 beside a c3 that no check reads, and kept a preempted c3's disk billing
    until GCP deletes it at the cap's limit."""
    run_dir = gcp_seeded(fake_net(["b1", "b2", "b3"]), gcp_project, trace_url, catalog_url, tmp_path)
    seed = records.read(run_dir, records.SEED, seed_records.Seed)
    c3 = structs.replace(seed.candidates[2], state=fleet.CREATED)
    records.write(run_dir, records.SEED, structs.replace(seed, candidates=[*seed.candidates[:2], c3]))
    project = json.loads((gcp_project / "state.json").read_text())
    project["vms"][str(c3.instance_id).rsplit(":", 1)[1]]["status"] = status
    (gcp_project / "state.json").write_text(json.dumps(project))

    added = grow.add_step(command.parse_arguments(["add", "--run-dir", str(run_dir), "--count", "1"]), pause_s=0.0)
    grown = records.read(run_dir, records.SEED, seed_records.Seed)
    rules = json.loads((gcp_project / "state.json").read_text())["rules"]
    ring = rules.get(f"erfan-place-{seed.run}-ring", {"sourceRanges": []})

    assert (added, grown.candidates[2].state) == (0, settled[0])
    assert [n for addition in extensions.additions(run_dir) for n in addition.names] == settled[1]
    assert sorted(ring["sourceRanges"]) == settled[2]


# why: the AWS box's address, a documentation one the stand-in ssh reaches by port alone, and what the stand-in account
# lists for the seed's launch: us-east-1's prices and one build of the image the seed rents on
AWS_ADDRESS = "192.0.2.10"
AWS_LISTS = {
    "prices": {"instance:us-east-1": "3.36312", "gp3:us-east-1": "0.073"},
    "images": [
        {
            "ImageId": "ami-0new",
            "CreationDate": "2026-11-01T00:00:00.000Z",
            "Name": "Deep Learning Base OSS Nvidia Driver GPU AMI (Ubuntu 24.04) 20261101",
            "OwnerAlias": "amazon",
            "State": "available",
            "Architecture": "x86_64",
        }
    ],
}
# why: the refusals of an add, and of a fill round, that would take the AWS seed's three boxes past its group's 60
# rules
PAST_THE_GROUP = (
    "refused: 20 members need 63 rules in the run's AWS security group, over its 60; add at most 16 with --count"
)
FILLS_PAST_THE_GROUP = (
    "refused: 20 members need 63 rules in the run's AWS security group, over its 60; only 16 more fit, so run "
    f"{PLACE_COMMAND} choose --run-dir"
)
# why: c1's site in the AWS seed, its own name, since its fake box answers at 127.0.0.1, which no public /24 holds
# (`sites.site_of`)
C1_SITE = "c1"


def aws_seeded(net, account: Path, trace_url: str, tmp_path: Path) -> Path:
    """The seed of c1 and c2 on vast offers 1 and 2 beside c3, one AWS box in us-east-1, for a two-stage ring and its
    spare under a cap of 5.10 USD, its pool answering whole: the run's folder."""
    vast, run_dir = tmp_path / "vast", tmp_path / "placement"
    provider(net.candidates, vast, 2)
    (tmp_path / "boxes-home" / "22").mkdir()
    (account / "state.json").write_text(json.dumps(json.loads((account / "state.json").read_text()) | AWS_LISTS))
    more = ["--max-usd", "5.10", "--cloud", "aws:us-east-1=1", "--no-outside-guard", "--aws", str(account / "aws")]
    command.seed_step(seed_args(run_dir, 3, *more, "--trace-url", trace_url), pause_s=0.0)
    return run_dir


@pytest.mark.model
@pytest.mark.assertion("PLACE-44")
@pytest.mark.parametrize(
    "case",
    [
        pytest.param((("--count", "16"), "refused: no offer in 'Testland, XX'"), id="sixteen-fit-beside-the-pool"),
        pytest.param((("--count", "17"), PAST_THE_GROUP), id="seventeen-pass-the-group"),
        pytest.param((("--fill",), FILLS_PAST_THE_GROUP), id="seventeen-fills-pass-the-group"),
    ],
)
def test_an_add_to_an_aws_seed_is_refused_past_its_groups_rules_before_any_create(
    fake_net, aws_account, trace_url, tmp_path, capsys, monkeypatch, case
):
    """The seed keeps c1, c2 and c3, its AWS box, whose group holds the rules of at most 19 boxes, three a box and
    three for the operator under its 60. add --count 16 fits beside the three and goes on to vast's search, which
    lists nothing apart from the run's boxes; --count 17 would make 20 members and 63 rules, so it's refused before
    any search or create, naming the 16 that fit, and so is add --fill on a choice that plans 17 fills on c1's site,
    naming the choose that seats the boxes held. Each exits 2 with no addition logged, the group still admitting the
    pool's eight rules. An add that sized its rental without the group's bound rented boxes its release then couldn't
    admit, and exited 3 on every rerun."""
    words, refusal = case
    monkeypatch.setenv("STAND_IN_AWS_ADDRESS", AWS_ADDRESS)
    run_dir = aws_seeded(fake_net(["b1", "b2"]), aws_account, trace_url, tmp_path)
    records.write(run_dir, records.CHOICE, structs.replace(chose([], "c1"), fills={C1_SITE: 17}))
    said(capsys)

    added = command.main(["add", "--run-dir", str(run_dir), *words])
    last = said(capsys)[-1]
    group = next(iter(json.loads((aws_account / "state.json").read_text())["groups"].values()))

    assert (added, last.startswith(refusal)) == (2, True)
    assert (extensions.additions(run_dir), len(group["rules"])) == ([], 8)


@pytest.mark.model
@pytest.mark.assertion("PLACE-44")
def test_an_add_over_a_whole_pool_destroys_a_box_a_lost_create_left_before_it_ends(fake_net, tmp_path):
    """A seed of three fills the two-stage ring and its spare. An add --count 1 then makes a box on offer 4 whose
    create's answer is lost, so it stops, exit 3, before any record names the box. With vast's listing back, an add
    with no --count finds that box under the run's label, destroys it, since no answering candidate names it, leaves
    another owner's box alone, and passes, exit 0. An add that refused a whole pool before it settled left the box
    billing to its guard."""
    net = fake_net(["b1", "b2", "b3", "b4"])
    vast, run_dir = tmp_path / "vast", tmp_path / "placement"
    provider(net.candidates, vast, 4, faults={4: {"answer_lost": True}})
    offers = json.loads((vast / "offers.json").read_text())
    (vast / "offers.json").write_text(json.dumps(offers[:3]))
    command.seed_step(seed_args(run_dir, 3), pause_s=0.0)
    (vast / "offers.json").write_text(json.dumps(offers))

    lost = command.main(["add", "--run-dir", str(run_dir), "--count", "1"])
    (vast / "listing-fails").unlink()
    settled = grow.add_step(command.parse_arguments(["add", "--run-dir", str(run_dir)]), pause_s=0.0)

    assert (lost, settled, listed(vast)) == (3, 0, [OTHER["id"], 7001, 7002, 7003])


# why: the listings Pro's seed and its add searched, trimmed to the offers on and beside its three filled sites
LISTINGS = Path(__file__).parent / "listings"
# why: a seed of Pro's terms that bear on its rule: its cards, its area, its reliability floor and its download price
PRO_TERMS = [
    *("--gpu", "RTX PRO 6000 Max-Q", "--gpu", "RTX PRO 6000 S", "--gpu", "RTX PRO 6000 WS"),
    *("--location", "Czechia, CZ", "--min-reliability", "0.95", "--max-download-usd-per-gb", "0.06"),
]


@pytest.mark.model
@pytest.mark.assertion("PLACE-42")
@pytest.mark.assertion("PLACE-54")
@pytest.mark.parametrize(
    ("bound", "cap", "addresses", "expected"),
    [
        ([], 160.0, {}, (0, [["c4"]], [59340488], "")),
        ([], 135.0, {}, (2, [], [], "")),
        (["--most-past-usd", "40"], 160.0, {}, (2, [], [], "")),
        (
            [],
            160.0,
            {59474391: "192.31.196.3", 55452103: "192.31.196.4"},
            (0, [["c4"]], [], r"stopped renting: .*fill 1 of the 2-stage ring's 2 places.*"),
        ),
    ],
    ids=[
        "d1ed-the-ring-to-its-guard-and-the-rest-released",
        "over-the-cap-with-the-rest-to-their-release",
        "past-the-cap-and-the-plans-saving-the-warning-names",
        "the-fills-listing-joins-all-three-scouts",
    ],
)
def test_add_fill_prices_the_boxes_outside_the_ring_to_their_release(
    fake_net, tmp_path, capsys, bound, cap, addresses, expected
):
    """Run d1ed's add on Pro's listings, its 14 scouts and 7 fills scaled to 3 and 1: a 24 h seed holds c1, c2 and c3,
    and the choice seats a two-stage ring of c3 and a fill on its site, so c1 and c2 are released once it's chosen.
    Priced to the guards' instant 24.18 h out, the scouts cost 36.78, 37.58 and 59.90 USD and the fill 72.80, 207.06
    in all; c1 at 1.4822 and c2 at 1.5156 USD an hour bill for an hour of setup instead, 69.50 less, so the run's
    estimate is 137.56. Under a 160 USD cap add --fill rents c4 and logs it, where pricing every box to the guards'
    instant refused it, as d1ed's add was refused at 1,175.94 USD against 1,080; under 135 it's refused before any
    create and logs nothing. A check that left c1 and c2 out altogether, the ring's own 132.70, or priced them to the
    estimate's moment with no setup hour, 134.57, would rent past the second. A seed whose plan took 40 USD off for
    the boxes released after choose takes no more off at the add, 167.06, and refuses it under 160 too, since c4 would
    take the boxes to 207.06 on their guards, past the 160 + 40 = 200 that cap and saving allow, the figure a warning
    names; one that took off all 69.50 would rent c4 past it. If cards on c1's and c2's hosts appear on c3's /24,
    the fill's search joins all three scouts. With one cluster for two stages the add stops before creating c4.
    Its answering boxes still decide the outcome."""
    net = fake_net(["b1", "b2", "b3", "b4", "b5"])
    vast, run_dir = tmp_path / "vast", tmp_path / "placement"
    boxes = [net.candidates[f"b{n}"] for n in range(1, 6)]
    listing(
        vast, LISTINGS / "listing-pro-0430.json", dict(zip((59474386, 55452101, 59167738), boxes[:3], strict=True))
    )
    words = ["seed", "--run-dir", str(run_dir), "--owner", "erfan", "--max-usd", "1000", "--hours", "24"]
    seeded = command.parse_arguments([*words, "--count", "3", "--stages", "2", "--no-spare", *bound, *PRO_TERMS])
    command.seed_step(seeded, pause_s=0.0)
    listing(vast, LISTINGS / "listing-pro-0442.json", {59340488: boxes[3], 59340497: boxes[4]})
    offers = json.loads((vast / "offers.json").read_text())
    for row in offers:
        row["public_ipaddr"] = addresses.get(row["id"], row["public_ipaddr"])
    (vast / "offers.json").write_text(json.dumps(offers))
    places = [records.Place(site="214845@192.31.196", box="c3"), records.Place(site="214845@192.31.196", box=None)]
    plan = structs.replace(chose([], "c1"), problems=["fills"], places=places, fills={"214845@192.31.196": 1})
    records.write(run_dir, records.CHOICE, plan)

    filled = command.main(["add", "--run-dir", str(run_dir), "--fill", "--max-usd", f"{cap:g}"])

    calls = [json.loads(line) for line in (vast / "calls.jsonl").read_text().splitlines()]
    creates = [int(call[2]) for call in calls if call[:2] == ["create", "instance"]]
    stops = [line for line in said(capsys) if line.startswith("stopped renting")]
    status, added, tried, why = expected
    assert (filled, [line.names for line in extensions.additions(run_dir)], creates[3:]) == (status, added, tried)
    assert re.fullmatch(why, "\n".join(stops)) is not None
