"""The seed's rentals against the stand-in vast: each candidate's box under the run's label, and the listing row the
seed waits on."""

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Final, cast

import pytest

from pluralis.cli.box import COPY_TIMEOUT_S, SSH_SLACK_S
from pluralis.cli.placement import command, fleet, grow, records, seed_records
from pluralis.cli.provider import Listed
from pluralis.cli.rental import PreconditionError
from pluralis.cli.vast import listed_from_vast
from pluralis.testing.fleet_stand_in import (
    chose,
    listed,
    listing,
    provider,
    release,
    seed_args,
)
from pluralis.testing.placement_runs import host

# why: the deadline, label and API the on-start hands the deadline guard it starts
GUARD_ARGUMENTS = re.compile(r"/root/deadline-guard\.sh (\d+) (\S+) (\S+) ")


@pytest.mark.model
@pytest.mark.assertion("PLACE-7")
@pytest.mark.parametrize("outside", [False, True], ids=["keys in the run's folder", "keys outside it"])
def test_seed_rents_labelled_candidates_and_release_destroys_only_its_own(fake_net, tmp_path, outside):
    """Four candidates are rented under `erfan-place-<run>-1` to `-4`, each with its own key in its own folder, and
    answer over ssh. Releasing the unchosen destroys only c4, outside ring c1, c2 and spare c3; releasing all then
    destroys c1 to c3 and proves them gone from the listings, leaving another owner's box; each release's record names
    what it destroyed. The seed records each box's mapped UDP port as the listing gives it, and attaches each box's key
    through the provider's API; each box's on-start arms its deadline guard for its own label, timed to end the box
    once a teardown that began at the seed's deadline has had its copy's bound and the ssh slack to bring the records
    home. A label read back by prefix, or a destroy by selector, would take a teammate's box; a release that trusted
    the destroy's empty reply would leave boxes billing; a seed that dropped the UDP map would leave no box the ring's
    QUIC link can use; one that left the key to the on-start alone loses it when the provider rewrites the box's
    authorized_keys from its own list; one whose boxes armed no guard, or one for another label, leaves them billing
    past the deadline once the machine that rented them is gone, and one timed to the deadline itself ends a box while
    its records are still on it. Each key's folder is its owner's alone, and with `--keys-dir` none is in the run's."""
    net, keys = fake_net(["b1", "b2", "b3", "b4"]), tmp_path / ("keys" if outside else "placement/boxes")
    vast, run_dir = tmp_path / "vast", tmp_path / "placement"
    provider(net.candidates, vast, 4)

    seeded = command.seed_step(seed_args(run_dir, 4, *(["--keys-dir", str(keys)] if outside else [])), pause_s=0.0)
    record = records.read(run_dir, records.SEED, seed_records.Seed)
    records.write(run_dir, records.CHOICE, chose(["c1", "c2"], "c3"))
    unchosen = release(run_dir, "--unchosen")
    after_unchosen, first = listed(vast), records.read(run_dir, records.RELEASE, records.Released)
    every = release(run_dir, "--all")
    second = records.read(run_dir, records.RELEASE, records.Released)

    assert seeded == 0
    assert [c.label for c in record.candidates] == [f"erfan-place-{record.run}-{n}" for n in range(1, 5)]
    assert [c.state for c in record.candidates] == ["answering"] * 4
    assert [c.udp_ports for c in record.candidates] == [net.candidates[f"b{n}"].udp_ports for n in range(1, 5)]
    assert all((keys / f"c{n}" / "id_ed25519").is_file() for n in range(1, 5))
    modes = {(keys / f"c{n}").stat().st_mode & 0o777 for n in range(1, 5)}
    assert (modes, len(list(run_dir.rglob("id_ed25519")))) == ({0o700}, 0 if outside else 4)
    assert (vast / "attached").read_text().splitlines() == [
        f"{7000 + n} {(keys / f'c{n}' / 'id_ed25519.pub').read_text().strip()}" for n in range(1, 5)
    ]
    assert (unchosen, after_unchosen, every, listed(vast)) == (0, [5555, 7001, 7002, 7003], 0, [5555])
    assert (first.destroyed, second.destroyed, second.outstanding) == ([7004], [7001, 7002, 7003], {})
    deadline = int(datetime.fromisoformat(record.deadline_utc).timestamp())
    onstarts = [json.loads(line) for line in (vast / "onstarts.jsonl").read_text().splitlines()]
    guards = [GUARD_ARGUMENTS.search(row["onstart"]) for row in onstarts]
    assert [row["id"] for row in onstarts] == [7001, 7002, 7003, 7004]
    assert [None if found is None else (int(found[1]) - deadline, *found.groups()[1:]) for found in guards] == [
        (COPY_TIMEOUT_S + SSH_SLACK_S, f"erfan-place-{record.run}-{n}", "https://console.vast.ai") for n in range(1, 5)
    ]


# why: the listings Pro's seed and its add searched, trimmed to the offers on and beside its three filled sites
LISTINGS = Path(__file__).parent / "listings"
# why: a seed of Pro's terms that bear on its rule: its cards, its area, its reliability floor and its download price
PRO_TERMS = [
    *("--gpu", "RTX PRO 6000 Max-Q", "--gpu", "RTX PRO 6000 S", "--gpu", "RTX PRO 6000 WS"),
    *("--location", "Czechia, CZ", "--min-reliability", "0.95", "--max-download-usd-per-gb", "0.06"),
]


@pytest.mark.model
@pytest.mark.assertion("PLACE-48")
@pytest.mark.assertion("PLACE-51")
def test_a_seed_records_its_sites_and_an_add_rents_nothing_in_a_cluster_the_run_holds(fake_net, tmp_path):
    """A seed over Pro's 04:30 listing rents one box on each of 214845's, 406593's and 649982's sites and records
    214845's with the 3 free cards beside its scout's, at 8,447.3 Mbit/s up, the lowest it lists there, 406593's with
    none, its other offer unreliable, and 649982's with 1. The 5 offers of the 04:42 listing that pass the seed's rule
    all stand in clusters the run holds, 214845's other site among them, so an add over it rents none, refused by
    name, and the record stays as the seed left it. A record whose free cards counted the run's own would plan on
    cards the run can't rent, and an add that judged an offer by its own site alone would rent 214845's other site, a
    second stage on a host the run holds."""
    net = fake_net(["b1", "b2", "b3", "b4"])
    vast, run_dir = tmp_path / "vast", tmp_path / "placement"
    boxes = net.candidates
    listing(
        vast, LISTINGS / "listing-pro-0430.json", {59167738: boxes["b1"], 59474386: boxes["b2"], 55452101: boxes["b3"]}
    )
    words = ["seed", "--run-dir", str(run_dir), "--owner", "erfan", "--max-usd", "30", "--hours", "1"]
    add = command.parse_arguments(["add", "--run-dir", str(run_dir), "--count", "1"])
    seed = command.parse_arguments([*words, "--count", "3", "--stages", "2", *PRO_TERMS])

    seeded = command.seed_step(seed, pause_s=0.0)
    first = records.read(run_dir, records.SEED, seed_records.Seed).sites
    listing(vast, LISTINGS / "listing-pro-0442.json", {49566530: boxes["b4"]})
    with pytest.raises(PreconditionError, match=r"^refused: no offer in 'Czechia, CZ' passes the seed's rule apart"):
        grow.add_step(add, pause_s=0.0)

    assert seeded == 0
    assert first == {
        "214845@192.31.196": seed_records.Site(cards=[241169, 241512, 241516], uplink_mbit_s=8447.3),
        "406593@192.52.193": seed_records.Site(uplink_mbit_s=7979.7),
        "649982@192.175.48": seed_records.Site(cards=[234133], uplink_mbit_s=2072.1),
    }
    assert records.read(run_dir, records.SEED, seed_records.Seed).sites == first


# why: the fake box that answers for each Czechia offer of the 01:07 listing a seed below may rent, by offer id:
# 406593's, 151822's ERON X and FreeTel offers, and 3497's and 214845's cheapest
BOXES_0107: Final = {59562056: "b1", 61249942: "b2", 58645175: "b3", 62157416: "b4", 44623528: "b5"}
# why: the seed's terms in Czechia beside its stages and count, the census's download cap among them
CZECHIA: Final = [
    *("--gpu", "RTX PRO 6000 S", "--gpu", "RTX PRO 6000 WS", "--location", "Czechia, CZ"),
    *("--max-usd", "30", "--hours", "1", "--max-download-usd-per-gb", "0.06"),
]
# why: the four clusters a seed of four rents, one offer each, and why two of them seat no ring of three
FOUR_CLUSTERS: Final = ["b1", "b2", "b4", "b5"]
TWO_CLUSTERS: Final = (
    "fill 2 of the 3-stage ring's 3 places, one a cluster (a vast host, a /24 network or a cloud zone)"
)
# why: why a check fails once it keeps boxes whose checks failed at once, as this machine's fault fails them
KEPT: Final = "with a failed check, as the fault may be this machine's; check again once its connection holds"


@pytest.mark.model
@pytest.mark.assertion("PLACE-6")
@pytest.mark.assertion("PLACE-44")
@pytest.mark.parametrize(
    ("stages", "count", "rented", "direct", "checked", "more"),
    [
        pytest.param(2, 3, ["b1", "b2", "b4"], ["b1", "b2", "b4"], (0, []), (), id="a-host-takes-one-place-of-three"),
        pytest.param(
            3, 4, FOUR_CLUSTERS, FOUR_CLUSTERS, (0, []), ("--partial",), id="a-partial-seed-rents-a-cluster-a-place"
        ),
        pytest.param(
            3,
            4,
            FOUR_CLUSTERS,
            ["b2", "b4"],
            (1, [f"the sites of 2 direct candidates {TWO_CLUSTERS}", f"kept c1, c4 {KEPT}"]),
            (),
            id="two-clusters-left-seat-no-ring-of-three-however-many-cards-they-hold",
        ),
    ],
)
def test_a_seed_rents_one_offer_a_cluster_that_seats_the_ring_and_its_spare_as_its_check_counts_them(  # noqa: PLR0913, PLR0917  # why: four fixtures and a row's six columns
    fake_net, tmp_path, trace_url, whois, stages, count, rented, direct, checked, more
):
    """Over the MiMo census's 01:07 listing in Czechia, the cheapest offers are 406593's at 1.52 USD an hour (b1),
    host 151822's ERON X offer at 1.56 (b2) and its FreeTel one at 1.64 (b3), 3497's at 2.15 (b4) and 214845's at
    2.80 (b5), each host a cluster of its own, since no address here has a public /24. A two-stage ring and its spare
    need three clusters, so a seed of three rents b4 in place of 151822's second offer; a three-stage ring and its
    spare need four, so a seed of four, partial or not, rents b5 too. Once only b2's and b4's boxes pass their checks,
    those two clusters seat no ring of three, though 151822 lists 4 cards and 3497 2. The check itself (`check_step`)
    keeps the earlier host checks of the boxes that passed and checks the others again, whose egress leaves from this
    machine and not their public addresses, passes the first two seeds and fails the last, naming the shortfall and,
    once both boxes it checks fail at once, the two it keeps. A seed that rented the cheapest offers would hold 151822
    twice in three, a partial one that did would fall a cluster short, and a check that counted a cluster's cards as
    places would pass the two clusters."""
    net = fake_net([*BOXES_0107.values()])
    vast, run_dir = tmp_path / "vast", tmp_path / "placement"
    listing(vast, LISTINGS / "listing-0107.json", {offer: net.candidates[box] for offer, box in BOXES_0107.items()})
    words = ["seed", "--run-dir", str(run_dir), "--owner", "erfan", "--stages", str(stages), "--count", str(count)]
    check = ["check", "--run-dir", str(run_dir), "--trace-url", trace_url, "--whois", whois]

    seeded = command.seed_step(command.parse_arguments([*words, *more, *CZECHIA]), pause_s=0.0)
    record = records.read(run_dir, records.SEED, seed_records.Seed)
    guard_utc = fleet.guard_deadline(int(datetime.fromisoformat(record.deadline_utc).timestamp()))
    boxes = {c.name: BOXES_0107[cast("int", c.offer_id)] for c in record.candidates}
    for c in record.candidates:
        armed = f"armed: instance {c.instance_id} labelled {c.label} destroys itself at {guard_utc}"
        (net.homes[boxes[c.name]] / "deadline-guard.log").write_text(f"2026-11-24T01:10:00Z {armed}\n")
    passed = [host(c.name, c.public_ip or "") for c in record.candidates if boxes[c.name] in direct]
    records.write(run_dir, records.CHECK, records.Check(inputs={}, trace_url=trace_url, hosts=passed, problems=[]))
    status = command.check_step(command.parse_arguments(check), pause_s=0.0)

    assert (seeded, list(boxes.values())) == (0, rented)
    assert (status, records.read(run_dir, records.CHECK, records.Check).problems) == checked


LABEL = "erfan-place-0a1b2c3d-1"


RUNNING_ROW = {
    "label": LABEL,
    "intended_status": "running",
    "actual_status": "running",
    "public_ipaddr": "203.0.113.7\n",
    "ssh_host": "ssh4.vast.ai",
    "ssh_port": 31234,
    "ports": {
        "22/tcp": [{"HostPort": "41022"}],
        "40000/tcp": [{"HostPort": "41000"}],
        "40003/udp": [{"HostPort": "41003"}],
    },
}


@pytest.mark.unit
@pytest.mark.assertion("PLACE-24")
@pytest.mark.parametrize(
    ("row", "listed"),
    [
        pytest.param(
            {**RUNNING_ROW, "intended_status": "stopped", "actual_status": "exited"},
            Listed(label=LABEL, state="lost", note="the provider stopped it before it ran"),
            id="stopped-by-the-provider-is-lost",
        ),
        pytest.param(
            {**RUNNING_ROW, "actual_status": "loading", "ports": {}},
            Listed(label=LABEL, state="starting"),
            id="loading-is-starting",
        ),
        pytest.param(
            {**RUNNING_ROW, "ports": {}},
            Listed(label=LABEL, state="lost", note="no direct ssh port, only the provider's proxy"),
            id="proxy-only-is-lost",
        ),
        pytest.param(
            {**RUNNING_ROW, "label": None},
            Listed(
                label=None,
                state="running",
                public_ip="203.0.113.7",
                ssh_port=41022,
                tcp_ports={"40000": 41000},
                udp_ports={"40003": 41003},
            ),
            id="running-with-its-direct-address-and-ports",
        ),
    ],
)
def test_a_vast_listing_row_reads_as_the_box_state_the_seed_waits_on(row, listed):
    """vast's `show instances --raw` row for one box, as the provider port lists it: stopped by the provider before it
    ran is lost; still loading is starting; running with only the provider's ssh proxy and no direct port is lost,
    since no stage can reach it; running with a direct port 22 is running at its public address, stripped, with its
    TCP and UDP ports' host ports but ssh's, and no label when it carries none. A row read as running through the
    proxy would put an unreachable box in the ring; one read as lost while it runs would leave it billing."""
    assert listed_from_vast(row) == listed
