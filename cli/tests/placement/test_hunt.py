"""The seed's hunt for named vast machines (`placement.hunt`), against the stand-in vast CLI's offer search
(`conftest.py`), which prints every offer whatever the query, on the test kit's fake clock, which the hunt's waits run
ahead, so its looks keep their 15 s schedule and take no time. Each named machine's offer has the fields and values
vast's search gave for a one-card RTX PRO 6000 S on a Dallas machine, a card the rule's --gpu doesn't name.
"""

import json
import time
from datetime import datetime
from pathlib import Path

import pytest

from pluralis.cli.deadline import Deadline
from pluralis.cli.placement import hunt, offer_sets, records, seed_records
from pluralis.cli.provision import DEFAULT_DISK_GB, offer_rule
from pluralis.cli.vast import Vast

# why: two vast machines a hunt waits for, as the link-paths acceptance run's body seat waits for the Dallas machines,
# and a third that no hunt names
MACHINE, LATER, UNNAMED = 150468, 150436, 150040


def machine_offer(offer_id: int, machine: int, **fields: object) -> dict[str, object]:
    """A one-card RTX PRO 6000 S offer on vast machine `machine` in Texas as vast's search prints it, rentable and
    passing the rule unless `fields` say otherwise, its host's rental of the machine ending 30 days from now."""
    return {
        "id": offer_id,
        "machine_id": machine,
        "host_id": 654869,
        "gpu_name": "RTX PRO 6000 S",
        "num_gpus": 1,
        "gpu_ram": 97887.0,
        "cuda_max_good": 13.0,
        "dph_total": 1.6118518518518516,
        "disk_space": 3115.5,
        "reliability2": 0.9827032,
        "inet_down": 4040.5,
        "inet_down_cost": 0.0026666666666666666,
        "inet_up_cost": 0.0,
        "verification": "verified",
        "rentable": True,
        "rented": False,
        "direct_port_count": 256,
        "geolocation": "Texas, US",
        "public_ipaddr": "192.0.2.201",
        "end_date": time.time() + 30 * 86400.0,
    } | fields


def terms() -> hunt.Terms:
    """The terms of a two-hour rental of RTX 3060s under 13 USD fixed now, the guard's grace aside."""
    deadline = Deadline.after(2.0)
    rule = offer_rule(
        ["RTX 3060"], 13.0, deadline, disk_gb=DEFAULT_DISK_GB, download_gb=offer_sets.DOWNLOAD_GB, min_gpu_bytes={}
    )
    return hunt.Terms(deadline=deadline, guarded=deadline, rule=rule)


def offered(tmp_path: Path, *offers: dict[str, object]) -> Path:
    """The stand-in provider's offers, and a new run folder for the hunt's log."""
    (tmp_path / "vast" / "offers.json").write_text(json.dumps(list(offers)))
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    return run_dir


def looked(run_dir: Path, start: datetime) -> list[tuple[float, list[tuple[int, int | None, str | None]]]]:
    """Each look of the hunt log: the seconds after `start` it began, and its offers' machine, offer and refusal."""
    return [
        (
            (datetime.fromisoformat(look.began) - start).total_seconds(),
            [(seen.machine, seen.offer, seen.refused) for seen in look.offers],
        )
        for look in records.lines(run_dir, records.HUNT, seed_records.Look)
    ]


@pytest.mark.model
@pytest.mark.assertion("PLACE-26")
def test_the_hunt_looks_until_the_named_machines_offer_passes_and_keeps_that_looks_terms(
    fake_net, tmp_path, hunt_clock
):
    """MACHINE's offer is not rentable for two looks after a first look whose search the provider fails, an unnamed
    machine's offer is rentable throughout, and so is MACHINE's two-card offer, which a one-card seed passes over
    unlisted; the fourth look, at 45 s, finds MACHINE's offer and returns it with the terms that look fixed, each look
    having fixed its own as it began. Every look is in the hunt log, 15 s apart. A hunt that read the offers once would
    miss the machine turning rentable; one that stopped at a failed search would lose a two-hour hunt to one provider
    error; one that took any machine's offer, or any card count, would seat the wrong box; one that kept the first
    look's terms would end a long hunt's boxes that much before their hours."""
    fake_net([])
    start = hunt_clock.wall()
    run_dir = offered(
        tmp_path,
        machine_offer(1, UNNAMED),
        machine_offer(2, MACHINE, unrentable_for=2),
        machine_offer(3, MACHINE, num_gpus=2),
    )
    (tmp_path / "vast" / "search-fails").write_text("1")
    made: list[hunt.Terms] = []

    def fixed() -> hunt.Terms:
        made.append(terms())
        return made[-1]

    found = hunt.find(
        Vast(cli="vastai"), [hunt.Wanted(machine=MACHINE)], fixed, run_dir=run_dir, wait_s=600.0, clock=hunt_clock
    )
    looks = looked(run_dir, start)

    assert found is not None
    assert (found.pick.offer.offer_id, len(made), found.terms is made[-1]) == (2, 4, True)
    assert [at for at, _ in looks] == [0.0, 15.0, 30.0, 45.0]
    assert [offers for _, offers in looks][1:] == [
        [(MACHINE, 2, "not_rentable")],
        [(MACHINE, 2, "not_rentable")],
        [(MACHINE, 2, None)],
    ]
    assert str(looks[0][1][0][2]).startswith("its search failed")


@pytest.mark.model
@pytest.mark.assertion("PLACE-26")
@pytest.mark.parametrize(
    ("named", "first_unrentable_for", "expected"),
    [
        pytest.param(
            [hunt.Wanted(machine=MACHINE), hunt.Wanted(machine=LATER, joins_s=30.0)],
            99,
            (
                LATER,
                [[MACHINE], [MACHINE], [MACHINE, LATER]],
                [
                    "waiting:",
                    f"waived: machine {LATER}'s reliability is 0.8783, under the offer rule's 0.9 floor",
                    "found:",
                ],
                0.8783,
            ),
            id="a-machine-joins-at-its-offset-under-the-reliability-floor",
        ),
        pytest.param(
            [hunt.Wanted(machine=MACHINE), hunt.Wanted(machine=LATER)],
            0,
            (MACHINE, [[MACHINE]], ["found:"], 0.9827032),
            id="the-first-named-wins-a-look-both-pass",
        ),
    ],
)
def test_the_hunt_takes_machines_in_the_order_named_each_from_its_offset(
    fake_net, tmp_path, hunt_clock, capsys, named, first_unrentable_for, expected
):
    """LATER is rentable from the start but joins the hunt at 30 s, so while MACHINE stays unrentable the looks at 0
    and 15 s read MACHINE alone and the one at 30 s finds LATER; with both in the hunt from the start and both
    rentable, the first named wins and the look asks no machine after it. LATER's host, at 0.8783, is under the rule's
    0.90 reliability floor, which a named machine passes with a line naming both; MACHINE's, at 0.9827, passes it with
    none; the hunt log keeps the found offer's reliability either way. A hunt that took every machine at once would
    rent the fallback before the machine the run wants had its window; one that took the cheaper or the later could
    seat the machine whose fault is not on record; one that kept the floor would never seat the fallback the run names,
    and one that waived it unsaid, in the log or on the screen, would hide the risk the operator took."""
    fake_net([])
    start = hunt_clock.wall()
    run_dir = offered(
        tmp_path,
        machine_offer(1, MACHINE, unrentable_for=first_unrentable_for),
        machine_offer(2, LATER, dph_total=1.0, reliability2=0.8783),
    )

    found = hunt.find(Vast(cli="vastai"), named, terms, run_dir=run_dir, wait_s=600.0, clock=hunt_clock)
    said = [line.split(" ", 1)[1] for line in capsys.readouterr().out.splitlines()]
    seated, machines_looked, starts, reliability = expected

    assert found is not None
    assert found.pick.offer.machine_id == seated
    assert [[machine for machine, _, _ in offers] for _, offers in looked(run_dir, start)] == machines_looked
    assert [line[: len(begins)] for line, begins in zip(said, starts, strict=True)] == starts
    assert records.lines(run_dir, records.HUNT, seed_records.Look)[-1].offers[-1].reliability == reliability


@pytest.mark.model
@pytest.mark.assertion("PLACE-26")
@pytest.mark.parametrize(
    ("fields", "locations", "reason"),
    [
        pytest.param({"unrentable_for": 99}, (), "not_rentable", id="never-rentable"),
        pytest.param(
            {"end_date": time.time() + 600.0}, (), "host_rental_ends_before_the_deadline", id="the-rule-refuses-it"
        ),
        pytest.param({}, ("Oklahoma, US",), "outside_the_locations_named", id="outside-the-metros-named"),
    ],
)
def test_a_hunt_that_finds_no_offer_the_rule_passes_ends_with_none_at_its_bound(
    fake_net, tmp_path, hunt_clock, capsys, fields, locations, reason
):
    """MACHINE's offer is never one the seed may rent: never rentable, rentable on a host whose rental of the machine
    ends ten minutes from now, before the deadline, or rentable in Texas while the seed names Oklahoma. A 60 s hunt
    looks five times, at 0, 15, 30, 45 and 60 s, says its wait once and then its failure, naming the reason, and
    finds nothing. A hunt that rented the offer anyway would seat a box its host stops mid-run, or a ring across two
    metros; one with no bound would wait forever; one that said every look would bury the change the operator acts
    on."""
    fake_net([])
    start = hunt_clock.wall()
    run_dir = offered(tmp_path, machine_offer(1, MACHINE, **fields))

    found = hunt.find(
        Vast(cli="vastai"),
        [hunt.Wanted(machine=MACHINE)],
        terms,
        run_dir=run_dir,
        wait_s=60.0,
        locations=locations,
        clock=hunt_clock,
    )
    said = capsys.readouterr().out.splitlines()

    assert found is None
    assert looked(run_dir, start) == [(at, [(MACHINE, 1, reason)]) for at in (0.0, 15.0, 30.0, 45.0, 60.0)]
    assert [line.split(" ", 2)[1] for line in said] == ["waiting:", "failed:"]
    assert f"machine {MACHINE}: {reason}" in said[-1]


@pytest.mark.model
@pytest.mark.assertion("PLACE-26")
def test_a_slow_search_costs_the_hunt_looks_and_never_its_bound(fake_net, tmp_path, hunt_clock, capsys):
    """Each look takes 20 s on the hunt's clock, past LOOK_S, its terms standing in for a slow search, so a 60 s hunt
    begins looks at 0, 30 and 60 s and none after its bound; LATER joins at 50 s, so only the look that began after
    that asks it, and since no look follows, its reason goes into the failure line and no wait line. A hunt that
    counted looks instead of time would look five times, the last ending at 100 s, so a two-hour hunt of slow searches
    would run hours past its bound; one that read the offsets after the terms would ask LATER at the look that began
    at 30 s; one that said a wait on its last look would tell the operator it still waits."""
    fake_net([])
    start = hunt_clock.wall()
    run_dir = offered(
        tmp_path, machine_offer(1, MACHINE, unrentable_for=99), machine_offer(2, LATER, unrentable_for=99)
    )

    def slow() -> hunt.Terms:
        hunt_clock.sleep(20.0)
        return terms()

    named = [hunt.Wanted(machine=MACHINE), hunt.Wanted(machine=LATER, joins_s=50.0)]
    found = hunt.find(Vast(cli="vastai"), named, slow, run_dir=run_dir, wait_s=60.0, clock=hunt_clock)
    said = capsys.readouterr().out.splitlines()

    assert found is None
    assert [(at, [machine for machine, _, _ in offers]) for at, offers in looked(run_dir, start)] == [
        (0.0, [MACHINE]),
        (30.0, [MACHINE]),
        (60.0, [MACHINE, LATER]),
    ]
    assert [line.split(" ", 2)[1] for line in said] == ["waiting:", "failed:"]
