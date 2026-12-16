"""The plan `up` runs for a user's run, one that names no seed options, before anything rents (AREA-1 to AREA-3),
against the stand-in vastai answering vast's recorded listings of 17, 18 and 20 Nov and four made up to shape a chain
of places, a pool whose cheapest offers share one network, an area whose far ends model past the bar's mean and one
whose sites seat the ring only with fills (`listings/`). Each listed address is a documentation address the stand-in
whois answers with that address's recorded origin, and each host's rental end moves by the time since the read, so the
seed's rule judges the offers as it would have then. Every expected line is a hand count from the listing's own fields
under the plan's rules (the places, the areas, each set, its networks, the modelled laps and the prices), made apart
from the code under test. A hop's round trip is the median the placement history the wheel ships measured for its two
sites, else 9.5 ms plus 0.0219 ms a great-circle km between their places, or their two networks' median where that is
higher. The made-up listings' hosts sit on private-use AS numbers (RFC 6996), which the history never measured.
"""

import contextlib
import functools
import hashlib
import io
import json
import os
import re
import shutil
import socket
import time
from collections.abc import Callable, Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Final, TextIO

import pytest

from pluralis.cli import models, names, reproduce, reproduce_plan, runs, up, up_inputs
from pluralis.cli.accounts import Setup, VastAccount
from pluralis.cli.console import Lines
from pluralis.cli.dispatch import command_line, main
from pluralis.cli.placement import areas, command, history, history_line, origin
from pluralis.cli.placement.arguments import parse_arguments
from pluralis.cli.prereg import Read, read_prereg
from pluralis.cli.run_steps import Reach

LISTINGS: Final = Path(__file__).with_name("listings")
RUN_RECORDS: Final = Path(__file__).with_name("run_records")
FLASH: Final = "deepseek-ai/DeepSeek-V4-Flash-0731"
FLASH_NAME: Final = "deepseek-v4-flash"
PRO_NAME: Final = "deepseek-v4-pro"
MIMO: Final = "mimo-v2.6-pro-rl"
DRY: Final = "; nothing is rented by --dry-run"
FLASH_PLAN: Final = f"plan    {FLASH_NAME}: 3 stages on RTX PRO 6000 cards, owner alice"
DEFAULT_PLAN: Final = f"plan    {FLASH_NAME}, the default: 3 stages on RTX PRO 6000 cards, owner alice"
CARDS: Final = ["RTX PRO 6000 S", "RTX PRO 6000 WS"]
# why: Flash's plan on listing-18-nov. Texas's three hosts are the only place holding three, each in its own network,
# and the starter history measured them: 120840 to 654869 at 3.14 ms, 120840 to 399895 at 9.12 and 399895 to 654869
# at 26.47, over the 25 ms ceiling, so their ring of 3 never closes. Spain's two hosts predict 22.29 ms, their two
# networks' measured pair, and Portugal's sits 503 km from Madrid, 20.5 ms on the line, so no area joins them.
# Bulgaria's third host has 66 GB of disk and its fourth downloads at 0.029 USD a GB, so Bulgaria holds 2. Every place
# seats 2 at most, Texas's 120840 and 654869 among them
TEXAS_18: Final = (
    "refused: vast's RTX PRO 6000 hosts seat at most 2 stages within a 15 ms mean hop round trip with no hop over 25 "
    f"ms, and {FLASH} needs 3 stages; try later, or raise the mean with --mean-hop-ms"
)
# why: Flash's plan on listing-30-nov, the live check's read of vast's listing cut to its 13 Czechia offers. 214845's 4
# download at 0.038 and 0.039 USD a GB, over the rule's 0.02, and 604253's 2 sit on a host the starter history holds
# dark: its 6 traceroutes drew no answer past its gateway and no trace proved a hop of it. That leaves 3497's 6 cards
# on AS5610 and 406593's 1 on AS8251, 2 hosts. A ring of 3 makes each place the neighbour of the other two, so 2 hosts
# seat 2 places at most, 10.23 ms apart by the median of their two networks' measured pairs, within the bars. The live
# check's plan chose Czechia with both of 604253's machines, and its check refused both
CZECHIA_30: Final = (
    "refused: vast's RTX PRO 6000 hosts seat at most 2 stages within a 15 ms mean hop round trip with no hop over 25 "
    f"ms, and {FLASH} needs 3 stages; try later, or raise the mean with --mean-hop-ms"
)
# why: Flash's plan on listing-fills, as a dry run prints it after its plan line: the set is one machine on each of the
# 3 hosts, one a cluster, every card at 0.40 USD an hour, 1/384 USD a GB down and 1/256 USD a GB up, 1.20 USD/h, and
# its lap 3 hops at half the line's 9.5 ms in one place, 14.2 ms. Each box bills to its 3.18 h guard with 108.06 GB
# down and 18.08 GB up, and the 3 stages' minute pulls bring 8.05 GB home, so at most is 3 x 1.6254 + 8.05 x 3/256 =
# 4.97 USD; expected is 3 x 0.4103 to place and load and 3 x 1.0979 to serve, 4.52. No box sits past the ring's 3
# places, so at most takes nothing off, the warning's worst case is at most, 4.97, and it names no machine past the
# ring's 3
FILLS_FLASH: Final = [
    "area    Germany: 11 offers on 3 hosts, modelled lap 14.2 ms, 1.20 USD/h, seats the ring on vast alone, chosen",
    (
        "plan    only 3 machines fit here, the ring's 3, so the run ends if one fails its check; no need to act, and "
        "if it ends, rerun later"
    ),
    (
        "price   about 4.52 USD in all, or 4.97 USD if the ring's machines run to their 3 h 00 min limit and the "
        "rest shut down once it's chosen"
    ),
]
# why: the same plan as a real run prints it: its machines in the chosen area, then the price; the model's line, each
# area's and the short pool's go to its log alone
FILLS_FLASH_RUN: Final = [
    "plan    3 machines with one RTX PRO 6000 each, rented on vast in Germany",
    FILLS_FLASH[-1],
]
FLASH_WARNED: Final = (
    "warning this run can cost a lot: about 4.52 USD, or 4.97 USD if this computer stops before the search ends; it "
    "rents no more machines than the ring's 3 to time round trips and find the ring, and any machine it rents "
    "beyond those, in place of one that's refused or fails or to seat a faster ring, costs extra"
)
# why: on listing-17-nov France's two hosts sit in one place, 9.5 ms apart on the line, and New York's host on AS174
# joins New Jersey's on AS701 and Virginia's, which passes at the 0.90 floor at 0.972, by the 11.31 ms the history
# measured between those two networks; the largest rings are 2 stages each, since Virginia's host shares New Jersey's
# host's network, AS701, so a ring of 3 there puts two boxes of one network side by side. Pro's candidates need 64 +
# 112 = 176 GB of disk, which France's two hosts (2,342 and 1,559 GB), New Jersey's (748) and New York's S offer
# (1,441) all hold, so the same rings pass and vast seats at most 2 of Pro's 11 stages too


def recorded(name: str, vast: Path) -> dict[str, tuple[int, str]]:
    """Recorded listing `name` as the stand-in vast's search reply, each host's rental end moved by the time since the
    read; each listed address's recorded origin."""
    record = json.loads((LISTINGS / f"{name}.json").read_text(encoding="utf-8"))
    since = time.time() - datetime.fromisoformat(record["read_utc"]).timestamp()
    offers = [offer | {"end_date": offer["end_date"] + since} for offer in record["offers"]]
    (vast / "offers.json").write_text(json.dumps(offers), encoding="utf-8")
    return {address: (asn, name) for address, (asn, name) in record["origins"].items()}


@pytest.fixture
def sources(fake_net, whois_of, tmp_path, monkeypatch):
    """A factory: recorded listing `name` behind the stand-in vast (`fake_net`), its origins behind a stand-in whois,
    the timings table TIMED (`timed`), and the state folder, which holds a seed's keys and the user's own placement
    history, under the test's own, so the plan predicts from the starter history alone; where the plan reads them."""
    del fake_net  # why: asked for the stand-in vast it puts first on PATH, which the plan's search reaches by name
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))

    def make(name: str) -> areas.Sources:
        host, _, port = whois_of(recorded(name, tmp_path / "vast")).rpartition(":")
        return areas.Sources(whois=(host, int(port)), timings=timed(tmp_path))

    return make


# why: the timings table the plan prices a run's setup by (`run_steps.modelled_setup_hours`), apart from the one the
# CLI ships, which each new run moves: its finding steps take 600 + 1,000 s and its loading steps 800 + 1,200 s, so
# a run places and loads in 3,600 s, 1 h
TIMED: Final = {"seed": 600.0, "burst": 1000.0, "install": 800.0, "weights": 1200.0}


def timed(folder: Path) -> Path:
    """TIMED as a timings table in `folder`, as the CLI ships its own."""
    steps = {name: {"unit": "", "p10_s": s, "p50_s": s, "p90_s": s, "runs": 7} for name, s in TIMED.items()}
    path = folder / "timings.json"
    path.write_text(json.dumps({"version": 1, "steps": steps}), encoding="utf-8")
    return path


def setup_of(credit_usd: float = 500.0) -> Setup:
    """alice's setup, with `credit_usd` on vast."""
    return Setup(owner="alice", vast=VastAccount(account="alice@example.com", credit_usd=credit_usd, cli="vastai"))


def shown(said: list[tuple[str, str]]) -> list[str]:
    """The plan's lines as the terminal shows them: a step line's word in its column, a refusal's alone."""
    return [f"{word:<8}{text}" if word else text for word, text in said]


def up_dry(words: Sequence[str], _folder: Path, planned: areas.Sources) -> tuple[list[tuple[str, str]], int]:
    """`up WORDS --dry-run` with no cap, its words parsed by the command line, reading through `planned`."""
    asked = up_inputs.asked_of(command_line().parse_args(["up", *words, "--dry-run"]), [])
    return up.dry_run(asked, setup_of(), sources=planned)


def reproduce_dry(folder: Path, planned: areas.Sources) -> tuple[list[tuple[str, str]], int]:
    """`reproduce prereg/prereg.json --dry-run` in `folder` of Flash's preregistration (`flash_preregistration`), every
    guard armed for the default backstop of 48 h, reading through `planned`."""
    with contextlib.chdir(folder):
        read, store = flash_preregistration(Path("prereg")), models.engine().public_store
        shape = reproduce.shape_for(read, store)
        asked = reproduce.Asked(read=read, shape=shape, hours=48.0, store=store, commit=read.prereg.commit)
        return reproduce_plan.dry_run(asked, setup_of(), root=folder / "runs", sources=planned)


# why: the preregistration's run on listing-fills seats the same set as Flash's `up`. Each candidate bills to its 48 h
# guard and the grace, 48.18 h, at 0.40 USD an hour, with 89.97 GB of downloads and 273.69 GB of frames each way (a
# verify frame of 197,225 bytes at 8 rounds a second), 4 x 21.2894 = 85.16 USD; the minute pulls of the 47 h after the
# setup hour bring 189.25 GB home at the three stages' 1/256 USD a GB, 2.22 USD, 87.38 in all, the warning's figure.
# The one box past the ring's 3 places bills its 0.40 USD an hour only to the setup's end, 47.18 h before its guard,
# 18.87 less, so at most is 68.50, and the warning's worst case puts 18.88 back, 87.38.
# Priced over that guard, the run would expect 63.93 USD for 47 h of serving.
# Under a 10 ms mean on listing-17-nov, France's two hosts, in one place under 10 ms apart, still seat 2 stages, and
# a ring of 3 within that mean would be one within 15 ms too, so vast still seats 2
@pytest.mark.model
@pytest.mark.assertion("AREA-1")
@pytest.mark.parametrize(
    ("dry", "listing", "status", "lines"),
    [
        (
            functools.partial(up_dry, []),
            "listing-18-nov",
            1,
            [DEFAULT_PLAN + DRY, TEXAS_18],
        ),
        pytest.param(
            functools.partial(up_dry, [MIMO]),
            "listing-fills",
            1,
            [
                f"plan    {MIMO}: 8 stages on RTX PRO 6000 cards, owner alice{DRY}",
                (
                    "plan    harder to set up: vast lists 8 RTX PRO 6000 cards close together less often than "
                    f"{FLASH_NAME}'s 3"
                ),
                (
                    "refused: vast's RTX PRO 6000 hosts seat at most 3 stages within a 15 ms mean hop round trip with "
                    f"no hop over 25 ms, and {MIMO} needs 8 stages; try later, or raise the mean with --mean-hop-ms"
                ),
            ],
            marks=pytest.mark.assertion("PLACE-51"),
        ),
        (
            functools.partial(up_dry, [FLASH_NAME]),
            "listing-17-nov",
            1,
            [
                FLASH_PLAN + DRY,
                (
                    "refused: vast's RTX PRO 6000 hosts seat at most 2 stages within a 15 ms mean hop round trip with "
                    f"no hop over 25 ms, and {FLASH} needs 3 stages; try later, or raise the mean with --mean-hop-ms"
                ),
            ],
        ),
        pytest.param(
            functools.partial(up_dry, [FLASH_NAME]),
            "listing-30-nov",
            1,
            [FLASH_PLAN + DRY, CZECHIA_30],
            marks=pytest.mark.assertion("PLACE-53"),
        ),
        (
            functools.partial(up_dry, [FLASH_NAME, "--mean-hop-ms", "10"]),
            "listing-17-nov",
            1,
            [
                FLASH_PLAN + DRY,
                "plan    the ring is held to a 10 ms mean hop round trip with no hop over 25 ms",
                (
                    "refused: vast's RTX PRO 6000 hosts seat at most 2 stages within a 10 ms mean hop round trip with "
                    f"no hop over 25 ms, and {FLASH} needs 3 stages; try later, or raise the mean with --mean-hop-ms"
                ),
            ],
        ),
        (
            functools.partial(up_dry, [PRO_NAME]),
            "listing-17-nov",
            1,
            [
                f"plan    {PRO_NAME}: 11 stages on RTX PRO 6000 cards, owner alice{DRY}",
                (
                    "plan    harder to set up: vast lists 11 RTX PRO 6000 cards close together less often than "
                    f"{FLASH_NAME}'s 3"
                ),
                (
                    "refused: vast's RTX PRO 6000 hosts seat at most 2 stages within a 15 ms mean hop round trip with "
                    "no hop over 25 ms, and deepseek-ai/DeepSeek-V4-Pro-0813 needs 11 stages; try later, or raise "
                    "the mean with --mean-hop-ms"
                ),
            ],
        ),
        (
            reproduce_dry,
            "listing-fills",
            0,
            [
                FLASH_PLAN + DRY,
                *FILLS_FLASH[:2],
                (
                    "price   about 1.00 USD in all, as the preregistration approves, or 66.09 USD if the "
                    "ring's machines run to their 48 h 00 min limit and the rest shut down once it's chosen"
                ),
                (
                    "warning this run can cost a lot: about 1.00 USD, or 66.09 USD if this computer stops before the "
                    "search ends; it rents no more machines than the ring's 3 to time round trips and find the "
                    "ring, and any machine it rents beyond those, in place of one that's refused or fails or to seat "
                    "a faster ring, costs extra"
                ),
                f"next    {names.command()} reproduce ./prereg/prereg.json --hours 48",
            ],
        ),
    ],
    ids=[
        "no model, so Flash, refused in Texas over a hop the history measured past the ceiling",
        "MiMo short of its ring on 3 hosts, one place a cluster",
        "Flash named, short of a ring on vast",
        "Flash short of a ring once the host the starter history holds dark is passed over",
        "Flash under a stricter mean of the user's own, short of a ring on vast",
        "Pro, harder to seat than Flash and short of a ring",
        "a preregistration priced at the spend it approves, under its 48 h guard",
    ],
)
def test_the_dry_run_plans_the_area_its_price_and_its_warning_or_says_why_vast_cant_seat_the_ring(
    sources, tmp_path, dry, listing, status, lines
):
    """`up --dry-run` serves Flash when it names no model, saying so, and prints the plan of each recorded listing and
    rents nothing: the area vast seats the ring in, best first and chosen, its short pool, its price, the warning that
    the run can cost a lot and the command that runs it, exit 0; with no area kept, the most stages vast's hosts seat
    against the ring's, exit 1, naming no cloud to fill in, since a user's run rents on vast alone. Pro's 11 stages,
    over Flash's 3, add the line that vast seats its ring less often. On 18 Nov's listing the history's own pair
    refuses Texas, whose third host it measured 26.47 ms from another, past the 25 ms ceiling: a plan that priced
    Texas's hops by the line through distance would seat Flash over that hop. On 30 Nov's read in Czechia the plan
    passes over host 604253, which the starter history holds dark, and the 2 hosts left seat 2 stages; a plan that
    counted it would choose Czechia, as the live check's did, and rent both its machines for the check to refuse.
    `reproduce PREREG --dry-run` under its 48 h backstop prices the set `up` would rent at the spend its
    preregistration approves, at most to that deadline, the warning, whose worst case is at most, since no machine sits
    past the ring's 3 places, and the command with the hours. A parser that required a model would refuse the bare
    command, a plan that counted Bulgaria's disk-short and dear hosts would seat Flash in Bulgaria, one that left the
    minute pulls out of at most would print other prices, and one that priced a preregistration's run over its guard
    would expect 63.93 USD. `up --mean-hop-ms 10` names that bar on a plan line of its own and in the refusal, which
    offers the option, as Flash's and Pro's do; a plan that dropped it would refuse within the 15 ms mean. MiMo's sites
    on listing-fills stand on 3 hosts, host A's two /24s one cluster, so they seat 3 of its 8 stages, one place a
    cluster, and the plan refuses, exit 1; one that counted each site's cards would seat 7."""
    said, ended = dry(tmp_path, sources(listing))

    assert (ended, shown(said)) == (status, lines)


# why: listing-chain puts 2 hosts at Amsterdam, 4 at Brussels and 2 at Luxembourg, each in its own network; on the line
# Amsterdam to Brussels models 13.29 ms (173.2 km) and Brussels to Luxembourg 13.60 (187.2 km), Amsterdam to Luxembourg
# 16.48 (318.7 km), so no 8 of them sit every two within the 15 ms mean, but the ring round the three places,
# Luxembourg closing it to Amsterdam under the 25 ms ceiling, laps (5 x 9.5 + 13.29 + 13.60 + 16.48) / 2 = 45.4 ms, an
# 11.36 ms mean hop, at 8 x 0.40 USD/h; a ring that left Brussels twice laps 45.9.
# listing-three-networks puts 25 hosts at Frankfurt, 20 at 0.30 USD/h on one AS, 2 at 0.90 on a second and 3 at 0.25,
# 0.95 and 1.00 on a third: the 7 cheapest seat 2 stages, and 5, 1 and 1 seat Flash's 3 at 2.65 USD/h, lap 3 x 9.5 / 2
# = 14.2 ms.
# listing-far-ends puts 20 at Frankfurt on one AS, 1 at Luxembourg (0.90) and 1 at Brussels (0.25) on two others, so a
# search that tried each 7 of Frankfurt's and Brussels's would pass its 100,000 partial sets: Frankfurt to Luxembourg
# models 13.68 ms (191.0 km), Luxembourg to Brussels 13.60, Frankfurt to Brussels 16.45 (317.2 km), under the 25 ms
# ceiling, so the ring of the three laps (13.68 + 13.60 + 16.45) / 2 = 21.9 ms, a 14.58 ms mean hop, and the pool is
# Luxembourg's, Brussels's and 5 of Frankfurt's, 2.65 USD/h.
# listing-crowded-hosts puts 43 offers at Frankfurt: 13 hosts of 3 machines each on one AS at 0.30 USD/h, their offer
# ids machine by machine, and 4 hosts on a second AS at 0.90. A set holds one machine a host, so MiMo's pool of 17 is
# a machine of each of the 13 hosts and the 4 others, 13 x 0.30 + 4 x 0.90 = 7.50 USD/h, whose two networks close a
# ring of 8 stages, 4 boxes of each, lap 8 x 9.5 / 2 = 38.0 ms; a search that tried each host's 3 machines would pass
# its 100,000 partial sets, since 3^13 is 1,594,323.
CHAIN: Final = (
    "area    Belgium, Luxembourg and Netherlands: 8 offers on 8 hosts, modelled lap 45.4 ms, 3.20 USD/h, seats the "
    "ring on vast alone, chosen"
)
THREE_NETWORKS: Final = (
    "area    Germany: 25 offers on 7 hosts, modelled lap 14.2 ms, 2.65 USD/h, seats the ring on vast alone, chosen"
)
CROWDED_HOSTS: Final = (
    "area    Germany: 43 offers on 17 hosts, modelled lap 38.0 ms, 7.50 USD/h, seats the ring on vast alone, chosen"
)
FAR_ENDS: Final = (
    "area    Belgium, Germany and Luxembourg: 22 offers on 7 hosts, modelled lap 21.9 ms, 2.65 USD/h, seats the ring "
    "on vast alone, chosen"
)


@pytest.mark.model
@pytest.mark.assertion("AREA-1")
@pytest.mark.parametrize(
    ("listing", "model", "status", "lines"),
    [
        ("listing-chain", MIMO, 0, [CHAIN]),
        ("listing-three-networks", FLASH, 0, [THREE_NETWORKS]),
        ("listing-crowded-hosts", MIMO, 0, [CROWDED_HOSTS]),
        ("listing-far-ends", FLASH, 0, [FAR_ENDS]),
    ],
    ids=[
        "MiMo on a chain of places whose ends sit past the mean",
        "Flash where the cheapest offers crowd one network",
        "MiMo where one network's hosts each list 3 machines",
        "Flash on vast alone, its ring's ends under the ceiling",
    ],
)
def test_the_pool_seats_what_vast_seats_with_each_hop_held_to_the_bar(sources, listing, model, status, lines):
    """The plan seats MiMo on vast alone along a chain of places whose two ends model past the 15 ms mean, since the
    ring is held to the mean of its own hops and to the 25 ms ceiling, and where one network's hosts each list 3
    machines. Where 20 of the cheapest offers crowd one network it seats Flash on vast alone with the cheapest pool
    whose networks seat the ring. Where Flash's ring of three places closes over a 16.45 ms hop at a 14.58 ms mean it
    seats the ring on vast alone. A pool picked by price alone would refuse the first Flash area, a search that tried
    each of a host's machines would fail the crowded hosts past its bound, one that tried every choice among one
    network's alike offers would fail the second Flash area past it, and a plan that held each hop to 15 ms would
    refuse the last ring."""
    asked = up_inputs.Asked(model=model, hours=2.0)

    said, ended = up.dry_run(asked, setup_of(), sources=sources(listing))

    assert (ended, [line for line in shown(said) if line.startswith(("area", "refused"))]) == (status, lines)


# why: Flash's plan on listing-20-nov. New York lists hosts 173452 on AS395383 and 234190 on AS174, and Virginia
# 168410 on AS7922 and 591700 and 464552 on Amazon's AS14618, one network. The starter history measured 234190 to
# 591700 at 7.01 ms, a pair of AS174 and AS14618, so that pair joins the two places the line puts 17.17 ms apart
# (350.2 km), and the line prices 234190 to 464552 at 17.17; Michigan, Ontario and Quebec sit over 15 ms from both on
# the line and join neither. A ring of 3 needs three networks, so it crosses New York's two hosts, which the history
# measured at 1.61 ms, 234190 to 591700 at 7.01 and New York to Virginia once on the line, (1.61 + 7.01 + 17.17) / 2 =
# 12.9 ms. The set is a card of each of the 5 sites,
# 1.5067 + 1.5597 + 1.6892 + 1.7440 + 1.8533 = 8.35 USD/h; each to its 3.18 h guard with 108.06 GB down and 18.08 GB
# up, and the 3 stages' minute pulls of 8.05 GB at the three highest upload prices, 28.37 USD; expected, the 5 to
# place and load for 1 h and 3 stages at their mean for 2 h, 19.21. The command reads the timings table the CLI ships,
# whose finding and loading phases take 983 + 433.5 (the ring survey's median) + 1,073 s, 0.692 h, so the 5 cost 8.35
# x 0.308 = 2.58 USD less to place and load, 16.63, and the pulls run 0.308 h longer to the guard, 3 x 1.24 GB at
# 0.0133 + 0.0039 + 0.0039 USD a GB, 0.026 more, 28.398. The two cheapest, past the ring's 3 places, bill only to the
# end of the 1 h the guard allows 3 stages to place and load, (1.5067 + 1.5597) x 2.1833 h = 6.6950 less, so at most
# is 21.70 USD; the warning's worst case puts the 6.6950 back rounded up, 28.40, and names the 2 machines past the
# ring's 3
FLASH_20: Final = [
    (
        "area    New York and Virginia: 6 offers on 5 hosts, modelled lap 12.9 ms, 8.35 USD/h, seats the ring on vast "
        "alone, chosen"
    ),
    (
        "plan    only 5 machines fit here for the ring's 3, so the run goes on if 2 fail their checks and ends if 3 "
        "do; no need to act, and if it ends, rerun later"
    ),
    (
        "price   about 16.63 USD in all, or 21.70 USD if the ring's machines run to their 3 h 00 min limit and "
        "the rest shut down once it's chosen"
    ),
    (
        "warning this run can cost a lot: about 16.63 USD, or 28.40 USD if this computer stops before the search "
        "ends; it rents 2 more machines than the ring's 3 to time round trips and find the ring, and any machine it "
        "rents beyond those, in place of one that's refused or fails or to seat a faster ring, costs extra"
    ),
]
# why: Texas on listing-20-nov lists 3 sites, a card each, on AS25846 and AS16591, and a ring of 3 needs 3 networks
TEXAS_20: Final = (3, ["its sites seat no ring of 3 with no two neighbours on one host or in one network"])


@pytest.mark.model
@pytest.mark.assertion("AREA-1")
@pytest.mark.usefixtures("own_home")
def test_up_dry_run_checks_the_setup_on_vast_alone_then_plans_and_prices_the_run(
    sources, gcp_project, aws_account, capsys, monkeypatch
):
    """`up --dry-run`, run through the command, with a vast key, and the GCP and AWS settings and CLIs present as a
    user with both logins has them, prints the setup of vast alone, the stand-in vast CLI on PATH among it, then
    Flash's plan on 20 Nov's listing: New York and Virginia seat the ring on 5 hosts, joined by the pair the history
    measured at 7.01 ms where the line puts the two places 17.17 ms apart, its price, its warning and the command that
    runs it, exit 0. A setup that read either cloud would print its line, and a lapsed login's fix, on a run that rents
    on vast alone; a dry run that only checked the setup prints no price, and a plan that priced every pair by the line
    through distance would join no area that seats 3 there."""
    lookup, whois = socket.getaddrinfo, {(origin.WHOIS_HOST, origin.WHOIS_PORT): sources("listing-20-nov").whois}
    # why: the plan's IP-to-ASN query reaches the stand-in whois by Team Cymru's name; any other name fails the lookup,
    # so nothing the command reads leaves this machine
    monkeypatch.setattr(socket, "getaddrinfo", lambda host, port, *rest: lookup(*whois[host, port], *rest))
    monkeypatch.setenv(names.owner_variable(), "alice")
    # why: the test kit's environment names a gcloud configuration and an AWS profile (`fixtures.ACCOUNTS`), and
    # gcloud's and AWS's stand-ins go first on PATH, so both clouds are set up as far as this machine shows
    monkeypatch.setenv("PATH", os.pathsep.join((str(gcp_project), str(aws_account), os.environ["PATH"])))
    status = main(["up", "--dry-run"])

    assert (status, capsys.readouterr().err.splitlines()) == (
        0,
        [
            "owner   alice",
            "vast    account alice@example.com, 500.00 USD of credit",
            f"vast    CLI {shutil.which('vastai')}",
            DEFAULT_PLAN + DRY,
            *FLASH_20,
            f"next    {names.command()} up {FLASH_NAME}",
        ],
    )


@pytest.mark.model
@pytest.mark.assertion("AREA-2")
def test_a_run_whose_balance_doesnt_cover_its_price_rents_nothing(sources, tmp_path):
    """`up FLASH` on the fills listing with a vast balance of 4.80 USD under the 4.97 the run is expected to bill at
    most prints the plan's machines and price, the warning that the run can cost a lot, then the refusal, exit 2; no
    placement step runs. A run that checked the balance against the 4.52 USD it expects would rent boxes vast stops,
    and one that warned after the seed would warn once the money is spent."""
    err, ran = io.StringIO(), []
    lines = Lines(tmp_path / "lines.log", err=err, out=io.StringIO(), rich=False)
    reach = Reach(place=lambda argv: ran.append(argv) or 0, sources=sources("listing-fills"))
    asked = up_inputs.Asked(model=FLASH, hours=2.0)
    with (tmp_path / "up.log").open("w", encoding="utf-8") as log:
        status = up.run_in(lines, log, tmp_path, asked, setup_of(4.8), reach=reach)
    lines.close()
    refused = (
        "refused: your vast balance is 4.80 USD and this run is expected to bill up to 4.97 USD on vast; add credit "
        "and rerun"
    )

    assert (status, ran, err.getvalue().splitlines()) == (2, [], [*FILLS_FLASH_RUN, FLASH_WARNED, refused])


# why: a run the seed's table makes in the test's folder, given its lines, log and reach; the run's folder
type Ran = Callable[[Path, Lines, TextIO, Reach], Path]


def upped(options: tuple[str, ...]) -> Ran:
    """`up FLASH` for 2 serving hours, with `options` after --, in the test's folder."""

    def ran(folder: Path, lines: Lines, log: TextIO, reach: Reach) -> Path:
        asked = up_inputs.Asked(model=FLASH, hours=2.0, seed_options=options)
        up.run_in(lines, log, folder, asked, setup_of(), reach=reach)
        return folder

    return ran


def flash_preregistration(folder: Path) -> Read:
    """A preregistration in `folder` of one part over one request on Flash's ring of 3 stages at K 5, with no seed
    options of its own, read as `reproduce` reads it."""
    folder.mkdir()
    workload = b'{"id": "gsm8k-04"}\n'
    (folder / "check.jsonl").write_bytes(workload)
    prereg = {
        "version": 1,
        "name": "flash-check",
        "model": FLASH,
        "commit": "0" * 40,
        "stages": 3,
        "draft_length": 5,
        "workloads": {"check": {"path": "check.jsonl", "sha256": hashlib.sha256(workload).hexdigest()}},
        "parts": [{"name": "t1", "workload": "check"}],
        "expected_usd": 1.0,
    }
    (folder / "prereg.json").write_text(json.dumps(prereg), encoding="utf-8")
    return read_prereg(folder / "prereg.json")


def reproduced(candidates: int | None) -> Ran:
    """`reproduce` of Flash's preregistration (`flash_preregistration`), every guard armed for
    3 h, as `up`'s hour of setup and 2 of serving arm them, and `--candidates` giving `candidates`, in a run folder
    of its own under the test's folder."""

    def ran(folder: Path, lines: Lines, log: TextIO, reach: Reach) -> Path:
        read, store, run_dir = flash_preregistration(folder / "prereg"), models.engine().public_store, folder / "r1"
        shape = reproduce.shape_for(read, store)
        asked = reproduce.Asked(
            read=read,
            shape=shape,
            hours=3.0,
            store=store,
            commit=read.prereg.commit,
            candidates=candidates,
        )
        run_dir.mkdir()
        reproduce.run_in(lines, log, run_dir, asked, setup_of(), reach=reach)
        return run_dir

    return ran


@pytest.mark.model
@pytest.mark.assertion("AREA-3")
@pytest.mark.parametrize(
    ("listing", "run", "seeded", "texas"),
    [
        (
            "listing-20-nov",
            upped(()),
            (
                5,
                CARDS,
                ["New York, US", "Virginia, US"],
                36,
                "0",
                ["1.507", "1.560"],
                ["1.507", "1.507"],
            ),
            TEXAS_20,
        ),
        (
            "listing-three-networks",
            upped(()),
            (
                7,
                CARDS,
                ["Germany, DE"],
                25,
                "0",
                ["0.250"],
                ["0.250", "0.950", "1.000"],
            ),
            None,
        ),
        (
            "listing-18-nov",
            upped(("--stages", "3", "--location", "Spain, ES")),
            (7, CARDS[:1], ["Spain, ES"], None, "0", [], []),
            None,
        ),
        (
            "listing-20-nov",
            reproduced(None),
            (
                5,
                CARDS,
                ["New York, US", "Virginia, US"],
                36,
                "0",
                ["1.507", "1.560"],
                ["1.507", "1.507"],
            ),
            TEXAS_20,
        ),
        (
            "listing-three-networks",
            reproduced(4),
            (4, CARDS, ["Germany, DE"], 25, "0", ["0.250"], ["0.250", "0.950", "1.000"]),
            None,
        ),
    ],
    ids=[
        "a user's run seeds the plan's set",
        "a user's run seeds the plan's set across the networks it priced",
        "an operator's run seeds as the operator says",
        "a preregistration's run seeds the plan's set",
        "a preregistration's run seeds the set its --candidates bounds",
    ],
)
def test_the_seed_rents_from_the_plans_own_read_in_its_area(sources, tmp_path, listing, run, seeded, texas):
    """A user's `up FLASH` on 20 Nov's listing seeds a pool of the plan's 5 offers, both editions of the
    card, in New York and Virginia, from the 36 offers the plan read and wrote to the run's folder, its seed judging
    each hop by the history the plan read, and once vast refuses c1's, it reads vast's offers again, and when that
    one search the stand-in fails, its next create goes to its host's other machine from the plan's read: the seed,
    run through placement's own command, searches vast at no other time. vast refuses every create here, so once c2's
    is refused too the 3 left seat no ring and the seed tries no more. Where the cheapest offers crowd one
    network, the seed's first create of each candidate goes to the plan's pool, by the origins the plan wrote, and once
    vast refuses c1's, the third network's only cheap offer, its next creates go to that network's two others, at 0.95
    and then 1.00 USD/h, since only a box on that network still seats the ring, and with neither the seed tries no
    other candidate. An operator's run seeds 7 at its own
    location with the seed's default card and searches, as before, and the failed search rents nothing. A
    preregistration's `reproduce` with no seed options plans and seeds as `up` does on 20 Nov, the same 5, and where
    the cheapest crowd one network, with `--candidates 4`, the cheapest 4 that still seat the ring, the third network's
    0.25, two of the first's at 0.30 and the second's 0.90, c1 again moving to 0.95 and 1.00. A seed that searched
    before renting, or chose its set or a refused offer's replacement by price alone or by distance alone, could rent
    another set than the plan priced, or none; one that ended at a failed read again rented no replacement; one that
    went on renting past the stop paid for boxes no ring could use; a `reproduce` that skipped the plan, or rented
    `--candidates` in place of the plan's set, would rent twice the stages plus one, and one that dropped
    `--candidates` would rent the plan's 7. The plan's record keeps Texas's cheapest set and why it seats no ring on
    20 Nov; a census searching none keeps none."""
    vast, ran = tmp_path / "vast", []
    planned = sources(listing)
    lines = Lines(tmp_path / "lines.log", err=io.StringIO(), out=io.StringIO(), rich=False)

    def place(argv: Sequence[str]) -> int:
        ran.append(argv)
        if argv[0] != "seed":
            return 0 if argv[0] == "release" else 2
        (vast / "search-fails").write_text("1", encoding="utf-8")
        return command.main(argv)

    with (tmp_path / "up.log").open("w", encoding="utf-8") as log:
        run_dir = run(tmp_path, lines, log, Reach(place=place, sources=planned))
    lines.close()
    args = parse_arguments(ran[0])
    read = args.listing and len(json.loads(Path(args.listing).read_text(encoding="utf-8")))
    # why: the stand-in refuses every create, which moves its candidate to another offer, so a candidate's first
    # create, the first `renting cN` line of its name in the seed's lines `up` logs, is the offer the seed chose for
    # it, c1's later lines the offers that took its place, and no candidate is tried once the rest can't seat the ring
    tried = re.findall(
        r"renting (c\d+): offer \d+, [^,]+ at ([\d.]+) USD/h", (tmp_path / "up.log").read_text(encoding="utf-8")
    )
    chosen = sorted(dict(reversed(tried)).values())
    replaced = [usd for name, usd in tried if name == "c1"]
    searches = (vast / "search-fails").read_text(encoding="utf-8")
    kept = args.listing and json.loads((run_dir / areas.AREA_FILE).read_text(encoding="utf-8"))["areas"]
    found = next(((len(a["offers"]), a["problems"]) for a in kept or () if a["locations"] == ["Texas, US"]), None)

    assert (args.count, args.gpu, args.location, read, searches, chosen, replaced) == seeded
    assert found == texas
    assert (args.listing is None) or (Path(args.listing), args.origins) == (
        run_dir / areas.LISTING_FILE,
        run_dir / areas.ORIGINS_FILE,
    )


# why: a recorded read of vast's listing, cut to its Norway, Sweden and Spain offers (`listings/listing-2332.json`),
# and the records of the placement that rented from it as they stood once its choose failed
# (`run_records/listing-2332/`), each host's address mapped to a documentation one (RFC 5737), which joins no two hosts
# in a /24 network, and the owner alice. Sweden's three hosts the run rented, 394614, 181901 and 618916, sit in
# Stockholm in three networks, each hop 9.5 ms on the line, a lap of 3 x 9.5 / 2 = 14.2 ms, under Spain's 17.5 ms,
# which holds none of the run's hosts; Norway's 1276 sits 416 km off, 18.6 ms on the line, past the 15 ms mean that
# joins two places. The run measured 394614 to 181901 at 18.58 ms, the mean of its two directions' medians, 18.5805 and
# 18.582 ms, and its check found 618916's box dark, so the next plan passes over host 618916 and Sweden's other 2 hosts
# seat no ring of 3. Had the check found c3's traffic leaving from another address, or had c3 never answered ssh in two
# runs, the run would refuse 618916's machine 151020 for a day, which holds 2 of Sweden's 4 offers, with the same plan
SWEDEN_2332: Final = (
    "area    Sweden: 4 offers on 3 hosts, modelled lap 14.2 ms, 4.54 USD/h, seats the ring on vast alone"
)
# why: Sweden once a run's line holds the 18.58 ms its hop between 394614 and 181901 measured, which the plan's lap
# then takes in place of the line through distance
SWEDEN_2332_MEASURED: Final = (
    "area    Sweden: 4 offers on 3 hosts, modelled lap 18.8 ms, 4.54 USD/h, seats the ring on vast alone"
)
SPAIN_2332: Final = (
    "area    Spain: 5 offers on 4 hosts, modelled lap 17.5 ms, 6.03 USD/h, seats the ring on vast alone"
)


# why: a change to the seed's and the check's records, as their JSON, made before the replayed run's line is written
type Change = Callable[[dict[str, Any], dict[str, Any]], None]


def replayed(place: Path, changed: Change, seeded: datetime) -> None:
    """listing-2332's run records in `place` as a run seeded at `seeded` would leave them, so a refusal its line adds
    holds for the next plan, with `changed` made to its seed and its check."""
    shutil.copytree(RUN_RECORDS / "listing-2332", place, dirs_exist_ok=True)
    seed = json.loads((place / "seed.json").read_text(encoding="utf-8"))
    check = json.loads((place / "check.json").read_text(encoding="utf-8"))
    changed(seed, check)
    seed["created_utc"] = seeded.isoformat()
    (place / "seed.json").write_text(json.dumps(seed), encoding="utf-8")
    (place / "check.json").write_text(json.dumps(check), encoding="utf-8")


def as_recorded(_seed: dict[str, Any], _check: dict[str, Any]) -> None:
    """No change: c3's check, of host 618916, found its box dark."""


def egress_elsewhere(_seed: dict[str, Any], check: dict[str, Any]) -> None:
    """c3's check, of host 618916's machine 151020, finding its traffic leaving from 192.0.2.77, not its public
    192.0.2.3, and its traceroutes answered, and refusing the box for it, the one fault of the four boxes."""
    problem = "egress 192.0.2.77 is not the public 192.0.2.3"
    check["hosts"][2] |= {"egress_ip": "192.0.2.77", "problems": [problem], "pinned": True}


def egress_abroad(_seed: dict[str, Any], check: dict[str, Any]) -> None:
    """c3's check finding machine 151020's traffic leaving from Germany, though its listing names Sweden, and refusing
    the box for it."""
    check["hosts"][2] |= {"egress_loc": "DE", "problems": ["egress in DE, not SE"], "pinned": True}


def tunnelled(_seed: dict[str, Any], check: dict[str, Any]) -> None:
    """c3's check finding a tunnel interface, tunl0, on machine 151020, and refusing the box for it."""
    check["hosts"][2] |= {"tunnels": ["tunl0"], "problems": ["tunnel interfaces: tunl0"], "pinned": True}


def never_answered(seed: dict[str, Any], check: dict[str, Any]) -> None:
    """c3's box, of host 618916's machine 151020, lost with no ssh answer, so no check of it."""
    seed["candidates"][2] |= {"state": "lost", "note": "no ssh answer within 300 s of running"}
    del check["hosts"][2]


def all_silent(seed: dict[str, Any], check: dict[str, Any]) -> None:
    """Every box lost with no ssh answer, as this machine's link dropping through the wait leaves them, so no check."""
    for candidate in seed["candidates"]:
        candidate |= {"state": "lost", "note": "no ssh answer within 300 s of running"}
    check["hosts"].clear()


def silent_beside_an_answer(seed: dict[str, Any], check: dict[str, Any]) -> None:
    """c3's box lost with no ssh answer while a fifth box on its machine 151020 answered."""
    never_answered(seed, check)
    seed["candidates"].append(seed["candidates"][2] | {"name": "c5", "instance_id": 7005, "state": "answering"})


# why: the instants the replayed seed's wait for ssh answers and a later add's began (`Candidate.waited_utc`)
SEED_WAIT, ADD_WAIT = "2026-11-26T23:36:12+00:00", "2026-11-26T23:58:40+00:00"


def an_add(seed: dict[str, Any], count: int, **box: Any) -> list[str]:
    """The names of `count` boxes an add rented after the seed's four, each c4's copy on a host and machine of its
    own with `box` made to it, waited on at ADD_WAIT, the seed's four at SEED_WAIT."""
    for candidate in seed["candidates"]:
        candidate["waited_utc"] = SEED_WAIT
    names = [f"c{n}" for n in range(5, 5 + count)]
    for n, name in enumerate(names, start=5):
        ids = {"name": name, "instance_id": 7000 + n, "host_id": 700000 + n, "machine_id": 700000 + n}
        seed["candidates"].append(seed["candidates"][3] | ids | {"waited_utc": ADD_WAIT} | box)
    return names


def add_silent_at_once(seed: dict[str, Any], _check: dict[str, Any]) -> None:
    """An add's three boxes lost with no ssh answer in their one wait, as this computer's link dropping through it
    leaves them, though the seed's four answered theirs."""
    an_add(seed, 3, state="lost", note="no ssh answer within 300 s of running")


def add_tunnels_kept(seed: dict[str, Any], check: dict[str, Any]) -> None:
    """An add's four boxes, each whose check found a tunnel interface, tun0, which the check kept and failed on, as
    most of the boxes it reached, the add's and the seed's three it checked again beside them, met it at once."""
    names = an_add(seed, 4)
    for n, name in enumerate(names, start=5):
        address = {"instance_id": 7000 + n, "public_ip": f"192.0.2.{n}", "egress_ip": f"192.0.2.{n}"}
        fault = {"tunnels": ["tun0"], "problems": ["tunnel interfaces: tun0"]}
        check["hosts"].append(check["hosts"][3] | {"name": name} | address | fault)
    kept = "with a failed check, as the fault may be this machine's; check again once its connection holds"
    check["problems"] = [f"kept {', '.join(names)} {kept}"]


@pytest.mark.unit
@pytest.mark.assertion("PLACE-50")
@pytest.mark.parametrize(
    ("changed", "refused"),
    [
        (egress_abroad, [(151020, "egress")]),
        (tunnelled, [(151020, "tunnel")]),
        (never_answered, [(151020, "no_answer")]),
        (all_silent, []),
        (silent_beside_an_answer, []),
        (add_silent_at_once, []),
        (add_tunnels_kept, []),
    ],
    ids=[
        "its egress in another country",
        "a tunnel interface",
        "its one box silent",
        "every box silent at once",
        "silent while another box on its machine answered",
        "an add's boxes silent at once beside the seed's answers",
        "an add's tunnels the check kept",
    ],
)
def test_a_placements_line_refuses_a_machine_only_for_a_cause_of_its_own(tmp_path, changed, refused):
    """The line a failed placement adds to the history refuses machine 151020 when its check refused its box for its
    egress in another country than its listing's or a tunnel interface, and holds its silent box as a no-answer, but
    refuses nothing when every box one wait reached went silent at once, as this computer's link dropping leaves them,
    whether or not the seed's boxes answered beside an add's, when another box on the machine answered, or when the
    check kept boxes whose tunnels most of the boxes it reached met at once. A line that blamed a machine for this
    computer's outage, or judged one wait's boxes beside another's, would keep a working machine out for a day; one
    that missed the check's refusal for the machine's own setup would rent the machine again."""
    replayed(tmp_path, changed, datetime.now(UTC))

    line = history_line.line_of(tmp_path)

    assert line is not None
    assert [(machine.machine, machine.step) for machine in line.refused] == refused


def failed_run(tmp_path: Path, planned: areas.Sources, changed: Change, seeded: datetime) -> list[str]:
    """The area lines of `up --dry-run` after `up` on listing-2332 replays a failed run's records with `changed`
    made to them, seeded at `seeded`, to the choose that fails."""
    run_dir = tmp_path / f"up-{seeded.timestamp():.0f}"
    run_dir.mkdir()

    def replay(argv: Sequence[str]) -> int:
        if argv[0] == "seed":
            replayed(run_dir / runs.PLACE, changed, seeded)
        return 1 if argv[0] == "choose" else 0

    lines = Lines(run_dir / "lines.log", err=io.StringIO(), out=io.StringIO(), rich=False)
    asked = up_inputs.Asked(model=FLASH, hours=2.0)
    with (run_dir / "up.log").open("w", encoding="utf-8") as log:
        up.run_in(lines, log, run_dir, asked, setup_of(), reach=Reach(place=replay, sources=planned))
    lines.close()
    after, _ = up_dry([], tmp_path, planned)
    return [line for line in shown(after) if line.startswith("area")]


@pytest.mark.model
@pytest.mark.assertion("PLACE-50")
@pytest.mark.parametrize(
    ("changes", "planned_after", "silent", "refused"),
    [
        ((as_recorded,), [[SPAIN_2332 + ", chosen"]], 1, []),
        ((egress_elsewhere,), [[SPAIN_2332 + ", chosen"]], 0, [(151020, "egress")]),
        (
            (never_answered, never_answered),
            [[SPAIN_2332 + ", chosen", SWEDEN_2332_MEASURED], [SPAIN_2332 + ", chosen"]],
            0,
            [(151020, "no_answer"), (151020, "no_answer")],
        ),
    ],
    ids=["its check found 618916 dark", "its check found 618916's egress elsewhere", "618916's box silent twice"],
)
def test_a_rerun_on_the_same_listing_plans_from_what_the_failed_search_measured(
    sources, tmp_path, changes, planned_after, silent, refused
):
    """`up` on a recorded listing plans Sweden's ring of the three hosts a failed run rented from it; its placement
    replays that run's records to the choose that failed; and `up --dry-run` on the same listing then plans Spain's
    alone, since the run's line in the user's placement history keeps host 618916 out: dark, since its box's
    traceroutes drew no answer past its gateway, or, with its box's traffic leaving from another address, its machine
    refused for a day. A box that never answered ssh only suspects its machine, so after one such run Sweden is still
    listed, at the lap its measured hop gives, and after the second it is passed over. The history holds the run's
    18.58 ms between 394614 and 181901 too. A command that keeps no line, or a search that reads no refusal of a
    box's own, plans Sweden's ring again and rents the host whose box just failed; one that refused a machine on one
    silent box would keep it out for this machine's own outage."""
    planned = sources("listing-2332")
    before, _ = up_dry([], tmp_path, planned)
    now = datetime.now(UTC)

    afters = [
        failed_run(tmp_path, planned, changed, now - timedelta(minutes=len(changes) - run))
        for run, changed in enumerate(changes)
    ]
    found = history.read(names.state_dir())

    assert [line for line in shown(before) if line.startswith("area")] == [
        SWEDEN_2332 + ", chosen",
        SPAIN_2332,
    ]
    assert afters == planned_after
    assert (
        found.medians["vast:181901/AS8434", "vast:394614/AS29518"],
        found.hosts["vast:618916"].trace_silent,
        [(machine.machine, machine.step) for machine in found.refused],
    ) == (pytest.approx(18.58), silent, refused)


@pytest.mark.model
@pytest.mark.assertion("PLACE-53")
@pytest.mark.parametrize(
    ("hours_ago", "areas"),
    [(1.0, [SPAIN_2332 + ", chosen"]), (25.0, [SWEDEN_2332 + ", chosen", SPAIN_2332])],
    ids=["refused an hour ago", "refused a day and an hour ago"],
)
def test_the_next_plan_passes_over_a_machine_a_ring_measurement_refused_for_a_day(sources, tmp_path, hours_ago, areas):
    """`up --dry-run` on a recorded listing whose Sweden holds 4 offers on 3 hosts, 2 of them the cards of host
    618916's machine 151020, after a qualify refused that machine: an hour later the plan passes over both cards,
    which leaves Sweden 2 offers on 2 hosts, too few to seat Flash's 3 places with no two neighbours on one host, so it
    chooses Spain's ring; a day and an hour later it plans Sweden's ring again at 14.2 ms. A search that didn't read
    the history's refusals would rent again the machine whose links just failed a ring, and one that never let a
    refusal lapse would keep a mended machine out for good."""
    planned = sources("listing-2332")
    refused = history.Refused(machine=151020, utc=datetime.now(UTC) - timedelta(hours=hours_ago), step="qualify")
    history.append(names.state_dir(), history.History(version=1, hosts={}, sites={}, pairs=[], refused=[refused]))

    said, _ = up_dry([], tmp_path, planned)

    assert [line for line in shown(said) if line.startswith("area")] == areas
