"""The seed's choice of offers against the stand-in vast: the cheapest set in one metro, one offer a cluster, what the
offer rule refuses, and a named machine's offer coming first."""

import itertools
import json
import re
import time
from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import strategies as st

from pluralis.cli.deadline import Deadline
from pluralis.cli.placement import (
    choice,
    command,
    fleet,
    history,
    modelled_ring,
    offer_sets,
    origin,
    places,
    records,
    seed_records,
)
from pluralis.cli.placement.ends import Ends
from pluralis.cli.provision import DEFAULT_DISK_GB, MAX_USD_PER_DOWNLOAD_GB, offer_rule
from pluralis.cli.rental import OfferRule, parse_offer, refusal
from pluralis.testing.fleet_stand_in import (
    ADDRESSES,
    OTHER,
    instance,
    listed,
    offer,
    provider,
    seed_args,
)

# why: a two-stage ring with no spare, which every set here seats, its boxes past the ring released within the hour
# the rule prices each for, so each set is priced whole
RING = Ends.of(2, spare=False)


def placement_rule(max_usd: float) -> OfferRule:
    """Seed's offer rule for RTX 3060s rented an hour under `max_usd`, each box downloading its image and its setup."""
    return offer_rule(
        ["RTX 3060"],
        max_usd,
        Deadline.after(1.0),
        disk_gb=DEFAULT_DISK_GB,
        download_gb=offer_sets.DOWNLOAD_GB,
        min_gpu_bytes={},
    )


# why: in Bulgaria 102 is another host's card on 101's /24 and 114 another card of 103's host, each in a cluster the
# set holds, so the set is 101, 103 and 104 at 0.97 USD an hour; every offer but 101's and 102's stands at a
# documentation address, with no /24 to join it to another; Czechia holds two, and CROWDED_CZECHIA adds 111 under the
# reliability floor, 112 on 106's host and UNREADABLE, a record vast lists in Bulgaria whose offer can't be read;
# Serbia's set is 108, 109 and 110 at 0.63
BULGARIA = [
    offer(101, 0.30, 1, "192.31.196.10", "Bulgaria, BG"),
    offer(102, 0.315, 2, "192.31.196.20", "Bulgaria, BG"),
    offer(103, 0.32, 3, "192.0.2.30", "Bulgaria, BG"),
    offer(114, 0.33, 3, "192.0.2.31", "Bulgaria, BG"),
    offer(104, 0.35, 4, "192.0.2.40", "Bulgaria, BG"),
    offer(105, 0.36, 5, "192.0.2.50", "Bulgaria, BG"),
]


CZECHIA = [offer(106, 0.10, 6, "192.0.2.60", "Czechia, CZ"), offer(107, 0.11, 7, "192.0.2.70", "Czechia, CZ")]
UNREADABLE = {"id": 113, "geolocation": "Bulgaria, BG"}
CROWDED_CZECHIA = [
    *CZECHIA,
    offer(111, 0.12, 11, "192.0.2.110", "Czechia, CZ") | {"reliability2": 0.5},
    offer(112, 0.13, 6, "192.0.2.120", "Czechia, CZ"),
    UNREADABLE,
]
SHORT_OF_SET = (
    "no 3 offers in 'Czechia, CZ' sit in distinct clusters: "
    "3 of 4 listed pass the rule (1 unreliable_host), but at most 2 of them sit apart, and 7 more lie outside it; "
    "name more --location"
)


# why: three offers in Bulgaria the rule passes, 115 and 116 two cards of one host at addresses the plan's origins
# name and 117 at one they don't, so the plan's rule judges two offers, both in one cluster, and can't place 117
ONE_HOST_OF_ORIGINS = [
    offer(115, 0.30, 15, "192.31.196.15", "Bulgaria, BG"),
    offer(116, 0.31, 15, "192.31.196.16", "Bulgaria, BG"),
    offer(117, 0.32, 17, "192.0.2.117", "Bulgaria, BG"),
]
BULGARIAN_ORIGINS = {
    address: origin.Origin(asn=asn, prefix="192.31.196.0/24", country="BG", registry="ripencc", name=f"AS{asn}")
    for address, asn in (("192.31.196.15", 64501), ("192.31.196.16", 64502))
}
SHORT_OF_ORIGINS = (
    "no 3 offers in 'Bulgaria, BG' sit in distinct clusters: 3 of 3 listed pass the rule, 1 of them with no origin "
    "AS, but at most 1 of the other 2 sit apart; name more --location"
)


def seed_rule(
    passed: Sequence[offer_sets.Pick], origins: Mapping[str, origin.Origin | str] | None
) -> offer_sets.Admits | None:
    """The seed's rule over the offers `passed` for a two-stage ring with no spare: by host, or, given the plan's
    `origins`, the plan's ring in Bulgaria with no history of its pairs, which judges only the offers they name."""
    if origins is None:
        return offer_sets.seats_by_host(passed, 2, spare=False)
    area = {location: place for location in ["Bulgaria, BG"] if (place := places.place_of(location))}
    known = history.History(version=1, hosts={}, sites={}, pairs=[])
    return modelled_ring.Seating.of(passed, area, origins, area, choice.Bar(), known).admitting(2)


SERBIA = [
    offer(108, 0.20, 8, "192.0.2.80", "Serbia, RS"),
    offer(109, 0.21, 9, "192.0.2.90", "Serbia, RS"),
    offer(110, 0.22, 10, "192.0.2.100", "Serbia, RS"),
]


@pytest.mark.unit
@pytest.mark.assertion("PLACE-6")
@pytest.mark.parametrize(
    ("offers", "location", "origins", "max_usd", "expected"),
    [
        pytest.param(
            BULGARIA + CZECHIA,
            None,
            None,
            5.0,
            ("Bulgaria, BG", [101, 103, 104]),
            id="one-offer-a-cluster-in-the-metro-that-holds-the-set",
        ),
        pytest.param(
            BULGARIA + CZECHIA + SERBIA,
            None,
            None,
            5.0,
            ("Serbia, RS", [108, 109, 110]),
            id="cheapest-metro-that-holds-the-set",
        ),
        pytest.param(
            BULGARIA + CZECHIA + SERBIA,
            "Bulgaria, BG",
            None,
            5.0,
            ("Bulgaria, BG", [101, 103, 104]),
            id="the-metro-named",
        ),
        pytest.param(
            BULGARIA + CROWDED_CZECHIA, "Czechia, CZ", None, 5.0, SHORT_OF_SET, id="named-metro-short-of-the-set"
        ),
        pytest.param(
            ONE_HOST_OF_ORIGINS,
            "Bulgaria, BG",
            BULGARIAN_ORIGINS,
            5.0,
            SHORT_OF_ORIGINS,
            id="named-metro-short-of-the-set-on-a-plans-origins",
        ),
        pytest.param(BULGARIA + CZECHIA, None, None, 0.9, "cost about 1.01 USD", id="set-over-the-spend-ceiling"),
        pytest.param(
            BULGARIA + CZECHIA, None, None, 1.0, "cost about 1.01 USD", id="set-whose-setup-downloads-break-it"
        ),
    ],
)
def test_seed_picks_the_cheapest_set_in_one_metro_one_offer_a_cluster(offers, location, origins, max_usd, expected):
    """Three candidates for one ring come from one metro, the cheapest set with at most one offer a cluster, the offers
    that share a vast host, a machine or a public /24, so Bulgaria's set passes over 102, another host on 101's /24,
    and 114, another card of 103's host; a metro that cannot hold the set and a set whose 0.97 USD an hour plus each
    box's downloads, its image and the launcher's setup (3 x 0.001 x 13.974 GB, about 1.01 USD in all), breaks the
    ceiling rent nothing, at 1.00 too, which the image downloads alone would pass. The metro named short of the set is
    refused in one line that counts the offers listed there the rule passes, those each criterion passed over, how few
    of those passing sit apart and the records vast lists outside it, readable or not; on a plan's origins it also
    counts the offers the plan can't place, with no origin AS, and how few of the others sit apart. Two scouts in one
    cluster share a site's uplink or a host and leave the ring a candidate short; a set across metros places a ring
    across a continent, a set priced without its setup could bill past the ceiling, and a refusal that miscounts would
    point the operator at the wrong option."""
    rule = placement_rule(max_usd)
    admits = seed_rule(fleet.passed(offers, rule)[0], origins)
    where = [location] if location else ()

    if isinstance(expected, str):
        with pytest.raises(offer_sets.SeedRefusedError, match=re.escape(expected)):
            fleet.pick_offers(offers, rule, 3, max_usd=max_usd, ends=RING, locations=where, admits=admits)
        return
    picked = fleet.pick_offers(offers, rule, 3, max_usd=max_usd, ends=RING, locations=where, admits=admits)

    assert (picked.location, [pick.offer.offer_id for pick in picked.picks]) == expected


@pytest.mark.unit
@pytest.mark.assertion("PLACE-6")
def test_several_metros_named_make_one_set():
    """Czechia alone holds two offers, short of a ring; named with Serbia, the two metros count as one, and the
    cheapest three across them are 106, 107 and 108. Bulgaria, named by no one, offers nothing. A seed that took the
    names apart would refuse this set."""
    locations = ["Czechia, CZ", "Serbia, RS"]
    picked = fleet.pick_offers(
        BULGARIA + CZECHIA + SERBIA, placement_rule(5.0), 3, max_usd=5.0, ends=RING, locations=locations
    )

    assert (picked.location, [pick.offer.offer_id for pick in picked.picks]) == (
        "Czechia, CZ + Serbia, RS",
        [106, 107, 108],
    )


@st.composite
def crossing_offers(draw: st.DrawFn) -> list[offer_sets.Pick]:
    """Up to eight offers in one metro on a few vast hosts and /24s, so their hosts and /24s repeat."""
    rule = placement_rule(5.0)
    picks: list[offer_sets.Pick] = []
    for number in range(draw(st.integers(min_value=1, max_value=8))):
        host = draw(st.integers(min_value=1, max_value=4))
        record = offer(
            number + 1,
            draw(st.sampled_from([0.1, 0.2, 0.3, 0.4])),
            host,
            draw(st.sampled_from(ADDRESSES)),
            "Testland, XX",
        )
        parsed = parse_offer(record)
        assert parsed is not None
        assert refusal(parsed, rule) is None
        picks.append(offer_sets.Pick(offer=parsed, listed_ip=str(record["public_ipaddr"])))
    return picks


@pytest.mark.model
@pytest.mark.assertion("PLACE-6")
@given(
    picks=crossing_offers(),
    count=st.integers(min_value=1, max_value=4),
    kinds=st.lists(st.sampled_from("ab"), min_size=8, max_size=8),
    ruled=st.booleans(),
)
def test_the_cheapest_set_matches_an_enumeration_of_every_set(picks, count, kinds, ruled):
    """Over offers whose hosts and /24s repeat, the set the search returns costs exactly what the cheapest of every
    `count`-offer set holding at most one offer a cluster costs, the offers that share a host, machine or /24 joined
    transitively over them (`clusters_of`), enumerated whole, with no rule and under a rule that reads each offer's
    kind alone, here that the set holds both kinds, and exists exactly when one of them does. A search that left out
    an offer because a cheaper one shares its host or /24, where the cheaper one is of another kind, missed the
    cheapest set the rule admits, and one that held two offers joined through a third broke the rule."""
    kind_of = dict(zip((pick.offer.offer_id for pick in picks), kinds, strict=False))

    def both_kinds(
        chosen: Sequence[offer_sets.Pick], left: Sequence[offer_sets.Pick], need: int, _: offer_sets.Clusters
    ) -> bool:
        return bool(need) or {kind_of[pick.offer.offer_id] for pick in chosen} == {"a", "b"}

    admits = offer_sets.Admits(both_kinds, lambda pick: kind_of[pick.offer.offer_id]) if ruled else None
    cluster = clusters_of(picks)
    distinct = [
        [picks[at] for at in group]
        for group in itertools.combinations(range(len(picks)), count)
        if len({cluster[at] for at in group}) == count
        and (admits is None or both_kinds([picks[at] for at in group], (), 0, {}))
    ]
    cheapest = min((offer_sets.spend_usd(group, placement_rule(10.0)) for group in distinct), default=None)

    found = offer_sets.cheapest_set(picks, count, placement_rule(10.0), admits=admits)

    assert (offer_sets.spend_usd(found, placement_rule(10.0)) if found else None) == (
        pytest.approx(cheapest) if distinct else None
    )


def placed(offer_id: int, host: int, machine: int) -> offer_sets.Pick:
    """An offer at 0.1 USD an hour on vast host `host` and vast machine `machine`, listed at a private address, so no
    /24 joins it to another."""
    parsed = parse_offer(offer(offer_id, 0.1, host, "10.0.0.1", "Testland, XX") | {"machine_id": machine})
    assert parsed is not None
    return offer_sets.Pick(offer=parsed, listed_ip="10.0.0.1")


# why: six groups of twenty equal offers, each group on one vast host, so one cluster in the search's map
# (`offer_sets.clusters_of`), and a set holds one offer of each group
GROUPS = [placed(1000 * group + n, group, 100 * group + n) for group in range(1, 7) for n in range(20)]


# why: a rule no complete set meets, each offer a kind of its own so none stands for another, which leaves the search
# every partial set of GROUPS to open
NONE_ADMITTED = offer_sets.Admits(lambda chosen, left, need, clusters: bool(need), lambda pick: pick.offer.offer_id)


@pytest.mark.unit
@pytest.mark.assertion("PLACE-6")
@pytest.mark.parametrize(
    ("count", "admits", "expected"),
    [
        pytest.param(6, None, [1000, 2000, 3000, 4000, 5000, 6000], id="six-groups-hold-six"),
        pytest.param(7, None, None, id="six-groups-cannot-hold-seven"),
        pytest.param(3, NONE_ADMITTED, "passed 10 partial sets", id="a-rule-no-set-meets-past-the-bound"),
    ],
)
def test_the_offer_search_settles_within_its_bound_or_is_refused_by_name(count, admits, expected):
    """Within a bound of 10 partial sets, six groups of twenty offers, each one vast host's, give the lowest offer
    id of each group when asked for six, and no set when asked for seven, since six hosts cannot hold seven offers;
    a search that first tried every one-per-group choice opened about 60 million partial sets. Under a rule no set of
    three meets, the search passes its bound and is refused by name. A search without a bound stalls the seed on a
    metro that cannot hold the set, and one that answered at its bound with the best set so far could rent a set the
    rule never admitted."""
    if isinstance(expected, str):
        with pytest.raises(offer_sets.SeedRefusedError, match=expected):
            offer_sets.cheapest_set(GROUPS, count, placement_rule(10.0), admits=admits, budget=10)
        return
    found = offer_sets.cheapest_set(GROUPS, count, placement_rule(10.0), admits=admits, budget=10)

    assert ([pick.offer.offer_id for pick in found] if found else None) == expected


def clusters_of(picks: Sequence[offer_sets.Pick]) -> list[int]:
    """Each offer's cluster by position: the offers that share a key (`keys_of`), joined transitively over `picks`,
    written out independently of the search."""
    cluster = list(range(len(picks)))
    for a, b in itertools.combinations(range(len(picks)), 2):
        if keys_of(picks[a]) & keys_of(picks[b]):
            joined, into = cluster[b], cluster[a]
            cluster = [into if held == joined else held for held in cluster]
    return cluster


def keys_of(pick: offer_sets.Pick) -> set[str]:
    """What an offer shares with another in one cluster, its vast host, its machine and its public /24, written out
    independently of the search; every address here is public."""
    return {
        f"host {pick.offer.host_id}",
        f"machine {pick.offer.machine_id}",
        f"{pick.listed_ip.rsplit('.', 1)[0]}.0/24",
    }


# why: the option that lets the seed's rule pass a download of up to 0.06 USD a GB, a Maryland host's 0.053 included
NAMED_CAP = ("--max-download-usd-per-gb", "0.06")


@pytest.mark.model
@pytest.mark.assertion("PLACE-6")
@pytest.mark.parametrize(
    ("ends_s", "cap", "rented", "refused", "kept"),
    [
        (3600.0 + fleet.GUARD_GRACE_S / 2, NAMED_CAP, [2, 3, 4], {"host_rental_ends_before_the_deadline": 1}, 0.06),
        (30 * 86400.0, (), [2, 3, 4], {"download_too_dear": 1}, MAX_USD_PER_DOWNLOAD_GB),
        (30 * 86400.0, NAMED_CAP, [2, 3, 1], {}, 0.06),
    ],
    ids=["host-rental-ends-in-the-guard-grace", "download-dearer-than-the-default-cap", "download-within-a-named-cap"],
)
def test_seed_passes_over_an_offer_its_rule_refuses(fake_net, tmp_path, ends_s, cap, rented, refused, kept):
    """Offer 1 downloads at 0.053 USD a GB, a Maryland host's price, and offer 4 costs 1.50 USD an hour against the
    others' 0.10, so over the 1.18 guarded hours offer 1 with its 20.69 GB of downloads (13.97 of image and setup,
    6.72 of verify frames) costs about 1.22 USD and offer 4 about 1.80. Under a cap of 0.06 USD a GB the seed rents 2,
    3 and 1; it passes offer 1 over for its end date when its host's rental of the machine ends after a one-hour seed's
    deadline but halfway through its boxes' guard grace, and for its download price with no cap named. Its record keeps
    the cap it judged by. A seed whose rule left out its deadline or the grace rents a box the host stops before the
    work ends or before its guard can destroy it; one that ignored the option would rent no host whose transfer price
    the operator accepted, one that dropped the default would rent such a host unasked, and one whose record kept no
    cap would leave no sign of why it rented a host the default refuses."""
    net = fake_net(["b1", "b2", "b3", "b4"])
    vast, run_dir = tmp_path / "vast", tmp_path / "placement"
    provider(net.candidates, vast, 4)
    one, two, three, four = json.loads((vast / "offers.json").read_text())
    first = one | {"end_date": time.time() + ends_s, "inet_down_cost": 0.053}
    (vast / "offers.json").write_text(json.dumps([first, two, three, four | {"dph_total": 1.5}]))

    seeded = command.seed_step(seed_args(run_dir, 3, "--max-usd", "3.0", *cap), pause_s=0.0)
    record = records.read(run_dir, records.SEED, seed_records.Seed)

    assert (seeded, [c.offer_id for c in record.candidates], record.refused) == (0, rented, refused)
    assert record.max_usd_per_download_gb == kept


@pytest.mark.model
@pytest.mark.assertion("PLACE-6")
def test_seed_records_the_deadline_its_offer_rule_admitted_against(fake_net, tmp_path):
    """The provider's search takes half a second, and offer 1's host's rental of the machine ends a quarter second
    after the seed's hour from its start and its boxes' guard grace after that. The seed rents offer 1, and the
    deadline it records is that hour, at least the grace before the host's end, when the box's guard ends it. A seed
    whose rule took its deadline before the search and whose record took another after it rented that host for a run
    whose recorded deadline the host's rental ends before, so the host stops the box while the run still counts on
    it; one whose rule ignored the grace rents a host that stops the box before its guard can destroy it."""
    net = fake_net(["b1", "b2", "b3", "b4"])
    vast, run_dir = tmp_path / "vast", tmp_path / "placement"
    provider(net.candidates, vast, 4)
    (vast / "search-delay-s").write_text("0.5")
    offers = json.loads((vast / "offers.json").read_text())
    started = time.time()
    ends = started + 3600.25 + fleet.GUARD_GRACE_S
    (vast / "offers.json").write_text(json.dumps([offers[0] | {"end_date": ends}, *offers[1:]]))

    seeded = command.seed_step(seed_args(run_dir, 3), pause_s=0.0)
    record = records.read(run_dir, records.SEED, seed_records.Seed)
    recorded = datetime.fromisoformat(record.deadline_utc).timestamp()

    assert (seeded, [c.offer_id for c in record.candidates]) == (0, [1, 2, 3])
    assert started + 3599.0 <= recorded <= ends - fleet.GUARD_GRACE_S


# why: the line a seed of five says over four offers apart, and its refusal over two, a ring of two and its spare
# needing three
FEWER_APART = "4 of 5 candidates sit apart in Testland, XX; renting 4"
UNDER_THE_RING = (
    "no 3 offers in any one metro sit in distinct clusters: 2 of 2 listed pass the rule; name more --location"
)


@pytest.mark.model
@pytest.mark.assertion("PLACE-6")
@pytest.mark.parametrize(
    ("listed_offers", "expected"),
    [
        pytest.param(4, ([1, 2, 3, 4], FEWER_APART), id="fewer-apart-than-the-count"),
        pytest.param(2, UNDER_THE_RING, id="fewer-apart-than-the-ring-and-its-spare"),
    ],
)
def test_a_seed_rents_the_offers_that_sit_apart_down_to_the_ring_and_its_spare(
    fake_net, tmp_path, capsys, listed_offers, expected
):
    """A seed of five candidates for a two-stage ring and its spare, over four offers on distinct hosts and /24s,
    rents the four and says it rents four of the five; over two, under the three the ring and its spare need, it rents
    nothing, refused naming the three, with no lower --count advised, since a lower count leaves the need at three. A
    seed that refused short of its count would refuse a market that seats the ring, as one that held six hosts apart
    for a ring of three refused at a count of seven; one that rented it silently would hide why the pool is short; and
    one that rented under the ring and its spare would bill boxes no ring can be chosen from."""
    net = fake_net(["b1", "b2", "b3", "b4"])
    vast, run_dir = tmp_path / "vast", tmp_path / "placement"
    provider(net.candidates, vast, listed_offers)
    if isinstance(expected, str):
        with pytest.raises(offer_sets.SeedRefusedError, match=re.escape(expected)):
            command.seed_step(seed_args(run_dir, 5), pause_s=0.0)
        assert (listed(vast), (run_dir / records.SEED).exists()) == ([5555], False)
        return
    seeded = command.seed_step(seed_args(run_dir, 5), pause_s=0.0)
    record = records.read(run_dir, records.SEED, seed_records.Seed)

    assert (seeded, [c.offer_id for c in record.candidates]) == (0, expected[0])
    assert expected[1] in capsys.readouterr().out


# why: the PLACE-42 seeds' offers in Czechia, each on a host, an address and a network of its own that the 01:07
# origins name: 1 to 3 at 0.10 USD an hour and 4 at 0.50; and once vast has rented 1 and 2 and someone else 4, the
# listing vast gives at the next read, which still holds 3 beside two cards at 0.30 on host 5's machine, 5 and 6
IN_CZECHIA = "Czechia, CZ"
FIRST_READ = [
    offer(1, 0.1, 1, "192.52.193.1", IN_CZECHIA),
    offer(2, 0.1, 2, "192.175.48.1", IN_CZECHIA),
    offer(3, 0.1, 3, "192.88.99.13", IN_CZECHIA),
    offer(4, 0.5, 4, "192.31.196.1", IN_CZECHIA),
]
READ_AGAIN = [
    FIRST_READ[2],
    offer(5, 0.3, 5, "192.88.99.15", IN_CZECHIA),
    offer(6, 0.3, 5, "192.88.99.15", IN_CZECHIA),
]
# why: once vast refuses offer 1, a listing at the refusal that adds 7, a card of offer 2's host on offer 3's /24,
# joining two of the picks left into one cluster, and 10 at 0.30 USD an hour on a host of its own; and one that adds
# two offers at addresses the 01:07 origins don't name, 8 on offer 2's host at offer 4's /24 and 9 at 0.10 USD an hour
# on a host and network of its own; and one that adds 9 alone; and one that lists offer 2 at a new address, on the
# public /24 of 11, at 0.30 USD an hour on a host of its own; one that lists 2 there under the rule's 0.90 reliability;
# one that lists 2 at an address the 01:07 origins don't name and 11 on the /24 2 leaves, which they name; and one that
# lists 2 and 3 at 0.20 USD an hour
JOINED = [*FIRST_READ[1:], offer(7, 0.3, 2, "192.88.99.77", IN_CZECHIA), offer(10, 0.3, 10, "192.0.2.100", IN_CZECHIA)]
UNPLACED = [*FIRST_READ[1:], offer(8, 0.3, 2, "192.31.196.88", IN_CZECHIA), offer(9, 0.1, 9, "192.0.2.99", IN_CZECHIA)]
UNPLACED_ALONE = [*FIRST_READ[1:], UNPLACED[-1]]
MOVED = [offer(2, 0.1, 2, "11.9.9.12", IN_CZECHIA), *FIRST_READ[2:], offer(11, 0.3, 11, "11.9.9.111", IN_CZECHIA)]
LAPSED = [MOVED[0] | {"reliability2": 0.5}, *MOVED[1:]]
UNNAMED = [MOVED[0] | {"dph_total": 0.2}, *FIRST_READ[2:], offer(11, 0.3, 11, "192.175.48.2", IN_CZECHIA)]
ONE_ORIGIN = [
    offer(2, 0.1, 2, "192.52.193.77", IN_CZECHIA),
    FIRST_READ[2],
    offer(11, 0.3, 11, "192.52.193.2", IN_CZECHIA),
]
# why: with one offer sampled per read, the first read after the refusal shows card 13 instead of 2 on machine 1002
SAMPLED = [FIRST_READ[1] | {"id": 13, "inet_down_cost": 0.06}, *FIRST_READ[2:], FIRST_READ[1]]
TWO_REFUSALS = [*LAPSED, offer(12, 0.6, 12, "11.1.1.12", IN_CZECHIA), offer(13, 0.7, 13, "11.8.8.13", IN_CZECHIA)]
# why: a passing card on host 1 at box 2's /24 joins the two boxes already made. In the sampled read, missing
# card 4 connects offer 2 by /24 to 12 by machine, even after its own place opens.
JOINED_BOXES = [FIRST_READ[3], offer(7, 0.3, 1, "192.175.48.7", IN_CZECHIA), MOVED[-1]]
SAMPLED_BRIDGE = [
    FIRST_READ[1] | {"public_ipaddr": "192.31.196.2"},
    FIRST_READ[2],
    MOVED[-1],
    offer(12, 0.3, 4, "11.8.8.12", IN_CZECHIA),
]
SIBLING_BELOW_FLOOR = [LAPSED[0] | {"id": 22}, *FIRST_READ[2:]]
# why: once vast refuses offer 1, a read that lists 22, another card of offer 4's machine at 0.15 USD an hour, in place
# of 4, whose row the first read listed
SIBLING_OF_4 = [*FIRST_READ[1:3], offer(22, 0.15, 4, "192.31.196.1", IN_CZECHIA)]
# why: once vast refuses offer 1, a read that lists offer 2 with a 900 Mbit/s uplink beside 23, another card of its
# machine, at 300, and 10 at 0.30 USD an hour on a host of its own; once it refuses 3, a read of 2 and 4 alone
UPLINK_THEN = [
    FIRST_READ[1] | {"inet_up": 900.0},
    *FIRST_READ[2:],
    offer(23, 0.3, 2, "192.175.48.1", IN_CZECHIA) | {"inet_up": 300.0},
    offer(10, 0.3, 10, "192.0.2.100", IN_CZECHIA),
]
UPLINK_LATER = [FIRST_READ[1] | {"inet_up": 900.0}, FIRST_READ[3]]
# why: once vast makes c1's box on offer 1 and refuses offer 2, a read that lists 3 and 4 beside 20, an offer on
# offer 1's host and address that lists c1's own card, 1, under another id
CARD_RELISTED = [*FIRST_READ[2:], offer(20, 0.3, 1, "192.52.193.1", IN_CZECHIA) | {"gpu_ids": [1]}]
ROSE = [offer(2, 0.2, 2, "192.175.48.1", IN_CZECHIA), offer(3, 0.2, 3, "192.88.99.13", IN_CZECHIA), FIRST_READ[3]]
ORIGINS = Path(__file__).parent / "listings" / "origins-0107.json"
# why: the fake box a create of each offer makes at the address the offer lists, by offer id, when vast refuses offer
# 1, and when it refuses offer 3
BOXES_PAST_1, BOXES_PAST_3 = {2: "b2", 3: "b3", 4: "b4"}, {1: "b1", 2: "b2", 5: "b3"}
# why: why a later seed under 0.80 USD rents nothing once it passes over offer 1, once it passes over offer 3, over
# JOINED and the three listings after MOVED, and over JOINED with no spare, whose third box is priced only to choose
PAST_1 = ("0.8", r"cost about 0\.89 USD.* over the 0\.80 USD ceiling")
PAST_3 = ("0.8", r"no 3 offers in .+ sit in distinct clusters: 2 of 3 listed pass the rule \(1 skipped_offer\)")
JOINED_LATER = ("0.8", r"cheapest 3 offers in .+ cost about 1\.13 USD.* over the 0\.80 USD ceiling")
NO_SPARE_LATER = ("0.8", r"cheapest 3 offers in .+ cost about 1\.11 USD.* over the 0\.80 USD ceiling")
LAPSED_LATER = ("0.8", r"no 3 offers in any one metro sit in distinct clusters: 2 of 3 listed pass the rule")
ONE_MACHINE_LATER = ("0.8", r"no 2 offers in any one metro sit in distinct clusters: 1 of 1 listed passes the rule")
ONE_ORIGIN_LATER = ("0.4", r"cheapest 2 offers in .+ cost about 0\.51 USD.* over the 0\.40 USD ceiling")
ON_22_LATER = ("0.4", r"cheapest 3 offers in .+ cost about 0\.48 USD.* over the 0\.40 USD ceiling")
TWO_LEFT_LATER = ("0.8", r"no 3 offers in any one metro sit in distinct clusters: 2 of 2 listed pass the rule")
TWO_REFUSALS_LATER = (
    "0.8",
    r"no 3 offers in any one metro sit in distinct clusters: 2 of 6 listed pass the rule \(2 skipped_offer",
)
# why: each ordinary read lists every offer at once; only the sibling-card row samples one offer at a time
ALL_OFFERS = 60
UNNAMED_ARGS = ("--max-usd", "1.5", "--count", "4", "--location", IN_CZECHIA, "--origins", str(ORIGINS))
# why: what a seed that moves c3 to offer 5 rents and records: c1 and c2 on offers 1 and 2, the set's 0.654 USD, and
# host 5's site with its other card free
ON_5 = ([(1, "answering"), (2, "answering"), (5, "answering")], 0.654, {"5@192.88.99": seed_records.Site(cards=[6])})
JOINED_PICKS = [(10, "answering"), (2, "answering"), (3, "not_created"), (4, "answering")]
EMPTY_THREE = [(1, "not_created"), (2, "not_created"), (3, "not_created")]
EMPTY_AFTER_11 = [(11, "not_created"), *EMPTY_THREE[1:], (4, "not_created")]
FOUR_PLACES = ("--max-usd", "1.5", "--count", "4")
C1, C2, C3, C4 = (rf".*\bc{n} has no box\b.*" for n in range(1, 5))
C3_IN_CLUSTER = rf"(?=.*its cluster is already taken){C3}"


def refused_listing(
    vast: Path,
    candidates: Mapping[str, seed_records.Candidate],
    first: Sequence[dict[str, object]],
    then: Sequence[dict[str, object]],
    boxes: Mapping[int, str],
    sample: int,
    *later: object,
) -> None:
    """List `first`, then `then` after the first create and each of `later` after successive creates, sampling up to
    `sample` per read and renting only `boxes`."""
    (vast / "sample").write_text(str(sample))
    (vast / "instances.json").write_text(json.dumps([OTHER]))
    (vast / "offers.json").write_text(json.dumps(first))
    (vast / "offers-next.json").write_text(json.dumps([then, *later]))
    address = {row["id"]: row["public_ipaddr"] for row in [*first, *then]}
    made = {str(n): instance(candidates[b], n) | {"public_ipaddr": address[n]} for n, b in boxes.items()}
    (vast / "created.json").write_text(json.dumps(made))


@pytest.mark.model
@pytest.mark.assertion("PLACE-42")
@pytest.mark.parametrize(
    ("market", "more", "reads", "expected"),
    [
        pytest.param(
            (FIRST_READ, BOXES_PAST_1),
            ("--max-usd", "1.0"),
            (ALL_OFFERS, 2),
            (0, [(4, "answering"), (2, "answering"), (3, "answering")], 0.890, {}, PAST_1),
            id="the-next-offer-takes-its-place",
        ),
        pytest.param(
            (FIRST_READ, BOXES_PAST_1),
            ("--max-usd", "0.8"),
            (ALL_OFFERS, 2),
            (1, EMPTY_THREE, 0.417, {}, PAST_1, C1, C2, C3),
            id="none-within-the-ceiling",
        ),
        pytest.param(
            (READ_AGAIN, BOXES_PAST_3),
            ("--max-usd", "1.0"),
            (ALL_OFFERS, 2),
            (0, *ON_5, PAST_3),
            id="the-next-offer-is-the-listings-at-the-refusal",
        ),
        pytest.param(
            (READ_AGAIN, BOXES_PAST_3),
            ("--max-usd", "1.0", "--location", IN_CZECHIA, "--origins", str(ORIGINS)),
            (ALL_OFFERS, 2),
            (0, *ON_5, PAST_3),
            id="the-next-offer-is-the-listings-at-the-refusal-on-a-plans-origins",
        ),
        pytest.param(
            (JOINED, BOXES_PAST_1 | {10: "b1"}),
            ("--max-usd", "1.5", "--count", "4"),
            (ALL_OFFERS, 2),
            (0, JOINED_PICKS, 1.266, {}, JOINED_LATER, C3_IN_CLUSTER),
            id="a-listing-that-joins-two-picks-still-seats-the-ring-and-spare",
        ),
        pytest.param(
            (UNPLACED, BOXES_PAST_1 | {9: "b1"}),
            ("--max-usd", "1.0", "--location", IN_CZECHIA, "--origins", str(ORIGINS)),
            (ALL_OFFERS, 2),
            (0, [(4, "answering"), (2, "answering"), (3, "answering")], 0.890, {}, PAST_1),
            id="offers-the-plan-cant-place-neither-join-picks-nor-take-a-place",
        ),
        pytest.param(
            (UNPLACED_ALONE, BOXES_PAST_1 | {9: "b1"}),
            ("--max-usd", "1.5", "--count", "4", "--location", IN_CZECHIA, "--origins", str(ORIGINS)),
            (ALL_OFFERS, 2),
            (0, [(1, "not_created"), (2, "answering"), (3, "answering"), (4, "answering")], 1.029, {}, PAST_1, C1),
            id="an-offer-the-plan-cant-place-takes-no-place-the-picks-left-seat",
        ),
        pytest.param(
            (JOINED, BOXES_PAST_1 | {10: "b1"}),
            ("--max-usd", "1.5", "--count", "4", "--no-spare"),
            (ALL_OFFERS, 2),
            (0, JOINED_PICKS, 1.266, {}, NO_SPARE_LATER, C3_IN_CLUSTER),
            id="picks-left-the-listing-joins-rent-one-box-a-cluster",
        ),
        pytest.param(
            (MOVED, BOXES_PAST_1 | {11: "b1"}),
            ("--max-usd", "1.0"),
            (ALL_OFFERS, 2),
            (0, [(4, "answering"), (2, "answering"), (3, "answering")], 0.890, {}, PAST_1),
            id="a-pick-left-judged-at-the-address-the-listing-moves-it-to",
        ),
        pytest.param(
            (LAPSED, BOXES_PAST_1 | {11: "b1"}),
            ("--max-usd", "1.5"),
            (ALL_OFFERS, 2),
            (0, [(11, "answering"), (4, "answering"), (3, "answering")], 1.127, {}, JOINED_LATER),
            id="a-pick-left-the-listing-no-longer-passes-moves-to-the-next-offer",
        ),
        pytest.param(
            (UNNAMED, BOXES_PAST_1 | {11: "b1"}),
            UNNAMED_ARGS,
            (ALL_OFFERS, 2),
            (
                0,
                [(11, "answering"), (2, "not_created"), (3, "answering"), (4, "answering")],
                1.266,
                {},
                JOINED_LATER,
                C2,
            ),
            id="a-pick-left-the-plan-cant-place-at-its-new-address-has-no-box",
        ),
        pytest.param(
            (ROSE, BOXES_PAST_1),
            ("--max-usd", "1.5"),
            (ALL_OFFERS, 2),
            (0, [(4, "answering"), (2, "answering"), (3, "answering")], 1.127, {}, JOINED_LATER),
            id="picks-left-are-priced-as-the-listing-prices-them",
        ),
        pytest.param(
            (ROSE, BOXES_PAST_1),
            ("--max-usd", "1.1", "--count", "4"),
            (ALL_OFFERS, 2),
            (1, [*EMPTY_THREE, (4, "not_created")], 1.266, {}, JOINED_LATER, C1, C2, C3, C4),
            id="picks-left-the-listing-prices-past-the-ceiling-stop-the-seed",
        ),
        pytest.param(
            ([LAPSED[0], FIRST_READ[2], LAPSED[-1]], {3: "b3", 11: "b1"}),
            (),
            (ALL_OFFERS, 2),
            (1, EMPTY_THREE, 0.417, {}, LAPSED_LATER, C1, C2, C3),
            id="a-lapsed-pick-leaves-no-spare",
        ),
        pytest.param(
            ([FIRST_READ[1]], {2: "b2"}),
            ("--no-spare",),
            (ALL_OFFERS, 2),
            (1, EMPTY_THREE, 0.417, {}, ONE_MACHINE_LATER, C1, C2, C3),
            id="one-machine-left-cannot-seat-two-stages",
        ),
        pytest.param(
            (ONE_ORIGIN, {3: "b3", 11: "b1"}),
            ("--no-spare", "--location", IN_CZECHIA, "--origins", str(ORIGINS)),
            (ALL_OFFERS, 2),
            (0, [(11, "answering"), (2, "not_created"), (3, "answering")], 0.654, {}, ONE_ORIGIN_LATER, C2),
            id="an-address-outside-the-origins-leaves-its-network-free",
        ),
        pytest.param(
            (SAMPLED, BOXES_PAST_1),
            (),
            (1, 2),
            (0, [(4, "answering"), (2, "answering"), (3, "answering")], 0.890, {}, PAST_1),
            id="a-sample-of-a-sibling-card-keeps-the-picked-offer",
        ),
        pytest.param(
            (TWO_REFUSALS, {3: "b3", 11: "b1", 13: "b2"}),
            ("--max-usd", "2.5"),
            (ALL_OFFERS, 4),
            (0, [(11, "answering"), (13, "answering"), (3, "answering")], 1.364, {}, TWO_REFUSALS_LATER),
            id="a-moved-pick-can-create-after-two-refusals",
        ),
        pytest.param(
            (JOINED_BOXES, {1: "b1", 2: "b2", 11: "b3", 4: "b4"}),
            FOUR_PLACES,
            (ALL_OFFERS, 2),
            (
                0,
                [(1, "answering"), (2, "answering"), (11, "answering"), (4, "answering")],
                1.266,
                {},
                ("0.8", r"cheapest 3 offers in .+ cost about 1\.36 USD"),
            ),
            id="two-boxes-the-read-joins-still-seat-the-ring-with-the-refill",
        ),
        pytest.param(
            (LAPSED, BOXES_PAST_1, SIBLING_BELOW_FLOOR),
            FOUR_PLACES,
            (ALL_OFFERS, 3),
            (1, EMPTY_AFTER_11, 1.266, {}, LAPSED_LATER, C1, C2, C3, C4),
            id="a-sample-on-a-refused-picks-machine-cannot-bring-it-back",
        ),
        pytest.param(
            (SAMPLED_BRIDGE, {2: "b2", 3: "b3", 12: "b1"}, {}),
            FOUR_PLACES,
            (ALL_OFFERS, 3),
            (1, EMPTY_AFTER_11, 1.266, {}, ("0.8", "offer search answered with a JSON dict"), C1, C2, C3, C4),
            id="a-failed-read-keeps-the-cluster-a-sampled-card-joined",
        ),
        pytest.param(
            (SIBLING_OF_4, {2: "b2", 3: "b3", 22: "b1"}),
            ("--max-usd", "1.0"),
            (ALL_OFFERS, 2),
            (0, [(22, "answering"), (2, "answering"), (3, "answering")], 0.476, {}, ON_22_LATER),
            id="a-card-only-an-earlier-read-listed-is-no-free-card",
        ),
        pytest.param(
            (UPLINK_THEN, {10: "b1", 2: "b2", 4: "b3"}, UPLINK_LATER),
            ("--max-usd", "1.5"),
            (ALL_OFFERS, 3),
            (
                0,
                [(10, "answering"), (2, "answering"), (4, "answering")],
                1.127,
                {"2@192.175.48": seed_records.Site(uplink_mbit_s=300.0)},
                TWO_LEFT_LATER,
            ),
            id="a-sites-lowest-uplink-outlasts-the-read-that-listed-it",
        ),
        pytest.param(
            (CARD_RELISTED, {1: "b1", 4: "b2", 3: "b3"}),
            ("--max-usd", "1.0"),
            (ALL_OFFERS, 2),
            (0, [(1, "answering"), (4, "answering"), (3, "answering")], 0.890, {}, JOINED_LATER),
            id="a-card-a-read-lists-under-another-offer-stays-rented",
        ),
    ],
)
def test_a_seed_whose_offer_vast_no_longer_has_rents_the_next_offer_in_its_place(
    fake_net, tmp_path, capsys, market, more, reads, expected
):
    """vast's search lists offers 1 to 3 at 0.10 USD an hour and 4 at 0.50 in Czechia, each on a host and a network of
    its own, and refuses a create on an offer it no longer has (HTTP 400, no_such_ask). Over the 1.18 guarded hours
    with 20.69 GB of downloads at 0.001 USD a GB, an offer at 0.10 costs about 0.139 USD, one at 0.30 about 0.376 and
    one at 0.50 about 0.612. When vast refuses offer 1, under a 1.00 USD ceiling a seed of three rents c1 on offer 4
    beside 2 and 3, exit 0, and records the 0.890 USD of the set it rented; under 0.80, which offer 4 would break, c1
    has no box and the seed rents nothing more, since offers 2 and 3 alone seat no ring with its spare, exit 1, its
    estimate the 0.417 of offers 1 to 3. When vast makes c1's and c2's boxes on offers 1 and 2 and refuses offer 3, and
    its listing at the refusal no longer holds 1 and 2, as vast stops listing an offer once it's rented, nor 4, but
    lists two cards at 0.30 on host 5's machine, c3 moves to offer 5, exit 0, at 0.654 USD, and the record lists host
    5's site with its other card free, on a plan's origins (`--origins`) as without. When a seed of four under 1.50
    USD, offers 1 to 4 at 1.029, is refused offer 1 and the listing then adds a card of offer 2's host on offer 3's
    /24, picks 2 and 3 share one cluster. The seed keeps 2, moves c1 to 10, leaves c3 without a box and rents 4.
    Those three seat the ring and its spare, exit 0, at 1.266 USD. On a plan's origins, an offer the origins don't name
    on offer 2's host and offer 4's /24 joins nothing, and a cheaper one on its own takes no place, so c1 moves to
    offer 4, exit 0; when that cheaper one alone joins the listing at a seed of four's refusal, offers 2 to 4 already
    seat the ring and its spare, so it takes no place: c1 has no box and the seed rents 2 to 4, exit 0, its estimate
    the 1.029 of offers 1 to 4. With no spare, the joining listing leaves the same places open. The first, c1, takes
    offer 10, and the seed rents 2 and 4 beside it, exit 0, at 1.266 USD. When the listing at the refusal moves offer 2
    onto the /24 of 11, at 0.30, c1 passes over 11 and moves to offer 4, exit 0, at 0.890 USD; when it lists 2 there
    under the rule's reliability floor, c1 moves to 11 and c2 to offer 4, exit 0, at 1.127; and when, on a plan's
    origins, it lists 2 at an address they don't name and 11 on the /24 2 left, a seed of four moves c1 to 11 and gives
    c2 no box, exit 0, at 1.266. When it lists 2 and 3 at 0.20 USD an hour, about 0.257 each, c1 moves to offer 4 and
    the seed records the 1.127 of the set at those prices, exit 0, and a seed of four under 1.10, which 2 to 4 then
    break, creates nothing more, exit 1, with both new prices in its 1.266 USD estimate. Without offer 4, the listing
    that no longer passes 2 has just 3 and 11. They seat no spare, so the seed rents neither. A listing of machine 2
    alone seats no two-stage ring even without a spare, so it too stops after the first refusal. When the plan has no
    origin for 2's new address but names 11 on its /24, that network is free: c1 moves to 11 beside 3. When the read
    samples 13, a dearer download on 2's machine, and misses 2 itself, c2 keeps its offer and rents beside 4 and 3,
    over two full searches. When c1 moves to 11 and c2 moves to 4 before its first create, refusals of 4 and 12 leave
    c2 its third create for 13, over four full searches. A read that joins the two boxes already made still leaves
    c3 a refill beside c4. A second refusal and a third read cannot bring back an offer the second read refused,
    nor, when the third read fails, separate two offers the second read joined through a sampled card. When the read
    at the refusal lists 22, another card of offer 4's machine at 0.15, in place of 4, c1 moves to 22, exit 0, at
    0.476 USD, and the record lists no free card on 22's site, since only the first read listed 4; a later seed's 2,
    3 and 22 cost 0.48, over 0.40. When the read at offer 1's refusal lists offer 2 at a 900 Mbit/s uplink beside 23,
    another card of its machine, at 300, and the read at offer 3's refusal no longer lists 23, c1 moves to 10 and c3
    to 4, exit 0, at 1.127 USD, and offer 2's site keeps 300, the lowest uplink any read listed there, with no card
    free; a later seed finds 2 and 4 alone. When vast makes c1's box on offer 1, refuses offer 2 and the read at the
    refusal lists c1's own card under offer 20, c2 moves to 4, exit 0, at 0.890 USD, and the card stays rented, not
    free on c1's site. A later seed passes over the offer vast refused: past offer 1, offers 2 to
    4 at 0.890 break its ceiling; past offer 3, offers 5 and 6 share one site; and over the joining listing and the
    three after the moved one, the cheapest three of distinct clusters cost 1.13, or 1.11 with no spare, whose third
    box is priced only to choose. Without 4, two of the three listed pass; with only machine 2, one passes. With two
    named origins the later seed's two boxes cost 0.51, over its 0.40 USD ceiling. After the sibling-card read the
    later seed sees 2 again. After the two further refusals it skips 4 and 12 and only two of six offers pass under
    0.80.
    A seed that ended c1 at the refusal came up a box short beside an offer its rule passes; one that sent c1's next
    create to offer 1 again spent its creates there; one that took offer 4 whatever its price rented past the
    ceiling; one that kept the estimate of the set it first picked would put a GCP box's deletion past the cap; one
    that went on renting 2 and 3 paid for boxes no ring could use; one that forgot the refused offer sent the later
    seed to it again; one that moved c3 by its own read sent it to offer 4, which vast no longer listed; one whose
    rule at the refusal knew that read's offers alone crashed on c1's and c2's boxes, or by the plan's origins
    passed over them and stopped a set that seats; one whose record kept its own read's sites left host 5's free
    card out of the ring's places; one that judged the picks left by the first read's clusters, or a pick left at
    the address its first read gave, rented two boxes of one cluster, as did one that created every pick left once
    they seat the ring; one that gave a pick left in a box's cluster no other offer came up a box short; one that
    created a pick left that the read at the refusal no longer passes or can't place rented a box its rule refuses;
    one that kept a pick left at its first price understated the estimate, and one that went on renting once the
    picks left broke the ceiling spent past it; and one that clustered or replaced over offers its rule doesn't
    judge stopped a set that seats or rented an offer its plan can't place. One that moved only c1 at the read
    rented a replacement before learning it could seat no ring or spare; one that kept an unplaced pick's network
    barred a refill the plan could seat; one that dropped an offer whenever the sample missed it gave up a rentable
    box; one that counted a move before a create as a try gave c2 no third create; one whose record took the rows a
    sample vouches for listed 4's card free; one that read a site's uplink from its newest read alone raised offer 2's
    site to 900; and one that took a box's cards from the newest read's rows of its own offer alone listed c1's card
    free."""
    net = fake_net(["b1", "b2", "b3", "b4"])
    vast, run_dir = tmp_path / "vast", tmp_path / "placement"
    then, boxes, *later = market
    sample, searches = reads
    refused_listing(vast, net.candidates, FIRST_READ, then, boxes, sample, *later)
    seeded, placed, estimate, sites, (later_cap, refusal), *empty = expected

    status = command.seed_step(seed_args(run_dir, 3, *more), pause_s=0.0)
    record = records.read(run_dir, records.SEED, seed_records.Seed)

    assert (status, [(c.offer_id, c.state) for c in record.candidates], record.sites) == (seeded, placed, sites)
    lines = re.findall(r"^(?=.*\b(c\d+) has no box\b)(.*)$", capsys.readouterr().out, re.MULTILINE)
    assert re.fullmatch("\n".join(empty), "\n".join(line for _, line in sorted(lines))) is not None
    assert record.estimate_usd == pytest.approx(estimate, abs=0.001)
    calls = [json.loads(line) for line in (vast / "calls.jsonl").read_text().splitlines()]
    assert sum(call[:2] == ["search", "offers"] and "machine_id notin" not in call[2] for call in calls) == searches
    with pytest.raises(offer_sets.SeedRefusedError, match=refusal):
        command.seed_step(seed_args(tmp_path / "later", 3, *more, "--max-usd", later_cap), pause_s=0.0)


@pytest.mark.model
@pytest.mark.assertion("PLACE-42")
def test_an_add_prices_a_place_the_seed_left_empty_at_the_rate_its_estimate_holds(fake_net, tmp_path, capsys):
    """The seed sees c2 at 0.20 USD/h at a new address its plan can't place. It keeps the 0.10 it estimated for c2
    and creates no box there. An add that subtracted 0.20 for the empty place would admit offer 14 at 0.35 USD/h
    and rent a box the run's 1.50 USD cap refuses."""
    net = fake_net(["b1", "b2", "b3", "b4"])
    vast, run_dir = tmp_path / "vast", tmp_path / "placement"
    refused_listing(vast, net.candidates, FIRST_READ, UNNAMED, BOXES_PAST_1 | {11: "b1"}, ALL_OFFERS)
    assert command.seed_step(seed_args(run_dir, 4, *UNNAMED_ARGS), pause_s=0.0) == 0
    record = records.read(run_dir, records.SEED, seed_records.Seed)
    assert (record.candidates[1].state, record.candidates[1].usd_per_hour) == ("not_created", pytest.approx(0.10))
    (vast / "offers.json").write_text(json.dumps([offer(14, 0.35, 14, "11.1.1.14", IN_CZECHIA)]))
    (vast / "created.json").write_text(json.dumps({"14": instance(net.candidates["b2"], 14)}))

    assert command.main(["add", "--run-dir", str(run_dir), "--count", "1"]) == 2
    assert "over its 1.50 USD cap" in capsys.readouterr().out.splitlines()[-1]


@pytest.mark.model
@pytest.mark.assertion("PLACE-42")
def test_a_seed_that_stops_renting_keeps_the_ring_its_answering_boxes_seat(fake_net, tmp_path, capsys):
    """Three boxes already seat a two-stage ring and its spare when vast refuses c4. The listing prices c5 at
    0.48 USD/h, past the 0.80 USD ceiling with those three. The estimate now holds 1.145 USD. A seed that waited
    for c5's create to record its price would leave the original 0.695 USD; one that ignored the stop would pay for
    c5; one that treated every stop as failure would refuse the ring the three answering boxes already seat."""
    net = fake_net(["b1", "b2", "b3", "b4"])
    vast, run_dir = tmp_path / "vast", tmp_path / "placement"
    first = [*FIRST_READ[:3], FIRST_READ[3] | {"dph_total": 0.1}, offer(5, 0.1, 5, "11.8.8.5", IN_CZECHIA)]
    then = [*first[:3], first[4] | {"dph_total": 0.48}]
    refused_listing(vast, net.candidates, first, then, {1: "b1", 2: "b2", 3: "b3", 5: "b4"}, ALL_OFFERS)

    status = command.seed_step(seed_args(run_dir, 5, "--max-usd", "0.8"), pause_s=0.0)
    record = records.read(run_dir, records.SEED, seed_records.Seed)

    assert status == 0
    assert [(c.offer_id, c.state, c.usd_per_hour) for c in record.candidates] == [
        (1, "answering", 0.10),
        (2, "answering", 0.10),
        (3, "answering", 0.10),
        (4, "not_created", 0.10),
        (5, "not_created", 0.48),
    ]
    assert record.estimate_usd == pytest.approx(1.145, abs=0.001)
    assert any(
        "stopped renting:" in line and "0.80 USD ceiling" in line for line in capsys.readouterr().out.splitlines()
    )
    calls = [json.loads(line) for line in (vast / "calls.jsonl").read_text().splitlines()]
    assert [int(call[2]) for call in calls if call[:2] == ["create", "instance"]] == [1, 2, 3, 4]


@pytest.mark.model
@pytest.mark.assertion("PLACE-42")
@pytest.mark.parametrize(
    ("refused", "fault", "price", "placed", "estimate"),
    [
        pytest.param(1, "attach_refused", 0.1, [("c1", 4, "created")], 0.890, id="attaching-the-key-fails"),
        pytest.param(2, "answer_lost", 0.2, [("c1", 1, "created")], 1.009, id="the-create-reply-and-listing-are-lost"),
    ],
)
def test_a_seed_stopped_after_a_move_holds_the_moved_offers_price_in_its_record(
    fake_net, tmp_path, refused, fault, price, placed, estimate
):
    """vast refuses the create on offer 1, so c1 moves to offer 4 at 0.50 USD an hour, and then refuses to attach c1's
    key: the seed stops, exit 3, with c1 created on offer 4 and its record's estimate the 0.890 USD of the set as it
    stood. A seed that priced the move only once its rental returned left the 0.417 of the set it first picked, which
    an add that adopts c1 starts from. When vast creates c1, refuses offer 2 and raises offer 3 to 0.20 USD/h,
    the estimate reaches 1.009 before c2 tries offer 4. If its reply and vast's listing are lost, the seed stops,
    exit 3, with c1 still in the record. A seed that waited for the create to return would lose both price changes;
    one that wrote the new estimate without keeping c1 would lose the record of a running box."""
    net = fake_net(["b1", "b2", "b3", "b4"])
    vast, run_dir = tmp_path / "vast", tmp_path / "placement"
    provider(net.candidates, vast, 4, faults={4: {fault: True}})
    offers, created = (json.loads((vast / name).read_text()) for name in ("offers.json", "created.json"))
    offers[3]["dph_total"] = 0.5
    (vast / "offers.json").write_text(json.dumps(offers))
    (vast / "offers-next.json").write_text(json.dumps([[*offers[:2], offers[2] | {"dph_total": price}, offers[3]]]))
    del created[str(refused)]
    (vast / "created.json").write_text(json.dumps(created))
    words = ["seed", "--run-dir", str(run_dir), "--owner", "erfan", "--max-usd", "1.5", "--hours", "1.0"]

    stopped = command.main([*words, "--count", "3", "--stages", "2", "--gpu", "RTX 3060"])
    record = records.read(run_dir, records.SEED, seed_records.Seed)

    assert (stopped, [(c.name, c.offer_id, c.state) for c in record.candidates]) == (3, placed)
    assert record.estimate_usd == pytest.approx(estimate, abs=0.001)


# why: the vast machine the seed's hunt waits for, as the link-paths acceptance run's body seat waits for a Dallas
# machine; its card is one no --gpu of the seed names, so only naming the machine rents it
MACHINE = 150468


def hunted(vast: Path, fields: dict[str, object], fault: dict[str, object] | str | None) -> None:
    """Make offer 1 MACHINE's RTX PRO 6000 S at 0.5 USD/h, `fields` over it, its create REFUSED or given `fault`."""
    named = {"machine_id": MACHINE, "gpu_name": "RTX PRO 6000 S", "dph_total": 0.5} | fields
    offers = json.loads((vast / "offers.json").read_text())
    (vast / "offers.json").write_text(json.dumps([row | named if row["id"] == 1 else row for row in offers]))
    created = json.loads((vast / "created.json").read_text())
    if fault == REFUSED:
        del created["1"]
    elif isinstance(fault, dict):
        created["1"] |= fault
    (vast / "created.json").write_text(json.dumps(created))


# why: a create the provider refuses, as when another renter takes the offer first; a seed whose three answer
REFUSED, LISTED = "refused", [5555, 7001, 7002, 7003]


# why: a create the provider refuses, as when another renter takes the offer first; a seed whose three answer
REFUSED, LISTED = "refused", [5555, 7001, 7002, 7003]


ANSWERED = [("c1", MACHINE, "answering"), ("c2", 1002, "answering"), ("c3", 1003, "answering")]


@pytest.mark.model
@pytest.mark.assertion("PLACE-26")
@pytest.mark.parametrize(
    ("named", "fault", "expected"),
    [
        pytest.param({}, None, (0, LISTED, ANSWERED, 3600.0), id="rented-first"),
        pytest.param({"unrentable_for": 3}, None, (0, LISTED, ANSWERED, 3645.0), id="rented-at-its-fourth-look"),
        pytest.param({"unrentable_for": 99}, None, (1, [5555], None, None), id="never-rentable-within-the-hunt"),
        pytest.param(
            {},
            REFUSED,
            (
                1,
                [5555],
                [("c1", MACHINE, "not_created"), ("c2", 1002, "not_created"), ("c3", 1003, "not_created")],
                3600.0,
            ),
            id="its-create-is-refused",
        ),
        pytest.param(
            {},
            {"intended_status": "stopped"},
            (1, [5555, 7002, 7003], [("c1", MACHINE, "destroyed"), *ANSWERED[1:]], 3600.0),
            id="its-box-never-runs",
        ),
    ],
)
def test_seed_rents_the_named_machines_offer_first_or_fails_without_it(
    fake_net, tmp_path, hunt_clock, named, fault, expected
):
    """A seed of three, no spare, so two answering would pass, hunts MACHINE, a card no --gpu names, for 60 s. Found at
    once, it's c1 beside two others, exit 0, the deadline an hour on; found at its fourth look, an hour from that look.
    Never rentable: nothing rented, no seed record. Its create refused: no other rented, though a fourth offer passes
    the rule. Its box stopped before it runs: released, the two others kept. Each exits 1. A seed that rented without
    it, or put another offer in its place, would bill a ring without the box the run tests, one whose deadline began
    before the hunt would end the boxes a hunt early, and one that exited 0 would send the next step on without it."""
    net = fake_net(["b1", "b2", "b3", "b4"])
    vast, run_dir = tmp_path / "vast", tmp_path / "placement"
    provider(net.candidates, vast, 4)
    hunted(vast, named, fault)
    args = seed_args(run_dir, 3, "--no-spare", "--machine", str(MACHINE), "--machine-wait-s", "60")
    start = hunt_clock.wall()

    seeded = command.seed_step(args, pause_s=0.0, clock=hunt_clock)
    record = records.read(run_dir, records.SEED, seed_records.Seed) if (run_dir / records.SEED).exists() else None
    placed = [(c.name, c.machine_id, c.state) for c in record.candidates] if record else None
    hours_s = (datetime.fromisoformat(record.deadline_utc) - start).total_seconds() if record else None

    assert (seeded, listed(vast), placed) == expected[:3]
    assert hours_s == (pytest.approx(expected[3], abs=1.0) if expected[3] else None)


@pytest.mark.model
@pytest.mark.assertion("PLACE-26")
def test_a_seed_on_a_plans_listing_rents_the_named_offer_at_the_hunts_live_price(fake_net, tmp_path, hunt_clock):
    """The hunt reads MACHINE's offer live at 0.50 USD an hour; the plan's saved listing, which `--listing` gives the
    seed and which was read before the hunt began, holds it at 0.10. The seed rents c1 on MACHINE at the hunt's 0.50.
    A seed that took the saved listing's row as the newer one would price and record c1 at 0.10, and could rent its
    set past its cap at the price vast charges."""
    net = fake_net(["b1", "b2", "b3", "b4"])
    vast, run_dir, saved = tmp_path / "vast", tmp_path / "placement", tmp_path / "listing.json"
    provider(net.candidates, vast, 4)
    hunted(vast, {}, None)
    offers = json.loads((vast / "offers.json").read_text())
    saved.write_text(json.dumps([row | {"dph_total": 0.1} if row["id"] == 1 else row for row in offers]))
    hunt = ("--machine", str(MACHINE), "--machine-wait-s", "60")
    args = seed_args(run_dir, 3, "--no-spare", *hunt, "--listing", str(saved))

    seeded = command.seed_step(args, pause_s=0.0, clock=hunt_clock)
    first = records.read(run_dir, records.SEED, seed_records.Seed).candidates[0]

    assert (seeded, first.machine_id, first.usd_per_hour) == (0, MACHINE, 0.5)


@pytest.mark.model
@pytest.mark.assertion("PLACE-48")
def test_a_seed_records_the_named_machines_site_with_the_uplink_its_own_offer_lists(fake_net, tmp_path, hunt_clock):
    """MACHINE's offer, a card no --gpu names, so the seed's rule passes it only for the named machine, lists a 100
    Mbit/s uplink at its listed address, and no other offer stands on its site. The seed rents it as c1 and records
    c1's site at 100 Mbit/s, the uplink its own row lists. A record that read uplinks only from the rows the ordinary
    rule passes would leave the named machine's site out, and choose would price its hops with no uplink."""
    net = fake_net(["b1", "b2", "b3", "b4"])
    vast, run_dir = tmp_path / "vast", tmp_path / "placement"
    provider(net.candidates, vast, 4)
    hunted(vast, {"inet_up": 100.0}, {"public_ipaddr": ADDRESSES[0]})
    args = seed_args(run_dir, 3, "--no-spare", "--machine", str(MACHINE), "--machine-wait-s", "60")

    seeded = command.seed_step(args, pause_s=0.0, clock=hunt_clock)
    sites = records.read(run_dir, records.SEED, seed_records.Seed).sites

    assert (seeded, sites) == (0, {"1@192.31.196": seed_records.Site(uplink_mbit_s=100.0)})


def named_offer(offer_id: int, price: float, host: int, address: str) -> dict[str, object]:
    """MACHINE's offer in Bulgaria at `price` USD an hour, a card no rule here names, on vast host `host` at
    `address`."""
    return offer(offer_id, price, host, address, "Bulgaria, BG") | {
        "machine_id": MACHINE,
        "gpu_name": "RTX PRO 6000 S",
    }


def fixed_pick(offer_id: int, host: int, address: str) -> offer_sets.Pick:
    """MACHINE's offer at 1.0 USD an hour (`named_offer`), as the seed's hunt found it."""
    parsed = parse_offer(named_offer(offer_id, 1.0, host, address))
    assert parsed is not None
    return offer_sets.Pick(offer=parsed, listed_ip=address)


@pytest.mark.unit
@pytest.mark.assertion("PLACE-26")
@pytest.mark.parametrize(
    ("count", "listed", "expected"),
    [
        pytest.param(3, (), [900, 103, 104], id="the-others-apart-from-it-in-its-metro"),
        pytest.param(
            5,
            (),
            f"no 4 offers in 'Bulgaria, BG' beside machine {MACHINE} sit in distinct clusters: 6 of 7 listed pass "
            "the rule (1 unreliable_host), 2 of them in the named machine's cluster, but at most 3 of the other 4 sit "
            "apart, and 2 more lie outside it; name more --location",
            id="its-metro-short-of-the-others",
        ),
        pytest.param(
            3,
            (named_offer(900, 9.5, 1, "192.0.2.99"),),
            "the cheapest 3 offers in 'Bulgaria, BG' cost about 10.21 USD, the rest past the ring released after "
            "choose, over the 10.00 USD ceiling",
            id="the-seeds-search-lists-it-dearer",
        ),
        pytest.param(
            3,
            (named_offer(900, 10.5, 1, "192.0.2.99"),),
            f"the seed's search lists machine {MACHINE}'s offer 900, which the offer rule refuses there "
            "(above_hourly_ceiling); seed again in a new --run-dir to hunt for it again",
            id="the-seeds-search-lists-it-past-the-rule",
        ),
        pytest.param(
            3,
            (named_offer(900, 1.0, 1, "192.0.2.99") | {"machine_id": 9090},),
            f"the seed's search lists offer 900 as machine 9090's 1-GPU offer, not machine {MACHINE}'s 1-GPU offer; "
            "seed again in a new --run-dir to hunt for it again",
            id="the-seeds-search-lists-it-on-another-machine",
        ),
    ],
)
def test_a_named_machines_offer_comes_first_with_the_cheapest_others_apart_from_it(count, listed, expected):
    """MACHINE's offer stands on vast host 1, 101's host, so its cluster holds 101 and 102, another host on 101's /24,
    and beside it come 103 and 104, the cheapest others apart, 114 only in 103's place, though Czechia's two are
    cheaper and 111, cheapest of all, has a host under the reliability floor only a named machine's offer passes;
    asked for five, Bulgaria holds no four others beside it, its four apart in three clusters, and the refusal names
    the metro and the machine and counts the 2 that pass but share its cluster, the 3 the rest can hold, the 1 the
    floor refused and Czechia's 2 outside the metro. The hunt found the offer at 1.00 USD an hour; when the seed's
    own search, which is newer, lists it at 9.50, the set costs 9.50, 0.32 and 0.35 for the hour beside 13.974 GB of
    downloads each at 0.001 USD a GB, 10.21 USD, over the 10.00 ceiling, and is refused; at 10.50 the offer alone
    breaks the ceiling, and the refusal names the machine, the offer and the rule's reason; listed on machine 9090,
    it is refused as no look of the hunt would take it. A pick that let a candidate share its cluster would place two
    stages on one host or /24; one that drew the others from the cheapest metro would place a ring across two; one
    that waived the floor for all would seat unreliable hosts; a refusal that left out the machine, or what lies
    outside its metro, would not tell the operator which option to change; a set priced at the hunt's row would rent
    past the cap at vast's price; and one that took a row of another machine would rent c1 off the machine named."""
    named = fixed_pick(900, 1, "192.0.2.99")
    offers = [*BULGARIA, offer(111, 0.10, 11, "192.0.2.111", "Bulgaria, BG") | {"reliability2": 0.85}, *CZECHIA]
    offers += listed
    terms = {"max_usd": 10.0, "ends": RING, "named_pick": named, "newer": offers}
    if isinstance(expected, str):
        with pytest.raises(offer_sets.SeedRefusedError, match=re.escape(expected)):
            fleet.pick_offers(offers, placement_rule(10.0), count, **terms)
        return
    picked = fleet.pick_offers(offers, placement_rule(10.0), count, **terms)

    assert (picked.location, [pick.offer.offer_id for pick in picked.picks]) == ("Bulgaria, BG", expected)
