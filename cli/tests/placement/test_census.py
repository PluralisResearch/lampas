"""Ring placement's census of offers before a seed: whether a set's networks close a ring of the stages, and the
census step against a stand-in for vast CLI 1.5.1's offer search and a stand-in for Team Cymru's bulk whois
(`conftest.py`). The offers sit at documentation addresses (192.0.2.0/24, 198.51.100.0/24 and 203.0.113.0/24), which
join no /24, so a set's distinct hosts and machines decide it here; the /24 rule is the seed's, whose own tests hold it
(PLACE-6).
"""

import json
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Final, cast

import pytest

from pluralis.cli.placement import census as census_module
from pluralis.cli.placement import command, fleet, market, offer_sets, records, sites, walk
from pluralis.cli.provision import MAX_USD_PER_DOWNLOAD_GB, MIN_RELIABILITY
from pluralis.cli.rental import PreconditionError
from pluralis.cli.vast import Vast

# why: the stand-in whois's rows by listed address: Czechia's 101 to 104 and Bulgaria's 107 and 108 belong to Example A
# under two AS numbers, so one network; Texas's 207 is announced by no AS; Oregon's six sit in two networks of three
# and Ohio's in three networks of two
ORIGINS: dict[str, tuple[int, str] | None] = {
    "198.51.100.1": (64501, "EXAMPLE-A - Example A, XX"),
    "198.51.100.2": (64501, "EXAMPLE-A - Example A, XX"),
    "198.51.100.3": (64503, "EXAMPLE-A2 - Example A, XX"),
    "198.51.100.4": (64503, "EXAMPLE-A2 - Example A, XX"),
    "198.51.100.5": (64502, "EXAMPLE-B - Example B, XX"),
    "198.51.100.6": (64504, "EXAMPLE-C - Example C, XX"),
    "192.31.196.7": (64501, "EXAMPLE-A - Example A, XX"),
    "192.31.196.8": (64501, "EXAMPLE-A - Example A, XX"),
    "203.0.113.1": (64511, "EXAMPLE-X - Example X, XX"),
    "203.0.113.2": (64511, "EXAMPLE-X - Example X, XX"),
    "203.0.113.3": (64512, "EXAMPLE-Y - Example Y, XX"),
    "203.0.113.4": (64512, "EXAMPLE-Y - Example Y, XX"),
    "203.0.113.5": (64513, "EXAMPLE-Z - Example Z, XX"),
    "203.0.113.6": (64513, "EXAMPLE-Z - Example Z, XX"),
    "203.0.113.7": None,
    "203.0.113.11": (64511, "EXAMPLE-X - Example X, XX"),
    "203.0.113.12": (64511, "EXAMPLE-X - Example X, XX"),
    "203.0.113.13": (64512, "EXAMPLE-Y - Example Y, XX"),
    "203.0.113.14": (64512, "EXAMPLE-Y - Example Y, XX"),
    "203.0.113.15": (64513, "EXAMPLE-Z - Example Z, XX"),
    "203.0.113.16": (64514, "EXAMPLE-W - Example W, XX"),
    "192.0.2.1": (64521, "EXAMPLE-P - Example P, XX"),
    "192.0.2.2": (64521, "EXAMPLE-P - Example P, XX"),
    "192.0.2.3": (64521, "EXAMPLE-P - Example P, XX"),
    "192.0.2.4": (64522, "EXAMPLE-Q - Example Q, XX"),
    "192.0.2.5": (64522, "EXAMPLE-Q - Example Q, XX"),
    "192.0.2.6": (64522, "EXAMPLE-Q - Example Q, XX"),
    "192.0.2.11": (64523, "EXAMPLE-R - Example R, XX"),
    "192.0.2.12": (64523, "EXAMPLE-R - Example R, XX"),
    "192.0.2.13": (64524, "EXAMPLE-S - Example S, XX"),
    "192.0.2.14": (64524, "EXAMPLE-S - Example S, XX"),
    "192.0.2.15": (64525, "EXAMPLE-T - Example T, XX"),
    "192.0.2.16": (64525, "EXAMPLE-T - Example T, XX"),
}


def offer(offer_id: int, price: float, host: int, address: str, location: str, **fields: object) -> dict[str, object]:
    """An RTX PRO 6000 S offer as vast's search prints it, on its own machine, with the fields the seed's rule reads,
    its host's rental of the machine ending 30 days from now; `fields` overrides any of them."""
    return {
        "id": offer_id,
        "machine_id": host + 1000,
        "host_id": host,
        "gpu_name": "RTX PRO 6000 S",
        "num_gpus": 1,
        "gpu_ram": 97887.0,
        "cuda_max_good": 13.0,
        "dph_total": price,
        "disk_space": 200.0,
        "reliability2": 0.99,
        "inet_down": 800.0,
        "inet_down_cost": 0.001,
        "inet_up_cost": 0.0,
        "verification": "verified",
        "rentable": True,
        "rented": False,
        "direct_port_count": 10,
        "geolocation": location,
        "public_ipaddr": address,
        "end_date": time.time() + 30 * 86400.0,
    } | fields


# why: five location sets of the stand-in vast's offers, every price by hand: Czechia's six, Bulgaria's 107 on host 1
# beside 101, on a machine of its own, and its 108 on another host on 107's public /24; Texas's six, its 207 with no
# origin and its 208 on an unreliable host; Utah's five and a dearer sixth in a fourth network; Oregon's six and Ohio's
# six at one price
OFFERS: Final = [
    offer(101, 0.25, 1, "198.51.100.1", "Czechia, CZ"),
    *(offer(100 + n, 0.30, n, f"198.51.100.{n}", "Czechia, CZ") for n in range(2, 7)),
    offer(107, 0.20, 1, "192.31.196.7", "Bulgaria, BG", machine_id=1107),
    offer(108, 0.28, 8, "192.31.196.8", "Bulgaria, BG"),
    *(offer(200 + n, 0.30, 20 + n, f"203.0.113.{n}", "Texas, US") for n in range(1, 7)),
    offer(207, 0.25, 27, "203.0.113.7", "Texas, US"),
    offer(208, 0.20, 28, "203.0.113.8", "Texas, US", reliability2=0.5),
    *(offer(210 + n, 0.40, 40 + n, f"203.0.113.{10 + n}", "Utah, US") for n in range(1, 6)),
    offer(216, 0.90, 46, "203.0.113.16", "Utah, US"),
    *(offer(220 + n, 0.30, 60 + n, f"192.0.2.{n}", "Oregon, US") for n in range(1, 7)),
    *(offer(230 + n, 0.30, 70 + n, f"192.0.2.{10 + n}", "Ohio, US") for n in range(1, 7)),
]
SETS: Final = ("Czechia, CZ + Bulgaria, BG", "Texas, US", "Utah, US", "Oregon, US", "Ohio, US")


def ohio(**first: object) -> list[dict[str, object]]:
    """Ohio's six at one price, with `first` overriding fields of the first, 231, as a census row names them."""
    return [
        offer(231, 0.30, 71, "192.0.2.11", "Ohio, US", **first),
        *(offer(230 + n, 0.30, 70 + n, f"192.0.2.{10 + n}", "Ohio, US") for n in range(2, 7)),
    ]


CENSUS: Final = ["census", "--max-usd", "3.0", "--hours", "1.0", "--stages", "5", "--count", "6"]


def census(tmp_path: Path, whois: str, *options: str, listing: str = json.dumps(OFFERS)) -> tuple[int, Path]:
    """The census step over the stand-in vast's search reply `listing`, OFFERS by default, for a five-stage ring of at
    most six offers at most 3 USD over an hour, with `whois` as the IP-to-ASN lookup and `options` after the rest: its
    exit status and its run folder."""
    (tmp_path / "vast" / "offers.json").write_text(listing)
    run_dir = tmp_path / "pro-ring"
    argv = [*CENSUS, "--run-dir", str(run_dir), "--whois", whois, "--gpu", "RTX PRO 6000 S", "--stage-gb", "81"]
    return command.main([*argv, *options]), run_dir


def recorded(run_dir: Path) -> census_module.Census:
    """The one census the run folder holds."""
    [path] = sorted((run_dir / records.CENSUS).glob("*Z.json"))
    return records.read(path.parent, path.name, census_module.Census)


@pytest.mark.unit
@pytest.mark.assertion("PLACE-25")
@pytest.mark.parametrize(
    ("found", "size", "closed"),
    [
        pytest.param([("a", "A", 2), ("b", "B", 2), ("c", "C", 1)], 5, True, id="three-networks-close-an-odd-ring"),
        pytest.param([("a", "A", 5), ("b", "B", 5)], 10, True, id="two-networks-close-an-even-ring"),
        pytest.param([("a", "A", 5), ("b", "B", 5)], 11, False, id="two-networks-close-no-odd-ring"),
        pytest.param(
            [("a", "A", 6), ("b", "B", 6)], 11, False, id="two-networks-close-no-odd-ring-however-many-boxes-they-hold"
        ),
        pytest.param(
            [("a", "A", 5), ("b", "B", 5), ("c", "C", 1)], 11, True, id="a-third-network-closes-the-odd-ring"
        ),
        pytest.param(
            [("a", "A", 4), ("b", "B", 1), ("c", "C", 1)], 5, False, id="one-network-gives-at-most-half-the-ring"
        ),
        pytest.param([("a", "A", 11)], 11, False, id="one-network-closes-no-ring"),
        pytest.param([("a", "A", 1), ("b", "B", 1)], 2, True, id="two-boxes-in-two-networks"),
    ],
)
def test_sites_seat_a_ring_of_the_stages_only_where_no_two_neighbours_share_a_host_or_a_network(
    found: Sequence[tuple[str, str, int]], size: int, closed: bool
):
    """A ring with no two neighbours in one network takes at most half of it from any one network, so an odd ring
    needs a third network however many boxes two hold. Each site is a network and its places, each on a host and in a
    cluster of its own, since a ring seats one place a cluster. A rule that asked whether the largest ring its
    networks close reaches the size would pass two networks of six for a ring of eleven, which no seed there could
    place, and one that capped a network at half its boxes rather than half the ring would pass four of six in one
    network for a ring of five."""
    nodes = [walk.Node(host=f"{host} {n}", network=network) for host, network, places in found for n in range(places)]

    assert sites.seated(nodes, size) is closed


@pytest.mark.unit
@pytest.mark.assertion("PLACE-25")
@pytest.mark.parametrize(
    ("found", "size", "closed"),
    [
        pytest.param([("a", "A", 6)], 12, True, id="an-even-ring-alternates-whole-with-one-network-of-vast-boxes"),
        pytest.param([("a", "A", 6)], 11, False, id="an-odd-rings-vast-to-vast-hop-falls-inside-one-network"),
        pytest.param(
            [("a", "A", 5), ("b", "B", 1)], 11, True, id="a-second-network-takes-the-odd-rings-vast-to-vast-hop"
        ),
    ],
)
def test_an_alternating_ring_closes_with_its_cloud_boxes_as_one_network_more(
    found: Sequence[tuple[str, str, int]], size: int, closed: bool
):
    """Vast boxes close an alternating ring when they and its cloud boxes, half of it as one network more, keep every
    two neighbours in two networks. A rule that judged the vast boxes alone would close no ring of twelve with six,
    and one that counted them without their networks would pass six in one network for a ring of eleven, whose one
    vast-to-vast hop then stays inside it."""
    nodes = [walk.Node(host=f"{host} {n}", network=network) for host, network, places in found for n in range(places)]

    assert sites.seated(nodes, size, alternate=True) is closed


@pytest.mark.model
@pytest.mark.assertion("PLACE-25")
@pytest.mark.usefixtures("fake_net")
def test_census_reports_the_largest_set_a_seed_would_rent_in_each_location_set(
    whois_of: Callable[[dict[str, tuple[int, str] | None]], str], tmp_path: Path
):
    """Three location sets, judged as a five-stage ring that needs five offers and takes six. Czechia and Bulgaria's
    six cheapest on distinct hosts sit in three networks, four of them in Example A under two AS numbers, which a ring
    of five holds at most two of, so it falls short at every size and its ring is four; Bulgaria's 107 shares 101's
    host and is cheaper, so 101 stays out, and its 108, another host on 107's /24, stays out too, though cheaper than
    the five at 0.30, since a set holds one offer a cluster. Texas's six cheapest are 207, which no AS announces, so it
    sits in no network and counts for none of the five, and three networks of two, two and one, so it closes a ring of
    five and qualifies at six; its 206 is past the six. Utah's six cost more than the ceiling together, but its five
    cheapest fit under it and close a ring of five, so it qualifies at five. Oregon's six sit in two networks of three,
    which close a ring of six but none of five, so it falls short at every size. Ohio's six sit in three networks of
    two and qualify at six and at five, so the census reports six. The census exits 0, counts the unreliable offer once
    among the search's refusals, and keeps the search's listing, the hosts it passed over and the lookup it asked with
    its record. A census that grouped networks by AS number alone would pass Czechia, one that took a shared host would
    hold 101 beside 107, one that took a shared /24 would hold 108 beside it, one that counted an address with no
    origin in a network would ring Texas at six, one that priced no set would take Utah's six, and one that priced only
    the largest would fail Utah, one that asked whether the largest ring reaches the stages would pass Oregon, and one
    that tried the fewest first would report Ohio at five."""
    whois = whois_of(ORIGINS)

    exit_code, run_dir = census(tmp_path, whois, "--skip-host", "99", *_sets(SETS))

    record = recorded(run_dir)
    listing = json.loads((run_dir / records.CENSUS / record.listing).read_text())
    czechia, texas, utah, oregon, ohio = record.sets

    assert exit_code == 0
    assert (record.listed, len(listing), record.refused) == (34, 34, {"unreliable_host": 1})
    assert (record.skip_hosts, record.whois) == ([99], whois)
    assert (czechia.offers, czechia.ring, len(czechia.problems)) == ([107, 102, 103, 104, 105, 106], 4, 1)
    assert [network.offers for network in czechia.networks] == [[102, 103, 104, 107], [105], [106]]
    assert (texas.offers, texas.ring, texas.problems, list(texas.no_origin)) == (
        [207, 201, 202, 203, 204, 205],
        5,
        [],
        [207],
    )
    assert (utah.offers, utah.ring, utah.problems) == ([211, 212, 213, 214, 215], 5, [])
    assert (oregon.offers, oregon.ring, len(oregon.problems)) == ([221, 222, 223, 224, 225, 226], 6, 1)
    assert (ohio.offers, ohio.ring, ohio.problems) == ([231, 232, 233, 234, 235, 236], 6, [])


@pytest.mark.model
@pytest.mark.assertion("PLACE-43")
@pytest.mark.usefixtures("fake_net")
@pytest.mark.parametrize(
    ("countries", "sample", "limit", "listed"),
    [
        (
            (),
            10,
            fleet.SEARCH_LIMIT,
            {*range(101, 109), *range(201, 209), *range(211, 217), *range(221, 227), *range(231, 237), 301, 302},
        ),
        (("CZ", "BG"), 10, fleet.SEARCH_LIMIT, set(range(101, 109))),
        (("CZ",), 1, fleet.SEARCH_LIMIT, set(range(101, 107))),
        (("CZ",), 10, 2, set(range(101, 107))),
    ],
    ids=[
        "anywhere",
        "in the countries named",
        "one offer a read",
        "each read capped at its limit of 2",
    ],
)
def test_the_offer_search_lists_every_machine_vast_holds_though_each_read_answers_a_sample(
    tmp_path: Path, countries: tuple[str, ...], sample: int, limit: int, listed: set[int]
):
    """The stand-in vast answers `sample` of the offers a query admits a read, each read the next, as vast answers a
    sample of what it matches, each offer on a machine of its own. Read anywhere 10 a read, the search lists all 36 of
    OFFERS in Czechia, Bulgaria and the US and Germany's 2 after them; read in Czechia and Bulgaria, their 8; and read
    in Czechia one offer a read, or with each reply cut at `--limit 2`, Czechia's 6. A search of one read would list
    10, 1 or 2, one that reread each country a few times would miss machines a sample never showed, and one that
    stopped at a cut reply would judge a cut listing as whole."""
    germany = [offer(300 + n, 0.30, 80 + n, f"192.0.2.{20 + n}", "Germany, DE") for n in (1, 2)]
    (tmp_path / "vast" / "offers.json").write_text(json.dumps([*OFFERS, *germany]))
    (tmp_path / "vast" / "sample").write_text(str(sample))
    options = ("--limit", str(limit))

    found = market.offers(Vast(cli="vastai"), "num_gpus=1", options, countries=countries, limit=limit)

    assert {cast("dict[str, int]", row)["id"] for row in found} == listed


@pytest.mark.model
@pytest.mark.assertion("PLACE-43")
@pytest.mark.usefixtures("fake_net")
def test_an_offer_search_vast_answers_without_leaving_out_the_machines_listed_is_refused(tmp_path: Path):
    """A vast that ignores `machine_id notin [..]` lists Czechia's 6 offers at every read, so the second read lists no
    new machine: the search is refused by name. One that went on would read until vast's rate limit or forever, and
    one that stopped quietly couldn't tell a whole listing from a cut one."""
    (tmp_path / "vast" / "offers.json").write_text(json.dumps(OFFERS))
    (tmp_path / "vast" / "sample").write_text("10")
    (tmp_path / "vast" / "exclusion-ignored").touch()

    with pytest.raises(offer_sets.SeedRefusedError, match=r"^refused: vast's offer search listed again only machines"):
        market.offers(Vast(cli="vastai"), "num_gpus=1", (), countries=("CZ",), limit=fleet.SEARCH_LIMIT)


@pytest.mark.model
@pytest.mark.assertion("PLACE-25")
@pytest.mark.usefixtures("fake_net")
def test_an_alternating_census_judges_each_set_as_the_vast_half_of_the_ring(
    whois_of: Callable[[dict[str, tuple[int, str] | None]], str], tmp_path: Path, capfd: pytest.CaptureFixture[str]
):
    """Under --alternate an 11-stage ring seats 6 vast boxes and 5 cloud boxes. Oregon's six in two networks of three
    close it, with its one vast-to-vast hop between the two, so the census exits 0.
    Texas's six hold 207, which no AS announces, so five count, one short of the six, and the census line names it. A
    census that kept the stages as the fewest would refuse six offers at parse, and one that judged Oregon's networks
    as a ring of vast boxes alone would fail the set the reported ring can use."""
    exit_code, run_dir = census(
        tmp_path, whois_of(ORIGINS), "--alternate", "--stages", "11", *_sets(["Oregon, US", "Texas, US"])
    )

    oregon, texas = recorded(run_dir).sets

    assert (exit_code, oregon.problems, len(texas.problems)) == (0, [], 2)
    assert "under the 6 vast boxes a set for an alternating 11-stage ring needs" in capfd.readouterr().out


@pytest.mark.model
@pytest.mark.assertion("PLACE-25")
@pytest.mark.usefixtures("fake_net")
def test_a_census_takes_no_set_under_its_fewest_offers_with_an_origin(
    whois_of: Callable[[dict[str, tuple[int, str] | None]], str], tmp_path: Path, capfd: pytest.CaptureFixture[str]
):
    """With six the fewest a set must hold, Texas's six hold 207, which no AS announces, so five of them count, and
    Utah's six cost more than the ceiling. Neither qualifies, and the census exits 1 with one line that says so. A
    census that counted an offer with no origin AS toward the fewest would qualify Texas with a box the choice can't
    place, and one that exited 0 with no set qualifying would send a seed to rent where none fits."""
    exit_code, run_dir = census(tmp_path, whois_of(ORIGINS), "--fewest", "6", *_sets(SETS[1:3]))

    texas, utah = recorded(run_dir).sets

    assert (exit_code, len(texas.offers), len(texas.problems)) == (1, 6, 1)
    assert (len(utah.offers), len(utah.problems)) == (6, 1)
    assert "failed: no location set qualifies" in capfd.readouterr().out


@pytest.mark.model
@pytest.mark.assertion("PLACE-25")
@pytest.mark.usefixtures("fake_net")
@pytest.mark.parametrize(
    ("options", "first", "offers", "refused", "kept"),
    [
        pytest.param(
            [],
            {"inet_down_cost": 0.053},
            [232, 233, 234, 235, 236],
            {"download_too_dear": 1},
            (MAX_USD_PER_DOWNLOAD_GB, MIN_RELIABILITY),
            id="refused-under-the-default-cap",
        ),
        pytest.param(
            ["--max-download-usd-per-gb", "0.06"],
            {"inet_down_cost": 0.053},
            [232, 233, 234, 235, 236, 231],
            {},
            (0.06, MIN_RELIABILITY),
            id="counted-under-a-named-cap",
        ),
        pytest.param(
            ["--min-reliability", "0.8"],
            {"reliability2": 0.85},
            [232, 233, 234, 235, 236, 231],
            {},
            (MAX_USD_PER_DOWNLOAD_GB, 0.8),
            id="a-host-under-0.90-counted-under-a-named-floor",
        ),
    ],
)
def test_a_census_judges_by_the_offer_terms_it_names_and_records_them(
    whois_of: Callable[[dict[str, tuple[int, str] | None]], str],
    tmp_path: Path,
    options: list[str],
    first: dict[str, object],
    offers: list[int],
    refused: dict[str, int],
    kept: tuple[float, float],
):
    """Ohio's six cost one price, and 231 differs from the other five by one field. Downloading at 0.053 USD a GB, a
    Maryland host's price, with no cap named, 231 is passed over for its download price, and Ohio qualifies at five, in
    networks of one, two and two; named at 0.06 USD a GB, the cap passes 231, the dearest of the six once its downloads
    are priced, and Ohio qualifies at six. At a host reliability of 0.85 under --min-reliability 0.8, the rule passes
    231, the least reliable of the six, so it comes last. Each time the census exits 0 and its record keeps the
    download cap and the reliability floor. A census that ignored an option would show the operator no set with the
    hosts the seed is about to rent, and one whose record kept no term would leave its counts unexplained beside a
    seed's."""
    exit_code, run_dir = census(
        tmp_path,
        whois_of(ORIGINS),
        "--set",
        "Ohio, US",
        "--stage-gb",
        "0",
        "--max-usd",
        "5.0",
        *options,
        listing=json.dumps(ohio(**first)),
    )

    record = recorded(run_dir)
    [ohio_set] = record.sets

    assert (exit_code, ohio_set.offers, ohio_set.problems, record.refused) == (0, offers, [], refused)
    assert (record.max_usd_per_download_gb, record.min_reliability) == kept


@pytest.mark.model
@pytest.mark.assertion("PLACE-25")
@pytest.mark.usefixtures("fake_net")
@pytest.mark.parametrize(
    ("listing", "answered", "outcome"),
    [
        pytest.param(
            "[]", True, (1, "failed: the search listed no RTX PRO 6000 S offer"), id="a-search-that-lists-nothing"
        ),
        pytest.param(
            "{}", True, (2, "answered with a JSON dict, not a list of offers"), id="a-reply-that-is-no-listing"
        ),
        pytest.param("not json", True, (1, "the census rented nothing, so run it again"), id="a-failed-search"),
        pytest.param(
            json.dumps(OFFERS),
            False,
            (1, "failed: no listed address has an origin AS"),
            id="a-lookup-that-answers-nothing",
        ),
    ],
)
def test_a_census_with_nothing_to_judge_fails_by_name_and_records_nothing(
    whois_of: Callable[[dict[str, tuple[int, str] | None]], str],
    unused_port: Callable[[], int],
    tmp_path: Path,
    capfd: pytest.CaptureFixture[str],
    listing: str,
    answered: bool,
    outcome: tuple[int, str],
):
    """A search that lists no offer, a reply that is no list of offers, a search the vast CLI fails, and an IP-to-ASN
    lookup that nothing answers each leave the census nothing to judge: it names the cause, records no census, and
    exits 1, or 2 for a reply it refuses before judging, as the seed refuses it. A census that went on would report
    every set short, of offers or of a ring, and blame the market for a search or a lookup that never answered."""
    whois = whois_of(ORIGINS) if answered else f"127.0.0.1:{unused_port()}"

    status, failure = outcome

    exit_code, run_dir = census(tmp_path, whois, *_sets(SETS), listing=listing)

    assert exit_code == status
    assert failure in capfd.readouterr().out
    assert not (run_dir / records.CENSUS).exists()
    assert not (run_dir / records.CENSUS).exists()


@pytest.mark.unit
@pytest.mark.assertion("PLACE-25")
@pytest.mark.parametrize(
    ("options", "refusal"),
    [
        pytest.param(["--set", "Texas, US + "], "names an empty location", id="an-empty-location"),
        pytest.param(["--fewest", "7"], "--count 6 is under the 7 offers a set must hold", id="count-under-fewest"),
        pytest.param(
            ["--fewest", "2"],
            "--fewest 2 is under 5, the fewest clusters that seat a 5-stage ring",
            id="fewest-under-the-clusters",
        ),
        pytest.param(
            ["--alternate", "--stages", "11", "--fewest", "5"],
            "--fewest 5 is under the 6 vast boxes an alternating 11-stage ring needs",
            id="fewest-under-the-alternating-rings-vast-boxes",
        ),
        pytest.param(["--stage-gb", "-1"], "'-1' is under 0", id="a-negative-stage"),
    ],
)
def test_a_census_bound_out_of_its_range_is_refused_at_the_command_line(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], options: list[str], refusal: str
):
    """A location set with an empty location, a count under the fewest, a fewest under the clusters that seat the
    stages, one a place, since no smaller set seats it, and a negative stage size, which would lower the disk floor
    under what a box needs, each exit 2 at parse, naming why, before the search runs."""
    with pytest.raises(SystemExit, match=r"^2$"):
        command.main([*CENSUS, "--run-dir", str(tmp_path), "--set", "Utah, US", *options])

    assert refusal in capsys.readouterr().err


@pytest.mark.unit
@pytest.mark.assertion("PLACE-25")
def test_a_seed_takes_a_run_folder_that_holds_only_a_census(tmp_path: Path):
    """The census writes its folder in the run folder the seed then rents into, so the seed takes a run folder that
    holds only the census and still refuses one that holds a rental's record. A seed that refused the census's folder
    would make the operator move the census before every rental, and one that took any folder would write over a
    rental's record."""
    (tmp_path / records.CENSUS).mkdir()
    taken = fleet.new_run_dir(tmp_path)
    (tmp_path / records.SEED).write_text("{}")

    assert taken == tmp_path.resolve()
    with pytest.raises(PreconditionError, match="holds more than a census"):
        fleet.new_run_dir(tmp_path)


def _sets(sets: Sequence[str]) -> list[str]:
    """`sets` as the census's options."""
    return [word for one in sets for word in ("--set", one)]
