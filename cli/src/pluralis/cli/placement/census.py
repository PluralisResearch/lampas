"""The census of a ring's offers before its seed rents anything: for each location set the operator names, the offers
the seed's own rule passes there, the largest set of them a seed there would rent, one offer a cluster, that
qualifies (or the largest there is, when none does), what that set costs, and the networks its listed addresses sit in
by origin AS, so the operator knows before renting whether a seed there could hold a ring whose every hop runs between
two hosts and two networks, one stage a cluster (`sites.seated`).

Precedent: the seed (`placement.command.seed_step`), whose search, offer rule (`fleet.passed`) and cheapest-set search
(`offer_sets.cheapest_set`) this calls unchanged, so the census answers for the set a seed would rent; and the trace's
origin lookup (`placement.origin`), with the choice's grouping of hosts into networks by any shared AS number or
organisation (`sites.sites`). Changed: a listing's address stands in for the box's public address, which only a
rented box shows, so the check step still decides each box's network once the seed has rented it. A set is judged
as a ring of the stages with no spare, as the seed's `--no-spare` rents it, or with `--alternate` as the vast half of
a ring that seats a vast box between every two cloud boxes (`placement.alternation`), its cloud boxes one network more.
Nothing here measures a hop, so a set the census passes can still fail the gate's round trips. A census or a seed
given `--listing` judges a listing read before (`searched`), so the seed rents from the read the plan priced
(`areas`). No later step reads a census, so its record is defined here rather than among the steps' records.
"""

import argparse
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import cast

import msgspec

from pluralis.cli.deadline import Deadline
from pluralis.cli.lines import say
from pluralis.cli.placement import fleet, offer_sets, origin, records, sites, walk
from pluralis.cli.placement.ends import Ends
from pluralis.cli.placement.origin import Origin
from pluralis.cli.provision import EXIT_FAIL, EXIT_PASS, checked_key, found_cli
from pluralis.cli.rental import OfferRule
from pluralis.cli.vast import Vast


class CensusNetwork(msgspec.Struct, frozen=True, kw_only=True):
    """One network a census set's offers sit in, by their listed addresses' origins: the AS names of its offers, and
    those offers by id."""

    names: list[str]
    offers: list[int]


class CensusSet(msgspec.Struct, frozen=True, kw_only=True):
    """One location set's census: its locations; how many offers the seed's rule passes in each; the set a seed there
    would rent, the largest up to the census's count that qualifies or the largest there is, one offer a cluster
    (`offer_sets.footprint`), by offer id, its summed hourly price and its spend over the census's hours with each
    box's downloads; the networks that set's listed addresses sit in, and each of its offers whose address has no
    origin, with why; the largest ring its clusters seat, one place each, with no two neighbours in one network
    (`sites.seated`); and why the set does not qualify, empty when it does."""

    locations: list[str]
    passed: dict[str, int]
    offers: list[int]
    usd_per_hour: float
    estimate_usd: float
    networks: list[CensusNetwork]
    no_origin: dict[int, str]
    ring: int
    problems: list[str]


class Census(msgspec.Struct, frozen=True, kw_only=True):
    """One census of the offers, which rents nothing: when it read them; the rule it judged them by, the GPU names,
    the disk floor in GB, the hours and spend ceiling in USD a seed prices its boxes against, the GB it prices each
    box's downloads and uploads on in those hours (`fleet.offer_terms`), the most an offer's download may cost in USD a
    GB, the lowest reliability its host may have, and the vast hosts it passed over; the IP-to-ASN lookup it asked, as
    host:port; the most offers a set may take, the fewest it must hold, the ring's stages, whether a set is judged as
    the vast half of an alternating ring; how many
    offers the search listed, the file beside this one that holds vast's listing as the census parsed it, and how many
    offers each refusal passed over; and each location set's census."""

    utc: str
    gpu_names: list[str]
    min_disk_gb: float
    hours: float
    max_usd: float | None
    download_gb: float
    upload_gb: float
    max_usd_per_download_gb: float
    min_reliability: float
    count: int
    fewest: int
    stages: int
    alternate: bool = False
    skip_hosts: list[int]
    whois: str
    listed: int
    listing: str
    refused: dict[str, int]
    sets: list[CensusSet]


@dataclass(frozen=True, slots=True, kw_only=True)
class Terms:
    """What a set is judged against: the most offers it may take (the seed's `--count`), the fewest it must hold, at
    least the fewest sites the ring stands on (`sites.fewest_sites`), the ring's stages, whether the set is the vast
    half of an alternating ring (`sites.seated`), the seed's offer rule, whose hours and transfers it prices a set by
    (`offer_sets.spend_usd`), and the spend ceiling in USD, None for none."""

    count: int
    fewest: int
    stages: int
    alternate: bool
    rule: OfferRule
    max_usd: float | None


def ring_size(found: Sequence[walk.Node]) -> int:
    """The largest ring the sites `found` seat (`sites.seated`); zero when none does."""
    return next((size for size in range(sum(n.room for n in found), 1, -1) if sites.seated(found, size)), 0)


def largest_set(
    picks: Sequence[offer_sets.Pick], count: int, rule: OfferRule, admits: offer_sets.Admits | None = None
) -> list[offer_sets.Pick]:
    """The cheapest set under `rule` of the most of `picks`, up to `count`, one offer a cluster, that `admits` admits
    (`offer_sets.cheapest_set`); empty when there are none."""
    for size in range(min(count, len(picks)), 0, -1):
        if (found := offer_sets.cheapest_set(picks, size, rule, admits=admits)) is not None:
            return found
    return []


def networks_of(picks: Sequence[offer_sets.Pick], origins: Mapping[str, Origin | str]) -> list[CensusNetwork]:
    """The networks the picks' listed addresses sit in, the offers that share an AS number or an organisation in one
    (`Origin.network_keys`), largest first; a pick whose address has no origin sits in none."""
    found = {
        str(pick.offer.offer_id): announced
        for pick in picks
        if isinstance(announced := origins.get(pick.listed_ip), Origin)
    }
    site_of = sites.sites(list(found), {offer: announced.network_keys() for offer, announced in found.items()})
    groups: dict[str, list[str]] = {}
    for offer, site in site_of.items():
        groups.setdefault(site, []).append(offer)
    networks = [
        CensusNetwork(
            names=sorted({found[offer].name for offer in offers}), offers=sorted(int(offer) for offer in offers)
        )
        for offers in groups.values()
    ]
    return sorted(networks, key=lambda n: (-len(n.offers), n.offers))


def census_of(
    picks: Sequence[offer_sets.Pick],
    locations: Sequence[str],
    terms: Terms,
    origins: Mapping[str, Origin | str],
    admits: offer_sets.Admits | None = None,
) -> CensusSet:
    """The census of the picks the seed's rule passed in `locations`, judged against `terms` with the listed
    addresses' `origins`: of the cheapest sets a seed there would rent at each size from the count down to the
    fewest, each the cheapest `admits` admits (`offer_sets.cheapest_set`), the largest that qualifies, or, when none
    does, the largest set there is, under the fewest when no set reaches it (`largest_set`), with why it falls short
    (`judged`). A plan's rule holds its pool to the ring it seats (`modelled_ring.Seating`); an operator's census
    takes none, as its seed takes the cheapest set."""
    here = [pick for pick in picks if pick.offer.location in locations]
    clusters = offer_sets.clusters_of(offer_sets.considered(here, admits))
    largest: CensusSet | None = None
    for size in range(min(terms.count, len(here)), terms.fewest - 1, -1):
        if (chosen := offer_sets.cheapest_set(here, size, terms.rule, admits=admits)) is None:
            continue
        census = judged(here, chosen, locations, terms, origins, clusters)
        if not census.problems:
            return census
        if largest is None:
            largest = census
    if largest is None:
        chosen = largest_set(here, terms.fewest - 1, terms.rule, admits)
        largest = judged(here, chosen, locations, terms, origins, clusters)
    return largest


def judged(
    here: Sequence[offer_sets.Pick],
    chosen: Sequence[offer_sets.Pick],
    locations: Sequence[str],
    terms: Terms,
    origins: Mapping[str, Origin | str],
    clusters: offer_sets.Clusters,
) -> CensusSet:
    """`chosen`, a set of the picks `here` in `locations`, one a cluster in the step's map (`clusters`), with its
    price, the networks of its listed
    addresses, the largest ring its clusters seat (`ring_size`), and why it falls short: fewer than the fewest offers
    have an origin AS; its clusters with one, since the choice bars a hop at a box with none, seat no ring of the
    stages, one place each, as the choice holds a cluster (`sites.seated`); or it costs more than the ceiling, the
    ring's stages over the hours and each other box to its release after choose (`ends`). With `terms.alternate` it
    is judged as the vast half of an alternating ring."""
    networks = networks_of(chosen, origins)
    network_of = {offer: f"network {at}" for at, network in enumerate(networks) for offer in network.offers}
    found = [
        walk.Node(host="/".join(sorted(offer_sets.footprint(pick, clusters))), network=network_of[pick.offer.offer_id])
        for pick in chosen
        if pick.offer.offer_id in network_of
    ]
    seats = sites.seated(found, terms.stages, alternate=terms.alternate)
    estimate = offer_sets.own_end_usd(chosen, terms.rule, Ends.of(terms.stages, spare=False))
    kind = "alternating ring" if terms.alternate else "ring"
    over = (
        (estimate > cap, f"it costs about {estimate:.2f} USD, its ring over {terms.rule.hours:g} h, over {cap:.2f}")
        if (cap := terms.max_usd) is not None
        else (False, "")
    )
    needs = (
        f"vast boxes a set for an alternating {terms.stages}-stage ring needs" if terms.alternate else "a set needs"
    )
    problems = [
        message
        for failed, message in (
            (
                len(found) < terms.fewest,
                f"{offer_count(len(found))} with an origin AS, under the {terms.fewest} {needs}",
            ),
            (
                not seats,
                f"its sites seat no {kind} of {terms.stages} with no two neighbours on one host or in one network",
            ),
            over,
        )
        if failed
    ]
    return CensusSet(
        locations=list(locations),
        passed={location: sum(pick.offer.location == location for pick in here) for location in locations},
        offers=[pick.offer.offer_id for pick in chosen],
        usd_per_hour=round(sum(pick.offer.usd_per_hour for pick in chosen), 6),
        estimate_usd=round(estimate, 2),
        networks=networks,
        no_origin={
            pick.offer.offer_id: reason
            for pick in chosen
            if isinstance(reason := origins.get(pick.listed_ip, "no answer"), str)
        },
        ring=ring_size(found),
        problems=problems,
    )


def offer_count(count: int) -> str:
    """`count` offers, in words."""
    return f"{count} offer" if count == 1 else f"{count} offers"


def line(census: CensusSet) -> str:
    """The operator's line for one set: the offers that pass, the set a seed would rent, one a cluster, and its price,
    its networks and the offers in none, and whether it qualifies or why it falls short."""
    where = " + ".join(census.locations)
    networks = ", ".join(f"{' / '.join(n.names)} {len(n.offers)}" for n in census.networks) or "none"
    unplaced = f", {offer_count(len(census.no_origin))} with no origin AS" if census.no_origin else ""
    verdict = "qualifies" if not census.problems else f"short: {'; '.join(census.problems)}"
    return (
        f"{where}: the seed's rule passes {offer_count(sum(census.passed.values()))}, {len(census.offers)} in "
        f"distinct clusters at {census.usd_per_hour:.2f} USD/h; "
        f"networks {networks}{unplaced}; at most a ring of {census.ring}, no spare; {verdict}"
    )


def searched(args: argparse.Namespace, deadline: Deadline) -> fleet.Search | None:
    """The offers of `--listing` with the seed's rule against `deadline`, or None for a live search."""
    if args.listing is None:
        return None
    guarded, rule = fleet.offer_terms(args, deadline)
    return fleet.Search(gpus=list(args.gpu), guarded=guarded, rule=rule, offers=listing_offers(args.listing))


def listing_offers(path: Path) -> list[object]:
    """The offers of the listing a plan read and wrote at `path`, which a seed rents from in place of a search, and
    `up`'s and `reproduce`'s last checks read before the seed rents (`up.preflight`). A listing that holds no list of
    offers is refused, as a search's reply is."""
    offers = fleet.read_input(path, object)
    if not isinstance(offers, list):
        message = f"{path} holds a JSON {type(offers).__name__}, not a list of offers; plan the run again"
        raise offer_sets.SeedRefusedError(message)
    return cast("list[object]", offers)


def census_step(args: argparse.Namespace) -> int:
    """Read the offers the seed's search lists, judged by its rule, and for each location set `--set` names record the
    largest set of them a seed there would rent that qualifies, its price and the networks its listed addresses sit in
    (`census_of`), under the run folder's census/ beside the search's listing; nothing is rented. Exit 0 when a set
    qualifies, 1 when none does, when the search lists no offer, or when no listed address has an origin AS, and 2
    when the search's reply is no list of offers (`fleet.search`)."""
    checked_key()
    vast = Vast(cli=found_cli(str(args.vastai)))
    deadline = Deadline.after(args.hours)
    locations = [loc for one in args.set for loc in one]
    search = searched(args, deadline) or fleet.search(args, vast, deadline, locations=locations)
    picks, refused = fleet.passed(search.offers, search.rule)
    names = ", ".join(search.gpus)
    if not search.offers:
        say(
            f"failed: the search listed no {names} offer with {search.rule.min_disk_gb:g} GB of disk to count; check "
            "the --gpu names, or lower --stage-gb"
        )
        return EXIT_FAIL
    origins = origin.lookup([pick.listed_ip for pick in picks], server=args.whois)
    host, port = args.whois
    if picks and not any(isinstance(found, Origin) for found in origins.values()):
        reason = next(iter(origins.values()))
        say(
            f"failed: no listed address has an origin AS ({reason}); if the lookup failed, check that {host}:{port} "
            "answers on TCP from here, or name another with --whois"
        )
        return EXIT_FAIL
    terms = Terms(
        count=args.count,
        fewest=args.fewest,
        stages=args.stages,
        alternate=args.alternate,
        rule=search.rule,
        max_usd=args.max_usd,
    )
    sets = [census_of(picks, locations, terms, origins) for locations in args.set]
    now = datetime.now(UTC)
    stamp = now.strftime(records.TRACE_STAMP)
    listing = records.write(args.run_dir.resolve(), f"{records.CENSUS}/{stamp}-offers.json", search.offers)
    record = Census(
        utc=now.isoformat(),
        gpu_names=search.gpus,
        min_disk_gb=search.rule.min_disk_gb,
        hours=terms.rule.hours,
        max_usd=args.max_usd,
        download_gb=search.rule.download_gb,
        upload_gb=search.rule.upload_gb,
        max_usd_per_download_gb=search.rule.max_usd_per_download_gb,
        min_reliability=search.rule.min_reliability,
        count=args.count,
        fewest=args.fewest,
        stages=args.stages,
        alternate=args.alternate,
        skip_hosts=sorted(args.skip_host),
        whois=f"{host}:{port}",
        listed=len(search.offers),
        listing=listing.name,
        refused=refused,
        sets=sets,
    )
    path = records.write(args.run_dir.resolve(), f"{records.CENSUS}/{stamp}.json", record)
    say(f"the search listed {offer_count(len(search.offers))}; the seed's rule passes {len(picks)}; refused {refused}")
    for one in sets:
        say(line(one))
    say(f"census recorded in {path}")
    if all(one.problems for one in sets):
        say("failed: no location set qualifies; name other location sets, or a higher --max-usd where cost is short")
        return EXIT_FAIL
    return EXIT_PASS
