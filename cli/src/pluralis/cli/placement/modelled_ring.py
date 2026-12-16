"""The ring a plan models before anything rents: each cluster, the offers that share a vast host or a public /24
(`offer_sets.footprint`), at its listing's place or its cloud region's, a hop allowed when its two ends sit in two
clusters and two networks and their round trip predicts at most the bar's hop ceiling (`choice.Bar`), and the ring the
shortest walk of the stages over the allowed hops whose mean meets the bar, at half each hop's predicted round trip,
one place a cluster. A hop's round trip comes from the placement history (`history.rtt_ms`): the two sites' own
measured median, else the line through the distance between their places, raised to the median of the pairs measured
between their two networks where that is higher. Only the ring's own hops are judged, as the ring orders them, so two
clusters the ring doesn't join may sit further apart than the ceiling. A plan's pool, and the seed that rents it, take
the cheapest set of an area's offers, one a cluster, whose clusters seat such a ring by count and by the ring itself
(`Seating`), so the set the seed rents seats what vast's offers there seat.

Precedent: the exact choose (`walk.cheapest`), given no first-token budget, so its rule reduces to the lowest lap
within the bar, one place a cluster; and the plain choice's edge rules
(`choice.crossing`), two networks a hop. Changed: predicted round trips stand in for the measured ones a placement
takes on rented boxes.
"""

import argparse
import itertools
import math
from collections import Counter
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path

from pluralis.cli import names
from pluralis.cli.deadline import Deadline
from pluralis.cli.placement import census, choice, fleet, history, offer_sets, origin, places, walk
from pluralis.cli.placement.history import History
from pluralis.cli.placement.offer_sets import Admits, Pick
from pluralis.cli.placement.places import Place
from pluralis.cli.placement.sites import cloud_nodes, filled, hunted_node, seated
from pluralis.cli.vast import Vast


@dataclass(frozen=True, slots=True, kw_only=True)
class Box:
    """An offer the plan models: its name, its place, its network (a hop's two ends sit in two networks and two
    clusters), its key in the placement history (`history.site_key`) and its cluster in the judging step's map
    (`cluster_name`), of which a ring seats one place, whichever of its offers fills it."""

    name: str
    place: Place
    network: str
    key: str
    cluster: str

    @property
    def end(self) -> history.End:
        """The site as the history's predictor prices one end of a pair."""
        return history.End(site=self.key, place=self.place)

    @property
    def node(self) -> walk.Node:
        """The offer as the exact choose and the count hold it, its cluster one place (`walk.Node.cluster`)."""
        return walk.Node(host=self.cluster, network=self.network, cluster=self.cluster)


def apart(a: Box, b: Box) -> bool:
    """Whether a hop may join `a` and `b`: two clusters in two networks."""
    return a.network != b.network and a.cluster != b.cluster


def rtt_ms(known: History, a: Box, b: Box) -> float:
    """The round trip `known` predicts between the sites `a` and `b` in ms (`history.rtt_ms`)."""
    return history.rtt_ms(known, a.end, b.end)[0]


def ring(boxes: Sequence[Box], stages: int, bar: choice.Bar, known: History) -> tuple[float, tuple[Box, ...]] | None:
    """The shortest modelled ring of `stages` over the sites `boxes`, each hop at the round trip `known` predicts
    (`rtt_ms`), its lap in ms and its sites in ring order, a site once for each place it fills, or None when no ring
    of `stages` meets `bar` with each hop between two hosts and two networks (`walk.cheapest`, with no first-token
    budget)."""
    nodes = {box.name: box.node for box in boxes}
    hops = {
        (a.name, b.name): walk.Hop(rtt_ms=rtt, closing_ms=rtt / 2, wide_ms=rtt / 2)
        for a, b in itertools.permutations(boxes, 2)
        if apart(a, b) and (rtt := rtt_ms(known, a, b)) <= bar.ceiling_ms
    }
    found = walk.cheapest(walk.Pool(nodes=nodes, hops=hops), stages, bar=bar, model_id=None)
    if not isinstance(found, walk.Seated):
        return None
    by_name = {box.name: box for box in boxes}
    return found.lap_ms, tuple(by_name[name] for name in found.order)


def largest(boxes: Sequence[Box], most: int, bar: choice.Bar, known: History) -> int:
    """The most stages, up to `most`, a modelled ring over `boxes` seats within `bar` (`ring`); zero when none does."""
    return next((size for size in range(most, choice.MIN_RING - 1, -1) if ring(boxes, size, bar, known)), 0)


def location_sets(
    picks: Sequence[Pick],
    origins: Mapping[str, origin.Origin | str],
    located: Mapping[str, Place],
    terms: census.Terms,
    bar: choice.Bar,
    known: History,
) -> list[tuple[str, ...]]:
    """The location sets the plan judges: the places joined by hops predicted at most `bar`'s mean (`joined`,
    `Bar.any_ring_ms`), and inside each the locations of its shortest modelled ring of the stages within `bar` over
    every site the rule passes an offer on there (`offered`). A group joined by hops up to the ceiling would chain
    places a continent apart into one pool, whose boxes no ring within the mean seats together."""
    found: set[tuple[str, ...]] = set()
    every = offered(picks, located, origins, located)
    for group in joined(every, located, bar.any_ring_ms, known):
        found.add(group)
        here = offered(picks, group, origins, located)
        if best := ring([box for _, box in here.values()], terms.stages, bar, known):
            found.add(tuple(sorted({here[box.name][0].offer.location for box in best[1]})))
    return sorted(found)


def joined(
    sites: Mapping[str, tuple[Pick, Box]], located: Mapping[str, Place], bar_ms: float, known: History
) -> list[tuple[str, ...]]:
    """The sets of `located`'s locations that chains of hops, each between two of `sites` at two of them on two hosts
    in two networks and predicted at most `bar_ms` (`rtt_ms`), link, each sorted, in order: the places a ring's hops
    can join, each hop within the bar, whatever two of them its hops don't join."""
    group_of = {location: {location} for location in located}
    boxes = [(pick.offer.location, box) for pick, box in sites.values()]
    for (at_a, a), (at_b, b) in itertools.combinations(boxes, 2):
        if group_of[at_a] is not group_of[at_b] and apart(a, b) and rtt_ms(known, a, b) <= bar_ms:
            merged = group_of[at_a] | group_of[at_b]
            for location in merged:
                group_of[location] = merged
    return sorted({tuple(sorted(group)) for group in group_of.values()})


def offered(
    picks: Sequence[Pick],
    locations: Collection[str],
    origins: Mapping[str, origin.Origin | str],
    located: Mapping[str, Place],
) -> dict[str, tuple[Pick, Box]]:
    """Every offer the rule passes at `locations`, by its id, as a modelled box in its cluster (`cluster_name`): at its
    listing's place, in its listed address's network (`network_of`), each its own, since which of a cluster's offers
    fills its one place decides which hops a ring has; an offer whose address has no origin is left out, and so joins
    no two others into one cluster, each cluster in the map of the offers kept (`offer_sets.clusters_of`). Its key in
    the history is its host's and its address's AS number's (`history.site_key`)."""
    here = [pick for pick in picks if pick.offer.location in locations]
    networks = census.networks_of(here, origins)
    kept = [
        (pick, announced, network)
        for pick in sorted(here, key=lambda pick: pick.offer.offer_id)
        if isinstance(announced := origins.get(pick.listed_ip), origin.Origin)
        and (network := network_of(pick, origins, networks))
    ]
    clusters = offer_sets.clusters_of([pick for pick, _, _ in kept])
    found: dict[str, tuple[Pick, Box]] = {}
    for pick, announced, network in kept:
        name, key = str(pick.offer.offer_id), history.vast_site(pick.offer.host_id, announced.asn)
        place, cluster = located[pick.offer.location], cluster_name(offer_sets.footprint(pick, clusters))
        found[name] = (pick, Box(name=name, place=place, network=network, key=key, cluster=cluster))
    return found


def cluster_name(keys: Collection[str]) -> str:
    """The name of the cluster whose keys a step's map holds (`offer_sets.footprint`), its keys in order."""
    return "/".join(sorted(keys))


def network_of(
    pick: Pick, origins: Mapping[str, origin.Origin | str], networks: Sequence[census.CensusNetwork]
) -> str:
    """The network a set's pick sits in: its cloud when its listed address is on a cloud's AS, else its census
    network by position, and none ("") when its address has no origin."""
    found = origins.get(pick.listed_ip)
    if isinstance(found, origin.Origin) and found.cloud is not None:
        return found.cloud
    return next((f"vast {at}" for at, net in enumerate(networks) if pick.offer.offer_id in net.offers), "")


# why: what a ring needs of a cluster: its place, its network and what the history tells it apart by
# (`history.measured_as`), since two clusters alike in these are alike to a ring
type Kind = tuple[Place, str, str | None]


@dataclass(frozen=True, slots=True)
class Seating:
    """Which rings a set of an area's offers seats within a bar: each offer the rule passes there by offer id, as the
    cluster it stands in (`offered`), one whose address has no origin left out, the map of those offers (`clusters`,
    `offer_sets.clusters_of`), the bar and the history each hop's round trip is predicted from. A set is judged in
    the map of the step that judges it, passed with it, never one a pick carries, and nothing judged is kept, since
    two sets of alike boxes seat differently once their clusters differ."""

    boxes: Mapping[int, Box]
    clusters: offer_sets.Clusters
    bar: choice.Bar
    known: History

    @classmethod
    def of(
        cls,
        picks: Sequence[Pick],
        locations: Collection[str],
        origins: Mapping[str, origin.Origin | str],
        located: Mapping[str, Place],
        bar: choice.Bar,
        known: History,
    ) -> "Seating":
        here = offered(picks, locations, origins, located)
        clusters = offer_sets.clusters_of([pick for pick, _ in here.values()])
        return cls({pick.offer.offer_id: box for pick, box in here.values()}, clusters, bar, known)

    def most(self, stages: int) -> int:
        """The most stages, up to `stages`, a ring over every offer here seats, one a cluster (`largest`); zero when
        none does."""
        return largest(list(self.boxes.values()), stages, self.bar, self.known)

    def admitting(self, stages: int, *, spare: bool = False) -> Admits | None:
        """The rule a pool of these offers is chosen by (`offer_sets.cheapest_set`): a set whose sites seat a ring of
        `stages` and, with `spare`, its spare, and why a set's sites seat none; none under MIN_RING stages, which no
        ring holds, so the census of an area whose sites seat no ring takes its cheapest set and says why it falls
        short."""
        if stages < choice.MIN_RING:
            return None
        why = partial(self.unseated, stages=stages, spare=spare)
        return Admits(partial(self.admits, stages=stages, spare=spare), self.kind, why, frozenset(self.boxes))

    def unseated(
        self, picks: Sequence[Pick], clusters: offer_sets.Clusters, *, stages: int, spare: bool = False
    ) -> str | None:
        """Why `picks`' sites, in the map `clusters`, seat no modelled ring of `stages`, and with `spare` its spare,
        within the bar (`seats`), None when they do."""
        if self.seats(self.sites_of(picks, clusters), stages, spare=spare):
            return None
        ring = f"{stages}-stage ring{' and its spare' if spare else ''}"
        return f"seat no {ring} within {self.bar}, each hop between two hosts and two networks"

    def kind(self, pick: Pick) -> Kind | None:
        """What of `pick`'s site the rules read (`Kind`), None for an offer left out."""
        box = self.boxes.get(pick.offer.offer_id)
        return self.kind_of(box) if box else None

    def admits(
        self,
        chosen: Sequence[Pick],
        left: Sequence[Pick],
        need: int,
        clusters: offer_sets.Clusters,
        *,
        stages: int,
        spare: bool = False,
    ) -> bool:
        """Whether `chosen`'s sites, in the map `clusters`, seat a ring of `stages` and, with `spare`, its spare
        (`seats`); with `need` more to come from `left`, whether their places could still fill one by count, each
        network held to half the ring (`filled`), which the host, hop and spare rules only narrow."""
        sites = self.sites_of(chosen, clusters)
        if not need:
            return self.seats(sites, stages, spare=spare)
        half, held = stages // 2, Counter[str]()
        for box in sites:
            held[box.network] += 1
        taken = {box.cluster for box in sites}
        more = [box for box in self.sites_of(left, clusters) if box.cluster not in taken]
        room = Counter[str]()
        for box in more:
            room[box.network] += 1
        fits = sum(min(count, max(0, half - held[network])) for network, count in room.items())
        best = min(len({box.cluster for box in more}), need)
        return sum(min(count, half) for count in held.values()) + min(best, fits) >= stages

    def seats(self, sites: Sequence[Box], stages: int, *, spare: bool = False) -> bool:
        """Whether `sites` seat a modelled ring of `stages` and, with `spare`, a spare on a host and in a network apart
        from it, as the seed's verdict counts them (`seated`): by host and network alone when every hop two of them on
        two hosts in two networks could make predicts within the bar's mean and its ceiling, since every ring of such
        hops then meets the bar, else by the ring itself (`ring`) too, once their count can fill it (`filled`)."""
        nodes = [box.node for box in sites]
        near = all(
            rtt_ms(self.known, a, b) <= self.bar.any_ring_ms
            for a, b in itertools.combinations(sites, 2)
            if apart(a, b)
        )
        if near:
            return seated(nodes, stages, spare=spare)
        counted = seated(nodes, stages, spare=True) if spare else filled(nodes, stages) >= stages
        return counted and ring(sites, stages, self.bar, self.known) is not None

    def lap_ms(self, picks: Sequence[Pick], stages: int, clusters: offer_sets.Clusters) -> float:
        """The modelled lap of the shortest ring of `stages` over `picks`' sites, in the map `clusters`, within the bar
        (`ring`); infinite when no such ring exists."""
        found = ring(self.sites_of(picks, clusters), stages, self.bar, self.known)
        return found[0] if found else math.inf

    def kind_of(self, box: Box) -> Kind:
        """What of the cluster `box` the rules read (`Kind`)."""
        return (box.place, box.network, history.measured_as(self.known, box.key))

    def sites_of(self, picks: Sequence[Pick], clusters: offer_sets.Clusters) -> list[Box]:
        """The boxes of `picks`, each once, in their order, those left out passed over, each in its cluster in
        `clusters`, the map of the step judging them, derived over the offers it judges once its own exclusions are
        made (`offer_sets.clusters_of`), as a replacement leaves out the offers vast refused."""
        found = [
            replace(box, cluster=cluster_name(offer_sets.footprint(pick, clusters)))
            for pick in picks
            if (box := self.boxes.get(pick.offer.offer_id)) is not None
        ]
        return list({box.name: box for box in found}.values())


def seed_admits(
    args: argparse.Namespace,
    listed: Sequence[Pick],
    origins: Mapping[str, origin.Origin | str] | None,
    named: Pick | None = None,
) -> Admits | None:
    """The rule a seed chooses its set by over `listed`, the offers its rule passes, its spare as the seed's verdict
    counts it: given the plan's origins (`--origins`), a ring of the seed's stages within its bar over those at its
    `--location`s, its hops predicted from the placement history the plan reads (`history.read`), as the plan chose its
    pool (`Seating.admitting`); without them, sites that with the `named` machine's offer, or with `--machine` a
    cluster of its own standing for the machine before the hunt finds its offer (`sites.hunted_node`), and the seed's
    cloud boxes seat the ring and its spare by host under its alternation (`offer_sets.seats_by_host`), as the check
    judges the boxes rented and choose seats them, or under `--partial`, which rents the most its area holds and grows
    by add until they do, sites each of which counts as add's count counts a box (`grows`). Either way each cluster
    fills one place, as its verdict counts it."""
    spare = not args.no_spare
    if origins is None:
        beside, clouds = [named] if named else [], cloud_nodes(sum(n for _, n in args.cloud), alternate=args.alternate)
        hunted = [hunted_node(alternate=args.alternate)] if args.machine and not named else []
        return offer_sets.seats_by_host(
            listed,
            args.stages,
            spare=spare,
            beside=beside,
            fixed=[*clouds, *hunted],
            alternate=args.alternate,
            grows=args.partial,
        )
    located = {location: place for location in args.location or () if (place := places.place_of(location))}
    seating = Seating.of(listed, located, origins, located, choice.Bar.of(args), history.read(names.state_dir()))
    return seating.admitting(args.stages, spare=spare)


def origins_of(path: Path) -> dict[str, origin.Origin | str]:
    """The origins a plan looked up and wrote at `path`, by listed address: its origin AS, or why it has none; a seed
    reads them to choose its set (`seed_admits`), and `up`'s and `reproduce`'s last checks read them before the seed
    rents (`up.preflight`)."""
    return dict(fleet.read_input(path, list[tuple[str, origin.Origin | str]]))


def read_again(
    args: argparse.Namespace,
    vast: Vast,
    deadline: Deadline,
    metro: str,
    admits: Callable[[Sequence[Pick]], Admits | None],
    listing: list[Pick],
    seen: list[Pick],
) -> fleet.ReadAgain:
    """How a seed reads vast's offers again once vast refuses a pick's offer (`fleet.Picked.read_again`), since the
    listing it planned from may have moved since: a live search under the seed's options against `deadline`, never the
    plan's `--listing`. Once it reads, the offers it passes replace `listing` and join `seen`, the rows the seed's
    record reads a site's free cards and its lowest uplink from (`command._listed`), so the free cards are the ones
    vast lists now and the uplink the lowest any read listed. The rental gets the passing offers in the seed's `metro`
    (`fleet.metro_of`), ranked, beside the previous passing offers whose machines the search sampled through another
    card, which judge the plan alone; the offer and machine ids it listed; and the seed's rule `admits` over those rows
    (`seed_admits`) with its cluster map."""
    locations = args.location or ()

    def again(boxes: Sequence[Pick], previous: Sequence[Pick], gone: Collection[int]) -> offer_sets.Listing:
        search = fleet.search(args, vast, deadline, locations=locations)
        passed = fleet.passed(search.offers, search.rule)[0]
        here = [p for p in passed if fleet.metro_of(p, locations) == metro]

        def seating(boxed: Sequence[Pick], offers: Sequence[Pick]) -> tuple[Admits | None, offer_sets.Clusters]:
            return offer_sets.seating(admits([*boxed, *offers]), boxed, offers)

        read = offer_sets.Listing.read(
            search.offers, here, search.rule, seating, boxes=boxes, previous=previous, gone=gone
        )
        listing[:] = passed
        seen.extend(passed)
        return read

    return again
