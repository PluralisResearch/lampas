"""The seed's set of offers: an offer picked for a candidate, what a set of them costs under the offer rule
(`rental.run_cost`) and the run's estimate with it, each box to its own end (`own_end_usd`), the cheapest set of a
metro's offers at most one a cluster that a set's rule admits, which the census takes (`cheapest_set`), each metro's
such set at the largest size any metro holds between two counts, which `fleet.pick_offers` takes (`largest_sets`), why
no metro holds the fewest, the offer that takes a pick's place in the set once vast refuses its create, and the free
cards a search lists on the sites the run holds (`listed_sites`). A site is the cards of one vast host on one public
/24 (`sites.listed_site`); a cluster is the offers that share a host, a machine or a public /24, joined transitively
over the offers a step judges once it has left out every offer it doesn't (`considered`), in the step's own map
(`clusters_of`), of which a ring seats one place, so a set rents one offer a cluster. No pick carries a cluster: each
step looks its offers up in the map it derived.
"""

import math
from collections import defaultdict
from collections.abc import Callable, Collection, Hashable, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from typing import Final, Self, cast

from pluralis.cli.placement.ends import Ends, Priced
from pluralis.cli.placement.seed_records import Candidate, Site
from pluralis.cli.placement.sites import (
    cluster_node,
    joined,
    keys_of,
    lacking,
    listed_site,
    seated_with,
    site_of,
    unseated,
)
from pluralis.cli.placement.walk import Node
from pluralis.cli.provision import SETUP_DOWNLOAD_GB
from pluralis.cli.rental import Offer, OfferRule, listed_location, run_cost

# units: GB. The compressed amd64 image of vast.IMAGE's pinned manifest list, from Docker Hub's tag record of
# nvidia/cuda:13.0.3-devel-ubuntu24.04, which every candidate downloads once
IMAGE_DOWNLOAD_GB: Final = 3.974
# units: GB a candidate may download: its image once and, should the launcher set it up as one of the ring's stages
# (`pluralis.cli.ring_run`), the setup's packages, toolchains and the lock's wheels, which provision's
# SETUP_DOWNLOAD_GB bounds; any candidate can become a stage, so each is priced as one
DOWNLOAD_GB: Final = IMAGE_DOWNLOAD_GB + SETUP_DOWNLOAD_GB
# why: the partial sets the cheapest-set search may open in one metro, about 2 s on a laptop for a hundred offers under
# the seed's host rule; a metro whose offers need more is refused by name, never answered with a set not proven the
# cheapest
SEARCH_NODES: Final = 100_000

# why: a step's cluster map, each offer it judges by offer id with its cluster's keys (`clusters_of`)
type Clusters = Mapping[int, frozenset[str]]


class SeedRefusedError(RuntimeError):
    """No set of offers passes, or the search gave none to judge, so nothing is rented: the reason names the
    shortfall, the spend or the reply, and what the operator can change."""

    def __init__(self, reason: str) -> None:
        super().__init__(f"refused: {reason}")


@dataclass(frozen=True, slots=True, kw_only=True)
class Pick:
    """An offer picked for a candidate, with the address its listing gives, the GPU ids it lists, its offer's id where
    it lists none, and its listed uplink in Mbit/s, None where it gives none."""

    offer: Offer
    listed_ip: str
    gpu_ids: tuple[int, ...] = ()
    uplink_mbit_s: float | None = None

    @property
    def site(self) -> str:
        """The site the offer's card stands on (`site_key`)."""
        return site_key(self.offer.host_id, self.listed_ip)

    @property
    def keys(self) -> frozenset[str]:
        """What puts the offer in one cluster with another: its host, its machine and its address's public /24, by the
        rule a rented box's are judged by (`sites.keys_of`)."""
        offer = self.offer
        return frozenset(
            keys_of(host_id=offer.host_id, machine_id=offer.machine_id, address=self.listed_ip, place=None)
        )

    @classmethod
    def listed(cls, offer: Offer, record: object) -> Self | None:
        """The pick of `offer` as its search record lists it, None when the record lists no address."""
        fields = cast("dict[str, object]", record) if isinstance(record, dict) else {}
        address, ids, up = fields.get("public_ipaddr"), fields.get("gpu_ids"), fields.get("inet_up")
        if not isinstance(address, str):
            return None
        cards = tuple(card for card in cast("list[object]", ids) if type(card) is int) if isinstance(ids, list) else ()
        uplink = float(up) if isinstance(up, int | float) and math.isfinite(up) and up > 0 else None
        return cls(offer=offer, listed_ip=address.strip(), gpu_ids=cards or (offer.offer_id,), uplink_mbit_s=uplink)


@dataclass(frozen=True, slots=True)
class Admits:
    """A rule a set must meet beside its footprints and its price (`modelled_ring.Seating`). `rule(chosen, left,
    need, clusters)` with nothing left to add (`()`, 0) says whether `chosen` is admitted, and with `need` more to add
    from `left` whether any such set could be, so a partial set none could complete is cut, each pick in its cluster
    in `clusters`, the judging step's map (`clusters_of`). The rule reads each pick's `kind` and its cluster alone, so
    two picks of one kind in one cluster are alike to it. `why(picks, clusters)` says why the sites of `picks` seat no
    ring the rule admits, as the words after the sites a line names, None when they do; a rule with no `why` can't
    say. `offers` names, by offer id, the offers the rule judges, None for every one: a set holds no other, since the
    rule can't place it (`considered`)."""

    rule: Callable[[Sequence[Pick], Sequence[Pick], int, Clusters], bool]
    kind: Callable[[Pick], Hashable]
    why: Callable[[Sequence[Pick], Clusters], str | None] | None = None
    offers: frozenset[int] | None = None


def spend_usd(picks: Sequence[Pick], rule: OfferRule) -> float:
    """What the picks cost under `rule`, each at the price its offer rule judged it by (`rental.run_cost`): its
    storage-inclusive hourly price over the rule's hours, and its download and upload prices over what each box
    downloads and sends in them (`fleet.offer_terms`)."""
    return sum(run_cost(pick.offer, rule) for pick in picks)


def own_end_usd(
    picks: Sequence[Pick], rule: OfferRule, ends: Ends, *, held: Sequence[Priced] = (), base_usd: float = 0.0
) -> float:
    """The run's estimate in USD with `picks` rented under `rule`, each box priced to its own end (`ends`): `base_usd`,
    the estimate before them, which prices the boxes `held` as they're given, and the picks' spend (`spend_usd`), less
    what both count past each box's end (`Ends.past_usd`)."""
    picked = [Priced(pick.offer.usd_per_hour, rule.hours) for pick in picks]
    return base_usd + spend_usd(picks, rule) - ends.past_usd([*held, *picked])


def capped(
    picks: Sequence[Pick], where: str, rule: OfferRule, ends: Ends, max_usd: float | None, *, fewer: bool
) -> Callable[..., float]:
    """The price of a set of picks under `rule`, each box to its own end (`own_end_usd`), as the seed checks its set
    against `max_usd`, None for a run with no cap; refused by name when `picks`, the cheapest set in `where`, costs
    more, naming a lower --count only when `fewer`, a smaller set the seed takes, since at its fewest no lower count is
    accepted."""
    price = partial(own_end_usd, rule=rule, ends=ends)
    if max_usd is not None and (cost := price(picks)) > max_usd:
        reason = f"the cheapest {len(picks)} offers in {where!r} cost about {cost:.2f} USD, the rest past the ring "
        reason += f"released after choose, over the {max_usd:.2f} USD ceiling; raise --max-usd, or lower "
        raise SeedRefusedError(reason + ("--count or --hours" if fewer else "--hours"))
    return price


def site_key(host_id: int, address: str) -> str:
    """The site of vast host `host_id`'s card listed at `address`, `<host id>@<a.b.c>` (`sites.listed_site`), or the
    host itself, `host <id>`, where the address has no public /24, since such a listing doesn't say which of the host's
    cards share a site, so a set holds one of them a host."""
    return listed_site(host_id, address) or f"host {host_id}"


def clusters_of(picks: Sequence[Pick]) -> dict[int, frozenset[str]]:
    """The cluster map of `picks`, the offers a step judges once it has left out every offer it doesn't: each by offer
    id with its cluster's keys, the offers among them that share a host, a machine or a public /24 (`Pick.keys`),
    joined over `picks` alone (`sites.joined`), so an offer left out joins none of them."""
    return joined({pick.offer.offer_id: pick.keys for pick in picks})


def considered(picks: Sequence[Pick], admits: Admits | None) -> list[Pick]:
    """The offers of `picks` a set may hold under `admits`, those it judges (`Admits.offers`), so an offer the rule
    can't place, as one whose address has no origin, is no step's to cluster or choose."""
    judged = admits.offers if admits is not None else None
    return [pick for pick in picks if judged is None or pick.offer.offer_id in judged]


def footprint(pick: Pick, clusters: Clusters) -> frozenset[str]:
    """What an offer occupies in a step's map (`clusters_of`), of which a set holds each at most once: its cluster's
    keys, so a set holds one offer a cluster, and none in a cluster that shares a key with a box the run holds."""
    return clusters[pick.offer.offer_id]


def site_uplinks(listed: Sequence[Pick]) -> dict[str, float]:
    """Each site of `listed`, the offers a search passed, with the lowest uplink its offers list in Mbit/s; a site
    whose offers list none is left out."""
    found: dict[str, float] = {}
    for pick in listed:
        if pick.uplink_mbit_s is not None:
            found[pick.site] = min(found.get(pick.site, math.inf), pick.uplink_mbit_s)
    return found


def seats_by_host(
    listed: Sequence[Pick],
    stages: int,
    *,
    spare: bool,
    beside: Sequence[Pick] = (),
    fixed: Sequence[Node] = (),
    alternate: bool = False,
    grows: bool = False,
) -> Admits:
    """The rule a seed that reads no networks, and an add, choose a set by, as the check judges the boxes rented
    (`sites.held_sites`): the set's clusters (`footprint`), each one place, held as `sites.cluster_node` holds one
    under the seed's alternation (`alternate`), beside the clusters of `beside`, each once, and `fixed`, the clusters
    the run holds or the seed's cloud boxes, seat a ring of `stages` and with `spare` its spare (`sites.seated`). With
    `grows`, for a pool that may stay short (`seed --partial`, add), a set of n is admitted once its clusters and the
    others lack none, or at least n fewer, of the boxes in clusters of their own that the others alone lack
    (`sites.lacking`), so each of its boxes counts as one such box, as a pool's shortfall counts it. A partial set is
    cut once its clusters and every cluster left fall short of that, since more clusters never seat less; every offer
    is alike to it, since each fills one place, and the set search holds one offer a cluster (`cheapest_set`). A pick
    of `beside` that `picks` don't hold is one place of its own, since the set search leaves the named machine's
    cluster out of the offers it judges."""

    def found(picks: Sequence[Pick], clusters: Clusters) -> list[Node]:
        own = {pick.offer.offer_id for pick in picks}
        names = {"/".join(sorted(footprint(pick, clusters))) for pick in picks}
        names |= {f"offer {pick.offer.offer_id}" for pick in beside if pick.offer.offer_id not in own}
        names.difference_update(node.host for node in fixed)
        return [*fixed, *(cluster_node(cluster, alternate=alternate) for cluster in sorted(names))]

    short = lacking(found((), {}), stages, spare=spare) if grows else 0

    def rule(chosen: Sequence[Pick], left: Sequence[Pick], need: int, clusters: Clusters) -> bool:
        more = max(0, short - len(chosen) - need)
        return seated_with(found([*chosen, *left], clusters), stages, more, spare=spare)

    def kind(_: Pick) -> Hashable:
        return None

    return Admits(rule, kind, lambda picks, clusters: unseated(found(picks, clusters), stages, spare=spare))


def listed_sites(
    picks: Sequence[Pick],
    held: Sequence[Candidate],
    earlier: Mapping[str, Site],
    *,
    area: Collection[str] | None,
    seen: Sequence[Pick] = (),
) -> dict[str, Site]:
    """Each vast site a box of `held`, the run's candidates, stands on (`sites.site_of`), with its free cards and
    listed uplink: the GPU ids `picks`, the offers the newest search passed, list there, less those any row of an
    offer a box was created on gives, in `picks` or in `seen`, so a rented card stays rented whatever offer a later
    read lists it under, on a site in the search's `area`, every one when None, and else the cards `earlier` recorded;
    and the lowest uplink `picks`, `seen`, the rows every earlier read of the step passed and each box's own, or
    `earlier` give it, since a site's uplink is the lowest any search listed. A candidate with no instance is a place
    the run priced, never a box, so its offer's cards stay free and its site isn't the run's. A site a search covered
    and listed nothing on has no free card, and a site with neither a free card nor an uplink isn't recorded."""
    boxes = [c for c in held if c.instance_id is not None]
    rented = {c.offer_id for c in boxes}
    taken = {card for pick in (*picks, *seen) if pick.offer.offer_id in rented for card in pick.gpu_ids}
    listed: defaultdict[str, list[Pick]] = defaultdict(list)
    for pick in picks:
        if (site := listed_site(pick.offer.host_id, pick.listed_ip)) is not None:
            listed[site].append(pick)
    lowest = site_uplinks(seen)
    found: dict[str, Site] = {}
    for candidate in boxes:
        if (site := site_of(candidate)) == candidate.name or site in found:
            continue
        was, here = earlier.get(site, Site()), listed.get(site, [])
        ups = (was.uplink_mbit_s, lowest.get(site), *(pick.uplink_mbit_s for pick in here))
        uplinks = [up for up in ups if up is not None]
        covered = area is None or candidate.location in area
        cards = sorted({card for pick in here for card in pick.gpu_ids} - taken) if covered else was.cards
        found[site] = Site(cards=cards, uplink_mbit_s=min(uplinks, default=None))
    return {site: listing for site, listing in found.items() if listing != Site()}


def ranked(picks: Sequence[Pick], rule: OfferRule) -> list[Pick]:
    """`picks` cheapest first under `rule` (`spend_usd`), the more reliable host first at one price, then the lower
    offer id."""
    return sorted(picks, key=lambda p: (spend_usd([p], rule), -p.offer.reliability, p.offer.offer_id))


def seating(admits: Admits | None, boxes: Sequence[Pick], offers: Sequence[Pick]) -> tuple[Admits | None, Clusters]:
    """The rule and the cluster map for a seed: boxes as created beside every offer the rule can place."""
    return admits, clusters_of([*boxes, *considered(offers, admits)])


@dataclass(frozen=True, slots=True)
class Listing:
    """The last good read: its ranked passing offers, including rows vouched for by a sibling card, all the offer
    and machine ids it listed before refusals, the seating rule and its map over the rows the read can place."""

    passing: tuple[Pick, ...]
    offers: frozenset[int]
    machines: frozenset[int]
    admits: Admits | None
    clusters: Clusters

    @classmethod
    def read(
        cls,
        records: Sequence[object],
        passing: Sequence[Pick],
        rule: OfferRule,
        seating: Callable[[Sequence[Pick], Sequence[Pick]], tuple[Admits | None, Clusters]],
        *,
        boxes: Sequence[Pick] = (),
        previous: Sequence[Pick] = (),
        gone: Collection[int] = (),
    ) -> Self:
        """Keep a previous passing row only while this read samples another card of its machine. A listed offer
        takes this read's judgement. The seating rule sees boxes at their created rows and every other offer the
        read passes or vouches for. Only rows it can place, and the boxes, join its cluster map."""
        rows = [cast("dict[str, object]", row) for row in records if isinstance(row, dict)]

        def ids(key: str) -> frozenset[int]:
            return frozenset(value for row in rows if type(value := row.get(key)) is int)

        offers, machines = ids("id"), ids("machine_id")
        vouched = [p for p in previous if p.offer.offer_id not in offers and p.offer.machine_id in machines]
        order = tuple(ranked([p for p in (*passing, *vouched) if p.offer.offer_id not in gone], rule))
        rented = {p.offer.offer_id for p in boxes}
        others = [p for p in order if p.offer.offer_id not in rented]
        return cls(order, offers, machines, *seating(boxes, others))


def refills(
    places: Sequence[int],
    passing: Sequence[Pick],
    kept: Mapping[int, Pick],
    clusters: Clusters,
    occupied: frozenset[str],
    within_cap: Callable[[Sequence[Pick]], bool],
    admits: Admits | None,
) -> list[Pick] | None:
    """Fill as many of the open places as possible, the first affordable, admitted combination in the listing's
    ranked order. Each refill occupies one free cluster in the whole read's map. A single place therefore takes
    the cheapest offer that can seat the ring with the kept picks and fit the ceiling. None means the search
    for several places reached the initial set search's bound before it could decide."""
    free = [p for p in passing if p.offer.offer_id in clusters and footprint(p, clusters).isdisjoint(occupied)]
    opened = 0

    def complete(chosen: list[Pick], left: Sequence[Pick], need: int) -> list[Pick] | None:
        nonlocal opened
        opened += 1
        slots = dict(kept)
        slots.update(zip(places[: len(chosen)], chosen, strict=True))
        whole = [slots[at] for at in sorted(slots)]
        if not within_cap(whole) or (admits is not None and not admits.rule(whole, left, need, clusters)):
            return None
        if not need:
            return chosen
        if _room([footprint(p, clusters) for p in left]) < need:
            return None
        for index, pick in enumerate(left[: len(left) - need + 1]):
            if opened >= SEARCH_NODES:
                break
            room = (
                [p for p in left[index + 1 :] if footprint(p, clusters) != footprint(pick, clusters)]
                if need > 1
                else []
            )
            if (filled := complete([*chosen, pick], room, need - 1)) is not None:
                return filled
        return None

    if len(places) == 1:
        singles = (complete([row], (), 0) for row in free)
        return next((filled for filled in singles if filled is not None), list[Pick]())
    for size in range(min(len(places), _room([footprint(p, clusters) for p in free])), 0, -1):
        if (filled := complete([], free, size)) is not None:
            return filled
        if opened >= SEARCH_NODES:
            return None
    return []


def area_records(records: Sequence[object], area: Collection[str], named: Pick | None) -> tuple[list[object], int]:
    """The records a refused seed counts as its area's (`shortfall`), and how many lie outside it, each placed by its
    own `geolocation` whether or not its offer can be read, so the rule counts an unreadable one malformed only where
    vast lists it, the field read as the offer reads it (`rental.listed_location`), so one that isn't text places its
    record nowhere. With no area named every record is the area's; the named machine's own offer, which the set
    already holds, is counted in neither."""
    fields = [cast("dict[str, object]", record) if isinstance(record, dict) else {} for record in records]
    own = [named is not None and one.get("id") == named.offer.offer_id for one in fields]
    here = [
        record
        for record, mine in zip(records, own, strict=True)
        if not mine and (not area or listed_location(record) in area)
    ]
    return here, len(records) - len(here) - sum(own)


def shortfall(  # noqa: PLR0913  # why: the set asked for, where, the offers apart, each count it says, the rule
    need: int,
    where: str,
    metros: Mapping[str, Sequence[Pick]],
    clusters: Clusters,
    named: Pick | None,
    passing: Sequence[Pick],
    refused: Mapping[str, int],
    *,
    listed: int,
    outside: int,
    admits: Admits | None = None,
) -> str:
    """Why no `need` offers `where` sit in distinct clusters that the seed's rule `admits`, in the seed's one line:
    once a metro holds `need` clusters apart, why the rule admits none of their sets (`_unadmitted`); else how many of
    the `listed` offers there pass the rule (`passing`), how many each criterion passed over (`refused`), how many of
    those passing the rule can't place, with no origin AS (`Admits.offers`), how many share the `named` machine's
    cluster, the bound on how many of the rest sit apart (`_room`) when it is what falls short, how many offers lie
    outside the area, and what to change: more --location. A lower --count never helps, since the seed already takes
    as many as sit apart down to the fewest its parse holds --count to, and a set judged whole by its clouds or the
    alternation rule needs its count. `metros` holds the offers left to join, by metro, each in its cluster in the
    step's map (`clusters`), which holds the named machine's too. The bound on those apart is said whenever the
    offers passing number the set, since then it is the clusters, not the listing, that fall short."""
    if (unadmitted := _unadmitted(need, where, metros, admits, clusters)) is not None:
        return unadmitted
    apart = sum(len(picks) for picks in metros.values())
    reasons = ", ".join(f"{n} {why}" for why, n in sorted(refused.items(), key=lambda item: (-item[1], item[0])))
    room = max((_room([footprint(pick, clusters) for pick in picks]) for picks in metros.values()), default=0)
    judged = admits.offers if admits is not None else None
    unplaced = 0 if judged is None else sum(pick.offer.offer_id not in judged for pick in passing)
    taken = footprint(named, clusters) if named else frozenset[str]()
    beside = sum(not pick.keys.isdisjoint(taken) for pick in passing)
    return (
        f"no {need} offers {where} sit in distinct clusters: {len(passing)} of {listed} listed "
        + ("passes" if len(passing) == 1 else "pass")
        + " the rule"
        + (f" ({reasons})" if reasons else "")
        + (f", {unplaced} of them with no origin AS" if unplaced else "")
        + (f", {beside} of them in the named machine's cluster" if beside else "")
        + (
            f", but at most {room} of {f'the other {apart}' if beside or unplaced else 'them'} sit apart"
            if len(passing) >= need > room
            else ""
        )
        + (f", and {outside} more {'lies' if outside == 1 else 'lie'} outside it" if outside else "")
        + "; name more --location"
    )


def _unadmitted(
    need: int, where: str, metros: Mapping[str, Sequence[Pick]], admits: Admits | None, clusters: Clusters
) -> str | None:
    """Why `admits` admits no `need` offers `where` though a metro holds `need` clusters apart: once every cluster of
    one such metro seats the ring, a larger count would; otherwise the metro with the most clusters, its hosts and why
    they seat none (`Admits.why`), since more clusters are what can seat it. None when no metro holds `need` clusters
    apart, or the rule can't say why."""
    sites = {metro: _room([footprint(pick, clusters) for pick in picks]) for metro, picks in metros.items()}
    roomy = {metro: picks for metro, picks in metros.items() if sites[metro] >= need}
    if admits is None or admits.why is None or not roomy:
        return None
    reasons = {metro: admits.why(picks, clusters) for metro, picks in roomy.items()}
    if seated_by := [metro for metro, why in reasons.items() if why is None]:
        metro = seated_by[0]
        return (
            f"no {need} offers {where} seat the ring, though the {sites[metro]} clusters in {metro!r} do; "
            "raise --count"
        )
    metro = max(roomy, key=lambda name: (sites[name], name))
    hosts = len({pick.offer.host_id for pick in roomy[metro]})
    return (
        f"no {need} offers {where} seat the ring: the {sites[metro]} clusters in {metro!r} stand on {hosts} "
        f"host{'' if hosts == 1 else 's'} and {reasons[metro]}; name more --location"
    )


def _room(footprints: Sequence[frozenset[str]]) -> int:
    """The most of these offers one set could take: each offer it takes holds a footprint of its own, so the distinct
    footprints, exactly the clusters in the step's map (`clusters_of`)."""
    return len(set(footprints))


def _blocks(keys: Sequence[frozenset[str]]) -> list[int]:
    """Which offers share a site with each, as bits by position: bit j of entry i is set when a set holding offer j
    can't take offer i."""
    return [
        sum(1 << j for j, other in enumerate(keys) if j != i and not own.isdisjoint(other))
        for i, own in enumerate(keys)
    ]


def _undominated(
    order: Sequence[Pick], kind: Callable[[Pick], Hashable], keys: Sequence[frozenset[str]]
) -> list[Pick]:
    """`order` less every offer an earlier one of its kind dominates: one that shares a footprint with it and with
    no offer it doesn't, as a site's cheapest offer dominates its other offers. The
    earlier offer can take the later one's place in any set, which stays apart, admitted and no dearer, so the
    cheapest set found first never holds the later one (`cheapest_set`)."""
    blocks = _blocks(keys)
    kinds = [kind(pick) for pick in order]
    # why: the only offer the earlier one blocks and the later one doesn't is then the later one itself
    return [
        pick
        for later, pick in enumerate(order)
        if not any(
            kinds[earlier] == kinds[later] and (blocks[earlier] & ~blocks[later]) == 1 << later
            for earlier in range(later)
        )
    ]


def cheapest_set(
    picks: Sequence[Pick], count: int, rule: OfferRule, *, admits: Admits | None = None, budget: int = SEARCH_NODES
) -> list[Pick] | None:
    """The `count` offers at most one a cluster (`footprint`), in the map of the offers it judges (`considered`,
    `clusters_of`), that cost least under `rule` and that `admits` admits, or
    None when no such set exists. Branch and bound over the offers cheapest first finds it exactly. A partial set is
    cut once the offers left that conflict with none of its own have too little room to fill it (`_room`), or `admits`
    says none of them completes it, so a metro that cannot hold the set is refused at once, and once its spend plus the
    cheapest of those offers reaches the best set found, since the order is by cost and no later branch can do better.
    Offers of one kind are alike to `admits`, so the search takes them cheapest first: it leaves out each offer an
    earlier one of its kind dominates (`_undominated`), as a site's other offers beside its cheapest, and cuts a
    partial set that passed over an offer for a dearer one of its kind unless a footprint it holds or may still take
    rules the passed offer out. Either way the cheaper offer could take the dearer one's place, the set staying
    admitted and no dearer, so the first set found never holds the dearer one, and the search walks the kinds' counts
    rather than every choice among alike offers. At one spend the set found first is kept, so the more reliable host
    and then the lower offer id win a tie. Past `budget` partial sets the search is refused by name, never answered
    with a set it has not proven the cheapest."""
    order = ranked(considered(picks, admits), rule)
    clusters = clusters_of(order)
    if admits is not None:
        order = _undominated(order, admits.kind, [footprint(pick, clusters) for pick in order])
    costs = [spend_usd([pick], rule) for pick in order]
    keys = [footprint(pick, clusters) for pick in order]
    kinds = [admits.kind(pick) for pick in order] if admits else []
    blocks = _blocks(keys) if admits else []
    best: tuple[float, tuple[int, ...]] | None = None
    opened = 0

    def alike_cheapest_first(chosen: tuple[int, ...], left: Sequence[int], passed: Sequence[int]) -> bool:
        """Whether each offer passed over for a dearer one of its kind in `chosen` is ruled out by a footprint of
        `chosen` or of an offer `left`."""
        reach = sum(1 << index for index in (*chosen, *left))
        latest = {kinds[index]: index for index in chosen}
        return all(latest.get(kinds[index], -1) < index or blocks[index] & reach for index in passed)

    def search(
        start: int, chosen: tuple[int, ...], taken: frozenset[str], spent: float, passed: tuple[int, ...]
    ) -> None:
        nonlocal best, opened
        opened += 1
        if opened > budget:
            where = order[0].offer.location
            message = (
                f"the search for {count} of {len(picks)} offers in {where!r} passed {budget:,} partial sets; name "
                "fewer --location, or lower --count"
            )
            raise SeedRefusedError(message)
        if len(chosen) == count:
            if admits is None or (
                alike_cheapest_first(chosen, (), passed)
                and admits.rule([order[index] for index in chosen], (), 0, clusters)
            ):
                best = (spent, chosen) if best is None or spent < best[0] else best
            return
        need = count - len(chosen)
        left = [index for index in range(start, len(order)) if keys[index].isdisjoint(taken)]
        if _room([keys[index] for index in left]) < need:
            return
        if admits is not None and not (
            alike_cheapest_first(chosen, left, passed)
            and admits.rule([order[i] for i in chosen], [order[i] for i in left], need, clusters)
        ):
            return
        for at, index in enumerate(left[: len(left) - need + 1]):
            if best is not None and spent + sum(costs[i] for i in left[at : at + need]) >= best[0]:
                return
            search(index + 1, (*chosen, index), taken | keys[index], spent + costs[index], (*passed, *left[:at]))

    search(0, (), frozenset(), 0.0, ())
    return [order[index] for index in best[1]] if best else None


def largest_sets(
    metros: Mapping[str, Sequence[Pick]], most: int, fewest: int, rule: OfferRule, admits: Admits | None = None
) -> dict[str, list[Pick]]:
    """Each metro's cheapest set `admits` admits (`cheapest_set`), by metro, at the largest size from `most` down to
    `fewest` that any metro holds, as the census sizes a set (`census.census_of`); empty when none holds `fewest`."""
    for size in range(most, fewest - 1, -1):
        found = {metro: cheapest_set(picks, size, rule, admits=admits) for metro, picks in metros.items()}
        if held := {metro: picked for metro, picked in found.items() if picked is not None}:
            return held
    return {}
