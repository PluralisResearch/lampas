"""The site, cluster and network rules the placement steps share: each candidate's site, the cards of one vast host
on one public /24, where a cloud box is a site of its own; its cluster, the candidates that share a vast host, a public
/24 network or a cloud zone, joined transitively, of which a ring seats at most one place; its host, which no hop of a
ring joins to itself; its network, its address's origin keyed as `Origin.network_keys` keys it; which pairs no hop can
join, so the probe and the burst skip them; and whether a set of clusters seats a ring (`seated`), the one rule the
census, the modelled ring, the seed's and add's picks and verdicts and the check judge a set by, the picks, the
verdicts and the check holding each cluster as `cluster_node` does under the seed's alternation, as choose then seats
it. No round trip decides a cluster: two hosts measured near each other on two /24s are two clusters, and the trace
decides whether a hop between them crosses the public internet. The steps that apply them are `placement.command`'s
and `placement.ring_steps`'.

Precedent for `filled`: our earlier count of a listing's places (`seats_by_count`), a necessary count that `seated`
settles with the exact choose (`walk.cheapest`) once a host stands in two networks.
"""

import ipaddress
import itertools
from collections import defaultdict
from collections.abc import Collection, Hashable, Mapping, Sequence
from typing import Final

from pluralis.cli.aws import AWS
from pluralis.cli.placement import alternation, choice, records, walk
from pluralis.cli.placement.records import HostCheck
from pluralis.cli.placement.seed_records import Candidate, Seed
from pluralis.cli.provider import VAST, provider_of

# why: the network the cloud boxes of an alternating ring stand for, beside the vast sites' own
CLOUD: Final = "cloud"
# why: the host a hunt's machine stands on before the hunt finds its offer, apart from every listed one (`hunted_node`)
HUNTED: Final = "the hunted machine"
# why: a hop of the ring `seated` searches for, which no round trip prices, since only hosts and networks bar one
_ANY_HOP: Final = walk.Hop(rtt_ms=0.0, closing_ms=0.0, wide_ms=0.0)
type _Vertex = tuple[str, str]


def filled(found: Sequence[walk.Node], size: int) -> int:
    """How many of a ring's `size` places the sites `found` fill by count: a cluster (`walk.Node.cluster`, a node
    naming none a cluster of its own) at most one place, whatever its nodes' room (`walk.Node.room`), since a ring
    seats one place a cluster, as the exact choose holds it (`walk.clusters_of`); and two neighbours never share a host
    or a network, so a host fills at most min(its sites' room, size // 2) places across its sites and networks, and a
    network at most size // 2: the largest flow from the clusters through their hosts and networks, found by
    augmenting paths one place at a time. The count is necessary for a ring, and `seated` decides whether it
    suffices."""
    half = size // 2
    source, sink = ("source", ""), ("sink", "")
    room: defaultdict[_Vertex, defaultdict[_Vertex, int]] = defaultdict(lambda: defaultdict(int))
    cards: defaultdict[str, int] = defaultdict(int)
    for at, node in enumerate(found):
        cluster = ("cluster", node.cluster or f"node {at}")
        room[source][cluster] = 1
        room[cluster]["host", node.host] = 1
        room["placed", node.host]["network", node.network] += node.room
        room["network", node.network][sink] = half
        cards[node.host] += node.room
    for host, count in cards.items():
        room["host", host]["placed", host] = min(count, half)

    def place(at: _Vertex, seen: set[_Vertex]) -> bool:
        """Move one more place from `at` to the sink along edges with room left, `seen` the vertices passed."""
        if at == sink:
            return True
        seen.add(at)
        for nxt, left in sorted(room[at].items()):
            if left > 0 and nxt not in seen and place(nxt, seen):
                room[at][nxt] -= 1
                room[nxt][at] += 1
                return True
        return False

    count = 0
    while count < size and place(source, set()):
        count += 1
    return count


def cluster_node(cluster: str, *, cloud: bool = False, alternate: bool = False) -> walk.Node:
    """A cluster as the seed's and add's picks, their verdicts and the check hold it (`seated`): one place, on a host
    that stands for its network, since only the choice reads the networks a ring's hops cross. Under `alternate`, as
    choose seats the ring of a seed made with `--alternate` (`choice.alternating`), a cloud box stands in the one
    network the ring's cloud boxes count as (`CLOUD`), since no two of them are neighbours."""
    return walk.Node(host=cluster, network=CLOUD if alternate and cloud else cluster)


def cloud_nodes(count: int, *, alternate: bool) -> list[walk.Node]:
    """`count` cloud boxes, each a cluster of its own, as `cluster_node` holds them."""
    return [cluster_node(f"{CLOUD} {n}", cloud=True, alternate=alternate) for n in range(count)]


def hunted_node(*, alternate: bool) -> walk.Node:
    """The machine a seed's hunt names, before the hunt finds its offer: a cluster of its own, apart from every listed
    one, that fills one place of the ring, as `cluster_node` holds a cluster."""
    return cluster_node(HUNTED, alternate=alternate)


def seated(found: Sequence[walk.Node], size: int, *, spare: bool = False, alternate: bool = False) -> bool:
    """Whether the sites `found` seat a ring of exactly `size` places, each site at most its room, with no two
    neighbours on one host or in one network; with `spare`, beside a box on one of them whose host and network hold no
    place of the ring, since a spare that can stand in for every place sits beside each (`choice.spare`). Under
    `alternate`, for a census that rents no cloud box, the cloud boxes of a ring that seats a vast box between every
    two of them, half of it rounded down, stand beside `found` (`cloud_nodes`). The count (`filled`) settles it when no
    host stands in two networks, since a cycle keeps a network's places apart exactly when they are at most half of it,
    and a host's places then sit in its network's. Otherwise the exact choose (`walk.cheapest`) settles it over every
    hop between two hosts and two networks; a search its guard (`walk.MAX_SOLVES`, `walk.MAX_S`) ends reads as no
    ring."""
    nodes = [*found, *cloud_nodes(size // 2, alternate=True)] if alternate else found
    if not spare:
        return _ring(nodes, size)
    apart = {
        (node.host, node.network): [n for n in nodes if node.host != n.host and node.network != n.network]
        for node in found
    }
    # why: the spare whose host and network take the least room from the ring is the likeliest to leave it seated
    return any(_ring(rest, size) for rest in sorted(apart.values(), key=lambda rest: -sum(n.room for n in rest)))


def _ring(nodes: Sequence[walk.Node], size: int) -> bool:
    """Whether `nodes` seat a ring of exactly `size` (`seated`)."""
    if size < choice.MIN_RING or filled(nodes, size) < size:
        return False
    networks: defaultdict[str, set[str]] = defaultdict(set)
    for node in nodes:
        networks[node.host].add(node.network)
    if all(len(held) == 1 for held in networks.values()):
        return True
    named = {str(at): node for at, node in enumerate(nodes)}
    hops = {
        (a, b): _ANY_HOP
        for a, b in itertools.permutations(named, 2)
        if named[a].host != named[b].host and named[a].network != named[b].network
    }
    found = walk.cheapest(walk.Pool(nodes=named, hops=hops), size, bar=choice.Bar(), model_id=None)
    return isinstance(found, walk.Seated)


def fewest_sites(stages: int, *, alternate: bool = False, spare: bool = False) -> int:
    """The fewest clusters a ring of `stages` stands on, one a place; with `alternate`, the vast boxes an alternating
    ring seats (`alternation.vast_needed`); and with `spare` one more, the spare's, in a cluster that holds no place
    of the ring (`seated`)."""
    return (alternation.vast_needed(stages) if alternate else stages) + spare


def seated_with(found: Sequence[walk.Node], size: int, more: int, *, spare: bool) -> bool:
    """Whether `found` and `more` boxes, each a cluster of its own, seat a ring of `size` and,
    with `spare`, its spare (`seated`), so that `found` lack at most `more` such boxes (`lacking`)."""
    boxes = [walk.Node(host=f"more {n}", network=f"more {n}") for n in range(more)]
    return seated([*found, *boxes], size, spare=spare)


def lacking(found: Sequence[walk.Node], size: int, *, spare: bool) -> int:
    """The fewest more boxes, each a cluster of its own, that complete `found` into clusters that
    seat a ring of `size` and, with `spare`, its spare (`seated_with`); zero when they already do. `size` such boxes
    and one more seat both alone, which bounds the search."""
    return next(n for n in range(size + 2) if seated_with(found, size, n, spare=spare))


def unseated(found: Sequence[walk.Node], size: int, *, spare: bool) -> str | None:
    """Why the clusters `found` seat no ring of `size` or, with `spare`, no spare beside it (`seated`), as the words
    after the boxes a line names; None when they seat both."""
    if not seated(found, size):
        if (places := filled(found, size)) < size:
            return f"fill {places} of the {size}-stage ring's {size} places, one a cluster ({choice.CLUSTER})"
        return f"seat no {size}-stage ring with no two neighbours in one network"
    if spare and not seated(found, size, spare=True):
        return f"seat the {size}-stage ring but no spare in a cluster apart from it"
    return None


def net24(address: str) -> str | None:
    """A public IPv4 address's /24 network, or None for anything else, since a private address says nothing of the
    site."""
    parsed = ipaddress.ip_address(address)
    if parsed.version != 4 or not parsed.is_global:  # noqa: PLR2004  # why: a /24 is an IPv4 prefix
        return None
    return str(ipaddress.ip_network(f"{parsed}/24", strict=False))


def _cloud(candidate: Candidate) -> bool:
    """Whether the candidate is an AWS or GCP box."""
    return candidate.instance_id is not None and provider_of(candidate.instance_id) != VAST


def one_24(a: str, b: str) -> bool:
    """Whether two IPv4 addresses sit in one /24, public or not."""
    first, second = ipaddress.ip_address(a), ipaddress.ip_address(b)
    if first.version != 4 or second.version != 4:  # noqa: PLR2004  # why: a /24 is an IPv4 prefix
        return False
    return ipaddress.ip_network(f"{first}/24", strict=False) == ipaddress.ip_network(f"{second}/24", strict=False)


def listed_site(host_id: int, address: str) -> str | None:
    """The site of vast host `host_id`'s card at `address`, `<host id>@<a.b.c>`, None for an address with no public
    /24."""
    network = net24(address)
    return None if network is None else f"{host_id}@{network.rsplit('.', 1)[0]}"


def site_of(candidate: Candidate) -> str:
    """The candidate's site, `<host id>@<a.b.c>` from its public address, or its listed one before the box answers
    (`listed_site`); its own name for a cloud box, or a vast box whose host or public /24 its records don't give."""
    address = candidate.public_ip or candidate.listed_ip
    site = listed_site(candidate.host_id, address) if candidate.host_id is not None and address is not None else None
    return candidate.name if _cloud(candidate) or site is None else site


def address_of(candidate: Candidate) -> str | None:
    """The public address the candidate stands behind, its own once it answers, else its listing's; None for a box
    whose records give neither."""
    return candidate.public_ip or candidate.listed_ip


def keys_of(*, host_id: int | None, machine_id: int | None, address: str | None, place: str | None) -> set[str]:
    """What puts a box or an offer in one cluster with another (`clusters`): its vast host and machine, the /24 network
    of the public address it stands behind, and a cloud box's place (`cloud_place`), the one rule a listing's offers
    (`offer_sets.Pick.keys`), the boxes rented and a gate's stages are judged by."""
    keys = {f"host {host_id}", f"machine {machine_id}", *([place] if place else [])} - {"host None", "machine None"}
    if address is not None and (network := net24(address)) is not None:
        keys.add(network)
    return keys


def cloud_place(box: str) -> str:
    """The cloud fault domain a cloud box's id (`provider.BoxId`) or a seed's cloud share names: a GCP zone, or an AWS
    region, since an AWS box is rented with no zone named, so no step can tell its zone before it runs."""
    provider, where = box.split(":")[:2]
    return f"{'region' if provider == AWS else 'zone'} {where}"


def cluster_keys(candidate: Candidate) -> set[str]:
    """What puts the candidate in one cluster with another (`keys_of`), from its host, machine and the public address
    it stands behind (`address_of`), and a cloud box's place from its id (`cloud_place`)."""
    cloud = _cloud(candidate)
    return keys_of(
        host_id=None if cloud else candidate.host_id,
        machine_id=None if cloud else candidate.machine_id,
        address=address_of(candidate),
        place=cloud_place(str(candidate.instance_id)) if cloud else None,
    )


def cluster_words(keys: Collection[str]) -> str:
    """A cluster in a user's words, its hosts, /24 networks, zones and regions (`keys_of`), a machine left out since
    its host names it; empty for a cluster with none of them."""
    hosts = sorted((key for key in keys if key.startswith("host ")), key=lambda key: int(key.split()[1]))
    return ", ".join([*hosts, *sorted(key for key in keys if not key.startswith(("host ", "machine ")))])


def joined[K: Hashable](keys: Mapping[K, Collection[str]]) -> dict[K, frozenset[str]]:
    """Each item of `keys`, a box or an offer a step judges, with its cluster's keys: the items that share a vast host
    or machine, a public /24 network or a cloud place (`keys_of`), joined transitively over `keys`' items alone. A
    step passes what it judges once its own exclusions are made (its area, the plan's origins, the rule's refusals and
    the offers vast refused), since an item left out would join two that share nothing, and derives its own map, so no
    step reads a grouping another made over other items (PLACE-51)."""
    root = sites(list(keys), keys)
    held: defaultdict[K, set[str]] = defaultdict(set)
    for item, at in root.items():
        held[at] |= set(keys[item])
    return {item: frozenset(held[at]) for item, at in root.items()}


def clusters(candidates: Sequence[Candidate]) -> dict[str, str]:
    """Each candidate's cluster by its name, in words (`cluster_words`), its own name where they say nothing: the
    candidates that share a vast host, a /24 network or a cloud zone (`cluster_keys`), joined over `candidates` alone
    (`joined`), so pass the boxes being judged. A ring seats at most one place a cluster, since its boxes share one
    site's uplink or one provider's fault domain."""
    found = joined({c.name: cluster_keys(c) for c in candidates})
    return {name: cluster_words(keys) or name for name, keys in found.items()}


def staged(boxes: Sequence[Candidate]) -> dict[str, str]:
    """The cluster of each of a ring's stages, its `boxes`, by the public address it stands behind (`address_of`),
    joined over those boxes alone (`clusters`), as a gate records them (`records.Gate`); a box with no address is left
    out, so the run's label finds nothing that shows it apart."""
    cluster_of = clusters(boxes)
    return {address: cluster_of[box.name] for box in boxes if (address := address_of(box))}


def host_of(candidate: Candidate) -> str:
    """The candidate's host, `host <id>` for a vast box whose records give it, else its own name."""
    return candidate.name if _cloud(candidate) or candidate.host_id is None else f"host {candidate.host_id}"


def sites[K: Hashable](hosts: Sequence[K], keys: Mapping[K, Collection[str]]) -> dict[K, K]:
    """Each host's group: hosts sharing any key (`keys`, by host, such as an address's AS number and organisation) are
    one group, transitively, named by one of its hosts."""
    parent = {host: host for host in hosts}

    def root(host: K) -> K:
        while parent[host] != host:
            parent[host] = parent[parent[host]]
            host = parent[host]
        return host

    first: dict[str, K] = {}
    for host in hosts:
        for key in keys.get(host, ()):
            if key in first:
                parent[root(host)] = root(first[key])
            else:
                first[key] = host
    return {host: root(host) for host in hosts}


def _share(keys: Mapping[str, Collection[str]], a: str, b: str) -> bool:
    return not set(keys.get(a, ())).isdisjoint(keys.get(b, ()))


def barred(a: str, b: str, networks: Mapping[str, Collection[str]], hosts: Mapping[str, Collection[str]]) -> bool:
    """Whether no ring holds a hop between `a` and `b`, whatever they measure: they share a network key (`networks`,
    by box: its address's AS number and organisation), which `choice.crossing` refuses, or a host key (`hosts`, by
    vast box: its machine and host), and no hop joins a host to itself. Only a key both hold counts, since a network
    joined through a third box splits when that box is excluded."""
    return _share(networks, a, b) or _share(hosts, a, b)


def host_keys(held: Seed, names: Collection[str]) -> dict[str, set[str]]:
    """The host keys of each vast candidate among `names`: its machine and its host, either of which two candidates
    share puts them on one host; a cloud box holds none."""
    return {
        c.name: {f"machine {c.machine_id}", f"host {c.host_id}"} - {"machine None", "host None"}
        for c in held.candidates
        if c.name in names and not _cloud(c)
    }


def network_keys(checks: Sequence[HostCheck], names: Collection[str]) -> dict[str, set[str]]:
    """The network keys of each of `names` whose host check holds its address's origin: the AS number and the
    organisation, any one of which two hosts share puts them in one network (`origin.Origin.network_keys`)."""
    return {c.name: c.origin.network_keys() for c in checks if c.origin is not None and c.name in names}


def measured(held: Seed, names: Collection[str]) -> list[str]:
    """The boxes among `names` that probe and burst measure: each but a fill, which takes its scout's measured hops
    (`Candidate.fill_of`)."""
    fills = {c.name for c in held.candidates if c.scout is not None}
    return sorted(name for name in names if name not in fills)


def timed_pairs(reading: records.Reading, held: Seed, names: Collection[str]) -> list[tuple[str, str]]:
    """The pairs among `names` the probe times, fills left out (`measured`), those no rule bars (`barred`), by the
    networks the host check read and the seed's hosts."""
    networks = network_keys(reading.current(records.CHECK, records.Check, held=names).hosts, names)
    hosts = host_keys(held, names)
    return [(a, b) for a, b in itertools.combinations(measured(held, names), 2) if not barred(a, b, networks, hosts)]


def short(held: Seed, names: Collection[str]) -> list[str]:
    """Why the direct boxes `names` of the seed `held` seat no ring of its stages and, unless it names none, a spare
    beside it, under its alternation (`held_sites`, `unseated`), as one problem line; none when they seat both."""
    found = unseated(held_sites(held, names), held.stages, spare=held.spare)
    return [f"the sites of {len(names)} direct candidates {found}"] if found else []


def short_after(held: Seed, names: Collection[str], checked: Collection[str]) -> list[str]:
    """`short` over the direct boxes `names` a measuring step leaves, judged once a box the check found direct
    (`checked`) is no longer among them, refused by that step or an earlier one; none while every one is, since the
    check judged those same boxes."""
    return short(held, names) if set(checked) - set(names) else []


def held_sites(held: Seed, names: Collection[str]) -> list[walk.Node]:
    """The clusters the boxes `names` of the seed `held` stand on, each one place, joined over those boxes alone
    (`clusters`), as `cluster_node` holds them under the seed's alternation (`Seed.alternate`), the rule choose then
    seats them by."""
    boxes = [c for c in held.candidates if c.name in names]
    cluster_of = clusters(boxes)
    cloud = {cluster_of[c.name] for c in boxes if _cloud(c)}
    return [
        cluster_node(cluster, cloud=cluster in cloud, alternate=held.alternate)
        for cluster in dict.fromkeys(cluster_of[c.name] for c in boxes)
    ]
