"""The probe classifies a box behind each emulated network into that network's class, run end to end as placement's
classify step will run it on the box: the route tool finds the box's source address toward responder A, the device the
kernel's route from it leaves through and the first hops, in the box's own namespace; the probe binds that address on
the stage's port, asks the responders, and is dialled back from responder C when it asks; and the contracts package
decodes the report it writes. The responders are dedicated `probe serve` processes on machines of the emulated
internet, the multi-party release's shape; a candidate that answers others from its own stage socket while it probes,
the single-party release's, is NETCLASS-7's test over loopback.

The routers' rules are our network-classes spikes': an endpoint-independent mapping is the full-cone map patchbay gives
for Iroh's holepunching, in front of the port-restricted or address-restricted filter; a symmetric NAT is `masquerade
random`. Every router has a prerouting nat chain, even an empty one, since without it a packet for its outside address
goes to its own input chain and never reaches the box. Every expected class, address and port below was worked out by
hand from the topology.
"""

from collections.abc import Callable
from dataclasses import dataclass

import pytest

from pluralis.contracts.probe_report import (
    AdvertisedUnreachable,
    CarrierNat,
    Class,
    DialBackKind,
    EndpointIndependentNat,
    InterfaceKind,
    NoQualifyingPath,
    OnlyResponderSilent,
    ProbeReport,
    Reachable,
    SilentResponder,
    SymmetricNat,
    UdpBlocked,
    Vpn,
)
from pluralis.testing import netns
from pluralis.testing.netns import INTERNET, Lab, Network, ProbeRun

# why: the internet's machines, each in both families: A, B and C serve, D and E never start
MACHINES = {
    "a": ("11.0.0.10", "2a00:11::10"),
    "b": ("11.0.0.11", "2a00:11::11"),
    "c": ("11.0.0.12", "2a00:11::12"),
    "d": ("11.0.0.13", "2a00:11::13"),
    "e": ("11.0.0.14", "2a00:11::14"),
}
SERVING = ("a", "b", "c")
RESPONDER_PORT = 4433
STAGE_PORT = 7000
FORWARDED_PORT = 41000
BOX, BOX2 = "box", "box2"
ROUTER = "r"
# why: a WireGuard peer's public key and endpoint, any 32 bytes and an address no machine holds, so the tunnel has a
# far end that never answers; with no peer the device refuses every send (ENOKEY), and traceroute stops at its first
WIREGUARD_PEER = "AQIDBAUGBwgJCgsMDQ4PEBESExQVFhcYGRobHB0eHyA="
WIREGUARD_ENDPOINT = "11.0.0.99:51820"

NAT = """
table ip nat {{
    chain prerouting {{
        type nat hook prerouting priority dstnat; policy accept;
{prerouting}
    }}
    chain postrouting {{
        type nat hook postrouting priority srcnat; policy accept;
{postrouting}
    }}
}}
"""
FULLCONE = """
table ip nat {{
    map fullcone {{
        type inet_service : ipv4_addr . inet_service
        flags dynamic,timeout
        timeout 300s
        size 65536
    }}
    chain prerouting {{
        type nat hook prerouting priority dstnat; policy accept;
        iif "ix" meta l4proto udp dnat to udp dport map @fullcone
    }}
    chain postrouting {{
        type nat hook postrouting priority srcnat; policy accept;
        oif "ix" meta l4proto udp update @fullcone {{ udp sport timeout 300s : ip saddr . udp sport }}
        oif "ix" snat to {outside}
    }}
}}
"""
PORT_RESTRICTED = """
table ip filter {
    chain forward {
        type filter hook forward priority filter; policy accept;
        iif "ix" ct state established,related accept
        iif "ix" drop
    }
}
"""
ADDRESS_RESTRICTED = """
table ip filter {
    set contacted { type ipv4_addr; flags dynamic,timeout; timeout 300s; }
    chain forward {
        type filter hook forward priority filter; policy accept;
        oif "ix" update @contacted { ip daddr timeout 300s }
        iif "ix" ct state established,related accept
        iif "ix" ip saddr @contacted accept
        iif "ix" drop
    }
}
"""
# why: a port forward's filter, as Docker's for a mapped port: the flows the box began, and the forwarded port's
UNSOLICITED_TO_THE_FORWARD = """
table ip filter {
    chain forward {
        type filter hook forward priority filter; policy accept;
        iif "ix" ct state established,related accept
        iif "ix" ct status dnat accept
        iif "ix" drop
    }
}
"""
UDP_DROPPED = """
table ip filter {
    chain forward {
        type filter hook forward priority filter; policy accept;
        meta l4proto udp drop
    }
}
"""


def eim(outside: str) -> str:
    """The endpoint-independent mapping to `outside`, in front of the port-restricted filter."""
    return FULLCONE.format(outside=outside) + PORT_RESTRICTED


def forward_to(port: int, *, rewrite_source: bool = False) -> str:
    """The forward of the router's FORWARDED_PORT to the box's `port`, with the box's flows out through `snat`; with
    `rewrite_source`, every forwarded packet reaches the box from the router's inside address, as a userland proxy
    makes it."""
    # why: oifname, matched by name per packet, since the inside link lan is made after the rules load
    inside = '        oifname "lan" masquerade\n' if rewrite_source else ""
    nat = NAT.format(
        prerouting=f'        iif "ix" udp dport {FORWARDED_PORT} dnat to 192.168.1.2:{port}',
        postrouting=f'        oif "ix" snat to 11.0.0.2\n{inside}',
    )
    return nat + UNSOLICITED_TO_THE_FORWARD


def internet_router(network: Network, name: str, rules: str, *outside: str) -> None:
    """A router on the internet's bridge at `outside`, routing under `rules`, its inside link `lan` made by `below`."""
    network.add(name)
    netns.attach(network, name, "ix", *outside)
    network.forward(name)
    network.rules(name, rules)


def below(network: Network, upstream: str, inside: str, space: str, interface: str = "eth0") -> None:
    """The namespace `space` on `upstream`'s inside link, the subnet `inside` (x.y.z/24): `upstream` at .1, `space`
    at .2 through `interface`, its gateway `upstream`."""
    network.add(space)
    network.link(upstream, "lan", space, interface)
    network.address(upstream, "lan", f"{inside}.1/24")
    network.address(space, interface, f"{inside}.2/24")
    network.ip(space, "route", "add", "default", "via", f"{inside}.1")


def inner_router(network: Network, upstream: str, inside: str, name: str, rules: str) -> None:
    """A router on `upstream`'s inside link `inside`, routing under `rules`."""
    below(network, upstream, inside, name, "ix")
    network.forward(name)
    network.rules(name, rules)


def home(rules: str) -> Callable[[Network], None]:
    """A box at 192.168.1.2 behind one router at 11.0.0.2 under `rules`."""

    def build(network: Network) -> None:
        internet_router(network, ROUTER, rules, "11.0.0.2")
        below(network, ROUTER, "192.168.1", BOX)

    return build


def public(address: str) -> Callable[[Network], None]:
    """A box that holds `address`, on the internet's bridge."""
    return lambda network: netns.machine(network, BOX, address)


def public_second_on_its_interface(network: Network) -> None:
    """A box on the internet's bridge that holds 11.0.0.20 and, second on eth0, 11.0.0.21, which its routes name as
    their source, as an address a provider adds to a box is."""
    netns.machine(network, BOX, "11.0.0.20")
    network.address(BOX, "eth0", "11.0.0.21/24")
    network.ip(BOX, "route", "replace", "11.0.0.0/24", "dev", "eth0", "src", "11.0.0.21")
    network.ip(BOX, "route", "replace", "default", "via", netns.GATEWAY_V4, "src", "11.0.0.21")


def firewalled(network: Network) -> None:
    """A box that holds the global 11.0.2.2 behind a router that routes, with no NAT, and drops unsolicited inbound
    UDP, as a home router's IPv6 firewall does."""
    internet_router(network, ROUTER, PORT_RESTRICTED, "11.0.0.2")
    below(network, ROUTER, "11.0.2", BOX)
    network.ip(INTERNET, "route", "add", "11.0.2.0/24", "via", "11.0.0.2")


def two_egress(network: Network) -> None:
    """A box behind a router with two outside addresses, sending to responder A from 11.0.0.2 and elsewhere from
    11.0.0.3."""
    rules = NAT.format(
        prerouting="",
        postrouting='        oif "ix" ip daddr 11.0.0.10 snat to 11.0.0.2\n        oif "ix" snat to 11.0.0.3',
    )
    internet_router(network, ROUTER, rules + PORT_RESTRICTED, "11.0.0.2", "11.0.0.3")
    below(network, ROUTER, "192.168.1", BOX)


def pooled(network: Network) -> None:
    """A box behind a router that maps its flows to a pool of two outside addresses, 11.0.0.2 and 11.0.0.3, without
    `persistent`."""
    rules = NAT.format(prerouting="", postrouting='        oif "ix" snat to 11.0.0.2-11.0.0.3')
    internet_router(network, ROUTER, rules + PORT_RESTRICTED, "11.0.0.2", "11.0.0.3")
    below(network, ROUTER, "192.168.1", BOX)


def carrier_stack(*insides: str) -> Callable[[Network], None]:
    """A box behind one router per subnet in `insides`, outermost first, every router under the endpoint-independent
    rules: the outermost at 11.0.0.2, each inner one at .2 of the subnet above it, the box at .2 of the last."""

    def build(network: Network) -> None:
        internet_router(network, "r0", eim("11.0.0.2"), "11.0.0.2")
        for depth, above in enumerate(insides[:-1], start=1):
            inner_router(network, f"r{depth - 1}", above, f"r{depth}", eim(f"{above}.2"))
        below(network, f"r{len(insides) - 1}", insides[-1], BOX)

    return build


def behind_an_isp_router_in_shared_space(network: Network) -> None:
    """A home router at the public 11.0.1.2, its box behind it, behind an ISP router that routes without NAT and
    answers from 100.64.0.1 on its link to the home router, as an ISP that numbers its routers from the carrier range
    does."""
    network.add("isp")
    netns.attach(network, "isp", "ix", "11.0.0.3")
    network.forward("isp")
    network.ip(INTERNET, "route", "add", "11.0.1.0/24", "via", "11.0.0.3")
    network.add(ROUTER)
    network.link("isp", "lan", ROUTER, "ix")
    network.address("isp", "lan", "100.64.0.1/32")
    network.address(ROUTER, "ix", "11.0.1.2/32")
    network.ip("isp", "route", "add", "11.0.1.2/32", "dev", "lan")
    network.ip(ROUTER, "route", "add", "100.64.0.1/32", "dev", "ix")
    network.ip(ROUTER, "route", "add", "default", "via", "100.64.0.1", "dev", "ix")
    network.forward(ROUTER)
    network.rules(ROUTER, eim("11.0.1.2"))
    below(network, ROUTER, "192.168.1", BOX)


def tun(network: Network, name: str, address: str) -> None:
    """A tun device `name` in the box at `address`, up with no process behind it, as a VPN client's is."""
    network.ip(BOX, "tuntap", "add", "dev", name, "mode", "tun")
    network.address(BOX, name, address)
    network.ip(BOX, "link", "set", name, "up")


def wireguard_in_table_51820(source: str | None = None) -> Callable[[Network], None]:
    """A WireGuard device with one peer for every IPv4 address, whose default route is in table 51820 behind wg-quick's
    two rules, the main table's default left on eth0; with `source`, that route names it as the packets' source, so
    the box sends through wg0 from an address eth0 holds."""

    def build(network: Network) -> None:
        network.ip(BOX, "link", "add", "wg0", "type", "wireguard")
        peer = ("peer", WIREGUARD_PEER, "allowed-ips", "0.0.0.0/0", "endpoint", WIREGUARD_ENDPOINT)
        network.inside(BOX, "wg", "set", "wg0", *peer)
        network.address(BOX, "wg0", "10.66.0.2/32")
        network.ip(BOX, "link", "set", "wg0", "up")
        hint = ("src", source) if source else ()
        network.ip(BOX, "route", "add", "default", "dev", "wg0", *hint, "table", "51820")
        network.ip(BOX, "rule", "add", "not", "fwmark", "51820", "table", "51820")
        network.ip(BOX, "rule", "add", "table", "main", "suppress_prefixlength", "0")

    return build


def wireguard_without_a_peer(network: Network) -> None:
    """A WireGuard device with no peer as the main table's default, which refuses every send with ENOKEY."""
    network.ip(BOX, "link", "add", "wg0", "type", "wireguard")
    network.address(BOX, "wg0", "10.66.0.2/32")
    network.ip(BOX, "link", "set", "wg0", "up")
    network.ip(BOX, "route", "replace", "default", "dev", "wg0")


def tun_in_table_52(network: Network) -> None:
    """A tun device at a tailnet address whose default route is in table 52 behind rule 5270, as Tailscale's exit node
    puts it, the main table's default left on eth0."""
    tun(network, "tailscale0", "100.101.2.3/32")
    network.ip(BOX, "route", "add", "default", "dev", "tailscale0", "table", "52")
    network.ip(BOX, "rule", "add", "table", "52", "priority", "5270")


def tun_with_openvpn_halves(network: Network) -> None:
    """A tun device with OpenVPN's redirect-gateway def1 routes, 0.0.0.0/1 and 128.0.0.0/1, beside the main table's
    default on eth0."""
    tun(network, "tun0", "10.8.0.2/24")
    network.ip(BOX, "route", "add", "0.0.0.0/1", "dev", "tun0")
    network.ip(BOX, "route", "add", "128.0.0.0/1", "dev", "tun0")


def tun_as_main_default(network: Network) -> None:
    """A tun device as the main table's default route."""
    tun(network, "tun0", "10.8.0.2/24")
    network.ip(BOX, "route", "replace", "default", "dev", "tun0")


def tunnelled(setup: Callable[[Network], None]) -> Callable[[Network], None]:
    """The box behind the endpoint-independent home router, with a tunnel made by `setup`."""

    def build(network: Network) -> None:
        home(eim("11.0.0.2"))(network)
        setup(network)

    return build


def two_boxes(network: Network) -> None:
    """Two boxes, at 192.168.1.2 and 192.168.1.3, on one switch behind the endpoint-independent home router."""
    internet_router(network, ROUTER, eim("11.0.0.2"), "11.0.0.2")
    network.ip(ROUTER, "link", "add", "lan", "type", "bridge")
    network.ip(ROUTER, "link", "set", "lan", "up")
    network.address(ROUTER, "lan", "192.168.1.1/24")
    for space, address in ((BOX, "192.168.1.2"), (BOX2, "192.168.1.3")):
        network.add(space)
        network.link(space, "eth0", ROUTER, f"p-{space}")
        network.ip(ROUTER, "link", "set", f"p-{space}", "master", "lan")
        network.address(space, "eth0", f"{address}/24")
        network.ip(space, "route", "add", "default", "via", "192.168.1.1")


@dataclass(frozen=True, slots=True, kw_only=True)
class Box:
    """A box to probe: the network it sits in, the responders it asks at once and the spares, the address its
    provider lists for the stage's port, if any, and whether it probes in IPv6."""

    build: Callable[[Network], None]
    responders: tuple[str, ...] = ("a", "b")
    spares: tuple[str, ...] = ()
    listed: str | None = None
    v6: bool = False


def responder(name: str, *, v6: bool) -> str:
    """A machine's responder socket in the family."""
    return netns.socket_address(MACHINES[name][v6], RESPONDER_PORT)


def setting(lab: Lab, box: Box, admitted: tuple[str, ...] = (BOX,)) -> None:
    """The internet with its machines, the box's network, and A, B and C serving the `admitted` roles' ids."""
    netns.internet(lab.network)
    for name, addresses in MACHINES.items():
        netns.machine(lab.network, name, *addresses)
    box.build(lab.network)
    ids = [lab.keys[role][1] for role in admitted]
    for name in SERVING:
        netns.serve(lab.network, name, lab.probe, responder(name, v6=box.v6), lab.keys[name][0], ids)


def probe_from(lab: Lab, space: str, port: int, box: Box) -> ProbeRun:
    """Probe from `space` on `port` as the classify step will: the route tool's way out toward the first responder
    gives the address to bind and the egress interface, its trace the first hops, and C dials back when asked. The
    report is kept under the space's name."""
    toward = MACHINES[box.responders[0]][box.v6]
    way_out = netns.egress(lab.network, space, toward)
    source, interface = way_out.source, way_out.interface
    if source is None or interface is None:
        pytest.fail(f"the route tool found no way out of {space} toward {toward}: {way_out}")
    hops = netns.first_hops(lab.network, space, toward)
    arguments = ["--bind", netns.socket_address(source, port), "--key", str(lab.keys[space][0])]
    arguments += ["--egress-interface", interface]
    for flag, names in (("--responder", box.responders), ("--spare", box.spares)):
        arguments += [word for name in names for word in (flag, f"{lab.keys[name][1]}@{responder(name, v6=box.v6)}")]
    arguments += ["--listed", box.listed] if box.listed else []
    arguments += ["--first-hops", ",".join(hop or "*" for hop in hops)] if hops else []
    report = lab.scratch / f"{space}.report"
    run = netns.run_probe(lab.network, space, lab.probe, arguments, report, dial_back_from="c")
    lab.record(space, run.report)
    return run


def probe_box(lab: Lab, box: Box) -> ProbeRun:
    """The setting of one box, then its probe on the stage's port."""
    setting(lab, box)
    return probe_from(lab, BOX, STAGE_PORT, box)


def dial_back_of(report: ProbeReport) -> tuple[str, DialBackKind, str | None] | None:
    """The dial-back a report holds: its target, which address that is, and the IP it arrived from, None when none
    arrived; None when the probe asked for none."""
    dial_back = report.dial_back
    if dial_back is None:
        return None
    return dial_back.target, dial_back.kind, None if dial_back.source is None else netns.host(dial_back.source)


def observed_ports(report: ProbeReport) -> list[int]:
    """The ports the responders saw the box's socket at, sorted, from those that answered."""
    return sorted(int(seen.observed.rpartition(":")[2]) for seen in report.observations if seen.observed)


NETWORKS = [
    pytest.param(
        Box(build=public("11.0.0.20")),
        Reachable(advertised="11.0.0.20:7000"),
        ("11.0.0.20:7000", DialBackKind.INTERFACE, "11.0.0.12"),
        id="a-public-address-on-the-box",
    ),
    pytest.param(
        Box(build=public("2a00:11::20"), v6=True),
        Reachable(advertised="[2a00:11::20]:7000"),
        ("[2a00:11::20]:7000", DialBackKind.INTERFACE, "2a00:11::12"),
        id="a-public-ipv6-address-on-the-box",
    ),
    pytest.param(
        Box(build=public_second_on_its_interface),
        Reachable(advertised="11.0.0.21:7000"),
        ("11.0.0.21:7000", DialBackKind.INTERFACE, "11.0.0.12"),
        id="a-public-address-second-on-its-interface",
    ),
    pytest.param(
        Box(build=firewalled),
        EndpointIndependentNat(observed="11.0.2.2:7000"),
        ("11.0.2.2:7000", DialBackKind.INTERFACE, None),
        id="a-global-address-behind-a-stateful-firewall",
    ),
    pytest.param(
        Box(build=home(forward_to(STAGE_PORT)), listed="11.0.0.2:41000"),
        Reachable(advertised="11.0.0.2:41000"),
        ("11.0.0.2:41000", DialBackKind.LISTED, "11.0.0.12"),
        id="a-forwarded-port",
    ),
    pytest.param(
        Box(build=home(forward_to(STAGE_PORT + 1)), listed="11.0.0.2:41000"),
        NoQualifyingPath(refusal=AdvertisedUnreachable(advertised="11.0.0.2:41000")),
        ("11.0.0.2:41000", DialBackKind.LISTED, None),
        id="a-forwarded-port-with-nothing-behind-it",
    ),
    pytest.param(
        Box(build=home(forward_to(STAGE_PORT, rewrite_source=True)), listed="11.0.0.2:41000"),
        Reachable(advertised="11.0.0.2:41000"),
        ("11.0.0.2:41000", DialBackKind.LISTED, "192.168.1.1"),
        id="a-rewritten-source",
    ),
    pytest.param(
        Box(build=home(eim("11.0.0.2"))),
        EndpointIndependentNat(observed="11.0.0.2:7000"),
        None,
        id="eim-port-restricted",
    ),
    pytest.param(
        Box(build=home(FULLCONE.format(outside="11.0.0.2") + ADDRESS_RESTRICTED)),
        EndpointIndependentNat(observed="11.0.0.2:7000"),
        None,
        id="eim-address-restricted",
    ),
    pytest.param(Box(build=two_egress), SymmetricNat(observed="11.0.0.2:7000"), None, id="two-egress-addresses"),
    # why: nf_nat picks a flow's pool address by hashing its source with its destination (find_best_ips_proto), which
    # gives 11.0.0.3 toward B and D and 11.0.0.2 toward A, and every later flow from the box's port reuses the first
    # flow's mapping while it is in the pool (find_appropriate_src); so B and D, in either order, then the spare A all
    # see 11.0.0.3:7000, where a router that hashed every flow would show A 11.0.0.2
    pytest.param(
        Box(build=pooled, responders=("b", "d"), spares=("a",)),
        EndpointIndependentNat(observed="11.0.0.3:7000"),
        None,
        id="a-pooled-nat",
    ),
    pytest.param(
        Box(build=home(FULLCONE.format(outside="11.0.0.2") + UDP_DROPPED)),
        NoQualifyingPath(refusal=UdpBlocked()),
        None,
        id="udp-blocked",
    ),
    pytest.param(
        Box(build=home(eim("11.0.0.2")), responders=("a", "d"), spares=("b",)),
        EndpointIndependentNat(observed="11.0.0.2:7000"),
        None,
        id="a-responder-down-and-its-spare-answering",
    ),
    pytest.param(
        Box(build=home(eim("11.0.0.2")), responders=("a", "d"), spares=("e",)),
        NoQualifyingPath(refusal=SilentResponder(responder="11.0.0.13:4433")),
        None,
        id="a-responder-down-and-its-spare-too",
    ),
    pytest.param(
        Box(build=public("11.0.0.20"), responders=("d",), listed="11.0.0.20:7000"),
        NoQualifyingPath(refusal=OnlyResponderSilent(responder="11.0.0.13:4433")),
        None,
        id="the-only-responder-down",
    ),
    pytest.param(
        Box(build=carrier_stack("100.64.1")),
        NoQualifyingPath(refusal=CarrierNat(at="100.64.1.2", hop=None)),
        None,
        id="a-carrier-nat-at-the-boxs-own-address",
    ),
    pytest.param(
        Box(build=carrier_stack("100.64.0", "10.0.0", "192.168.1")),
        NoQualifyingPath(refusal=CarrierNat(at="100.64.0.1", hop=3)),
        None,
        id="a-carrier-nat-at-the-third-hop",
    ),
    pytest.param(
        Box(build=carrier_stack("10.0.0", "192.168.1")),
        EndpointIndependentNat(observed="11.0.0.2:7000"),
        None,
        id="a-carrier-nat-numbered-from-private-space",
    ),
    pytest.param(
        Box(build=behind_an_isp_router_in_shared_space),
        NoQualifyingPath(refusal=CarrierNat(at="100.64.0.1", hop=2)),
        None,
        id="a-home-router-behind-an-isp-router-in-shared-space",
    ),
]


@pytest.mark.assertion("NETCLASS-10")
@pytest.mark.parametrize(("box", "expected", "dial_back"), NETWORKS)
def test_the_probe_classes_each_emulated_network_as_its_rules_predict(
    lab: Lab, box: Box, expected: Class, dial_back: tuple[str, DialBackKind, str | None] | None
):
    """Each network's report holds the class its rules give, and the dial-back where the box has an address to
    advertise: a public address is reachable, dialled back from C, the second address of an interface too when the
    routes name it; a firewalled global address and a carrier NAT numbered from private space class by their mapping;
    a forward is reachable, one to nothing is refused, and one that rewrites the source is reachable from the router's
    inside address; the full-cone map keeps one port at both responders, or at a silent responder's spare, a pool of
    two outside addresses keeps the first flow's, two egress addresses give two IPs, and blocked UDP, silent
    responders and the carrier range refuse, with no dial-back asked.
    A wrong row of the classifier, a mapping the probe misreads, a dial-back's source lost, or a source address or
    interface the route tool gets wrong would each change the class or the dial-back."""
    run = probe_box(lab, box)
    assert run.report.class_ == expected
    assert dial_back_of(run.report) == dial_back


@pytest.mark.assertion("NETCLASS-10")
def test_a_fresh_outside_port_per_flow_classes_as_a_symmetric_nat(lab: Lab):
    """Behind `masquerade random` the two responders see the router's address at the two ports conntrack gave the
    box's two flows, neither the box's own, and the probe classes it a symmetric NAT at A's mapping; a probe that read
    one mapping for both, or a router rule that kept the port, would class it endpoint-independent."""
    random = NAT.format(prerouting="", postrouting='        oif "ix" masquerade random')
    run = probe_box(lab, Box(build=home(random + PORT_RESTRICTED)))
    first = run.report.observations[0].observed
    assert observed_ports(run.report) == netns.mapped_ports(lab.network, ROUTER, "192.168.1.2", STAGE_PORT)
    assert STAGE_PORT not in observed_ports(run.report)
    assert first is not None
    assert netns.host(first) == "11.0.0.2"
    assert run.report.class_ == SymmetricNat(observed=first)


TUNNELS = [
    pytest.param(wireguard_in_table_51820(), "wg0", InterfaceKind.WIREGUARD, "eth0", id="wireguard-in-table-51820"),
    pytest.param(
        wireguard_in_table_51820(source="192.168.1.2"),
        "wg0",
        InterfaceKind.WIREGUARD,
        "eth0",
        id="wireguard-sending-from-eth0s-address",
    ),
    pytest.param(tun_in_table_52, "tailscale0", InterfaceKind.TUN, "eth0", id="tun-in-table-52"),
    pytest.param(tun_with_openvpn_halves, "tun0", InterfaceKind.TUN, "eth0", id="tun-with-openvpns-half-routes"),
    pytest.param(tun_as_main_default, "tun0", InterfaceKind.TUN, "tun0", id="tun-as-the-main-default"),
]


@pytest.mark.assertion("NETCLASS-11")
@pytest.mark.parametrize(("setup", "interface", "kind", "main_default"), TUNNELS)
def test_a_tunnel_any_routing_rule_sends_through_is_the_egress_interface_and_refused(
    lab: Lab, setup: Callable[[Network], None], interface: str, kind: InterfaceKind, main_default: str
):
    """The route tool's way out is the tunnel in every arm, a policy route in table 51820 or 52, one that names eth0's
    address as its source and OpenVPN's half routes included, where the main table's default, which /proc/net/route
    lists, still names eth0 in all but the last; and the probe refuses the box as a VPN with the tunnel's name and its
    kind from sysfs. A way out read from the main table's default route, or taken as the interface that holds the
    source address, would hand the probe eth0 and class the box by its mapping."""
    run = probe_box(lab, Box(build=tunnelled(setup)))
    assert netns.main_default_interface(lab.network, BOX) == main_default
    assert run.report.class_ == NoQualifyingPath(refusal=Vpn(interface=interface, kind=kind))


@pytest.mark.assertion("NETCLASS-10")
def test_a_trace_the_route_tool_cuts_short_fails_the_scenario(lab: Lab):
    """A WireGuard device with no peer refuses every send (ENOKEY), so traceroute exits at its first probe, and the kit
    fails the scenario on the trace's error. Read as a trace with no hops, it would pass the probe no first hops and
    let an arm whose class rests on its hops pass without them."""
    netns.internet(lab.network)
    netns.machine(lab.network, "a", *MACHINES["a"])
    tunnelled(wireguard_without_a_peer)(lab.network)

    with pytest.raises(netns.RouteToolError, match="traceroute exited"):
        netns.first_hops(lab.network, BOX, MACHINES["a"][0])


@pytest.mark.assertion("NETCLASS-12")
def test_two_boxes_behind_one_router_on_two_stage_ports_each_keep_their_own_port(lab: Lab):
    """Two boxes behind one endpoint-independent router, on stage ports 7000 and 7001, each class at the router's
    address and their own port, which is why placement gives boxes that share an observed IP distinct ports."""
    box = Box(build=two_boxes)
    setting(lab, box, admitted=(BOX, BOX2))
    first = probe_from(lab, BOX, STAGE_PORT, box)
    second = probe_from(lab, BOX2, STAGE_PORT + 1, box)
    assert first.report.class_ == EndpointIndependentNat(observed="11.0.0.2:7000")
    assert second.report.class_ == EndpointIndependentNat(observed="11.0.0.2:7001")


@pytest.mark.assertion("NETCLASS-12")
def test_the_second_box_on_one_stage_port_gets_another_outside_port(lab: Lab):
    """Two boxes behind one router on the same stage port: the first keeps 7000, and conntrack gives the second's
    flows other outside ports, since the first's flows already hold 7000 toward the same responders; the responders
    see exactly conntrack's ports. The second box's class follows the ports conntrack chose, so its report is kept
    and its class not asserted."""
    box = Box(build=two_boxes)
    setting(lab, box, admitted=(BOX, BOX2))
    first = probe_from(lab, BOX, STAGE_PORT, box)
    second = probe_from(lab, BOX2, STAGE_PORT, box)
    assert first.report.class_ == EndpointIndependentNat(observed="11.0.0.2:7000")
    assert observed_ports(second.report) == netns.mapped_ports(lab.network, ROUTER, "192.168.1.3", STAGE_PORT)
    assert STAGE_PORT not in observed_ports(second.report)
