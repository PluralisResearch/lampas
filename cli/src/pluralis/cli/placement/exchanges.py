"""The internet exchanges' peering LANs the trace knows, from LANS_FILE: the prefix an exchange numbers its members'
routers from on its shared switch. No AS announces such a prefix, so a router answering from one has no origin
(`placement.origin`), though it sits outside any one member's network, and the trace counts it as outside the source's
network (`trace.leaves`).

Precedent: traIXroute (Nomikos and Dimitropoulos, PAM 2016), which finds where a traceroute crosses an exchange by the
routers' addresses on its peering LAN's prefix. Changed: traIXroute takes the prefixes from PeeringDB and PCH, whose
lists can't ship with the CLI, since PeeringDB's acceptable use policy forbids passing its data on in bulk. Each prefix
here was read instead from the exchange's own object in its regional internet registry, which the entry names (the
registry, the object's handle and netname, and when it was read), and each was checked by hand to name an exchange's
peering LAN, never a member's network. The list is short, so an answer from an exchange it lacks counts as an address
with no origin, and the trace's refusal says a hand traceroute can prove that hop (`trace.unproven`). An exchange
joins the list as its own change citing its registry object, and the CLI asks no registry at run time.
"""

import functools
import ipaddress
from datetime import datetime
from pathlib import Path
from typing import Final

import msgspec

LANS_FILE: Final = Path(__file__).with_name("exchanges.json")


class Lan(msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True):
    """One exchange's peering LAN: the exchange's name, the LAN's prefix, and the registry object the prefix was read
    from, by its registry, its handle and netname, and the time it was read."""

    exchange: str
    prefix: str
    registry: str
    handle: str
    netname: str
    read_utc: datetime


class Lans(msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True):
    """The file's peering LANs."""

    lans: tuple[Lan, ...]


@functools.cache
def networks() -> tuple[tuple[ipaddress.IPv4Network | ipaddress.IPv6Network, str], ...]:
    """Each listed LAN's prefix with its exchange's name, the file read and decoded the first time it's asked for."""
    table = msgspec.json.decode(LANS_FILE.read_bytes(), type=Lans)
    return tuple((ipaddress.ip_network(lan.prefix), lan.exchange) for lan in table.lans)


def exchange_of(address: str) -> str | None:
    """The exchange whose listed peering LAN holds `address`, None for an address on no listed LAN."""
    found = ipaddress.ip_address(address)
    return next((exchange for network, exchange in networks() if found in network), None)
