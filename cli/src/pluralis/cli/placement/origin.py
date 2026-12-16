"""Each address's origin: the autonomous system (AS) that announces the address's prefix on the internet and the
organisation that holds that AS, from Team Cymru's IP-to-ASN mapping; and the keys that put two hosts in one network,
which the ring's adjacency rule compares (`choice.crossing`).

Precedent: the AS lookups of mtr (`-z`) and traceroute (`-A`), which ask the same mapping by DNS one address at a
time; this asks its bulk whois once for every address, in its verbose form, which adds the AS's registered name. One
operator can announce from several AS numbers (AWS from AS14618 and AS16509, Google Cloud from AS15169 and
AS396982, each name ending in the same organisation), so a host's network keys are its AS number and its
organisation, and hosts that share any key are one network, transitively (`sites.sites`). An address no AS
announces, a private one among them, or several ASes announce, has no origin, so no hop to it can be shown to cross
between two networks. An address a cloud's organisation announces (`CLOUDS`) sits in that cloud's network whoever
rents the box out, so the alternating ring counts a vast host there as that cloud's box (`Origin.cloud`).
"""

import argparse
import socket
from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import Final

import msgspec

from pluralis.cli.aws import AWS
from pluralis.cli.gcp import GCP

WHOIS_HOST: Final = "whois.cymru.com"
WHOIS_PORT: Final = 43
WHOIS: Final = f"{WHOIS_HOST}:{WHOIS_PORT}"
MAX_PORT: Final = 65535
# units: seconds for the whole bulk query, its connect included; bytes the reply may take, about 150 a row
WHOIS_TIMEOUT_S: Final = 60.0
MAX_REPLY_BYTES: Final = 1 << 22
# why: the verbose bulk reply's columns: AS, address, prefix, country, registry, allocated, AS name
COLUMNS: Final = 7
NO_AS: Final = "NA"
# why: the organisation each cloud announces its addresses from, casefolded as a network key holds it: Amazon's,
# which AWS's AS14618 and AS16509 both name, and Google's, which Google Cloud's AS15169 and AS396982 both name
CLOUDS: Final[Mapping[str, str]] = MappingProxyType({"amazon.com, inc., us": AWS, "google llc, us": GCP})


class Origin(msgspec.Struct, frozen=True, kw_only=True):
    """The AS that announces an address's prefix: its number, the prefix, the registry's country and name for it, and
    the AS's registered name, `<handle> - <organisation>, <country>` for most."""

    asn: int
    prefix: str
    country: str
    registry: str
    name: str

    @property
    def organisation(self) -> str:
        """The organisation the AS name holds after its handle, or the whole name when it has no handle."""
        return self.name.split(" - ", 1)[-1].strip()

    @property
    def cloud(self) -> str | None:
        """The cloud whose organisation announces the address (CLOUDS), None for any other organisation's."""
        return CLOUDS.get(self.organisation.casefold())

    def network_keys(self) -> set[str]:
        """The keys any one of which puts two hosts in one network: the AS number and the organisation."""
        return {f"as {self.asn}", f"org {self.organisation.casefold()}"}


def parse(reply: str, addresses: Sequence[str]) -> dict[str, Origin | str]:
    """Each of `addresses`' origin from the verbose bulk reply, or why it has none: no AS announces it, several do
    (their row kept in the reason), or the reply holds no row for it."""
    rows: dict[str, Origin | str] = {}
    for line in reply.splitlines():
        fields = [field.strip() for field in line.split("|", COLUMNS - 1)]
        if len(fields) != COLUMNS or not (fields[0].replace(" ", "").isdigit() or fields[0] == NO_AS):
            continue
        number, address, prefix, country, registry, _, name = fields
        if number == NO_AS:
            rows[address] = f"no AS announces {address}"
        elif not number.isdigit():
            rows[address] = f"several ASes announce {address}: {line.strip()}"
        else:
            rows[address] = Origin(asn=int(number), prefix=prefix, country=country, registry=registry, name=name)
    return {address: rows.get(address, f"the IP-to-ASN reply holds no row for {address}") for address in addresses}


def lookup(
    addresses: Sequence[str], *, server: tuple[str, int] = (WHOIS_HOST, WHOIS_PORT), timeout_s: float = WHOIS_TIMEOUT_S
) -> dict[str, Origin | str]:
    """Each address's origin, or why it has none, from one bulk query to `server`, every address refused by name when
    the query fails. The addresses are a record's or a decoded message's, each already parsed as an IP address."""
    asked = list(dict.fromkeys(addresses))
    if not asked:
        return {}
    query = "begin\nverbose\n" + "".join(f"{address}\n" for address in asked) + "end\n"
    chunks: list[bytes] = []
    try:  # boundary: the public internet; a failed query leaves every address without an origin, by name
        with socket.create_connection(server, timeout=timeout_s) as connection:
            connection.sendall(query.encode())
            while (chunk := connection.recv(1 << 16)) and sum(map(len, chunks)) <= MAX_REPLY_BYTES:
                chunks.append(chunk)
    except OSError as error:
        return dict.fromkeys(asked, f"the IP-to-ASN query to {server[0]} failed: {error}")
    return parse(b"".join(chunks).decode("utf-8", "replace"), asked)


def server_address(text: str) -> tuple[str, int]:
    """`host:port` as the address the IP-to-ASN query connects to, refused at parse when the port is no TCP port."""
    host, _, port = text.rpartition(":")
    if not host or not port.isdigit() or not 1 <= int(port) <= MAX_PORT:
        message = f"{text!r} is not host:port"
        raise argparse.ArgumentTypeError(message)
    return host, int(port)
