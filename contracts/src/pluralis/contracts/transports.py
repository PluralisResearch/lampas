"""The transports a ring's links run, each declared once in `TRANSPORTS`: the name a stage's `--adapter` takes, the
manifest address a stage on that transport is reached at, the I/O close causes that mean its connection was lost, the
wire protocol its links cross the internet on and the congestion controller its TCP connections pin.

A manifest address is read here alone. `declaration` is its transport's declaration, `dial_address` the text a
transport opens or expects for it, `host_port` the socket address in it, `peer_key` the key a link with that stage
proves, and `manifest_address` the manifest's address for the text an endpoint of an adapter writes in its ready line.
TCP's text is `host:port`, an IPv6 host in brackets, and its links prove no key. TLS's is `<public key>@<ip:port>`, and
its links prove that public key. QUIC's, on Iroh, is `<endpoint id>@<ip:port>[,...]`, and its links prove the endpoint
id. A TLS address and a QUIC address with one direct address read alike, so text becomes a manifest address only under
its adapter's name. Code outside this module reaches a transport through these and never branches on an adapter's name;
placement reads a ring's port and the probe of it by the wire alone. Left out: a port per transport, since the port a
ring's link takes is the provider's (`pluralis.cli.aws`'s RING_TCP_PORT and UDP_PORT on a cloud box, one the host check
picks from those vast maps).
"""

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final, Literal

import msgspec

from pluralis.contracts.manifest import IrohAddress, TcpAddress, TlsAddress

type StageAddress = TcpAddress | TlsAddress | IrohAddress
# why: the protocol a transport's links cross the internet on, which decides the port a box opens for a ring's link
# and how the host check probes it from outside
type Wire = Literal["tcp", "udp"]


@dataclass(frozen=True, slots=True, kw_only=True)
class TransportDeclaration:
    """What the rest of the system reads of one transport: the manifest address type its stages are reached at, the
    causes of an I/O close (`transport.link.closed` with reason `io`) that mean the connection was lost rather than
    ended by either end, so the stage fails on one, its wire, the congestion controller its adapter pins on each
    TCP connection on Linux, None where the host's default stays, and whether its links can pad their decode
    connections while they idle (the decode keep-warm, `pluralis.transport.DECODE_KEEP_WARM`)."""

    address: type[StageAddress]
    lost: frozenset[str]
    wire: Wire
    controller: str | None = None
    keeps_warm: bool = False


# why: either end's own close on TCP and TLS is a `peer` or `local` close, so on TLS, which names its alerts and its
# truncations, every I/O cause is a lost connection, and TCP names only a reset and a timeout from the kernel. QUIC
# names a peer's application close `closed_by_peer` and this side's own `locally_closed`, both a ring's ordinary stop,
# and a stream already closed `other`, so those three end a QUIC stage as a stop. The TLS adapter pins CUBIC on its
# listener and every connection and refuses a host that won't run it (`tls/upgrade.rs`, `pin_cubic`); TCP keeps the
# host's default, and QUIC runs its own controller over UDP. Only TLS pads an idle decode connection (`keep_warm.rs`),
# since TCP's restart after an idle is what the pads keep off
TRANSPORTS: Final[Mapping[str, TransportDeclaration]] = MappingProxyType(
    {
        "tcp": TransportDeclaration(address=TcpAddress, lost=frozenset({"timed_out", "reset"}), wire="tcp"),
        "tls": TransportDeclaration(
            address=TlsAddress,
            lost=frozenset(
                {"timed_out", "reset", "closed_by_peer", "bad_record", "key_refused", "truncated", "other"}
            ),
            wire="tcp",
            controller="cubic",
            keeps_warm=True,
        ),
        "quic": TransportDeclaration(
            address=IrohAddress,
            lost=frozenset({"timed_out", "reset", "transport_error", "path_refused", "path_left"}),
            wire="udp",
        ),
    }
)


# why: the transport a ring's links run unless its plan or its seed names another; QUIC stays selectable for the QUIC
# fix's own runs
RING_TRANSPORT: Final = "tls"
# why: a ring across boxes runs only links that prove the key its manifest names, since each of its hops crosses the
# public internet, so plain TCP serves only a ring on one box
KEYED: Final = tuple(sorted(name for name, declared in TRANSPORTS.items() if declared.address is not TcpAddress))


def declaration(address: StageAddress) -> TransportDeclaration:
    """The declaration of the transport a manifest's `address` is for."""
    return next(declared for declared in TRANSPORTS.values() if isinstance(address, declared.address))


def host_port(address: StageAddress) -> str:
    """Where the stage at a manifest's `address` listens, `ip:port` with an IPv6 host in brackets, or a QUIC stage's
    direct addresses joined by commas."""
    match address:
        case TcpAddress() | TlsAddress():
            host = f"[{address.host}]" if ":" in address.host else address.host
            return f"{host}:{address.port}"
        case IrohAddress():
            return ",".join(address.direct_addresses)


def dial_address(address: StageAddress) -> str:
    """The text a transport opens, or expects, for the stage at a manifest's `address`."""
    key = peer_key(address)
    return host_port(address) if key is None else f"{key}@{host_port(address)}"


def peer_key(address: StageAddress) -> str | None:
    """The key a link with the stage at a manifest's `address` proves, as the link's `peer` names it, 64 lowercase hex
    digits; None for TCP, whose links prove none."""
    match address:
        case TcpAddress():
            return None
        case TlsAddress():
            return address.public_key
        case IrohAddress():
            return address.endpoint_id


class AddressTextError(ValueError):
    """Text that isn't an address an endpoint of its adapter writes: a key on a TCP address, or none on another."""

    def __init__(self, adapter: str, text: str) -> None:
        super().__init__(f"{text!r} is not a {adapter} endpoint's address")


def manifest_address(adapter: str, text: str) -> StageAddress:
    """The manifest's address for `text`, the address an endpoint of `adapter` writes in its ready line, its fields
    checked as a decoded manifest's are: `msgspec.ValidationError` for a field outside its pattern or range,
    `AddressTextError` for a key on a TCP address or none on another, and `ValueError` for a port that isn't a
    number."""
    kind = TRANSPORTS[adapter].address
    key, at, rest = text.rpartition("@")
    if (kind is TcpAddress) == bool(at):
        raise AddressTextError(adapter, text)
    if kind is IrohAddress:
        return msgspec.convert({"endpoint_id": key, "direct_addresses": rest.split(",")}, type=IrohAddress)
    host, _, port = rest.rpartition(":")
    fields: dict[str, object] = {"host": host.strip("[]"), "port": int(port)}
    if kind is TlsAddress:
        fields["public_key"] = key
    return msgspec.convert(fields, type=kind)
