"""The probe report is what the transport's probe measured of one box's network in one address family, and the class
it drew from that.

The probe writes one report per family the box has. Placement decodes it under a size limit and keeps it beside the
box's host check. It holds the probe endpoint's id, the socket the probe bound (the stage's), the address and port
the provider lists for the stage's port, the egress interface and its kind, the first traced hops toward responder A,
what each responder saw of the box's socket and which silent responder a spare was asked in place of, the
dial-back's result, and the class: reachable at an advertised address, behind an endpoint-independent NAT (one public
address and port for every destination), behind a symmetric NAT (a new mapping per destination), or no qualifying
path with the reason.

A socket address is written as Rust's `SocketAddr` displays it: `ip:port` for IPv4 and `[ip]:port` for IPv6, the
IPv6 address as RFC 5952 writes it (lowercase, no leading zeros, the first longest run of two or more zero groups as
`::`, an IPv4-mapped address's last 32 bits dotted), with no zone index and a port from 1 to 65,535. A bare IP is
written as `IpAddr` displays it. Rust decodes into those types and re-encodes, so any other spelling of an address
changes the bytes and is refused there; the decoder here refuses the same spellings by name. Every address is of the
report's family. The contract checks shape, families and that each spare stands in for a silent responder asked at
once; whether the class follows from the measurements is the transport's `classify`, tested there.
"""

import functools
import ipaddress
import string
from collections.abc import Buffer, Iterator
from enum import StrEnum
from typing import Annotated, Final

import msgspec

from pluralis.contracts.canonical import decode_canonical, encode_canonical
from pluralis.contracts.errors import ContractError, ErrorCode
from pluralis.contracts.limits import MAX_DOCUMENT_DEPTH, MAX_FIRST_HOPS, MAX_OBSERVATIONS, MAX_PROBE_REPORT_BYTES
from pluralis.contracts.manifest import MAX_PORT
from pluralis.contracts.scalars import Contract, Version

PROBE_REPORT_VERSION: Final = 1
_IPV4_OCTETS: Final = 4
_OCTET_DIGITS: Final = 3
_MAX_OCTET: Final = 255
_IPV6_GROUPS: Final = 8
_GROUP_DIGITS: Final = 4
_HEX_DIGITS: Final = frozenset(string.hexdigits)

type _Parsed = ipaddress.IPv4Address | ipaddress.IPv6Address

# why: the characters of either form and the longest one, `[` + 39 + `]:65535`; the decoder parses the rest
SocketAddress = Annotated[
    str,
    msgspec.Meta(
        pattern=r"^[0-9a-f.:\[\]]{1,47}(?!\n)$",
        description="ip:port for IPv4 or [ip]:port for IPv6, as Rust's SocketAddr displays it, the port from 1 to "
        "65535; the pattern checks the characters and the decoders parse the address",
    ),
]
# why: `::` is the shortest IP and a full IPv6 address the longest, 39 characters
IpAddress = Annotated[
    str,
    msgspec.Meta(
        pattern=r"^[0-9a-f.:]{2,39}(?!\n)$",
        description="an IPv4 or IPv6 address as Rust's IpAddr displays it; the pattern checks the characters and the "
        "decoders parse the address",
    ),
]
# why: Linux's IFNAMSIZ is 16 bytes with the terminating NUL; `[!-.0-~]` is printable ASCII without `/` or a space
InterfaceName = Annotated[
    str,
    msgspec.Meta(
        pattern=r"^[!-.0-~]{1,15}(?!\n)$",
        description="a network interface's name, 1 to 15 printable ASCII characters without a slash or a space",
    ),
]
EndpointId = Annotated[
    str,
    msgspec.Meta(pattern=r"^[0-9a-f]{64}(?!\n)$", description="an Iroh endpoint's public key, 64 lowercase hex"),
]


class Family(StrEnum):
    """The address family a report measured; every address in it is of this family."""

    IPV4 = "ipv4"
    IPV6 = "ipv6"


class InterfaceKind(StrEnum):
    """What the egress interface is, as `/sys/class/net/<interface>/` names it: a WireGuard, `tun` or `tap` device
    (a tunnel), a `ppp` device (a PPPoE line), a Wi-Fi device, or any other."""

    WIREGUARD = "wireguard"
    TUN = "tun"
    TAP = "tap"
    PPP = "ppp"
    WLAN = "wlan"
    OTHER = "other"


class DialBackKind(StrEnum):
    """Which address the dial-back aimed at: the provider's listed address, or a global address on the box's own
    interface that responder A saw."""

    LISTED = "listed"
    INTERFACE = "interface"


class EgressInterface(Contract, frozen=True, kw_only=True):
    """The interface that holds the address a UDP socket connected toward responder A gets, and its kind."""

    name: InterfaceName
    kind: InterfaceKind


class Observation(Contract, frozen=True, kw_only=True):
    """One responder the probe asked, and the source address it saw the probe's socket at, None when it didn't answer
    within the step. `spare_for` is the responder this one was asked in place of, an earlier responder asked at once
    that didn't answer, and None for a responder asked at once."""

    responder: SocketAddress
    observed: SocketAddress | None
    spare_for: SocketAddress | None


class DialBack(Contract, frozen=True, kw_only=True):
    """The dial-back to an address the box would advertise: its target, which address that is, and the source the
    dial-back arrived from at the box, None when none arrived within the step."""

    target: SocketAddress
    kind: DialBackKind
    source: SocketAddress | None


class Vpn(Contract, frozen=True, kw_only=True, tag="vpn", tag_field="reason"):
    """The egress interface is a tunnel."""

    interface: InterfaceName
    kind: InterfaceKind


class UdpBlocked(Contract, frozen=True, kw_only=True, tag="udp_blocked", tag_field="reason"):
    """No responder answered, two or more tried."""


class OnlyResponderSilent(Contract, frozen=True, kw_only=True, tag="only_responder_silent", tag_field="reason"):
    """The box's only responder didn't answer, which either end can cause."""

    responder: SocketAddress


class SilentResponder(Contract, frozen=True, kw_only=True, tag="silent_responder", tag_field="reason"):
    """One of two responders didn't answer, placement's fault or the responder's."""

    responder: SocketAddress


class AdvertisedUnreachable(Contract, frozen=True, kw_only=True, tag="advertised_unreachable", tag_field="reason"):
    """The dial-back didn't reach the box's listed address."""

    advertised: SocketAddress


class CarrierNat(Contract, frozen=True, kw_only=True, tag="carrier_nat", tag_field="reason"):
    """An address in 100.64.0.0/10 at traced hop `hop`, or the box's own address when `hop` is None."""

    at: IpAddress
    hop: Annotated[int, msgspec.Meta(ge=1, le=MAX_FIRST_HOPS)] | None


Refusal = Vpn | UdpBlocked | OnlyResponderSilent | SilentResponder | AdvertisedUnreachable | CarrierNat


class Reachable(Contract, frozen=True, kw_only=True, tag="reachable", tag_field="kind"):
    """A stranger's dial-back reached the address the box advertises."""

    advertised: SocketAddress


class EndpointIndependentNat(Contract, frozen=True, kw_only=True, tag="endpoint_independent_nat", tag_field="kind"):
    """Both responders saw one public address and port."""

    observed: SocketAddress


class SymmetricNat(Contract, frozen=True, kw_only=True, tag="symmetric_nat", tag_field="kind"):
    """The responders saw two ports or two IPs; `observed` is the first."""

    observed: SocketAddress


class NoQualifyingPath(Contract, frozen=True, kw_only=True, tag="no_qualifying_path", tag_field="kind"):
    """The box has no path a ring can use in this family, for the reason given."""

    refusal: Refusal


Class = Reachable | EndpointIndependentNat | SymmetricNat | NoQualifyingPath


class ProbeReport(Contract, frozen=True, kw_only=True):
    """One box's probe in one address family: what it measured and the class it drew."""

    version: Version
    family: Family
    endpoint_id: EndpointId
    bound: SocketAddress
    listed: SocketAddress | None
    egress_interface: EgressInterface
    # why: entry k is the hop at TTL k + 1, None where nothing answered at that TTL
    first_hops: Annotated[tuple[IpAddress | None, ...], msgspec.Meta(max_length=MAX_FIRST_HOPS)]
    observations: Annotated[tuple[Observation, ...], msgspec.Meta(min_length=1, max_length=MAX_OBSERVATIONS)]
    dial_back: DialBack | None
    class_: Class = msgspec.field(name="class")


def encode_probe_report(report: ProbeReport) -> bytes:
    """The report's canonical bytes, as the `probe` command writes them."""
    return encode_canonical(report)


def decode_probe_report(data: Buffer) -> ProbeReport:
    """Decode a probe report, refusing by name: `probe_report_invalid` for anything that is not the canonical
    encoding of a valid report (an address in any other spelling than Rust's, and a spare that stands in for anything
    but a silent responder asked at once, among them), `unsupported_version`, then `address_family_mismatch`, in that
    order."""
    # why: msgspec skips the fields before a class's `kind` tag and a refusal's `reason` tag, recursing once per level
    report = decode_canonical(
        data,
        ProbeReport,
        code=ErrorCode.PROBE_REPORT_INVALID,
        max_bytes=MAX_PROBE_REPORT_BYTES,
        max_depth=MAX_DOCUMENT_DEPTH,
    )
    # why: Rust parses every address and holds each spare against the observations before it, with the other field
    # checks, before it reads the version
    addresses = [(path, _parsed(path, text, has_port=has_port)) for path, text, has_port in _addresses(report)]
    _check_spares(report.observations)
    if report.version != PROBE_REPORT_VERSION:
        detail = f"probe report version {report.version}; this decoder reads {PROBE_REPORT_VERSION}"
        raise ContractError(ErrorCode.UNSUPPORTED_VERSION, detail)
    ipv4 = report.family is Family.IPV4
    for path, address in addresses:
        if isinstance(address, ipaddress.IPv4Address) != ipv4:
            detail = f"{path}: {address} is not an {report.family.value} address, the report's family"
            raise ContractError(ErrorCode.ADDRESS_FAMILY_MISMATCH, detail)
    return report


def _addresses(report: ProbeReport) -> Iterator[tuple[str, str, bool]]:
    """Every address the report holds, by path, and whether it carries a port."""
    yield "bound", report.bound, True
    if report.listed is not None:
        yield "listed", report.listed, True
    yield from ((f"first_hops[{index}]", hop, False) for index, hop in enumerate(report.first_hops) if hop is not None)
    for index, observation in enumerate(report.observations):
        yield f"observations[{index}].responder", observation.responder, True
        if observation.observed is not None:
            yield f"observations[{index}].observed", observation.observed, True
        if observation.spare_for is not None:
            yield f"observations[{index}].spare_for", observation.spare_for, True
    if report.dial_back is not None:
        yield "dial_back.target", report.dial_back.target, True
        if report.dial_back.source is not None:
            yield "dial_back.source", report.dial_back.source, True
    yield from _class_addresses(report.class_)


def _class_addresses(klass: Class) -> Iterator[tuple[str, str, bool]]:
    """The address a class holds, by path, and whether it carries a port; a VPN and blocked UDP hold none."""
    match klass:
        case Reachable(advertised=advertised):
            yield "class.advertised", advertised, True
        case EndpointIndependentNat(observed=observed) | SymmetricNat(observed=observed):
            yield "class.observed", observed, True
        case NoQualifyingPath(refusal=refusal):
            match refusal:
                case OnlyResponderSilent(responder=responder) | SilentResponder(responder=responder):
                    yield "class.refusal.responder", responder, True
                case AdvertisedUnreachable(advertised=advertised):
                    yield "class.refusal.advertised", advertised, True
                case CarrierNat(at=at):
                    yield "class.refusal.at", at, False
                case Vpn() | UdpBlocked():
                    pass


def _check_spares(observations: tuple[Observation, ...]) -> None:
    """Refuse as `probe_report_invalid` a spare that stands in for anything but a silent responder asked at once. A
    spare's `spare_for` must name the responder of an earlier observation with no `spare_for` and no `observed`.
    Without the rule, one responder's silence and its spare's answer read the same as two responders asked at once
    with one silent, which the classifier refuses."""
    # why: every address has passed `_parsed`, which takes Rust's one spelling alone, so equal text is an equal address
    silent: set[str] = set()
    for index, observation in enumerate(observations):
        if observation.spare_for is None:
            if observation.observed is None:
                silent.add(observation.responder)
        elif observation.spare_for not in silent:
            detail = (
                f"observations[{index}].spare_for: {observation.spare_for} is not an earlier responder asked at once "
                "that didn't answer"
            )
            raise ContractError(ErrorCode.PROBE_REPORT_INVALID, detail)


def _parsed(path: str, text: str, *, has_port: bool) -> _Parsed:
    """The IP of a socket address or bare IP written as Rust displays it; any other text is `probe_report_invalid`."""
    address = _socket_ip(text) if has_port else _ip(text)
    if address is None:
        form = "ip:port or [ip]:port with a port from 1 to 65535" if has_port else "an IP"
        detail = f"{path}: {text!r} is not {form} as Rust displays it"
        raise ContractError(ErrorCode.PROBE_REPORT_INVALID, detail)
    return address


def _socket_ip(text: str) -> _Parsed | None:
    """The IP of `text` when it is `<IPv4>:<port>` or `[<IPv6>]:<port>` as Rust's `SocketAddr` displays it, else
    None. Rust refuses brackets around an IPv4 address and an IPv6 address without them."""
    host, colon, port = text.rpartition(":")
    if not (colon and port.isascii() and port.isdecimal()) or not 1 <= int(port) <= MAX_PORT:
        return None
    bracketed = host.startswith("[") and host.endswith("]")
    address = _ip(host[1:-1] if bracketed else host)
    if address is None or isinstance(address, ipaddress.IPv6Address) != bracketed or str(int(port)) != port:
        return None
    return address


def _ip(text: str) -> _Parsed | None:
    """The IP `text` names when it is written as Rust's `IpAddr` displays it, else None.

    The parse returns None instead of raising, and accepts more spellings than the canonical one; the address it
    yields is written back in the canonical form and compared with `text`, so only that form passes. One text
    parses to one value, and the canonical form of a value is one text, so a lenient parse can't admit another
    spelling."""
    if ":" in text:
        value = _ipv6_value(text)
        address: _Parsed | None = None if value is None else ipaddress.IPv6Address(value)
    else:
        value = _ipv4_value(text)
        address = None if value is None else ipaddress.IPv4Address(value)
    return address if address is not None and _canonical_text(address) == text else None


def _canonical_text(address: _Parsed) -> str:
    """The address as Rust's `IpAddr` displays it: RFC 5952 for IPv6, with an IPv4-mapped address's last 32 bits
    dotted, as Rust writes it whatever the Python release's own `str` does for one."""
    if isinstance(address, ipaddress.IPv6Address) and address.ipv4_mapped is not None:
        return f"::ffff:{address.ipv4_mapped}"
    return str(address)


def _ipv4_value(text: str) -> int | None:
    """The 32-bit value of four dot-separated decimal octets, else None."""
    octets = text.split(".")
    decimal = all(octet.isascii() and octet.isdecimal() and len(octet) <= _OCTET_DIGITS for octet in octets)
    if len(octets) != _IPV4_OCTETS or not decimal:
        return None
    values = [int(octet) for octet in octets]
    return int.from_bytes(bytes(values)) if max(values) <= _MAX_OCTET else None


def _ipv6_value(text: str) -> int | None:
    """The 128-bit value of colon-separated hex groups, a `::` standing for one or more zero groups and a dotted
    quad for the last two, else None."""
    head, gap, tail = text.partition("::")
    left, right = _groups(head), _groups(tail)
    if left is None or right is None:
        return None
    zeros = _IPV6_GROUPS - len(left) - len(right)
    if zeros < 0 or bool(zeros) != bool(gap):
        return None
    return functools.reduce(lambda value, group: value << 16 | group, (*left, *[0] * zeros, *right), 0)


def _groups(text: str) -> list[int] | None:
    """The 16-bit groups of a colon-separated run, a dotted quad at its end counting as two; [] for an empty run."""
    if not text:
        return []
    *groups, last = text.split(":")
    quad: list[int] = []
    if "." in last:
        value = _ipv4_value(last)
        if value is None:
            return None
        quad = [value >> 16, value & 0xFFFF]
    else:
        groups.append(last)
    if not all(1 <= len(group) <= _GROUP_DIGITS and _HEX_DIGITS.issuperset(group) for group in groups):
        return None
    return [*(int(group, 16) for group in groups), *quad]
