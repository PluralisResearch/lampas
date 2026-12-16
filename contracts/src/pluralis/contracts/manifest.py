"""The epoch manifest is the ring's membership and execution identity for one epoch, in the form the server will
sign.

It names the ring and its epoch, the model and its layer count, the ordered stages (each a node with a half-open
layer range and an address), the coordinator's stage and the execution profile. Its bytes are canonical JSON (RFC
8785, no floats), so the bytes an operator writes today are the bytes the server will sign later; the decoder
refuses any other encoding of the same value. Membership is immutable within an epoch. A heal is a new manifest with
a new epoch.

An address is tagged by its transport: `tcp` (host and port), `tls` (the 32-byte Ed25519 public key the stage presents
in its TLS handshake, in hex, the IP literal it listens on and its port) or `iroh` (the endpoint's 32-byte public key
in hex and its direct socket addresses; a stage dials no relay). A TLS host is an IPv4 address or an IPv6 address
without brackets, as Rust's `IpAddr` reads it, and a direct address is an IPv4 address and a port, or a bracketed IPv6
address and a port, the port from 1 to 65,535, as Rust's `SocketAddr` reads it. The schema's patterns check their
characters and refuse a zone index, and the decoder parses them.
"""

import ipaddress
from collections.abc import Buffer, Iterator
from typing import Annotated, Final

import msgspec

from pluralis.contracts.canonical import decode_canonical, encode_canonical
from pluralis.contracts.errors import ContractError, ErrorCode
from pluralis.contracts.limits import (
    MAX_DIRECT_ADDRESSES,
    MAX_DOCUMENT_BYTES,
    MAX_DOCUMENT_DEPTH,
    MAX_LAYERS,
    MAX_STAGES,
)
from pluralis.contracts.profile import ExecutionProfile, check_greedy_test_ring
from pluralis.contracts.scalars import Contract, Counter, Identifier, Version

MANIFEST_VERSION: Final = 1
MAX_PORT: Final = 65_535

LayerIndex = Annotated[int, msgspec.Meta(ge=0, le=MAX_LAYERS)]


class TcpAddress(Contract, frozen=True, kw_only=True, tag="tcp", tag_field="kind"):
    """A stage reached over TCP, addressed by a host name or IP literal and a port."""

    host: Annotated[str, msgspec.Meta(pattern=r"^[A-Za-z0-9.:-]{1,253}(?!\n)$")]
    port: Annotated[int, msgspec.Meta(ge=1, le=MAX_PORT)]


class TlsAddress(Contract, frozen=True, kw_only=True, tag="tls", tag_field="kind"):
    """A stage reached over TCP inside mutual TLS 1.3, addressed by the raw Ed25519 public key it presents in its
    handshake (RFC 7250; 32 bytes, lowercase hex), the IP literal it listens on and its port."""

    public_key: Annotated[str, msgspec.Meta(pattern=r"^[0-9a-f]{64}(?!\n)$")]
    # why: 45 characters is the longest IPv6 text, six groups of four hex digits and a dotted quad (INET6_ADDRSTRLEN
    # is 46 with its terminating NUL)
    host: Annotated[
        str,
        msgspec.Meta(
            pattern=r"^[0-9A-Fa-f.:]{1,45}(?!\n)$",
            description="an IPv4 address or an IPv6 address without brackets; the pattern checks the characters and "
            "the decoders parse the address",
        ),
    ]
    port: Annotated[int, msgspec.Meta(ge=1, le=MAX_PORT)]


class IrohAddress(Contract, frozen=True, kw_only=True, tag="iroh", tag_field="kind"):
    """A stage reached over Iroh QUIC, addressed by its endpoint id (the 32-byte public key, lowercase hex) and its
    direct addresses."""

    endpoint_id: Annotated[str, msgspec.Meta(pattern=r"^[0-9a-f]{64}(?!\n)$")]
    direct_addresses: Annotated[
        tuple[
            Annotated[
                str,
                msgspec.Meta(
                    pattern=r"^[0-9A-Fa-f.:\[\]]{1,64}(?!\n)$",
                    description="an IPv4 address and a port, or a bracketed IPv6 address and a port, the port from 1 "
                    "to 65535; the pattern checks the characters and the decoders parse the address",
                ),
            ],
            ...,
        ],
        msgspec.Meta(max_length=MAX_DIRECT_ADDRESSES),
    ]


class Stage(Contract, frozen=True, kw_only=True):
    """One position of the ring. It names the node that holds it, the layers it runs (`layer_start` to
    `layer_end - 1`) and its address."""

    node_id: Identifier
    layer_start: LayerIndex
    layer_end: LayerIndex
    address: TcpAddress | TlsAddress | IrohAddress


class EpochManifest(Contract, frozen=True, kw_only=True):
    """The ring's membership and execution identity for one epoch."""

    version: Version
    ring_id: Identifier
    ring_epoch: Counter
    model_id: Annotated[str, msgspec.Meta(pattern=r"^[A-Za-z0-9][A-Za-z0-9._/-]{0,127}(?!\n)$")]
    model_layer_count: Annotated[int, msgspec.Meta(ge=1, le=MAX_LAYERS)]
    stages: Annotated[tuple[Stage, ...], msgspec.Meta(min_length=1, max_length=MAX_STAGES)]
    coordinator_stage: Annotated[int, msgspec.Meta(ge=0, le=MAX_STAGES - 1)]
    profile: ExecutionProfile


def encode_manifest(manifest: EpochManifest) -> bytes:
    """The manifest's canonical bytes, the form an operator writes today and the server will sign."""
    return encode_canonical(manifest)


def decode_manifest(data: Buffer) -> EpochManifest:
    """Decode a manifest, refusing by name: `manifest_invalid` for anything that is not the canonical encoding of a
    valid manifest, a TLS host, a direct address and a greedy test ring's pair of temperature and flag included,
    `unsupported_version`, then `layer_ranges_invalid`, `duplicate_node` and `coordinator_stage_invalid`, in that
    order."""
    # why: msgspec skips the fields before an address's `kind` tag, recursing once per level of nesting
    manifest = decode_canonical(
        data,
        EpochManifest,
        code=ErrorCode.MANIFEST_INVALID,
        max_bytes=MAX_DOCUMENT_BYTES,
        max_depth=MAX_DOCUMENT_DEPTH,
    )
    # why: Rust parses a TLS host and a direct address with the other field checks, before it reads the version, so a
    # malformed address is manifest_invalid in both languages whatever else the manifest holds
    check_addresses(manifest.stages)
    # why: Rust holds the profile's temperature against its flag with the other field checks too, before the version
    check_greedy_test_ring(manifest.profile)
    # why: the version is read after the full decode, since a probe that skips unknown fields recurses on hostile
    # nesting in msgspec; a later version that adds fields is refused as manifest_invalid instead
    if manifest.version != MANIFEST_VERSION:
        detail = f"manifest version {manifest.version}; this decoder reads {MANIFEST_VERSION}"
        raise ContractError(ErrorCode.UNSUPPORTED_VERSION, detail)
    check_layer_ranges(manifest.stages, model_layer_count=manifest.model_layer_count)
    seen: set[str] = set()
    for stage in manifest.stages:
        if stage.node_id in seen:
            raise ContractError(ErrorCode.DUPLICATE_NODE, f"node {stage.node_id!r} holds two stages")
        seen.add(stage.node_id)
    if manifest.coordinator_stage >= len(manifest.stages):
        detail = f"coordinator stage {manifest.coordinator_stage} of a {len(manifest.stages)}-stage ring"
        raise ContractError(ErrorCode.COORDINATOR_STAGE_INVALID, detail)
    return manifest


def check_layer_ranges(stages: tuple[Stage, ...], *, model_layer_count: int) -> None:
    """Refuse layer ranges that do not cover the model's layers exactly once, in order: the first stage starts at
    layer 0, every range holds at least one layer, each starts where the previous one ended, the last ends at the
    model's layer count."""
    cursor = 0
    for index, stage in enumerate(stages):
        if stage.layer_start != cursor or stage.layer_end <= stage.layer_start:
            detail = f"stages[{index}]: layers [{stage.layer_start}, {stage.layer_end}) after layer {cursor}"
            raise ContractError(ErrorCode.LAYER_RANGES_INVALID, detail)
        cursor = stage.layer_end
    if cursor != model_layer_count:
        detail = f"the stages cover layers [0, {cursor}) of a {model_layer_count}-layer model"
        raise ContractError(ErrorCode.LAYER_RANGES_INVALID, detail)


def check_addresses(stages: tuple[Stage, ...]) -> None:
    """Refuse as `manifest_invalid` an address whose characters its pattern allows but whose parse fails: a TLS host
    that is not an IPv4 address or an IPv6 address without brackets, or a direct address that is not `<IPv4>:<port>` or
    `[<IPv6>]:<port>` with a port from 1 to 65,535. The accepted shapes are the ones Rust's `IpAddr` and `SocketAddr`
    parse. They have dotted-quad octets without leading zeros, and IPv6 groups as RFC 4291 writes them."""
    fault = next(_address_faults(stages), None)
    if fault is not None:
        raise ContractError(ErrorCode.MANIFEST_INVALID, fault)


def _address_faults(stages: tuple[Stage, ...]) -> Iterator[str]:
    """Each address the parsers refuse, in ring order, named by its field."""
    for index, stage in enumerate(stages):
        address = stage.address
        if isinstance(address, TlsAddress):
            fault = _ip_address_fault(address.host)
            if fault is not None:
                yield f"stages[{index}].address.host: {address.host!r} {fault}"
        elif isinstance(address, IrohAddress):
            for position, direct in enumerate(address.direct_addresses):
                fault = _socket_address_fault(direct)
                if fault is not None:
                    yield f"stages[{index}].address.direct_addresses[{position}]: {direct!r} {fault}"


def _ip_address_fault(host: str, *, version: int | None = None) -> str | None:
    """Why `host` is not an IP address, or not one of `version` (4 or 6) when that is given; None when it is one."""
    # boundary: the standard library's parser refuses a malformed address with ValueError, which becomes the refusal's
    # detail
    try:
        parsed = ipaddress.ip_address(host)
    except ValueError as error:
        return f"is no IP address: {error}"
    if version is not None and parsed.version != version:
        return f"holds an IPv{parsed.version} address where an IPv{version} one belongs"
    return None


def _socket_address_fault(address: str) -> str | None:
    """Why `address` is not an IP address and a port from 1 to 65,535, or None when it is one: an IPv6 address sits in
    brackets and an IPv4 address doesn't."""
    host, colon, port = address.rpartition(":")
    if not colon:
        return "has no port"
    if not (port.isascii() and port.isdigit() and 1 <= int(port) <= MAX_PORT):
        return f"has port {port!r}, not a decimal from 1 to {MAX_PORT}"
    bracketed = host.startswith("[") and host.endswith("]")
    return _ip_address_fault(host[1:-1] if bracketed else host, version=6 if bracketed else 4)
