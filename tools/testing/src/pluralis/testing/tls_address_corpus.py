"""The TLS address's golden cases: the TLS manifest with its body's host at the longest IPv6 text, 45 characters, and
with a host, a key or a port that one of the two decoders could take where the other refuses it. They are a host name,
which a TCP address takes; an octet with a leading zero, which an octal-reading parser would take; a socket address in
the host; a bracketed IPv6 address, which a decoder that strips brackets would take; a zone index, which Python's
parser takes; a public key of 63 or 65 hex digits or in uppercase; and a port outside 1 to 65,535. A host that is no
address in a version-2 manifest is refused as manifest_invalid, since both languages parse it before they read the
version.

The generated bound cases are named by their field's path, and a TLS address's host and port share their paths with
a TCP address's, so the corpus keeps the TCP manifest's cases there; the TLS host's and port's bounds (an empty host,
a trailing newline, 46 characters, ports 0 and 65,536) are written here. The cases join the corpus
(`pluralis.testing.corpus`), so both languages decode or refuse each alike.
"""

from collections.abc import Iterator

import msgspec

from pluralis.contracts.errors import ErrorCode
from pluralis.contracts.manifest import EpochManifest, encode_manifest
from pluralis.testing.corpus_values import MANIFEST_TLS, TLS_BODY, VALID, Case, Kind


def tls_address_cases() -> Iterator[Case]:
    """The TLS manifest's longest host, then its malformed hosts, keys and ports."""
    kind, fault = Kind.MANIFEST, ErrorCode.MANIFEST_INVALID
    longest = _with_body_address(host="2001:0db8:ffff:ffff:ffff:ffff:255.255.255.255")
    clause = "a TLS host of 45 characters, the longest IPv6 text"
    yield Case(
        case_id="manifest-tls-host-longest",
        kind=kind,
        expect=VALID,
        clause=clause,
        data=encode_manifest(longest),
        value=longest,
    )
    changes = (
        ("host-empty", {"host": ""}, "an empty TLS host"),
        ("host-newline", {"host": "2001:db8::20\n"}, "a TLS host with a trailing newline, which a `$` would take"),
        (
            "host-above-longest",
            {"host": "2001:0db8:ffff:ffff:ffff:ffff:255.255.255.2550"},
            "a TLS host of 46 characters",
        ),
        ("host-name", {"host": "stage-1.example"}, "a host name, which a TCP address takes"),
        ("host-leading-zero", {"host": "192.0.2.010"}, "an octet with a leading zero, which an octal parser reads"),
        ("host-with-port", {"host": "192.0.2.10:40003"}, "an IPv4 address and a port in the host"),
        ("host-bracketed", {"host": "[2001:db8::20]"}, "a bracketed IPv6 address, which a socket address holds"),
        ("host-zone-index", {"host": "fe80::1%2"}, "a zone index, which Python's parser takes"),
        ("public-key-short", {"public_key": TLS_BODY.public_key[:63]}, "a public key of 63 hex digits"),
        ("public-key-long", {"public_key": TLS_BODY.public_key + "0"}, "a public key of 65 hex digits"),
        ("public-key-uppercase", {"public_key": TLS_BODY.public_key.upper()}, "a public key in uppercase hex"),
        ("port-zero", {"port": 0}, "port 0 on a TLS address"),
        ("port-above", {"port": 65_536}, "port 65536 on a TLS address"),
    )
    for name, change, clause in changes:
        data = encode_manifest(_with_body_address(**change))
        yield Case(case_id=f"manifest-tls-{name}", kind=kind, expect=fault.value, clause=clause, data=data)
    version_2 = msgspec.structs.replace(_with_body_address(host="192.0.2.10:40003"), version=2)
    clause = "a socket address in a TLS host of a version-2 manifest, refused before the version is read"
    yield Case(
        case_id="manifest-tls-host-with-port-version-2",
        kind=kind,
        expect=fault.value,
        clause=clause,
        data=encode_manifest(version_2),
    )


def _with_body_address(**changes: object) -> EpochManifest:
    """The TLS manifest with its body stage's address changed."""
    head, body, tail = MANIFEST_TLS.stages
    address = msgspec.structs.replace(TLS_BODY, **changes)
    return msgspec.structs.replace(MANIFEST_TLS, stages=(head, msgspec.structs.replace(body, address=address), tail))
