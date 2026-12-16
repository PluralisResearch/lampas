"""The transports' declaration reads an endpoint's ready-line address as its manifest address under the adapter's name
alone, and writes the same text back to dial (TRANSPORTS-1)."""

import msgspec
import pytest

from pluralis.contracts.manifest import IrohAddress, TcpAddress, TlsAddress
from pluralis.contracts.transports import AddressTextError, dial_address, manifest_address

# why: a public key, of the manifest's form, that no endpoint holds
KEY = "3f" * 32


@pytest.mark.assertion("TRANSPORTS-1")
@pytest.mark.parametrize(
    ("adapter", "text", "address"),
    [
        ("tcp", "127.0.0.1:40003", TcpAddress(host="127.0.0.1", port=40003)),
        ("tcp", "[::1]:40003", TcpAddress(host="::1", port=40003)),
        ("tls", f"{KEY}@203.0.113.7:40003", TlsAddress(public_key=KEY, host="203.0.113.7", port=40003)),
        ("tls", f"{KEY}@[2001:db8::7]:40003", TlsAddress(public_key=KEY, host="2001:db8::7", port=40003)),
        ("quic", f"{KEY}@203.0.113.7:40003", IrohAddress(endpoint_id=KEY, direct_addresses=("203.0.113.7:40003",))),
        (
            "quic",
            f"{KEY}@203.0.113.7:40003,[2001:db8::7]:40003",
            IrohAddress(endpoint_id=KEY, direct_addresses=("203.0.113.7:40003", "[2001:db8::7]:40003")),
        ),
    ],
    ids=["tcp-ipv4", "tcp-ipv6", "tls-ipv4", "tls-ipv6", "quic-one-address", "quic-two-addresses"],
)
def test_a_ready_lines_address_reads_as_its_adapters_manifest_address_and_dials_as_written(adapter, text, address):
    """The text an endpoint of each adapter writes reads as that adapter's manifest address, and dial_address writes
    the same text back. A reader that went by the text's shape would read a TLS address as QUIC's, which reads alike,
    and one that dropped the brackets from an IPv6 host would dial another address."""
    assert manifest_address(adapter, text) == address
    assert dial_address(address) == text


@pytest.mark.assertion("TRANSPORTS-1")
@pytest.mark.parametrize(
    ("adapter", "text", "error", "match"),
    [
        ("tcp", f"{KEY}@127.0.0.1:40003", AddressTextError, "is not a tcp endpoint's address"),
        ("tls", "203.0.113.7:40003", AddressTextError, "is not a tls endpoint's address"),
        ("quic", "203.0.113.7:40003", AddressTextError, "is not a quic endpoint's address"),
        ("tls", f"{KEY.upper()}@203.0.113.7:40003", msgspec.ValidationError, "public_key"),
        ("tls", f"{KEY}@203.0.113.7:0", msgspec.ValidationError, "port"),
    ],
    ids=["tcp-with-a-key", "tls-without-a-key", "quic-without-an-id", "tls-key-in-capitals", "tls-port-zero"],
)
def test_a_ready_lines_address_its_adapter_never_writes_is_refused(adapter, text, error, match):
    """Text with a key on TCP, none on TLS or QUIC, or a field outside the manifest's pattern or range is refused, as a
    decoded manifest refuses it. A reader that dropped the key, or took a key the manifest would refuse, would let a
    ring's launcher write a manifest its own stages refuse, or a TCP ring that promises keys."""
    with pytest.raises(error, match=match):
        manifest_address(adapter, text)
