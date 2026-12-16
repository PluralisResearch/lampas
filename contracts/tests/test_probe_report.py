"""The probe report's decoder takes an address in the form Rust's `SocketAddr` and `IpAddr` display it, whatever the
address.

The decoder parses addresses itself, returning nothing rather than raising, and accepts only the text its canonical
form writes back. The goldens pin the spellings both languages refuse; this test holds the other side over the whole
address space.
"""

from ipaddress import IPv4Address, IPv6Address

import msgspec
import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from pluralis.contracts.probe_report import decode_probe_report, encode_probe_report
from pluralis.testing.corpus_values import PROBE_EIM, PROBE_REACHABLE


def display(address: IPv4Address | IPv6Address) -> str:
    """The address as Rust's `Display` writes it: RFC 5952, which the standard library's `str` follows, with an
    IPv4-mapped address's last 32 bits dotted."""
    if isinstance(address, IPv6Address) and address.ipv4_mapped is not None:
        return f"::ffff:{address.ipv4_mapped}"
    return str(address)


@pytest.mark.assertion("PROBEREPORT-1")
@given(address=st.ip_addresses(), port=st.integers(min_value=1, max_value=65_535))
@example(address=IPv6Address("::"), port=1)
@example(address=IPv6Address("1::"), port=65_535)
@example(address=IPv6Address("::ffff:0.0.0.0"), port=4433)
@example(address=IPv6Address("1:0:0:1:0:0:0:1"), port=4433)
@example(address=IPv4Address(0), port=1)
def test_every_address_in_its_display_form_decodes(address, port):
    """A display form the decoder's parser misreads (a zero run at either end, a lone zero group between runs, an
    IPv4-mapped tail, a zero octet) would be refused where Rust takes it, so placement would drop a box the probe
    classed. Each address goes in as the bound socket and as the first traced hop of a report of its family."""
    text = display(address)
    ipv6 = isinstance(address, IPv6Address)
    socket = f"[{text}]:{port}" if ipv6 else f"{text}:{port}"
    report = msgspec.structs.replace(PROBE_EIM if ipv6 else PROBE_REACHABLE, bound=socket, first_hops=(text,))
    assert decode_probe_report(encode_probe_report(report)) == report
