"""The origin AS of a candidate's address, the networks the adjacency rule compares and the cloud the alternation rule
counts it as, on a verbose bulk reply copied from Team Cymru's for two AWS, two Google Cloud and one Hetzner address,
a private address and a prefix two ASes announce added in its form.
"""

import pytest

from pluralis.cli.placement.origin import Origin, parse
from pluralis.cli.placement.sites import sites

REPLY = """Bulk mode; whois.cymru.com [2026-11-04 17:43:21 +0000]
14618   | 3.80.0.1         | 3.80.0.0/12         | US | arin     | 2017-12-20 | AMAZON-AES - Amazon.com, Inc., US
16509   | 52.94.0.1        | 52.94.0.0/22        | US | arin     | 1991-12-19 | AMAZON-02 - Amazon.com, Inc., US
396982  | 34.34.0.1        | 34.34.0.0/17        | US | arin     | 2022-05-09 | GOOGLE-CLOUD-PLATFORM - Google LLC, US
15169   | 8.8.8.8          | 8.8.8.0/24          | US | arin     | 2023-12-28 | GOOGLE - Google LLC, US
24940   | 88.99.0.1        | 88.99.0.0/16        | DE | ripencc  | 2014-01-23 | HETZNER-AS, DE
NA      | 10.0.0.1         | NA                  |    | other    |            | NA
64496 64497 | 192.0.2.77   | 192.0.2.0/24        | XX | other    | 2026-01-01 | EXAMPLE - Example Networks, XX
"""
ADDRESSES = ("3.80.0.1", "52.94.0.1", "34.34.0.1", "8.8.8.8", "88.99.0.1")


@pytest.mark.unit
@pytest.mark.assertion("PLACE-20")
def test_the_reply_names_each_addresses_origin_and_refuses_one_it_cannot():
    """The first AWS row parses into its AS, prefix, country, registry and name; the private address is refused as one
    no AS announces; 192.0.2.77, which two ASes announce, is refused with its row; and 192.0.2.1, which the reply
    misses, is refused for that. A parser that read NA as a number, took one of two origins, or left a missed address
    out, would let a candidate of no known network into the ring."""
    found = parse(REPLY, ["3.80.0.1", "10.0.0.1", "192.0.2.77", "192.0.2.1"])

    assert found == {
        "3.80.0.1": Origin(
            asn=14618, prefix="3.80.0.0/12", country="US", registry="arin", name="AMAZON-AES - Amazon.com, Inc., US"
        ),
        "10.0.0.1": "no AS announces 10.0.0.1",
        "192.0.2.77": (
            "several ASes announce 192.0.2.77: 64496 64497 | 192.0.2.77   | 192.0.2.0/24        | XX | other    | "
            "2026-01-01 | EXAMPLE - Example Networks, XX"
        ),
        "192.0.2.1": "the IP-to-ASN reply holds no row for 192.0.2.1",
    }


@pytest.mark.unit
@pytest.mark.assertion("PLACE-20")
def test_the_several_ases_of_one_operator_are_one_network():
    """AWS's AS14618 and AS16509 share the organisation Amazon.com, Inc., so their hosts are one network; Google
    Cloud's AS396982 and AS15169 another; Hetzner's AS24940, whose name has no handle, a third. Networks by AS number
    alone would let two AWS boxes sit side by side, a hop that never leaves Amazon's network."""
    found = parse(REPLY, ADDRESSES)
    keys = {address: origin.network_keys() for address, origin in found.items() if isinstance(origin, Origin)}

    network_of = sites(ADDRESSES, keys)

    assert network_of["3.80.0.1"] == network_of["52.94.0.1"]
    assert network_of["34.34.0.1"] == network_of["8.8.8.8"]
    assert len({network_of[address] for address in ADDRESSES}) == 3


@pytest.mark.unit
@pytest.mark.assertion("PLACE-37")
def test_an_address_a_clouds_organisation_announces_is_that_clouds():
    """Both of AWS's ASes, AS14618 and AS16509, are AWS's and both of Google Cloud's, AS396982 and AS15169, are Google
    Cloud's, by the organisation each registry name holds, and Hetzner's AS24940 is no cloud's. A name read wrong would
    let the alternating ring seat a vast host on Amazon's network between two GCP boxes, two clouds side by side."""
    found = parse(REPLY, ADDRESSES)

    assert {address: origin.cloud for address, origin in found.items() if isinstance(origin, Origin)} == {
        "3.80.0.1": "aws",
        "52.94.0.1": "aws",
        "34.34.0.1": "gcp",
        "8.8.8.8": "gcp",
        "88.99.0.1": None,
    }
