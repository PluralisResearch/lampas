"""The plan a ring run's driver reads (PLACE-34, `ring_run.plan_of`): each box's ring link binds the source address its
traces leave from, at the box's port for the seed's transport, and advertises the address its hops were traced to
alone. Placement's fake boxes and stand-in vast CLI (`conftest.py`); the launcher's own code."""

import json

import pytest

from pluralis.cli import ring_run
from pluralis.cli.placement import records
from pluralis.contracts.transports import KEYED

NAMES = ("b1", "b2", "b3")


@pytest.mark.model
@pytest.mark.assertion("PLACE-34")
@pytest.mark.parametrize("transport", KEYED)
def test_each_box_binds_its_traces_source_and_advertises_its_traced_address_alone(fake_net, tmp_path, transport):
    """In a ring of three whose trace record names each box's own source on both its outgoing traces, b1 127.0.0.11,
    b2 the IPv6 fd00::12 and b3 127.0.0.13, placed on TLS and on QUIC, the plan names the seed's transport and binds
    each stage, the tail too, on its box's source at the box's own port for that transport's link, on TLS the TCP
    ring port its host check took and on QUIC its UDP port, an IPv6 source in brackets as a socket address takes it,
    and advertises the address its hops were traced to, the box's 127.0.0.1, alone, at the host port the provider
    maps to that port. A plan that bound every address would offer each peer every address of the box, so a link
    could leave its traced pair; one that took a box's source from a trace toward it, its neighbour's, would bind an
    address the box doesn't hold; one that wrote fd00::12:<port> would name no address a stage's `--bind` parses; one
    that bound a TLS ring's stages on their UDP ports would start them where no TCP mapping reaches; and one that kept
    the plan's own default in place of the seed's transport would start a QUIC ring's stages over TLS."""
    net = fake_net(list(NAMES))
    place_dir = net.placed(tmp_path / "vast", transport=transport)
    sources = {"b1": "127.0.0.11", "b2": "fd00::12", "b3": "127.0.0.13"}
    trace = max((place_dir / records.TRACES).glob("*.json"))
    record = json.loads(trace.read_text())
    trace.write_text(json.dumps(record | {"hops": [h | {"source": sources[h["src"]]} for h in record["hops"]]}))
    (b1_inner, b1_public), (b2_inner, b2_public), (b3_inner, b3_public) = (net.link(name, transport) for name in NAMES)

    plan = ring_run.plan_of(ring_run.placed_ring(place_dir))

    assert plan.transport == transport
    assert [(stage.bind, stage.advertise) for stage in (*plan.stages, plan.tail)] == [
        (f"127.0.0.11:{b1_inner}", f"127.0.0.1:{b1_public}"),
        (f"[fd00::12]:{b2_inner}", f"127.0.0.1:{b2_public}"),
        (f"127.0.0.13:{b3_inner}", f"127.0.0.1:{b3_public}"),
    ]
