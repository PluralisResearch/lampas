"""The port of a ring's link on a candidate box, for ring placement's host check (`network.host_check`): which of the
box's free mapped TCP ports it takes, and the probe of that port, or of the provider's UDP port, from outside.

A ring's transport (`pluralis.contracts.transports.TRANSPORTS`) decides both by its wire alone. Over UDP, QUIC's link
takes the provider's UDP port (`Candidate.quic_port`), probed by a datagram echo (`udp_probe`). Over TCP, a TLS link
takes the box's highest free mapped TCP port, which on a cloud box is the one its rules open to the operator beside ssh
(`pluralis.cli.aws.RING_TCP_PORT`), probed by a nonce echoed on a socket that runs the transport's congestion
controller (`tcp_probe`); the lowest two stay the probe's and the bursts'.
"""

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Final

from pluralis.cli.box import Box
from pluralis.cli.placement.records import HostCheck
from pluralis.cli.placement.seed_records import Candidate
from pluralis.cli.tcp_probe import tcp_problem
from pluralis.cli.udp_probe import udp_problem
from pluralis.contracts.transports import TRANSPORTS, Wire

# why: the probe listener and the bursts each need one free mapped TCP port, and a ring whose links run over TCP one
# more for its link; one whose links run over UDP takes the provider's UDP port (`Candidate.quic_port`)
PORTS_NEEDED: Final[Mapping[Wire, int]] = {"udp": 2, "tcp": 3}
# why: the one line a candidate with no port for the ring's link is kept out with, by its link's wire
NO_LINK_PORT: Final[Mapping[Wire, str]] = {
    "udp": "the provider maps no UDP port for the ring's QUIC link",
    "tcp": "no free mapped TCP port is left for the ring's link",
}


def picked_ports(free: Sequence[int], wire: Wire) -> tuple[int | None, int | None, int | None]:
    """The probe's, the bursts' and, on a ring whose links run over TCP, the link's port, from `free`, the box's
    mapped TCP ports it can bind in ascending order: the lowest two, and the highest for the link, which a cloud box's
    rules open to the operator for the host check (`aws.RING_TCP_PORT`), whichever port a vast provider holds; all
    None when fewer are free than the ring's `wire` needs (PORTS_NEEDED)."""
    if len(free) < PORTS_NEEDED[wire]:
        return None, None, None
    return free[0], free[1], free[-1] if wire == "tcp" else None


def link_port(candidate: Candidate, check: HostCheck | None, transport: str) -> tuple[int, int] | None:
    """The port the ring's link binds on the box and the host port the provider maps to it, by the `transport`'s wire:
    over UDP the provider's UDP port (`Candidate.quic_port`), over TCP the host `check`'s ring port; None when the
    provider maps no UDP port, or no check or no free mapped TCP port is left for the link."""
    if TRANSPORTS[transport].wire == "udp":
        return candidate.quic_port
    if check is None or check.ring_port is None:
        return None
    return check.ring_port, candidate.tcp_ports[str(check.ring_port)]


def ring_port_problems(
    candidate: Candidate, box: Box, check: HostCheck, transport: str, wait_s: float, logs: Path
) -> list[str]:
    """Why the box's port for the ring's link (`link_port`) cannot serve, by its `transport`'s wire, each try of its
    probe waiting `wait_s` and its echo's start logged under `logs`. Over UDP: the provider maps none, its echo did not
    start, or a datagram this machine sends to its public address and mapped port gets no echo from that same address
    (`udp_probe.udp_problem`). Over TCP: none is free, the box won't run the transport's congestion controller, its
    echo did not start, or a nonce this machine sends to its public address and mapped port doesn't come back
    (`tcp_probe.tcp_problem`). Nothing when it serves."""
    declared = TRANSPORTS[transport]
    port = link_port(candidate, check, transport)
    if port is None:
        return [NO_LINK_PORT[declared.wire]]
    inner, public = port[0], (candidate.public_ip or "", port[1])
    log = logs / f"{candidate.name}-{declared.wire}.log"
    if declared.wire == "udp":
        problem = udp_problem(box, inner, public, wait_s=wait_s, log=log)
    else:
        problem = tcp_problem(box, inner, public, controller=declared.controller, wait_s=wait_s, log=log)
    return [] if problem is None else [problem]
