"""A ring link's shape: the rate and the one-way delay an operator asks every link between two boxes of a kept ring to
run at, the script that makes a box send through it, the script that takes it off again, and the bands a measured hop
is judged within. `ring_links` holds the commands that reach the boxes and `link_measure` the measures.

A box shapes what it sends. For each other box of the ring it holds one netem queue, which releases frames at the
shape's rate, as a link of that rate serialises them, and then holds each for the shape's delay, so a hop's two ends
together add twice the delay to its round trip and each direction runs at its own rate. The queue is netem's alone,
with no child qdisc, since a child that splits a segmented packet leaves netem's count of its queue wrong on kernels
without the 2024 fix, and it holds QUEUE_PACKETS packets, deep enough that a TCP sender's socket buffer fills before
it does, so the link delays and never drops. Only the ring link's own port is shaped, on TCP and UDP: what this box
sends to a peer's listener, at the port it dials that peer on, and what its own listener sends back to that peer.
Placement's probe and burst ports, ICMP and ssh keep the network's own figures, so a part's gate, which holds each
hop to the round trip the search qualified it at (`placement.choice.healthy`), still judges the network under the
shape, and a shape is put on and taken off a kept ring between two parts of one session.

The rate counts each frame's Ethernet bytes, as the kernel's queues do, so TCP's payload runs under it by the headers'
share: 95.6 Mbit/s of a 100 Mbit/s shape at a 1,500-byte MTU, 95.5 at GCP's 1,460.

Precedent: the netem documentation's recipe for one destination, a prio qdisc whose extra band holds a netem queue and
a u32 filter that sends the destination to it, and netem's own rate, which times each packet from the one queued
before it. Changed: one band a peer, matched on the link's port in both directions of a connection. Left out: jitter
and loss, which the operator didn't ask for, and jitter a packet reorders a flow; an ingress shape, since every box
of the ring shapes its own sends; and IPv6, which no placed ring binds.
"""

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Final

import msgspec

from pluralis.cli.durable import replaced
from pluralis.cli.placement.records import Gate

# why: the root qdisc's handle, a major number no tool picks by default, so `CLEAR` removes this command's shape alone
# and `shape_script` tells its own earlier shape from another tool's; band b's queue takes the handle ROOT + b
ROOT: Final = 0x1E00
# why: prio holds 16 bands at most (TCQ_PRIO_BANDS) and the first carries everything unshaped, so a box shapes its
# links to 15 peers at most
MOST_PEERS: Final = 15
# units: packets a peer's queue holds before it drops, each a segmented send of up to 64 KiB. A TCP sender holds at
# most its send buffer in flight, 4 MiB by Linux's default, a few hundred such packets, so the queue never fills
# under TCP and the link only delays; a UDP sender past the rate fills it in about a second and then loses the rest
QUEUE_PACKETS: Final = 10_000
# units: Mbit/s and ms. A shape's rate is above 0 and at most what a 100 Gbit/s card sends; its delay is at most half
# of placement's RETRANSMIT_MS, past which a hop's connect reads as a resent SYN
MOST_MBIT_S: Final = 100_000.0
MOST_DELAY_MS: Final = 500.0
# units: ms and a share. A hop's round trip may differ from its unshaped one plus twice the delay by the larger of
# ROUND_TRIP_SLACK_MS, the connect's own time and the path's drift since the search probed it, and ROUND_TRIP_SHARE of
# the round trip expected, which a path of tens of ms moves by
ROUND_TRIP_SLACK_MS: Final = 1.0
ROUND_TRIP_SHARE: Final = 0.05
# units: shares. A hop carries at least RATE_FLOOR_SHARE of what its streams can carry (`rate_problem`), the headers'
# 4.5% and a window still growing under it, and at most RATE_CEILING_SHARE of the shape's rate, the grain of iperf3's
# own clock above a rate no payload can pass
RATE_FLOOR_SHARE: Final = 0.85
RATE_CEILING_SHARE: Final = 1.02
# units: bytes. What one TCP flow can rely on in flight: under its send buffer's 4 MiB (Linux's tcp_wmem maximum) and
# about half of its receive buffer's 6 MiB (tcp_rmem's) once the kernel's overhead share is taken, so a flow carries at
# most this a round trip, and over a long one less than a fast shape's rate
FLOW_WINDOW_BYTES: Final = 3 * 2**20
# why: a flow's slow start doubles its window each round trip from Linux's initial 10 segments of 1,448 bytes, so it
# reaches FLOW_WINDOW_BYTES after this many round trips, and only a run whose omitted seconds cover them measures the
# window's steady rate
SLOW_START_ROUNDS: Final = math.ceil(math.log2(FLOW_WINDOW_BYTES / (10 * 1448)))
# units: ms. The least round trip the window's rate is taken over, so a loopback hop's sub-microsecond reading never
# divides by zero
LEAST_ROUND_TRIP_MS: Final = 0.01
# why: the IP protocol numbers a link's port is matched under, TCP for the TLS adapter and UDP for QUIC
PROTOCOLS: Final = (6, 17)
# why: a plan's socket address this command matches, four decimal octets with no leading zero, which tc would read as
# octal, and a port from 1
_OCTET: Final = r"(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)"
_PLACE: Final = re.compile(rf"({_OCTET}(?:\.{_OCTET}){{3}}):([1-9]\d{{0,4}})", re.ASCII)
MOST_PORT: Final = 65_535
# why: the session's record of its links' shape, in its run folder
LINKS_FILE: Final = "links.json"
# units: exit statuses of `shape_script`: REFUSED before it changed anything, any other but 0 after it took back
# what it had changed
REFUSED: Final = 3


class Shape(msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True):
    """What every link of a shaped ring runs at: each direction's rate in Mbit/s of Ethernet frames, its one-way
    delay in ms, and the packets its queue holds."""

    mbit_s: Annotated[float, msgspec.Meta(gt=0, le=MOST_MBIT_S)]
    delay_ms: Annotated[float, msgspec.Meta(ge=0, le=MOST_DELAY_MS)]
    queue_packets: Annotated[int, msgspec.Meta(ge=1)] = QUEUE_PACKETS

    @property
    def words(self) -> str:
        """The shape in an operator's line."""
        return f"{self.mbit_s:g} Mbit/s and {self.delay_ms:g} ms each way"


class Links(msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True):
    """A session's record of its links' shape (LINKS_FILE): when a command last changed it, the shape every box of
    the ring holds, None for none, and the roles of the boxes not shown to hold that, each a box a shape or an
    unshape reached, or was about to, whose end the command never saw. It is written naming every box before the
    first is reached and again once each has answered, so a command that stops midway leaves its boxes named."""

    utc: str
    shape: Shape | None
    unsure: list[str] = msgspec.field(default_factory=list[str])


class PartGate(Gate, frozen=True, kw_only=True):
    """A part's copy of the gate it was sent behind (`ring_part.HOPS`): the gate, and the shape its ring's links ran at
    (`Shape.words`), which the gate's probes, on ports the shape leaves alone, can't see; None where the links ran at
    the network's own figures, since the part then keeps the gate's bytes as placement wrote them."""

    shape: str | None = None


def read_part_gate(data: bytes) -> PartGate:
    """A part's gate copy from its bytes, the one reader every reader of it calls, so none decodes it as placement's
    `Gate`, drops the shape and labels an emulated ring a validation (`metrics.run_label`)."""
    return msgspec.json.decode(data, type=PartGate)


def read_links(run_dir: Path) -> Links | None:
    """The record of the links' shape in the session's folder `run_dir`, None when no command wrote one, as on a
    session whose links were never shaped."""
    path = run_dir / LINKS_FILE
    return msgspec.json.decode(path.read_bytes(), type=Links) if path.is_file() else None


def write_links(run_dir: Path, links: Links) -> None:
    """The record of the links' shape, whole and on the disk itself."""
    replaced(run_dir / LINKS_FILE, msgspec.json.format(msgspec.json.encode(links)).decode() + "\n")


@dataclass(frozen=True, slots=True, kw_only=True)
class Peer:
    """Another box of the ring as one box's shape reaches it: its name, and each IPv4 address this box may send the
    ring's frames to with the port its listener is dialled on there."""

    name: str
    places: tuple[tuple[str, int], ...]


def place(socket_address: str) -> tuple[str, int] | None:
    """The IPv4 address and port of `socket_address` as a plan writes one, `address:port`; None for any other, an
    IPv6 address or a name among them, which no filter here matches."""
    found = _PLACE.fullmatch(socket_address)
    if found is None or int(found[2]) > MOST_PORT:
        return None
    return found[1], int(found[2])


def _matches(band: str, address: str, port: int, listen_port: int) -> list[str]:
    """The filters that send one peer's link to its band: under each protocol, what goes to `address` at `port`, the
    peer's listener, and what this box's listener, on `listen_port`, sends back to `address`."""
    lines: list[str] = []
    for protocol in PROTOCOLS:
        to = f"match ip dst {address}/32 match ip protocol {protocol} 0xff"
        for end, number in (("dport", port), ("sport", listen_port)):
            lines.append(
                f'tc filter add dev "$dev" parent {ROOT:x}: protocol ip prio 1 u32 {to} '
                f"match ip {end} {number} 0xffff flowid {band}"
            )
    return lines


def shape_script(shape: Shape, listen_port: int, peers: Sequence[Peer]) -> str:
    """The bash script that shapes what a box sends to each of `peers` on the ring link's port, run as root: the
    box's listener is on `listen_port`. It finds the one device its routes to every peer leave through, refuses,
    exit REFUSED and one line, a device another tool gave a root qdisc, replaces this command's own earlier shape,
    and builds the prio root, a netem queue a peer and the filters into each; a step that fails takes the root back
    off, so a box holds the whole shape or none of it, and the script exits with that step's status. Its last lines
    list the qdiscs and filters the kernel then holds. ValueError for no peer or more than MOST_PEERS."""
    if not 0 < len(peers) <= MOST_PEERS:
        reason = f"a box shapes its links to 1 to {MOST_PEERS} peers, not {len(peers)}"
        raise ValueError(reason)
    addresses = " ".join(address for peer in peers for address, _ in peer.places)
    netem = f"netem delay {round(shape.delay_ms * 1000)}us rate {round(shape.mbit_s * 1e6)}bit"
    build: list[str] = []
    for band, peer in enumerate(peers, start=2):
        build.append(
            f'tc qdisc add dev "$dev" parent {ROOT:x}:{band:x} handle {ROOT + band:x}: {netem} '
            f"limit {shape.queue_packets}"
        )
        for address, port in peer.places:
            build += _matches(f"{ROOT:x}:{band:x}", address, port, listen_port)
    built = "\n".join(build)
    return f"""set -eu
dev=""
for address in {addresses}; do
  via=$(ip -4 -o route get "$address" | sed -n 's/.* dev \\([^ ]*\\).*/\\1/p')
  [ -n "$via" ] || {{ echo "refused: no route to $address names a device"; exit {REFUSED}; }}
  [ -z "$dev" ] || [ "$via" = "$dev" ] || {{
    echo "refused: $address leaves through $via and another peer through $dev, and one device holds the shape"
    exit {REFUSED}
  }}
  dev=$via
done
root=$(tc qdisc show dev "$dev" | sed -n 's/^qdisc \\([^ ]*\\) \\([^ ]*\\) root.*/\\1 \\2/p')
case "$root" in
  "prio {ROOT:x}:") tc qdisc del dev "$dev" root ;;
  *" 0:") ;;
  *)
    echo "refused: $dev holds the root qdisc $root, neither the kernel's default nor this command's"
    exit {REFUSED}
    ;;
esac
modprobe sch_netem 2>/dev/null || true
made=0
trap 'if [ "$made" = 1 ]; then tc qdisc del dev "$dev" root 2>/dev/null || true; fi' EXIT
tc qdisc add dev "$dev" root handle {ROOT:x}: prio bands {len(peers) + 1} priomap{" 0" * 16}
made=1
{built}
made=0
tc qdisc show dev "$dev"
tc filter show dev "$dev"
echo "shaped $dev"
"""


# why: the bash script that takes this command's shape off a box, run as root: every device whose root qdisc is the
# shape's loses it, which gives the device its default queues back, and a box that holds none loses nothing, so it
# is asked of a box whatever state an earlier command left it in
CLEAR: Final = f"""set -eu
cleared=0
for dev in $(tc qdisc show | sed -n 's/^qdisc prio {ROOT:x}: dev \\([^ ]*\\) root.*/\\1/p'); do
  tc qdisc del dev "$dev" root
  cleared=$((cleared + 1))
done
echo "cleared $cleared"
"""


def stream_count(streams: int) -> str:
    """An iperf3 run's stream count as a line says it, `1 stream` or `4 streams`."""
    return f"{streams} stream" if streams == 1 else f"{streams} streams"


def round_trip_problem(shape: Shape, unshaped_ms: float, median_ms: float | None) -> str | None:
    """Why a hop's median connect round trip on the link's port, `median_ms`, isn't the shape's: None when it is the
    hop's unshaped round trip plus twice the delay within the larger of ROUND_TRIP_SLACK_MS and ROUND_TRIP_SHARE of
    that sum; a hop no connect crossed has no median and so no round trip to judge."""
    if median_ms is None:
        return "no connect crossed it"
    expected = unshaped_ms + 2 * shape.delay_ms
    if abs(median_ms - expected) <= max(ROUND_TRIP_SLACK_MS, ROUND_TRIP_SHARE * expected):
        return None
    return (
        f"its round trip is {median_ms:.2f} ms where the shape gives {expected:.2f}, the {unshaped_ms:.2f} it "
        f"qualified at and {shape.delay_ms:g} each way"
    )


def rate_problem(
    shape: Shape,
    streams: int,
    round_trip_ms: float | None,
    omit_s: float,
    sent_mbit_s: float,
    received_mbit_s: float,
) -> str | None:
    """Why an iperf3 run of `streams` streams, its first `omit_s` seconds left out, over a hop whose round trip under
    the shape is `round_trip_ms` isn't the shape's: None when it carried at most RATE_CEILING_SHARE of the rate and at
    least RATE_FLOOR_SHARE of what it can carry. That is the shape's rate, or less where the streams' windows
    (FLOW_WINDOW_BYTES each) carry less a round trip: one stream at 1 Gbit/s and 20 ms each way carries about 620
    Mbit/s on a link that holds the shape. A run whose omitted seconds don't cover its slow start (SLOW_START_ROUNDS
    round trips) averages under its window's rate on a link that holds the shape, so its floor can't be judged and the
    run is named with the --omit-s that would; with no round trip known, the hop already named for its unshaped
    connects, only the ceiling is judged. It reads the larger of the run's two rates for the floor, since a receiver's
    reads low by the time an older iperf3 waits at a test's end, and the smaller for the ceiling, since a sender's
    also counts what it left in the queue."""
    carried, passed = max(sent_mbit_s, received_mbit_s), min(sent_mbit_s, received_mbit_s)
    if passed > RATE_CEILING_SHARE * shape.mbit_s:
        return f"{stream_count(streams)} carried {passed:g} Mbit/s, over the shape's {shape.mbit_s:g}"
    if round_trip_ms is None:
        return None
    ramp_s = SLOW_START_ROUNDS * round_trip_ms / 1e3
    if ramp_s > omit_s:
        return (
            f"{stream_count(streams)}'s floor isn't judged: slow start takes about {ramp_s:.2g} s at its "
            f"{round_trip_ms:.4g} ms round trip, past the {omit_s:g} s omitted; measure with --omit-s "
            f"{math.ceil(ramp_s)}"
        )
    windowed = streams * FLOW_WINDOW_BYTES * 8 / max(round_trip_ms, LEAST_ROUND_TRIP_MS) / 1e3
    carriable = min(shape.mbit_s, windowed)
    if carried < RATE_FLOOR_SHARE * carriable:
        return f"{stream_count(streams)} carried {carried:g} Mbit/s, under {RATE_FLOOR_SHARE:.0%} of {carriable:.4g}"
    return None
