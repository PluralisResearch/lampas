"""The box's half of ring placement's trace: the route from this box to a peer's public address as traceroute -n finds
it by each probe method of PROBES, UDP datagrams and ICMP echo requests, and the source address the kernel sends from
toward that address, printed as one JSON line, the `Routed` message of `placement.messages`; and with `--egress`, the
way out toward the peer, that source address and the device the kernel's route from it leaves through, the `Egress`
message. `placement.trace` copies this file to each hop's source box and runs it over ssh. It imports nothing but the
standard library, since the box's own python3 runs it and the box holds nothing else of ours.

Some networks' routers answer one probe method and drop the other: the routers where Czech networks meet, directly or
at NIX.CZ, answered ICMP probes where UDP ones drew nothing between the source's routers and the destination. So the
route is traced by both, at once, and the operator takes the proof from either (`trace.leaves`).

The source is the local address of a UDP socket connected to the target at the discard port, in the target's address
family: a UDP connect asks the kernel's routing table, every routing rule included, and sends no packet. It's the
address the box's QUIC endpoint binds, so the socket a stage offers its peers is the one the hop's trace leaves from,
and the one the probe binds. A box with a public address reports that address, and a box behind a forwarded port its
private interface's. ip route get would name the same address, but it needs iproute2 on the box.

Each traceroute ends by its own bounds, `--max-hops` TTLs each probed ROUTE_PROBES times and waited for `--wait-s`,
and the two run at once, so the trace takes the longer one's time and the operator's ssh call, which bounds the whole
run, needs no more than it did for one. A probe's traceroute that exits nonzero, as ICMP's does where the box may open
neither a raw socket nor an ICMP datagram socket, is that probe's error, beside whatever rows it printed; a traceroute
that is missing, and a target the kernel has no route to, are the message's.
"""

import argparse
import ipaddress
import json
import os
import re
import shutil
import socket
import struct
import subprocess
import sys
from collections.abc import Iterator
from subprocess import PIPE
from typing import Final

# why: traceroute's probes per TTL, its default, so a row shows the routers a TTL's parallel paths cross
ROUTE_PROBES: Final = 3
# why: each probe method by its name in the message and traceroute's option for it: UDP datagrams, its default, which
# need no privilege, and ICMP echo requests, which it sends from an ICMP datagram socket where the box may open no raw
# one, as a vast container without CAP_NET_RAW may
PROBES: Final = (("udp", ()), ("icmp", ("-I",)))
# why: in traceroute -n's rows a round trip is a decimal number and an address a dotted quad or a word with a colon;
# every other word (a star, the unit, an annotation such as !H) is neither. The operator's contract parses each
# address strictly, so a word these let through that is no address refuses the message by name
ROUND_TRIP: Final = re.compile(r"\d+(?:\.\d+)?")
ADDRESS: Final = re.compile(r"(?:\d{1,3}\.){3}\d{1,3}|[0-9A-Fa-f]*:[0-9A-Fa-f:.]+")
MAX_ERROR_CHARS: Final = 200
# why: the discard service's port; the source lookup's connect sends nothing, so no packet ever reaches it
DISCARD_PORT: Final = 9


def line(record: dict[str, object]) -> str:
    """A message as the one JSON line the box prints, with no NaN or infinity, which no contract takes."""
    return json.dumps(record, allow_nan=False)


def routed(
    target: str, source: str | None, routes: list[dict[str, object]], error: str | None = None
) -> dict[str, object]:
    """The route to `target` from the box's `source` address, None when the kernel has no route there, by each probe
    method (`probed`), and the error that kept the probes from running or the source from being found, None when
    neither did."""
    return {"target": target, "source": source, "routes": routes, "error": error}


def probed(probe: str, printed: str, stderr: str, status: int) -> dict[str, object]:
    """One probe method's route: its name, each TTL's answering addresses and round trips in order (`route_hops`),
    traceroute's lines as it `printed` them, and the error that cut it short, from its exit `status` and `stderr`,
    None when it ran to its end."""
    failed = None if status == 0 else f"traceroute exited {status}: {stderr.strip()[:MAX_ERROR_CHARS]}"
    return {"probe": probe, "hops": route_hops(printed), "printed": printed.splitlines(), "error": failed}


def source_toward(target: str) -> tuple[str | None, str | None]:
    """The address the kernel sends from toward `target`, the local address of a UDP socket of the target's family
    connected to it at DISCARD_PORT, which sends no packet; or None and why, when the kernel has no route there."""
    family = socket.AF_INET6 if isinstance(ipaddress.ip_address(target), ipaddress.IPv6Address) else socket.AF_INET
    try:  # boundary: the kernel's route lookup, which refuses a target it has no route to
        with socket.socket(family, socket.SOCK_DGRAM) as lookup:
            lookup.connect((target, DISCARD_PORT))
            return str(lookup.getsockname()[0]), None
    except OSError as error:
        return None, f"no route to {target}: {error.strerror or error}"


def route_hops(text: str) -> list[dict[str, object]]:
    """traceroute -n's rows as hops: each TTL's distinct answering addresses and every round trip in ms, in order."""
    hops: list[dict[str, object]] = []
    for row in text.splitlines():
        words = row.split()
        if not words or not words[0].isdigit():
            continue
        addresses: list[str] = []
        rtt_ms: list[float] = []
        for word in words[1:]:
            if ROUND_TRIP.fullmatch(word):
                rtt_ms.append(float(word))
            elif ADDRESS.fullmatch(word) and word not in addresses:
                addresses.append(word)
        hops.append({"ttl": int(words[0]), "addresses": addresses, "rtt_ms": rtt_ms})
    return hops


def route(target: str, max_hops: int, wait_s: float) -> dict[str, object]:
    """The route to `target` (`routed`) from the box's source toward it (`source_toward`) and traceroute -n by each
    probe method of PROBES (`probed`), at most `max_hops` TTLs, each probed ROUTE_PROBES times and waited for `wait_s`;
    the two traceroutes both start before either is read, so they run at once. Each prints a few kilobytes, under a
    pipe's buffer, so the second never blocks while the first is read."""
    source, unrouted = source_toward(target)
    if (traceroute := shutil.which("traceroute")) is None:
        return routed(target, source, [], "; ".join(filter(None, [unrouted, "traceroute is not installed"])))
    bounds = ["-n", "-q", str(ROUTE_PROBES), "-w", f"{wait_s:g}", "-m", str(max_hops), target]
    started = [
        (probe, subprocess.Popen([traceroute, *option, *bounds], stdout=PIPE, stderr=PIPE, text=True))  # noqa: S603  # why: a fixed program
        for probe, option in PROBES
    ]
    routes = [probed(probe, *process.communicate(), process.returncode) for probe, process in started]
    return routed(target, source, routes, unrouted)


# why: rtnetlink(7)'s route query, the one `ip route get <target> from <source>` sends: a netlink header, a struct
# rtmsg with the family's full prefix lengths, then the target and the source as RTA_DST and RTA_SRC. The kernel looks
# the route up as it does for a socket bound to that source, every routing rule included, and answers inside the send
# with an RTM_NEWROUTE whose RTA_OIF is the output device's index, or an NLMSG_ERROR holding the negative errno
RTM_NEWROUTE: Final = 24
RTM_GETROUTE: Final = 26
NLMSG_ERROR: Final = 2
NLM_F_REQUEST: Final = 1
RTA_DST: Final = 1
RTA_SRC: Final = 2
RTA_OIF: Final = 4
# why: an attribute's type without the nested and byte-order flags netlink keeps in its two top bits
NLA_TYPE_MASK: Final = 0x3FFF
NLMSGHDR: Final = struct.Struct("=IHHII")
RTMSG: Final = struct.Struct("=BBBBBBBBI")
RTATTR: Final = struct.Struct("=HH")
ERRNO: Final = struct.Struct("=i")
INDEX: Final = struct.Struct("=I")
ALIGN: Final = 4
# why: the answer to one route query is one message of a few hundred bytes, which this holds whole
ANSWER_BYTES: Final = 8192


def egressed(target: str, source: str | None, interface: str | None, error: str | None) -> dict[str, object]:
    """The way out toward `target`, the `Egress` message: the source address the kernel sends from, the device its
    route leaves through, and the error that left either unknown, None when neither was."""
    return {"target": target, "source": source, "interface": interface, "error": error}


def _attribute(kind: int, value: bytes) -> bytes:
    """One route attribute: its length and type, its value, then padding to the attribute alignment."""
    size = RTATTR.size + len(value)
    return RTATTR.pack(size, kind) + value + bytes(-size % ALIGN)


def _attributes(data: bytes) -> Iterator[tuple[int, bytes]]:
    """Each route attribute in `data`, as its type and its value."""
    offset = 0
    while offset + RTATTR.size <= len(data):
        size, kind = RTATTR.unpack_from(data, offset)
        if size < RTATTR.size:
            return
        yield kind & NLA_TYPE_MASK, data[offset + RTATTR.size : offset + size]
        offset += size + (-size % ALIGN)


def _route_query(request: bytes) -> bytes | None:
    """The kernel's answer to one rtnetlink request, which it queues inside the send; None on a system without
    rtnetlink, any but Linux."""
    if sys.platform != "linux":
        return None
    with socket.socket(socket.AF_NETLINK, socket.SOCK_RAW, socket.NETLINK_ROUTE) as rtnetlink:
        rtnetlink.send(request)
        return rtnetlink.recv(ANSWER_BYTES)


def output_device(target: str, source: str) -> tuple[str | None, str | None]:
    """The device the kernel's route toward `target` from the local `source` leaves through, under every routing rule,
    as `ip route get <target> from <source>` names it: the RTA_OIF of its answer to an RTM_GETROUTE query; or None and
    why, when it names no route or no device."""
    family = socket.AF_INET6 if isinstance(ipaddress.ip_address(target), ipaddress.IPv6Address) else socket.AF_INET
    destination, origin = socket.inet_pton(family, target), socket.inet_pton(family, source)
    bits = 8 * len(destination)
    body = RTMSG.pack(family, bits, bits, 0, 0, 0, 0, 0, 0) + _attribute(RTA_DST, destination)
    body += _attribute(RTA_SRC, origin)
    answer = _route_query(NLMSGHDR.pack(NLMSGHDR.size + len(body), RTM_GETROUTE, NLM_F_REQUEST, 1, 0) + body)
    if answer is None:
        return None, "the route's device is read from rtnetlink, which only Linux has"
    length, kind, _, _, _ = NLMSGHDR.unpack_from(answer)
    if kind == NLMSG_ERROR:
        (code,) = ERRNO.unpack_from(answer, NLMSGHDR.size)
        return None, f"no route to {target} from {source}: {os.strerror(-code)}"
    routed = dict(_attributes(answer[NLMSGHDR.size + RTMSG.size : length])) if kind == RTM_NEWROUTE else {}
    index = routed.get(RTA_OIF)
    if index is None:
        return None, f"the kernel's route to {target} from {source} names no device"
    return socket.if_indextoname(INDEX.unpack(index)[0]), None


def egress(target: str) -> dict[str, object]:
    """The way out toward `target`: the source address the kernel sends from (`source_toward`), the one the trace
    records, and the device the kernel's route from that source leaves through (`output_device`), so a tunnel a policy
    route sends through is found where the main table's default route, which /proc/net/route lists, names another
    interface, also when that route names another interface's address as its source; and the error that left either
    unknown, None when neither was."""
    source, error = source_toward(target)
    interface = None
    if source is not None:
        interface, error = output_device(target, source)
    return egressed(target, source, interface, error)


def main() -> None:
    """Trace the route to the one target and print its message; with `--egress`, print the way out toward it
    (`egress`) instead, which traces nothing."""
    parser = argparse.ArgumentParser(description="the route from this box to a peer, by traceroute")
    parser.add_argument("target")
    parser.add_argument("--max-hops", type=int)
    parser.add_argument("--wait-s", type=float)
    parser.add_argument(
        "--egress",
        action="store_true",
        help="print the source address toward the target and the device its route leaves through, and trace nothing",
    )
    args = parser.parse_args()
    if args.egress:
        print(line(egress(args.target)), flush=True)  # noqa: T201  # why: stdout is this tool's only channel to the operator
        return
    if args.max_hops is None or args.wait_s is None:
        parser.error("a trace needs --max-hops and --wait-s")
    print(line(route(args.target, args.max_hops, args.wait_s)), flush=True)  # noqa: T201  # why: stdout is this tool's only channel to the operator


if __name__ == "__main__":
    main()
