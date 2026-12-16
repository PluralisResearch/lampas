"""The box's half of ring placement's survey: ICMP echoes and the don't-fragment path MTU sweep to a peer through ping,
iperf3's bulk TCP rate to a peer and its one-off server, and rounds of sequence-numbered UDP datagrams at a frame's
size and a paced rate with their receiver, each printed as one JSON line, a message of `placement.messages`.
`placement.survey` copies this file to each box and runs one command per ssh call. It imports nothing but the standard
library, since the box's own python3 runs it and the box holds nothing else of ours.

ping and iperf3 end by their own bounds (a count and a wait, a test's length), the server and the receiver by their
`--seconds`, and the operator's ssh call bounds each run. A program that is missing or fails exits this tool nonzero
with why on stderr, which the operator refuses by name; ping's exit 1, no echo came back, is a measurement.

Precedent: the latency studies' ICMP and iperf3 runs, and RFC 4737's reordering metric for the datagrams. Each datagram
carries its 8-byte big-endian sequence number, counted from 0 over every round, and the sender ends with END_SEQUENCE
sent END_COPIES times, after which the receiver reads on for DRAIN_S unless every datagram arrived. A datagram is a
duplicate when its sequence arrived before, and reordered (RFC 4737, Type-P-Reordered) when its sequence is under the
next one expected, one past the highest that arrived, or when it arrives after END, which the sender sent last. Each
end reads its network namespace's UDP buffer drops (/proc/net/snmp) before and after, so a datagram a socket dropped on
the box is told apart from one the path lost.
"""

import argparse
import json
import math
import re
import select
import socket
import struct
import subprocess
import threading
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Final

SEQUENCE: Final = struct.Struct(">Q")
END_SEQUENCE: Final = (1 << 64) - 1
END_COPIES: Final = 3
# units: seconds. The sender releases a quantum of its rate at once, noq's pacer's 2 ms burst
QUANTUM_S: Final = 0.002
# units: seconds of silence after which the receiver takes the sender as ended, its ENDs lost
IDLE_S: Final = 5.0
# units: seconds the receiver reads on after the sender's first END, since the sender sends its ENDs straight after its
# last datagram and a path that reorders can deliver a datagram behind one; far past a path's reordering, which spans
# ms, and short beside a round's `--seconds`
DRAIN_S: Final = 0.5
# units: bytes a receiver asks for in its socket's buffer, so a whole round arriving in one burst waits in it
RECEIVE_BUFFER_B: Final = 8 << 20
# why: Linux's SO_RCVBUFFORCE, which passes net.core.rmem_max with CAP_NET_ADMIN (bit 12 of the effective set), which a
# container's root may lack; Python's socket module names neither
SO_RCVBUFFORCE: Final = 33
CAP_NET_ADMIN: Final = 12
STATUS: Final = Path("/proc/self/status")
SNMP: Final = Path("/proc/net/snmp")
# units: bytes of IPv4 header and ICMP echo header around ping's payload
ICMP_IPV4_HEADERS: Final = 28
# units: seconds between a sweep's echoes of one size, ping's floor for a user who isn't root
SWEEP_INTERVAL_S: Final = 0.2
ANY_ADDRESS: Final = "0.0.0.0"  # noqa: S104  # why: the mapped port must be reachable from the other candidates
# why: one reply line of iputils ping -n: its sequence, its round trip in ms and, for a second reply, (DUP!)
REPLY: Final = re.compile(r"icmp_seq=(\d+) .*time=(\d+(?:\.\d+)?) ms( \(DUP!\))?")
TRANSMITTED: Final = re.compile(r"(\d+) packets transmitted")
RECEIVED: Final = re.compile(r"(\d+) received")
LISTENING: Final = "Server listening"
MAX_ERROR_CHARS: Final = 300


def line(record: dict[str, object]) -> str:
    """A message as the one JSON line the box prints, with no NaN or infinity, which no contract takes."""
    return json.dumps(record, allow_nan=False)


def emit(record: dict[str, object]) -> None:
    """One message on stdout, flushed, so the operator reads it while the command still runs."""
    print(line(record), flush=True)  # noqa: T201  # why: stdout is this tool's only channel to the operator


def ready(port: int) -> dict[str, object]:
    """A server bound `port` and waits for its one peer."""
    return {"ready": port}


def echoed(sent: int, rtt_ms: list[float], duplicates: int) -> dict[str, object]:
    """ICMP echoes to one peer: how many ping sent, the round trip of each first reply in ms, and the second
    replies."""
    return {"sent": sent, "rtt_ms": rtt_ms, "duplicates": duplicates}


def swept(passed: list[int], failed: list[int]) -> dict[str, object]:
    """The IPv4 packet sizes in bytes whose don't-fragment echoes got a reply, and those that got none."""
    return {"passed": passed, "failed": failed}


def bulk(streams: int, report: dict[str, Any]) -> dict[str, object]:
    """iperf3's TCP run over `streams` streams from its JSON `report`: the rates sent and received in Mbit/s over the
    measured seconds and the sender's retransmits, absent where the kernel doesn't count them."""
    out, back = report["end"]["sum_sent"], report["end"]["sum_received"]
    return {
        "streams": streams,
        "sent_mbit_s": round(out["bits_per_second"] / 1e6, 1),
        "received_mbit_s": round(back["bits_per_second"] / 1e6, 1),
        "retransmits": out.get("retransmits"),
    }


def served(clean: bool) -> dict[str, object]:
    """Whether the one-off iperf3 server ended its test cleanly before its `--seconds` ran out."""
    return {"served": clean}


def sent(count: int, late: int, spans_ms: list[float], drops: int | None) -> dict[str, object]:
    """A sender's datagrams: how many it sent, the rounds it began more than a quantum late, the median and longest
    time from a round's first datagram to its last in ms, and its namespace's UDP send-buffer drops, absent off
    Linux."""
    ordered = sorted(spans_ms)
    return {
        "sent": count,
        "late_rounds": late,
        "span_ms_p50": round(ordered[len(ordered) // 2], 3),
        "span_ms_max": round(ordered[-1], 3),
        "sndbuf_errors": drops,
    }


class Tally:
    """The datagrams a receiver took, by sequence: the distinct ones, the duplicates, the reordered (RFC 4737), the
    strays and the rounds missing any, against `rounds` rounds of `datagrams` each."""

    def __init__(self, *, rounds: int, datagrams: int) -> None:
        self.datagrams = datagrams
        self.seen = bytearray(rounds * datagrams)
        self.received = self.duplicates = self.reordered = self.strays = 0
        self.next_expected = 0
        self.end = False

    def add(self, sequence: int) -> None:
        """Count one datagram's sequence; one past the rounds asked for is a stray."""
        if sequence >= len(self.seen):
            self.strays += 1
        elif self.seen[sequence]:
            self.duplicates += 1
        else:
            self.seen[sequence] = 1
            self.received += 1
            if sequence < self.next_expected:
                self.reordered += 1
            else:
                self.next_expected = sequence + 1

    def ended(self) -> None:
        """The sender's END arrived. It went after every datagram, so one that arrives later is reordered."""
        self.end = True
        self.next_expected = len(self.seen)

    def whole(self) -> bool:
        """Whether the END and every datagram arrived, so a later datagram could only be a duplicate."""
        return self.end and self.received == len(self.seen)

    def message(self, buffer_b: int, drops: int | None) -> dict[str, object]:
        """The receiver's message: the counts, the rounds that lost a datagram, its socket's granted buffer and its
        namespace's receive-buffer drops, absent off Linux."""
        size = self.datagrams
        lossy = sum(0 in self.seen[start : start + size] for start in range(0, len(self.seen), size))
        return {
            "expected": len(self.seen),
            "received": self.received,
            "duplicates": self.duplicates,
            "reordered": self.reordered,
            "lossy_rounds": lossy,
            "strays": self.strays,
            "rcvbuf_bytes": buffer_b,
            "rcvbuf_errors": drops,
        }


def udp_counter(name: str) -> int | None:
    """The namespace's UDP counter `name` in /proc/net/snmp, None where there is none, as off Linux."""
    rows = (
        [row.split()[1:] for row in SNMP.read_text().splitlines() if row.startswith("Udp:")] if SNMP.is_file() else []
    )
    counters = dict(zip(rows[0], rows[1], strict=True)) if len(rows) > 1 else {}
    return int(counters[name]) if name in counters else None


def _since(before: int | None, name: str) -> int | None:
    after = udp_counter(name)
    return None if before is None or after is None else after - before


def ping(arguments: Sequence[str]) -> str:
    """ping's output; exit 0 and exit 1 (no echo came back) are measurements, any other is ping failing."""
    command = ["ping", *arguments]
    done = subprocess.run(command, capture_output=True, text=True, check=False)  # noqa: S603  # why: a fixed program
    if done.returncode not in {0, 1}:
        message = f"ping exited {done.returncode}: {done.stderr.strip()[-MAX_ERROR_CHARS:]}"
        raise SystemExit(message)
    return done.stdout


def echoes(target: str, *, count: int, interval_s: float, payload: int, wait_s: float) -> dict[str, object]:
    """`count` echoes of `payload` bytes to `target`, `interval_s` apart, the last waited for `wait_s`."""
    text = ping(["-n", "-c", str(count), "-i", f"{interval_s:g}", "-s", str(payload), "-W", f"{wait_s:g}", target])
    transmitted = TRANSMITTED.search(text)
    if transmitted is None:
        message = "ping printed no summary"
        raise SystemExit(message)
    rtt_ms: list[float] = []
    duplicates = 0
    for match in REPLY.finditer(text):
        if match.group(3):
            duplicates += 1
        else:
            rtt_ms.append(float(match.group(2)))
    return echoed(int(transmitted.group(1)), rtt_ms, duplicates)


def answered(target: str, size: int, *, tries: int, wait_s: float) -> bool:
    """Whether any of `tries` don't-fragment echoes, each an IPv4 packet of `size` bytes, got a reply; one ping
    refuses to send at all, as above its own interface's MTU, got none."""
    flags = ["-n", "-M", "do", "-c", str(tries), "-i", f"{SWEEP_INTERVAL_S:g}", "-W", f"{wait_s:g}"]
    replies = RECEIVED.search(ping([*flags, "-s", str(size - ICMP_IPV4_HEADERS), target]))
    return replies is not None and int(replies.group(1)) > 0


def sweep(target: str, *, low: int, high: int, tries: int, wait_s: float) -> dict[str, object]:
    """The largest IPv4 packet with DF set that gets an echo back from `target`, bisected between `low` and `high`
    bytes: `low` first, and nothing more when it fails; `high` next, and nothing more when it passes; then the halves,
    so every size that passed is under every size that failed."""
    passed: list[int] = []
    failed: list[int] = []

    def tried(size: int) -> bool:
        ok = answered(target, size, tries=tries, wait_s=wait_s)
        (passed if ok else failed).append(size)
        return ok

    if not tried(low) or tried(high):
        return swept(passed, failed)
    while high - low > 1:
        middle = (low + high) // 2
        low, high = (middle, high) if tried(middle) else (low, middle)
    return swept(passed, failed)


def iperf(target: str, port: int, *, streams: int, seconds: float, omit_s: float) -> dict[str, object]:
    """iperf3's TCP run to `target`'s server on `port`, `streams` streams for `seconds` after `omit_s` omitted."""
    command = ["iperf3", "-c", target, "-p", str(port), "-P", str(streams), "-t", f"{seconds:g}", "-O", f"{omit_s:g}"]
    done = subprocess.run([*command, "-J"], capture_output=True, text=True, check=False)  # noqa: S603  # why: a fixed program
    if done.returncode != 0:
        message = f"iperf3 exited {done.returncode}: {done.stdout.strip()[-MAX_ERROR_CHARS:]}"
        raise SystemExit(message)
    return bulk(streams, json.loads(done.stdout))


def serve(port: int, seconds: float) -> dict[str, object]:
    """A one-off iperf3 server on `port`: ready once it says it listens, killed when `seconds` pass first. iperf3
    holds that line in its buffer until it exits when its output is a pipe, as here, unless `--forceflush` is given."""
    command = ["iperf3", "-s", "-1", "-p", str(port), "--forceflush"]
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as server:  # noqa: S603  # why: a fixed program
        timer = threading.Timer(seconds, server.kill)
        timer.daemon = True
        timer.start()
        for text in server.stdout or ():
            if LISTENING in text:
                emit(ready(port))
        status = server.wait()
        timer.cancel()
    return served(status == 0)


def receive(port: int, peer: str, *, rounds: int, datagrams: int, seconds: float) -> dict[str, object]:
    """Take `rounds` rounds of `datagrams` datagrams from `peer`, until its END and every datagram arrived, DRAIN_S
    past its first END, IDLE_S of silence once it started, or `seconds`; a datagram from any other address, or too
    short to hold a sequence, is a stray."""
    tally = Tally(rounds=rounds, datagrams=datagrams)
    buffer = bytearray(1 << 16)
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        granted = _enlarge(sock)
        sock.bind((ANY_ADDRESS, port))
        before = udp_counter("RcvbufErrors")
        emit(ready(port))
        deadline, started = time.monotonic() + seconds, False
        while (left := deadline - time.monotonic()) > 0:
            if not select.select([sock], [], [], min(left, IDLE_S) if started else left)[0]:
                if started:
                    break
                continue
            size, (host, _) = sock.recvfrom_into(buffer)
            if host != peer or size < SEQUENCE.size:
                tally.strays += 1
                continue
            started = True
            if (sequence := SEQUENCE.unpack_from(buffer)[0]) == END_SEQUENCE:
                tally.ended()
                deadline = min(deadline, time.monotonic() + DRAIN_S)
            else:
                tally.add(sequence)
            if tally.whole():
                break
    return tally.message(granted, _since(before, "RcvbufErrors"))


def _enlarge(sock: socket.socket) -> int:
    """Ask for RECEIVE_BUFFER_B in the socket's buffer, past net.core.rmem_max when the process holds CAP_NET_ADMIN,
    and return what the kernel granted."""
    lines = STATUS.read_text().splitlines() if STATUS.is_file() else []
    effective = next((int(row.split()[1], 16) for row in lines if row.startswith("CapEff:")), 0)
    option = SO_RCVBUFFORCE if effective >> CAP_NET_ADMIN & 1 else socket.SO_RCVBUF
    sock.setsockopt(socket.SOL_SOCKET, option, RECEIVE_BUFFER_B)
    return int(sock.getsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF))


def send(
    target: str, port: int, *, rounds: int, datagrams: int, datagram_bytes: int, period_s: float, mbit_s: float
) -> dict[str, object]:
    """`rounds` rounds `period_s` apart, each `datagrams` datagrams of `datagram_bytes` released a quantum of
    `mbit_s` at a time, QUANTUM_S apart, then END_COPIES ENDs."""
    per_quantum = max(1, math.floor(mbit_s * 1e6 / 8 * QUANTUM_S / datagram_bytes))
    payload, spans_ms, late = bytearray(datagram_bytes), list[float](), 0
    before = udp_counter("SndbufErrors")
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        start = time.monotonic()
        for number in range(rounds):
            due = start + number * period_s
            if time.monotonic() > due + QUANTUM_S:
                late += 1
            first = _until(due)
            for quantum, offset in enumerate(range(0, datagrams, per_quantum)):
                _until(first + quantum * QUANTUM_S)
                for index in range(offset, min(offset + per_quantum, datagrams)):
                    SEQUENCE.pack_into(payload, 0, number * datagrams + index)
                    sock.sendto(payload, (target, port))
            spans_ms.append((time.monotonic() - first) * 1e3)
        SEQUENCE.pack_into(payload, 0, END_SEQUENCE)
        for _ in range(END_COPIES):
            sock.sendto(payload, (target, port))
    return sent(rounds * datagrams, late, spans_ms, _since(before, "SndbufErrors"))


def _until(instant: float) -> float:
    """Sleep until the monotonic `instant`, and return the time it woke."""
    if (wait := instant - time.monotonic()) > 0:
        time.sleep(wait)
    return time.monotonic()


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    echo = commands.add_parser("echoes", help="ICMP echoes to a peer")
    mtu = commands.add_parser("mtu", help="the path MTU to a peer, by don't-fragment echoes")
    client = commands.add_parser("iperf", help="iperf3's TCP run to a peer's server")
    server = commands.add_parser("iperf-serve", help="a one-off iperf3 server")
    receiver = commands.add_parser("udp-recv", help="take sequence-numbered datagrams from one peer")
    sender = commands.add_parser("udp-send", help="send sequence-numbered datagrams in paced rounds")
    for command in (echo, mtu, client, sender):
        command.add_argument("target")
    for command in (client, sender):
        command.add_argument("port", type=int)
    for command in (server, receiver):
        command.add_argument("--port", type=int, required=True)
    for command, flags in (
        (echo, (("--count", int), ("--interval-s", float), ("--bytes", int), ("--wait-s", float))),
        (mtu, (("--low", int), ("--high", int), ("--tries", int), ("--wait-s", float))),
        (client, (("--streams", int), ("--seconds", float), ("--omit-s", float))),
        (server, (("--seconds", float),)),
        (receiver, (("--peer", str), ("--rounds", int), ("--datagrams", int), ("--seconds", float))),
        (
            sender,
            (("--rounds", int), ("--datagrams", int), ("--datagram-bytes", int), ("--period-s", float)),
        ),
    ):
        for flag, kind in flags:
            command.add_argument(flag, type=kind, required=True)
    sender.add_argument("--mbit-s", type=float, required=True)
    return parser


def run(args: argparse.Namespace) -> dict[str, object]:
    """The message of the command `args` names."""
    match args.command:
        case "echoes":
            return echoes(
                args.target, count=args.count, interval_s=args.interval_s, payload=args.bytes, wait_s=args.wait_s
            )
        case "mtu":
            return sweep(args.target, low=args.low, high=args.high, tries=args.tries, wait_s=args.wait_s)
        case "iperf":
            return iperf(args.target, args.port, streams=args.streams, seconds=args.seconds, omit_s=args.omit_s)
        case "iperf-serve":
            return serve(args.port, args.seconds)
        case "udp-recv":
            return receive(args.port, args.peer, rounds=args.rounds, datagrams=args.datagrams, seconds=args.seconds)
        case _:
            return send(
                args.target,
                args.port,
                rounds=args.rounds,
                datagrams=args.datagrams,
                datagram_bytes=args.datagram_bytes,
                period_s=args.period_s,
                mbit_s=args.mbit_s,
            )


if __name__ == "__main__":
    emit(run(_parser().parse_args()))
