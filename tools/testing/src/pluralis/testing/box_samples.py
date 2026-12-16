"""Each second's use of a stage's box, one JSON line a second in the stage's records (SAMPLES_FILE): each card's
utilisation, memory, SM clock, power and temperature, the host's CPU and memory, the bytes each network interface
sent and received, and the TCP state of each connection on the ring's ports, so a slow round can be traced to a
stage's card, CPU or link.

Usage, beside a stage on its box:

    python -m pluralis.testing.box_samples --out FILE [--interval-s S] [--max-bytes N] [--port P]...

A remote stage's script runs it beside the stage and ends it once the stage exits (`pluralis.cli.remote`), and
`bench run` runs it on the tail's box while the ring serves (`sampled`), so on every box it stops with the part, and
the part's pulls bring the file home with the stage's records. Each line is a `Sample`, its cards' readings None when
there are none, with `cards_missing` saying why: no nvidia-smi on the box, an nvidia-smi that ended, or none of its
readings newer than two intervals; a field a card doesn't report is None. Nothing missing is ever filled in. The cards
come from one `nvidia-smi --query-gpu` loop that runs as long as the sampler, so the driver is set up once rather than
each second; the host and the interfaces from psutil, which reads the kernel's own counters (`/proc/stat`,
`/proc/meminfo` and `/proc/net/dev` on Linux). CPU is the share of all CPUs' time spent busy since the line before; an
interface's bytes are its counters since boot, so a line lost or late loses no traffic. The ticks fall on one grid from
the start, so lines stay `interval_s` apart, and a tick the box ran too late for is skipped, never written twice.

A sampler's first line, a `Started`, holds the kernel's release and the TCP settings of the box's network namespace
that shape a ring connection's window: the socket buffers' bounds (tcp_rmem, tcp_wmem), the floor under the
retransmission timeout (tcp_rto_min_us, Linux 6.11 on), the default congestion controller and whether an idle
connection restarts its window (tcp_slow_start_after_idle), each None where the kernel has no such file. Each `--port`
names a ring port, the stage's own and the one it dials its successor at, and each line then lists every TCP connection
whose local or remote port is one of them, as `ss -tin` reads it from the kernel's socket table through sock_diag: its
window, retransmissions, timers, delivery rate and the time it spent limited by the peer's receive window or its own
send buffer, which say what bounds a hop. ss leaves out a counter that is zero and a field the kernel doesn't report,
so such a field is None. ss runs once a line, writing into a file the sampler keeps open, so no answer is too large to
wait for; a box without ss, an ss that fails and one that gives no answer within SS_S are said in
`connections_missing`, and nothing is filled in. A TCP_INFO read inside the transport would need an `unsafe` module,
and ss reads the same kernel fields with none.

The file never passes `max_bytes`. The line that wouldn't fit beside the room kept for the last one is not written: an
`Ended` line says why instead, and the sampler exits 0. It ends the same way on TERM, which its stage's script sends,
and when its parent ends, so it never outlives the process that started it by more than one interval; its nvidia-smi is
ended first. The precedent is the benchmark protocol's per-box record: `nvidia-smi --query-gpu` in a loop and the
kernel's network counters, in each stage's records folder.
"""

import argparse
import itertools
import os
import platform
import re
import selectors
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from types import FrameType
from typing import IO, Final, Self, cast

import msgspec
import psutil

# why: the cards' fields, in the order nvidia-smi prints them; each is a number, or a bracketed word such as [N/A] or
# [Not Supported] for a field the card doesn't report
CARD_FIELDS: Final = "index,utilization.gpu,memory.used,memory.total,clocks.sm,power.draw,temperature.gpu"
# units: seconds the sampler gives its nvidia-smi to end after TERM, and as long again after KILL; a card that hangs
# can hold nvidia-smi in the driver
STOP_S: Final = 2.5
# units: bytes. Below this a file holds no line beside the room kept for its last one
LEAST_BYTES: Final = 4096
# units: bytes read from nvidia-smi's output at once, more than its lines for eight cards
READ_BYTES: Final = 65536
# why: why a sampler ends, each the `why` of its file's last line
BOUND, TERMED, ORPHANED = "the file reached its bound of {} bytes", "TERM", "the process that started it ended"
# units: seconds ss may take before the sampler ends it; it reads the socket table through sock_diag in milliseconds
SS_S: Final = 1.0
# units: ms. Linux's default floor under a connection's retransmission timeout (TCP_RTO_MIN, include/net/tcp.h). A
# timeout under it means a lowered tcp_rto_min_us or a route's rto_min, which the decode keep-warm's trigger assumes no
# ring connection has. The flag compares with the floor alone, since on a default host an end that only acknowledges
# can sit at the floor itself, rto:200 beside rtt:0.023, not at the floor plus its round trip
TCP_RTO_MIN_MS: Final = 200
# why: the kernel's IPv4 TCP settings of the sampler's network namespace, which the stage beside it shares
TCP_SETTINGS: Final = Path("/proc/sys/net/ipv4")
# why: the fields ss prints as a name, a space and a rate in bit/s, whole with -n; every other field is name:value
RATES: Final = frozenset({"send", "pacing_rate", "delivery_rate"})
# why: the columns of the line that names a connection with -H: its state, both queues, its local and remote address
SOCKET_COLUMNS: Final = 5
DECIMAL: Final = re.compile(r"\d+(?:\.\d+)?(?:e[+-]\d+)?")
# why: a whole number of ms as ss prints a time, alone (`busy:6ms`) or with its share of the busy time
# (`rwnd_limited:5ms(83.3%)`)
WHOLE_MS: Final = re.compile(r"(\d+)ms")
WHOLE_BPS: Final = re.compile(r"(\d+)bps")
HIGHEST_PORT: Final = 65535


def _is_port(port: int) -> bool:
    """Whether `port` is a TCP port a connection can use, 1 to HIGHEST_PORT."""
    return 0 < port <= HIGHEST_PORT


@dataclass(frozen=True, slots=True, kw_only=True)
class Sampling:
    """How a box is sampled: a line each `interval_s` seconds, a file of at most `max_bytes`, and the ring ports
    whose TCP connections each line lists, none when `ports` is empty."""

    interval_s: float = 1.0
    # units: bytes. Half the part pull's per-file cap (`ring_part.PART_COPY_BYTES`, 64 MiB), so the file always comes
    # home; a box with one card and four interfaces writes about 450 bytes a line, so the bound holds about 20 hours,
    # and a ring stage's four connections, about 410 bytes each with every field printed, bring that to about 4 hours
    max_bytes: int = 32 * 2**20
    ports: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        """Refuse an interval that isn't above 0, a bound below LEAST_BYTES and a port outside 1 to HIGHEST_PORT."""
        if not self.interval_s > 0 or self.max_bytes < LEAST_BYTES or not all(map(_is_port, self.ports)):
            reason = (
                f"a sample's interval must be above 0, its file's bound at least {LEAST_BYTES} bytes and each port"
                f" from 1 to {HIGHEST_PORT}: {self}"
            )
            raise ValueError(reason)


SAMPLING: Final = Sampling()


class Card(msgspec.Struct, frozen=True, kw_only=True):
    """One card's reading as nvidia-smi gives it, each field None where the card doesn't report it."""

    index: int
    utilization_pct: int | None
    memory_used_mib: int | None
    memory_total_mib: int | None
    sm_clock_mhz: int | None
    power_w: float | None
    temperature_c: int | None


class Host(msgspec.Struct, frozen=True, kw_only=True):
    """The share of all CPUs' time spent busy since the line before, in percent, and the host's memory in bytes."""

    cpu_busy_pct: float
    memory_total_bytes: int
    memory_available_bytes: int


class Interface(msgspec.Struct, frozen=True, kw_only=True):
    """An interface's byte counters since the box booted."""

    sent_bytes: int
    received_bytes: int


class Connection(msgspec.Struct, frozen=True, kw_only=True, omit_defaults=True):
    """One TCP connection on a ring port as ss prints it: its local and remote address and its state; its congestion
    controller; its window (cwnd) and slow-start threshold in segments of `mss` bytes; its retransmission timeout,
    smoothed round trip and that round trip's variation in ms; the segments it retransmitted that aren't yet
    acknowledged, and all it retransmitted; the bytes it retransmitted; the segments it counts lost; its delivery rate
    in bit/s; the ms since it last sent; its bytes not yet sent; and the ms it spent sending, limited by the peer's
    receive window and limited by its own send buffer. A field ss leaves out is None and stays out of the line.
    `rto_below_floor` is whether the timeout is under TCP_RTO_MIN_MS, None without a timeout."""

    local: str
    peer: str
    state: str
    congestion: str | None = None
    cwnd: int | None = None
    ssthresh: int | None = None
    mss: int | None = None
    rto_ms: float | None = None
    rtt_ms: float | None = None
    rttvar_ms: float | None = None
    retrans: int | None = None
    retrans_total: int | None = None
    bytes_retrans: int | None = None
    lost: int | None = None
    delivery_rate_bps: int | None = None
    lastsnd_ms: int | None = None
    notsent_bytes: int | None = None
    busy_ms: int | None = None
    rwnd_limited_ms: int | None = None
    sndbuf_limited_ms: int | None = None
    rto_below_floor: bool | None = None


class Sample(msgspec.Struct, frozen=True, kw_only=True, tag="sample"):
    """One line: when it was taken (UTC), the cards by index, or None with the reason in `cards_missing`, the host,
    every interface by name, and each connection on the ring's ports, or None with the reason in
    `connections_missing`."""

    ts: str
    cards: list[Card] | None
    cards_missing: str | None
    host: Host
    interfaces: dict[str, Interface]
    connections: list[Connection] | None
    connections_missing: str | None


class Started(msgspec.Struct, frozen=True, kw_only=True, tag="started"):
    """A sampler's first line: when it started (UTC), the kernel's release, the ring ports it lists connections on,
    and the kernel's TCP settings as their files under TCP_SETTINGS hold them, each None where there is no such file:
    the receive and send buffers' minimum, default and maximum in bytes, the floor under the retransmission timeout
    in microseconds, the controller a connection gets unless it sets one, and 1 where an idle connection restarts its
    window."""

    ts: str
    kernel: str
    ring_ports: list[int]
    tcp_rmem: list[int] | None
    tcp_wmem: list[int] | None
    tcp_rto_min_us: int | None
    tcp_congestion_control: str | None
    tcp_slow_start_after_idle: int | None


class Ended(msgspec.Struct, frozen=True, kw_only=True, tag="ended"):
    """A file's last line: when and why its sampler ended."""

    ts: str
    why: str


def _now() -> str:
    """The time now, UTC, to the microsecond, as the event sink writes it."""
    return datetime.now(UTC).isoformat(timespec="microseconds")


def _number(text: str) -> float | None:
    """A field nvidia-smi printed, or None for the bracketed word it prints in place of a field the card lacks."""
    word = text.strip()
    return None if word.startswith("[") or word in {"", "N/A"} else float(word)


def _whole(value: float | None) -> int | None:
    """A field that is a whole number, or None."""
    return None if value is None else round(value)


def _reaped(process: subprocess.Popen[bytes], within_s: float) -> int | None:
    """The process's exit status once it ends within `within_s`, otherwise None."""
    deadline = time.monotonic() + within_s
    while (status := process.poll()) is None and time.monotonic() < deadline:
        time.sleep(0.01)
    return status


class Cards:
    """The cards' newest readings from one nvidia-smi loop that runs as long as the sampler, read while the sampler
    waits for its next tick, which TERM ends at once through `wake`; no loop on a box without nvidia-smi."""

    def __init__(self, interval_s: float, wake: socket.socket) -> None:
        self._fresh_s = 2 * interval_s
        self._newest: dict[int, tuple[float, Card]] = {}
        self._buffer = b""
        self._selector = selectors.DefaultSelector()
        self._selector.register(wake, selectors.EVENT_READ)
        self._wake = wake
        smi = shutil.which("nvidia-smi")
        self._why: str | None = None if smi is not None else "no nvidia-smi on this box"
        self._loop: subprocess.Popen[bytes] | None = None
        if smi is not None:
            loop_ms = max(round(interval_s * 1000), 1)
            command = [smi, f"--query-gpu={CARD_FIELDS}", "--format=csv,noheader,nounits", f"--loop-ms={loop_ms}"]
            self._loop = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE)  # noqa: S603  # why: nvidia-smi by its resolved path, with our own arguments
            self._selector.register(cast(IO[bytes], self._loop.stdout), selectors.EVENT_READ)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        """End the nvidia-smi loop: TERM, then KILL STOP_S later; one that outlives both is left to the box."""
        self._selector.close()
        if self._loop is None:
            return
        self._loop.terminate()
        if _reaped(self._loop, STOP_S) is None:
            self._loop.kill()
            _reaped(self._loop, STOP_S)

    def read_until(self, deadline: float) -> bool:
        """Keep each card's newest reading until the monotonic `deadline`; True as soon as TERM arrives."""
        while (left := deadline - time.monotonic()) > 0:
            for key, _ in self._selector.select(timeout=left):
                if key.fileobj is self._wake:
                    return True
                chunk = os.read(key.fd, READ_BYTES)
                if not chunk:
                    self._selector.unregister(key.fileobj)
                    status = None if self._loop is None else _reaped(self._loop, STOP_S)
                    self._why = f"nvidia-smi ended with exit status {status}"
                    continue
                *lines, self._buffer = (self._buffer + chunk).split(b"\n")
                for line in lines:
                    self._keep(line.decode(errors="replace"))
        return False

    def _keep(self, line: str) -> None:
        """Keep one card's line as its newest reading; a line that isn't one is passed over."""
        fields = line.split(",")
        if len(fields) != CARD_FIELDS.count(",") + 1 or (index := _number(fields[0])) is None:
            return
        utilization, used, total, clock, power, temperature = (_number(field) for field in fields[1:])
        card = Card(
            index=round(index),
            utilization_pct=_whole(utilization),
            memory_used_mib=_whole(used),
            memory_total_mib=_whole(total),
            sm_clock_mhz=_whole(clock),
            power_w=power,
            temperature_c=_whole(temperature),
        )
        self._newest[card.index] = (time.monotonic(), card)

    def reading(self) -> tuple[list[Card] | None, str | None]:
        """Every card's reading newer than two intervals, by index, or None and why there is none."""
        oldest = time.monotonic() - self._fresh_s
        fresh = [card for at, card in sorted(self._newest.values(), key=lambda kept: kept[1].index) if at >= oldest]
        if fresh:
            return fresh, None
        return None, self._why or f"no reading from nvidia-smi in the last {self._fresh_s:g} s"


def _decimal(text: str) -> float | None:
    """A number ss printed, or None for a field it left out."""
    return float(text) if DECIMAL.fullmatch(text) else None


def _count(text: str) -> int | None:
    """A whole number ss printed or a setting holds, or None for a field left out."""
    return int(text) if text.isdecimal() else None


def _matched(pattern: re.Pattern[str], text: str) -> int | None:
    """The whole number at the start of a time or a rate ss printed, or None for a field it left out."""
    found = pattern.match(text)
    return None if found is None else int(found[1])


def _fields(info: str) -> tuple[str | None, dict[str, str]]:
    """The congestion controller and the named fields of the line ss prints under a connection. The controller is its
    first word, unless that is a name:value field; ss prints the TCP options' words ahead of it only with -o, which
    the sampler doesn't pass (`tcp_show_info`, misc/ss.c)."""
    tokens = info.split()
    named: dict[str, str] = {}
    for token, following in itertools.pairwise([*tokens, ""]):
        if token in RATES:
            named[token] = following
        elif ":" in token:
            name, _, value = token.partition(":")
            named[name] = value
    return (tokens[0] if tokens and ":" not in tokens[0] else None), named


def _connection(columns: list[str], info: str) -> Connection:
    """A connection from the line that names it and the line of its state, which is empty when ss printed none."""
    state, _, _, local, peer = columns[:SOCKET_COLUMNS]
    congestion, named = _fields(info)
    rtt, _, rttvar = named.get("rtt", "").partition("/")
    retrans, _, retrans_total = named.get("retrans", "").partition("/")
    rto_ms = _decimal(named.get("rto", ""))
    return Connection(
        local=local,
        peer=peer,
        state=state,
        congestion=congestion,
        cwnd=_count(named.get("cwnd", "")),
        ssthresh=_count(named.get("ssthresh", "")),
        mss=_count(named.get("mss", "")),
        rto_ms=rto_ms,
        rtt_ms=_decimal(rtt),
        rttvar_ms=_decimal(rttvar),
        retrans=_count(retrans),
        retrans_total=_count(retrans_total),
        bytes_retrans=_count(named.get("bytes_retrans", "")),
        lost=_count(named.get("lost", "")),
        delivery_rate_bps=_matched(WHOLE_BPS, named.get("delivery_rate", "")),
        lastsnd_ms=_count(named.get("lastsnd", "")),
        notsent_bytes=_count(named.get("notsent", "")),
        busy_ms=_matched(WHOLE_MS, named.get("busy", "")),
        rwnd_limited_ms=_matched(WHOLE_MS, named.get("rwnd_limited", "")),
        sndbuf_limited_ms=_matched(WHOLE_MS, named.get("sndbuf_limited", "")),
        rto_below_floor=None if rto_ms is None else rto_ms < TCP_RTO_MIN_MS,
    )


def _connections(text: str) -> list[Connection]:
    """Each connection in ss's answer, in its order: a line that names it, then, indented, the line of its state; a
    line that is neither is passed over."""
    found: list[tuple[list[str], str]] = []
    for line in text.splitlines():
        if line[:1].isspace() and found:
            found[-1] = (found[-1][0], line)
        elif len(columns := line.split()) >= SOCKET_COLUMNS:
            found.append((columns, ""))
    return [_connection(columns, info) for columns, info in found]


class Connections:
    """The TCP connections on the ring's ports, from one ss call a line, its answer written into a file kept open for
    the sampler's life and read once ss has ended; no call without a port or without ss on the box."""

    def __init__(self, ports: tuple[int, ...]) -> None:
        either = " or ".join(f"sport = :{port} or dport = :{port}" for port in ports)
        ss = shutil.which("ss")
        self._command = None if ss is None or not ports else [ss, "-tinH", f"( {either} )"]
        self._why = "no ring port given" if not ports else "no ss on this box"
        self._answer = tempfile.TemporaryFile(buffering=0)  # noqa: SIM115  # why: it lives as long as the sampler, closed in __exit__

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        """Close the answer's file, which removes it."""
        self._answer.close()

    def reading(self) -> tuple[list[Connection] | None, str | None]:
        """Each connection on the ring's ports now, or None and why there is none."""
        if self._command is None:
            return None, self._why
        self._answer.seek(0)
        self._answer.truncate()
        ss = subprocess.Popen(self._command, stdin=subprocess.DEVNULL, stdout=self._answer, stderr=subprocess.DEVNULL)  # noqa: S603  # why: ss by its resolved path, with our own filter of whole ports
        status = _reaped(ss, SS_S)
        if status is None:
            ss.kill()
            _reaped(ss, STOP_S)
            return None, f"ss gave no answer within {SS_S:g} s"
        if status != 0:
            return None, f"ss ended with exit status {status}"
        self._answer.seek(0)
        return _connections(self._answer.read().decode(errors="replace")), None


def _setting(name: str) -> str | None:
    """A TCP setting as its file under TCP_SETTINGS holds it, or None where the kernel has no such file."""
    path = TCP_SETTINGS / name
    return path.read_text(encoding="ascii").strip() if path.is_file() else None


def _counts(text: str | None) -> list[int] | None:
    """A setting of whole numbers, as tcp_rmem's three, or None for one that is missing or not whole numbers."""
    words = [] if text is None else text.split()
    return [int(word) for word in words] if words and all(word.isdecimal() for word in words) else None


def _started(ports: tuple[int, ...]) -> Started:
    """The sampler's first line, read now."""
    return Started(
        ts=_now(),
        kernel=platform.release(),
        ring_ports=list(ports),
        tcp_rmem=_counts(_setting("tcp_rmem")),
        tcp_wmem=_counts(_setting("tcp_wmem")),
        tcp_rto_min_us=_count(_setting("tcp_rto_min_us") or ""),
        tcp_congestion_control=_setting("tcp_congestion_control") or None,
        tcp_slow_start_after_idle=_count(_setting("tcp_slow_start_after_idle") or ""),
    )


def _sample(cards: Cards, connections: Connections) -> Sample:
    """The box's sample now; the CPU share covers the time since psutil was last asked."""
    readings, missing = cards.reading()
    found, unfound = connections.reading()
    memory = psutil.virtual_memory()
    host = Host(
        cpu_busy_pct=psutil.cpu_percent(interval=None),
        memory_total_bytes=memory.total,
        memory_available_bytes=memory.available,
    )
    counters = psutil.net_io_counters(pernic=True)
    interfaces = {
        name: Interface(sent_bytes=c.bytes_sent, received_bytes=c.bytes_recv) for name, c in counters.items()
    }
    return Sample(
        ts=_now(),
        cards=readings,
        cards_missing=missing,
        host=host,
        interfaces=interfaces,
        connections=found,
        connections_missing=unfound,
    )


def _woken(signum: int, frame: FrameType | None) -> None:
    """TERM's handler, which does nothing: the byte the signal writes to the wakeup socket ends the sampler's wait."""
    del signum, frame


def _lines(fd: int, sampling: Sampling, wake: socket.socket) -> str:
    """Append the first line to `fd`, then a sample at each tick, until the next line would leave no room for the
    last one, TERM wakes `wake` or this process's parent ends; why it ended."""
    parent = os.getppid()
    room = max(len(msgspec.json.encode(Ended(ts=_now(), why=why))) + 1 for why in (BOUND, TERMED, ORPHANED))
    room += len(str(sampling.max_bytes))
    written = os.fstat(fd).st_size
    with Cards(sampling.interval_s, wake) as cards, Connections(sampling.ports) as connections:
        psutil.cpu_percent(interval=None)
        line = msgspec.json.encode(_started(sampling.ports)) + b"\n"
        start, tick = time.monotonic(), 1
        while written + len(line) + room <= sampling.max_bytes:
            written += os.write(fd, line)
            if cards.read_until(start + tick * sampling.interval_s):
                return TERMED
            if os.getppid() != parent:
                return ORPHANED
            line = msgspec.json.encode(_sample(cards, connections)) + b"\n"
            tick = max(tick + 1, int((time.monotonic() - start) / sampling.interval_s) + 1)
    return BOUND.format(sampling.max_bytes)


def sample(path: Path, sampling: Sampling = SAMPLING) -> str:
    """Sample this box into `path`, appended to, as the module says, from this process's main thread; why it ended,
    which its last line says too."""
    path.parent.mkdir(parents=True, exist_ok=True)
    wake, woken = socket.socketpair()
    woken.setblocking(False)
    earlier_fd = signal.set_wakeup_fd(woken.fileno())
    earlier = signal.signal(signal.SIGTERM, _woken)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    try:  # boundary: the signal's handler and the wakeup socket are put back however the loop ends
        why = _lines(fd, sampling, wake)
        os.write(fd, msgspec.json.encode(Ended(ts=_now(), why=why)) + b"\n")
    finally:
        os.close(fd)
        signal.signal(signal.SIGTERM, earlier)
        signal.set_wakeup_fd(earlier_fd)
        wake.close()
        woken.close()
    return why


@contextmanager
def sampled(path: Path, sampling: Sampling = SAMPLING) -> Generator[None]:
    """This box sampled into `path` by a sampler process of its own for the length of the block, ended with TERM as
    the block ends; `subprocess.TimeoutExpired` when it outlives twice STOP_S, which bounds its own end."""
    command = [sys.executable, "-m", "pluralis.testing.box_samples", "--out", str(path)]
    command += ["--interval-s", str(sampling.interval_s), "--max-bytes", str(sampling.max_bytes)]
    command += [argument for port in sampling.ports for argument in ("--port", str(port))]
    process = subprocess.Popen(command, stdin=subprocess.DEVNULL)  # noqa: S603  # why: this interpreter and our own module and arguments
    try:  # boundary: the sampler ends however the block does
        yield
    finally:
        process.terminate()
        process.wait(timeout=2 * STOP_S)


def _port(text: str) -> int:
    """A `--port` value, a whole number from 1 to HIGHEST_PORT; argparse refuses any other with exit 2."""
    if not text.isdecimal() or not _is_port(port := int(text)):
        reason = f"{text} isn't a port from 1 to {HIGHEST_PORT}"
        raise argparse.ArgumentTypeError(reason)
    return port


def parse_arguments(argv: Sequence[str]) -> argparse.Namespace:
    """The sampler's command line."""
    parser = argparse.ArgumentParser(prog="python -m pluralis.testing.box_samples", description="Sample this box.")
    parser.add_argument("--out", type=Path, required=True, help="the samples file, appended to")
    parser.add_argument("--interval-s", type=float, default=SAMPLING.interval_s, help="seconds between two lines")
    parser.add_argument("--max-bytes", type=int, default=SAMPLING.max_bytes, help="the file's bound in bytes")
    parser.add_argument("--port", type=_port, action="append", help="a ring port whose connections each line lists")
    return parser.parse_args(argv)


def main(argv: Sequence[str]) -> int:
    """Sample this box into `--out` until its bound, TERM or the parent's end; exit 0, or 2 for an option refused."""
    args = parse_arguments(argv)
    if not args.interval_s > 0 or args.max_bytes < LEAST_BYTES:
        sys.stderr.write(f"refused: --interval-s must be above 0 and --max-bytes at least {LEAST_BYTES}\n")
        return 2
    ports = tuple(args.port or ())
    sample(args.out, Sampling(interval_s=args.interval_s, max_bytes=args.max_bytes, ports=ports))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
