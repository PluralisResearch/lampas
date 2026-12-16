"""The box's half of ring placement: TCP-connect probes, the probe listener, bursts of verify frames, the ring's lap
and the host check, whose egress trace a run's end reads again (`egress`, `pluralis.cli.path_findings`).
`pluralis.cli.placement.network` copies this file to each candidate box and runs one command per ssh call, each
printing JSON lines, the last of them its record. It imports only the standard library, since the box's own python3
runs it.

Precedent: the v4ring harness's `scripts/latency/probe_client.py` and `listen.py` (the latency study's probe, kept so
the numbers stay comparable with its dataset), `v4ring/burst.py` (frames at the ring's period over one warm TCP
connection, the receiver's per-frame delivery times, the relays and the head's lap) and `meshllm/netgate.py` (the
gate's spaced connects). Kept: a probe is a TCP connect, one round trip that needs no privileges and works on a mapped
port; warm-up connects are recorded apart; the burst's wire format, keep-warm and summary; the lap is timed on the
head's clock. Changed: a connect is `connect_ex`, so a refused or timed-out connect is a counted failure, and a sender
that never connects prints that as its record; every server prints a ready line first and stops at a local END, which
the operator sends when the peer it waits for never comes, a listener only at one carrying its own token. Left out: the
card's workload probe, since the host check asks the card only for its name.

Wire: an 8-byte big-endian length, a 1-byte kind (F a frame whose payload starts with its 8-byte sequence number, N a
keep-warm noop, E the end, whose payload is a listener's token), then the payload, with TCP_NODELAY on. Every message
the box prints is built by one function named for its kind (`ready`, `connects`, `listened`, `ended`, `received`,
`sent`, `forwarded`, `lapped`, `host_checked`, and `traced` for the egress), the only code that writes a message's
keys, and printed by `line`; the operator decodes each into its contract in `placement.messages`.
"""

import argparse
import contextlib
import errno
import json
import os
import select
import socket
import struct
import threading
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Final

HEADER: Final = struct.Struct(">QB")
SEQUENCE: Final = struct.Struct(">Q")
FRAME, NOOP, END = ord("F"), ord("N"), ord("E")
# units: seconds a connection may send nothing before a noop goes out. Linux restarts a connection's congestion window
# after an idle longer than its retransmission timeout (RFC 5681 section 4.1, net.ipv4.tcp_slow_start_after_idle),
# by default never under 200 ms (TCP_RTO_MIN), so a noop at 150 ms keeps the window a frame grew open to the next
KEEPWARM_S: Final = 0.15
# units: seconds. A connect slower than CONNECT_TIMEOUT_S failed, past the SYN resends at 1 and 3 s; a refused dial
# is tried again DIAL_RETRY_S later while the peer's server comes up
CONNECT_TIMEOUT_S: Final = 5.0
DIAL_RETRY_S: Final = 0.2
# units: seconds the listener waits for a connection's first bytes, a probe's close or the operator's END
LISTEN_READ_S: Final = 1.0
TRACE_TIMEOUT_S: Final = 10.0
BACKLOG: Final = 64
# why: the burst's first frames grow the connection's congestion window, so its summary leaves them out
WARMUP_FRAMES: Final = 4
CHUNK_BYTES: Final = 1 << 20
ANY_ADDRESS: Final = "0.0.0.0"  # noqa: S104  # why: the mapped port must be reachable from the other candidates
LOCAL: Final = "127.0.0.1"
PROXY_VARIABLES: Final = ("http_proxy", "https_proxy", "all_proxy", "ftp_proxy", "socks_proxy", "no_proxy")
INTERFACES: Final = Path("/proc/net/dev")
TRACE_FIELDS: Final = ("ip", "loc", "colo", "warp")


def line(record: dict[str, object]) -> str:
    """A message as the one JSON line the box prints, with no NaN or infinity, which no contract takes."""
    return json.dumps(record, allow_nan=False)


def emit(record: dict[str, object]) -> None:
    """One message on stdout, flushed, so the operator reads it while the command still runs."""
    print(line(record), flush=True)  # noqa: T201  # why: stdout is this tool's only channel to the operator


def ready(port: int) -> dict[str, object]:
    """A server bound `port` and waits for its one peer."""
    return {"ready": port}


def connects(
    warmup: tuple[list[float], list[str]],
    measured: tuple[list[float], list[str]],
    requested: int,
    loadavg: Sequence[float],
) -> dict[str, object]:
    """TCP connects to one peer: the times of those that connected and an error name for each that failed, the
    warm-up's apart, how many the box was asked for, and its load average."""
    return {
        "samples_ms": measured[0],
        "failures": measured[1],
        "warmup_ms": warmup[0],
        "warmup_failures": warmup[1],
        "requested": requested,
        "loadavg": [round(value, 2) for value in loadavg],
    }


def listened(accepted: int) -> dict[str, object]:
    """The connects a listener accepted before its END or its deadline."""
    return {"accepted": accepted}


def ended(stopped: bool) -> dict[str, object]:
    """Whether a server on the box took the operator's END."""
    return {"ended": stopped}


def received(reads: list[float], frame_bytes: int) -> dict[str, object]:
    """A burst as its receiver took it, from each frame's delivery time after its first byte in ms: every frame
    logged, those kept after WARMUP_FRAMES, and over those kept the median and p95 delivery time and the median's
    rate, absent when none was kept."""
    kept = reads[WARMUP_FRAMES:]
    if not kept:
        return {"logged": len(reads), "frames": 0, "read_ms_p50": None, "read_ms_p95": None, "mbit_s_p50": None}
    p50 = percentile(kept, 0.5)
    return {
        "logged": len(reads),
        "frames": len(kept),
        "read_ms_p50": p50,
        "read_ms_p95": percentile(kept, 0.95),
        "mbit_s_p50": round(frame_bytes * 8 / (p50 * 1e3), 1) if p50 > 0 else None,
    }


def sent(send_ms: list[float], error: str | None = None, *, stopped: bool = False) -> dict[str, object]:
    """A burst as its sender sent it, from each frame's send time in ms, or, with `error`, a sender that never
    connected and sent nothing, or one that `stopped` on that error after the frames it sent."""
    return {
        "connected": error is None or stopped,
        "frames": len(send_ms),
        "send_ms_p50": percentile(send_ms, 0.5) if send_ms else None,
        "send_ms_max": max(send_ms) if send_ms else None,
        "error": error,
    }


def forwarded(reads: list[float]) -> dict[str, object]:
    """The frames a relay forwarded before its END, each one's delivery in ms after its first byte, as a burst's
    receiver times it."""
    return {"forwarded": len(reads), "read_ms": [round(value, 3) for value in reads]}


def lapped(laps: list[float]) -> dict[str, object]:
    """The laps the head timed, each in ms on its own clock."""
    return {"laps": len(laps), "lap_ms": [round(value, 3) for value in laps]}


def traced(text: str) -> dict[str, object]:
    """Cloudflare's trace body as the host check reports it: each of TRACE_FIELDS, None when the body lacks it, and
    an error when it names no address."""
    pairs = dict(row.split("=", 1) for row in text.splitlines() if "=" in row)
    found: dict[str, object] = {key: pairs.get(key) for key in TRACE_FIELDS}
    return found | {"error": None if found["ip"] else "the trace named no address"}


def host_checked(
    proxy_vars: list[str],
    interfaces: list[str],
    trace: dict[str, object],
    nproc: int | None,
    loadavg: Sequence[float],
    free_ports: list[int],
) -> dict[str, object]:
    """What says whether the box's traffic is direct: the proxy variables set, the network interfaces, the egress's
    trace, the CPUs and load, and which mapped ports the box can bind."""
    return {
        "proxy_vars": proxy_vars,
        "interfaces": interfaces,
        "trace": trace,
        "nproc": nproc,
        "loadavg": [round(value, 2) for value in loadavg],
        "free_ports": free_ports,
    }


def connect_once(host: str, port: int, timeout_s: float) -> tuple[float | None, int]:
    """One TCP connect to `host:port`: its time in milliseconds and 0, or None and the error number."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(timeout_s)
        started = time.monotonic()
        error = sock.connect_ex((host, port))
        elapsed_ms = (time.monotonic() - started) * 1e3
    return (round(elapsed_ms, 3), 0) if error == 0 else (None, error)


def connect_times(
    host: str, port: int, count: int, pause_s: float, timeout_s: float, *, after: bool = False
) -> tuple[list[float], list[str]]:
    """`count` connects `pause_s` apart, the first `pause_s` after an earlier series' last when `after`, and no wait
    after the last: the times of those that connected, and an error name for each that failed."""
    times: list[float] = []
    failures: list[str] = []
    for index in range(count):
        if index or after:
            time.sleep(pause_s)
        elapsed_ms, error = connect_once(host, port, timeout_s)
        if elapsed_ms is None:
            failures.append(errno.errorcode.get(error, str(error)))
        else:
            times.append(elapsed_ms)
    return times, failures


def dial(host: str, port: int, wait_s: float) -> tuple[socket.socket | None, int]:
    """A connected socket with TCP_NODELAY on, tried every DIAL_RETRY_S until `wait_s` passes, or None and the last
    error number."""
    deadline = time.monotonic() + wait_s
    while True:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(CONNECT_TIMEOUT_S)
        error = sock.connect_ex((host, port))
        if error == 0:
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            return sock, 0
        sock.close()
        if time.monotonic() >= deadline:
            return None, error
        time.sleep(DIAL_RETRY_S)


def server(port: int) -> socket.socket:
    """A listening socket on every address at `port`."""
    return socket.create_server((ANY_ADDRESS, port), backlog=BACKLOG)


class ProtocolError(ValueError):
    """A peer that sent something the server did not announce it would take."""


class Wire:
    """The frames a server takes from its one peer: only from `peer`, or from this box, whose only message is the
    operator's END; only a frame of exactly `frame_bytes`, a keep-warm noop or END; and nothing once `deadline` on the
    monotonic clock passes, however long bytes keep arriving. A header announcing any other kind or length refuses the
    peer before a byte of its payload is read, so a read never holds more than one frame."""

    def __init__(self, peer: str, frame_bytes: int, deadline: float) -> None:
        self.peer = peer
        self.frame_bytes = frame_bytes
        self.deadline = deadline

    def accept(self, sock: socket.socket) -> socket.socket:
        """The first connection from the peer or from this box; every other one is closed unread."""
        while True:
            sock.settimeout(self._left())
            conn, (address, _) = sock.accept()
            if address in {self.peer, LOCAL}:
                conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                return conn
            conn.close()

    def wait(self, conn: socket.socket) -> None:
        """Block until `conn` has bytes to read, or the deadline passes."""
        if not select.select([conn], [], [], self._left())[0]:
            message = f"no message from {self.peer} before the deadline"
            raise TimeoutError(message)

    def read(self, conn: socket.socket) -> tuple[int, bytes]:
        """One whole message, its kind and payload, refused when its header announces anything but the expected."""
        size, kind = HEADER.unpack(self._exact(conn, HEADER.size))
        if (kind, size) not in {(FRAME, self.frame_bytes), (NOOP, 0), (END, 0)}:
            message = f"a header of kind {kind} announcing {size} bytes, not a {self.frame_bytes}-byte frame"
            raise ProtocolError(message)
        return kind, self._exact(conn, size) if size else b""

    def _left(self) -> float:
        left = self.deadline - time.monotonic()
        if left <= 0:
            message = "the server's deadline passed"
            raise TimeoutError(message)
        return left

    def _exact(self, conn: socket.socket, size: int) -> bytes:
        buffer = bytearray()
        while len(buffer) < size:
            conn.settimeout(self._left())
            chunk = conn.recv(min(CHUNK_BYTES, size - len(buffer)))
            if not chunk:
                message = f"the peer closed after {len(buffer)} of {size} bytes"
                raise EOFError(message)
            buffer.extend(chunk)
        return bytes(buffer)


def listen(port: int, seconds: float, token: bytes) -> int:
    """Accept and close connections for `seconds`, or until a connection from this box carries END with `token`; the
    number that sent nothing, as a probe's connect does, so another gate's END neither stops it nor counts."""
    accepted, stop = 0, HEADER.pack(len(token), END) + token
    deadline = time.monotonic() + seconds
    with server(port) as sock:
        emit(ready(port))
        while (left := deadline - time.monotonic()) > 0 and select.select([sock], [], [], left)[0]:
            conn, (address, _) = sock.accept()
            with conn:
                local = address == LOCAL and select.select([conn], [], [], LISTEN_READ_S)[0]
                said = conn.recv(len(stop)) if local else b""
            if said == stop:
                break
            accepted += not said
    return accepted


def end(port: int, token: bytes) -> bool:
    """Send END with `token`, a listener's own or none for a frame server, to this box's server on `port`, so a server
    whose peer never came stops now; False when none listens."""
    sock, _ = dial(LOCAL, port, 0.0)
    if sock is None:
        return False
    with sock:
        sock.sendall(HEADER.pack(len(token), END) + token)
    return True


class KeepWarm:
    """Keeps `sock`'s congestion window open between frames: inside the `with` block, however it ends, a thread sends
    a noop whenever the socket has written nothing for KEEPWARM_S. Frames and END go through `send`, which holds the
    lock a noop holds, so a noop never lands inside a frame. A noop's socket error ends the noops and `send` raises it,
    so no write's error goes unnamed."""

    def __init__(self, sock: socket.socket) -> None:
        self._sock = sock
        self._writing = threading.Lock()
        self._written_at = time.monotonic()
        self._failed: OSError | None = None
        self._closed = threading.Event()
        self._noops = threading.Thread(target=self._send_noops, name="keep-warm", daemon=True)

    def __enter__(self) -> "KeepWarm":
        self._noops.start()
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def send(self, data: bytes) -> None:
        """Write `data` whole and restart the idle count, or raise the socket error a noop met."""
        with self._writing:
            if self._failed is not None:
                raise self._failed
            self._sock.sendall(data)
            self._written_at = time.monotonic()

    def close(self) -> None:
        """End the noops. Once it returns no noop is on its way, so the caller's next write is the last one."""
        self._closed.set()
        if self._noops.is_alive():
            self._noops.join()

    def _send_noops(self) -> None:
        """Send a noop KEEPWARM_S after the last write, unless a frame moved that deadline, until the block closes or a
        noop meets a socket error, which `send` raises next."""
        while not self._closed.wait(max(0.0, self._written_at + KEEPWARM_S - time.monotonic())):
            with self._writing:
                if self._closed.is_set() or time.monotonic() - self._written_at < KEEPWARM_S:
                    continue
                try:  # boundary: the burst's connection; a noop's socket error is kept for the next write to raise
                    self._sock.sendall(HEADER.pack(0, NOOP))
                except OSError as failed:
                    self._failed = failed
                    return
                self._written_at = time.monotonic()


def percentile(values: list[float], share: float) -> float:
    """The nearest-rank value at `share` of sorted `values`, as the precedent's summaries take p50 and p95."""
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(share * len(ordered)))]


def receive(port: int, out: Path, wire: Wire, frames: int) -> dict[str, object]:
    """Accept the sender `wire` names and take its burst into `out` (`take_burst`)."""
    with server(port) as sock:
        emit(ready(port))
        conn = wire.accept(sock)
    return take_burst(conn, out, wire, frames)


def take_burst(conn: socket.socket, out: Path, wire: Wire, frames: int) -> dict[str, object]:
    """Log one line per frame `conn` delivers into `out`, at most `frames` frames, until END or until the connection
    closes, fails or stays silent to the wire's deadline, and summarise them (`received`); `logged` counts every frame
    received, which the operator checks against the sender's count."""
    reads: list[float] = []
    # boundary: the burst's connection; one that closes, fails or goes silent ends the window at its frames so far
    with conn, out.open("w", encoding="utf-8") as log, contextlib.suppress(EOFError, OSError):
        while True:
            wire.wait(conn)
            ready_ns = time.monotonic_ns()
            kind, payload = wire.read(conn)
            if kind == END:
                break
            if kind == FRAME:
                if len(reads) == frames:
                    message = f"a frame past the {frames} the burst announced"
                    raise ProtocolError(message)
                reads.append((time.monotonic_ns() - ready_ns) / 1e6)
                (sequence,) = SEQUENCE.unpack_from(payload)
                log.write(json.dumps({"seq": sequence, "read_ms": round(reads[-1], 3)}, allow_nan=False) + "\n")
    return received(reads, wire.frame_bytes)


def send(
    host: str, port: int, *, frames: int, frame_bytes: int, period_s: float, dial_s: float, stall_s: float
) -> dict[str, object]:
    """`frames` frames of `frame_bytes`, `period_s` apart, with keep-warm noops between them, then END; a sender that
    never connects within `dial_s` sends nothing and says so, and one whose socket fails, or whose write blocks past
    `stall_s`, stops and names the error."""
    sock, error = dial(host, port, dial_s)
    if sock is None:
        return sent([], errno.errorcode.get(error, str(error)))
    sock.settimeout(stall_s)
    body = os.urandom(frame_bytes - SEQUENCE.size)
    send_ms: list[float] = []
    try:  # boundary: the burst's connection; any socket error once connected ends the burst at the frames sent so far
        with sock, KeepWarm(sock) as warm:
            next_at = time.monotonic()
            for sequence in range(frames):
                time.sleep(max(0.0, next_at - time.monotonic()))
                started = time.monotonic()
                warm.send(HEADER.pack(frame_bytes, FRAME) + SEQUENCE.pack(sequence) + body)
                send_ms.append((time.monotonic() - started) * 1e3)
                next_at += period_s
            warm.close()
            warm.send(HEADER.pack(0, END))
    except OSError as failed:
        name = str(failed) if failed.errno is None else errno.errorcode.get(failed.errno, str(failed))
        return sent(send_ms, name, stopped=True)
    return sent(send_ms)


def relay(port: int, target: str, wire: Wire, reply_bytes: int = 0) -> list[float]:
    """Forward every frame from the upstream peer `wire` names to `target` once it is whole, as a stage does; each
    forwarded frame's delivery in ms after its first byte, the hop into this box's. A relay with `reply_bytes` is the
    tail, which sends the head a frame of that size with the same sequence number instead, as the coordinator sends the
    next round's plan. It listens before it dials, so the operator starts every relay, then the head, and no dial meets
    a server that is not up yet."""
    reply = bytes(max(0, reply_bytes - SEQUENCE.size))
    with server(port) as sock:
        emit(ready(port))
        up = wire.accept(sock)
    host, _, number = target.rpartition(":")
    down, error = dial(host, int(number), wire.deadline - time.monotonic())
    if down is None:
        message = f"the next hop {target} never answered: {errno.errorcode.get(error, error)}"
        raise ConnectionError(message)
    reads: list[float] = []
    with up, down, KeepWarm(down) as warm:
        while True:
            wire.wait(up)
            ready_ns = time.monotonic_ns()
            kind, payload = wire.read(up)
            if kind == NOOP:
                continue
            if kind == END:
                warm.close()
                warm.send(HEADER.pack(0, END))
                return reads
            reads.append((time.monotonic_ns() - ready_ns) / 1e6)
            if reply_bytes:
                payload = payload[: SEQUENCE.size] + reply
            warm.send(HEADER.pack(len(payload), kind) + payload)


def lap(port: int, first: str, back: Wire, *, seconds: float, frame_bytes: int, period_s: float) -> dict[str, object]:
    """Frames round the cycle one at a time for `seconds`, a lap starting every `period_s` (the ring's round, so each
    hop idles between frames as it does in the run), each timed on this box's clock from the tail's answer, which
    `back` takes; then END, which comes back round once every relay has drained."""
    host, _, number = first.rpartition(":")
    with server(port) as sock:
        emit(ready(port))
        out, error = dial(host, int(number), back.deadline - time.monotonic())
        if out is None:
            message = f"the first relay {first} never answered: {errno.errorcode.get(error, error)}"
            raise ConnectionError(message)
        answers = back.accept(sock)
    laps: list[float] = []
    body = os.urandom(frame_bytes - SEQUENCE.size)
    with out, answers, KeepWarm(out) as warm:
        end_at = time.monotonic() + seconds
        while time.monotonic() < end_at:
            started = time.monotonic_ns()
            warm.send(HEADER.pack(frame_bytes, FRAME) + SEQUENCE.pack(len(laps)) + body)
            while (answer := back.read(answers))[0] != FRAME or SEQUENCE.unpack_from(answer[1])[0] != len(laps):
                pass
            laps.append((time.monotonic_ns() - started) / 1e6)
            time.sleep(max(0.0, period_s - laps[-1] / 1e3))
        warm.close()
        warm.send(HEADER.pack(0, END))
        while back.read(answers)[0] != END:
            pass
    return lapped(laps)


def bindable(port: int) -> bool:
    """Whether this box can bind `port` on every address; a provider can hold a mapped port inside the container."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        try:  # boundary: the box's own ports; a port held by another process is one this step cannot use
            sock.bind((ANY_ADDRESS, port))
        except OSError:
            return False
    return True


def trace(url: str) -> dict[str, object]:
    """Cloudflare's trace of this box's egress (`traced`), or that of no body with `error` naming why it failed."""
    import urllib.request  # noqa: PLC0415  # why: it pulls in http.client and TLS, which only the host check needs

    try:  # boundary: the public internet; a box that cannot reach the trace has an egress nobody showed
        with urllib.request.urlopen(url, timeout=TRACE_TIMEOUT_S) as reply:  # noqa: S310  # why: the operator's URL
            text = reply.read().decode("utf-8", "replace")
    except OSError as error:
        return traced("") | {"error": f"{type(error).__name__}: {error}"[:200]}
    return traced(text)


def hostcheck(ports: list[int], trace_url: str) -> dict[str, object]:
    """The host check (`host_checked`) of this box: its proxy variables, its interfaces, its egress's trace, its CPUs
    and load, and which of the mapped `ports` it can bind."""
    rows = INTERFACES.read_text(encoding="utf-8").splitlines()[2:] if INTERFACES.is_file() else []
    return host_checked(
        proxy_vars=sorted(name for name in os.environ if name.lower() in PROXY_VARIABLES),
        interfaces=[row.split(":", 1)[0].strip() for row in rows if ":" in row],
        trace=trace(trace_url),
        nproc=os.cpu_count(),
        loadavg=os.getloadavg(),
        free_ports=[port for port in ports if bindable(port)],
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="the box's half of ring placement")
    commands = parser.add_subparsers(dest="command", required=True)
    probe = commands.add_parser("connects", help="TCP connects to a peer, warm-up kept apart")
    probe.add_argument("host")
    probe.add_argument("port", type=int)
    probe.add_argument("--count", type=int, required=True)
    probe.add_argument("--warmup", type=int, required=True)
    probe.add_argument("--pause-s", type=float, required=True)
    serve = commands.add_parser("listen", help="accept and close connections until END or the deadline")
    serve.add_argument("--port", type=int, required=True)
    serve.add_argument("--seconds", type=float, required=True)
    serve.add_argument("--token", type=bytes.fromhex, required=True, help="the hex token its END must carry")
    stop = commands.add_parser("end", help="send END to this box's server on a port")
    stop.add_argument("--port", type=int, required=True)
    stop.add_argument("--token", type=bytes.fromhex, default=b"", help="the listener's hex token; none for a frame")
    for name in ("recv", "relay", "lap"):
        server_command = commands.add_parser(name, help=f"{name} frames from one peer")
        server_command.add_argument("--port", type=int, required=True)
        server_command.add_argument("--peer", required=True, help="the only address frames may come from")
        server_command.add_argument("--seconds", type=float, required=True, help="the server's whole lifetime")
    recv = commands.choices["recv"]
    recv.add_argument("--out", type=Path, required=True)
    recv.add_argument("--frame-bytes", type=int, required=True, help="the only frame length the sender may send")
    recv.add_argument("--frames", type=int, required=True, help="the most frames the sender may send")
    forward = commands.choices["relay"]
    forward.add_argument("--next", required=True, help="host:port of the next hop")
    forward.add_argument("--frame-bytes", type=int, required=True, help="the only frame length upstream may send")
    forward.add_argument("--reply-bytes", type=int, default=0, help="the tail's reply size; 0 forwards whole")
    head = commands.choices["lap"]
    head.add_argument("--first", required=True, help="host:port of the first relay")
    head.add_argument("--lap-s", type=float, required=True, help="how long frames go round")
    head.add_argument("--frame-bytes", type=int, required=True)
    head.add_argument("--back-bytes", type=int, required=True, help="the only frame length the tail may answer")
    head.add_argument("--period-s", type=float, required=True)
    sender = commands.add_parser("send", help="send verify frames")
    sender.add_argument("host")
    sender.add_argument("port", type=int)
    sender.add_argument("--frames", type=int, required=True)
    sender.add_argument("--frame-bytes", type=int, required=True)
    sender.add_argument("--period-s", type=float, required=True)
    sender.add_argument("--dial-s", type=float, required=True)
    sender.add_argument("--stall-s", type=float, required=True, help="the longest one write may block")
    egress = commands.add_parser("egress", help="the trace of this box's egress, read again at a run's end")
    egress.add_argument("--trace-url", required=True)
    check = commands.add_parser("hostcheck", help="whether this box's traffic is direct, and its free ports")
    check.add_argument("--ports", type=int, nargs="*", default=[])
    check.add_argument("--trace-url", required=True)
    return parser


def main() -> None:
    """Run one command and print its record as the last JSON line."""
    args = _parser().parse_args()
    match args.command:
        case "connects":
            warmup = connect_times(args.host, args.port, args.warmup, args.pause_s, CONNECT_TIMEOUT_S)
            measured = connect_times(
                args.host, args.port, args.count, args.pause_s, CONNECT_TIMEOUT_S, after=args.warmup > 0
            )
            emit(connects(warmup, measured, args.count, os.getloadavg()))
        case "listen":
            emit(listened(listen(args.port, args.seconds, args.token)))
        case "end":
            emit(ended(end(args.port, args.token)))
        case "recv":
            wire = Wire(args.peer, args.frame_bytes, time.monotonic() + args.seconds)
            emit(receive(args.port, args.out, wire, args.frames))
        case "send":
            emit(
                send(
                    args.host,
                    args.port,
                    frames=args.frames,
                    frame_bytes=args.frame_bytes,
                    period_s=args.period_s,
                    dial_s=args.dial_s,
                    stall_s=args.stall_s,
                )
            )
        case "relay":
            wire = Wire(args.peer, args.frame_bytes, time.monotonic() + args.seconds)
            emit(forwarded(relay(args.port, args.next, wire, args.reply_bytes)))
        case "lap":
            back = Wire(args.peer, args.back_bytes, time.monotonic() + args.seconds)
            emit(
                lap(
                    args.port,
                    args.first,
                    back,
                    seconds=args.lap_s,
                    frame_bytes=args.frame_bytes,
                    period_s=args.period_s,
                )
            )
        case "egress":
            emit(trace(args.trace_url))
        case _:
            emit(hostcheck(args.ports, args.trace_url))


if __name__ == "__main__":
    main()
