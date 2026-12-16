"""The TCP probe of a rented box's ring port: does a connection from this machine to the box's public address and
forwarded TCP port reach an echo bound on that port inside the box, and does the box let that socket run the congestion
controller the ring's transport pins?

A TLS dialler connects to the address and port a manifest names, and the TLS adapter pins CUBIC on its listener and
every connection, refusing a host that won't run it (`tls/upgrade.rs`, `pin_cubic`), so a box serves a TLS ring only
when its forwarded TCP port reaches the socket bound inside and its kernel lets an unprivileged socket run CUBIC, which
it may only when the controller is the host's default or `net.ipv4.tcp_allowed_congestion_control` lists it.
`tcp_problem` starts an echo on the box over ssh, bound on the box's own port with the controller set on its listening
socket and read back, as the adapter sets it, where the box's Python names Linux's TCP_CONGESTION, as the adapter pins
it on Linux alone; this machine then connects to the public address and port and sends a fresh nonce, which must come
back unchanged. The echo's start, its detached life and its end are the UDP probe's (`udp_probe`), and so are its
tries and waits. Its end binds the port with SO_REUSEADDR, as tokio's listener does, so a closed connection's TIME_WAIT
never reads as a held port; the probe here closes first, so the box keeps none. Ring placement's host check
(`pluralis.cli.placement.ring_port.ring_port_problems`) probes a TLS ring's candidates this way.
"""

import errno
import os
import secrets
import socket
from contextlib import ExitStack
from pathlib import Path
from typing import Final

from pluralis.cli import stops
from pluralis.cli.box import Box
from pluralis.cli.provision import SSH_WAIT_S
from pluralis.cli.udp_probe import ECHO_MARK, ECHO_SLACK_S, PROBE_TRIES, TOKEN_BYTES, echo_end, ended_echo

ECHO_FILE: Final = "place-tcp-echo.py"
# why: the line the echo prints, with why, when the box won't let its socket run the controller it was asked to pin
REFUSED_MARK: Final = "controller-refused:"
# units: bytes of a try's nonce, which the echo sends back
NONCE_BYTES: Final = 16
# why: a try's failure once its connect or a read outlasts its wait, in the words a socket's own timeout gives
TIMED_OUT: Final = "timed out"
# units: bytes TCP_CONGESTION's name may take, TCP_CA_NAME_MAX (include/net/tcp.h), zeros after the name
NAME_BYTES: Final = 16
# why: the box's side of the TCP probe. It sets the controller named in its fourth argument on its socket, where the
# box's Python names TCP_CONGESTION, and reads it back, printing REFUSED_MARK and why before it exits 1 when the box
# won't run it; then it binds the port, so a port it cannot bind fails the ssh call, and forks: the parent prints the
# child's pid and the probe's token after ECHO_MARK and exits, and the child, in a session of its own with its output
# closed, sends each connection's first bytes back and waits up to a second for the probe to close first, until its
# life ends; the token, its third argument, is in the child's command line too, which tells this probe's echo from
# any process that took its pid later
ECHO_SCRIPT: Final = f"""import os, socket, sys, time
port, life, token, controller = int(sys.argv[1]), float(sys.argv[2]), sys.argv[3], sys.argv[4:]
sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
if controller and hasattr(socket, "TCP_CONGESTION"):
    try:
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_CONGESTION, controller[0].encode())
        name = sock.getsockopt(socket.IPPROTO_TCP, socket.TCP_CONGESTION, {NAME_BYTES})
        running = name.split(bytes(1))[0].decode()
        why = "the socket runs " + running
    except OSError as error:
        running, why = None, error.strerror or str(error)
    if running != controller[0]:
        print("{REFUSED_MARK}", why, flush=True)
        sys.exit(1)
sock.bind(("0.0.0.0", port))
sock.listen()
if child := os.fork():
    print("{ECHO_MARK}", child, token, flush=True)
    os._exit(0)
os.setsid()
null = os.open(os.devnull, os.O_RDWR)
for stream in (0, 1, 2):
    os.dup2(null, stream)
sock.settimeout(1.0)
end = time.monotonic() + life
while time.monotonic() < end:
    try:
        conn, _ = sock.accept()
    except TimeoutError:
        continue
    with conn:
        conn.settimeout(1.0)
        try:
            conn.sendall(conn.recv({NONCE_BYTES}))
            conn.recv(1)
        except OSError:
            pass
"""
# why: a TCP port is free for a stage once a listener can bind it as tokio's does, with SO_REUSEADDR
ECHO_END: Final = echo_end(
    "s = socket.socket(socket.AF_INET, socket.SOCK_STREAM); "
    "s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1); "
    's.bind(("0.0.0.0", int(sys.argv[1])))'
)


def tcp_problem(
    box: Box, port: int, public: tuple[str, int], *, controller: str | None, wait_s: float, log: Path
) -> str | None:
    """None when the box, its echo bound on its own `port` with `controller` set on its socket where Linux's
    TCP_CONGESTION exists (None keeps the host's default), sends back a nonce this machine sends over a connection to
    `public`, its public address and the host port the provider maps to `port`, within PROBE_TRIES tries of `wait_s`
    each. Otherwise why not, the start's output appended to `log`: the box won't let a socket run `controller`, the
    echo did not start (the ssh call's exit), no try's connection to `public` got its nonce back, or the echo outlived
    the probe and still holds the port. The box runs the echo with its python3, which the caller provides."""
    life, token = PROBE_TRIES * wait_s + ECHO_SLACK_S, secrets.token_hex(TOKEN_BYTES)
    pinned = f" {controller}" if controller else ""
    start = f"cat > {ECHO_FILE} && python3 {ECHO_FILE} {port} {life} {token}{pinned}"
    since = log.stat().st_size if log.is_file() else 0
    started, failure = None, None
    try:  # why: the echo is ended however the probe here ends, its start interrupted or its error included
        started = box.ssh(start, timeout_s=SSH_WAIT_S, script=ECHO_SCRIPT, log=log)
        failure = answer_failure(public, tries=PROBE_TRIES, wait_s=wait_s) if started == 0 else None
    finally:
        ended = ended_echo(box, port, token, log, since, end=ECHO_END)
    if (refused := _refused(log, since)) is not None:
        return f"it doesn't allow {str(controller).upper()} (net.ipv4.tcp_allowed_congestion_control): {refused}"
    if started != 0:
        return f"the TCP echo did not start on the box (exit {started})"
    if failure is not None:
        return f"its ring port {port} doesn't answer from outside (TCP {public[0]}:{public[1]}: {failure})"
    return None if ended else "the TCP echo outlived its probe and still holds the port"


def _refused(log: Path, since: int) -> str | None:
    """Why the echo this probe started, whose output went into `log` past byte `since`, said the box won't run the
    controller it was asked to pin; None when it said nothing of the kind."""
    if not log.is_file():
        return None
    with log.open("rb") as text:
        text.seek(since)
        lines = text.read().decode(errors="replace").splitlines()
    said = [line.removeprefix(REFUSED_MARK).strip() for line in lines if line.startswith(REFUSED_MARK)]
    return said[-1] if said else None


def answer_failure(target: tuple[str, int], *, tries: int, wait_s: float) -> str | None:
    """None when a fresh nonce sent over a new connection to `target` comes back unchanged, within `tries` tries of
    `wait_s` each for the connect and for each read; otherwise the last try's failure: the socket error, or an answer
    that wasn't the nonce, as from another service a stale port mapping reaches. In a worker of a pool the operator's
    stop has reached, KeyboardInterrupt at the connect's or the read's next look (`stops.ready`)."""
    failure = f"none of {tries} tries"
    for _ in range(tries):
        nonce = secrets.token_bytes(NONCE_BYTES)
        try:  # boundary: a box's public port across the internet; a refused, reset or timed-out try is named
            with _connected(target, wait_s) as probe:
                probe.sendall(nonce)
                answer = _read(probe, len(nonce), wait_s)
        except OSError as error:
            failure = error.strerror or str(error)
            continue
        if answer == nonce:
            return None
        failure = "its answer was not the bytes sent"
    return failure


def _connected(target: tuple[str, int], wait_s: float) -> socket.socket:
    """A connection to the first address `target` resolves to, made within `wait_s`, its socket then blocking with
    `wait_s` as its timeout; TimeoutError once `wait_s` passes first and OSError when the connect fails, the socket
    closed either way."""
    family, kind, protocol, _, address = socket.getaddrinfo(*target, type=socket.SOCK_STREAM)[0]
    with ExitStack() as made:
        probe = made.enter_context(socket.socket(family, kind, protocol))
        probe.setblocking(False)
        if (code := probe.connect_ex(address)) not in {0, errno.EINPROGRESS}:
            raise OSError(code, os.strerror(code))
        if not stops.ready(probe, wait_s, sending=True):
            raise TimeoutError(TIMED_OUT)
        if code := probe.getsockopt(socket.SOL_SOCKET, socket.SO_ERROR):
            raise OSError(code, os.strerror(code))
        probe.settimeout(wait_s)
        made.pop_all()
    return probe


def _read(probe: socket.socket, size: int, wait_s: float) -> bytes:
    """Up to `size` bytes from `probe`, fewer when the peer closes first; TimeoutError when a read gets nothing within
    `wait_s` (`stops.ready`)."""
    answer = b""
    while len(answer) < size:
        if not stops.ready(probe, wait_s):
            raise TimeoutError(TIMED_OUT)
        if not (chunk := probe.recv(size - len(answer))):
            break
        answer += chunk
    return answer
