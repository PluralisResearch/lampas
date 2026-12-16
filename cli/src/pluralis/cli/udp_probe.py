"""The UDP probe of a rented box: does a datagram sent to its public address and forwarded UDP port come back from that
same address and port?

A QUIC dialler sends its handshake to the address a manifest names and drops any answer from another address, so a box
serves in a ring only when its forwarded UDP port reaches the socket bound inside and its answers leave from its public
address. A box behind a router that forwards only TCP, or whose answers leave through another mapping, fails.
`udp_problem` starts an echo on the box over ssh, bound on the box's own port, and `echoes` sends a fresh datagram from
this machine to the public address and port and checks the answer's bytes and source. The echo binds its port before it
detaches into a session of its own, so the ssh call's exit says whether the port was bound and no hangup reaches the
echo. Once the probe has its answer, has spent its tries or has failed here, its start interrupted among those, it ends
the echo and binds the port on the box again until a bind succeeds, so a repeated check or a stage finds the port free
at once; the echo's own life, the probe's tries and ECHO_SLACK_S, ends it should that call never reach the box, and a
wait over PROBE_WAIT_MAX_S is refused at the command line (`probe_wait`), so that life is always a few minutes at most.
The precedent is the network latency study's `udp_echo.py`. Ring placement's host check
(`pluralis.cli.placement.network.host_check`) probes every candidate this way, beside its egress check.
"""

import argparse
import secrets
import socket
from pathlib import Path
from typing import Final

from pluralis.cli import stops
from pluralis.cli.box import Box
from pluralis.cli.detached import filled
from pluralis.cli.provision import SSH_WAIT_S
from pluralis.cli.quantities import positive_finite

# units: seconds and tries. The probe's echo answers within one round trip, a few hundred milliseconds across a
# continent, and a datagram lost on the way gets four more tries
PROBE_WAIT_S: Final = 3.0
PROBE_TRIES: Final = 5
# units: seconds, the longest wait a try may take: twenty times the default, far past any round trip on the internet,
# and it keeps the echo's life at five minutes and a quarter
PROBE_WAIT_MAX_S: Final = 60.0
# units: seconds the echo outlives every try by: the ssh call's return to this machine and the first send
ECHO_SLACK_S: Final = 15.0
ECHO_FILE: Final = "place-udp-echo.py"
ECHO_MARK: Final = "echo-pid:"
# units: bytes of a probe's own token, which its echo carries in its arguments and its pid line
TOKEN_BYTES: Final = 8
# why: the box's side of the UDP probe. It binds the port first, so a port it cannot bind fails the ssh call, then
# forks: the parent prints the child's pid and the probe's token after ECHO_MARK and exits, and the child, in a session
# of its own with its output closed, echoes each datagram from the bound socket until its life ends, so the probe sees
# the address the box answers from, as a QUIC dialler does; the token, its third argument, is in the child's command
# line too, which tells the echo of this probe from any process that took its pid later
ECHO_SCRIPT: Final = f"""import os, socket, sys, time
port, life, token = int(sys.argv[1]), float(sys.argv[2]), sys.argv[3]
sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
sock.bind(("0.0.0.0", port))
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
        data, sender = sock.recvfrom(64)
    except TimeoutError:
        continue
    sock.sendto(data, sender)
"""


def echo_end(bind: str) -> str:
    """The shell that ends an echo, pid @PID@, only while that pid's command line holds its probe's token @TOKEN@, so a
    process that took the pid after the echo ended gets no signal; then runs `bind`, a python3 statement that binds
    port `int(sys.argv[1])`, @PORT@, from a fresh socket, every 0.1 s and 50 tries at most, so exit 0 says the port is
    free again. A zombie echo, which a container's first process may never reap, holds no socket."""
    return (
        'case "$(ps -o args= -p @PID@ 2>/dev/null)" in *@TOKEN@*) kill @PID@ 2>/dev/null;; esac; '
        f"for i in $(seq 50); do python3 -c 'import socket, sys; {bind}' @PORT@ 2>/dev/null "
        "&& exit 0; sleep 0.1; done; exit 1"
    )


ECHO_END: Final = echo_end('socket.socket(socket.AF_INET, socket.SOCK_DGRAM).bind(("0.0.0.0", int(sys.argv[1])))')


def udp_problem(box: Box, port: int, public: tuple[str, int], *, wait_s: float, log: Path) -> str | None:
    """None when the box, its echo bound on its own `port`, echoes a datagram sent to `public`, its public address and
    the host port the provider maps to `port`, from that same address and port, within PROBE_TRIES tries of `wait_s`
    each. Otherwise why not: the echo did not start on the box (the ssh call's exit, its output appended to `log`), or
    no echo came back from `public` itself, as from a box whose port is not forwarded or whose answers leave from
    another address, which a QUIC dialler drops during the handshake, or a socket error on this machine sending to it
    or reading its answer, as from a firewall here that refuses UDP or a route gone; or the echo outlived the probe and
    still holds the port. The box runs the echo with its python3, which the caller provides."""
    life, token = PROBE_TRIES * wait_s + ECHO_SLACK_S, secrets.token_hex(TOKEN_BYTES)
    start = f"cat > {ECHO_FILE} && python3 {ECHO_FILE} {port} {life} {token}"
    since = log.stat().st_size if log.is_file() else 0
    started, problem = None, None
    try:  # why: the echo is ended however the probe here ends, its start interrupted or its error included
        started = box.ssh(start, timeout_s=SSH_WAIT_S, script=ECHO_SCRIPT, log=log)
        problem = echo_problem(public, wait_s) if started == 0 else None
    finally:
        ended = ended_echo(box, port, token, log, since)
    if started != 0:
        return f"the UDP echo did not start on the box (exit {started})"
    return problem or (None if ended else "the UDP echo outlived its probe and still holds the port")


def ended_echo(box: Box, port: int, token: str, log: Path, since: int, *, end: str = ECHO_END) -> bool:
    """Whether the echo this probe started, which printed its pid and `token` into `log` past byte `since`, is ended
    and its port free again (`end`, an `echo_end` of the echo's socket, a UDP one's by default); False, signalling
    nothing, when this probe's start printed no such line, so a pid an earlier probe printed into the same log is never
    signalled."""
    lines: list[str] = []
    if log.is_file():
        with log.open("rb") as text:
            text.seek(since)
            lines = text.read().decode(errors="replace").splitlines()
    pids = [words[1] for line in lines if (words := line.split())[:1] == [ECHO_MARK] and words[2:] == [token]]
    if not pids or not pids[-1].isdigit():
        return False
    command = filled(end, {"@PID@": pids[-1], "@TOKEN@": token, "@PORT@": str(port)})
    return box.ssh(command, timeout_s=SSH_WAIT_S, log=log) == 0


def echo_problem(public: tuple[str, int], wait_s: float) -> str | None:
    """None when `public` echoes a fresh datagram from itself within PROBE_TRIES tries of `wait_s` each (`echoes`);
    otherwise why not, a socket error on this machine named with the address it was sending to."""
    try:  # boundary: a socket error sending from this machine fails the box's probe by name, so its check is written
        if echoes(public, tries=PROBE_TRIES, wait_s=wait_s):
            return None
    except OSError as error:
        return f"the UDP probe of {public[0]}:{public[1]} failed on this machine: {error}"
    return f"UDP {public[0]}:{public[1]} does not echo from that address, so no QUIC peer can dial it"


def probe_wait(text: str) -> float:
    """A UDP or TCP probe's wait as argparse's type: a finite number of seconds above zero (`positive_finite`) and at
    most PROBE_WAIT_MAX_S, refused at parse otherwise, since a longer one lets an echo outlive any check by hours."""
    wait_s = positive_finite(text)
    if wait_s > PROBE_WAIT_MAX_S:
        message = f"{text!r} is over {PROBE_WAIT_MAX_S} s, far past any echo's round trip"
        raise argparse.ArgumentTypeError(message)
    return wait_s


def echoes(target: tuple[str, int], *, tries: int, wait_s: float) -> bool:
    """Whether a fresh datagram sent to `target` comes back unchanged from `target` itself, within `tries` sends of
    `wait_s` each; an answer from any other address or port is a failed probe, as it is for a QUIC dialler. In a
    worker of a pool the operator's stop has reached, KeyboardInterrupt at the wait's next look (`stops.ready`)."""
    for _ in range(tries):
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
            nonce = secrets.token_bytes(16)
            probe.sendto(nonce, target)
            if stops.ready(probe, wait_s):
                data, source = probe.recvfrom(64)
                return data == nonce and source == target
    return False
