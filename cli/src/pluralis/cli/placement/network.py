"""The operator's half of ring placement: each step's commands on the candidate boxes over ssh, with the box's half
(`placement.probe`) copied to each box first, every call bounded and its whole output kept under the step's own
folder in `logs/`, by box and edge, so a later pass never writes over an earlier one's. Every message a box prints is
decoded into its contract (`placement.messages`) before anything is decided from it, so a command that failed or
printed an incomplete message is a named refusal, never a measurement.

Precedent: the v4ring harness's `netprobe.py` (the host check, the probe tools' provision, the matrix in
circle-method rounds, the bursts in host-disjoint batches, the forward lap) and the mesh-llm runner's network gate.
Kept: a host is direct only when its egress address, seen by Cloudflare's trace, is its public address, no proxy
variable or tunnel interface is set and WARP is off, and its traffic leaves in its listed country; a burst window
counts only when its sender sent every frame it was asked for, the receiver logged every frame sent, and at least
MIN_BURST_FRAMES remain after the warm-up; the lap's relays start before the head. Changed: the matrix probes ordered
pairs, both directions of each circle-method pair at once, so a one-way block shows in the matrix, and only the pairs
its caller names; the bursts run in the batches of an edge colouring of the usable edges (`placement.colouring`),
where the harness packed host-disjoint batches greedily; a server whose peer never comes is ended by a local END
instead of a kill; the host check asks the card for its name. Left out: the traceroutes and the colo geography, which
recorded and never decided.
"""

import itertools
import secrets
import time
from collections.abc import Callable, Collection, Mapping, Sequence
from concurrent.futures import Future
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from msgspec import structs

from pluralis.cli import stops
from pluralis.cli.aws import AWS, TIMER_QUERY, timer_refusal
from pluralis.cli.box import COPY_TIMEOUT_S, Box
from pluralis.cli.deadline import Wait
from pluralis.cli.guard import Guard, read_guard
from pluralis.cli.placement import colouring, probe
from pluralis.cli.placement.choice import RETRANSMIT_MS, STALL_MS, healthy
from pluralis.cli.placement.faults import UNANSWERED
from pluralis.cli.placement.messages import (
    Check,
    Connects,
    Ended,
    Forwarded,
    HostChecked,
    Lapped,
    Listened,
    Message,
    Ready,
    Received,
    Sent,
    decode,
    failed,
)
from pluralis.cli.placement.records import BurstEdge, GateHop, HostCheck, Visit
from pluralis.cli.placement.ring_port import PORTS_NEEDED, picked_ports, ring_port_problems
from pluralis.cli.placement.seed_records import Candidate
from pluralis.cli.provider import provider_of
from pluralis.cli.provision import UBUNTU_ARCHIVE
from pluralis.contracts.transports import TRANSPORTS

TOOL: Final = "place-probe.py"
LOGS: Final = "logs"
BURSTS: Final = "place-bursts"
# why: the per-frame log each burst's receiver writes under BURSTS, named for the burst's two ends
FRAME_LOG: Final = "{src}-{dst}.jsonl"
# why: the burst summary needs MIN_BURST_FRAMES frames after the warm-up for its p95 to be a rank
MIN_BURST_FRAMES: Final = 20
TUNNEL_PREFIXES: Final = ("tun", "tap", "wg", "ppp", "ipsec", "vti", "gre", "zt", "tailscale")
GPU_QUERY: Final = "nvidia-smi --query-gpu=name,memory.total --format=csv,noheader"
INSTALL_PYTHON: Final = (
    f"command -v python3 >/dev/null 2>&1 || {{ {UBUNTU_ARCHIVE}; apt-get update -qq && "
    "DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends python3 >/dev/null; }"
)
# units: seconds. An ssh call gets SLACK_S beyond what its command should take; installing python3 gets INSTALL_S;
# a server's ready line is waited for READY_S, looked for READY_POLL_S apart
SLACK_S: Final = 60.0
INSTALL_S: Final = 300.0
READY_S: Final = 30.0
READY_POLL_S: Final = 0.02
# units: bytes. The box's half prints a ready line and a message or two, so a call's log keeps LOG_BYTES at most; a
# listener stops only at an END carrying its random token of TOKEN_BYTES, so no step's END stops another's listener
LOG_BYTES: Final = 1 << 20
TOKEN_BYTES: Final = 16
GPU_S: Final = 60.0
# units: seconds between a gate's connects, so a loss period shows as connects of a second or more, not a queue
GATE_PAUSE_S: Final = 0.2


def _unguarded(
    box: Box,
    candidate: Candidate,
    logs: Path,
    deadline_utc: int,
    wait_s: float,
    left_s: Callable[[], float],
    gcp_guard: Callable[[Candidate], str | None],
) -> str | None:
    """None when the box's deadline guard is armed: a vast box's said within `wait_s`, and before the rental's
    deadline, `left_s()` seconds away, that it armed for the candidate's instance, label and `deadline_utc`, its log
    copied beside the host check's, an AWS box's boot timer reads back
    active and due at `deadline_utc`, which its boot armed before its sshd answered, and a GCP box's termination time
    and marks read back from GCP (`gcp_guard`); otherwise why the box is kept out."""
    if candidate.instance_id is None:
        return "the candidate has no instance, so no guard can arm for it"
    if isinstance(candidate.instance_id, str) and provider_of(candidate.instance_id) == AWS:
        status, text = _output(box, TIMER_QUERY, timeout_s=SLACK_S, log=logs / f"{candidate.name}-timer.log")
        why = timer_refusal(text, deadline_utc) if status == 0 else f"its timer's read exited {status}"
        return None if why is None else f"its deadline guard is not armed: {why}"
    if not isinstance(candidate.instance_id, int):
        return gcp_guard(candidate)
    word, detail = read_guard(
        box,
        logs / f"{candidate.name}-guard.log",
        instance_id=candidate.instance_id,
        label=candidate.label,
        deadline=deadline_utc,
        wait_s=wait_s,
        left_s=left_s,
    )
    return None if word is Guard.ARMED else f"its deadline guard is {word}: {detail}"


def _output(box: Box, command: str, *, timeout_s: float, log: Path) -> tuple[int, str]:
    """`command` on the box, ended once LOG_BYTES of its output reach `log`: its exit status and all `log` holds."""
    log.parent.mkdir(parents=True, exist_ok=True)
    status = box.ssh(command, timeout_s=timeout_s, log=log, max_bytes=LOG_BYTES)
    return status, log.read_text(encoding="utf-8", errors="replace") if log.is_file() else ""


def ask[T: Message](
    box: Box, command: str, kind: type[T], *, timeout_s: float, log: Path, check: Check[T] | None = None
) -> T | str:
    """`command`'s message, decoded as `kind` and held to `check`, or why it is refused."""
    status, text = _output(box, command, timeout_s=timeout_s, log=log)
    return decode(status, text, kind, check)


def came_up[T](log: Path, wait_s: float, call: Future[T]) -> bool:
    """Whether the server whose output goes to `log` printed its ready message within `wait_s`, given up at once when
    its call has ended without one."""
    end = time.monotonic() + wait_s
    while time.monotonic() < end and not call.done():
        lines = log.read_text(encoding="utf-8", errors="replace").splitlines() if log.is_file() else []
        if any(isinstance(decode(0, line, Ready), Ready) for line in lines):
            return True
        stops.pause(READY_POLL_S)
    return False


def _asked(connects: int, warmup: int) -> Check[Connects]:
    """The check that a box made exactly the connects and warm-up connects it was asked for."""

    def check(message: Connects) -> str | None:
        made = (message.requested, len(message.warmup_ms) + len(message.warmup_failures))
        return None if made == (connects, warmup) else f"{made} connects and warm-up, not the ({connects}, {warmup})"

    return check


def host_check(  # noqa: PLR0913  # why: the candidate and its box, the trace, its logs, the ring, its echo's wait, the guards
    candidate: Candidate,
    box: Box,
    trace_url: str,
    logs: Path,
    echo_wait_s: float,
    *,
    transport: str,
    deadline_utc: int,
    guard_wait_s: float,
    left_s: Callable[[], float],
    gcp_guard: Callable[[Candidate], str | None],
) -> HostCheck:
    """Copy the box's half and check the host: ssh and python3, its deadline guard's word that it armed for this
    instance, label and `deadline_utc` (waited for up to `guard_wait_s`, and never past the rental's deadline,
    `left_s()` seconds away), or a GCP box's guard as GCP shows it
    (`gcp_guard`), the card's name, then the egress, proxies, tunnels, load and the mapped ports this box can bind,
    as many as the ring's `transport` needs (PORTS_NEEDED, `picked_ports`), and once nothing else keeps it out, the
    port of the ring's link from outside, each probe waiting `echo_wait_s` for its echo (`ring_port_problems`); every
    problem that keeps it out of the ring is named. A box whose guard did not arm would bill on past the deadline once
    the machine that rented it is gone, so it is kept out, and the check records why (`HostCheck.unguarded`), its
    ssh's failure among them. When every problem it found may be this machine's, a call to the box that got no answer
    (UNANSWERED), its session's end closing aside (`messages.failed`), the probe tool's copy every try of which failed
    or the ring's port, which this machine probes, the check is `suspected`."""
    log = logs / f"{candidate.name}.log"
    answered = _output(box, INSTALL_PYTHON, timeout_s=INSTALL_S, log=log)[0] == 0
    unguarded = _unguarded(box, candidate, logs, deadline_utc, guard_wait_s, left_s, gcp_guard) if answered else None
    guard = unguarded if answered else "ssh, or python3 on the box, failed, so no guard of it was read back"
    copied = answered and box.send(Path(probe.__file__), TOOL) == 0
    gpu_status, gpu_text = _output(box, GPU_QUERY, timeout_s=GPU_S, log=logs / f"{candidate.name}-gpu.log")
    gpu = gpu_text.strip().splitlines()[-1] if gpu_status == 0 and gpu_text.strip() else None
    ports = sorted(candidate.tcp_ports, key=int)
    command = f"python3 {TOOL} hostcheck --ports {' '.join(ports)} --trace-url {trace_url}"
    checked: HostChecked | str = (
        ask(box, command, HostChecked, timeout_s=SLACK_S, log=log)
        if copied
        else ("the copy of the probe tool failed" if answered else "ssh, or python3 on the box, failed")
    )
    problems = [f"the card did not answer nvidia-smi (exit {gpu_status})"] if gpu is None else []
    suspects = [*problems] if failed(gpu_status, gpu_text) in UNANSWERED else []
    problems += [unguarded] if unguarded is not None else []
    if isinstance(checked, str):
        problems.append(f"the host check was refused: {checked}")
        suspects += problems[-1:] if answered and (checked in UNANSWERED or not copied) else []
        return HostCheck(
            name=candidate.name,
            instance_id=candidate.instance_id,
            public_ip=candidate.public_ip,
            ssh=answered,
            egress_ip=None,
            egress_loc=None,
            colo=None,
            warp=None,
            proxy_vars=[],
            tunnels=[],
            gpu=gpu,
            nproc=None,
            loadavg=[],
            probe_port=None,
            burst_port=None,
            problems=problems,
            unguarded=guard,
            suspected=suspects == problems,
        )
    trace, country = checked.trace, candidate.location.rsplit(",", 1)[-1].strip()
    tunnels = [name for name in checked.interfaces if name.startswith(TUNNEL_PREFIXES)]
    free, wire = checked.free_ports, TRANSPORTS[transport].wire
    checks = (
        (trace.ip is None, f"no egress trace: {trace.error}"),
        (
            trace.ip is not None and trace.ip != candidate.public_ip,
            f"egress {trace.ip} is not the public {candidate.public_ip}",
        ),
        (bool(country) and trace.loc not in {None, country}, f"egress leaves in {trace.loc}, listed {country}"),
        (bool(checked.proxy_vars), f"proxy variables {checked.proxy_vars}"),
        (bool(tunnels), f"tunnel interfaces {tunnels}"),
        (trace.warp not in {None, "off"}, "Cloudflare WARP in the path"),
        (len(free) < PORTS_NEEDED[wire], f"only {free} of the mapped ports {ports} are free"),
    )
    problems += [problem for failed, problem in checks if failed]
    probe_port, burst_port, ring_port = picked_ports(free, wire)
    host = HostCheck(
        name=candidate.name,
        instance_id=candidate.instance_id,
        public_ip=candidate.public_ip,
        ssh=answered,
        egress_ip=trace.ip,
        egress_loc=trace.loc,
        colo=trace.colo,
        warp=trace.warp,
        proxy_vars=checked.proxy_vars,
        tunnels=tunnels,
        gpu=gpu,
        nproc=checked.nproc,
        loadavg=checked.loadavg,
        probe_port=probe_port,
        burst_port=burst_port,
        ring_port=ring_port,
        problems=problems,
        unguarded=guard,
    )
    ported = [] if problems else ring_port_problems(candidate, box, host, transport, echo_wait_s, logs)
    problems, suspects = [*problems, *ported], [*suspects, *ported]
    return structs.replace(host, problems=problems, suspected=bool(problems) and suspects == problems)


@dataclass(frozen=True, slots=True, kw_only=True)
class Node:
    """A checked candidate as the network steps use it: its box, public address, and the two ports this placement
    took on it with the host ports the provider maps them to."""

    name: str
    box: Box
    ip: str
    probe_port: int
    probe_public: int
    burst_port: int
    burst_public: int


def circle_rounds(names: Sequence[str]) -> list[list[tuple[str, str]]]:
    """The circle method: len(names) - 1 rounds (one more for an odd count), each a matching of disjoint pairs."""
    ring: list[str | None] = [*names, *([None] if len(names) % 2 else [])]
    fixed, rest = ring[0], ring[1:]
    rounds: list[list[tuple[str, str]]] = []
    for _ in range(len(ring) - 1):
        pairs = [(fixed, rest[0]), *((rest[i], rest[-i]) for i in range(1, len(ring) // 2))]
        rounds.append([(a, b) for a, b in pairs if a is not None and b is not None])
        rest = rest[-1:] + rest[:-1]
    return rounds


def _end(node: Node, port: int, logs: Path, timeout_s: float = SLACK_S, token: str = "") -> Ended | str:
    """Send END, with a listener's `token`, to the node's server on `port` within `timeout_s`, so it waits no more."""
    command = f"python3 {TOOL} end --port {port} --token={token}"
    return ask(node.box, command, Ended, timeout_s=timeout_s, log=logs / f"{node.name}-end.log")


def matrix(
    nodes: Mapping[str, Node],
    pairs: Collection[tuple[str, str]],
    *,
    connects: int,
    warmup: int,
    pause_s: float,
    logs: Path,
) -> tuple[dict[str, str | None], list[Visit]]:
    """Connects between the two nodes of each of `pairs`, each way, to the other's listener: `connects` per ordered
    pair, `pause_s` apart, after `warmup` kept apart, both directions of a pair at once, in the circle method's rounds
    over the nodes, each kept to `pairs`, a round left with none dropped. Why each listener was refused, None for one
    that ran, and every visit, a refused one with why and no measurement."""
    timed = {frozenset(pair) for pair in pairs}
    rounds = [kept for whole in circle_rounds(sorted(nodes)) if (kept := [p for p in whole if frozenset(p) in timed])]
    visit_s = (connects + warmup) * (pause_s + probe.CONNECT_TIMEOUT_S)
    lifetime_s = len(rounds) * visit_s + SLACK_S
    check, token = _asked(connects, warmup), secrets.token_hex(TOKEN_BYTES)
    with stops.Threads(2 * len(nodes) + 1) as pool:
        listeners: dict[str, Future[Listened | str]] = {}
        for name, node in nodes.items():
            command = f"python3 {TOOL} listen --port {node.probe_port} --seconds {lifetime_s} --token {token}"
            log = logs / f"{name}-listen.log"
            listeners[name] = pool.submit(ask, node.box, command, Listened, timeout_s=lifetime_s + SLACK_S, log=log)
        for name, listener in listeners.items():
            came_up(logs / f"{name}-listen.log", READY_S, listener)

        def visit(number: int, src: str, dst: str) -> Visit:
            peer = nodes[dst]
            command = (
                f"python3 {TOOL} connects {peer.ip} {peer.probe_public} --count {connects} --warmup {warmup} "
                f"--pause-s {pause_s}"
            )
            log = logs / f"{src}-{dst}.log"
            made = ask(nodes[src].box, command, Connects, timeout_s=visit_s + SLACK_S, log=log, check=check)
            if isinstance(made, str):
                return Visit(
                    src=src,
                    dst=dst,
                    round=number,
                    refused=made,
                    samples_ms=[],
                    failures=[],
                    warmup_ms=[],
                    requested=connects,
                    loadavg=[],
                )
            return Visit(
                src=src,
                dst=dst,
                round=number,
                refused=None,
                samples_ms=made.samples_ms,
                failures=made.failures,
                warmup_ms=made.warmup_ms,
                requested=made.requested,
                loadavg=made.loadavg,
            )

        visits: list[Visit] = []
        for number, matched in enumerate(rounds, start=1):
            directed = [edge for a, b in matched for edge in ((a, b), (b, a))]
            sources, sinks = [a for a, _ in directed], [b for _, b in directed]
            visits += list(pool.map(visit, [number] * len(directed), sources, sinks))
        for ending in [pool.submit(_end, node, node.probe_port, logs, token=token) for node in nodes.values()]:
            ending.result()
        outcomes = {name: future.result() for name, future in listeners.items()}
    return {name: outcome if isinstance(outcome, str) else None for name, outcome in outcomes.items()}, visits


def _window(sent: Sent | str, received: Received | str) -> str | None:
    """Why a burst window leaves its edge unmeasured, or None when it completed."""
    if isinstance(sent, str):
        return f"the sender was refused: {sent}"
    if sent.error is not None:
        stopped = "never connected" if not sent.connected else f"stopped after {sent.frames} frames sent"
        return f"the sender {stopped}: {sent.error}"
    if isinstance(received, str):
        return f"the receiver was refused: {received}"
    if received.logged != sent.frames:
        return f"the receiver logged {received.logged} of {sent.frames} frames sent"
    if received.frames < MIN_BURST_FRAMES:
        return f"{received.frames} frames after the warm-up, fewer than the {MIN_BURST_FRAMES} a window needs"
    return None


def bursts(
    nodes: Mapping[str, Node],
    edges: Sequence[tuple[str, str]],
    *,
    frame_bytes: int,
    period_s: float,
    frames: int,
    logs: Path,
    dial_s: float = READY_S,
) -> list[BurstEdge]:
    """`frames` frames of `frame_bytes`, `period_s` apart, on each directed edge, in an edge colouring's batches
    (`colouring.batches`), so no two bursts share a box's link, the receiver up before its sender starts, which dials
    for `dial_s` at most and stops once a write blocks past STALL_MS, since a frame written that slowly arrived no
    sooner. The receiver takes exactly that burst from the sender's public address, which the host check showed is
    the address its traffic leaves from, and lives no longer than the burst and its dial take plus SLACK_S. Each edge's
    outcome."""
    life_s = frames * period_s + dial_s + SLACK_S

    def sent_all(message: Sent) -> str | None:
        # why: a connected sender sends every frame, or stops short only on a socket error, which it names
        whole = message.frames == frames or (message.error is not None and message.frames < frames)
        return None if not message.connected or whole else f"{message.frames} sent of {frames}"

    def one(src: str, dst: str) -> BurstEdge:
        source, sink = nodes[src], nodes[dst]
        recv_log = logs / f"{src}-{dst}-recv.log"
        receive_command = (
            f"mkdir -p {BURSTS} && python3 {TOOL} recv --port {sink.burst_port} "
            f"--out {BURSTS}/{FRAME_LOG.format(src=src, dst=dst)} --peer {source.ip} --frame-bytes {frame_bytes} "
            f"--frames {frames} --seconds {life_s}"
        )
        send_command = (
            f"python3 {TOOL} send {sink.ip} {sink.burst_public} --frames {frames} --frame-bytes {frame_bytes} "
            f"--period-s {period_s} --dial-s {dial_s} --stall-s {STALL_MS / 1e3}"
        )
        with stops.Threads(1) as pool:
            receiving = pool.submit(ask, sink.box, receive_command, Received, timeout_s=life_s + SLACK_S, log=recv_log)
            came_up(recv_log, READY_S, receiving)
            send_log = logs / f"{src}-{dst}-send.log"
            sent = ask(source.box, send_command, Sent, timeout_s=life_s + SLACK_S, log=send_log, check=sent_all)
            if isinstance(sent, str) or not sent.connected:
                _end(sink, sink.burst_port, logs)
            received = receiving.result()
        # why: a refused message counts nothing, so that end's counts stay None, never read as no frame or no connect
        sender = sent if isinstance(sent, Sent) else None
        window = received if isinstance(received, Received) else None
        return BurstEdge(
            src=src,
            dst=dst,
            connected=sender.connected if sender else None,
            sent=sender.frames if sender else None,
            sender_error=sender.error if sender else None,
            logged=window.logged if window else None,
            frames=window.frames if window else None,
            read_ms_p50=window.read_ms_p50 if window else None,
            read_ms_p95=window.read_ms_p95 if window else None,
            mbit_s_p50=window.mbit_s_p50 if window else None,
            problem=_window(sent, received),
        )

    measured: list[BurstEdge] = []
    for batch in colouring.batches(edges):
        with stops.Threads(max(1, len(batch))) as pool:
            measured += list(pool.map(one, [a for a, _ in batch], [b for _, b in batch]))
    return measured


def lap(
    nodes: Mapping[str, Node],
    order: Sequence[str],
    *,
    frame_bytes: int,
    plan_bytes: int,
    period_s: float,
    seconds: float,
    logs: Path,
) -> tuple[Lapped | str, dict[str, Forwarded | str]]:
    """The ring's lap in `order`, head first: a relay on every other node, each started and up before the head and
    taking frames only from the node before it, the tail's relay answering the head with a plan-sized frame, which
    the head takes only from the tail; every server lives no longer than the lap plus SLACK_S. The head's laps and
    each relay's forwarded frames, or why each was refused."""
    life_s = seconds + SLACK_S
    head = nodes[order[0]]
    with stops.Threads(len(order)) as pool:
        relays: dict[str, Future[Forwarded | str]] = {}
        for index, name in enumerate(order[1:], start=1):
            node, before, after = nodes[name], nodes[order[index - 1]], nodes[order[(index + 1) % len(order)]]
            reply = f" --reply-bytes {plan_bytes}" if after is head else ""
            command = (
                f"python3 {TOOL} relay --port {node.burst_port} --peer {before.ip} --frame-bytes {frame_bytes} "
                f"--next {after.ip}:{after.burst_public} --seconds {life_s}{reply}"
            )
            log = logs / f"{name}-relay.log"
            relays[name] = pool.submit(ask, node.box, command, Forwarded, timeout_s=life_s + SLACK_S, log=log)
        for name, relay in relays.items():
            came_up(logs / f"{name}-relay.log", READY_S, relay)
        first, tail = nodes[order[1]], nodes[order[-1]]
        command = (
            f"python3 {TOOL} lap --port {head.burst_port} --peer {tail.ip} --first {first.ip}:{first.burst_public} "
            f"--lap-s {seconds} --frame-bytes {frame_bytes} --back-bytes {plan_bytes} --period-s {period_s} "
            f"--seconds {life_s}"
        )
        lapped = ask(head.box, command, Lapped, timeout_s=life_s + SLACK_S, log=logs / f"{head.name}-lap.log")
        for name, future in relays.items():
            if not future.done():
                _end(nodes[name], nodes[name].burst_port, logs)
        forwarded = {name: future.result() for name, future in relays.items()}
    return lapped, forwarded


def gate(  # noqa: PLR0913  # why: the ring and its medians, the probe's count, logs, deadline, pacing and ready wait
    nodes: Mapping[str, Node],
    order: Sequence[str],
    qualified_ms: Mapping[tuple[str, str], float],
    *,
    connects: int,
    logs: Path,
    left_s: Callable[[], float],
    pause_s: float = GATE_PAUSE_S,
    ready_s: float = READY_S,
) -> list[GateHop]:
    """Every hop of the ring, the closing one too, probed in parallel from its source box by `connects` connects
    `pause_s` apart to the destination's probe listener, the port the matrix measured the hop's qualified median on,
    and judged against that median and the listener's own count (`_heard`). Every box listens for the gate's life, so
    no hop needs a destination's ssh port, which a cloud box opens to the operator alone; the listeners' ready lines
    are waited for at once, `ready_s` at most, so a silent listener fails only the hops into its box. Each call and
    wait takes at most what `left_s()`, the time left before the rental's deadline, gives it, so the gate never
    outlives the deadline. A hop whose probe or listener was refused or cut there is unhealthy, with why."""
    check, token = _asked(connects, 0), secrets.token_hex(TOKEN_BYTES)
    hops = [*itertools.pairwise(order), (order[-1], order[0])]
    visit_s = connects * (pause_s + probe.CONNECT_TIMEOUT_S)
    lifetime_s = min(visit_s + ready_s + SLACK_S, max(left_s(), 0.0))

    def hop(src: str, dst: str, listened: str | None) -> GateHop:
        peer = nodes[dst]
        command = (
            f"python3 {TOOL} connects {peer.ip} {peer.probe_public} --count {connects} --warmup 0 --pause-s {pause_s}"
        )
        timeout_s, log = min(visit_s + SLACK_S, max(left_s(), 0.0)), logs / f"{src}-{dst}.log"
        made: Connects | str = (
            f"its destination's listener never came up: {listened}"
            if listened is not None
            else ask(nodes[src].box, command, Connects, timeout_s=timeout_s, log=log, check=check)
        )
        refused = made if isinstance(made, str) else None
        samples: list[float] = [] if isinstance(made, str) else sorted(made.samples_ms)
        failed = connects if isinstance(made, str) else len(made.failures)
        median = samples[len(samples) // 2] if samples else None
        slow, qualified = sum(sample >= RETRANSMIT_MS for sample in samples), qualified_ms[src, dst]
        return GateHop(
            src=src,
            dst=dst,
            refused=refused,
            connects=connects,
            failed=failed,
            slow=slow,
            median_ms=median,
            qualified_ms=qualified,
            healthy=refused is None and healthy(median, failed, slow, qualified),
        )

    ring = {name: nodes[name] for name in order}
    with stops.Threads(2 * len(ring) + len(hops)) as pool:
        listeners: dict[str, Future[Listened | str]] = {}
        for name, node in ring.items():
            command = f"python3 {TOOL} listen --port {node.probe_port} --seconds {lifetime_s:.0f} --token {token}"
            log = logs / f"{name}-listen.log"
            bound = min(lifetime_s + SLACK_S, max(left_s(), 0.0))
            listeners[name] = pool.submit(ask, node.box, command, Listened, timeout_s=bound, log=log)
        # why: the listeners are waited for at once within one ready wait, so a ring of silent listeners waits ready_s
        # at most, and a silent listener never takes the wait of one after it, whose hops are probed once it is up
        wait_s = min(ready_s, max(left_s(), 0.0))
        logged = [logs / f"{name}-listen.log" for name in ring]
        came = pool.map(came_up, logged, [wait_s] * len(ring), listeners.values())
        up = {name: None if ready else _listener_down(listeners[name]) for name, ready in zip(ring, came, strict=True)}
        gated = list(pool.map(hop, [a for a, _ in hops], [b for _, b in hops], [up[b] for _, b in hops]))

        # why: an END before a listener binds finds none, so each is ended with its token once its ready line shows,
        # one that came up after the ready wait too, every late wait and END within one wait of SLACK_S together
        cleanup = Wait(ends=time.monotonic() + min(SLACK_S, max(left_s(), 0.0)))

        def ended(name: str) -> None:
            if came_up(logs / f"{name}-listen.log", cleanup.left_s(), listeners[name]):
                _end(ring[name], ring[name].probe_port, logs, cleanup.left_s(), token)

        list(pool.map(ended, ring))
        heard = {name: call.result() for name, call in listeners.items()}
    return [_heard(hop, heard[hop.dst]) for hop in gated]


def _heard(hop: GateHop, listened: Listened | str) -> GateHop:
    """`hop` as its destination's listener heard it: unhealthy, with why, once that listener was refused or cut, or
    accepted fewer connects than the source made, since the source's connects then reached something else, as a stale
    public port mapping answers them; `hop` as it was otherwise, or once its probe was refused already."""
    made = hop.connects - hop.failed
    if hop.refused is not None or (isinstance(listened, Listened) and listened.accepted >= made):
        return hop
    if isinstance(listened, str):
        why = f"its destination's listener gave no count of the connects it accepted: {listened}"
    else:
        why = (
            f"its destination's listener accepted {listened.accepted} of the {made} connects its source made, so the "
            "others reached something else"
        )
    return structs.replace(hop, refused=why, healthy=False)


def _listener_down(call: Future[Listened | str]) -> str:
    """Why a gate's listener printed no ready line: its call's refusal once it ended, else that it stayed silent."""
    refused = call.result() if call.done() else None
    return refused if isinstance(refused, str) else f"no ready line within {READY_S:g} s"


def fetch_bursts(
    nodes: Mapping[str, Node], edges: Sequence[tuple[str, str]], into: Path, *, copy_s: float = COPY_TIMEOUT_S
) -> dict[str, int]:
    """The per-frame logs of every receiver the burst schedule `edges` names, copied into `into/<node>/`, a copy that
    failed copied again within `copy_s` (`Box.fetched`), since a lost link fails scp as the box's own fault does; scp's
    last exit by receiver. Only a receiver writes a log, so a node no burst ran into owes none and is not asked."""
    receivers = sorted({dst for _, dst in edges})

    def one(name: str) -> int:
        into.mkdir(parents=True, exist_ok=True)
        box, what = nodes[name].box, f"the copy of {name}'s per-frame logs"
        return box.fetched(BURSTS, into / name, box.wait(copy_s), what=what)

    with stops.Threads(max(1, len(receivers))) as pool:
        return dict(zip(receivers, pool.map(one, receivers), strict=True))
