"""Ring placement's network steps on the fake network (`conftest.py`): stand-in boxes reached through the stand-in ssh
and scp, the box's half of placement running there as real local processes over real localhost sockets, with delay,
throttling and refusal injected in front of a box's ports.
"""

import contextlib
import itertools
import json
import os
import secrets
import shutil
import signal
import socket
import statistics
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
from msgspec import structs

from pluralis.cli import aws_groups, gcp_rules
from pluralis.cli.aws import listed_from_aws
from pluralis.cli.detached import filled
from pluralis.cli.gcp import listed_from_gcp
from pluralis.cli.placement import command, fleet, network, records, ring_port
from pluralis.cli.placement.choice import LAP_WARMUP
from pluralis.cli.placement.messages import Lapped
from pluralis.cli.placement.origin import Origin
from pluralis.cli.placement.records import Choice, RouteHop
from pluralis.cli.placement.seed_records import Seed
from pluralis.cli.stops import interrupts
from pluralis.cli.tcp_probe import tcp_problem
from pluralis.cli.udp_probe import ECHO_END, ECHO_FILE, ECHO_MARK, TOKEN_BYTES, udp_problem

# why: these tests run the box tools' own paths on the stand-in boxes, the probe's connects, burst, lap and host check
# and the route tool's trace, so coverage measures the boxes' processes too
pytestmark = pytest.mark.usefixtures("measured_boxes")

FRAME = 197_225
PLAN = 364
# units: seconds each UDP probe waits for its echo, a loopback round trip's many times over, and each TCP probe's
# connect and read wait, which a refused connect never spends
UDP_WAIT_S = 0.05
TCP_WAIT_S = 1.0
# units: UTC epoch seconds, the instant a cloud box's guard is to end it, and that instant a minute late, in
# microseconds, as the bus gives a timer's next instant
DUE_UTC = 4_070_912_400
LATE_US = (DUE_UTC + 60) * 1_000_000
LATE = f"its deadline guard is not armed: its deadline timer fires at epoch microsecond {LATE_US}, not {DUE_UTC}000000"
# why: a GCP guard reader's word, which shows in an AWS box's problems if the check ever asks it of one
GCP_KEPT_OUT = "its deadline guard is not armed: read through the GCP guard reader"
# why: a box listed in ERON X's AS211816, and two ICMP traces vast boxes printed toward an ERON X box, as MiMo's
# benchmark's hand traces hold them, that box's address replaced by the listed one: host 604253's, its gateway and then
# silent TTLs, the 27 after the third left out, and an ISP Alliance box's, through its own network's router, NIX.CZ's
# peering LAN, whose routers no AS announces, and ERON X
LISTED = "192.31.196.9"
ERON_X = (211816, "ASERONX - ERON X s.r.o., CZ")
# why: four more boxes listed elsewhere, the first in ERON X's network too and each other in a network of its own
ELSEWHERE = {
    "b3": ("192.0.2.3", ERON_X),
    "b6": ("192.0.2.6", (64503, "EXAMPLE-B - Example B, XX")),
    "b9": ("192.0.2.9", (64504, "EXAMPLE-C - Example C, XX")),
    "b10": ("192.0.2.10", (64505, "EXAMPLE-D - Example D, XX")),
}
UNPLACED_ROUTERS = ("185.188.187.99", "185.188.187.24")
ROUTERS = {LISTED: ERON_X, "91.210.16.31": None, "194.26.196.229": ERON_X, **dict(ELSEWHERE.values())}
ROUTERS |= dict.fromkeys(UNPLACED_ROUTERS)
UNANSWERED = f"""traceroute to {LISTED} ({LISTED}), 30 hops max, 60 byte packets
 1  172.17.0.1  0.085 ms *  0.004 ms
 2  * * *
 3  * * *
"""
THROUGH_NIX = f"""traceroute to {LISTED} ({LISTED}), 30 hops max, 60 byte packets
 1  172.17.0.1  0.036 ms *  0.006 ms
 2  * 93.91.156.81  1.482 ms  1.443 ms
 3  91.210.16.31  0.457 ms  0.467 ms  0.469 ms
 4  194.26.196.229  0.509 ms * *
 5  * * *
"""
# why: that box's trace cut after its own network's router, the route of a box whose network's routers answer and drop
# every probe past them, as a Cogent box's route showed Cogent's routers alone
OWN_ROUTER = f"""traceroute to {LISTED} ({LISTED}), 30 hops max, 60 byte packets
 1  172.17.0.1  0.036 ms *  0.006 ms
 2  * 93.91.156.81  1.482 ms  1.443 ms
 3  * * *
"""
# why: the first nine TTLs of a Vodafone CZ box's route toward an O2 box as placement's trace recorded it, its private
# TTLs 2 to 5 left out: its own network's router, then two answering from addresses no AS announces and no listed
# exchange's LAN holds, then silence, as where the routers after them drop the probes
UNPLACED = f"""traceroute to {LISTED} ({LISTED}), 30 hops max, 60 byte packets
 1  172.17.0.1  0.067 ms  0.004 ms  0.003 ms
 6  86.49.93.233  6.979 ms  5.038 ms  5.516 ms
 7  {UNPLACED_ROUTERS[0]}  9.271 ms  10.027 ms  9.991 ms
 8  {UNPLACED_ROUTERS[1]}  9.974 ms  6.883 ms  6.864 ms
 9  * * *
"""
# why: a box's probe tool whose connects print one sample and exit 124, the reply a review gave a gate, while its
# listener and its END run the real tool beside it, so the hops into that box still measure
CONNECTS_CUT_SHORT = """import runpy, sys
from pathlib import Path
if sys.argv[1] == "connects":
    print('{"samples_ms": [1]}')
    sys.exit(124)
runpy.run_path(str(Path(__file__).with_name("real-probe.py")), run_name="__main__")
"""
# why: b1's probe tool whose listener stops at its ready line, as one ended early does, another gate's listener taking
# its port before that line shows, and whose call stays open until the gate's END has run on b1, as an ssh session
# still returning does; the other listener, holding none of the call's streams, writes its pid to `other.pid` and its
# lines to `other.out`, beside the tool
LISTENER_REPLACED = """import runpy, subprocess, sys, time
from pathlib import Path
here, words = Path(__file__).parent, sys.argv[1:]
real = [sys.executable, str(here / "real-probe.py")]
if words[0] != "listen":
    runpy.run_path(real[1], run_name="__main__")
    (here / f"{words[0]}-ran").touch()
    sys.exit()
words[words.index("--seconds") + 1] = "0"
own = subprocess.run([*real, *words], capture_output=True, text=True, check=True).stdout.splitlines()
port = words[words.index("--port") + 1]
with open(here / "other.out", "w") as out:
    words = [*real, "listen", "--port", port, "--seconds", "10", "--token", "00" * 16]
    other = subprocess.Popen(words, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.DEVNULL)
(here / "other.pid").write_text(str(other.pid))
ends = time.monotonic() + 5.0
while not (here / "other.out").read_text() and time.monotonic() < ends:
    time.sleep(0.01)
print(own[0], flush=True)
while not (here / "end-ran").exists() and time.monotonic() < ends:
    time.sleep(0.01)
print(own[-1], flush=True)
"""


@pytest.mark.model
@pytest.mark.assertion("AWS-7")
@pytest.mark.parametrize(
    ("box_id", "timer", "problems"),
    [
        pytest.param(
            "aws:us-east-1:i-0aaa", f"active {DUE_UTC * 1_000_000}", [], id="an-aws-timer-due-at-its-deadline"
        ),
        pytest.param(
            "aws:us-east-1:i-0aaa",
            f"active {LATE_US}",
            [LATE],
            id="an-aws-timer-due-a-minute-late",
        ),
        pytest.param(
            "aws:us-east-1:i-0aaa",
            None,
            ["its deadline guard is not armed: its timer's read exited 1"],
            id="an-aws-box-with-no-timer",
        ),
    ],
)
def test_the_host_check_reads_a_cloud_boxs_guard_off_its_timer(fake_net, trace_url, tmp_path, box_id, timer, problems):
    """A box direct on every other count, checked as an AWS box: passed when systemd's bus shows its timer active and
    due at its deadline, and kept out by name when it is due a minute late or the bus knows no timer, never through
    the GCP guard reader, whose word would show in its problems (a GCP box's own read is PLACE-33's). A check that
    took any AWS box as guarded would place one that bills on past its deadline once the operator's machine is gone."""
    net = fake_net(["b1"])
    if timer is not None:
        (net.homes["b1"] / "timer").write_text(timer)
    candidate = structs.replace(net.candidates["b1"], instance_id=box_id)
    box = fleet.box_of(candidate, net.run_dir / fleet.BOXES)

    host = network.host_check(
        candidate,
        box,
        trace_url,
        tmp_path,
        UDP_WAIT_S,
        transport="quic",
        deadline_utc=DUE_UTC,
        guard_wait_s=0.0,
        left_s=lambda: 3600.0,
        gcp_guard=lambda _: GCP_KEPT_OUT,
    )

    assert (host.problems, host.unguarded) == (problems, problems[0] if problems else None)


@pytest.mark.model
@pytest.mark.assertion("PLACE-8")
@pytest.mark.assertion("PLACE-47")
def test_host_check_names_what_keeps_a_box_out_of_the_ring(fake_net, trace_url, whois_of, tmp_path):
    """The check step copies the probe tool to each answering candidate and finds b1 direct with two of its free
    ports picked, b2 listed at another address than the one its traffic leaves from (a NAT gateway or a tunnel, which
    measured 7 to 8 ms against 2.5 ms for a direct host at one site), b3 whose card does not answer, b4 whose UDP
    port nothing answers on from outside, and b5 whose echo cannot start because another process holds its port, each
    named apart, b6, direct but for its deadline guard, which refused to arm, and b13, a fill of b2's site whose
    egress leaves off b2's /24. b3, b6, b9 and b10 are listed elsewhere too, b3 in b2's network, so the direct boxes
    trace toward b2, b6 and b9, three hosts in three networks: b7, whose routes by both probes show its gateway alone,
    and b12, whose routes show its own network's router and then nothing, are released, the eight refused gone before
    b7's first trace ran, while b1, whose route toward b2 shows NIX.CZ's router among its silent ones, b8, whose silent
    routes are its UDP probe's alone, and b11, whose routes toward b2 and b6 show routers the origin lookup can't
    place, stay. With three direct candidates it cannot place a three-stage ring and a spare, so it exits 1. A check
    that skipped the egress would place a stage behind a NAT; one that skipped the card would rent a stage that cannot
    run; one that skipped the UDP probe would place a stage no QUIC peer can dial, as a cheap host whose router
    forwards only TCP did; one that read an echo that never started as no echo would blame the host's network for its
    own failure; one that skipped the guard would place a box that bills on past the deadline once its renter is gone;
    one that passed a fill off its scout's /24 would seat it on hops measured from another address; one that skipped
    the traces would keep a box every hop of which the trace refuses, as host 604253 was kept; one that judged a box
    on a probe it couldn't run would release a box whose routers answer ICMP alone, one that judged it on one silent
    route would release b1, one that judged it on routers whose network it doesn't know, or on its one silent trace
    beside them, would release b11, and one that knew no router but an exchange's would keep b12."""
    names = [f"b{index}" for index in range(1, 14)]
    listed = {"b2": LISTED} | {name: address for name, (address, _) in ELSEWHERE.items()}
    net = fake_net(names, listed=listed, gpu_fails=("b3",), udp_closed=("b4",))
    routes = {("b1", LISTED): THROUGH_NIX, ("b11", LISTED): UNPLACED, ("b11", listed["b6"]): UNPLACED}
    routes |= {("b12", address): OWN_ROUTER for address in listed.values()}
    for name, address in itertools.product(("b1", "b7", "b8", "b11", "b12"), listed.values()):
        (net.homes[name] / "routes").mkdir(exist_ok=True)
        (net.homes[name] / "routes" / address).write_text(routes.get((name, address), UNANSWERED))
    (net.homes["b8"] / "icmp-fails").touch()
    refusal = "2026-11-03T00:00:00Z not armed: CONTAINER_API_KEY is unset\n"
    (net.homes["b6"] / "deadline-guard.log").write_text(refusal)
    (held_port,) = map(int, net.candidates["b5"].udp_ports)
    held = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    held.bind(("0.0.0.0", held_port))  # noqa: S104  # why: the echo binds every address, so this holds its port
    seed = Seed(
        run="0a1b2c3d",
        owner="erfan",
        model_id="m",
        drafts=5,
        stages=3,
        verify_bytes=FRAME,
        plan_bytes=PLAN,
        gpu_names=["RTX 3060"],
        location="Testland, XX",
        max_usd=1.0,
        hours=1.0,
        estimate_usd=0.3,
        created_utc="2026-10-30T00:00:00+00:00",
        deadline_utc="2099-01-01T00:00:00+00:00",
        vastai="vastai",
        refused={},
        candidates=[structs.replace(c, fill_of="b2") if c.name == "b13" else c for c in net.candidates.values()],
    )
    seeded(net, seed)
    labels = {c.instance_id: c.label for c in seed.candidates if c.instance_id is not None}
    rows = [{"id": box_id, "label": label, "actual_status": "running"} for box_id, label in labels.items()]
    (tmp_path / "vast" / "instances.json").write_text(json.dumps(rows))
    (net.homes["b7"] / "watch").write_text(str(tmp_path / "vast" / "instances.json"))

    status = command.check_step(
        command.parse_arguments(
            [
                *("check", "--run-dir", str(net.run_dir), "--trace-url", trace_url),
                *("--echo-wait-s", str(UDP_WAIT_S), "--whois", whois_of(ROUTERS)),
            ]
        ),
        pause_s=0.0,
    )
    held.close()
    checks = {host.name: host for host in records.read(net.run_dir, records.CHECK, records.Check).hosts}

    assert status == 1
    assert (checks["b1"].problems, checks["b8"].problems, checks["b11"].problems) == ([], [], [])
    dark = (
        "no router outside its network answered its UDP and ICMP traceroutes toward b2, b6, b9, so no hop from it can "
        "be shown to cross the public internet; it can serve once its network's routers answer either probe"
    )
    assert (checks["b7"].problems, checks["b12"].problems) == ([dark], [dark])
    at_traces = sorted(row["id"] for row in json.loads((net.homes["b7"] / "watched").read_text()))
    assert at_traces == [7001, 7007, 7008, 7011, 7012]
    assert net.listed(tmp_path / "vast") == [7001, 7008, 7011]
    assert (checks["b1"].probe_port, checks["b1"].burst_port) == tuple(
        sorted(map(int, net.candidates["b1"].tcp_ports))[:2]
    )
    assert checks["b1"].gpu == "NVIDIA RTX PRO 6000 Blackwell Server Edition, 97887 MiB"
    assert checks["b1"].origin == Origin(
        asn=64500, prefix="127.0.0.1/32", country="XX", registry="other", name="EXAMPLE-LOCAL - Example Local, XX"
    )
    assert checks["b2"].problems == [f"egress 127.0.0.1 is not the public {LISTED}"]
    assert checks["b3"].problems == [
        "the card did not answer nvidia-smi (exit 9)",
        f"egress 127.0.0.1 is not the public {listed['b3']}",
    ]
    (closed,) = net.candidates["b4"].udp_ports.values()
    assert checks["b4"].problems == [
        f"UDP 127.0.0.1:{closed} does not echo from that address, so no QUIC peer can dial it"
    ]
    assert checks["b5"].problems == ["the UDP echo did not start on the box (exit 1)"]
    assert checks["b6"].problems == [
        "its deadline guard is refused: CONTAINER_API_KEY is unset",
        f"egress 127.0.0.1 is not the public {listed['b6']}",
    ]
    assert checks["b13"].problems == ["egress 127.0.0.1 is off the /24 of b2, whose site it fills"]


@pytest.mark.model
@pytest.mark.assertion("PLACE-8")
def test_a_udp_probe_ends_its_echo_so_the_next_probe_and_a_stage_find_the_port_free(fake_net, tmp_path):
    """Two UDP probes of b1's port in a row both pass, the second at once, and a socket bound on that port right after
    them finds it free. An echo that outlived its probe would hold the port until its life ended, so a repeated host
    check would exclude a healthy box and a stage would fail to bind its QUIC port."""
    net = fake_net(["b1"])
    candidate = net.candidates["b1"]
    (port,) = map(int, candidate.udp_ports)
    box = fleet.box_of(candidate, net.run_dir / fleet.BOXES)
    public = ("127.0.0.1", port)

    first = udp_problem(box, port, public, wait_s=UDP_WAIT_S, log=tmp_path / "udp.log")
    second = udp_problem(box, port, public, wait_s=UDP_WAIT_S, log=tmp_path / "udp.log")
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as stage:
        stage.bind(("0.0.0.0", port))  # noqa: S104  # why: the echo binds every address, so a stage's bind meets it

    assert (first, second) == (None, None)


@pytest.mark.model
@pytest.mark.assertion("PLACE-8")
def test_a_udp_probe_that_fails_here_still_ends_its_echo_on_the_box(fake_net, tmp_path):
    """b1's echo starts with a wait so long that its life never ends, and the probe here then fails, sending to a
    port past 65535: the error reaches the caller, and a socket bound on the port right after finds it free, the echo
    ended. A probe that ended its echo only when it returned would leave the box's port held for good."""
    net = fake_net(["b1"])
    candidate = net.candidates["b1"]
    (port,) = map(int, candidate.udp_ports)
    box = fleet.box_of(candidate, net.run_dir / fleet.BOXES)

    with pytest.raises(OverflowError, match="port must be"):
        udp_problem(box, port, ("127.0.0.1", 70000), wait_s=1e308, log=tmp_path / "udp.log")
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as stage:
        stage.bind(("0.0.0.0", port))  # noqa: S104  # why: the echo binds every address, so a stage's bind meets it


@pytest.mark.model
@pytest.mark.assertion("PLACE-8")
def test_a_udp_probe_interrupted_while_its_echo_starts_still_ends_the_echo(fake_net, tmp_path):
    """The operator interrupts the probe's start call once b1's echo has bound its port and printed its pid, the call
    not yet returned: the interrupt reaches the caller, and a socket bound on the port right after finds it free. A
    probe that ended its echo only once its start returned would leave the port held until the echo's life ended, so
    an immediate repeated check would exclude a healthy box."""
    net = fake_net(["b1"])
    candidate = net.candidates["b1"]
    (port,) = map(int, candidate.udp_ports)
    box = fleet.box_of(candidate, net.run_dir / fleet.BOXES)
    (net.homes["b1"] / "linger").write_text(f"{ECHO_FILE} 10")
    log = tmp_path / "udp.log"
    caller = threading.get_ident()

    def interrupt() -> None:
        for _ in range(1000):
            if log.is_file() and ECHO_MARK in log.read_text(errors="replace"):
                signal.pthread_kill(caller, signal.SIGINT)
                return
            time.sleep(0.01)

    helper = threading.Thread(target=interrupt)
    helper.start()
    # why: an interrupt carries no message, so the match is the empty one
    with interrupts(), pytest.raises(KeyboardInterrupt, match=r"^$"):
        udp_problem(box, port, ("127.0.0.1", port), wait_s=UDP_WAIT_S, log=log)
    helper.join()
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as stage:
        stage.bind(("0.0.0.0", port))  # noqa: S104  # why: the echo binds every address, so a stage's bind meets it


@pytest.mark.model
@pytest.mark.assertion("PLACE-8")
def test_a_repeat_probe_whose_echo_never_starts_signals_no_pid_an_earlier_probe_printed(fake_net, tmp_path):
    """A first probe of b1 passes, and its log then names an unrelated process's pid as an earlier probe's echo, as a
    pid the box gave out again would; a second probe's echo cannot start, its port held here, so it prints no pid.
    The second probe says its echo did not start, and the unrelated process runs on. A cleanup that took the last pid
    anywhere in the shared log would signal whatever process took it."""
    net = fake_net(["b1"])
    candidate = net.candidates["b1"]
    (port,) = map(int, candidate.udp_ports)
    box = fleet.box_of(candidate, net.run_dir / fleet.BOXES)
    log = tmp_path / "udp.log"
    first = udp_problem(box, port, ("127.0.0.1", port), wait_s=UDP_WAIT_S, log=log)
    other = subprocess.Popen(["sleep", "30"], start_new_session=True)
    try:
        with log.open("a", encoding="utf-8") as earlier:
            earlier.write(f"{ECHO_MARK} {other.pid}\n")
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as held:
            held.bind(("0.0.0.0", port))  # noqa: S104  # why: the echo binds every address, so this holds its port
            second = udp_problem(box, port, ("127.0.0.1", port), wait_s=UDP_WAIT_S, log=log)
        alive = other.poll() is None
    finally:
        other.kill()
        other.wait()

    assert (first, second, alive) == (None, "the UDP echo did not start on the box (exit 1)", True)


@pytest.mark.model
@pytest.mark.assertion("PLACE-8")
@pytest.mark.parametrize("carries", [True, False], ids=["the-probes-own-echo", "a-process-that-took-its-pid"])
def test_the_echos_end_signals_a_pid_only_while_its_command_line_holds_the_probes_token(fake_net, carries):
    """The end of a probe's echo, given a pid and the probe's token, ends a process whose command line holds that
    token, as the echo's does, and leaves running one whose does not, as a process that took the echo's pid would.
    An end that signalled the pid it was given would end whatever process holds it now."""
    net = fake_net(["b1"])
    candidate = net.candidates["b1"]
    (port,) = map(int, candidate.udp_ports)
    box = fleet.box_of(candidate, net.run_dir / fleet.BOXES)
    token = secrets.token_hex(TOKEN_BYTES)
    words = ["python3", "-c", "import time; time.sleep(30)", *([token] if carries else [])]
    process = subprocess.Popen(words, start_new_session=True)
    try:
        end = filled(ECHO_END, {"@PID@": str(process.pid), "@TOKEN@": token, "@PORT@": str(port)})
        freed = box.ssh(end, timeout_s=30.0)
        ended = process.wait(timeout=5.0) is not None if carries else process.poll() is not None
    finally:
        process.kill()
        process.wait()

    assert (freed, ended) == (0, carries)


@pytest.mark.model
@pytest.mark.assertion("PLACE-30")
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(("VAST_API_KEY", "vastai", "refused: VAST_API_KEY is missing; "), id="no-vast-key"),
        pytest.param(
            ("", "/gone/vastai", "refused: the vast CLI '/gone/vastai' is neither an executable file"),
            id="a-gone-vast-cli",
        ),
    ],
)
def test_a_check_without_the_vast_key_or_cli_its_release_needs_is_refused_before_it_reaches_a_box(
    fake_net, trace_url, whois, monkeypatch, capsys, case
):
    """A check run without VAST_API_KEY, or with the seed's vast CLI gone, both of which its release of a box whose
    guard didn't read back armed needs, exits 2 in one line naming it, before any ssh call reaches a box and before it
    writes its record. A check that ran first could find such a box and then fail to destroy it, leaving it billing
    with no guard."""
    unset, vastai, refusal = case
    net = fake_net(["b1"])
    seeded(net, structs.replace(seed_of(net), vastai=vastai))
    monkeypatch.delenv(unset, raising=False)
    check = ["check", "--run-dir", str(net.run_dir), "--trace-url", trace_url, "--whois", whois]

    code = command.main(check)
    (line,) = [line.partition(" ")[2] for line in capsys.readouterr().out.splitlines()]
    reached = (net.homes["b1"].parent / "forwarded.log").exists()

    assert (code, line.startswith(refusal), reached) == (2, True, False)
    assert not (net.run_dir / records.CHECK).exists()


@pytest.mark.model
@pytest.mark.assertion("PLACE-8")
def test_a_check_whose_udp_probe_cannot_send_from_here_names_it_over_the_last_check(fake_net, trace_url, whois):
    """A check passes with b1, b2 and b3 direct; then b3's UDP port maps to port 0, to which this machine's socket
    refuses to send. The rerun checks b3 alone, so it checks b3 again beside b1, held and direct, whose probe answers
    at the same moment: it releases b3 and fails, b1 and b2 seating no spare, its record over the first naming b3's
    probe failure, so no later step reads the first record's pass. A probe whose socket error escaped would end the
    check before its record, leaving the first one current with b3 still direct; one that judged b3 beside no other
    box kept it and failed, as if the fault were this machine's."""
    net = fake_net(["b1", "b2", "b3"])
    seed = seed_of(net)
    seeded(net, seed)
    check = [
        *("check", "--run-dir", str(net.run_dir), "--trace-url", trace_url),
        *("--echo-wait-s", str(UDP_WAIT_S), "--whois", whois),
    ]
    first = command.check_step(command.parse_arguments(check))
    (inner,) = net.candidates["b3"].udp_ports
    refused = [structs.replace(c, udp_ports={inner: 0}) if c.name == "b3" else c for c in seed.candidates]
    records.write(net.run_dir, records.SEED, structs.replace(seed, candidates=refused))

    second = command.check_step(command.parse_arguments(check))
    rechecked = records.read(net.run_dir, records.CHECK, records.Check)
    problems = {host.name: host.problems for host in rechecked.hosts}

    held = fleet.Holdings(net.run_dir, "erfan-place-0a1b2c3d").held()
    assert (first, second, problems["b1"], problems["b2"], len(problems["b3"]), len(held)) == (0, 1, [], [], 1, 2)
    assert problems["b3"][0].startswith("the UDP probe of 127.0.0.1:0 failed on this machine: [Errno ")
    assert rechecked.problems == [
        "the sites of 2 direct candidates seat the 2-stage ring but no spare in a cluster apart from it"
    ]


@pytest.mark.model
@pytest.mark.assertion("PLACE-15")
@pytest.mark.assertion("PLACE-30")
@pytest.mark.parametrize(
    ("guard", "expected"),
    [
        pytest.param("", (1, 0, [7003], ["b1", "b2", "b3"]), id="three-guarded-boxes"),
        pytest.param(
            "2026-11-03T00:00:00Z not armed: CONTAINER_API_KEY is unset\n",
            (3, 1, [], ["b1", "b2"]),
            id="b3-unguarded-its-destroy-failing",
        ),
    ],
)
def test_a_checks_rerun_checks_each_box_whose_check_failed_again(
    fake_net, trace_url, whois, unused_port, tmp_path, guard, expected
):
    """A first check's IP-to-ASN query fails, so no box has an origin AS, and when b3's guard refuses to arm, the
    check's destroy of b3 fails on vast, which leaves the run as an interrupt after the check's record does. Once the
    query and vast answer again, the rerun checks every box again, finds b1 and b2 direct, and b3 too when its guard
    armed, and destroys b3 when it didn't. A rerun that kept each failed check as done would keep every box out of the
    ring over a failure that has passed, and leave b3 billing with no guard once this machine is gone."""
    net = fake_net(["b1", "b2", "b3"])
    seeded(net, seed_of(net))
    with (net.homes["b3"] / "deadline-guard.log").open("a") as log:
        log.write(guard)
    b3, listing = net.candidates["b3"], tmp_path / "vast" / "instances.json"
    listing.write_text(json.dumps([{"id": b3.instance_id, "label": b3.label, "destroy_fails": True}]))
    check = ["check", "--run-dir", str(net.run_dir), "--trace-url", trace_url, "--echo-wait-s", str(UDP_WAIT_S)]

    first = command.check_step(command.parse_arguments([*check, "--whois", f"127.0.0.1:{unused_port()}"]), pause_s=0)
    listing.write_text(json.dumps([{"id": b3.instance_id, "label": b3.label}]))
    second = command.check_step(command.parse_arguments([*check, "--whois", whois]), pause_s=0)
    hosts = records.read(net.run_dir, records.CHECK, records.Check).hosts

    listed = [row["id"] for row in json.loads(listing.read_text())]
    assert (first, second, listed, [host.name for host in hosts if host.direct]) == expected


def provider_held(port: int) -> socket.socket:
    """A socket bound on every address at `port`, as a process the provider runs inside the container holds it."""
    held = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    held.bind(("0.0.0.0", port))  # noqa: S104  # why: the box's check binds every address, so this holds its port
    return held


@pytest.mark.model
@pytest.mark.assertion("PLACE-41")
def test_a_tls_rings_check_takes_the_highest_free_port_for_its_link_and_names_a_box_none_reaches_there(
    fake_net, trace_url, whois
):
    """On a TLS ring's seed, each box mapping four TCP ports: b1 is direct, its ring port its highest; b2, whose
    highest port is mapped to a host port nothing answers on, is kept out as unreachable there from outside; b3, whose
    provider holds its highest port, stays direct with the next highest as its ring port; b4, two of whose four are
    held, is kept out, since a TLS ring needs three; b5, whose highest port is mapped to another service, is kept out
    as answering with other bytes; with two direct boxes of the three a two-stage ring and its spare need, the check
    exits 1. A check that skipped the TCP probe would place a stage no TLS peer can dial; one that took a fixed port
    would drop a healthy box whenever its provider took that one; one content with two free ports would leave a box no
    port for its link; one content with any answer would place a box behind a stale mapping."""
    net = fake_net(["b1", "b2", "b3", "b4", "b5"], ring={"b2": ("closed", 0.0), "b5": ("other", 0.0)})
    ports = {name: sorted(map(int, candidate.tcp_ports)) for name, candidate in net.candidates.items()}
    seeded(net, structs.replace(seed_of(net), transport="tls"))
    check = [
        *("check", "--run-dir", str(net.run_dir), "--trace-url", trace_url),
        *("--echo-wait-s", str(TCP_WAIT_S), "--whois", whois),
    ]

    with contextlib.ExitStack() as holding:
        for port in (ports["b3"][3], ports["b4"][2], ports["b4"][3]):
            holding.enter_context(provider_held(port))
        status = command.check_step(command.parse_arguments(check))
    checks = {host.name: host for host in records.read(net.run_dir, records.CHECK, records.Check).hosts}
    unanswered, stale = (net.candidates[name].tcp_ports[str(ports[name][3])] for name in ("b2", "b5"))

    assert status == 1
    assert (checks["b1"].problems, checks["b1"].ring_port) == ([], ports["b1"][3])
    assert checks["b2"].problems == [
        f"its ring port {ports['b2'][3]} doesn't answer from outside (TCP 127.0.0.1:{unanswered}: Connection refused)"
    ]
    assert (checks["b3"].problems, checks["b3"].ring_port) == ([], ports["b3"][2])
    mapped = [str(port) for port in ports["b4"]]
    assert checks["b4"].problems == [f"only {ports['b4'][:2]} of the mapped ports {mapped} are free"]
    other_bytes = "its answer was not the bytes sent"
    assert checks["b5"].problems == [
        f"its ring port {ports['b5'][3]} doesn't answer from outside (TCP 127.0.0.1:{stale}: {other_bytes})"
    ]


@pytest.mark.model
@pytest.mark.assertion("PLACE-41")
def test_a_tcp_probe_ends_its_echo_so_the_next_probe_and_a_stage_find_the_port_free(fake_net, tmp_path):
    """Two TCP probes of b1's highest port in a row both pass, and a listener bound on that port right after them, as
    a stage's TLS listener binds it, finds it free. An echo that outlived its probe would hold the port until its life
    ended, so a repeated check would keep a healthy box out and a stage would fail to bind its link's port."""
    net = fake_net(["b1"])
    candidate = net.candidates["b1"]
    port = max(map(int, candidate.tcp_ports))
    box = fleet.box_of(candidate, net.run_dir)
    public = ("127.0.0.1", candidate.tcp_ports[str(port)])

    first = tcp_problem(box, port, public, controller="cubic", wait_s=TCP_WAIT_S, log=tmp_path / "tcp.log")
    second = tcp_problem(box, port, public, controller="cubic", wait_s=TCP_WAIT_S, log=tmp_path / "tcp.log")
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as stage:
        stage.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        stage.bind(("0.0.0.0", port))  # noqa: S104  # why: the echo binds every address, so a stage's bind meets it
        stage.listen()

    assert (first, second) == (None, None)


@pytest.mark.skipif(sys.platform != "linux", reason="a socket's congestion controller is Linux's TCP_CONGESTION")
@pytest.mark.model
@pytest.mark.assertion("PLACE-41")
@pytest.mark.parametrize(
    ("controller", "problem"),
    [
        pytest.param("cubic", None, id="cubic-which-the-kernel-runs"),
        pytest.param(
            "nosuch",
            "it doesn't allow NOSUCH (net.ipv4.tcp_allowed_congestion_control): No such file or directory",
            id="a-controller-the-kernel-refuses",
        ),
    ],
)
def test_a_tcp_probe_names_a_box_that_wont_run_the_rings_controller(fake_net, tmp_path, controller, problem):
    """b1's echo asks its kernel to run the controller the ring pins on its socket: CUBIC, which this Linux runs,
    passes, and a controller the kernel can't run, refused as a host refuses CUBIC when it's neither the default nor in
    net.ipv4.tcp_allowed_congestion_control, is named with the kernel's reason. A probe that never set the controller
    would place a box whose TLS stage then refuses to bind its link."""
    net = fake_net(["b1"])
    candidate = net.candidates["b1"]
    port = max(map(int, candidate.tcp_ports))
    box = fleet.box_of(candidate, net.run_dir)
    public = ("127.0.0.1", candidate.tcp_ports[str(port)])

    found = tcp_problem(box, port, public, controller=controller, wait_s=TCP_WAIT_S, log=tmp_path / "tcp.log")

    assert found == problem


@pytest.mark.unit
@pytest.mark.assertion("PLACE-41")
def test_the_port_a_tls_check_takes_on_a_cloud_box_is_the_one_its_rules_open_to_the_operator():
    """An AWS box and a GCP box as their providers list them, all four TCP ports free: a TLS ring's check takes 40000
    and 40001 for the probe and the bursts and 40003 for the link, and both the AWS group and the GCP rules open TCP
    40003 to the operator. A pick of another port, or rules that opened another, would keep every cloud box out of a
    TLS ring as unreachable from outside."""
    aws_box = listed_from_aws({"state": "running", "public_ip": "192.0.2.1", "tags": {"Name": "erfan-place-a-4"}})
    gcp_box = listed_from_gcp(
        {
            "name": "erfan-place-a-5",
            "status": "RUNNING",
            "networkInterfaces": [{"accessConfigs": [{"natIP": "192.0.2.2"}]}],
        }
    )

    picked = [ring_port.picked_ports(sorted(map(int, box.tcp_ports)), "tcp") for box in (aws_box, gcp_box)]

    assert picked == [(40000, 40001, 40003), (40000, 40001, 40003)]
    assert ("tcp", 40003, 40003, "198.51.100.7/32") in aws_groups.wanted([], "198.51.100.7")
    assert "tcp:40003" in gcp_rules.PORTS[gcp_rules.OPERATOR].split(",")


@pytest.mark.model
@pytest.mark.assertion("PLACE-21")
def test_trace_keeps_each_hops_route_with_the_origin_of_every_address(fake_net, trace_url, whois):
    """Over ring b1, b2, b3, checked direct, the trace runs each hop's traceroute both ways, from each end's box to the
    other end's public address, the closing b3 to b1 and its way back included, and keeps each route by UDP and by ICMP
    under traces/, with traceroute's lines as printed: the gateway 10.0.0.1 with no origin AS, a silent TTL, two
    routers of one TTL, an annotated answer, and the AS path 64501 (the transit), 64502 (the exchange), 64500 (the
    target's). Every hop is unproven, the stand-in boxes sharing one address and the stand-in routers holding
    documentation addresses (PLACE-22's table proves a hop); b2, whose ICMP traceroute fails, keeps its traces by UDP;
    b3, whose traceroute fails by both probes, has both its traces refused by name, every hop of the ring is refused
    with why (PLACE-23), and the step exits 1. A trace that skipped a hop's way back, the closing hop or a probe would
    leave that hop's proof one-sided, one that read !X or a star as an address would put a network in the path that
    the route never crossed, one that dropped the printed lines would leave the run without traceroute's own output,
    and one refused for its ICMP probe alone would refuse every box that may not send ICMP probes."""
    net = fake_net(["b1", "b2", "b3"])
    seeded(net, seed_of(net))
    check = [
        *("check", "--run-dir", str(net.run_dir), "--trace-url", trace_url),
        *("--echo-wait-s", str(UDP_WAIT_S), "--whois", whois),
    ]
    assert command.main(check) == 0
    (net.homes["b3"] / "route-fails").touch()
    (net.homes["b2"] / "icmp-fails").touch()
    order = ["b1", "b2", "b3"]
    chosen = Choice(
        inputs={},
        problems=[],
        order=order,
        lap_ms=1.0,
        hops_ms=[0.4, 0.4, 0.2],
        reverse_lap_ms=1.0,
        spare=None,
        spare_laps_ms=[],
        excluded={},
        sites={},
        frame_bytes=FRAME,
        edges=[],
    )
    records.write(net.run_dir, records.CHOICE, chosen)

    status = command.main(["trace", "--run-dir", str(net.run_dir), "--whois", whois])
    (written,) = (net.run_dir / records.TRACES).iterdir()
    traced = records.read(written.parent, written.name, records.Traced)

    refusal = "traceroute exited 1: connect: Network is unreachable"
    path, cut = [64501, 64502, 64500], f"udp {refusal}; icmp {refusal}"
    assert status == 1
    assert [(h.src, h.dst, h.refused, [r.as_path for r in h.routes], h.proven) for h in traced.hops] == [
        ("b1", "b2", None, [path, path], False),
        ("b2", "b3", None, [path, [64500]], False),
        ("b3", "b1", cut, [[64500], [64500]], False),
        ("b2", "b1", None, [path, [64500]], False),
        ("b3", "b2", cut, [[64500], [64500]], False),
        ("b1", "b3", None, [path, path], False),
    ]
    route = [
        RouteHop(ttl=1, addresses=["10.0.0.1"], rtt_ms=[0.412, 0.388, 0.371]),
        RouteHop(ttl=2, addresses=[], rtt_ms=[]),
        RouteHop(ttl=3, addresses=["198.51.100.1", "198.51.100.2"], rtt_ms=[1.204, 1.311, 1.198]),
        RouteHop(ttl=4, addresses=["203.0.113.7"], rtt_ms=[2.95, 3.01, 2.987]),
        RouteHop(ttl=5, addresses=["127.0.0.1"], rtt_ms=[3.402, 3.388, 3.391]),
    ]
    printed = [
        "traceroute to 127.0.0.1 (127.0.0.1), 30 hops max, 60 byte packets",
        " 1  10.0.0.1  0.412 ms  0.388 ms  0.371 ms",
        " 2  * * *",
        " 3  198.51.100.1  1.204 ms 198.51.100.2  1.311 ms  1.198 ms",
        " 4  203.0.113.7  2.950 ms !X  3.010 ms  2.987 ms",
        " 5  127.0.0.1  3.402 ms  3.388 ms  3.391 ms",
    ]
    assert [(r.probe, r.route, r.printed) for r in traced.hops[0].routes] == [
        ("udp", route, printed),
        ("icmp", route, printed),
    ]
    assert traced.hops[0].origins["10.0.0.1"] is None
    assert traced.problems == [
        f"the trace b3->b1 was refused: {cut}",
        f"the trace b3->b2 was refused: {cut}",
        "the hop b1->b2 is not shown to cross the public internet: b1 and b2 sit in one network",
        "the hop b2->b3 is not shown to cross the public internet: the trace b3->b2 was refused",
        "the hop b3->b1 is not shown to cross the public internet: the trace b3->b1 was refused",
    ]


def seeded(net, seed: Seed) -> None:
    """`seed` in `net`'s run folder, and the ownership log naming each of its candidates' boxes, as the seed step
    leaves them."""
    records.write(net.run_dir, records.SEED, seed)
    fleet.Holdings(net.run_dir, "erfan-place-0a1b2c3d").saw(
        {c.instance_id or 0: c.label for c in seed.candidates}, "created"
    )


def seed_of(net) -> Seed:
    """The seed record of a two-stage ring and its spare over `net`'s candidates, its deadline far off."""
    return Seed(
        run="0a1b2c3d",
        owner="erfan",
        model_id="m",
        drafts=5,
        stages=2,
        verify_bytes=FRAME,
        plan_bytes=PLAN,
        gpu_names=["RTX 3060"],
        location="Testland, XX",
        max_usd=1.0,
        hours=1.0,
        estimate_usd=0.3,
        created_utc="2026-10-30T00:00:00+00:00",
        deadline_utc="2099-01-01T00:00:00+00:00",
        vastai="vastai",
        refused={},
        candidates=list(net.candidates.values()),
    )


@pytest.mark.model
@pytest.mark.assertion("PLACE-9")
def test_matrix_measures_every_ordered_pair_and_counts_a_blocked_direction(fake_net, tmp_path):
    """Three boxes, b3's probe port refusing: the matrix visits all six ordered pairs, both directions of each pair in
    one round, five connects each; the four visits not into b3 hold five samples and no failure, and the two into b3
    five failures and no sample. A matrix over unordered pairs would miss a direction blocked while its reverse works,
    as Sofia b05 to b03 was."""
    net = fake_net(["b1", "b2", "b3"], probe={"b3": ("closed", 0.0)})
    pairs = list(itertools.combinations(sorted(net.nodes), 2))

    listeners, visits = network.matrix(net.nodes, pairs, connects=5, warmup=1, pause_s=0.005, logs=tmp_path / "logs")
    measured = {(v.src, v.dst): (len(v.samples_ms), len(v.failures)) for v in visits}
    rounds = {frozenset((v.src, v.dst)): v.round for v in visits}

    assert listeners == {"b1": None, "b2": None, "b3": None}
    assert measured == {
        ("b1", "b2"): (5, 0),
        ("b2", "b1"): (5, 0),
        ("b1", "b3"): (0, 5),
        ("b3", "b1"): (5, 0),
        ("b2", "b3"): (0, 5),
        ("b3", "b2"): (5, 0),
    }
    assert sorted(rounds.values()) == [1, 2, 3]
    assert len(visits) == 6


@pytest.mark.model
@pytest.mark.assertion("PLACE-10")
def test_burst_measures_a_throttled_edge_under_300_mbit_s_and_a_direct_one_over_it(fake_net, tmp_path):
    """b1 to b2 runs into a link throttled to 250 Mbit/s and b2 to b1 into a direct one: both windows complete at
    the verify frame's 197,225 bytes, every frame sent logged and at least 20 after the warm-up; b1 to b2 measures
    under 300 Mbit/s (its throttle holds a frame's read to at least 6.3 ms) and b2 to b1 over it. A burst at another
    frame size, or a rate taken from the sender's view, would measure the throttled edge over 300 Mbit/s."""
    net = fake_net(["b1", "b2"], burst={"b2": ("throttle", 250.0)})

    edges = network.bursts(
        net.nodes, [("b1", "b2"), ("b2", "b1")], frame_bytes=FRAME, period_s=0.006, frames=50, logs=tmp_path / "logs"
    )
    by = {(e.src, e.dst): e for e in edges}

    assert [by[pair].problem for pair in (("b1", "b2"), ("b2", "b1"))] == [None, None]
    assert all(e.logged == e.sent and e.frames is not None and e.frames >= network.MIN_BURST_FRAMES for e in edges)
    throttled, direct = by["b1", "b2"].mbit_s_p50, by["b2", "b1"].mbit_s_p50
    assert throttled is not None
    assert direct is not None
    assert throttled < 300.0 < direct


@pytest.mark.model
@pytest.mark.assertion("PLACE-10")
def test_burst_into_a_refusing_port_leaves_the_edge_unreachable_and_ends_its_receiver(fake_net, tmp_path):
    """b2's burst port refuses: b1's sender never connects within its dial, so the edge's row holds the sender's
    error, which bars it, no frame is counted, and the receiver b2 started is ended by a local END within the call,
    instead of holding its port for the next batch until its lifetime of a minute ends. A sender that crashed instead
    would read as a link that failed mid-burst."""
    net = fake_net(["b1", "b2"], burst={"b2": ("closed", 0.0)})
    started = time.monotonic()

    (edge,) = network.bursts(
        net.nodes, [("b1", "b2")], frame_bytes=FRAME, period_s=0.01, frames=24, logs=tmp_path / "logs", dial_s=0.3
    )

    assert time.monotonic() - started < 10.0
    assert (edge.connected, edge.sent, edge.sender_error, edge.logged) == (False, 0, "ECONNREFUSED", 0)
    assert edge.problem == "the sender never connected: ECONNREFUSED"


@pytest.mark.model
@pytest.mark.assertion("PLACE-11")
def test_lap_crosses_every_hops_delay_on_the_heads_clock(fake_net, tmp_path):
    """The links into b1, b2 and b3 are delayed 4, 6 and 2 ms, so the lap b1, b2, b3 crosses 6 + 2 + 4 = 12 ms of
    delay: its median after the warm-up is at least 12 ms, the head timed more laps than its warm-up, and each relay
    forwarded every lap's frame. A lap that skipped a hop, or timed a frame before it came back round, would come in
    under 12 ms. How far over 12 ms the median sits depends on this machine's load, so the judgement's ceiling is
    PLACE-4's."""
    net = fake_net(["b1", "b2", "b3"], burst={"b1": ("delay", 0.004), "b2": ("delay", 0.006), "b3": ("delay", 0.002)})

    lapped, relays = network.lap(
        net.nodes,
        ["b1", "b2", "b3"],
        frame_bytes=FRAME,
        plan_bytes=PLAN,
        period_s=0.03,
        seconds=0.4,
        logs=tmp_path / "logs",
    )

    assert isinstance(lapped, Lapped)
    assert lapped.laps > LAP_WARMUP
    assert [getattr(relays[name], "forwarded", None) for name in ("b2", "b3")] == [lapped.laps] * 2
    assert statistics.median(lapped.lap_ms[LAP_WARMUP:]) >= 12.0


@pytest.mark.model
@pytest.mark.assertion("PLACE-12")
@pytest.mark.parametrize(
    ("front", "failed"), [("closed", 5), ("stale", 0)], ids=["its-port-refusing", "its-port-answered-elsewhere"]
)
def test_gate_fails_the_hop_into_a_box_whose_port_refuses(fake_net, tmp_path, front, failed):
    """Ring b1, b2, b3 with b3's probe port refusing, or answered by another process, as a stale public port mapping
    answers, while its ssh port answers: the gate probes b1 to b2, b2 to b3 and the closing b3 to b1 from their own
    sources; the two hops into listening ports pass against a 5 ms qualified median, and b2 to b3 fails, with every
    connect failed, or with every connect made and none heard by b3's listener. A gate that skipped the closing hop,
    or probed from this machine, would pass a ring whose head cannot hear its tail; one that probed the ssh port,
    which a cloud box opens to the operator alone, would pass b2 to b3 here and fail every hop into a cloud box; and
    one that never read the listener's own count would pass a hop whose frames go to another process."""
    net = fake_net(["b1", "b2", "b3"], probe={"b3": (front, 0)})
    qualified = {("b1", "b2"): 5.0, ("b2", "b3"): 5.0, ("b3", "b1"): 5.0}

    hops = network.gate(
        net.nodes, ["b1", "b2", "b3"], qualified, connects=5, logs=tmp_path / "logs", pause_s=0.01, left_s=lambda: 60.0
    )

    assert [(h.src, h.dst, h.healthy, h.failed) for h in hops] == [
        ("b1", "b2", True, 0),
        ("b2", "b3", False, failed),
        ("b3", "b1", True, 0),
    ]


@pytest.mark.model
@pytest.mark.assertion("PLACE-12")
def test_gate_refuses_a_hop_whose_probe_exited_after_part_of_a_message(fake_net, tmp_path):
    """b1's connects exit 124 after printing one sample and nothing else, the reply a review gave a gate asking
    50 connects against a 5 ms qualified median: the hop b1 to b2 is unhealthy and names the refusal, while the two
    hops whose probes measured pass. Read with defaults, that reply counted no failure and passed the hop as healthy on
    a sample of one."""
    net = fake_net(["b1", "b2", "b3"])
    shutil.copy(net.homes["b1"] / network.TOOL, net.homes["b1"] / "real-probe.py")
    (net.homes["b1"] / network.TOOL).write_text(CONNECTS_CUT_SHORT)
    qualified = {("b1", "b2"): 5.0, ("b2", "b3"): 5.0, ("b3", "b1"): 5.0}

    hops = network.gate(
        net.nodes,
        ["b1", "b2", "b3"],
        qualified,
        connects=50,
        logs=tmp_path / "logs",
        pause_s=0.001,
        left_s=lambda: 60.0,
    )

    assert [(h.src, h.dst, h.healthy) for h in hops] == [("b1", "b2", False), ("b2", "b3", True), ("b3", "b1", True)]
    assert hops[0].refused == "the command exited 124"


@pytest.mark.model
@pytest.mark.assertion("PLACE-12")
def test_the_gate_probes_the_hops_into_ready_listeners_behind_a_silent_one(fake_net, tmp_path):
    """Ring b1, b2, b3 with b1's listener silent for a second, past the gate's ready wait, here 0.6 s, as a slow box's
    is, and b2's and b3's up within it: the hops into b2 and b3 are probed and pass, and only the hop into b1 is
    unhealthy, its listener never up. A gate that waited for each listener in turn against one shared wait would read
    b2's and b3's ready lines with no time left and fail every hop behind the silent one unprobed."""
    net = fake_net(["b1", "b2", "b3"])
    (net.homes["b1"] / "stall").write_text("listen 1.0")
    qualified = {("b1", "b2"): 5.0, ("b2", "b3"): 5.0, ("b3", "b1"): 5.0}
    ends = time.monotonic() + 10.0

    hops = network.gate(
        net.nodes,
        ["b1", "b2", "b3"],
        qualified,
        connects=5,
        logs=tmp_path / "logs",
        pause_s=0.01,
        left_s=lambda: ends - time.monotonic(),
        ready_s=0.6,
    )

    assert [(h.src, h.dst, h.healthy) for h in hops] == [("b1", "b2", True), ("b2", "b3", True), ("b3", "b1", False)]


@pytest.fixture
def held_port(fake_net: Callable[..., Any]) -> Iterator[tuple[Any, subprocess.Popen[str]]]:
    """Boxes b1, b2 and b3, and another gate's listener already holding b1's probe port, as when two gates on one ring
    overlap; it is ended after the test."""
    net = fake_net(["b1", "b2", "b3"])
    tool, port = net.homes["b1"] / network.TOOL, net.nodes["b1"].probe_port
    command = [sys.executable, str(tool), "listen", "--port", str(port), "--seconds", "60", "--token", "00" * 16]
    with subprocess.Popen(command, stdout=subprocess.PIPE, text=True) as listener:
        assert listener.stdout is not None
        listener.stdout.readline()
        yield net, listener
        listener.kill()


@pytest.mark.model
@pytest.mark.assertion("PLACE-12")
def test_a_gate_whose_listener_cannot_bind_leaves_the_listener_holding_its_port(held_port, tmp_path):
    """Another gate's listener holds b1's probe port, as when two gates on one ring overlap: this gate's listener on b1
    cannot bind, so the hop into b1 is unhealthy, and the other gate's listener still runs once this gate has ended. A
    gate that sent END to every box's probe port at its end would stop the other gate's listener, failing every hop it
    was measuring."""
    net, other = held_port
    qualified = {("b1", "b2"): 5.0, ("b2", "b3"): 5.0, ("b3", "b1"): 5.0}

    hops = network.gate(
        net.nodes, ["b1", "b2", "b3"], qualified, connects=5, logs=tmp_path / "logs", pause_s=0.01, left_s=lambda: 60.0
    )

    with pytest.raises(subprocess.TimeoutExpired, match="timed out"):
        other.wait(timeout=0.3)
    assert [(h.dst, h.healthy) for h in hops] == [("b2", True), ("b3", True), ("b1", False)]


@pytest.fixture
def replaced(fake_net: Callable[..., Any]) -> Iterator[tuple[Any, Path]]:
    """Boxes b1, b2 and b3, b1's probe tool LISTENER_REPLACED: the boxes and b1's home, where the other gate's
    listener writes its lines; that listener is ended after the test."""
    net = fake_net(["b1", "b2", "b3"])
    home = net.homes["b1"]
    shutil.copy(home / network.TOOL, home / "real-probe.py")
    (home / network.TOOL).write_text(LISTENER_REPLACED)
    yield net, home
    with contextlib.suppress(FileNotFoundError, ProcessLookupError):
        os.kill(int((home / "other.pid").read_text()), signal.SIGKILL)


@pytest.mark.model
@pytest.mark.assertion("PLACE-12")
def test_the_gates_end_leaves_running_a_listener_that_took_its_own_listeners_port(replaced, tmp_path):
    """b1's listener stops at its ready line and another gate's listener takes its port before that line shows, while
    b1's call stays open until the gate's END has run there, as an ssh session still returning: once the gate has
    ended, the other gate's listener still runs, its one line its ready line, and the hop into b1 is unhealthy, b1's
    own listener having heard none of the connects b3 made. A gate whose END stopped whatever listened on the port
    would end the other gate's listener, failing every hop it was measuring; one that never read its own listener's
    count would pass b3 to b1 on another process's answers."""
    net, home = replaced
    qualified = {("b1", "b2"): 5.0, ("b2", "b3"): 5.0, ("b3", "b1"): 5.0}

    hops = network.gate(
        net.nodes, ["b1", "b2", "b3"], qualified, connects=5, logs=tmp_path / "logs", pause_s=0.01, left_s=lambda: 60.0
    )
    time.sleep(0.2)
    lines = (home / "other.out").read_text().splitlines()

    assert ([(h.dst, h.healthy) for h in hops], len(lines)) == ([("b2", True), ("b3", True), ("b1", False)], 1)


@pytest.mark.model
@pytest.mark.assertion("RINGRUN-1")
@pytest.mark.parametrize(
    ("left", "stall"),
    [(0.0, ""), (0.5, "listen 10")],
    ids=["once-the-deadline-has-passed", "with-every-listener-silent-past-it"],
)
def test_the_gate_runs_nothing_on_a_box_past_the_deadline_and_ends_by_it(fake_net, tmp_path, left, stall):
    """The gate of ring b1, b2, b3 runs with no time left before the rental's deadline, or half a second left while
    every box's listener stays silent for ten: every hop is unhealthy, the gate ends within a second of the deadline
    and no box ran a command of it, the stand-ins' log of sessions empty. A gate whose listeners ran their lifetime
    past the deadline, that waited for each silent listener in turn, or that gave each END a minute of its own, would
    hold the ring's boxes billing past the deadline before the teardown began."""
    net = fake_net(["b1", "b2", "b3"])
    for home in net.homes.values():
        (home / "stall").write_text(stall)
    qualified = {("b1", "b2"): 5.0, ("b2", "b3"): 5.0, ("b3", "b1"): 5.0}
    ends = time.monotonic() + left

    hops = network.gate(
        net.nodes,
        ["b1", "b2", "b3"],
        qualified,
        connects=5,
        logs=tmp_path / "logs",
        pause_s=0.01,
        left_s=lambda: ends - time.monotonic(),
    )
    late = time.monotonic() - ends
    ran = (net.homes["b1"].parent / "forwarded.log").exists()

    assert ([hop.healthy for hop in hops], late < 1.0, ran) == ([False, False, False], True, False)
