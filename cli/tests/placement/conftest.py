"""The fake network ring placement's tests run on. A candidate box is a home folder on this machine, reached through
the stand-in ssh and scp (`stand_in.py`'s SHELL), with a real listener on its ssh port, and its half of placement runs
there as real local processes. In front of each of a box's mapped ports sits either nothing (the box's own port, as
vast maps a port above 70000), a proxy that delays or throttles what flows into the box, or a closed port, which
refuses as a blocked direction does. A TCP handshake on this machine can't be delayed without root, so connect round
trips are loopback's, and injected delay and rate show in the bursts and the laps.
"""

import contextlib
import fcntl
import http.server
import json
import os
import queue
import runpy
import shutil
import socket
import socketserver
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, ClassVar, Final, cast, override

import pytest
from msgspec import structs

from pluralis.cli import aws_groups, gcp_rules
from pluralis.cli.box import Box
from pluralis.cli.placement import fleet, records
from pluralis.cli.placement import probe as box_tool
from pluralis.cli.placement.choice import GATE_FACTOR
from pluralis.cli.placement.network import TOOL, Node
from pluralis.cli.placement.origin import Origin
from pluralis.cli.placement.records import (
    CHECK,
    CHOICE,
    SEED,
    Check,
    Choice,
    HostCheck,
    Probe,
    ProbedRoute,
    RouteHop,
    Traced,
    TracedHop,
    Visit,
)
from pluralis.cli.placement.seed_records import Candidate, Seed
from pluralis.cli.placement.trace import both_ways
from pluralis.cli.provision import keypair
from pluralis.cli.ring_cut import DEEPSEEK_V4_TINY
from pluralis.contracts.transports import RING_TRANSPORT, TRANSPORTS
from pluralis.testing.clock import FakeClock
from pluralis.testing.listening import close_listening

LOCAL = "127.0.0.1"
# why: the instant each fake box's guard says it destroys itself at, its grace after the deadline the tests' seeds fix
# (4_070_908_800 in UTC epoch seconds)
GUARDED_UNTIL: Final = fleet.guard_deadline(4_070_908_800)
# why: the address the trace stand-in sees once the operator's machine has moved to another network
MOVED: Final = "192.0.2.77"
# why: the address this machine leaves from when a test sets it, which the trace stand-in sees (`trace_url`) and the
# stand-in ssh reaches a cloud box's firewall from (`stand_in.py`'s SHELL); 127.0.0.1 unless set
OPERATOR_VARIABLE: Final = "STAND_IN_OPERATOR"
# units: bytes a throttled proxy releases at a time, small enough that a frame's delivery time shows the rate
THROTTLE_CHUNK = 8192
# why: what another service a stale mapping reaches says first, an HTTP server's refusal, sixteen bytes as a TCP
# probe's nonce is, so the probe reads it whole and closes with nothing left unread
OTHER_ANSWER: Final = b"HTTP/1.1 400 Bad"
# units: seconds another service waits on its peer's bytes and close before it drops the connection
LISTENER_WAIT_S: Final = 5.0
# units: seconds between a stand-in server's looks for its stop; `shutdown()` waits up to one, and socketserver's
# default of 0.5 s alone would put every test that starts one past a unit test's 0.1 s budget
POLL_S: Final = 0.01
# why: the ring's body as an AWS box in us-east-1 and its tail as a GCP box in us-east4-c, each named by its port id,
# beside its head on vast (`FakeNet.on_clouds`), and the stand-in AWS CLI those boxes are read and ended through
CLOUD_BOXES: Final = {"b2": "aws:us-east-1:i-0000000000000000b", "b3": "gcp:us-east4-c:4000000000000000003"}
GCP_ZONE: Final = "https://www.googleapis.com/compute/v1/projects/example-project/zones/us-east4-c"
GCP_NETWORK: Final = "https://www.googleapis.com/compute/v1/projects/example-project/global/networks/example-ring"
# why: the run's security group the AWS body joins and the network tag the GCP tail carries, the run's whole label
RUN_GROUP: Final = "sg-0000000000000000a"
RUN_LABEL: Final = "erfan-place-0a1b2c3d"
AWS_STAND_IN: Final = Path(__file__).resolve().parents[3] / "tools" / "testing" / "tests" / "aws_stand_in.py"


@pytest.fixture
def aws_account(kept_program: Callable[[str, str], Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The stand-in AWS account's folder, its CLI `aws`, a link to the kept program, beside a state that holds no box
    yet."""
    home = tmp_path / "aws-home"
    home.mkdir()
    (home / "state.json").write_text(json.dumps({"instances": {}, "schedules": {}, "groups": {}}), encoding="utf-8")
    # why: the stand-in imports only the standard library, so it starts without site's imports (-S)
    program = kept_program("aws", f"#!{sys.executable} -S\n" + AWS_STAND_IN.read_text(encoding="utf-8"))
    (home / "aws").symlink_to(program)
    monkeypatch.setenv("STAND_IN_AWS", str(home))
    return home


@pytest.fixture(scope="session")
def programs(kept_program: Callable[[str, str], Path], tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A folder with `vastai` and the tunnel's `forward` in `bin/`, links to the kept stand-in program, beside `ssh`
    and `scp`, links to the kept shell program (`stand_in.py`'s SHELL), and the box's `nvidia-smi`, `traceroute`,
    `ping`, `iperf3`, `busctl`, `systemctl`, `python3`, on a host without one `setsid`, and on a host whose date isn't
    GNU's `date`, in `box-tools/` beside it, and a measured box's `python3` (PYTHON3, `measured_boxes`) in
    `measured/`."""
    folder = tmp_path_factory.mktemp("stand-in")
    stand_in = Path(__file__).with_name("stand_in.py")
    # why: the stand-in imports only the standard library, so it starts without site's imports (-S), about 20 ms less
    # a call, which a whole run of tens of calls spends inside its 2 s budget
    program = kept_program("stand_in", f"#!{sys.executable} -S\n" + stand_in.read_text(encoding="utf-8"))
    texts = runpy.run_path(str(stand_in))
    shell = kept_program("stand_in.sh", texts["SHELL"])
    python3 = kept_program("python3", texts["PYTHON3"].replace("@PYTHON@", sys.executable))
    (folder / "bin").mkdir()
    (folder / "box-tools").mkdir()
    (folder / "bin" / "vastai").symlink_to(program)
    for name in ("ssh", "scp"):
        (folder / "bin" / name).symlink_to(shell)
    (folder / "bin" / "forward").symlink_to(program)
    (folder / "box-tools" / "nvidia-smi").symlink_to(program)
    (folder / "box-tools" / "traceroute").symlink_to(program)
    (folder / "box-tools" / "ping").symlink_to(program)
    (folder / "box-tools" / "iperf3").symlink_to(program)
    (folder / "box-tools" / "busctl").symlink_to(program)
    (folder / "box-tools" / "systemctl").symlink_to(program)
    (folder / "box-tools" / "python3").symlink_to(sys.executable)
    (folder / "measured").mkdir()
    (folder / "measured" / "python3").symlink_to(python3)
    if shutil.which("setsid") is None:
        (folder / "box-tools" / "setsid").symlink_to(program)
    if subprocess.run(["date", "-u", "-d", "@0", "+%s"], capture_output=True, check=False).returncode != 0:
        (folder / "box-tools" / "date").symlink_to(program)
    return folder


class Listener:
    """A real listener that accepts and closes, as a box's sshd does for a connect probe; given an `answer`, it reads
    the peer's first bytes, sends the answer and closes once the peer has, as another service answers in its own
    words."""

    def __init__(self, answer: bytes = b"") -> None:
        self.server = socket.create_server((LOCAL, 0), backlog=64)
        self.port, self.answer = self.server.getsockname()[1], answer
        self._accepting = threading.Thread(target=self._serve, daemon=True)
        self._accepting.start()

    def _serve(self) -> None:
        while True:
            try:
                conn, _ = self.server.accept()
            except OSError:
                return
            with conn, contextlib.suppress(OSError):
                if self.answer:
                    conn.settimeout(LISTENER_WAIT_S)
                    conn.recv(64)
                    conn.sendall(self.answer)
                    conn.recv(64)

    def close(self) -> None:
        close_listening(self.server, self._accepting)


class Trace:
    """A local stand-in for Cloudflare's trace at `url`, which sees every caller leave from the address `address` gives
    at the request, in country XX."""

    def __init__(self, address: Callable[[], str]) -> None:
        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                body = f"fl=1\nip={address()}\nloc=XX\ncolo=TST\nwarp=off\n".encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            @override
            def log_message(self, format: str, *args: object) -> None:
                return

        self.server = http.server.ThreadingHTTPServer((LOCAL, 0), Handler)
        self.url = f"http://{LOCAL}:{self.server.server_address[1]}/cdn-cgi/trace"
        threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": POLL_S}, daemon=True).start()

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


class Proxy:
    """A port that forwards to a box's own port, the bytes into the box held `delay_s` and released at `mbit_s`, and
    the connection closed, as a peer or a path closes it mid-burst, once `cut_bytes` of them went in."""

    def __init__(
        self, target: int, *, delay_s: float = 0.0, mbit_s: float | None = None, cut_bytes: int = sys.maxsize
    ) -> None:
        self.target, self.delay_s, self.mbit_s, self.cut_bytes = target, delay_s, mbit_s, cut_bytes
        self.server = socket.create_server((LOCAL, 0), backlog=64)
        self.port = self.server.getsockname()[1]
        self._accepting = threading.Thread(target=self._serve, daemon=True)
        self._accepting.start()

    def _serve(self) -> None:
        while True:
            try:
                client, _ = self.server.accept()
            except OSError:
                return
            try:
                upstream = socket.create_connection((LOCAL, self.target))
            except OSError:
                client.close()
                continue
            for sock in (client, upstream):
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            held: queue.Queue[tuple[float, bytes]] = queue.Queue()
            threading.Thread(target=self._read, args=(client, held), daemon=True).start()
            threading.Thread(target=self._release, args=(held, upstream), daemon=True).start()
            threading.Thread(target=self._copy, args=(upstream, client), daemon=True).start()

    def _read(self, source: socket.socket, held: queue.Queue[tuple[float, bytes]]) -> None:
        size = THROTTLE_CHUNK if self.mbit_s else 1 << 16
        left = self.cut_bytes
        with contextlib.suppress(OSError):
            while left and (chunk := source.recv(min(size, left))):
                held.put((time.monotonic() + self.delay_s, chunk))
                left -= len(chunk)
        held.put((time.monotonic() + self.delay_s, b""))

    def _release(self, held: queue.Queue[tuple[float, bytes]], sink: socket.socket) -> None:
        free_at = 0.0
        with contextlib.suppress(OSError):
            while True:
                due, chunk = held.get()
                time.sleep(max(0.0, max(due, free_at) - time.monotonic()))
                if not chunk:
                    sink.shutdown(socket.SHUT_WR)
                    return
                sink.sendall(chunk)
                if self.mbit_s:
                    free_at = time.monotonic() + len(chunk) * 8 / (self.mbit_s * 1e6)

    @staticmethod
    def _copy(source: socket.socket, sink: socket.socket) -> None:
        """What the box sends back, until the box closes, then both sockets of the connection closed."""
        with contextlib.suppress(OSError):
            while chunk := source.recv(1 << 16):
                sink.sendall(chunk)
        source.close()
        sink.close()

    def close(self) -> None:
        close_listening(self.server, self._accepting)


# why: the ring a placement of the fake boxes chooses, in that order, beside any spare the test makes
RING = ("b1", "b2", "b3")
# why: another owner's box on the shared account, which no release of a placement may touch
OTHER: Final = {"id": 5555, "label": "teammate-train-0001", "actual_status": "running"}
# why: the placement's trace record (`FakeNet.placed`), named for an instant before any trace a test runs, so the
# step's own record is the newest; and a Cogent router (AS174) a recorded route showed, the public address outside
# every box's network that each of its routes shows before its destination
TRACE: Final = f"{records.TRACES}/20260101T000000000000Z.json"
OUTSIDE: Final = (
    "154.54.45.177",
    Origin(asn=174, prefix="154.54.0.0/16", country="US", registry="arin", name="COGENT"),
)


def proven_hops(address: Mapping[str, str]) -> list[TracedHop]:
    """Each hop of the ring of `address`'s boxes in its order, the closing one too, traced both ways to each box's
    address as the trace step records it, each proven: each box in a documentation AS of its own, each route the
    Cogent router alone before the destination, and each trace's source the loopback address every fake box binds."""
    ring = list(address)
    own = {
        name: Origin(asn=64500 + index, prefix=f"{address[name]}/32", country="XX", registry="other", name=name)
        for index, name in enumerate(ring, start=1)
    }
    router, transit = OUTSIDE
    return [
        TracedHop(
            src=src,
            dst=dst,
            target=address[dst],
            source=LOCAL,
            refused=None,
            routes=[
                ProbedRoute(
                    probe="udp",
                    route=[RouteHop(ttl=1, addresses=[router], rtt_ms=[1.0])],
                    printed=[],
                    refused=None,
                    as_path=[transit.asn, own[dst].asn],
                )
            ],
            origins={router: transit, address[dst]: own[dst]},
            shown_by=["udp"],
            proven=True,
        )
        for src, dst in both_ways(ring)
    ]


# units: ms, each hop's qualified median, at which the gate's bound, GATE_FACTOR times it, reaches the probe's own
# connect timeout, so a fake box's hop passes its gate on any connect that completes. A loopback connect carries no
# network time for the gate to judge. On macOS the probe sleeps until the kernel wakes it, so the time it reports is
# how soon a loaded machine runs it again, which can pass any bound set near a real hop's
QUALIFIED_MS: Final = box_tool.CONNECT_TIMEOUT_S * 1e3 / GATE_FACTOR


@dataclass
class FakeNet:
    """The fake boxes: each candidate's record as seed writes it, and each one's node as the network steps use it,
    and the placement of them a launcher reads (`placed`); `other` is another owner's box listed beside them."""

    run_dir: Path
    candidates: dict[str, Candidate]
    nodes: dict[str, Node]
    homes: dict[str, Path]
    closers: list[Listener | Proxy | Trace]
    other: ClassVar[dict[str, object]] = OTHER

    @staticmethod
    def listed(vast: Path) -> list[int]:
        """The ids the stand-in provider at `vast` lists."""
        return sorted(row["id"] for row in json.loads((vast / "instances.json").read_text()))

    def link(self, name: str, transport: str = RING_TRANSPORT) -> tuple[int, int]:
        """Box `name`'s port for a ring link on `transport` and the host port mapped to it, as `placed` records them:
        over TCP its highest TCP port, which a TLS ring's host check takes, and over UDP its one UDP port."""
        candidate = self.candidates[name]
        mapped = candidate.tcp_ports if TRANSPORTS[transport].wire == "tcp" else candidate.udp_ports
        port = max(mapped, key=int)
        return int(port), mapped[port]

    def traced(self, ring: Sequence[str]) -> Path:
        """A trace record proving every hop of `ring` to each box's seed address (`proven_hops`), made from the seed,
        the check and the choice now in the placement's folder as the trace step makes it, written under TRACE; its
        path."""
        made = {name: records.digest((self.run_dir / name).read_bytes()) for name in (SEED, CHECK, CHOICE)}
        hops = proven_hops({name: self.nodes[name].ip for name in ring})
        traced = Traced(inputs=made, problems=[], utc=datetime.now(UTC).isoformat(), hops=hops)
        return records.write(self.run_dir, TRACE, traced)

    def on_clouds(self, aws: Path, gcp: Path) -> dict[str, Any]:
        """The body, b2, and the tail, b3, made the AWS and GCP boxes of CLOUD_BOXES, each running in its stand-in's
        state (the folders `aws` and `gcp`) under the run's owner, run and label, and still reached at its fake box's
        ssh through the run's security group or firewall rules, which admit the boxes' address and this machine's
        there, 127.0.0.1, as the seed leaves them; the seed's fields naming both places, both CLIs and a trace of this
        machine's address (`Trace`), which `placed` takes."""
        states = {cloud: json.loads((home / "state.json").read_text()) for cloud, home in (("aws", aws), ("gcp", gcp))}
        for name, box_id in CLOUD_BOXES.items():
            label, home = self.candidates[name].label, str(self.homes[name])
            self.candidates[name] = structs.replace(self.candidates[name], instance_id=box_id)
            cloud, _, instance = box_id.split(":")
            if cloud == "aws":
                tags = {"Owner": "erfan", "Name": label, "Run": "0a1b2c3d"}
                box = {"state": "running", "tags": tags, "token": label, "groups": [RUN_GROUP], "home": home}
                states[cloud]["instances"][instance] = box
            else:
                marks = {"createdby": "erfan", "run": "0a1b2c3d"}
                vm = {"id": instance, "name": label, "zone": GCP_ZONE, "status": "RUNNING", "labels": marks}
                states[cloud]["vms"][instance] = vm | {"tags": {"items": [RUN_LABEL]}, "home": home}
            (self.homes[name] / "firewall").write_text(f"{LOCAL}/32\n")
        tags = {"Owner": "erfan", "CreatedBy": "erfan", "Name": RUN_LABEL, "Run": "0a1b2c3d"}
        rules = [list(rule) for rule in aws_groups.wanted([LOCAL], LOCAL)]
        states["aws"]["groups"] = {RUN_GROUP: {"name": RUN_LABEL, "tags": tags, "rules": rules}}
        rule = {"network": GCP_NETWORK, "direction": "INGRESS", "description": gcp_rules.mark("erfan", "0a1b2c3d")}
        states["gcp"]["rules"] = {
            f"{RUN_LABEL}-{kind}": rule
            | {
                "name": f"{RUN_LABEL}-{kind}",
                "allowed": ports,
                "sourceRanges": [f"{LOCAL}/32"],
                "targetTags": [RUN_LABEL],
            }
            for kind, ports in gcp_rules.PORTS.items()
        }
        for cloud, home in (("aws", aws), ("gcp", gcp)):
            (home / "state.json").write_text(json.dumps(states[cloud]), encoding="utf-8")
        places = {"aws:us-east-1": 1, "gcp:us-east4-c": 1}
        trace = Trace(operator_address)
        self.closers.append(trace)
        return {"clouds": places, "aws": str(aws / "aws"), "gcloud": str(gcp / "gcloud"), "trace_url": trace.url}

    def placed(  # noqa: PLR0913  # why: each of a placement's knobs a test sets, its two seats among them
        self,
        vast: Path,
        *,
        seconds: float = 3600.0,
        model_id: str = DEEPSEEK_V4_TINY.model_id,
        ring: Sequence[str] = RING,
        trace_url: str = "t",
        body: str | None = None,
        head: str | None = None,
        clouds: Mapping[str, Any] | None = None,
        transport: str = RING_TRANSPORT,
        rtt_ms: float = QUALIFIED_MS,
        lost: Sequence[str] = (),
        spare: bool = True,
    ) -> Path:
        """A placement of the fake boxes `ring`, b1, b2 and b3 unless named, chosen in that order with `body`, when
        given, as its fixed body seat and `head`, when given, as its fixed head, its deadline `seconds` away and its
        links on `transport`, the seed command's default unless named: each box's key, the seed, which lists the
        `lost` boxes as never answering and names a spare unless `spare` is False, the check of `trace_url` with each
        box's port for a link over TCP (`link`) and
        the origin of its own AS the trace's routes give it (`proven_hops`), the probe, each pair's round trip
        `rtt_ms`, QUALIFIED_MS unless named, the choice and a trace proving every
        hop (`traced`) as their steps write them, the ownership log naming each box, and the stand-in vast listing its
        vast boxes beside another owner's box; `clouds`, the seed's fields `on_clouds` gives, seeds the boxes it made
        cloud boxes."""
        place_dir, now = self.run_dir, datetime.now(UTC)
        for candidate in self.candidates.values():
            keypair(place_dir / "boxes" / candidate.name, candidate.label)
        seed = Seed(
            run="0a1b2c3d",
            owner="erfan",
            model_id=model_id,
            drafts=3,
            stages=len(ring),
            verify_bytes=1,
            plan_bytes=1,
            gpu_names=["RTX 3060"],
            location="Testland, XX",
            max_usd=1.0,
            hours=1.0,
            estimate_usd=0.3,
            created_utc=now.isoformat(),
            deadline_utc=(now + timedelta(seconds=seconds)).isoformat(),
            vastai="vastai",
            refused={},
            candidates=[
                structs.replace(c, state=fleet.LOST) if c.name in lost else c for c in self.candidates.values()
            ],
            transport=transport,
            spare=spare,
            **(clouds or {}),
        )
        over_tcp = TRANSPORTS[transport].wire == "tcp"
        hosts = [
            HostCheck(
                name=name,
                instance_id=self.candidates[name].instance_id,
                public_ip=node.ip,
                ssh=True,
                egress_ip=node.ip,
                egress_loc="XX",
                colo="TST",
                warp="off",
                proxy_vars=[],
                tunnels=[],
                gpu="card",
                nproc=4,
                loadavg=[0.1, 0.1, 0.1],
                probe_port=node.probe_port,
                burst_port=node.burst_port,
                problems=[],
                ring_port=self.link(name, transport)[0] if over_tcp else None,
                origin=Origin(asn=64500 + index, prefix=f"{node.ip}/32", country="XX", registry="other", name=name),
            )
            for index, (name, node) in enumerate(self.nodes.items(), start=1)
        ]
        visits = [
            Visit(
                src=src,
                dst=dst,
                round=0,
                refused=None,
                samples_ms=[rtt_ms],
                failures=[],
                warmup_ms=[],
                requested=1,
                loadavg=[0.1, 0.1, 0.1],
            )
            for src in ring
            for dst in ring
            if src != dst
        ]
        choice = Choice(
            inputs={},
            problems=[],
            order=list(ring),
            lap_ms=1.0,
            hops_ms=[0.3] * len(ring),
            reverse_lap_ms=None,
            spare=None,
            spare_laps_ms=[],
            excluded={},
            sites={},
            frame_bytes=1,
            edges=[],
            body=body,
            head=head,
        )
        records.write(place_dir, records.SEED, seed)
        records.write(place_dir, records.CHECK, Check(inputs={}, problems=[], trace_url=trace_url, hosts=hosts))
        records.write(
            place_dir,
            records.PROBE,
            Probe(inputs={}, problems=[], connects=1, pause_s=0.2, listeners={}, visits=visits),
        )
        records.write(place_dir, records.CHOICE, choice)
        self.traced(ring)
        labels = {c.instance_id or 0: c.label for c in self.candidates.values()}
        fleet.Holdings(place_dir, "erfan-place-0a1b2c3d").saw(labels, "created")
        rows = [
            {"id": instance, "label": label, "actual_status": "running"}
            for instance, label in labels.items()
            if isinstance(instance, int)
        ]
        (vast / "instances.json").write_text(json.dumps([OTHER, *rows]))
        return place_dir


def _front(
    link: tuple[str, float] | None, port: int, closers: list[Listener | Proxy | Trace], unused_port: Callable[[], int]
) -> int:
    """The host port in front of a box's own `port`: the port itself, a closed port from `unused_port`, which nothing
    binds, another process's listener, as a stale public port mapping answers, closing at once or ("other") in that
    service's own words, or a proxy that delays by the link's seconds, throttles to its Mbit/s or cuts at its bytes."""
    if link is None:
        return port
    if link[0] == "closed":
        return unused_port()
    if link[0] in {"stale", "other"}:
        listener = Listener(OTHER_ANSWER if link[0] == "other" else b"")
        closers.append(listener)
        return listener.port
    if link[0] == "cut":
        proxy = Proxy(port, cut_bytes=int(link[1]))
    else:
        proxy = Proxy(port, delay_s=link[1]) if link[0] == "delay" else Proxy(port, mbit_s=link[1])
    closers.append(proxy)
    return proxy.port


@pytest.fixture
def fake_net(
    programs: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, unused_port: Callable[[], int]
) -> Iterator[Callable[..., FakeNet]]:
    """A factory of fake boxes by name, the stand-ins first on PATH and their state in `tmp_path`. A box's own ports,
    which its processes bind after the test names them, and every closed port come from `unused_port`; its four TCP
    ports run upward, the probe's, the bursts', one in reserve and the highest, which a TLS ring's check takes for its
    link. In front of a box's probe, burst and highest ports, `probe`, `burst` and `ring` put, by box, ("closed", 0)
    for a refusing port, ("stale", 0) or ("other", 0) for a port another process answers on, closing at once or with
    its own bytes, ("delay", seconds), ("throttle", Mbit/s) or ("cut", bytes) for a connection closed once that many
    went in; `ssh_closed` boxes refuse on their ssh port, `gpu_fails` boxes have a card that does not answer,
    `udp_closed` boxes have their UDP port mapped to a host port nothing answers on, as a router that forwards only TCP
    leaves it, and `listed` gives a box another listed address than 127.0.0.1. Each box holds the probe tool, as the
    host check leaves it, its copy kept in `copies.log` as scp keeps one, and its deadline guard's log,
    `deadline-guard.log`, which says it armed for the box's instance, label and GUARDED_UNTIL."""
    boxes_root = tmp_path / "boxes-home"
    boxes_root.mkdir()
    vast = tmp_path / "vast"
    vast.mkdir()
    for name, value in (("instances.json", []), ("offers.json", []), ("created.json", {})):
        (vast / name).write_text(json.dumps(value))
    monkeypatch.setenv("STAND_IN_BOXES", str(boxes_root))
    monkeypatch.setenv("STAND_IN_VAST", str(vast))
    monkeypatch.setenv("PATH", os.pathsep.join((str(programs / "bin"), os.environ["PATH"])))
    monkeypatch.setenv("VAST_API_KEY", "stand-in")
    closers: list[Listener | Proxy | Trace] = []

    def make(  # noqa: PLR0913  # why: the boxes and each fault a test may put on one of them
        names: list[str],
        *,
        probe: dict[str, tuple[str, float]] | None = None,
        burst: dict[str, tuple[str, float]] | None = None,
        ring: dict[str, tuple[str, float]] | None = None,
        ssh_closed: tuple[str, ...] = (),
        gpu_fails: tuple[str, ...] = (),
        udp_closed: tuple[str, ...] = (),
        listed: dict[str, str] | None = None,
    ) -> FakeNet:
        run_dir = tmp_path / "run"
        candidates: dict[str, Candidate] = {}
        nodes: dict[str, Node] = {}
        homes: dict[str, Path] = {}
        for index, name in enumerate(names, start=1):
            address = (listed or {}).get(name, LOCAL)
            ssh = Listener() if name not in ssh_closed else None
            ssh_port = ssh.port if ssh else unused_port()
            if ssh:
                closers.append(ssh)
            home = boxes_root / str(ssh_port)
            home.mkdir()
            homes[name] = home
            shutil.copy(box_tool.__file__, home / TOOL)
            with (boxes_root / "copies.log").open("a", encoding="utf-8") as copies:
                copies.write(f"{home / TOOL}\t{box_tool.__file__}\n")
            if name in gpu_fails:
                (home / "gpu-fails").touch()
            inner = sorted(unused_port() for _ in range(4))
            outer = [
                _front((probe or {}).get(name), inner[0], closers, unused_port),
                _front((burst or {}).get(name), inner[1], closers, unused_port),
                inner[2],
                _front((ring or {}).get(name), inner[3], closers, unused_port),
            ]
            udp = unused_port()
            candidates[name] = Candidate(
                name=name,
                label=f"erfan-place-0a1b2c3d-{index}",
                offer_id=9000 + index,
                instance_id=7000 + index,
                host_id=100 + index,
                machine_id=200 + index,
                location="Testland, XX",
                listed_ip=address,
                usd_per_hour=0.1,
                usd_per_download_gb=0.001,
                usd_per_upload_gb=0.002,
                state="answering",
                public_ip=address,
                ssh_port=ssh_port,
                tcp_ports={str(port): public for port, public in zip(inner, outer, strict=True)},
                udp_ports={str(udp): unused_port() if name in udp_closed else udp},
            )
            armed = (
                f"armed: instance {7000 + index} labelled {candidates[name].label} destroys itself at {GUARDED_UNTIL}"
            )
            (home / "deadline-guard.log").write_text(f"2026-11-03T00:00:00Z {armed}\n")
            folder = run_dir / "boxes" / name
            folder.mkdir(parents=True, exist_ok=True)
            nodes[name] = Node(
                name=name,
                box=Box(host=address, port=ssh_port, run_dir=folder),
                ip=address,
                probe_port=inner[0],
                probe_public=outer[0],
                burst_port=inner[1],
                burst_public=outer[1],
            )
        return FakeNet(run_dir=run_dir, candidates=candidates, nodes=nodes, homes=homes, closers=closers)

    yield make
    for closer in closers:
        closer.close()


@pytest.fixture
def measured_boxes(monkeypatch: pytest.MonkeyPatch) -> None:
    """While coverage measures the run, it measures the Python processes the test's stand-in boxes run too, the box
    tools' copies among them (`stand_in.py`'s SHELL and PYTHON3). Only the tests of the box tools' own paths take it,
    since coverage costs a box process about 50 ms more (the probe's connects ran in 74 ms against 26 ms on this Mac),
    and placement's other tests start about 2,100 box processes."""
    monkeypatch.setenv("STAND_IN_MEASURED", "1")


class AheadClock(FakeClock):
    """The test kit's fake clock, run ahead at once by every wait the seed's hunt asks of it, so a hunt of minutes
    keeps its schedule of looks and ends in milliseconds."""

    def sleep(self, seconds: float) -> None:
        self.advance(ns=max(0, round(seconds * 1e9)))


@pytest.fixture
def own_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The home folder and the data folder under the test's own folder, so a command that reads its settings file or
    its run folders reads the test's and never the caller's own; the home folder."""
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    return home


@pytest.fixture
def hunt_clock() -> AheadClock:
    """An AheadClock started at the system's clocks, so a deadline it fixes is the system's plus the hunt's own time,
    and a box's waits, which read the system's monotonic clock, still end at it."""
    return AheadClock(start_wall=datetime.now(UTC), start_monotonic_ns=time.monotonic_ns())


def operator_address() -> str:
    """This machine's address as a test sets it, OPERATOR_VARIABLE's once it has moved, else 127.0.0.1, the fake
    boxes' own."""
    return os.environ.get(OPERATOR_VARIABLE, LOCAL)


@pytest.fixture
def trace_url() -> Iterator[str]:
    """A local stand-in for Cloudflare's trace (`Trace`), which sees every caller leave from this machine's address
    (`operator_address`) in country XX."""
    trace = Trace(operator_address)
    yield trace.url
    trace.close()


@pytest.fixture
def moved_trace_url() -> Iterator[str]:
    """The trace stand-in as seen once the operator's machine has moved to another network: every caller leaves from
    MOVED, a documentation address."""
    trace = Trace(lambda: MOVED)
    yield trace.url
    trace.close()


# why: the origins the stand-in whois answers, by address, as AS number and AS name: the routers of the stand-in
# traceroute's route (`stand_in.ROUTE`) in a transit's and an exchange's AS, its private gateway in none, as Team
# Cymru answers for a private address, and every other address, the stand-in boxes' own, in LOCAL_ORIGIN's
WHOIS_ROWS: Final[dict[str, tuple[int, str] | None]] = {
    "10.0.0.1": None,
    "198.51.100.1": (64501, "EXAMPLE-TRANSIT - Example Transit, XX"),
    "198.51.100.2": (64501, "EXAMPLE-TRANSIT - Example Transit, XX"),
    "203.0.113.7": (64502, "EXAMPLE-IX - Example Exchange, XX"),
}
LOCAL_ORIGIN: Final = (64500, "EXAMPLE-LOCAL - Example Local, XX")


type WhoisRows = Mapping[str, tuple[int, str] | None]


class WhoisServer(socketserver.ThreadingTCPServer):
    """A stand-in whois on localhost that answers from `rows`, by address, as AS number and AS name."""

    def __init__(self, rows: WhoisRows) -> None:
        super().__init__((LOCAL, 0), Whois)
        self.rows = rows


class Whois(socketserver.StreamRequestHandler):
    """Team Cymru's verbose bulk whois for one query: every address up to `end` answered with its row in the server's
    rows, NA for one whose row is None, LOCAL_ORIGIN's for one it lacks."""

    @override
    def handle(self) -> None:
        table = cast("WhoisServer", self.server).rows
        rows = ["Bulk mode; whois.cymru.com [2026-11-04 17:43:21 +0000]"]
        for raw in self.rfile:
            word = raw.decode().strip()
            if word == "end":
                break
            if word in {"begin", "verbose"}:
                continue
            origin = table.get(word, LOCAL_ORIGIN)
            rows.append(
                f"NA | {word} | NA |  | other |  | NA"
                if origin is None
                else f"{origin[0]} | {word} | {word}/32 | XX | other | 2026-01-01 | {origin[1]}"
            )
        self.wfile.write(("\n".join(rows) + "\n").encode())


@pytest.fixture
def whois_of() -> Iterator[Callable[[WhoisRows], str]]:
    """Start local stand-ins for Team Cymru's bulk whois (`Whois`), each answering its own rows, as host:port; all
    stop at the test's end."""
    servers: list[WhoisServer] = []

    def start(rows: WhoisRows) -> str:
        server = WhoisServer(rows)
        threading.Thread(target=server.serve_forever, kwargs={"poll_interval": POLL_S}, daemon=True).start()
        servers.append(server)
        return f"{LOCAL}:{server.server_address[1]}"

    yield start
    for server in servers:
        server.shutdown()
        server.server_close()


@pytest.fixture
def whois(whois_of: Callable[[WhoisRows], str]) -> str:
    """A local stand-in for Team Cymru's bulk whois answering WHOIS_ROWS, as host:port."""
    return whois_of(WHOIS_ROWS)


# why: macOS's flush to the disk itself, which its fsync leaves undone; None elsewhere
FULLFSYNC = getattr(fcntl, "F_FULLFSYNC", None)


class DiskOrder:
    """The order in which this process makes folders, flushes a file or a folder to the disk itself (F_FULLFSYNC on
    macOS, fsync elsewhere), renames a file or a folder, starts an ssh or scp call to a box and asks the provider to
    destroy an instance, each call going on to the real one. A folder made, a descriptor flushed and a path renamed
    into place are each noted once their call returns, named by their inode, and a call to a box or a destroy as it is
    asked, before the call starts, a destroy named by its instance; each rename's target is kept by its path in
    `renamed`, and the size of what each flush flushed by the flush's place in `events` in `sizes`."""

    def __init__(self) -> None:
        self.events: list[tuple[str, int]] = []
        self.renamed: dict[int, Path] = {}
        self.sizes: dict[int, int] = {}
        self.real = (os.mkdir, os.fsync, fcntl.fcntl, subprocess.Popen, os.replace, os.rename)

    def mkdir(self, path: Any, *rest: Any, **options: Any) -> None:
        self.real[0](path, *rest, **options)
        self.events.append(("made", os.stat(path).st_ino))

    def fsync(self, descriptor: int) -> None:
        self.real[1](descriptor)
        if sys.platform != "darwin":
            self.synced(descriptor)

    def fcntl(self, descriptor: int, command: int, *rest: Any) -> object:
        result = self.real[2](descriptor, command, *rest)
        if command == FULLFSYNC:
            self.synced(descriptor)
        return result

    def synced(self, descriptor: int) -> None:
        status = os.fstat(descriptor)
        self.sizes[len(self.events)] = status.st_size
        self.events.append(("synced", status.st_ino))

    def popen(self, argv: Any, *rest: Any, **options: Any) -> object:
        words = [str(word) for word in argv] if isinstance(argv, list | tuple) else [str(argv)]
        if "destroy" in words and "instance" in words:
            self.events.append(("destroy", int(words[words.index("instance") + 1])))
        elif Path(words[0]).name in {"ssh", "scp"}:
            self.events.append(("box", 0))
        return self.real[3](argv, *rest, **options)

    def replace(self, source: Any, target: Any) -> None:
        self.real[4](source, target)
        self.moved(target)

    def rename(self, source: Any, target: Any) -> None:
        self.real[5](source, target)
        self.moved(target)

    def moved(self, target: Any) -> None:
        self.renamed[len(self.events)] = Path(target)
        self.events.append(("renamed", os.stat(target).st_ino))

    def versions(self, path: Path) -> list[str]:
        """Each version of the file at `path` a rename put in place, in order: `whole` when its bytes were flushed
        before the rename and its folder's entry after it, before the next command reached a box, the next destroy,
        or now when none came; otherwise what a power loss there could take."""
        found: list[str] = []
        for index, target in sorted(self.renamed.items()):
            if target != path:
                continue
            inode, after = self.events[index][1], self.events[index + 1 :]
            until = next((i for i, (kind, _) in enumerate(after) if kind in {"box", "destroy"}), len(after))
            folder = ("synced", os.stat(path.parent).st_ino) in after[:until]
            found.append(
                "whole" if ("synced", inode) in self.events[:index] and folder else "its bytes or its entry unflushed"
            )
        return found

    def _first_destroy(self, instance: int) -> int | None:
        """Where in `events` this process first asked the provider to destroy `instance`, None when it never did."""
        return next((i for i, event in enumerate(self.events) if event == ("destroy", instance)), None)

    def on_disk_before_destroy(self, path: Path, instance: int) -> bool:
        """Whether the file at `path`, as it holds now, was on the disk itself when this process first asked the
        provider to destroy `instance`: flushed once it held every byte it holds now, and the folder that holds its
        entry flushed after the file's first flush, both before that destroy; False when no destroy of it came."""
        end = self._first_destroy(instance)
        if end is None:
            return False
        status = os.stat(path)
        flushes = [i for i, event in enumerate(self.events[:end]) if event == ("synced", status.st_ino)]
        whole = any(self.sizes[i] == status.st_size for i in flushes)
        return whole and ("synced", os.stat(path.parent).st_ino) in self.events[flushes[0] : end]

    def entry_on_disk_before_destroy(self, path: Path, instance: int) -> bool:
        """Whether the entry of `path` in the folder that holds it, however it got there, was on the disk itself when
        this process first asked the provider to destroy `instance`: that folder flushed after the last rename here
        that put `path` in place, or after none when none did, and before that destroy; False when no destroy of it
        came."""
        end = self._first_destroy(instance)
        if end is None:
            return False
        start = max((i for i, target in self.renamed.items() if target == path and i < end), default=0)
        return ("synced", os.stat(path.parent).st_ino) in self.events[start:end]

    def lost(self, folders: Sequence[Path]) -> list[str]:
        """The names of the folders among `folders` that this process made and whose entry a power loss at the first
        destroy, or now when none came, could take: the folder that holds it was not flushed after it was made."""
        end = next((i for i, (kind, _) in enumerate(self.events) if kind == "destroy"), len(self.events))
        lost: list[str] = []
        for folder in folders:
            made = self.events.index(("made", os.stat(folder).st_ino))
            if ("synced", os.stat(folder.parent).st_ino) not in self.events[made:end]:
                lost.append(folder.name)
        return lost


@pytest.fixture
def after_look(monkeypatch: pytest.MonkeyPatch) -> Callable[[Path, Callable[[], None]], None]:
    """Register an action to run right after this process first lists a folder, before it acts on what it saw, as
    another command that listed the same folder at the same moment and acted first does; the listing returns what it
    saw before the action. Listing is the real `Path.iterdir`'s."""
    real = Path.iterdir
    pending: dict[Path, Callable[[], None]] = {}

    def listed(self: Path) -> Iterator[Path]:
        seen = list(real(self))
        if (act := pending.pop(self, None)) is not None:
            act()
        return iter(seen)

    monkeypatch.setattr(Path, "iterdir", listed)
    return pending.__setitem__


@pytest.fixture
def disk_order(monkeypatch: pytest.MonkeyPatch) -> DiskOrder:
    """A DiskOrder of this process, its calls in place of the real ones for the test."""
    order = DiskOrder()
    for module, name, traced in (
        (os, "mkdir", order.mkdir),
        (os, "fsync", order.fsync),
        (fcntl, "fcntl", order.fcntl),
        (subprocess, "Popen", order.popen),
        (os, "replace", order.replace),
        (os, "rename", order.rename),
    ):
        monkeypatch.setattr(module, name, traced)
    return order
