"""Linux network namespaces for the probe's suite (`tools/testing/tests/netns`): an emulated internet, the routers and
boxes behind it, and the probe's roles run inside them as placement runs them on a box.

Root builds the namespaces, their links, addresses and routes, each router's nftables rules and a WireGuard device's
peer, through `sudo -n` when this process isn't root; only `ip`, and `sysctl`, `nft`, `conntrack` and `wg` under
`ip netns exec`, run that way. Every process a scenario starts runs in its namespace as this process's user and group
through setpriv, so the probe and placement's route tool run unprivileged, as on a rented box, and write their files
where the user can read them.

The shape is our network-classes spikes' driver, which proved the namespaces, nftables and setpriv on GitHub's runner.
One namespace is the internet: its bridge holds each machine on it, and it routes between them as their gateway. Its
addresses are in 11.0.0.0/8 and 2a00:11::/32, which the probe counts as global unicast, since it sends a dial-back only
to such an address, and which never reach a real network from inside the namespaces. patchbay, n0's netns harness for
Iroh, is left out for its 44 GitHub stars, under the library rule.

Each namespace is named with the network's prefix, a random token, so tests can run beside each other and beside an
earlier run's leftovers. `close` stops every process the network started, then deletes its namespaces, which takes
their links with them.
"""

import json
import os
import secrets
import shlex
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final, Self, cast

from pluralis.cli.placement import route
from pluralis.cli.placement.messages import Egress, Message, Routed, decode
from pluralis.contracts.probe_report import ProbeReport, decode_probe_report, encode_probe_report

PRIVILEGED: Final[tuple[str, ...]] = () if os.geteuid() == 0 else ("sudo", "-n")
INTERNET: Final = "inet"
BRIDGE: Final = "br0"
GATEWAY_V4: Final = "11.0.0.1"
GATEWAY_V6: Final = "2a00:11::1"
INTERNET_V4: Final = 24
INTERNET_V6: Final = 64
# why: one ip, nft or conntrack call returns in milliseconds; a call that hangs is a defect, not a slow kernel
COMMAND_S: Final = 10.0
# why: the probe's longest run, two responders at once for a 5 s step, a spare's 5 s, then the dial-back's 15 s wait,
# with room for a busy runner; it bounds each wait for a process to end, while a read of a live process's output has
# no deadline of its own and is bounded by pytest's per-test timeout (pytest.ini), whose report names the test
PROCESS_S: Final = 60.0
# why: the responders outlive one scenario's probes, and `close` stops them when the scenario ends
SERVE_S: Final = 120
# why: the route tool's trace in a scenario: the hops to a responder, past the carrier-NAT arms' third, each probed
# with traceroute's three probes and waited for a second
TRACE_HOPS: Final = 8
TRACE_WAIT_S: Final = 1.0
ROUTE_TOOL: Final = Path(route.__file__)
# why: in a row of conntrack -L, the text after the second `dport=` is the reply tuple's destination port, the outside
# port the router gave the flow
REPLY: Final = 2
# why: the lane table's env for the netns lane names this folder; each report a test decodes is kept there as evidence
RECORDS_ENV: Final = "NETNS_RECORDS"
# why: the netns lane's build step builds this same test first (tools/runner/steps.py, NETWORK_SUITE), so cargo finds
# it fresh and only names its executable; the JSON goes to stdout and the compiler's errors, rendered, to stderr
SUITE_BUILD: Final = (
    "cargo",
    "test",
    "--manifest-path",
    "node/transport/Cargo.toml",
    "--locked",
    "--package",
    "pluralis-transport",
    "--test",
    "network",
    "--no-run",
    "--message-format=json-render-diagnostics",
)
# why: a fresh suite answers in about a second, and a build from nothing, where no build step ran, in minutes
SUITE_BUILD_S: Final = 900.0


class NamespaceCommandError(RuntimeError):
    """A command that builds or reads the namespaces failed, which only a defect in the scenario or a host without
    the tools does."""

    def __init__(self, command: Sequence[str], status: int, stderr: str) -> None:
        super().__init__(f"{shlex.join(command)} exited {status}: {stderr.strip()}")


class RouteToolError(RuntimeError):
    """Placement's route tool refused by the contract placement reads it with, or a trace it cut short, so the scenario
    can't be judged: a failed trace never reads as a short one."""

    def __init__(self, space: str, arguments: Sequence[str], reason: str) -> None:
        super().__init__(f"route.py {shlex.join(arguments)} in {space}: {reason}")


class ProbeRunError(RuntimeError):
    """A probe command that wrote no report, with what it said on stderr."""

    def __init__(self, status: int, stderr: str, events: Sequence[dict[str, str]]) -> None:
        super().__init__(f"probe run exited {status}: {stderr.strip()}; its events: {list(events)}")


def socket_address(ip: str, port: int) -> str:
    """`ip` and `port` as Rust's SocketAddr displays them: `ip:port`, or `[ip]:port` for IPv6."""
    return f"[{ip}]:{port}" if ":" in ip else f"{ip}:{port}"


def host(address: str) -> str:
    """The IP of a socket address written as Rust displays it."""
    return address.rpartition(":")[0].strip("[]")


def probe_binary(root: Path) -> Path:
    """Where cargo writes the release probe command: under CARGO_TARGET_DIR, else the workspace's
    `node/transport/target`, and in the folder of CARGO_BUILD_TARGET when that names the target, as the netns job's
    static build does."""
    target = Path(os.environ.get("CARGO_TARGET_DIR", root / "node" / "transport" / "target"))
    triple = os.environ.get("CARGO_BUILD_TARGET")
    return (target / triple if triple else target) / "release" / "probe"


def suite_binary(root: Path) -> Path:
    """The transport's network suite as cargo builds it for the checkout at `root`, for the target CARGO_BUILD_TARGET
    names when it names one: the executable cargo reports for the `network` test, built first when a source changed.
    A `network-<hash>` another build left in the same folder, with other features or flags, is never taken for it,
    however recent. A failed build, or one that names no executable, raises NamespaceCommandError with cargo's
    errors."""
    done = subprocess.run(  # noqa: S603  # why: cargo, with the arguments built here
        SUITE_BUILD, cwd=root, capture_output=True, text=True, timeout=SUITE_BUILD_S, check=False
    )
    if done.returncode == 0:
        for line in done.stdout.splitlines():
            message = json.loads(line)
            if message.get("reason") == "compiler-artifact" and message["target"]["name"] == "network":
                return Path(cast("str", message["executable"]))
    raise NamespaceCommandError(SUITE_BUILD, done.returncode, done.stderr or "cargo named no network suite")


@dataclass(slots=True)
class Network:
    """The namespaces of one scenario and the processes started in them; `close` ends both."""

    prefix: str
    spaces: list[str] = field(default_factory=list[str])
    processes: list[subprocess.Popen[str]] = field(default_factory=list[subprocess.Popen[str]])

    @classmethod
    def fresh(cls) -> Self:
        """A network with a prefix no other network on this host holds."""
        return cls(prefix=f"nc{secrets.token_hex(3)}-")

    def name(self, space: str) -> str:
        """The host-wide name of the namespace this network calls `space`."""
        return f"{self.prefix}{space}"

    def root(self, *command: str, stdin: str | None = None) -> str:
        """Run `command` as root and return what it printed; a failure raises NamespaceCommandError."""
        done = self._as_root(command, stdin)
        if done.returncode != 0:
            raise NamespaceCommandError(command, done.returncode, done.stderr)
        return done.stdout

    def _as_root(self, command: Sequence[str], stdin: str | None = None) -> subprocess.CompletedProcess[str]:
        argv = [*PRIVILEGED, *command]
        return subprocess.run(argv, input=stdin, capture_output=True, text=True, timeout=COMMAND_S, check=False)  # noqa: S603  # why: fixed system tools with arguments this module builds

    def add(self, space: str) -> None:
        """Make the namespace `space` with its loopback up."""
        self.root("ip", "netns", "add", self.name(space))
        self.spaces.append(space)
        self.ip(space, "link", "set", "lo", "up")

    def ip(self, space: str, *arguments: str) -> str:
        """Run `ip` in the namespace `space`."""
        return self.root("ip", "-n", self.name(space), *arguments)

    def inside(self, space: str, *command: str, stdin: str | None = None) -> str:
        """Run `command` in the namespace `space` as root."""
        return self.root("ip", "netns", "exec", self.name(space), *command, stdin=stdin)

    def forward(self, space: str) -> None:
        """Let the namespace `space` route packets between its interfaces, in both families."""
        self.inside(space, "sysctl", "-qw", "net.ipv4.ip_forward=1", "net.ipv6.conf.all.forwarding=1")

    def rules(self, space: str, ruleset: str) -> None:
        """Load an nftables ruleset into the namespace `space`."""
        self.inside(space, "nft", "-f", "-", stdin=ruleset)

    def link(self, left: str, left_interface: str, right: str, right_interface: str) -> None:
        """A veth pair from `left_interface` in `left` to `right_interface` in `right`, both up; each end is made in
        its own namespace, so no name ever exists on the host."""
        ends = ("netns", self.name(left), "type", "veth", "peer", "name", right_interface, "netns", self.name(right))
        self.root("ip", "link", "add", left_interface, *ends)
        self.ip(left, "link", "set", left_interface, "up")
        self.ip(right, "link", "set", right_interface, "up")

    def address(self, space: str, interface: str, *addresses: str) -> None:
        """Give `interface` in `space` each address, an IPv6 one without duplicate address detection, so it is
        usable at once."""
        for address in addresses:
            extra = ("nodad",) if ":" in address else ()
            self.ip(space, "address", "add", address, "dev", interface, *extra)

    def as_user(self, space: str, command: Sequence[str]) -> list[str]:
        """`command` run in the namespace `space` as this process's user and group, with no other groups."""
        user = (f"--reuid={os.getuid()}", f"--regid={os.getgid()}", "--clear-groups")
        return [*PRIVILEGED, "ip", "netns", "exec", self.name(space), "setpriv", *user, *command]

    def run(self, space: str, command: Sequence[str]) -> subprocess.CompletedProcess[str]:
        """Run `command` in `space` as the user to its end, within PROCESS_S."""
        return subprocess.run(  # noqa: S603  # why: the probe and the route tool, with arguments the tests build
            self.as_user(space, command), capture_output=True, text=True, timeout=PROCESS_S, check=False
        )

    def start(self, space: str, command: Sequence[str]) -> subprocess.Popen[str]:
        """Start `command` in `space` as the user, its stdout and stderr piped; `close` stops it."""
        process = subprocess.Popen(  # noqa: S603  # why: the probe, with arguments the tests build
            self.as_user(space, command), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
        )
        self.processes.append(process)
        return process

    def close(self) -> None:
        """Stop every process this network started, then delete its namespaces, newest first: each one, also after a
        process outlived SIGTERM or an earlier delete failed, so a reused host keeps no namespace of this network; the
        first such failure is raised once every delete was tried."""
        try:
            for process in self.processes:
                if process.poll() is None:
                    process.terminate()
            for process in self.processes:
                process.communicate(timeout=PROCESS_S)
        finally:
            deletes = [("ip", "netns", "delete", self.name(space)) for space in reversed(self.spaces)]
            failed = [(command, done) for command in deletes if (done := self._as_root(command)).returncode != 0]
            self.spaces.clear()
        if failed:
            command, done = failed[0]
            raise NamespaceCommandError(command, done.returncode, done.stderr)


@dataclass(frozen=True, slots=True, kw_only=True)
class Lab:
    """One test's network, the probe command, every role's node key file and endpoint id, the test's scratch folder,
    and the folder and name its reports are kept under."""

    network: Network
    probe: Path
    keys: Mapping[str, tuple[Path, str]]
    scratch: Path
    records: Path
    test: str

    def record(self, label: str, report: ProbeReport) -> None:
        """Keep `report`'s canonical bytes as `<records>/<test>-<label>.json`."""
        (self.records / f"{self.test}-{label}.json").write_bytes(encode_probe_report(report))


def internet(network: Network) -> None:
    """The internet: a namespace whose bridge holds the gateway's addresses, routing for every machine on it."""
    network.add(INTERNET)
    network.ip(INTERNET, "link", "add", BRIDGE, "type", "bridge")
    network.ip(INTERNET, "link", "set", BRIDGE, "up")
    network.address(INTERNET, BRIDGE, f"{GATEWAY_V4}/{INTERNET_V4}", f"{GATEWAY_V6}/{INTERNET_V6}")
    network.forward(INTERNET)


def attach(network: Network, space: str, interface: str, *addresses: str) -> None:
    """Put the namespace `space`, made already, on the internet's bridge through `interface`, with `addresses` on the
    bridge's subnets and the internet as its gateway in each family it has an address of."""
    network.link(space, interface, INTERNET, f"v-{space}")
    network.ip(INTERNET, "link", "set", f"v-{space}", "master", BRIDGE)
    for address in addresses:
        v6 = ":" in address
        network.address(space, interface, f"{address}/{INTERNET_V6 if v6 else INTERNET_V4}")
        network.ip(space, "-6" if v6 else "-4", "route", "replace", "default", "via", GATEWAY_V6 if v6 else GATEWAY_V4)


def machine(network: Network, space: str, *addresses: str) -> None:
    """A machine on the internet at `addresses`, as each responder is."""
    network.add(space)
    attach(network, space, "eth0", *addresses)


def keygen(probe: Path, key: Path) -> str:
    """Make a node key at `key` with the probe command, as this process's user, and return its endpoint id."""
    done = subprocess.run(  # noqa: S603  # why: the probe command, with the arguments built here
        [str(probe), "keygen", "--out", str(key)], capture_output=True, text=True, timeout=PROCESS_S, check=False
    )
    if done.returncode != 0:
        raise NamespaceCommandError([str(probe), "keygen"], done.returncode, done.stderr)
    return cast("str", json.loads(done.stdout)["id"])


def serve(network: Network, space: str, probe: Path, bind: str, key: Path, admitted: Sequence[str]) -> None:
    """Start a probe responder in `space` on `bind`, answering the `admitted` ids, and wait for its ready line."""
    admit = [word for prober in admitted for word in ("--admit", prober)]
    command = [str(probe), "serve", "--bind", bind, "--key", str(key), *admit, "--for-s", str(SERVE_S)]
    process = network.start(space, command)
    if process.stdout is None or not process.stdout.readline():
        _, stderr = process.communicate(timeout=PROCESS_S)
        raise NamespaceCommandError(command, process.returncode, stderr)


def route_tool[T: Message](network: Network, space: str, arguments: Sequence[str], kind: type[T]) -> T:
    """Placement's route tool run in `space` as the user with `arguments`, its message decoded as placement decodes a
    box's (`placement.messages.decode`); a refusal raises RouteToolError with its reason and what the tool said on
    stderr."""
    done = network.run(space, ["python3", "-I", str(ROUTE_TOOL), *arguments])
    message = decode(done.returncode, done.stdout, kind)
    if isinstance(message, str):
        raise RouteToolError(space, arguments, f"{message}; {done.stderr.strip()}")
    return message


def egress(network: Network, space: str, target: str) -> Egress:
    """The way out of `space` toward `target` as the route tool finds it (`route.egress`): the source address, the
    device the kernel's route from it leaves through, and the error that left either unknown."""
    return route_tool(network, space, [target, "--egress"], Egress)


def first_hops(network: Network, space: str, target: str) -> list[str | None]:
    """The first hops from `space` toward `target`, as the route tool traces them by UDP, the probe method the lab's
    routes are built for, one per TTL from the first: the first address that answered at it, or None when none did. A
    trace the tool cut short, a traceroute that is missing or whose UDP run exited nonzero, raises RouteToolError, so a
    failed trace is never taken for a short one."""
    arguments = [target, "--max-hops", str(TRACE_HOPS), "--wait-s", f"{TRACE_WAIT_S:g}"]
    traced = route_tool(network, space, arguments, Routed)
    if traced.error is not None:
        raise RouteToolError(space, arguments, traced.error)
    (udp,) = (probed for probed in traced.routes if probed.probe == "udp")
    if udp.error is not None:
        raise RouteToolError(space, arguments, udp.error)
    return [hop.addresses[0] if hop.addresses else None for hop in udp.hops]


def main_default_interface(network: Network, space: str) -> str | None:
    """The interface of the main table's default route in `space`, as a reader of /proc/net/route finds it, which
    lists the main table alone; None when it has no default route."""
    done = network.run(space, ["cat", "/proc/net/route"])
    rows = [row.split() for row in done.stdout.splitlines()[1:]]
    defaults = [words[0] for words in rows if words[1] == "00000000" and words[7] == "00000000"]
    return defaults[0] if defaults else None


def mapped_ports(network: Network, router: str, inside: str, port: int) -> list[int]:
    """The outside port conntrack in `router` gave each UDP flow from `inside` at `port`: each reply tuple's
    destination port, sorted."""
    listed = network.inside(router, "conntrack", "-L", "-p", "udp", "--orig-src", inside, "--orig-port-src", str(port))
    rows = [row.split("dport=") for row in listed.splitlines()]
    return sorted(int(parts[REPLY].split()[0]) for parts in rows if len(parts) == REPLY + 1)


@dataclass(frozen=True, slots=True, kw_only=True)
class ProbeRun:
    """A probe run's report, as the contracts package decodes it, and the events it printed, a dial-back's answer
    among them."""

    report: ProbeReport
    events: list[dict[str, str]]


def run_probe(
    network: Network, space: str, probe: Path, arguments: Sequence[str], report: Path, dial_back_from: str
) -> ProbeRun:
    """Run `probe run` in `space` with `arguments` and the report's path, ordering the dial-back it asks for from the
    namespace `dial_back_from` as soon as it asks, as placement orders it from responder C over ssh; then decode the
    report it wrote with the contracts package."""
    process = network.start(space, [str(probe), "run", *arguments, "--out", str(report)])
    events: list[dict[str, str]] = []
    for text in process.stdout or ():
        event = cast("dict[str, str]", json.loads(text))
        events.append(event)
        if event["event"] == "dial_back_wanted":
            events.append(dial_back(network, dial_back_from, probe, event))
    _, stderr = process.communicate(timeout=PROCESS_S)
    if process.returncode != 0:
        raise ProbeRunError(process.returncode, stderr, events)
    return ProbeRun(report=decode_probe_report(report.read_bytes()), events=events)


def dial_back(network: Network, space: str, probe: Path, wanted: dict[str, str]) -> dict[str, str]:
    """Dial the prober back from `space` with the target, id and nonce its `dial_back_wanted` event names, and return
    the dial-back's own event."""
    command = ["--target", wanted["target"], "--expect", wanted["id"], "--nonce", wanted["nonce"]]
    done = network.run(space, [str(probe), "dial-back", *command])
    if done.returncode != 0:
        raise NamespaceCommandError(["probe", "dial-back", *command], done.returncode, done.stderr)
    return cast("dict[str, str]", json.loads(done.stdout))
