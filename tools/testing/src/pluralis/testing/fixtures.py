"""The fixtures the CLI's tests share with the test kit's own, which each folder's conftest takes from here.

The stand-in vast CLI is `stand_in.py` in the kit's tests folder, one program each test links a name to (`program`,
`stand_in`); a box run here is a home folder where the stand-in ssh runs the box's commands (`box_home`), and a run
ships from a one-commit repository made the working directory (`repository`). gcloud's stand-in project
(`gcp_project`) runs `gcp_stand_in.py` there, and `catalog_url` stands in for the Cloud Billing Catalog. Every test
names the stand-ins' accounts, as an operator's `.env` names theirs (`cloud_accounts`), unless it takes
`no_cloud_accounts`. `kept_program` keeps a program across sessions, so this Mac checks it once.

`cli_name` is the command's name as the CLI's manifest spells it, so a line a test expects names the command an
operator types, since a test's code can't spell it.

`unused_port` gives a test the ports it names before a process of its own binds them, as a box's mapped ports are named
before its servers start, never one it named already, each from a slot of a block the system never gives out, which
this test process alone holds, so no other worker's socket and no outgoing connection can take one first.
"""

import fcntl
import hashlib
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import tomllib
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Final, override
from urllib.parse import parse_qsl

import pytest

from pluralis.cli import logins
from pluralis.cli.aws import PROFILE_VARIABLE
from pluralis.cli.aws_prices import READ_PROFILE_VARIABLE
from pluralis.cli.gcp import CONFIGURATION_VARIABLE, NETWORK_VARIABLE, PROJECT_VARIABLE
from pluralis.cli.gcp_prices import QUOTA_HEADER
from pluralis.cli.pack import FLOOR_VARIABLE
from pluralis.cli.placement.probe import ANY_ADDRESS
from pluralis.cli.vast import Vast

# why: the stand-ins for the programs the operator command runs, one program that acts by the name it runs under
PROGRAM = Path(__file__).resolve().parents[3] / "tests" / "stand_in.py"
# why: the CLI's manifest, whose one console script names the command
CLI_MANIFEST = Path(__file__).resolve().parents[5] / "cli" / "pyproject.toml"


@dataclass(frozen=True, slots=True)
class StandIn:
    """The stand-in vast CLI in `folder`, and the `Vast` that calls it."""

    folder: Path
    vast: Vast

    def listed(self) -> list[int]:
        """The ids the stand-in still lists."""
        return [row["id"] for row in json.loads((self.folder / "instances.json").read_text(encoding="utf-8"))]


@pytest.fixture(scope="session")
def cli_name() -> str:
    """The command's name, the key of the CLI's one console script, read from its manifest."""
    ((name, _target),) = tomllib.loads(CLI_MANIFEST.read_text(encoding="utf-8"))["project"]["scripts"].items()
    return name


@pytest.fixture(scope="session")
def program(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """`stand_in.py` as a program run by this interpreter, written once. Beside it, `bin/` holds ssh and scp and
    `box-tools/` the box's rustup and its clock, date, and flock, timeout and setsid where the host lacks them, as
    macOS does, each a link to it."""
    folder = tmp_path_factory.mktemp("stand-in")
    path = folder / "stand-in"
    path.write_text(f"#!{sys.executable}\n" + PROGRAM.read_text(encoding="utf-8"), encoding="utf-8")
    path.chmod(0o755)
    links = {
        "bin": ["ssh", "scp"],
        "box-tools": [
            "rustup",
            "date",
            *[name for name in ["flock", "timeout", "setsid", "sha256sum"] if not shutil.which(name)],
        ],
    }
    for place, names in links.items():
        (folder / place).mkdir()
        for name in names:
            (folder / place / name).symlink_to(path)
    # why: its first run, which this Mac checks for about 0.4 s, happens here rather than inside a test's timed window
    subprocess.run((path,), capture_output=True, check=False)
    return path


@pytest.fixture
def stand_in(program: Path) -> Callable[..., StandIn]:
    """Makes the stand-in CLI in a folder, holding the instances given, finding `offers` and creating `created`, with
    each of `faults` written there as a file of that name holding its text (`stand_in.py` names the ones it reads)."""

    def make(
        folder: Path,
        instances: list[dict[str, object]],
        *,
        offers: list[dict[str, object]] | None = None,
        created: dict[str, object] | None = None,
        faults: dict[str, str] | None = None,
    ) -> StandIn:
        folder.mkdir(exist_ok=True)
        for name, text in (faults or {}).items():
            (folder / name).write_text(text, encoding="utf-8")
        (folder / "instances.json").write_text(json.dumps(instances), encoding="utf-8")
        (folder / "offers.json").write_text(json.dumps(offers or []), encoding="utf-8")
        (folder / "created.json").write_text(json.dumps(created or {}), encoding="utf-8")
        (folder / "vastai").symlink_to(program)
        return StandIn(folder=folder, vast=Vast(cli=str(folder / "vastai")))

    return make


@pytest.fixture
def box_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, program: Path) -> Path:
    """The home folder of a box run here, where the stand-in ssh runs the box's commands, with the stand-ins for ssh
    and scp first on PATH, and the copy back's floor at 1 GiB, since its packs are a few KiB and a CI runner's disk has
    less free than the 10 GiB an operator's keeps."""
    home = tmp_path / "box"
    home.mkdir()
    monkeypatch.setenv("PATH", os.pathsep.join((str(program.with_name("bin")), os.environ["PATH"])))
    monkeypatch.setenv("STAND_IN_BOX_HOME", str(home))
    monkeypatch.setenv(FLOOR_VARIABLE, "1")
    return home


@pytest.fixture
def repository(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A git repository holding one commit, made the working directory, as the checkout a run ships from."""
    # why: the commit hook runs this lane with GIT_DIR and GIT_INDEX_FILE naming the repository being committed, and a
    # git call that inherits them acts on that repository instead of this one
    for name in [name for name in os.environ if name.startswith("GIT_")]:
        monkeypatch.delenv(name)
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "README").write_text("one commit\n", encoding="utf-8")
    git = ("git", "-C", str(repo), "-c", "user.name=Test", "-c", "user.email=test@example.invalid")
    for step in (("init", "-q"), ("add", "README"), ("commit", "-q", "-m", "one commit")):
        subprocess.run((*git, *step), capture_output=True, check=True)
    monkeypatch.chdir(repo)
    return repo


# why: gcloud's stand-in (`gcp_stand_in.py`), the bearer its `auth print-access-token` prints, and a teammate's VM
# in us-east4-c that every GCP test must leave as it is
GCP_STAND_IN = Path(__file__).resolve().parents[3] / "tests" / "gcp_stand_in.py"
GCP_BEARER = "ya29.stand-in"
TEAMMATES_VM = "4000000000000000999"
# why: the accounts the stand-in AWS CLI and gcloud answer as (`aws_stand_in.py`, `gcp_stand_in.py`), which a rental
# reads from the environment as an operator's `.env` names theirs
STAND_IN_PROJECT: Final = "example-project"
STAND_IN_NETWORK: Final = "example-ring"
ACCOUNTS: Final = {
    PROFILE_VARIABLE: "example-agent",
    READ_PROFILE_VARIABLE: "example-read",
    CONFIGURATION_VARIABLE: "example",
    PROJECT_VARIABLE: STAND_IN_PROJECT,
    NETWORK_VARIABLE: STAND_IN_NETWORK,
}


@pytest.fixture(autouse=True)
def cloud_accounts(monkeypatch: pytest.MonkeyPatch) -> None:
    """The stand-ins' accounts in every test's environment, as an operator's `.env` names theirs, so no test reaches
    the caller's own AWS profile or gcloud configuration, and an empty record of lapsed logins, as a command's process
    starts with, so a lapse one test's stand-in leaves open changes no other test's lines (`logins.LAPSES`)."""
    for name, value in ACCOUNTS.items():
        monkeypatch.setenv(name, value)
    logins.LAPSES.clear()


@pytest.fixture
def no_cloud_accounts(monkeypatch: pytest.MonkeyPatch) -> None:
    """An environment that names no AWS or GCP account, as on a machine that rents on vast alone."""
    for name in ACCOUNTS:
        monkeypatch.delenv(name)


@pytest.fixture(scope="session")
def kept_program(pytestconfig: pytest.Config) -> Callable[[str, str], Path]:
    """Makes a program's text the program of a name, kept in pytest's cache in a folder named by the text's SHA-256.
    This Mac checks a new program for 0.1 to 0.4 s the first time it runs, and each copy of one again, so a program
    kept across sessions is checked once, and the run that pays it, with no words and no environment, comes as the
    program is written, never inside a test's deadline. A program whose text changes goes to another folder."""

    def make(name: str, text: str) -> Path:
        folder = pytestconfig.cache.mkdir("stand-ins") / hashlib.sha256(text.encode()).hexdigest()[:16]
        program = folder / name
        if not program.exists():
            folder.mkdir(exist_ok=True)
            # why: workers that write the same program at once each rename a whole file into place
            written = folder / f".{name}-{os.getpid()}"
            written.write_text(text, encoding="utf-8")
            written.chmod(0o755)
            written.replace(program)
            subprocess.run([program], env={}, capture_output=True, check=False)
        return program

    return make


@pytest.fixture
def gcp_project(kept_program: Callable[[str, str], Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The stand-in project's folder, its gcloud program `gcloud`, a link to the kept program, beside its state: the
    network STAND_IN_NETWORK, and a teammate's running VM in us-east4-c, labelled createdby teammate, under run
    0a1b2c3d."""
    home = tmp_path / "gcp-home"
    home.mkdir()
    zone = f"https://www.googleapis.com/compute/v1/projects/{STAND_IN_PROJECT}/zones/us-east4-c"
    teammate = {
        "id": TEAMMATES_VM,
        "name": "teammate-train-1",
        "zone": zone,
        "status": "RUNNING",
        "labels": {"createdby": "teammate", "run": "0a1b2c3d"},
    }
    state = {"networks": [STAND_IN_NETWORK], "vms": {TEAMMATES_VM: teammate}, "disks": {}, "rules": {}}
    (home / "state.json").write_text(json.dumps(state), encoding="utf-8")
    # why: the stand-in imports only the standard library, so it starts without site's imports (-S)
    program = kept_program("gcloud", f"#!{sys.executable} -S\n" + GCP_STAND_IN.read_text(encoding="utf-8"))
    (home / "gcloud").symlink_to(program)
    monkeypatch.setenv("STAND_IN_GCP", str(home))
    # why: the stand-in answers a failed instance listing by this variable, so a shell that exports it false would let
    # GCP-2's failed-listing row pass with `Gcp._run`'s own setting removed
    monkeypatch.delenv("CLOUDSDK_COMPUTE_ALLOW_PARTIAL_ERROR", raising=False)
    return home


def _sku(
    description: str, group: str, unit: str, region: str, *nanos: int, usage: str = "Preemptible"
) -> dict[str, object]:
    """One SKU as the Cloud Billing Catalog lists it in `region`, a tier at each of `nanos` billionths of a USD a
    `unit`, in whole USD and the nanos left over, as the catalog's Money type holds a price."""
    rates = [{"unitPrice": {"currencyCode": "USD", "units": str(n // 10**9), "nanos": n % 10**9}} for n in nanos]
    return {
        "description": description,
        "category": {"resourceGroup": group, "usageType": usage},
        "serviceRegions": [region],
        "pricingInfo": [{"pricingExpression": {"usageUnit": unit, "tieredRates": rates}}],
    }


def _box_skus(city: str, region: str, disk: int, egress: int) -> list[dict[str, object]]:
    """A region's Hyperdisk Balanced capacity at `disk` billionths of a USD a GiB-month and Standard-tier egress in
    three tiers, its first 200 GiB free, then `egress` billionths and 0.085 USD a GiB."""
    return [
        _sku(f"Hyperdisk Balanced Capacity in {city}", "SSD", "GiBy.mo", region, disk, usage="OnDemand"),
        _sku(
            f"Network Internet Standard Tier Egress from {city}",
            "StandardInternetEgress",
            "GiBy",
            region,
            *(0, egress, 85_000_000),
            usage="OnDemand",
        ),
    ]


# why: the catalog's two pages: first the spot core in us-east5 and the on-demand core in us-east4 at 0.047 USD a
# vCPU-hour, which no spot box in us-east4 bills, us-east5's disk and egress at 0.2, and a spot VM's address at 0.0025
# USD an hour and a standard VM's at 0.005 in every region; then us-east4's spot core, memory and card at 0.0181 USD a
# vCPU-hour, 0.002177 a GiB-hour and 0.5527 a card-hour, its on-demand memory and card at 0.00587 a GiB-hour and
# 1.09565 a card-hour, its spot C4D core and memory at 0.0182 a vCPU-hour and 0.002 a GB-hour (10^9 bytes, as C4D's
# memory bills), its disk at 0.10 a GiB-month and its egress at 0.11 a GiB; europe-west1's on-demand core, memory and
# card at 0.0517 USD a vCPU-hour, 0.00646 a GiB-hour and 1.205 a card-hour, its disk at 0.11 a GiB-month and its egress
# at 0.12 a GiB. us-west1 lists only the addresses
CATALOG_PAGES = {
    "": (
        [
            _sku("Spot Preemptible G4 Instance Core running in Columbus", "CPU", "h", "us-east5", 21_000_000),
            _sku("G4 Instance Core running in Virginia", "CPU", "h", "us-east4", 47_000_000, usage="OnDemand"),
            *_box_skus("Columbus", "us-east5", 200_000_000, 200_000_000),
            _sku("External IP Charge on a Spot Preemptible VM", "IpAddress", "h", "global", 2_500_000),
            _sku("External IP Charge on a Standard VM", "IpAddress", "h", "global", 5_000_000, usage="OnDemand"),
        ],
        "page-2",
    ),
    "page-2": (
        [
            _sku("Spot Preemptible G4 Instance Core running in Virginia", "CPU", "h", "us-east4", 18_100_000),
            _sku("Spot Preemptible G4 Instance Ram running in Virginia", "RAM", "GiBy.h", "us-east4", 2_177_000),
            _sku(
                "RTX 6000 96GB attached to Spot Preemptible VMs running in Virginia",
                "GPU",
                "h",
                "us-east4",
                552_700_000,
            ),
            _sku("G4 Instance Ram running in Virginia", "RAM", "GiBy.h", "us-east4", 5_870_000, usage="OnDemand"),
            _sku("RTX 6000 96GB running in Virginia", "GPU", "h", "us-east4", 1_095_650_000, usage="OnDemand"),
            _sku("Spot Preemptible C4D Instance Core running in Virginia", "CPU", "h", "us-east4", 18_200_000),
            _sku("Spot Preemptible C4D Instance Ram running in Virginia", "RAM", "GBy.h", "us-east4", 2_000_000),
            *_box_skus("Virginia", "us-east4", 100_000_000, 110_000_000),
            _sku("G4 Instance Core running in Belgium", "CPU", "h", "europe-west1", 51_700_000, usage="OnDemand"),
            _sku("G4 Instance Ram running in Belgium", "RAM", "GiBy.h", "europe-west1", 6_460_000, usage="OnDemand"),
            _sku("RTX 6000 96GB running in Belgium", "GPU", "h", "europe-west1", 1_205_000_000, usage="OnDemand"),
            *_box_skus("Belgium", "europe-west1", 110_000_000, 120_000_000),
        ],
        "",
    ),
}


@pytest.fixture
def catalog_url() -> Iterator[str]:
    """A stand-in for the Cloud Billing Catalog's Compute Engine SKUs on localhost, its URL: CATALOG_PAGES in USD to
    a request bearing the stand-in gcloud's token, page by page, and 401 to any other; a path that ends in `/moved`
    redirects to the same SKUs, as a host that wants the token would; one that ends in `/down` answers 503, as the
    catalog did twice in one live hour, and one that ends in `/down-once` answers 503 to its first request alone. A
    request that doesn't bill its quota to the stand-in gcloud's project is answered 429, as gcloud's shared client
    project answers once its per-minute quota is spent."""
    failed: set[str] = set()

    class Catalog(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            path = self.path.partition("?")[0]
            if path.endswith("/down") or (path.endswith("/down-once") and path not in failed):
                failed.add(path)
                self.send_response(503)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            if path.endswith("/moved"):
                self.send_response(302)
                self.send_header("Location", self.path.replace("/moved", "", 1))
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            query = dict(parse_qsl(self.path.partition("?")[2]))
            known = self.headers.get("Authorization") == f"Bearer {GCP_BEARER}" and query.get("currencyCode") == "USD"
            skus, following = CATALOG_PAGES.get(query.get("pageToken", ""), ([], ""))
            body = json.dumps({"skus": skus, "nextPageToken": following}).encode()
            billed = self.headers.get(QUOTA_HEADER) == STAND_IN_PROJECT
            self.send_response((200 if billed else 429) if known else 401)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        @override
        def log_message(self, format: str, *args: object) -> None:
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Catalog)
    threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}/v1/services/6F81-5844-456A/skus"
    server.shutdown()
    server.server_close()


# why: the ports `unused_port` gives out. By default Linux gives out 32768 to 60999 and macOS 49152 to 65535 for a bind
# to port 0 or an outgoing connection, so no socket the system places takes a port below both; the block starts above
# the service ports most machines run below 10000 and ends below torch.distributed's 29500
PORT_BLOCK: Final = range(10_000, 29_000)
# units: ports in a slot, the part of PORT_BLOCK a test process locks at a time; it locks one more whenever a round of
# its slots finds every port held or named, so no slot bounds the ports one test names
SLOT_PORTS: Final = 100
# why: one lock file per slot, in the temporary folder every pytest session of this user on this machine shares
SLOT_LOCKS: Final = Path(tempfile.gettempdir()) / "pluralis-test-ports"


@dataclass(slots=True)
class PortSlots:
    """The slots of PORT_BLOCK this test process has locked, whose ports no other test process on this machine names,
    whether an xdist worker of this session or of another, and the ports named and not yet given back. The system gives
    none of the block out, so nothing else can bind a port first, as it can a port it gave out for port 0 and took
    back."""

    locks: list[int] = field(default_factory=list[int])
    ports: list[int] = field(default_factory=list[int])
    named: set[int] = field(default_factory=set[int])
    turn: int = 0

    def take(self) -> int:
        """Name the next port of the slots, going round them, that nothing on this machine holds for TCP or UDP on any
        address and that isn't named already, passing over any port an earlier test left held, in TIME_WAIT or by a box
        process that outlived it. A port named but not yet bound passes the bind, so a named one is passed over too: a
        round that gave it again would give two boxes of one test one port, and the second box's bind would fail. Once
        a round finds none, the process locks one more slot (`_claim`) and names its first free port."""
        for _ in range(len(self.ports)):
            port = self.ports[self.turn]
            self.turn = (self.turn + 1) % len(self.ports)
            if port not in self.named and not _held(port, socket.SOCK_STREAM) and not _held(port, socket.SOCK_DGRAM):
                self.named.add(port)
                return port
        descriptor, slot = _claim()
        self.locks.append(descriptor)
        self.turn = len(self.ports)
        self.ports.extend(slot)
        return self.take()

    def give_back(self, ports: Iterable[int]) -> None:
        """Name `ports` no longer, so a later test may be given them once nothing holds them."""
        self.named.difference_update(ports)


@pytest.fixture(scope="session")
def port_slots() -> Iterator[PortSlots]:
    """This test process's slots of PORT_BLOCK (`PortSlots`), each locked until the session ends, or the process,
    however it ends. A session fixture names here a port it keeps for the session, so no test is given it."""
    slots = PortSlots()
    yield slots
    for descriptor in slots.locks:
        os.close(descriptor)


@pytest.fixture
def unused_port(port_slots: PortSlots) -> Iterator[Callable[[], int]]:
    """Name the next free port of this test process's slots (`PortSlots.take`), for the test to name before a process
    of its own binds it. Each port stays the test's until it ends, so no two of its boxes get one port."""
    named: list[int] = []

    def take() -> int:
        named.append(port_slots.take())
        return named[-1]

    yield take
    port_slots.give_back(named)


def _claim() -> tuple[int, range]:
    """The first slot of PORT_BLOCK whose lock no process on this machine holds, this one's earlier slots among them,
    since a lock taken through another descriptor refuses this one, and the descriptor that now holds it, which the
    system frees when this process ends however it ends."""
    SLOT_LOCKS.mkdir(exist_ok=True)
    for start in range(PORT_BLOCK.start, PORT_BLOCK.stop, SLOT_PORTS):
        descriptor = os.open(SLOT_LOCKS / f"{start}.lock", os.O_CREAT | os.O_RDWR, 0o600)
        if _locked(descriptor):
            return descriptor, range(start, min(start + SLOT_PORTS, PORT_BLOCK.stop))
        os.close(descriptor)
    message = f"other test processes on this machine hold every slot of {PORT_BLOCK} (locks under {SLOT_LOCKS})"
    raise RuntimeError(message)


def _locked(descriptor: int) -> bool:
    """Whether this process took the exclusive lock on `descriptor`'s file, which no other process held."""
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return False
    return True


def _held(port: int, kind: socket.SocketKind) -> bool:
    """Whether a socket of `kind` cannot bind `port` on every address, as a box's servers bind their ports."""
    with socket.socket(socket.AF_INET, kind) as sock:
        try:
            sock.bind((ANY_ADDRESS, port))
        except OSError:
            return True
    return False
