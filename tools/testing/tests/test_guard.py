"""The kept box's deadline guard against stand-ins: the operator command's reading of the guard's word (DEVBOX-1),
keep, which keeps a box only on that word, with stand-ins for the box's ssh and scp first on PATH and the vast CLI of
`conftest.py` (DEVBOX-3), and the production guard script under sh against a stand-in for vast's instances API on
localhost, with the instance's id and key in its environment as the container has them, beside the on-start that
starts it (DEVBOX-2). Every expected value is written by hand.
"""

import argparse
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import suppress
from dataclasses import dataclass, replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import cast, override

import pytest

from pluralis.cli.box import Box
from pluralis.cli.guard import GUARD_ARMED, GUARD_SCRIPT, Guard, extend_guard, guard_start, guard_word
from pluralis.cli.provision import Rental, rental_onstart
from pluralis.cli.rental import PreconditionError
from pluralis.cli.vast import ONSTART_LIMIT, VastError
from pluralis.testing import devbox, extend
from pluralis.testing.renters import VastRenter

INSTANCE_ID = 58020251
COMMIT = "63d61b8a3e21327c94e79d3a9c80c49682c58660"
PUBLIC_KEY = "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIGtlcHQtYm94LXJlbnRhbC1rZXk erfan-gpu-dev-1a2b3c4d"
GUARD_LABEL = "erfan-gpu-dev-1a2b3c4d"
OTHER_GUARD_LABEL = "erfan-gpu-dev-0badc0de"
INSTANCE_KEY = "stand-in-instance-key"
# why: a deadline an hour after the tests were written, held fixed so each log line below is written out by hand
DEADLINE = 1_793_250_000
ARMED = f"2026-10-29T04:00:00Z armed: instance {INSTANCE_ID} labelled {GUARD_LABEL} destroys itself at {DEADLINE}"
REFUSED = f"2026-10-29T04:00:00Z not armed: the key cannot read instance {INSTANCE_ID}"
EXTENDED = ARMED.replace(" armed: ", " extended: ")
# why: the guard's extension file, beside its script and log in the test's folder
EXTENSION = "deadline-guard.extension"


@pytest.mark.unit
@pytest.mark.assertion("DEVBOX-1")
@pytest.mark.parametrize(
    ("log", "word"),
    [
        pytest.param(f"Welcome to vast.ai.\n{ARMED}\n", Guard.ARMED, id="armed-for-this-instance-label-and-deadline"),
        pytest.param(ARMED.replace(str(INSTANCE_ID), "58020252"), Guard.REFUSED, id="armed-for-another-instance"),
        pytest.param(
            ARMED.replace(GUARD_LABEL, "erfan-gpu-dev-0badc0de"), Guard.REFUSED, id="armed-for-another-label"
        ),
        pytest.param(ARMED.replace(str(DEADLINE), "1793253600"), Guard.REFUSED, id="armed-for-another-deadline"),
        pytest.param(REFUSED, Guard.REFUSED, id="its-own-refusal"),
        pytest.param(f"{ARMED}\n{REFUSED}\n", Guard.REFUSED, id="armed-then-refused-after-a-restart"),
        pytest.param(f"{REFUSED}\n{ARMED}\n", Guard.ARMED, id="refused-then-armed-after-a-restart"),
        pytest.param(
            f"{ARMED.replace(str(DEADLINE), '1793246400')}\n{EXTENDED}\n", Guard.ARMED, id="extended-to-this-deadline"
        ),
        pytest.param("cat: /root/deadline-guard.log: No such file or directory\n", Guard.SILENT, id="no-word-yet"),
    ],
)
def test_the_guard_counts_as_armed_only_by_its_last_word_for_this_box(log, word):
    """keep sets a box up only when the guard's last word says it armed for this instance, label and deadline. A
    reading that took any armed line, an old one or silence as armed would keep a box that no guard ends, billing
    until someone noticed."""
    assert guard_word(log, instance_id=INSTANCE_ID, label=GUARD_LABEL, deadline=DEADLINE)[0] is word


# why: the rented box over ssh and scp, which cannot run here: ssh answers every command with status 0 and prints the
# guard's log, from the file beside it, to a command that reads that log, except that while `read-drops` beside it
# holds a count above 0, such a call fails as a dropped connection does, with ssh's 255 and its error and no word of
# the guard, and lowers the count by one; scp copies nothing
STAND_IN_SSH = """#!@PYTHON@
import sys
from pathlib import Path

drops = Path(__file__).with_name("read-drops")
if "deadline-guard.log" in sys.argv[-1] and drops.is_file() and int(drops.read_text()) > 0:
    drops.write_text(str(int(drops.read_text()) - 1))
    print("client_loop: send disconnect: Broken pipe", file=sys.stderr)
    sys.exit(255)
if "deadline-guard.log" in sys.argv[-1]:
    print(Path(__file__).with_name("guard.log").read_text(), end="")
elif ".status" in sys.argv[-1]:
    print("poll: 0 0")
"""
STAND_IN_SCP = """#!@PYTHON@
import sys
from pathlib import Path

sys.exit(1 if Path(__file__).with_name("scp-fails").exists() else 0)
"""


@pytest.fixture
def stand_in_box(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """ssh and scp stand-ins first on PATH; the guard's log the box shows is the returned file, a read of it drops
    while `read-drops` beside it counts down, a poll of a started script finds it ended with status 0, and scp fails
    while `scp-fails` is beside it."""
    folder = tmp_path / "box"
    folder.mkdir()
    for name, text in (("ssh", STAND_IN_SSH), ("scp", STAND_IN_SCP)):
        (folder / name).write_text(text.replace("@PYTHON@", sys.executable), encoding="utf-8")
        (folder / name).chmod(0o755)
    monkeypatch.setenv("PATH", os.pathsep.join((str(folder), os.environ.get("PATH", ""))))
    return folder / "guard.log"


def recorded_state(rental: Rental) -> str:
    """The state the rental's record ends in."""
    return json.loads((rental.run_dir / "rental.json").read_text(encoding="utf-8"))["state"]


def kept_rental_in(folder: Path, *, state: str = "created") -> Rental:
    """A created rental of INSTANCE_ID under the development box's label, with its record as keep writes it."""
    run_dir = folder / "run"
    run_dir.mkdir()
    record = {"label": GUARD_LABEL, "commit": COMMIT, "instance": INSTANCE_ID, "state": state}
    record |= {"kind": "kept", "deadline": DEADLINE, "profile": False}
    (run_dir / "rental.json").write_text(json.dumps(record), encoding="utf-8")
    now = time.monotonic()
    return Rental(
        instance_id=INSTANCE_ID,
        label=GUARD_LABEL,
        commit=COMMIT,
        run_dir=run_dir,
        usd_per_hour=0.47,
        usd_per_download_gb=0.005,
        download_gb=10.0,
        max_usd=2.0,
        created=now,
        deadline=now + 60.0,
        public_key=PUBLIC_KEY,
    )


# why: the record the provider shows for a kept box that runs, with a direct ssh port
KEPT_RUNNING: dict[str, object] = {
    "id": INSTANCE_ID,
    "label": GUARD_LABEL,
    "actual_status": "running",
    "intended_status": "running",
    "status_msg": "Successfully loaded nvidia/cuda:13.0.3-devel-ubuntu24.04",
    "public_ipaddr": "127.0.0.1",
    "ports": {"22/tcp": [{"HostPort": "2222"}]},
}


@pytest.mark.model
@pytest.mark.assertion("DEVBOX-3")
@pytest.mark.parametrize(
    ("guard_log", "drops", "outcome"),
    [
        pytest.param(ARMED, 0, (0, [INSTANCE_ID], "kept"), id="guard-armed-for-this-box"),
        pytest.param(ARMED, 1, (0, [INSTANCE_ID], "kept"), id="guard-armed-read-after-a-dropped-call"),
        pytest.param(ARMED, 9, (1, [], "destroyed"), id="guard-armed-but-every-read-in-the-wait-dropped"),
        pytest.param(REFUSED, 0, (1, [], "destroyed"), id="guard-refused"),
        pytest.param("", 0, (1, [], "destroyed"), id="guard-said-nothing"),
    ],
)
def test_keep_keeps_only_a_box_whose_guard_armed_for_it(tmp_path, stand_in, stand_in_box, guard_log, drops, outcome):
    """keep sets a box up and leaves it running only when its guard said it armed for this instance, label and
    deadline. A read of the guard's word that drops says nothing of the guard, so it is asked again within the wait.
    A box whose guard refused, said nothing in the wait, or could not be read in it is destroyed after its label is
    read back, since no guard is known to end it; keeping it would bill until someone noticed, and destroying a box
    whose guard armed, on a read that dropped once, threw away a good rental."""
    stand_in_box.write_text(guard_log, encoding="utf-8")
    stand_in_box.with_name("read-drops").write_text(str(drops), encoding="utf-8")
    cli = stand_in(tmp_path / "cli", [KEPT_RUNNING])
    rental = kept_rental_in(tmp_path)

    # why: a wait of a second, several starts of the stand-in ssh on a loaded runner, so a dropped read is asked again
    # inside it; a dropped read sleeps out the rest of it, so the drop rows take about a second
    exit_status = devbox.settle(VastRenter(cli.vast), rental, DEADLINE, ssh_wait_s=30.0, guard_wait_s=1.0, pause_s=0.0)

    assert (exit_status, cli.listed(), recorded_state(rental)) == outcome


@pytest.mark.model
@pytest.mark.assertion("RENTAL-17")
def test_keep_whose_setup_meets_an_os_error_destroys_its_box_and_says_the_error(
    tmp_path, stand_in, stand_in_box, capsys
):
    """keep whose setup meets an OS error, its setup script's file here a folder, ends its steps there and destroys
    the box after its label is read back, saying the error, with exit 1. An error keep's handlers let pass would skip
    the teardown, the box billing to its guard's deadline, or tell the operator its box never ran."""
    stand_in_box.write_text(ARMED, encoding="utf-8")
    cli = stand_in(tmp_path / "cli", [KEPT_RUNNING])
    rental = kept_rental_in(tmp_path)
    (rental.run_dir / devbox.SETUP_FILE).mkdir()

    exit_status = devbox.settle(VastRenter(cli.vast), rental, DEADLINE, ssh_wait_s=30.0, guard_wait_s=1.0, pause_s=0.0)

    said = capsys.readouterr().out
    assert (exit_status, cli.listed(), recorded_state(rental), "Is a directory" in said) == (1, [], "destroyed", True)


@pytest.mark.model
@pytest.mark.assertion("DEVBOX-3")
def test_keep_stops_asking_for_the_guards_word_at_the_rentals_deadline(tmp_path, stand_in, stand_in_box):
    """keep stops asking again for the guard's word at the rental's deadline when every read drops, though the guard's
    wait runs on, and destroys the box. The outcome is the exit status, the instances left, the record's state, whether
    the guard was asked at all and whether keep ended within one look's spacing. Asked again until the wait ran out, a
    box whose guard nobody could read stayed up to 330 s past its deadline before its destroy."""
    stand_in_box.write_text(ARMED, encoding="utf-8")
    drops = stand_in_box.with_name("read-drops")
    drops.write_text("99", encoding="utf-8")
    cli = stand_in(tmp_path / "cli", [KEPT_RUNNING])
    # why: the rental's clock stands still a fifth of a second before its deadline, so every step before the guard's
    # read starts in time on any runner, and only the read's own wait, on the real clock, meets that deadline
    rental = replace(kept_rental_in(tmp_path), deadline=0.2, clock=lambda: 0.0)
    started = time.monotonic()

    exit_status = devbox.settle(
        VastRenter(cli.vast), rental, DEADLINE, ssh_wait_s=30.0, guard_wait_s=30.0, pause_s=0.0
    )

    took_s = time.monotonic() - started
    asked = int(drops.read_text(encoding="utf-8")) < 99
    assert (exit_status, cli.listed(), recorded_state(rental), asked, took_s < 5.0) == (1, [], "destroyed", True, True)


@pytest.mark.model
@pytest.mark.assertion("DEVBOX-3")
def test_keep_names_the_copy_that_failed_and_destroys_the_box(tmp_path, capsys, stand_in, stand_in_box):
    """A box whose guard armed but whose copy of the commit's bundle fails is destroyed after its label is read back,
    and keep says that copy failed by its file's name. It said its setup ended with status 255 and pointed at box.log,
    which no copy writes."""
    stand_in_box.write_text(ARMED, encoding="utf-8")
    stand_in_box.with_name("scp-fails").touch()
    cli = stand_in(tmp_path / "cli", [KEPT_RUNNING])
    rental = kept_rental_in(tmp_path)

    exit_status = devbox.settle(VastRenter(cli.vast), rental, DEADLINE, ssh_wait_s=30.0, guard_wait_s=0.2, pause_s=0.0)

    said = capsys.readouterr().out
    assert (exit_status, cli.listed(), "sending commit.bundle to the box failed" in said, "box.log" in said) == (
        1,
        [],
        True,
        False,
    )


# why: vast's instance endpoint, as vast CLI 1.5.1's `show instance` and `destroy instance` call it
INSTANCE_ROUTE = re.compile(r"^/api/v0/instances/(?P<instance>\d+)/(?P<query>\?owner=me)?$")
# why: answers a read of the record can get in place of the record, an API that is down and a proxy's error page
UNAVAILABLE = (503, b'{"error": "unavailable"}')
NOT_JSON = (200, b"<html><body>502 Bad Gateway</body></html>")


def answering(instances: object) -> bytes:
    """The body of a read of the record whose `instances` is `instances`, as the provider writes it."""
    return json.dumps({"instances": instances}).encode()


class StandInApi(ThreadingHTTPServer):
    """vast's API for one instance at a localhost port, as the instance's own key sees it. A GET of
    `/api/v0/instances/<id>/?owner=me` with that key answers `{"instances": record}`, the instance's `record`, and
    another instance's id answers `{"instances": null}`, as the provider answers for an instance the key cannot see; a
    DELETE of the instance's path with that key destroys it. Any other key gets 401 and any other path 404. Every call
    is kept as its method and the status it got, with when it was answered, and each destroy with the key it carried
    and when it arrived. Its faults: `body` answers every GET of the record with those bytes in place of the record,
    `answers` gives the GETs of the record it numbers (from 1) its status and bytes, `relabel_after_get` relabels the
    instance once that GET is answered, and `failing_destroys` answers that many destroys with 500, relabelling the
    instance as well when `relabel_on_failed_destroy` holds."""

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), StandInHandler)
        self.record: dict[str, object] = {"id": INSTANCE_ID, "label": GUARD_LABEL, "actual_status": "running"}
        self.body: bytes | None = None
        self.calls: list[tuple[str, int]] = []
        self.answered: list[float] = []
        self.destroys: list[tuple[str | None, float]] = []
        self.destroyed = threading.Event()
        self.gets = 0
        self.answers: dict[int, tuple[int, bytes]] = {}
        self.relabel_after_get = 0
        self.failing_destroys = 0
        self.relabel_on_failed_destroy = False

    def program(
        self,
        *,
        answers: dict[int, tuple[int, bytes]] | None = None,
        relabel_after_get: int = 0,
        failing_destroys: int = 0,
        relabel_on_failed_destroy: bool = False,
    ) -> None:
        """Set the stand-in's faults."""
        self.answers, self.relabel_after_get = answers or {}, relabel_after_get
        self.failing_destroys, self.relabel_on_failed_destroy = failing_destroys, relabel_on_failed_destroy

    def relabel(self) -> None:
        """The instance now carries another rental's label."""
        self.record = self.record | {"label": OTHER_GUARD_LABEL}

    @property
    def url(self) -> str:
        """The base URL the guard is given in place of the provider's."""
        return f"http://127.0.0.1:{self.server_address[1]}"


class StandInHandler(BaseHTTPRequestHandler):
    """The stand-in API's answers."""

    def _reply(self, status: int, body: object) -> None:
        self._send(status, json.dumps(body).encode())

    def _send(self, status: int, data: bytes) -> None:
        api = cast("StandInApi", self.server)
        api.calls.append((self.command, status))
        api.answered.append(time.monotonic())
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _route(self, *, query: bool) -> int | None:
        """The instance id the request names on a route its method takes, or None after the refusal is sent."""
        route = INSTANCE_ROUTE.match(self.path)
        if route is None or (route["query"] is not None) != query:
            self._reply(404, {"error": "no such route"})
            return None
        if self.headers.get("Authorization") != f"Bearer {INSTANCE_KEY}":
            self._reply(401, {"error": "invalid key"})
            return None
        return int(route["instance"])

    def do_GET(self) -> None:
        api = cast("StandInApi", self.server)
        instance = self._route(query=True)
        if instance is None:
            return
        if instance != INSTANCE_ID:
            self._reply(200, {"instances": None})
            return
        api.gets += 1
        self._send(*api.answers.get(api.gets, (200, api.body or answering(api.record))))
        if api.gets == api.relabel_after_get:
            api.relabel()

    def do_DELETE(self) -> None:
        api = cast("StandInApi", self.server)
        self.rfile.read(int(self.headers.get("Content-Length") or 0))
        instance = self._route(query=False)
        if instance is None:
            return
        if instance != INSTANCE_ID:
            self._reply(404, {"error": "no such instance"})
            return
        if api.failing_destroys > 0:
            api.failing_destroys -= 1
            if api.relabel_on_failed_destroy:
                api.relabel()
            self._reply(500, {"error": "unavailable"})
            return
        api.destroys.append((self.headers.get("Authorization"), time.time()))
        self._reply(200, {"success": True})
        api.destroyed.set()

    @override
    def log_message(self, format: str, *args: object) -> None:
        """Requests are not logged."""


@pytest.fixture
def api() -> Iterator[StandInApi]:
    """The stand-in API, served from a thread for the test."""
    server = StandInApi()
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    thread.start()
    yield server
    server.shutdown()
    server.server_close()
    thread.join()


type Started = tuple[subprocess.Popen[bytes], Path]
# units: seconds. The guard's step toward the deadline and its retry after it, a minute on the box; the bounds of its
# calls and of each install try, longer than any of either takes here
GUARD_TEST_RETRY_S = 1
GUARD_TEST_CALL_S = 10
GUARD_TEST_INSTALL_S = 10
# units: seconds. How long a test waits for the guard to say what it did
GUARD_SAYS_S = 10.0


def wait_for(happened: Callable[[], bool]) -> bool:
    """Whether `happened` comes true within GUARD_SAYS_S."""
    end = time.monotonic() + GUARD_SAYS_S
    while not happened() and time.monotonic() < end:
        time.sleep(0.02)
    return happened()


def wait_for_line(log: Path, text: str) -> bool:
    """Whether the guard's log holds a line with `text` within GUARD_SAYS_S."""
    return wait_for(
        lambda: log.is_file() and any(text in line for line in log.read_text(encoding="utf-8").splitlines())
    )


# why: the programs the guard runs that are not its shell's builtins, taken from this machine, and of them the ones it
# installs on a box that lacks them
GUARD_TOOLS = ("sh", "date", "sleep", "curl", "jq")
INSTALLED = ("curl", "jq")


@dataclass(frozen=True, slots=True, kw_only=True)
class Packages:
    """The guard's box: the programs it lacks, and how many installs of them hang, then fail, before one works."""

    without: tuple[str, ...] = ()
    hangs: int = 0
    fails: int = 0


# why: a box with every program the guard runs
COMPLETE = Packages()


@pytest.fixture
def guard(tmp_path: Path, program: Path) -> Iterator[Callable[..., Started]]:
    """Starts the production guard script with sh in a session of its own, as the on-start does, and ends that
    session after the test, so no sleep it started outlives it. Its PATH is a tools folder of its own holding this
    machine's sh, date, sleep, curl and jq, coreutils' timeout or the stand-in where this machine has none, and the
    stand-in apt-get, so no guard reaches this machine's package manager. A test can leave curl and jq out, as on the
    box, and the stand-in apt-get installs them after the hung and failed installs `packages` names; a test may give
    a fractional `retry` only with its deadline passed, since the guard counts down in whole seconds. A machine without
    one of those programs fails the test by name, since the guard runs the real ones. It gives the guard's process and
    its log, and kills every process of the guard's session after the test."""
    started: list[subprocess.Popen[bytes]] = []
    script = tmp_path / "deadline-guard.sh"
    script.write_text(GUARD_SCRIPT, encoding="utf-8")
    found = {name: shutil.which(name) for name in GUARD_TOOLS}
    if missing := [name for name, path in found.items() if path is None]:
        pytest.fail(f"the guard's tests run this machine's {' and '.join(missing)}, which no folder on PATH holds")
    tools = tmp_path / "guard-tools"
    tools.mkdir()
    (tools / "timeout").symlink_to(shutil.which("timeout") or program)
    (tools / "apt-get").symlink_to(program)
    (tools / "apt-installs").write_text("\n".join(str(found[name]) for name in INSTALLED), encoding="utf-8")

    def start(
        deadline: int | str,
        api_url: str,
        *,
        key: str = INSTANCE_KEY,
        instance: str = str(INSTANCE_ID),
        packages: Packages = COMPLETE,
        retry: float = GUARD_TEST_RETRY_S,
        install_s: float = GUARD_TEST_INSTALL_S,
    ) -> Started:
        for name in GUARD_TOOLS:
            if name not in packages.without and not (tools / name).exists():
                (tools / name).symlink_to(str(found[name]))
        (tools / "apt-fails").write_text(str(packages.fails), encoding="utf-8")
        (tools / "apt-hangs").write_text(str(packages.hangs), encoding="utf-8")
        log = tmp_path / "deadline-guard.log"
        environment = {"PATH": str(tools), "CONTAINER_ID": instance, "CONTAINER_API_KEY": key}
        bounds = (str(retry), str(GUARD_TEST_CALL_S), str(install_s))
        argv = ("sh", str(script), str(deadline), GUARD_LABEL, api_url, *bounds, str(tmp_path / EXTENSION))
        with log.open("ab") as sink:
            process = subprocess.Popen(
                argv, env=environment, stdout=sink, stderr=subprocess.STDOUT, start_new_session=True
            )
        started.append(process)
        return process, log

    yield start
    for process in started:
        for group in session_groups(process.pid):
            # why: a group can end between the listing and the signal
            with suppress(ProcessLookupError, PermissionError):
                os.killpg(group, signal.SIGKILL)
        process.wait()


def session_groups(session: int) -> set[int]:
    """The process groups of the live processes in the session `session`, a guard's, whose install tries each run in a
    group of their own under timeout."""
    listing = subprocess.run(("ps", "-A", "-o", "pid=,pgid=,stat="), capture_output=True, text=True, check=True)
    groups: set[int] = set()
    for line in listing.stdout.splitlines():
        pid, group, state = line.split()
        # why: macOS's ps prints 0 for every session, so each process's session is read from the kernel, and a
        # process can end between the listing and that read
        with suppress(ProcessLookupError):
            if not state.startswith("Z") and os.getsid(int(pid)) == session:
                groups.add(int(group))
    return groups


@pytest.mark.model
@pytest.mark.assertion("DEVBOX-2")
def test_the_guard_destroys_its_box_with_the_instance_key_at_the_deadline(api, guard):
    """The guard arms once the instance's key reads the instance's record carrying the rental's label, then calls the
    destroy of that instance with that key at the deadline, not before. A guard that destroyed early would end a box
    in use, and one that never called would leave it billing after its session ended."""
    deadline = int(time.time()) + 1

    _, log = guard(deadline, api.url)
    called = api.destroyed.wait(timeout=10.0)

    assert called
    assert [key for key, _ in api.destroys] == [f"Bearer {INSTANCE_KEY}"]
    assert api.destroys[0][1] >= deadline
    assert guard_word(log.read_text(), instance_id=INSTANCE_ID, label=GUARD_LABEL, deadline=deadline)[0] is Guard.ARMED


@pytest.mark.model
@pytest.mark.assertion("DEVBOX-2")
@pytest.mark.parametrize(
    "record",
    [
        pytest.param({"id": INSTANCE_ID, "label": OTHER_GUARD_LABEL}, id="the-record-carries-another-label"),
        pytest.param({"id": 58020252, "label": GUARD_LABEL}, id="the-record-names-another-instance"),
        pytest.param(
            {"id": INSTANCE_ID, "label": OTHER_GUARD_LABEL, "env": {"label": GUARD_LABEL}},
            id="its-label-nested-in-another-field",
        ),
        pytest.param(
            {"id": INSTANCE_ID, "label": OTHER_GUARD_LABEL, 'x"label': GUARD_LABEL},
            id="its-label-after-an-escaped-quote-in-another-key",
        ),
        pytest.param(
            {"id": 58020252, "label": GUARD_LABEL, "machine": {"id": INSTANCE_ID}},
            id="its-id-nested-in-another-field",
        ),
    ],
)
def test_a_guard_whose_record_names_another_instance_or_label_never_arms(api, guard, record):
    """A guard whose record names another instance or carries another label in the instance object's own `id` and
    `label` says it is not armed, ends, and never calls a destroy, so keep reads its refusal and destroys the box
    itself, whatever the record holds elsewhere, since the rental's label or id nested in another field, or written
    after an escaped quote in another key, never stands in for the record's own. A guard that matched the text
    anywhere in the reply armed on such a record, so it would destroy a box another rental had taken over; one that
    said it armed for its deadline and then ended would leave a kept box that no guard ends."""
    api.record = record
    deadline = int(time.time())

    process, log = guard(deadline, api.url)
    process.wait(timeout=10.0)

    assert api.destroys == []
    assert (
        guard_word(log.read_text(), instance_id=INSTANCE_ID, label=GUARD_LABEL, deadline=deadline)[0] is Guard.REFUSED
    )


@pytest.mark.model
@pytest.mark.assertion("DEVBOX-2")
def test_a_guard_whose_instance_id_is_not_a_number_never_arms(api, guard):
    """A guard whose CONTAINER_ID is not a number, here one that would climb out of the instance's path, says it is
    not armed and ends before it calls the provider, since its id names no instance and would send its key elsewhere.
    A guard that went on would read some other path with the instance's key, or wait forever on a read that cannot
    parse."""
    deadline = int(time.time())

    process, log = guard(deadline, api.url, instance=f"{INSTANCE_ID}/../58020252")
    process.wait(timeout=10.0)

    assert api.calls == []
    assert (
        guard_word(log.read_text(), instance_id=INSTANCE_ID, label=GUARD_LABEL, deadline=deadline)[0] is Guard.REFUSED
    )


@pytest.mark.model
@pytest.mark.assertion("DEVBOX-2")
@pytest.mark.parametrize(
    "deadline",
    [
        pytest.param("36000000001793249280", id="past-the-shells-integer-arithmetic"),
        pytest.param("1793250000.0", id="a-fraction"),
        pytest.param("-1793250000", id="negative"),
        pytest.param("01793250000", id="a-leading-zero-the-shell-reads-as-octal"),
    ],
)
def test_a_guard_whose_deadline_is_not_a_time_it_can_count_down_to_never_arms(api, guard, deadline):
    """A guard given a deadline that is not a whole number of UTC epoch seconds its shell can count down to says it is
    not armed and ends before it calls the provider, and its log holds no armed line. It said it armed for such a
    deadline and then died on its first subtraction, so keep, reading that line, kept a box no guard would end."""
    process, log = guard(deadline, api.url)
    process.wait(timeout=10.0)

    text = log.read_text(encoding="utf-8")
    assert (api.calls, [line for line in text.splitlines() if GUARD_ARMED.match(line)]) == ([], [])
    assert guard_word(text, instance_id=INSTANCE_ID, label=GUARD_LABEL, deadline=DEADLINE)[0] is Guard.REFUSED


# why: the install the guard asks the box's apt-get for, as the stand-in writes its words
INSTALL = "install -y -qq --no-install-recommends curl jq"


def installs(tmp_path: Path) -> list[float]:
    """When the box's apt-get was asked for the install, on the monotonic clock, in order."""
    calls = tmp_path / "guard-tools" / "apt-calls"
    lines = calls.read_text(encoding="utf-8").splitlines() if calls.is_file() else []
    return [float(when) for when, words in (line.split(" ", 1) for line in lines) if words == INSTALL]


@pytest.mark.model
@pytest.mark.assertion("DEVBOX-2")
def test_a_guard_without_curl_or_jq_reaches_only_the_boxs_package_manager_and_never_the_api(tmp_path, api, guard):
    """A guard on a box without curl and jq, whose apt-get fails as with a mirror it cannot reach, asks the box's own
    apt-get for them, here the stand-in in its tools folder, never arms and never calls the provider's API. The guard's
    tests ran it on this machine's PATH, so on a test machine without jq it ran this machine's apt-get, as root an
    install."""
    deadline = int(time.time())

    _, log = guard(deadline, api.url, packages=Packages(without=INSTALLED, fails=100))
    asked = wait_for(lambda: installs(tmp_path) != [])

    assert (asked, api.calls) == (True, [])
    assert (
        guard_word(log.read_text(), instance_id=INSTANCE_ID, label=GUARD_LABEL, deadline=deadline)[0]
        is not Guard.ARMED
    )


@pytest.mark.model
@pytest.mark.assertion("DEVBOX-2")
def test_a_guard_whose_install_fails_asks_again_and_destroys_at_its_deadline(tmp_path, api, guard):
    """A guard on a box without curl and jq whose first install fails, as with a mirror it cannot reach while no keep
    is left to act on a refusal, says nothing armed, asks again GUARD_RETRY_S later, and once it has both arms for its
    deadline and destroys the box at it. It refused for good on the first failed install, so a box whose keep had
    ended stayed up, billing, with no guard to end it."""
    deadline = int(time.time()) + 1

    _, log = guard(deadline, api.url, packages=Packages(without=INSTALLED, fails=1))
    called = api.destroyed.wait(timeout=GUARD_SAYS_S)

    asked = installs(tmp_path)
    assert (called, len(asked)) == (True, 2)
    assert asked[1] - asked[0] >= GUARD_TEST_RETRY_S
    assert api.destroys[0][1] >= deadline
    assert guard_word(log.read_text(), instance_id=INSTANCE_ID, label=GUARD_LABEL, deadline=deadline)[0] is Guard.ARMED


@pytest.mark.model
@pytest.mark.assertion("DEVBOX-2")
@pytest.mark.parametrize(
    ("key", "body"),
    [
        pytest.param("another-instances-key", None, id="the-provider-refuses-its-key"),
        pytest.param(INSTANCE_KEY, answering({"id": 58020251.5, "label": GUARD_LABEL}), id="a-fractional-id"),
        pytest.param(INSTANCE_KEY, answering({"id": 58020251.0, "label": GUARD_LABEL}), id="an-id-with-a-fraction"),
        pytest.param(INSTANCE_KEY, answering({"id": str(INSTANCE_ID), "label": GUARD_LABEL}), id="an-id-in-a-string"),
        pytest.param(INSTANCE_KEY, answering(None), id="no-record"),
        pytest.param(INSTANCE_KEY, NOT_JSON[1], id="a-reply-that-is-not-json"),
        pytest.param(
            INSTANCE_KEY,
            answering({"id": INSTANCE_ID, "label": OTHER_GUARD_LABEL})
            + answering({"id": INSTANCE_ID, "label": GUARD_LABEL}),
            id="two-records-in-one-reply",
        ),
    ],
)
def test_a_guard_that_cannot_read_its_record_reads_it_again_and_never_arms(api, guard, key, body):
    """A guard whose read of the instance's record gets no answer, which is a refused key or a reply that is not one
    JSON record whose instance object has an integer id, says nothing armed, sends no destroy, though its deadline has
    passed, and reads the record again GUARD_RETRY_S later, since only a record that names another instance or label
    refuses it. A guard that matched text armed on a fractional id or the second of two records; one that ended there
    left a box with no guard to end it, and one that armed or destroyed would act on a box it never proved was this
    rental's."""
    api.body = body
    deadline = int(time.time())

    process, log = guard(deadline, api.url, key=key)
    read_again = wait_for(lambda: len(api.calls) >= 2)

    assert (read_again, process.poll(), api.destroys) == (True, None, [])
    assert api.answered[1] - api.answered[0] >= GUARD_TEST_RETRY_S
    assert (
        guard_word(log.read_text(), instance_id=INSTANCE_ID, label=GUARD_LABEL, deadline=deadline)[0] is Guard.SILENT
    )


def alive(pid: int) -> bool:
    """Whether the process `pid` runs, a zombie that has ended but not been reaped counting as ended."""
    state = subprocess.run(("ps", "-o", "stat=", "-p", str(pid)), capture_output=True, text=True, check=False).stdout
    return state.strip() != "" and not state.strip().startswith("Z")


@pytest.mark.model
@pytest.mark.assertion("DEVBOX-2")
def test_a_guard_whose_install_hangs_kills_the_whole_try_and_tries_again(tmp_path, api, guard):
    """A guard whose install hangs past the try's bound, its apt-get ignoring TERM under the shell that runs it, as a
    stuck apt-get can, has that whole try killed at the bound, the apt-get with it, and asks for the install again
    GUARD_RETRY_S later. A try bounded by TERM, -k or not, ended only the shell, so the apt-get ran on holding the
    package manager's locks, and with no bound at all the guard waited on it, so no one enforced the deadline."""
    packages = Packages(without=INSTALLED, hangs=1)

    guard(int(time.time()), api.url, packages=packages, retry=0.3, install_s=1)
    asked = wait_for(lambda: len(installs(tmp_path)) >= 2)

    hung = int((tmp_path / "guard-tools" / "apt-hung").read_text(encoding="utf-8"))
    assert (asked, alive(hung)) == (True, False)


@pytest.mark.model
@pytest.mark.assertion("DEVBOX-2")
@pytest.mark.parametrize(
    "first",
    [
        pytest.param(UNAVAILABLE, id="the-api-unavailable"),
        pytest.param(NOT_JSON, id="a-reply-that-is-not-json"),
        pytest.param((200, answering({"id": INSTANCE_ID})), id="a-record-without-its-label"),
        pytest.param((200, answering({"id": INSTANCE_ID, "label": None})), id="a-null-label"),
        pytest.param((200, answering({"id": INSTANCE_ID, "label": {"name": GUARD_LABEL}})), id="a-label-in-an-object"),
    ],
)
def test_a_guard_whose_first_read_fails_arms_and_destroys_at_its_deadline(api, guard, first):
    """A guard whose first read of the instance's record fails, as when the container restarts while the provider's
    API is down or a proxy answers for it, or answers with a record whose label is missing, null or not a string, and
    no keep is left to act on a refusal, reads the record again GUARD_RETRY_S later, arms for the deadline the on-start
    gave it, and destroys the box at that deadline once a read has shown the box is the rental's. It refused for good
    on that first failure, and took a record without a string label for another rental's, so after a restart no one
    enforced the deadline."""
    api.program(answers={1: first})
    deadline = int(time.time()) + 1

    _, log = guard(deadline, api.url)
    called = api.destroyed.wait(timeout=10.0)

    assert called
    assert api.calls == [("GET", first[0]), ("GET", 200), ("GET", 200), ("DELETE", 200)]
    assert api.answered[1] - api.answered[0] >= GUARD_TEST_RETRY_S
    assert api.destroys[0][1] >= deadline
    assert guard_word(log.read_text(), instance_id=INSTANCE_ID, label=GUARD_LABEL, deadline=deadline)[0] is Guard.ARMED


@pytest.mark.model
@pytest.mark.assertion("DEVBOX-2")
@pytest.mark.parametrize(
    ("fault", "until", "calls"),
    [
        pytest.param(
            {"relabel_after_get": 1},
            "another instance or label",
            [("GET", 200), ("GET", 200)],
            id="relabelled-after-it-armed",
        ),
        pytest.param(
            {"failing_destroys": 1, "relabel_on_failed_destroy": True},
            "another instance or label",
            [("GET", 200), ("GET", 200), ("DELETE", 500), ("GET", 200)],
            id="relabelled-between-two-destroys",
        ),
        pytest.param(
            {"answers": {2: UNAVAILABLE}},
            "took the destroy",
            [("GET", 200), ("GET", 503), ("GET", 200), ("DELETE", 200)],
            id="unreadable-at-the-deadline",
        ),
    ],
)
def test_the_guard_reads_its_label_again_before_each_destroy(api, guard, fault, until, calls):
    """Past the deadline the guard reads the instance's record again before every destroy and sends one only when that
    record still carries the rental's whole label: a box relabelled after the guard armed, or between a failed destroy
    and its retry, is never destroyed, and a record it cannot read is read again rather than taken as the rental's.
    The guard destroyed on the ownership it read at arming, so it would end a box someone had taken over since."""
    api.program(**fault)

    _, log = guard(int(time.time()), api.url)
    said = wait_for_line(log, until)

    assert said
    assert api.calls == calls


@pytest.mark.unit
@pytest.mark.assertion("DEVBOX-2")
def test_the_kept_boxes_on_start_fits_the_providers_limit():
    """The kept box's on-start, the rental's key installed with its owner repaired and then the guard started, fits
    vast's 4048 characters at an ed25519 key's length. One over the limit is refused before the create, so a guard that
    grew past it would leave keep unable to rent."""
    onstart = rental_onstart(f"ssh-ed25519 {'A' * 68} {GUARD_LABEL}", guard_start(GUARD_LABEL, DEADLINE))

    assert len(onstart) <= ONSTART_LIMIT


@pytest.mark.model
@pytest.mark.assertion("DEVBOX-15")
@pytest.mark.parametrize(
    ("moved_s", "said", "counts_to_s"),
    [
        pytest.param(100, " extended: instance", 100, id="a-later-time-moves-the-deadline"),
        pytest.param(-1, " not extended: ", 0, id="an-earlier-time-changes-nothing"),
    ],
)
def test_a_running_guard_takes_a_later_time_its_extension_file_gives_as_its_deadline(
    tmp_path, api, guard, moved_s, said, counts_to_s
):
    """A guard given a later time in its extension file once it armed says it extended and counts down to that time,
    the one it destroys at, so an extended box keeps one guard and lives to its new deadline; a time not later than
    its deadline is said and changes nothing, so no write can bring a box's end forward. A guard that ignored the file
    would destroy an extended box at its first deadline, and its records with it."""
    deadline = int(time.time()) + 100

    _, log = guard(deadline, api.url)
    armed = wait_for_line(log, " armed: ")
    (tmp_path / EXTENSION).write_text(f"{deadline + moved_s}\n", encoding="utf-8")
    answered = wait_for_line(log, said)

    word = guard_word(log.read_text(), instance_id=INSTANCE_ID, label=GUARD_LABEL, deadline=deadline + counts_to_s)
    assert (armed, answered, word[0], api.destroys) == (True, True, Guard.ARMED, [])


@pytest.mark.model
@pytest.mark.assertion("DEVBOX-15")
def test_a_restarted_guard_arms_at_the_time_its_extension_file_gives(tmp_path, api, guard):
    """A box that restarts runs its on-start again, which starts the guard with the rental's first deadline; the guard
    reads its extension file before it arms, so it arms for the extended deadline, the one it destroys at. One that
    armed at the first deadline would end an extended box early, or at once when that deadline had passed."""
    first = int(time.time())
    (tmp_path / EXTENSION).write_text(f"{first + 100}\n", encoding="utf-8")

    _, log = guard(first, api.url)
    armed = wait_for_line(log, " armed: ")

    word = guard_word(log.read_text(), instance_id=INSTANCE_ID, label=GUARD_LABEL, deadline=first + 100)
    assert (armed, word[0], api.destroys) == (True, Guard.ARMED, [])


# why: a kept box's deadline far enough ahead that extend never finds it passed, its create an hour before, and the
# deadline an extension of one hour asks for; at 1.00 USD/h and 10 GB at 0.005 USD/GB the box then costs 2 h x 1.00 +
# 10 x 0.005 = 2.05 USD in all. A box that downloads 20 GB an hour downloads 20 GB more in the added hour, so 30 GB
# and 2 h x 1.00 + 30 x 0.005 = 2.15 USD; one that has uploaded 5 GB at 0.01 USD/GB and uploads 10 GB an hour uploads
# 15 GB by then, 0.15 USD more
HOURLY_UPLOAD = {"usd_per_upload_gb": 0.01, "upload_gb": 5.0, "upload_gb_per_hour": 10.0}
KEPT_UNTIL = 2_000_000_000
KEPT_LATER = 2_000_003_600
KEPT_ARMED = ARMED.replace(str(DEADLINE), str(KEPT_UNTIL))
# why: the provider's record of the kept box an extension reads, its host's rental of the machine ending a day after
# the extended deadline
KEPT_HOSTED = KEPT_RUNNING | {"end_date": KEPT_LATER + 86_400}
# why: an earlier extend's ask the guard never confirmed, to KEPT_LATER and to an hour past it, as its record keeps it
ASKED_LATER = {"from": KEPT_UNTIL, "to": KEPT_LATER, "max_usd": 2.5, "asked_utc": KEPT_UNTIL - 600}
ASKED_LATEST = ASKED_LATER | {"to": KEPT_LATER + 3600, "max_usd": 3.5}


def kept_folder(folder: Path, cli: Path, **changes: object) -> Path:
    """A kept box's run folder holding its record as keep writes it, until KEPT_UNTIL, with `changes`."""
    run_dir = folder / "run"
    run_dir.mkdir()
    record = {"kind": "kept", "state": "kept", "label": GUARD_LABEL, "instance": INSTANCE_ID, "vastai": str(cli)}
    record |= {"deadline": KEPT_UNTIL, "created_utc": KEPT_UNTIL - 3600, "max_usd": 1.2}
    record |= {"usd_per_hour": 1.0, "usd_per_download_gb": 0.005, "download_gb": 10.0} | changes
    (run_dir / "rental.json").write_text(json.dumps(record), encoding="utf-8")
    return run_dir


def extended(run_dir: Path, max_usd: float) -> int:
    """extend's exit status for one hour more under `max_usd`, with the run folder held as the command holds it."""
    return extend.extend_held(argparse.Namespace(hours=1.0, max_usd=max_usd, vastai=None), run_dir)


@pytest.mark.model
@pytest.mark.assertion("DEVBOX-15")
@pytest.mark.parametrize(
    ("changes", "guard_log", "outcome"),
    [
        pytest.param(
            {},
            f"{KEPT_ARMED}\n{EXTENDED.replace(str(DEADLINE), str(KEPT_LATER))}",
            (0, KEPT_LATER, 1, False, 30.0, 15.0),
            id="the-guard-says-it-extended",
        ),
        pytest.param({}, KEPT_ARMED, (3, KEPT_UNTIL, 0, True, 10.0, 5.0), id="the-guard-keeps-its-deadline"),
        pytest.param(
            {"extending": ASKED_LATER},
            f"{KEPT_ARMED}\n{EXTENDED.replace(str(DEADLINE), str(KEPT_LATER))}",
            (0, KEPT_LATER, 1, False, 30.0, 15.0),
            id="a-rerun-of-an-unconfirmed-extension",
        ),
    ],
)
def test_extend_moves_the_records_deadline_only_once_the_guard_says_it_moved(
    tmp_path, stand_in, stand_in_box, changes, guard_log, outcome
):
    """extend moves the record's deadline only once the guard says it destroys the box at the new one, and records the
    extension, with its hourly download and upload over the added hour; a guard that doesn't say so leaves the
    record's deadline and transfers as they were and keeps the extension as asked, since the guard may still read it.
    A rerun that asks the instant an unconfirmed extension asked moves it as the first ask would have. The outcome is
    the exit status, the record's deadline, the extensions it holds, whether it keeps one as asked and its download
    and upload in GB. A record moved without the guard's word would claim hours the box may never get, and execs would
    then run into a destroy; one whose transfers stayed put would price the next extension short; a refused rerun
    would leave no way to confirm an extension the guard took."""
    stand_in_box.write_text(guard_log, encoding="utf-8")
    cli = stand_in(tmp_path / "cli", [KEPT_HOSTED])
    run_dir = kept_folder(tmp_path, cli.folder / "vastai", download_gb_per_hour=20.0, **HOURLY_UPLOAD, **changes)

    status = extended(run_dir, 2.5)

    record = json.loads((run_dir / "rental.json").read_text(encoding="utf-8"))
    moved = (status, record["deadline"], len(record.get("extensions", [])), "extending" in record)
    assert (*moved, record["download_gb"], record["upload_gb"]) == outcome


@pytest.mark.model
@pytest.mark.assertion("DEVBOX-15")
@pytest.mark.parametrize(
    ("left", "outcome"),
    [(60.0, (Guard.ARMED, True)), (-1.0, (Guard.UNREAD, False))],
    ids=["reads-drop-until-the-third-answers", "the-rentals-deadline-passed"],
)
def test_the_guards_extension_is_asked_until_a_read_answers_and_never_past_the_deadline(
    tmp_path, stand_in_box, left, outcome
):
    """The guard's word is asked for again after every read that drops, until one answers within the wait, here the
    third, and an extension the guard took then reads as moved; asked once the rental's deadline has passed, the
    extension makes no call of the box and is unread. The outcome is the word and whether a call's output came home.
    Asking only once more said a guard that moved had not, and left the record's deadline an hour short of the box's;
    asked with no time left, the extension still made its call and wrote a later deadline to a box being ended."""
    stand_in_box.write_text(f"{KEPT_ARMED}\n{EXTENDED.replace(str(DEADLINE), str(KEPT_LATER))}", encoding="utf-8")
    stand_in_box.with_name("read-drops").write_text("2", encoding="utf-8")
    log, box = tmp_path / "guard.log", Box(host="127.0.0.1", port=2222, run_dir=tmp_path)

    word, _ = extend_guard(
        box, log, instance_id=INSTANCE_ID, label=GUARD_LABEL, later=KEPT_LATER, left_s=lambda: left, poll_s=0.05
    )

    assert (word, log.is_file()) == outcome


@pytest.mark.model
@pytest.mark.assertion("DEVBOX-15")
@pytest.mark.parametrize(
    ("changes", "listed", "max_usd", "match"),
    [
        pytest.param({"deadline": 1_700_000_000}, {}, 2.5, "has passed", id="a-passed-deadline"),
        pytest.param({}, {}, 2.0, "about 2.05 USD", id="a-spend-over-the-new-ceiling"),
        pytest.param(
            {"download_gb_per_hour": 20.0}, {}, 2.1, "about 2.15 USD", id="an-hourly-download-over-the-new-ceiling"
        ),
        pytest.param(HOURLY_UPLOAD, {}, 2.15, "about 2.20 USD", id="an-hourly-upload-over-the-new-ceiling"),
        pytest.param({"upload_gb_per_hour": 10.0}, {}, 2.5, "usd_per_upload_gb", id="an-upload-with-no-price"),
        pytest.param({"download_gb_per_hour": -1.0}, {}, 2.5, "download_gb_per_hour", id="a-negative-rate"),
        pytest.param(
            {"usd_per_download_gb": 0.0, "download_gb": 1.7e308, "download_gb_per_hour": 1.7e308},
            {},
            2.5,
            "about nan USD",
            id="a-download-that-overflows",
        ),
        pytest.param({}, {"end_date": KEPT_LATER - 1}, 2.5, "rental of the machine ends", id="a-host-that-ends-first"),
        pytest.param({}, {"end_date": None}, 2.5, "gives no end", id="a-host-whose-end-vast-doesnt-give"),
        pytest.param({"extending": ASKED_LATEST}, {}, 2.5, "--hours 2 or more", id="before-an-unconfirmed-extension"),
    ],
)
def test_extend_refuses_before_it_asks_the_guard(tmp_path, stand_in, stand_in_box, changes, listed, max_usd, match):
    """extend refuses a deadline that has passed, since the guard is destroying the box, a spend to the new deadline
    over the new ceiling, its hourly download and upload over the added hour included, a spend that overflows, an
    upload with no price, a negative hourly rate, a host whose own rental of the machine ends first or whose end
    vast's record doesn't give, since the host stops the box then and its storage keeps billing, and an instant
    earlier than an unconfirmed extension's, since the guard may already destroy the box at that one; each before the
    record's ask changes. Overwriting the unconfirmed ask would leave the record naming an end earlier than the one
    the guard may hold, and the box billing past it."""
    stand_in_box.write_text(KEPT_ARMED, encoding="utf-8")
    cli = stand_in(tmp_path / "cli", [KEPT_HOSTED | listed])
    run_dir = kept_folder(tmp_path, cli.folder / "vastai", **changes)

    with pytest.raises(PreconditionError, match=match):
        extended(run_dir, max_usd)

    assert json.loads((run_dir / "rental.json").read_text(encoding="utf-8")).get("extending") == changes.get(
        "extending"
    )


@pytest.mark.model
@pytest.mark.assertion("DEVBOX-15")
def test_extend_asks_vast_nothing_past_the_boxs_deadline(tmp_path, stand_in, stand_in_box):
    """A kept box whose deadline is a second away while vast takes 3 s to show it: extend's read of it is cut at the
    deadline and the command fails before the record says any extension was asked. Reads bounded by their own 120 s
    alone would run past the deadline, after which extend records an extension and writes it to a box whose guard is
    destroying it."""
    stand_in_box.write_text(KEPT_ARMED, encoding="utf-8")
    cli = stand_in(tmp_path / "cli", [KEPT_HOSTED | {"show_s": 3.0}])
    ends = time.time() + 1.0
    run_dir = kept_folder(tmp_path, cli.folder / "vastai", deadline=ends, created_utc=ends - 3600)

    with pytest.raises(VastError, match="no answer within"):
        extended(run_dir, 2.5)

    assert "extending" not in json.loads((run_dir / "rental.json").read_text(encoding="utf-8"))
