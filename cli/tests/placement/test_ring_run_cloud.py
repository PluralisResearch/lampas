"""`tools/ring-run` and a session's setup on a ring of vast, AWS and GCP boxes (RINGRUN-12): placement's fake boxes and
stand-in vast CLI (`conftest.py`, `stand_in.py`) with the stand-in AWS CLI and gcloud (`aws_stand_in.py`,
`gcp_stand_in.py`), the body made an AWS box and the tail a GCP VM (`FakeNet.on_clouds`), each still reached at its
fake box's ssh. Every owner read, copy and release is the launcher's and placement's own code.
"""

import dataclasses
import json
import os
import threading
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path
from typing import Any

import msgspec
import pytest
from msgspec import structs

from pluralis.cli import ring_run
from pluralis.cli.box import KEY_FILE
from pluralis.cli.mailbox import (
    ARCHIVE_SUFFIX,
    CLOSE,
    CLOSED,
    START,
    STARTED,
    CloseAsk,
    Closed,
    StartAsk,
    Started,
    write_answer,
)
from pluralis.cli.placement import records
from pluralis.cli.plan import write_plan
from pluralis.cli.ring_cut import HEAD, TAIL
from pluralis.cli.ring_setup import MAILBOX, OUT
from pluralis.cli.vast import Vast
from pluralis.engine.plugins.mimo_v2.config import MIMO_V2_TINY_ID

NAMES = ("b1", "b2", "b3")
# units: seconds a box whose owner its provider couldn't show is read again for, REREAD_S apart, before a step refuses
# it, where a real read may take two minutes and paces its reads from 5 s
UNREAD_S, REREAD_S = 0.2, 0.05


def serve(place_dir: Path, tmp_path: Path, *, unread_s: float = UNREAD_S) -> int:
    """The launcher on the placement in `place_dir` with work that leaves the folders a real setup leaves and a driver
    that serves one request line, its gate one connect a hop, its listings no pause apart, and an owner a box's
    provider couldn't show read again for `unread_s`."""
    run_dir = tmp_path / "ring"
    run_dir.mkdir()
    (run_dir / "commit.bundle").write_bytes(b"bundle")
    (tmp_path / "workload.jsonl").write_text('{"id": "r1"}\n', encoding="utf-8")
    driver = 'mkdir -p ring/out/main; echo \'{"id": "r1"}\' > ring/out/main/requests.jsonl'
    work = ring_run.Work(setup="mkdir -p ring/mailbox ring/out", driver=driver, workload=tmp_path / "workload.jsonl")
    placed = ring_run.placed_ring(place_dir)
    boxes = {
        role: dataclasses.replace(
            ring_box, box=dataclasses.replace(ring_box.box, unread_s=unread_s, backoff_s=lambda _: REREAD_S)
        )
        for role, ring_box in placed.boxes.items()
    }
    shortened = dataclasses.replace(placed, boxes=boxes)
    return ring_run.serve_and_release(shortened, run_dir, work, "vastai", gate_connects=1, pause_s=0.0)


def listed(vast: Path) -> list[int]:
    """The ids the stand-in vast lists."""
    return sorted(row["id"] for row in json.loads((vast / "instances.json").read_text()))


# why: the ring's cloud boxes as `conftest.FakeNet.on_clouds` makes them, the body on AWS and the tail on GCP: each
# one's port id, and its record in its stand-in's state
AWS_ID, GCP_ID = "aws:us-east-1:i-0000000000000000b", "gcp:us-east4-c:4000000000000000003"
AWS_BOX, GCP_VM = ("instances", "i-0000000000000000b"), ("vms", "4000000000000000003")
# why: what every call answers once its login lapses, then once the network cuts it: gcloud's refresh of its token,
# which gives the same advice to log in, and AWS's endpoint, which exits 255 as a lapse does
AWS_LAPSED = (255, "Error when retrieving token from sso: Token has expired and refresh failed")
GCP_LAPSED = (1, "ERROR: (gcloud.compute.instances.list) Reauthentication failed.")
AWS_CUT = (255, 'Could not connect to the endpoint URL: "https://ec2.us-east-1.amazonaws.com/"')
GCP_CUT = (
    1,
    (
        "ERROR: (gcloud.compute.instances.list) There was a problem refreshing your current auth tokens: "
        "HTTPSConnectionPool(host='oauth2.googleapis.com', port=443): Max retries exceeded with url: /token. Please "
        "run: $ gcloud auth login to obtain new credentials."
    ),
)
# why: each provider's lapse as the run says it, the start of the warn line and the lines after it
GCP_LOGIN, AWS_LOGIN = "gcp's login for the configuration example", "aws's login for the profile example-agent"
GCP_RENEW, AWS_RENEW = "gcloud auth login --configuration=example", "aws sso login --profile example-agent"
UNREADABLE = "its owner could not be read"


def said(out: str) -> list[str]:
    """The run's lines on stdout without their times."""
    return [line.partition(" ")[2] for line in out.splitlines()]


def warned(lines: list[str]) -> int:
    """How many warn lines the run said."""
    return sum(line.startswith("warn ") for line in lines)


def changed(home: Path, where: tuple[str, ...], value: object) -> None:
    """The stand-in cloud in `home` with its state's field at `where` set to `value`, as another owner's change leaves
    it, or, for `where` ("faults",), the calls `value` names failing, as a lapsed login fails them."""
    if where == ("faults",):
        (home / "faults.json").write_text(json.dumps(value), encoding="utf-8")
        return
    state = json.loads((home / "state.json").read_text())
    held = state
    for key in where[:-1]:
        held = held[key]
    held[where[-1]] = value
    (home / "state.json").write_text(json.dumps(state), encoding="utf-8")


def alive(aws: Path, gcp: Path) -> dict[str, bool]:
    """Whether the stand-in clouds still hold the ring's AWS box running and its GCP VM."""
    box = json.loads((aws / "state.json").read_text())["instances"][AWS_BOX[1]]
    vms = json.loads((gcp / "state.json").read_text())["vms"]
    return {"aws": box["state"] == "running", "gcp": GCP_VM[1] in vms}


@pytest.mark.model
@pytest.mark.assertion("RINGRUN-12")
@pytest.mark.parametrize(
    ("cloud", "change", "kept", "warns"),
    [
        pytest.param(
            "aws",
            ((*AWS_BOX, "tags", "Name"), "teammate-train-1"),
            {"body-1": f"{AWS_ID}: its Name tag reads 'teammate-train-1', not 'erfan-place-0a1b2c3d-2'"},
            0,
            id="aws-box-renamed",
        ),
        pytest.param(
            "aws",
            ((*AWS_BOX, "tags", "Owner"), "teammate"),
            {"body-1": f"{AWS_ID}: its Owner tag reads 'teammate', not 'erfan'"},
            0,
            id="aws-box-of-another-owner",
        ),
        pytest.param(
            "gcp",
            ((*GCP_VM, "name"), "teammate-train-2"),
            {"tail": f"{GCP_ID}: its name reads 'teammate-train-2', not 'erfan-place-0a1b2c3d-3'"},
            0,
            id="gcp-vm-renamed",
        ),
        pytest.param(
            "gcp",
            ((*GCP_VM, "labels", "createdby"), "teammate"),
            {"tail": f"{GCP_ID}: its createdby label reads 'teammate', not 'erfan'"},
            0,
            id="gcp-vm-of-another-owner",
        ),
        pytest.param(
            "aws",
            (("faults",), {"*": AWS_LAPSED}),
            {
                "body-1": f"{AWS_ID}: {UNREADABLE}: aws ec2 describe-instances: {AWS_LOGIN} has lapsed; renew it with "
                f"{AWS_RENEW} (exit 255: {AWS_LAPSED[1]})"
            },
            1,
            id="aws-login-lapsed",
        ),
        pytest.param(
            "gcp",
            (("faults",), {"*": GCP_LAPSED}),
            {
                "tail": f"{GCP_ID}: {UNREADABLE}: gcloud compute instances list: {GCP_LOGIN} has lapsed; renew it "
                f"with {GCP_RENEW} (exit 1: {GCP_LAPSED[1]})"
            },
            1,
            id="gcp-login-lapsed",
        ),
        pytest.param(
            "aws",
            (("faults",), {"*": AWS_CUT}),
            {"body-1": f"{AWS_ID}: {UNREADABLE}: aws ec2 describe-instances: exit 255: {AWS_CUT[1]}"},
            0,
            id="aws-endpoint-unreachable",
        ),
        pytest.param(
            "gcp",
            (("faults",), {"*": GCP_CUT}),
            {"tail": f"{GCP_ID}: {UNREADABLE}: gcloud compute instances list: exit 1: {GCP_CUT[1]}"},
            0,
            id="gcp-token-refresh-cut",
        ),
    ],
)
def test_a_cloud_box_not_this_runs_or_whose_owner_cannot_be_read_gets_no_command_and_stays(  # noqa: PLR0913, PLR0917  # why: five fixtures and a row's four columns
    fake_net, aws_account, gcp_project, tmp_path, capsys, cloud, change, kept, warns
):
    """The ring's body is an AWS box and its tail a GCP VM, beside a vast head. Once the placement is read, the cloud
    box's name or owner reads as another's at its provider, or every call of the provider fails, its login lapsed or
    its network cut, for as long as the box's owner is read again: no box is gated or set up, the teardown sends that
    box no command and keeps it by name with the reason its provider gave, a lapse's login and the command that renews
    it first, and the other two are released, exit 3; a lapse is warned of once, a cut network never. A launcher that
    skipped a cloud box's owner, or read it through vast, would run commands as root on another owner's machine or
    destroy it; one that took a cut network for a lapse would send the operator to log in when no login fixes it."""
    net = fake_net(list(NAMES))
    vast = tmp_path / "vast"
    place_dir = net.placed(vast, clouds=net.on_clouds(aws_account, gcp_project))
    changed({"aws": aws_account, "gcp": gcp_project}[cloud], *change)

    status = serve(place_dir, tmp_path)
    record = json.loads((tmp_path / "ring" / "ring.json").read_text())

    assert (status, record["kept"], listed(vast), warned(said(capsys.readouterr().out))) == (3, kept, [5555], warns)
    assert alive(aws_account, gcp_project) == {"aws": cloud == "aws", "gcp": cloud == "gcp"}
    assert not (place_dir / records.GATES).exists()
    assert [name for name, home in net.homes.items() if (home / "ring").exists()] == []


# why: the variable the stand-in trace and ssh read this machine's address from (`conftest.OPERATOR_VARIABLE`), and the
# address it leaves from at the seed, which the vast boxes share, and once it has moved to another network
OPERATOR, AT_SEED, MOVED = "STAND_IN_OPERATOR", "127.0.0.1", "192.0.2.77"


# units: seconds between looks at the boxes' homes for their setup's mark, under the tens of milliseconds the tail's
# owner read takes between the last setup and the driver's first send
WATCH_S = 0.005


@pytest.fixture
def moves_after_setup(monkeypatch: pytest.MonkeyPatch) -> Iterator[Callable[[Iterable[Path], str], None]]:
    """Moves this machine's address to the one given once every box home given holds its setup's mark, `ring/out`, as
    a laptop's network changes partway through a run: after the gate admitted the address it left and the setup reached
    every box from it, before the driver's first send. The watch ends with the test, before `monkeypatch` puts the
    address back."""
    stop = threading.Event()
    watches: list[threading.Thread] = []

    def move(homes: Iterable[Path], address: str) -> None:
        marks = [home / "ring" / "out" for home in homes]

        def watch() -> None:
            while not stop.wait(WATCH_S):
                if all(mark.is_dir() for mark in marks):
                    os.environ[OPERATOR] = address
                    return

        watches.append(threading.Thread(target=watch, daemon=True))
        watches[-1].start()

    yield move
    stop.set()
    for watch in watches:
        watch.join()


@pytest.mark.model
@pytest.mark.assertion("RINGRUN-12")
@pytest.mark.parametrize(
    ("address", "later"),
    [(AT_SEED, AT_SEED), (MOVED, MOVED), (AT_SEED, MOVED)],
    ids=["at-the-vast-boxes-address", "moved-since-the-seed", "moved-partway-through-the-run"],
)
def test_a_run_reaches_its_cloud_boxes_from_wherever_this_machine_is_now(  # noqa: PLR0913, PLR0917  # why: six fixtures and a row's two columns
    fake_net, aws_account, gcp_project, tmp_path, monkeypatch, moves_after_setup, address, later
):
    """The ring's body is an AWS box and its tail a GCP VM, whose rules admit this machine's ssh at 127.0.0.1, where it
    left from at the seed, and the vast head's address, the same 127.0.0.1; now it leaves from `address`, that one or
    192.0.2.77 on another network, and from `later` once every box is set up. The run gates and sets up every box,
    drives the tail, copies every record home and releases all three, exit 0. A step that took the operator's address
    from the rules would shut this machine's ssh at the run's first release while it shares a member's address, and
    one that never measured it again would reach no cloud box from the new network; either fails the gate and keeps
    both cloud boxes billing. A run that measured it only as each step began would reach neither cloud box once it
    moved partway through, so the driver's sends to the tail would fail until their bound ran out."""
    monkeypatch.setenv(OPERATOR, address)
    net = fake_net(list(NAMES))
    vast = tmp_path / "vast"
    place_dir = net.placed(vast, clouds=net.on_clouds(aws_account, gcp_project))
    moves_after_setup(net.homes.values(), later)

    status = serve(place_dir, tmp_path)

    assert (status, listed(vast), alive(aws_account, gcp_project)) == (0, [5555], {"aws": False, "gcp": False})


# units: seconds a box's unread owner is read again for while a lapsed login is renewed, far past the watch's renewal
# after two calls, so a loaded machine never ends the reads first
RENEW_S = 10.0


@pytest.fixture
def renewed() -> Iterator[Callable[[Path], None]]:
    """Ends every failing call of the stand-in cloud in the home given once its `calls.jsonl` holds two calls more than
    when asked, as the operator's renewal ends a lapsed login partway through a run: the first of the two failed whole,
    since a run calls one cloud one call at a time until its setup, and the second may fail or pass. Counting calls
    rather than seconds keeps the run's failed calls in place on any machine. The watch ends with the test."""
    stop = threading.Event()
    watches: list[threading.Thread] = []

    def renew(home: Path) -> None:
        calls = home / "calls.jsonl"
        before = len(calls.read_text().splitlines()) if calls.exists() else 0

        def watch() -> None:
            while not stop.wait(WATCH_S):
                if calls.exists() and len(calls.read_text().splitlines()) >= before + 2:
                    (home / "faults.json").unlink()
                    return

        watches.append(threading.Thread(target=watch, daemon=True))
        watches[-1].start()

    yield renew
    stop.set()
    for watch in watches:
        watch.join()


@pytest.mark.model
@pytest.mark.assertion("RINGRUN-12")
@pytest.mark.parametrize(
    ("cloud", "fault", "login", "renew"),
    [("aws", AWS_LAPSED, AWS_LOGIN, AWS_RENEW), ("gcp", GCP_LAPSED, GCP_LOGIN, GCP_RENEW)],
    ids=["the-aws-bodys-profile", "the-gcp-tails-configuration"],
)
def test_a_login_renewed_partway_through_a_run_is_said_lapsed_once_and_working_again_once(  # noqa: PLR0913, PLR0917  # why: six fixtures and a row's four columns
    fake_net, aws_account, gcp_project, tmp_path, capsys, renewed, cloud, fault, login, renew
):
    """Every call of the AWS body's or the GCP tail's provider fails as a lapsed login fails it once the run begins,
    and the login is renewed after two of them: the run says the lapse in one warn line, the command that renews it on
    the fix line under it, and once that it works again, then gates, sets up, drives and releases all three boxes,
    exit 0. A run that named no lapse would leave the operator a silent wait while the box can't be reached; one that
    said it at every failed read would flood the terminal, and one that never said the renewal took would leave the
    warning standing."""
    net = fake_net(list(NAMES))
    vast = tmp_path / "vast"
    place_dir = net.placed(vast, clouds=net.on_clouds(aws_account, gcp_project))
    home = {"aws": aws_account, "gcp": gcp_project}[cloud]
    changed(home, ("faults",), {"*": fault})
    renewed(home)

    status = serve(place_dir, tmp_path, unread_s=RENEW_S)
    lines = said(capsys.readouterr().out)
    warning = [line for line in lines if line.startswith(("warn ", "fix ", "login "))]

    assert (status, listed(vast), alive(aws_account, gcp_project)) == (0, [5555], {"aws": False, "gcp": False})
    assert (len(warning), warning[0].startswith(f"warn    {login} lapsed at "), warning[1:]) == (
        3,
        True,
        [f"fix     {renew}", f"login   {login} works again"],
    ), warning


# why: a kept box's line the teardown says, up to the commands that end it
AWS_STAYS = f"kept: the body-1 box (b2, instance {AWS_ID}), since copying its records back failed (scp exit 1)"
GCP_STAYS = f"kept: the tail box (b3, instance {GCP_ID}), since copying its records back failed (scp exit 1)"


@pytest.mark.model
@pytest.mark.assertion("RINGRUN-12")
@pytest.mark.parametrize(
    ("fails", "expected"),
    [
        ((), (0, [], {"head", "body-1", "tail"}, {"aws": False, "gcp": False})),
        (("b2",), (3, [AWS_STAYS], {"head", "tail"}, {"aws": True, "gcp": False})),
        (("b3",), (3, [GCP_STAYS], {"head", "body-1"}, {"aws": False, "gcp": True})),
    ],
    ids=["every-copy-proven", "the-aws-bodys-copy-fails", "the-gcp-tails-copy-fails"],
)
def test_the_teardown_command_on_vast_aws_and_gcp_boxes_releases_each_whose_records_are_proven_copied(
    fake_net, aws_account, gcp_project, tmp_path, capsys, fails, expected
):
    """A run of the tiny MiMo-V2, a model no stage of this command serves, began on a ring of a vast head, an AWS body
    and a GCP tail, each box holding a request line: `tools/ring-run teardown` reads each box's owner through its own
    provider, brings every record home proven, and releases the three through placement's release, the vast instance
    destroyed, the AWS box terminated and the GCP VM deleted, exit 0; a box whose copy fails stays running, named with
    its id, exit 3. A teardown that refused the probe-only session's model, or reached only vast boxes, would leave the
    cloud boxes billing, and one that released a box whose copy failed would lose its records. The model must stay
    outside the served models for this to test that; the first assert says when it no longer is."""
    assert MIMO_V2_TINY_ID in ring_run.PROBED - ring_run.MODELS
    net = fake_net(list(NAMES))
    vast = tmp_path / "vast"
    place_dir = net.placed(vast, model_id=MIMO_V2_TINY_ID, clouds=net.on_clouds(aws_account, gcp_project))
    run_dir = tmp_path / "ring"
    run_dir.mkdir()
    ring_run.begun(ring_run.placed_ring(place_dir, models=ring_run.PROBED), run_dir)
    for home in net.homes.values():
        (home / OUT / "main").mkdir(parents=True)
        (home / OUT / "main" / "requests.jsonl").write_text('{"id": "r1"}\n', encoding="utf-8")
    for name in fails:
        (net.homes[name] / "fetch-fails").touch()

    ended = ring_run.main(["teardown", "--place-dir", str(place_dir), "--run-dir", str(run_dir)], pause_s=0.0)
    said = [line.partition(" ")[2] for line in capsys.readouterr().out.splitlines() if " kept: " in line]
    stays = [line.partition("; ")[0] for line in said]
    copied = {path.parent.name for path in (run_dir / "results").glob("*/records.tar.gz")}

    assert (ended, stays, copied, alive(aws_account, gcp_project)) == expected
    assert listed(vast) == [5555]


def boot_keys(net: Any, place_dir: Path, names: tuple[str, ...]) -> dict[str, str]:
    """Each cloud box's root keys as its boot writes them, the public line of this machine's own key for it alone, by
    name."""
    lines = {name: (place_dir / "boxes" / name / f"{KEY_FILE}.pub").read_text().strip() for name in names}
    for name, line in lines.items():
        (net.homes[name] / ".ssh").mkdir()
        (net.homes[name] / ".ssh" / "authorized_keys").write_text(f"{line}\n", encoding="utf-8")
    return lines


def root_keys(net: Any, name: str) -> list[str]:
    """The lines of root's authorized_keys on box `name`."""
    return (net.homes[name] / ".ssh" / "authorized_keys").read_text().splitlines()


# why: the ring of a GCP head, an AWS body and a vast tail, so both cloud boxes are stages the tail's driver asks for
CLOUD_STAGES = ("b3", "b2", "b1")
RUN = "r1"
# why: the interpreter in each cloud stage's checkout: as `-m pluralis.engine` it writes an event record into its
# record folder and its ready line, then reads its input to its end, as a stage serves until its input ends; run any
# other way, as the box's sampler is, it exits at once
INTERPRETER = """#!/bin/sh
[ "$2" = pluralis.engine ] || exit 0
record='' previous=''
for word do [ "$previous" = --record-dir ] && record=$word; previous=$word; done
mkdir -p "$record" && echo '{}' > "$record/events.jsonl"
echo "ready 0a1b0a1b0a1b0a1b0a1b0a1b0a1b0a1b0a1b0a1b0a1b0a1b0a1b0a1b0a1b0a1b@127.0.0.1:1"
exec cat > /dev/null
"""


def homed(net: Any, placed: ring_run.Placed, run_dir: Path) -> Path:
    """The plan the run sends the tail, its mailbox, each stage's checkout and record folder under its own box's home
    rather than /root, which a test can't write, and each stage's checkout holding INTERPRETER: the mailbox."""
    plan = ring_run.plan_of(placed)
    homes = {role: net.homes[ring_box.candidate.name] for role, ring_box in placed.boxes.items()}
    roles = [role for role in placed.boxes if role != TAIL]
    for role in roles:
        python = homes[role] / "checkout" / ".venv" / "bin" / "python"
        python.parent.mkdir(parents=True)
        python.write_text(INTERPRETER, encoding="utf-8")
        python.chmod(0o755)
        (homes[role] / OUT / role).mkdir(parents=True)
    stages = tuple(
        structs.replace(stage, checkout=str(homes[role] / "checkout"), record_dir=str(homes[role] / OUT / role))
        for role, stage in zip(roles, plan.stages, strict=True)
    )
    mailbox = homes[TAIL] / MAILBOX
    (mailbox / RUN).mkdir(parents=True)
    write_plan(structs.replace(plan, mailbox=str(mailbox), stages=stages), run_dir / "plan.json")
    return mailbox


@pytest.mark.model
@pytest.mark.assertion("RINGRUN-12")
def test_a_runs_cloud_stages_start_and_stop_over_their_own_keys_and_keep_their_root_keys(
    fake_net, aws_account, gcp_project, tmp_path
):
    """A ring of a GCP head, an AWS body and a vast tail, each cloud box's root keys holding this machine's line for
    it, and the run's laptop answering the tail's driver as it asks for the stages and then their close: both cloud
    stages start at the addresses they gave, both stop with their records copied home and sent to the tail, nothing is
    attached through vast's API, and each cloud stage's authorized_keys holds that one line. A launcher that refused
    cloud stages would start no stage there; one that added a line would give another box a way in as root, and one
    that rewrote the file would lock this machine out of the box."""
    net = fake_net(list(NAMES))
    vast = tmp_path / "vast"
    placed = ring_run.placed_ring(net.placed(vast, ring=CLOUD_STAGES, clouds=net.on_clouds(aws_account, gcp_project)))
    own = boot_keys(net, placed.place_dir, ("b2", "b3"))
    run_dir = tmp_path / "ring"
    run_dir.mkdir()
    folder = homed(net, placed, run_dir) / RUN
    launcher = ring_run.launcher_of(placed, run_dir, Vast(cli="vastai", deadline=placed.deadline), run_dir)

    write_answer(folder / START, StartAsk(run_id=RUN))
    launcher.tick()
    write_answer(folder / CLOSE, CloseAsk())
    launcher.tick()
    started = msgspec.json.decode((folder / STARTED).read_bytes(), type=Started)
    closed = msgspec.json.decode((folder / CLOSED).read_bytes(), type=Closed)
    sent = sorted(path.name for path in folder.iterdir() if path.suffix == ARCHIVE_SUFFIX)

    assert (len(started.addresses), started.refused, closed) == (2, None, Closed()), (started, closed)
    assert (sent, (vast / "attached").exists()) == ([f"body-1{ARCHIVE_SUFFIX}", f"{HEAD}{ARCHIVE_SUFFIX}"], False)
    assert {name: root_keys(net, name) for name in own} == {name: [line] for name, line in own.items()}


@pytest.mark.model
@pytest.mark.assertion("RINGRUN-12")
def test_a_run_whose_environment_names_no_gcp_project_is_refused_before_it_begins(
    fake_net, aws_account, gcp_project, tmp_path, capsys, monkeypatch
):
    """A run on a ring with AWS and GCP boxes under an environment with no GCP_PROJECT: exit 2 with the line naming the
    variable, no bundle made and every box left running. A run that began first would refuse at its first release or
    teardown, with no box preserved or released and every box billing on."""
    net = fake_net(list(NAMES))
    place_dir = net.placed(tmp_path / "vast", clouds=net.on_clouds(aws_account, gcp_project))
    run_dir = tmp_path / "ring"
    monkeypatch.delenv("GCP_PROJECT")

    status = ring_run.main(["run", "--workload", "w.jsonl", "--place-dir", str(place_dir), "--run-dir", str(run_dir)])

    assert (status, alive(aws_account, gcp_project), (run_dir / "commit.bundle").exists()) == (
        2,
        {"aws": True, "gcp": True},
        False,
    )
    assert "refused: no GCP project is set; set GCP_PROJECT" in capsys.readouterr().out
