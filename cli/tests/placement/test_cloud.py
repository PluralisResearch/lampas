"""Ring placement's seed, check and release with AWS and GCP boxes beside vast's: the stand-in vast CLI and boxes of
`conftest.py`, the stand-in AWS CLI of `tests/aws_stand_in.py` answering as an account that enforces the ownership rule
does, and the stand-in gcloud of `tests/gcp_stand_in.py` with its billing catalog answering as project example-project
does. The AWS box runs at 192.0.2.10 and the GCP box at 192.0.2.20, documentation addresses nothing answers on, since
the stand-in ssh reaches a box by its port alone.
"""

import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from pluralis.cli.aws import Aws
from pluralis.cli.box import COPY_TIMEOUT_S, SSH_SLACK_S
from pluralis.cli.placement import command, extensions, fleet, records, seed_records
from pluralis.cli.placement.cloud import AwsProvider
from pluralis.cli.placement.seed_records import Candidate
from pluralis.cli.up import unread_input

STAND_IN = Path(__file__).resolve().parents[3] / "tools" / "testing" / "tests" / "aws_stand_in.py"
AWS_ADDRESS = "192.0.2.10"
# units: USD, worked out by hand for the seed's one AWS box and three vast boxes over its guarded 1.183333 h (its hour
# and the guard's 660 s): the box 3.37452 an hour, 3.993182; its egress, 197,165-byte verify frames 8 times a second
# at 0.09 a GB, 0.604744; each vast box 0.1 an hour and its downloads at 0.001, 13.974 GB of image and setup and as
# many verify frames as it takes in, 6.719383 GB, 0.139027
AWS_USD = 3.993182 + 0.604744
SEED_USD = AWS_USD + 3 * 0.139027
TEAMMATE = {"state": "running", "tags": {"Owner": "teammate", "Name": "teammate-train-1"}, "token": "t"}
# why: a lapsed login's reply to the first read, over two lines of stderr, and the one line the seed refuses it in
LAPSED = (
    "\nError when retrieving token from sso: Token has expired and refresh failed\nthe session needs a new login\n"
)
LAPSED_REFUSAL = (
    "refused: aws sts get-caller-identity: aws's login for the profile example-agent has lapsed; renew it with aws "
    "sso login --profile example-agent (exit 255: Error when retrieving token from sso: Token has expired and refresh "
    "failed the session needs a new login); nothing was rented, so run the seed again"
)
# why: the account's refusal of a group's delete while something still holds it
HELD = (
    "An error occurred (DependencyViolation) when calling the DeleteSecurityGroup operation: resource has a dependent"
)
# why: what each of AWS's calls answers once its login lapses, or once its CLI is gone
UNREACHED = (
    "aws ec2 describe-instances: aws's login for the profile example-agent has lapsed; renew it with aws sso login "
    "--profile example-agent (exit 255: Error when retrieving token from sso: Token has expired and refresh failed "
    "the session needs a new login)"
)
GONE = "aws ec2 describe-instances: the AWS CLI /gone/aws does not run (No such file or directory)"
# why: the account's refusal of a box's terminate to a session not allowed it
DENIED = "An error occurred (UnauthorizedOperation) when calling the TerminateInstances operation: not authorized"
# why: a guard's word that it armed for c2's instance under another run's label, and the check's refusal of it; and
# the check's words on a box whose boot timer reads inactive, on a box ssh doesn't reach, and on c4's egress
OTHER = "it armed for instance 7002, label erfan-place-00000000-2, deadline 4070909460"
ANOTHER_RUN = (
    "2026-11-11T00:00:00Z armed: instance 7002 labelled erfan-place-00000000-2 destroys itself at 4070909460\n"
)
INACTIVE = "its deadline guard is not armed: its deadline timer is inactive, not active"
UNANSWERED = "the host check was refused: ssh, or python3 on the box, failed"
C4_EGRESS = f"egress 127.0.0.1 is not the public {AWS_ADDRESS}"


def image(image_id: str, created: str, **fields: str) -> dict[str, str]:
    """One image as describe-images lists it: Amazon's available x86_64 build of the Ubuntu 24.04 deep learning image
    the seed rents on, but for `fields`."""
    name = f"Deep Learning Base OSS Nvidia Driver GPU AMI (Ubuntu 24.04) {created[:10].replace('-', '')}"
    shown = {"Name": name, "OwnerAlias": "amazon", "State": "available", "Architecture": "x86_64"}
    return {"ImageId": image_id, "CreationDate": f"{created}T00:00:00.000Z"} | shown | fields


@pytest.fixture
def account(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The stand-in AWS account with a teammate's box running, us-east-1's prices, and two builds of the seed's image,
    the newer ami-0new, beside four newer images it must pass over: an arm64 build, a marketplace seller's copy,
    another distribution's build and one still pending."""
    home = tmp_path / "aws-home"
    home.mkdir()
    images = [
        image("ami-0old", "2026-10-01"),
        image("ami-0new", "2026-11-01"),
        image("ami-0arm", "2026-11-05", Architecture="arm64"),
        image("ami-0seller", "2026-11-05", OwnerAlias="aws-marketplace"),
        image("ami-0al2023", "2026-11-05", Name="Deep Learning Base OSS Nvidia Driver GPU AMI (Amazon Linux 2023) 1"),
        image("ami-0pending", "2026-11-05", State="pending"),
    ]
    state = {
        "instances": {"i-0000000000000ff00": TEAMMATE},
        "schedules": {},
        "prices": {"instance:us-east-1": "3.36312", "gp3:us-east-1": "0.073"},
        "images": images,
    }
    (home / "state.json").write_text(json.dumps(state))
    (home / "aws").write_text(f"#!{sys.executable}\n" + STAND_IN.read_text())
    (home / "aws").chmod(0o755)
    monkeypatch.setenv("STAND_IN_AWS", str(home))
    monkeypatch.setenv("STAND_IN_AWS_ADDRESS", AWS_ADDRESS)
    return home


def vast_offers(
    candidates: dict[str, Candidate], vast: Path, stopped: str, destroy_fails: str = "", usd_per_upload_gb: float = 0.0
) -> None:
    """One RTX 3060 offer a fake box, each on its own host and /24 in one metro, uploading at `usd_per_upload_gb`, the
    box each create makes, the provider stopping box `stopped` before it runs and failing every destroy of box
    `destroy_fails`, and another owner's box on the account."""
    offers, created = [], {}
    for n, name in enumerate(sorted(candidates), start=1):
        box = candidates[name]
        offers.append(
            {
                "id": n,
                "machine_id": n + 1000,
                "host_id": n,
                "gpu_name": "RTX 3060",
                "num_gpus": 1,
                "gpu_ram": 12288.0,
                "cuda_max_good": 13.0,
                "dph_total": 0.1,
                "disk_space": 100.0,
                "reliability2": 0.99,
                "inet_down": 800.0,
                "inet_down_cost": 0.001,
                "inet_up_cost": usd_per_upload_gb,
                "verification": "verified",
                "rentable": True,
                "rented": False,
                "direct_port_count": 10,
                "geolocation": "Testland, XX",
                "public_ipaddr": f"192.31.{196 + n}.1",
                "end_date": time.time() + 30 * 86400.0,
            }
        )
        ports = {"22/tcp": [{"HostPort": str(box.ssh_port)}]}
        ports |= {f"{inner}/tcp": [{"HostPort": str(outer)}] for inner, outer in box.tcp_ports.items()}
        ports |= {f"{inner}/udp": [{"HostPort": str(outer)}] for inner, outer in box.udp_ports.items()}
        created[str(n)] = {
            "id": 7000 + n,
            "actual_status": "running",
            "intended_status": "stopped" if name == stopped else "running",
            "destroy_fails": name == destroy_fails,
            "status_msg": "running",
            "public_ipaddr": "127.0.0.1",
            "ports": ports,
            "host_id": n,
            "machine_id": n + 1000,
            "geolocation": "Testland, XX",
            "end_date": offers[-1]["end_date"],
        }
    (vast / "offers.json").write_text(json.dumps(offers))
    (vast / "created.json").write_text(json.dumps(created))
    (vast / "instances.json").write_text(json.dumps([{"id": 5555, "label": "teammate-train-0001"}]))


def state(account: Path) -> dict[str, dict[str, Any]]:
    """The stand-in account's state now."""
    return json.loads((account / "state.json").read_text())


def aws_seed(run_dir: Path, account: Path, trace_url: str, *options: str) -> list[str]:
    """A seed of three vast boxes and one AWS box for two stages and a spare, under the given spend options."""
    argv = ["seed", "--run-dir", str(run_dir), "--owner", "erfan", *options, "--hours", "1"]
    argv += ["--count", "4", "--stages", "2", "--gpu", "RTX 3060", "--cloud", "aws:us-east-1=1", "--no-outside-guard"]
    argv += ["--aws", str(account / "aws"), "--trace-url", trace_url]
    return argv


def seed_run(
    fake_net: Any, account: Path, trace_url: str, tmp_path: Path, destroy_fails: str = ""
) -> tuple[int, Path]:
    """The passing test's seed of three vast boxes, the third stopped by its provider before it runs, beside one AWS
    box in us-east-1 for a two-stage ring and its spare, under a cap of 5.10 USD, every destroy of box `destroy_fails`
    failing: its exit code and its run folder."""
    net = fake_net(["b1", "b2", "b3"])
    run_dir = tmp_path / "placement"
    vast_offers(net.candidates, tmp_path / "vast", stopped="b3", destroy_fails=destroy_fails)
    (tmp_path / "boxes-home" / "22").mkdir()
    argv = aws_seed(run_dir, account, trace_url, "--max-usd", "5.10")
    return command.seed_step(command.parse_arguments(argv), pause_s=0.0), run_dir


@pytest.mark.model
@pytest.mark.assertion("PLACE-29")
@pytest.mark.assertion("PLACE-17")
def test_a_seed_rents_an_aws_box_beside_vasts_and_its_release_drops_the_runs_group(
    fake_net, account, trace_url, tmp_path
):
    """Three vast boxes, the third stopped by its provider before it runs, and one AWS box in us-east-1 for a two-stage
    ring and its spare: the seed launches the AWS box as c4, under its label, with ami-0new, the newest build its image
    filters pass, and the run's group, records it under its AWS id at 3.37452 USD an hour (3.36312, a 64 GB disk at
    0.073 a GB-month and the 0.005 address), in us-east-1, US, with its own ports, and passes with c1, c2 and c4
    answering under a cap of 5.10 USD, its estimate the 5.015007 worked out by hand (SEED_USD), and records its ring's
    links on TLS, since it names no transport; c3 is released while the group, which holds c4, stays; the group admits
    the operator's ssh, ring TCP port and UDP and both members' TCP and UDP ports and ICMP echo, eight /32 rules, since
    the operator leaves from the vast boxes' address. release --all --keep c4 destroys the vast boxes and shuts their
    probe and echo rules, keeping c4's three and the operator's three, since the release measures this machine at that
    address again; release --all then terminates c4 and drops the group, leaving the teammate's box running. A seed
    that opened the group before its members ran would leave the ring's probes refused; one that dropped the group with
    a box in it fails on the account; one that recorded no transport would place a QUIC ring, since a seed record
    naming none is read as QUIC's; a release that kept a gone box's rules would admit whoever its address goes to next,
    one that took the operator from the group's rules would shut this machine's ssh while it shares a member's address,
    and one that kept the group leaves a rule set no run owns; an image or price filter left out or changed would boot
    another image or price another box."""
    seeded, run_dir = seed_run(fake_net, account, trace_url, tmp_path)
    seed = records.read(run_dir, records.SEED, seed_records.Seed)
    (group_id, group), launches = next(iter(state(account)["groups"].items())), state(account)["instances"]
    ours = next(i for i in launches if i != "i-0000000000000ff00")
    call = next(
        json.loads(line) for line in (account / "calls.jsonl").read_text().splitlines() if "run-instances" in line
    )
    aws_box = seed.candidates[3]
    keep_c4 = command.parse_arguments(["release", "--run-dir", str(run_dir), "--all", "--keep", "c4"])
    but_c4 = command.release_step(keep_c4, pause_s=0.0)
    shut = sorted(next(iter(state(account)["groups"].values()))["rules"])
    every = command.parse_arguments(["release", "--run-dir", str(run_dir), "--all"])
    released = command.release_step(every, pause_s=0.0)
    after = state(account)

    assert (seeded, [c.state for c in seed.candidates]) == (0, ["answering", "answering", "destroyed", "answering"])
    assert (aws_box.name, aws_box.label, aws_box.instance_id) == (
        "c4",
        f"erfan-place-{seed.run}-4",
        f"aws:us-east-1:{ours}",
    )
    assert (aws_box.location, aws_box.usd_per_hour) == ("us-east-1, US", pytest.approx(3.37452))
    assert (aws_box.public_ip, aws_box.ssh_port, aws_box.udp_ports) == (AWS_ADDRESS, 22, {"40003": 40003})
    assert (seed.clouds, seed.estimate_usd) == ({"aws:us-east-1": 1}, pytest.approx(SEED_USD, abs=1e-5))
    assert seed.transport == "tls"
    assert (call[call.index("--image-id") + 1], call[call.index("--security-group-ids") + 1]) == ("ami-0new", group_id)
    assert (group["name"], group["tags"]["Owner"]) == (f"erfan-place-{seed.run}", "erfan")
    assert sorted(group["rules"]) == [
        ["icmp", 8, -1, "127.0.0.1/32"],
        ["icmp", 8, -1, f"{AWS_ADDRESS}/32"],
        ["tcp", 22, 22, "127.0.0.1/32"],
        ["tcp", 40000, 40003, "127.0.0.1/32"],
        ["tcp", 40000, 40003, f"{AWS_ADDRESS}/32"],
        ["tcp", 40003, 40003, "127.0.0.1/32"],
        ["udp", 40003, 40003, "127.0.0.1/32"],
        ["udp", 40003, 40003, f"{AWS_ADDRESS}/32"],
    ]
    assert (but_c4, shut) == (
        0,
        [
            ["icmp", 8, -1, f"{AWS_ADDRESS}/32"],
            ["tcp", 22, 22, "127.0.0.1/32"],
            ["tcp", 40000, 40003, f"{AWS_ADDRESS}/32"],
            ["tcp", 40003, 40003, "127.0.0.1/32"],
            ["udp", 40003, 40003, "127.0.0.1/32"],
            ["udp", 40003, 40003, f"{AWS_ADDRESS}/32"],
        ],
    )
    assert (released, after["groups"], after["instances"][ours]["state"]) == (0, {}, "terminated")
    assert after["instances"]["i-0000000000000ff00"]["state"] == "running"


@pytest.mark.model
@pytest.mark.assertion("PLACE-30")
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(
            (
                {"deadline-guard.log": ANOTHER_RUN},
                "inactive",
                {},
                (1, f"its deadline guard is refused: {OTHER}", INACTIVE, ["c2", "c3", "c4"], [], "terminated", ["c1"]),
            ),
            id="a-guard-armed-for-another-run",
        ),
        pytest.param(
            (
                {"unreachable": ""},
                "inactive",
                {"ec2 terminate-instances": [254, DENIED]},
                (3, UNANSWERED, INACTIVE, ["c2", "c3"], ["c4"], "running", ["c1"]),
            ),
            id="an-unreachable-box-and-a-refused-aws-destroy",
        ),
        pytest.param(
            (
                {"deadline-guard.log": ANOTHER_RUN},
                "active",
                {},
                (
                    1,
                    f"its deadline guard is refused: {OTHER}",
                    C4_EGRESS,
                    ["c2", "c3", "c4"],
                    [],
                    "terminated",
                    ["c1"],
                ),
            ),
            id="an-armed-box-kept-out-for-its-egress",
        ),
    ],
)
def test_a_check_destroys_at_once_each_box_whose_guard_does_not_read_back_armed(
    fake_net, account, trace_url, whois, tmp_path, case
):
    """After the seed of c1, c2 and c4, whose own release left c3, its destroy failing until vast answers again, c1's
    guard says it armed for its instance, label and deadline, c2's guard armed for another run's box or c2 does not
    answer ssh, and c4's boot timer reads inactive, or active and due at its deadline: the check destroys at once
    through the release c2 on vast, c3 with it, and c4 on AWS, its timer inactive or its egress keeping it out,
    keeping c1 and the teammates' boxes, and records the release; it exits 1, too few direct candidates, or 3 when the
    account refuses c4's destroy, c4 then outstanding and running. A check that only named an unguarded box would
    leave it billing past the deadline once the operator's machine is gone; one that kept every other candidate would
    keep c3 billing too; one that kept c4 for its armed guard would check it again after every add, its new record
    staling every record made from the old one; one that exited 1 over a box its release left would not tell the
    operator to release again."""
    c2_files, c4_timer, faults, expected = case
    seeded, run_dir = seed_run(fake_net, account, trace_url, tmp_path, destroy_fails="b3")
    listing = tmp_path / "vast" / "instances.json"
    listing.write_text(json.dumps([{**row, "destroy_fails": False} for row in json.loads(listing.read_text())]))
    (account / "faults.json").write_text(json.dumps(faults))
    seed = records.read(run_dir, records.SEED, seed_records.Seed)
    c1, c2, _, c4 = seed.candidates
    names = {str(box.instance_id): box.name for box in seed.candidates}
    due = fleet.guard_deadline(extensions.deadline(run_dir, seed).utc)
    armed = f"armed: instance {c1.instance_id} labelled {c1.label} destroys itself at {due}"
    (tmp_path / "boxes-home" / str(c1.ssh_port) / "deadline-guard.log").write_text(f"2026-11-11T00:00:00Z {armed}\n")
    for name, text in c2_files.items():
        (tmp_path / "boxes-home" / str(c2.ssh_port) / name).write_text(text)
    (tmp_path / "boxes-home" / "22" / "timer").write_text(f"{c4_timer} {due * 1_000_000}")
    check = ["check", "--run-dir", str(run_dir), "--trace-url", trace_url, "--echo-wait-s", "0.05", "--whois", whois]

    checked = command.check_step(command.parse_arguments(check), pause_s=0.0)
    problems = {host.name: host.problems for host in records.read(run_dir, records.CHECK, records.Check).hosts}
    released = records.read(run_dir, records.RELEASE, records.Released)
    after, vast = state(account)["instances"], json.loads(listing.read_text())

    assert (seeded, problems["c1"], sorted(row["id"] for row in vast)) == (3, [], [5555, c1.instance_id])
    assert (
        checked,
        problems["c2"][-1],
        problems["c4"][0],
        sorted(names[str(box_id)] for box_id in released.destroyed),
        [names[key] for key in released.outstanding],
        after[str(c4.instance_id).rpartition(":")[2]]["state"],
        sorted(names[str(box_id)] for box_id in released.kept),
    ) == expected
    assert after["i-0000000000000ff00"]["state"] == "running"


@pytest.mark.model
@pytest.mark.assertion("PLACE-30")
def test_a_check_from_another_network_admits_this_machine_to_the_runs_group_in_place_of_the_old_address(
    fake_net, account, trace_url, whois, tmp_path, monkeypatch
):
    """After the seed from 127.0.0.1, every box's guard armed, a check run once the operator's machine has moved to
    192.0.2.77, as the seed's trace now names it, makes the run's group admit 192.0.2.77 on TCP 22 and 40003 and UDP
    40003 in place of 127.0.0.1's ssh and ring TCP port, beside its members' rules, which keep 127.0.0.1, the vast
    boxes' address, and destroys nothing. A check that admitted only the old operator address would find no AWS box
    answering ssh from the new network and destroy each one."""
    seeded, run_dir = seed_run(fake_net, account, trace_url, tmp_path)
    monkeypatch.setenv("STAND_IN_OPERATOR", "192.0.2.77")
    seed = records.read(run_dir, records.SEED, seed_records.Seed)
    due = fleet.guard_deadline(extensions.deadline(run_dir, seed).utc)
    for box in seed.candidates[:2]:
        armed = f"armed: instance {box.instance_id} labelled {box.label} destroys itself at {due}"
        (tmp_path / "boxes-home" / str(box.ssh_port) / "deadline-guard.log").write_text(
            f"2026-11-11T00:00:00Z {armed}\n"
        )
    (tmp_path / "boxes-home" / "22" / "timer").write_text(f"active {due * 1_000_000}")
    check = ["check", "--run-dir", str(run_dir), "--trace-url", trace_url, "--whois", whois]

    command.check_step(command.parse_arguments(check), pause_s=0.0)
    rules = sorted(next(iter(state(account)["groups"].values()))["rules"])

    assert (seeded, (run_dir / records.RELEASE).exists()) == (0, False)
    assert rules == [
        ["icmp", 8, -1, "127.0.0.1/32"],
        ["icmp", 8, -1, f"{AWS_ADDRESS}/32"],
        ["tcp", 22, 22, "192.0.2.77/32"],
        ["tcp", 40000, 40003, "127.0.0.1/32"],
        ["tcp", 40000, 40003, f"{AWS_ADDRESS}/32"],
        ["tcp", 40003, 40003, "192.0.2.77/32"],
        ["udp", 40003, 40003, "127.0.0.1/32"],
        ["udp", 40003, 40003, f"{AWS_ADDRESS}/32"],
        ["udp", 40003, 40003, "192.0.2.77/32"],
    ]


@pytest.mark.model
@pytest.mark.assertion("PLACE-29")
def test_a_release_whose_vast_listing_fails_keeps_admitting_the_kept_vast_box_to_the_aws_group(
    fake_net, account, trace_url, tmp_path
):
    """After the passing test's seed, a release --all --keep c1 --keep c4 whose vast listing fails names vast as left
    and exits 3, and the run's group still holds its eight rules, c1's, c4's and the operator's at c1's address: the
    addresses it admits are the kept boxes' recorded ones, not one listing's. A release that took them from the
    listings would shut a kept vast box out of the AWS box's group whenever vast's listing failed or lagged, cutting
    the ring's hops to the AWS box."""
    seeded, run_dir = seed_run(fake_net, account, trace_url, tmp_path)
    before = sorted(next(iter(state(account)["groups"].values()))["rules"])
    (tmp_path / "vast" / "listing-fails").touch()
    keep = ["release", "--run-dir", str(run_dir), "--all", "--keep", "c1", "--keep", "c4"]

    released = command.release_step(command.parse_arguments(keep), pause_s=0.0)
    record = records.read(run_dir, records.RELEASE, records.Released)
    after = sorted(next(iter(state(account)["groups"].values()))["rules"])

    assert (seeded, released, list(record.left), len(before), after) == (0, 3, ["vast"], 8, before)


@pytest.mark.model
@pytest.mark.assertion("PLACE-29")
def test_a_seed_whose_release_leaves_its_aws_group_says_so_and_exits_3(
    fake_net, account, trace_url, tmp_path, monkeypatch, capsys
):
    """The passing test's seed with its AWS box stopped by the provider at launch, so the seed's own release destroys
    it, and the group's delete refused by the account: the seed exits 3 and says in one line that the run's AWS rules
    are left and why, the group still there. A seed that exited 1, or said nothing, would leave a group no run owns
    with the operator never told to run the release again."""
    monkeypatch.setenv("STAND_IN_AWS_LAUNCH_STATE", "stopped")
    (account / "faults.json").write_text(json.dumps({"ec2 delete-security-group": [254, HELD]}))

    seeded, _ = seed_run(fake_net, account, trace_url, tmp_path)
    lines = [line.partition(" ")[2] for line in capsys.readouterr().out.splitlines()]
    left = "the run's aws network rules (us-east-1: the run's group was left as it was: aws ec2 "
    left += f"delete-security-group: exit 254: {HELD})"

    assert (seeded, [line for line in lines if line.startswith("left:")]) == (
        3,
        [f"left: {left}; run this release again"],
    )
    assert len(state(account)["groups"]) == 1


@pytest.mark.model
@pytest.mark.assertion("PLACE-29")
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(({"*": [255, LAPSED]}, [], UNREACHED), id="a-lapsed-login"),
        pytest.param(({}, ["--aws", "/gone/aws"], GONE), id="a-cli-that-is-gone"),
    ],
)
def test_a_release_that_cannot_reach_aws_still_destroys_vasts_boxes_and_names_what_it_left(
    fake_net, account, trace_url, tmp_path, capsys, case
):
    """After the passing test's seed, a release --all whose every AWS call fails, its login lapsed or its CLI gone,
    still destroys c1 and c2 on vast, leaves c4 outstanding with its destroy's failure, records AWS as left with its
    listing's failure, says so in one line and exits 3, c4 still running. A release that stopped at one provider's
    failure would leave the vast boxes billing until their guards end them; one that exited 0 would tell the operator
    the run is gone."""
    faults, cli, why = case
    seeded, run_dir = seed_run(fake_net, account, trace_url, tmp_path)
    (account / "faults.json").write_text(json.dumps(faults))
    every = command.parse_arguments(["release", "--run-dir", str(run_dir), "--all", *cli])
    capsys.readouterr()

    released = command.release_step(every, pause_s=0.0)
    record = records.read(run_dir, records.RELEASE, records.Released)
    ours = next(i for i in state(account)["instances"] if i != "i-0000000000000ff00")
    lines = [line.partition(" ")[2] for line in capsys.readouterr().out.splitlines()]
    left = f"aws's listing failed ({why}), so a box only it would show may still bill"

    assert (seeded, released, sorted(record.destroyed)) == (0, 3, [7001, 7002])
    assert record.outstanding == {f"aws:us-east-1:{ours}": f"the destroy failed on the provider: {why}"}
    assert (record.left, [line for line in lines if line.startswith("left:")]) == (
        {"aws": left},
        [f"left: {left}; run this release again"],
    )
    assert state(account)["instances"][ours]["state"] == "running"


@pytest.mark.model
@pytest.mark.assertion("PLACE-29")
@pytest.mark.assertion("AREA-2")
@pytest.mark.parametrize(
    ("options", "up", "refusal"),
    [
        pytest.param(
            ["--max-usd", "4.59"],
            0.0,
            "refused: the cloud boxes alone cost about 4.60 USD over 1.18 h, over 4.59",
            id="under-the-aws-box-alone",
        ),
        pytest.param(
            ["--max-usd", "4.99"],
            0.0,
            "the cheapest 3 offers in 'Testland, XX' cost about 0.42 USD",
            id="over-the-aws-box-not-the-set",
        ),
        pytest.param(
            ["--max-usd", "5.00"],
            0.0,
            "the cheapest 3 offers in 'Testland, XX' cost about 0.42 USD",
            id="a-set-under-the-cap-but-for-its-verify-frames",
        ),
        pytest.param(
            ["--max-usd", "5.10", "--stage-gb", "30"],
            0.0,
            "the cheapest 3 offers in 'Testland, XX' cost about 0.51 USD",
            id="a-set-under-the-cap-but-for-its-stage-files",
        ),
        pytest.param(
            ["--max-usd", "5.10"],
            0.005,
            "the cheapest 3 offers in 'Testland, XX' cost about 0.52 USD",
            id="a-set-under-the-cap-but-for-the-frames-it-sends",
        ),
    ],
)
def test_a_seed_whose_cap_cannot_hold_its_aws_box_and_vast_set_is_refused_before_any_rent(  # noqa: PLR0913, PLR0917  # why: five fixtures and a row's three columns, the hosts' upload price among them
    fake_net, account, trace_url, tmp_path, capsys, options, up, refusal
):
    """The seed of the passing test (one AWS box beside three vast boxes, AWS_USD and SEED_USD worked out by hand)
    under a cap of 4.59 USD, under the AWS box alone with its egress (4.597884), or of 4.99, which holds the AWS box
    but leaves 0.392116 for a vast set that costs 0.417078. Under 5.00 the set's 0.402116 holds its hours and its
    image and setup, 0.396921, but not the verify frames each box takes in, 0.006719 each. Under 5.10 with 30 GB of
    stage files, the AWS box on its 94 GB disk at 3.37752 an hour costs 4.601434 and leaves 0.498566, and each box's
    stage files at 0.001 a GB take the set to 0.507078. Under 5.10 with no stage files, the 0.502116 the AWS box leaves
    holds the set's downloads, but not the verify frames each box sends on at 0.005 USD a GB up, 6.718906 GB, 0.033595
    each, which take the set to 0.517862. Each exits 2 naming what passed the cap, before any group, launch or vast
    create, and a dry run's check of the same words over the same offers saved as the listing refuses each in the
    same words (AREA-2). A seed that priced the vast set against the whole cap would rent the AWS box on top of it, and
    a check that did would pass every row, one that left the egress out would rent under the first cap, and one that
    priced a vast box's downloads without its verify frames or its stage files, or its downloads without its uploads,
    would rent a set its traffic takes past the cap."""
    net = fake_net(["b1", "b2", "b3"])
    vast, run_dir = tmp_path / "vast", tmp_path / "placement"
    vast_offers(net.candidates, vast, stopped="b3", usd_per_upload_gb=up)
    argv = aws_seed(run_dir, account, trace_url, *options)

    checked = unread_input(command.parse_arguments([*argv, "--listing", str(vast / "offers.json")]))
    code = command.main(argv)
    calls = (account / "calls.jsonl").read_text()

    assert (code, refusal in capsys.readouterr().out, refusal in str(checked)) == (2, True, True)
    assert ("run-instances" in calls, "create-security-group" in calls, (vast / "onstarts.jsonl").exists()) == (
        False,
        False,
        False,
    )


@pytest.mark.model
@pytest.mark.assertion("PLACE-42")
def test_a_vast_price_stop_skips_the_seeds_queued_aws_box(fake_net, account, trace_url, tmp_path, capsys):
    """After vast refuses the first create, the remaining two offers rise to 0.24 USD/h. Their 0.61 USD exceeds the
    0.50 USD left after reserving the AWS box. The seed stops with no answering boxes, exit 1, and says and records
    c4, the AWS box it never launched, as not created at the 3.37452 USD an hour its estimate holds. A seed that rented
    its AWS box after the vast stop would launch an instance under the group it already opened, and one that left c4
    out of its record would keep its share in the estimate with no candidate a later add could credit."""
    net = fake_net(["b1", "b2", "b3"])
    vast = tmp_path / "vast"
    vast_offers(net.candidates, vast, stopped="")
    offers = json.loads((vast / "offers.json").read_text())
    (vast / "offers-next.json").write_text(json.dumps([[row | {"dph_total": 0.24} for row in offers[1:]]]))
    creates = json.loads((vast / "created.json").read_text())
    del creates["1"]
    (vast / "created.json").write_text(json.dumps(creates))
    (tmp_path / "boxes-home" / "22").mkdir()
    argv = aws_seed(tmp_path / "placement", account, trace_url, "--max-usd", "5.10")

    code = command.main(argv)

    calls, out = (account / "calls.jsonl").read_text(), capsys.readouterr().out
    aws_place = records.read(tmp_path / "placement", records.SEED, seed_records.Seed).candidates[-1]
    assert (code, "stopped renting:" in out, "c4 has no box: the rental stopped before its create" in out) == (
        1,
        True,
        True,
    )
    assert (aws_place.name, aws_place.state, aws_place.usd_per_hour) == ("c4", "not_created", pytest.approx(3.37452))
    assert ("create-security-group" in calls, "run-instances" in calls, (vast / "onstarts.jsonl").exists()) == (
        True,
        False,
        False,
    )


@pytest.mark.model
@pytest.mark.assertion("PLACE-29")
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(
            ("teammate", {}, "refused: the AWS session is teammate's, not erfan's; pass --owner teammate"),
            id="a-teammates",
        ),
        pytest.param(("erfan", {"sts get-caller-identity": [255, LAPSED]}, LAPSED_REFUSAL), id="a-lapsed-login"),
    ],
)
def test_a_seed_whose_aws_session_cannot_rent_for_its_owner_is_refused_before_any_rent(
    fake_net, account, trace_url, tmp_path, monkeypatch, capsys, case
):
    """A seed labelled erfan's while the AWS session is a teammate's, or while its login has lapsed and the first read
    fails over two lines of stderr, exits 2 with one line naming why and what to run, before it makes a run folder, a
    group or a launch. A seed that went on would launch boxes whose labels name one owner from another's session,
    which the account refuses for a box without the session's name and a release under the labels' owner can't
    read back as its own; a refusal split over lines, or naming no login, leaves the operator to find the fix."""
    user, faults, refusal = case
    fake_net(["b1"])
    monkeypatch.setenv("STAND_IN_AWS_USER", user)
    (account / "faults.json").write_text(json.dumps(faults))
    run_dir = tmp_path / "placement"
    argv = ["seed", "--run-dir", str(run_dir), "--owner", "erfan", "--max-usd", "20", "--hours", "1", "--count", "4"]
    argv += ["--stages", "2", "--cloud", "aws:us-east-1=1", "--no-outside-guard"]
    argv += ["--aws", str(account / "aws"), "--trace-url", trace_url]

    code = command.main(argv)
    calls = (account / "calls.jsonl").read_text()
    lines = [line.partition(" ")[2] for line in capsys.readouterr().out.splitlines()]
    refused = [line for line in lines if line.startswith("refused:")]

    assert (code, run_dir.exists(), refused) == (2, False, [refusal])
    assert ("run-instances" not in calls, "create-security-group" not in calls) == (True, True)


@pytest.mark.model
@pytest.mark.assertion("PLACE-24")
@pytest.mark.parametrize(
    ("box", "expected"),
    [
        pytest.param(
            {"state": "running", "name": "erfan-place-0a1b2c3d-9"},
            ("left", None, "carries the label 'erfan-place-0a1b2c3d-9'"),
            id="relabelled",
        ),
        pytest.param({"state": "stopped"}, ("lost", None, "the provider shows it stopped"), id="stopped"),
        pytest.param({"state": "pending"}, ("lost", None, "never seen running"), id="never-running"),
        pytest.param({"state": "running"}, ("running", AWS_ADDRESS, ""), id="running"),
    ],
)
def test_the_seeds_wait_reads_an_aws_box_through_the_provider_port(account, tmp_path, box, expected):
    """The seed's wait over one AWS box of run 0a1b2c3d: one whose Name tag is another rental's is left, one the
    provider shows stopped is lost, one still pending when the wait ends is lost as never seen running, and a running
    one runs at its public address. A wait that took a relabelled box would hand the ring a box another rental owns;
    one that waited on a stopped box would keep the seed until its deadline."""
    name = box.get("name", "erfan-place-0a1b2c3d-1")
    tags = {"Owner": "erfan", "Name": name, "Run": "0a1b2c3d"}
    row = {"state": box["state"], "tags": tags, "token": "t", "address": AWS_ADDRESS}
    (account / "state.json").write_text(json.dumps({"instances": {"i-0000000000000000a": row}, "schedules": {}}))
    provider = AwsProvider(
        {"us-east-1": Aws(region="us-east-1", cli=str(account / "aws"))},
        owner="erfan",
        run="0a1b2c3d",
        name="erfan-place-0a1b2c3d",
        trace_url="data:,ip=198.51.100.7",
    )
    waiting = Candidate(
        name="c1",
        label="erfan-place-0a1b2c3d-1",
        offer_id=None,
        instance_id="aws:us-east-1:i-0000000000000000a",
        host_id=None,
        machine_id=None,
        location="us-east-1, US",
        listed_ip=None,
        usd_per_hour=3.37452,
        usd_per_download_gb=0.0,
        state=fleet.CREATED,
    )
    holdings = fleet.Holdings(tmp_path, "erfan-place-0a1b2c3d")

    (seen,) = fleet.wait_running(
        {"aws": provider}, holdings, [waiting], time.monotonic() + 60, lambda _: None, wait_s=0.5, poll_s=0.05
    )

    assert (seen.state, seen.public_ip) == expected[:2]
    assert expected[2] in seen.note


# why: the GCP box's address, a documentation one, and its numeric id, the first VM the stand-in project makes; the
# teammate's VM the project holds (`conftest.gcp_project`)
GCP_ADDRESS = "192.0.2.20"
GCP_VM = "4000000000000000001"
TEAMMATES_VM = "4000000000000000999"
# units: USD, worked out by hand for the seed's one GCP box in us-east4-c and three vast boxes over its guarded
# 1.183333 h: the box 48 x 0.0181 + 180 x 0.002177 + 0.5527, a 64 GiB disk at 0.10 a GiB-month over 730 h and the
# 0.0025 address, 1.824627 an hour, 2.159142; its egress, 197,165-byte verify frames 8 times a second (6.257913 GiB)
# at 0.11 a GiB, 0.688370; each vast box 0.139027
GCP_SEED_USD = 2.159142 + 0.688370 + 3 * 0.139027
# units: USD, by hand, for extend --hours 0.5 after the GCP seed: c1 and c2 at 0.10 an hour, each taking in 2.839176 GB
# of frames at 0.001 a GB, 0.052839 each; c4 at 1.824627 an hour over the 2,264 s from the seed's guard instant to its
# deletion, 1.147488, and its 2.644189 GiB at 0.11, 0.290861
EXTENDED_USD = pytest.approx(GCP_SEED_USD + 2 * 0.052839 + 1.147488 + 0.290861, abs=1e-5)
# units: seconds past the guards' instant to the cap's limit: the guarded 4,260 s scaled by 5.00 over 3.264593 USD
# is 6,524.55 s from the start, 2,264 past the guards' instant once rounded down
LIMIT_PAST_GUARD_S = 2264
GCP_EGRESS = f"egress 127.0.0.1 is not the public {GCP_ADDRESS}"
# why: the start of extend's line on c4 when it holds it, and of its three refusals of c4
C4_HELD = f"c4 (gcp:us-east4-c:{GCP_VM}): GCP deletes it at {{limit}}"
C4_LATE = "refused: GCP deletes c4 at {limit}, before the guards' new instant {guard}; nothing was extended"
C4_UNARMED = f"refused: c4 (gcp:us-east4-c:{GCP_VM})'s guard doesn't read back as the seed armed it: its termination"
C4_UNPRICED = "refused: the seed records no egress price for c4, so the extension can't price the frames sent"
# why: the seed's refusals of a lapsed gcloud login, whose first API read fails over two lines of stderr, and of a
# project without the ring's network
GCP_LAPSED_REFUSAL = (
    "refused: gcloud compute networks list: gcp's login for the configuration example has lapsed; renew it with "
    "gcloud auth login --configuration=example (exit 1: ERROR: (gcloud.compute.networks.list) Reauthentication "
    "failed.); nothing was rented, so run the seed again"
)
NO_RING_NETWORK = (
    "refused: the network example-ring doesn't exist in example-project; create it once with gcloud compute networks "
    "create example-ring --subnet-mode=auto --configuration=example"
)
# why: a teammate's rule on example-ring that opens ssh to every address and every VM on the network, since it names
# no target, and its refusal
OPEN_TO_ALL = {
    "name": "teammate-ssh",
    "network": "https://www.googleapis.com/compute/v1/projects/example-project/global/networks/example-ring",
    "direction": "INGRESS",
    "allowed": "tcp:22",
    "sourceRanges": ["0.0.0.0/0"],
    "description": "createdby=teammate",
}
OPEN_TO_ALL_REFUSAL = (
    "refused: the network example-ring holds rules that reach every box on it (teammate-ssh); give them target tags "
    "or delete them, then run the seed again"
)


def gcp_seed(
    fake_net: Any, project: Path, trace_url: str, catalog_url: str, tmp_path: Path, *, cap: str | None = "5.00"
) -> tuple[int, Path]:
    """The AWS seed's three vast boxes, the third stopped before it runs, beside one GCP box in us-east4-c at
    GCP_ADDRESS for a two-stage ring and its spare, under a cap of `cap` USD, 5.00 by default, or none: its exit code
    and its run folder."""
    net = fake_net(["b1", "b2", "b3"])
    run_dir = tmp_path / "placement"
    vast_offers(net.candidates, tmp_path / "vast", stopped="b3")
    (tmp_path / "boxes-home" / "22").mkdir()
    held = json.loads((project / "state.json").read_text())
    (project / "state.json").write_text(json.dumps(held | {"address": GCP_ADDRESS}))
    argv = ["seed", "--run-dir", str(run_dir), "--owner", "erfan", "--hours", "1", "--count", "4"]
    argv += ["--max-usd", cap] if cap else []
    argv += ["--stages", "2", "--gpu", "RTX 3060", "--cloud", "gcp:us-east4-c=1", "--gcloud", str(project / "gcloud")]
    (tmp_path / "prereg.md").write_text("the run's approved prereg\n")
    argv += ["--catalog-url", catalog_url, "--trace-url", trace_url, "--prereg", str(tmp_path / "prereg.md")]
    return command.seed_step(command.parse_arguments(argv), pause_s=0.0), run_dir


@pytest.mark.model
@pytest.mark.assertion("PLACE-32")
@pytest.mark.parametrize(
    ("cap", "past_guard_s"),
    [("5.00", LIMIT_PAST_GUARD_S), (None, 0)],
    ids=["under a cap, deleted at its limit", "with no cap, deleted at the guards' instant"],
)
def test_a_seed_rents_a_gcp_box_beside_vasts_and_its_release_deletes_it_and_the_runs_rules(
    fake_net, gcp_project, trace_url, catalog_url, tmp_path, cap, past_guard_s
):
    """Three vast boxes, the third stopped before it runs, and one GCP box in us-east4-c: the seed creates c4 under its
    label and records it under its GCP id at 1.824627 USD an hour in us-east4-c, US, its estimate GCP_SEED_USD, and the
    instant GCP deletes the VM, whose labels and disk's carry erfan, the run and that instant: under a cap of 5.00 USD
    its limit, 2,264 s past the guards' instant, and with no cap the guards' instant itself; the run's rules admit the
    operator's ssh and UDP and the two members' addresses. release --all --keep c4 shuts the vast boxes' address out of
    the members' rule; release --all then deletes c4 with its disk and both rules, leaving the teammate's VM running;
    the seed record names no project. A seed that set the termination time past the limit would let the box bill past
    the cap, and one with no cap that set none, or one past the guards' instant, would let it bill past the run; a
    release that kept a rule would leave a rule set no run owns."""
    seeded, run_dir = gcp_seed(fake_net, gcp_project, trace_url, catalog_url, tmp_path, cap=cap)
    seed = records.read(run_dir, records.SEED, seed_records.Seed)
    box, after_seed = seed.candidates[3], json.loads((gcp_project / "state.json").read_text())
    vm, label = after_seed["vms"][GCP_VM], f"erfan-place-{seed.run}-4"
    named = "example-project" in (run_dir / records.SEED).read_text()
    keep_c4 = command.parse_arguments(["release", "--run-dir", str(run_dir), "--all", "--keep", "c4"])
    but_c4 = command.release_step(keep_c4, pause_s=0.0)
    shut = json.loads((gcp_project / "state.json").read_text())["rules"]
    every = command.parse_arguments(["release", "--run-dir", str(run_dir), "--all"])
    released = command.release_step(every, pause_s=0.0)
    after = json.loads((gcp_project / "state.json").read_text())

    limit = fleet.guard_deadline(int(datetime.fromisoformat(seed.deadline_utc).timestamp())) + past_guard_s
    labels = {"createdby": "erfan", "run": seed.run, "deadline": str(limit)}
    assert (seeded, [c.state for c in seed.candidates]) == (0, ["answering", "answering", "destroyed", "answering"])
    assert not named
    assert (box.label, box.instance_id, box.location) == (label, f"gcp:us-east4-c:{GCP_VM}", "us-east4-c, US")
    assert (box.usd_per_hour, box.public_ip, box.udp_ports) == (pytest.approx(1.824627), GCP_ADDRESS, {"40003": 40003})
    estimate = pytest.approx(GCP_SEED_USD, abs=1e-5)
    assert (seed.clouds, seed.estimate_usd, seed.limit_utc) == ({"gcp:us-east4-c": 1}, estimate, limit)
    due = datetime.fromisoformat(vm["scheduling"]["terminationTime"]).timestamp()
    disk = after_seed["disks"][f"us-east4-c/{label}"]["labels"]
    assert (vm["name"], vm["labels"], disk, due) == (label, labels, labels, limit)
    assert {name: rule["sourceRanges"] for name, rule in after_seed["rules"].items()} == {
        f"erfan-place-{seed.run}-op": ["127.0.0.1/32"],
        f"erfan-place-{seed.run}-ring": ["127.0.0.1/32", f"{GCP_ADDRESS}/32"],
    }
    assert (but_c4, shut[f"erfan-place-{seed.run}-ring"]["sourceRanges"]) == (0, [f"{GCP_ADDRESS}/32"])
    assert (released, after["rules"], sorted(after["vms"]), after["disks"]) == (0, {}, [TEAMMATES_VM], {})


@pytest.mark.model
@pytest.mark.assertion("PLACE-32")
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(
            (
                "teammate@example.com",
                {},
                ["example-ring"],
                {},
                "refused: the gcloud configuration example is teammate's, not erfan's; pass --owner teammate",
            ),
            id="a-teammates",
        ),
        pytest.param(
            (
                "erfan@example.com",
                {"compute networks list": [1, "ERROR: (gcloud.compute.networks.list)\nReauthentication failed."]},
                ["example-ring"],
                {},
                GCP_LAPSED_REFUSAL,
            ),
            id="a-lapsed-login",
        ),
        pytest.param(
            (
                "erfan@example.com",
                {},
                [],
                {},
                NO_RING_NETWORK,
            ),
            id="no-ring-network",
        ),
        pytest.param(
            ("erfan@example.com", {}, ["example-ring"], {"teammate-ssh": OPEN_TO_ALL}, OPEN_TO_ALL_REFUSAL),
            id="a-rule-open-to-every-box",
        ),
    ],
)
def test_a_seed_whose_gcp_project_cannot_rent_for_its_owner_is_refused_before_any_rent(
    fake_net, gcp_project, trace_url, catalog_url, tmp_path, capsys, case
):
    """A seed labelled erfan's while the configuration's account is a teammate's, while its login has lapsed so its
    first API read fails over two lines, while the project has no example-ring network, or while example-ring holds a
    teammate's rule with no target, which GCP applies to every VM on it, exits 2 with one line naming why and what to
    run, before it makes a run folder, a rule or a VM. A seed that went on would make boxes whose labels name another
    owner, boxes on the default network, whose ssh rule admits every address, or boxes that rule opens to every
    address."""
    account, faults, networks, rules, refusal = case
    fake_net(["b1"])
    (gcp_project / "faults.json").write_text(json.dumps(faults))
    held = json.loads((gcp_project / "state.json").read_text())
    (gcp_project / "state.json").write_text(
        json.dumps(held | {"account": account, "networks": networks, "rules": rules})
    )
    run_dir = tmp_path / "placement"
    argv = ["seed", "--run-dir", str(run_dir), "--owner", "erfan", "--max-usd", "20", "--hours", "1", "--count", "4"]
    argv += ["--stages", "2", "--cloud", "gcp:us-east4-c=1", "--gcloud", str(gcp_project / "gcloud")]
    (tmp_path / "prereg.md").write_text("the run's approved prereg\n")
    argv += ["--catalog-url", catalog_url, "--trace-url", trace_url, "--prereg", str(tmp_path / "prereg.md")]

    code = command.main(argv)
    made = [call for call in (gcp_project / "calls.jsonl").read_text().splitlines() if '"create"' in call]
    lines = [line.partition(" ")[2] for line in capsys.readouterr().out.splitlines()]

    assert (code, run_dir.exists(), made, [line for line in lines if line.startswith("refused:")]) == (
        2,
        False,
        [],
        [refusal],
    )


@pytest.mark.model
@pytest.mark.assertion("PLACE-33")
@pytest.mark.parametrize(
    "case",
    [
        pytest.param((None, None, (GCP_EGRESS, "gone", True)), id="armed-and-refused-for-its-egress"),
        pytest.param(
            (
                {},
                None,
                (
                    "its deadline guard is not armed: its boot disk: its createdby label reads None, not 'erfan'",
                    "gone",
                    True,
                ),
            ),
            id="an-unlabelled-disk-deleted-at-once",
        ),
        pytest.param(
            (
                None,
                OPEN_TO_ALL | {"name": "teammate-probe"},
                ("rules on example-ring that aren't the run's reach it (teammate-probe)", "gone", True),
            ),
            id="a-rule-on-its-tag-not-the-runs-deleted-at-once",
        ),
    ],
)
def test_a_check_reads_a_gcp_boxs_guard_from_gcp_and_deletes_one_not_armed_at_once(
    fake_net, gcp_project, trace_url, catalog_url, whois, tmp_path, case
):
    """After the GCP seed, c1's and c2's guards armed: with c4's VM and disk as created, the check reads c4's guard
    armed from GCP and refuses it for its egress alone; with its disk's labels stripped, or with a teammate's rule on
    example-ring made after the seed that targets the run's tag, it names why; and each time its release deletes c4 at
    once. A check that judged a GCP box by a timer on it would place a box GCP never deletes; one that
    only named it would leave it billing until its termination time; one that read only the run's own rules would
    place a box another rule opens to every address."""
    disk_labels, rule, expected = case
    seeded, run_dir = gcp_seed(fake_net, gcp_project, trace_url, catalog_url, tmp_path)
    seed = records.read(run_dir, records.SEED, seed_records.Seed)
    due = fleet.guard_deadline(int(datetime.fromisoformat(seed.deadline_utc).timestamp()))
    for box in seed.candidates[:2]:
        armed = f"armed: instance {box.instance_id} labelled {box.label} destroys itself at {due}"
        (tmp_path / "boxes-home" / str(box.ssh_port) / "deadline-guard.log").write_text(
            f"2026-11-11T00:00:00Z {armed}\n"
        )
    held = json.loads((gcp_project / "state.json").read_text())
    if disk_labels is not None:
        held["disks"][f"us-east4-c/{seed.candidates[3].label}"]["labels"] = disk_labels
    if rule is not None:
        held["rules"][rule["name"]] = rule | {"targetTags": [f"erfan-place-{seed.run}"]}
    (gcp_project / "state.json").write_text(json.dumps(held))
    check = ["check", "--run-dir", str(run_dir), "--trace-url", trace_url, "--echo-wait-s", "0.05", "--whois", whois]

    command.check_step(command.parse_arguments(check), pause_s=0.0)
    problems = {host.name: host.problems for host in records.read(run_dir, records.CHECK, records.Check).hosts}
    vm = json.loads((gcp_project / "state.json").read_text())["vms"].get(GCP_VM, {"status": "gone"})

    assert seeded == 0
    assert (problems["c4"][0], vm["status"], (run_dir / records.RELEASE).exists()) == expected


@pytest.mark.model
@pytest.mark.assertion("PLACE-31")
@pytest.mark.parametrize(
    ("c4_files", "expected"),
    [
        pytest.param((), (0, 3600, "confirmed", {}, 3600, 3600), id="c4-timer-moves"),
        pytest.param(
            ("timer-stale",),
            (3, 0, "unconfirmed", {"c4": "its deadline timer fires at epoch microsecond {old}, not {new}"}, 3600, 0),
            id="c4-timer-stale",
        ),
        pytest.param(
            ("unreachable",), (3, 0, "unconfirmed", {"c4": "the extension exited 255"}, None, 0), id="c4-unreached"
        ),
    ],
)
def test_an_extend_prices_an_aws_box_and_moves_the_deadline_only_once_its_timer_reads_back_the_new_instant(
    fake_net, account, trace_url, tmp_path, c4_files, expected
):
    """After the seed of c1 and c2 on vast and c4 on AWS, c4's boot timer due at the seed's deadline plus the guard's
    660 s grace, extend --hours 1 logs its ask at the seed's estimate, 5.015007 USD (SEED_USD's figures to seven
    places), plus the hour of c1 and c2 at 0.10 each, with the 197,165-byte verify frames each takes in 8 times a
    second, 5.678352 GB, at 0.001 a GB, 0.005678 each, and of c4 at 3.37452 with as many frames' egress at 0.09 a GB,
    0.511052: 9.111935 in all, and c1's and c2's guards read back the new instant. With c4's ssh answering, c4's
    extension file and timer hold the instant an hour on, its timer reads back armed there, and the rental's deadline
    moves by the hour, exit 0; with c4's restart leaving its timer at the seed's instant, c4's file moves but c4 is
    named unconfirmed for the timer it read back, and the deadline stays the seed's, exit 3; with c4's ssh gone, c4 is
    named unconfirmed for the ssh's exit 255, its timer keeps the seed's instant and the deadline stays the seed's,
    exit 3. An extend that left out a cloud box's price or egress, or a vast box's download, would let the run pass its
    ceiling; one that moved c4's timer to any other instant than the vast guards' would read it back armed there and
    confirm, and c4 would power off at an instant no record names; one that moved the deadline without reading c4's
    timer back, or without c4's timer, would run the session into c4's power-off."""
    seeded, run_dir = seed_run(fake_net, account, trace_url, tmp_path)
    seed = records.read(run_dir, records.SEED, seed_records.Seed)
    c1, c2, _, _ = seed.candidates
    deadline = int(datetime.fromisoformat(seed.deadline_utc).timestamp())
    seed_guard = deadline + int(COPY_TIMEOUT_S + SSH_SLACK_S)
    for box in (c1, c2):
        moved = f"extended: instance {box.instance_id} labelled {box.label} destroys itself at {seed_guard + 3600}"
        with (tmp_path / "boxes-home" / str(box.ssh_port) / "deadline-guard.log").open("a") as log:
            log.write(f"2026-11-12T00:00:00Z {moved}\n")
    c4_home = tmp_path / "boxes-home" / "22"
    (c4_home / "etc" / "systemd" / "system").mkdir(parents=True)
    (c4_home / "timer").write_text(f"active {seed_guard * 1_000_000}")
    for name in c4_files:
        (c4_home / name).touch()

    status = command.main(["extend", "--run-dir", str(run_dir), "--hours", "1", "--max-usd", "10"])
    asked, outcome = records.lines(run_dir, extensions.EXTENSIONS, extensions.Extension)
    held = c4_home / "var" / "lib" / "deadline-guard" / "extension"

    why = {asked.boxes[key]: reason.split("; see ")[0] for key, reason in outcome.unconfirmed.items()}
    instants = {"old": seed_guard * 1_000_000, "new": (seed_guard + 3600) * 1_000_000}
    said = {label: reason.format(**instants) for label, reason in expected[3].items()}
    c4_file = int(held.read_text()) - seed_guard if held.is_file() else None
    c4_timer = int((c4_home / "timer").read_text().split()[1]) // 1_000_000 - seed_guard
    assert (seeded, status, extensions.deadline(run_dir, seed).utc - deadline, outcome.event, why) == (
        0,
        *expected[:3],
        said,
    )
    assert (c4_file, c4_timer) == expected[4:]
    assert (asked.estimate_usd, sorted(asked.boxes.values())) == (
        pytest.approx(9.111935, abs=2e-6),
        ["c1", "c2", "c4"],
    )


@pytest.mark.model
@pytest.mark.assertion("PLACE-31")
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(("0.5", None, (0, 1800, ["asked", "confirmed"], [EXTENDED_USD], C4_HELD)), id="c4-outlives-it"),
        pytest.param(("1", None, (2, 0, [], [], C4_LATE)), id="c4-deleted-first"),
        pytest.param(("0.5", "terminationTime", (2, 0, [], [], C4_UNARMED)), id="c4-no-longer-deleted"),
        pytest.param(("0.5", "usd_per_upload_gb", (2, 0, [], [], C4_UNPRICED)), id="c4-egress-unpriced"),
    ],
)
def test_an_extend_holds_a_gcp_box_only_while_gcp_deletes_it_at_or_past_the_new_guard_instant(
    fake_net, gcp_project, trace_url, catalog_url, tmp_path, capsys, case
):
    """After the GCP seed, which has GCP delete c4 2,264 s past the guards' instant: --hours 0.5 moves c1's and c2's
    guards, leaves c4, logs its ask and confirmation at EXTENDED_USD, c4 priced to its deletion, moves the deadline
    1,800 s, exit 0, and says when GCP deletes c4; --hours 1, past that deletion, and c4's termination time or its seed
    record's egress price gone are refused, exit 2, nothing logged. An extend that refused GCP boxes would end such a
    ring at the seed's hours; one that priced c4 short of its deletion, or its egress at 0, would pass the ceiling; one
    that held c4 past its deletion, or took the seed's word for it, would run into it or keep c4 billing unguarded."""
    hours, dropped, expected = case
    seeded, run_dir = gcp_seed(fake_net, gcp_project, trace_url, catalog_url, tmp_path)
    seed = records.read(run_dir, records.SEED, seed_records.Seed)
    deadline = int(datetime.fromisoformat(seed.deadline_utc).timestamp())
    limit = datetime.fromtimestamp(fleet.guard_deadline(deadline) + LIMIT_PAST_GUARD_S, UTC).isoformat()
    guard = fleet.guard_deadline(deadline) + int(float(hours) * 3600)
    for box in seed.candidates[:2]:
        moved = f"extended: instance {box.instance_id} labelled {box.label} destroys itself at {guard}"
        with (tmp_path / "boxes-home" / str(box.ssh_port) / "deadline-guard.log").open("a") as log:
            log.write(f"2026-11-12T00:00:00Z {moved}\n")
    held, on_disk = (json.loads(path.read_text()) for path in (gcp_project / "state.json", run_dir / records.SEED))
    held["vms"][GCP_VM]["scheduling"].pop(dropped, None)
    on_disk["candidates"][3].pop(dropped, None)
    (gcp_project / "state.json").write_text(json.dumps(held))
    (run_dir / records.SEED).write_text(json.dumps(on_disk))
    capsys.readouterr()

    status = command.main(["extend", "--run-dir", str(run_dir), "--hours", hours, "--max-usd", "10"])
    printed = [line.split(" ", 1)[1] for line in capsys.readouterr().out.splitlines()]
    logged = records.lines(run_dir, extensions.EXTENSIONS, extensions.Extension)

    said = expected[4].format(limit=limit, guard=datetime.fromtimestamp(guard, UTC).isoformat())
    assert (seeded, status, extensions.deadline(run_dir, seed).utc - deadline) == (0, *expected[:2])
    assert ([line.event for line in logged], [line.estimate_usd for line in logged[:1]]) == expected[2:4]
    assert [line[: len(said)] for line in printed if line.startswith(("c4 (", "refused:"))] == [said]
