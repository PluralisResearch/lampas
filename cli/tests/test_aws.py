"""The AWS provider's lifecycle against a stand-in AWS CLI program (`aws_stand_in.py`) that answers as an account that
enforces the ownership rule does, the narrowest boundary: a launch carries the owner's name on every resource it tags
and arms its own guards, a destroy reads the owner and name back and leaves any other box, the listing returns only
boxes with the owner's name that may still bill, and a reply without its operation's result is a failed call; and the
box's boot guard under a stand-in systemctl. The deadline is 4,070,908,800 (2099-01-01T00:00:00Z); the guard fires 660
s later, 00:11:00.
"""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from pluralis.cli import aws_groups, aws_prices
from pluralis.cli.aws import (
    Aws,
    AwsError,
    GuardTarget,
    Launch,
    arm_guard,
    boot_guard,
    destroy,
    extension_script,
    identity,
    launch,
    owned,
    timer_refusal,
)
from pluralis.cli.rental import PreconditionError

STAND_IN = Path(__file__).resolve().parents[2] / "tools" / "testing" / "tests" / "aws_stand_in.py"
DEADLINE = 4_070_908_800
KEY = "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIEXAMPLE erfan-place-0a1b2c3d-1"
GRACE = 660
ARMED = ["daemon-reload", "--no-block start deadline-guard.timer"]
# why: the role and dead-letter queue the stand-in account's admin made for the schedules, in its account
TARGET = GuardTarget(account="111122223333", role="ring-guard", queue="ring-guard-dlq")
# why: a deadline the test sets a minute after its own start, since the guard reads the clock
SOON = object()
# why: systemd as a script inside cloud-init's boot meets it: a call that starts a job and waits for it waits on
# sysinit.target, which waits on cloud-init itself, so it never returns; this stand-in records such a call as blocked
# and fails it, where systemd would hang the boot, and queues every other
SYSTEMCTL = """#!/bin/sh
case " $* " in
    *" --no-block "* | " daemon-reload ") printf '%s\\n' "$*" >> "$SYSTEMCTL_LOG" ;;
    *) printf 'blocked %s\\n' "$*" >> "$SYSTEMCTL_LOG"; exit 99 ;;
esac
"""


@pytest.fixture
def account(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The stand-in's state folder, with one box of another owner, teammate, already running, and the stand-in as the
    CLI."""
    state = {
        "instances": {
            "i-0000000000000ff00": {
                "state": "running",
                "tags": {"Owner": "teammate", "Name": "erfan-place-0a1b2c3d-1"},
                "token": "t",
            }
        },
        "schedules": {},
    }
    (tmp_path / "state.json").write_text(json.dumps(state))
    program = tmp_path / "aws"
    program.write_text(f"#!{sys.executable}\n" + STAND_IN.read_text())
    program.chmod(0o755)
    monkeypatch.setenv("STAND_IN_AWS", str(tmp_path))
    return tmp_path


def box(owner: str = "erfan", name: str = "erfan-place-0a1b2c3d-1", run: str = "0a1b2c3d") -> Launch:
    """A launch of one g7e.2xlarge under `name` in `run` for `owner`."""
    return Launch(
        name=name,
        run=run,
        owner=owner,
        deadline_utc=DEADLINE,
        instance_type="g7e.2xlarge",
        image_id="ami-04d7347cf1033bb39",
        security_groups=["sg-0a1b"],
        public_key=KEY,
        disk_gb=200,
    )


def with_state(home: Path, **more: object) -> None:
    """Add `more` to the stand-in account's state."""
    state = json.loads((home / "state.json").read_text())
    (home / "state.json").write_text(json.dumps(state | more))


def calls(home: Path, verb: str) -> list[list[str]]:
    """The stand-in's recorded calls of one verb."""
    rows = [json.loads(line) for line in (home / "calls.jsonl").read_text().splitlines()]
    return [row for row in rows if row[1] == verb]


def drop_group(aws: Aws, _: str) -> None:
    """The run's group dropped, found by its name and owner."""
    aws_groups.drop(aws, name="erfan-place-0a1b2c3d", owner="erfan")


def members_2_and_3(aws: Aws, group: str) -> None:
    """The run's group changed to admit members 192.0.2.2 and .3 beside the operator 198.51.100.7, which revokes .1's
    two rules, then authorizes .3's."""
    aws_groups.allow(aws, group, members=["192.0.2.2", "192.0.2.3"], operator="198.51.100.7")


@pytest.mark.model
@pytest.mark.assertion("AWS-1")
def test_a_launch_carries_erfans_name_on_every_resource_it_tags_and_arms_its_own_guards(account):
    """The session reads as erfan in account 111122223333; the launch, which the account refuses whole if it tags the
    network interface, tags the instance and its volume with Owner and CreatedBy erfan, Name, Run and Deadline
    4070908800 in the one JSON list the CLI reads, asks IMDSv2, terminate on its own shutdown, and boots with root's
    key, an sshd drop-in read first that takes root's key and no password, and the boot guard for that deadline as its
    one boot command; a second launch under the same name returns the same box; the guard is
    erfan-guard-place-0a1b2c3d-1 at 2099-01-01T00:11:00 UTC, terminating that id alone through the account's ring-guard
    role with the region's dead-letter queue ring-guard-dlq. A launch for another owner is refused by the account. A
    tag on the interface would refuse every launch; a tag missing on the volume, or a guard on another id, would leave
    a box no rule covers."""
    aws = Aws(region="us-east-1", cli=str(account / "aws"))

    session = identity(aws)
    first, again = launch(aws, box(session.owner)), launch(aws, box(session.owner))
    target = GuardTarget(account=session.account, role="ring-guard", queue="ring-guard-dlq")
    schedule = arm_guard(aws, first, "erfan-place-0a1b2c3d-1", owner="erfan", at_utc=DEADLINE + GRACE, target=target)
    (call, _) = calls(account, "run-instances")
    state = json.loads((account / "state.json").read_text())
    guard = state["schedules"][schedule]

    tags = {
        "Owner": "erfan",
        "CreatedBy": "erfan",
        "Name": "erfan-place-0a1b2c3d-1",
        "Run": "0a1b2c3d",
        "Deadline": "4070908800",
    }
    assert (session.account, session.owner, first, again) == ("111122223333", "erfan", "i-00000000000000002", first)
    assert (state["instances"][first]["tags"], state["instances"][first]["volume_tags"]) == (tags, tags)
    assert call[call.index("--instance-initiated-shutdown-behavior") + 1] == "terminate"
    assert call[call.index("--metadata-options") + 1].startswith("HttpTokens=required,HttpPutResponseHopLimit=1")
    user_data = call[call.index("--user-data") + 1]
    config = json.loads(user_data.removeprefix("#cloud-config\n"))
    assert user_data.startswith("#cloud-config\n")
    assert config["write_files"] == [
        {"path": "/root/.ssh/authorized_keys", "content": f"{KEY}\n", "permissions": "0600"},
        {
            "path": "/etc/ssh/sshd_config.d/00-root-key.conf",
            "content": "PermitRootLogin prohibit-password\nPasswordAuthentication no\n",
            "permissions": "0644",
        },
    ]
    assert config["bootcmd"] == [["sh", "-c", boot_guard(DEADLINE)]]
    assert (schedule, guard["expression"], guard["after"]) == (
        "erfan-guard-place-0a1b2c3d-1",
        "at(2099-01-01T00:11:00)",
        "DELETE",
    )
    assert guard["target"]["Input"] == '{"InstanceIds": ["i-00000000000000002"]}'
    assert guard["target"]["RoleArn"] == "arn:aws:iam::111122223333:role/ring-guard"
    assert guard["target"]["DeadLetterConfig"]["Arn"] == "arn:aws:sqs:us-east-1:111122223333:ring-guard-dlq"
    with pytest.raises(AwsError, match="UnauthorizedOperation"):
        launch(aws, box("teammate", "erfan-place-0a1b2c3d-2"))


@pytest.mark.model
@pytest.mark.assertion("AWS-2")
@pytest.mark.parametrize(
    ("target", "name", "expected", "states"),
    [
        pytest.param(
            "ours", "erfan-place-0a1b2c3d-1", None, ("terminated", "running"), id="ours-gone-and-its-guard-dropped"
        ),
        pytest.param(
            "i-0000000000000ff00",
            "erfan-place-0a1b2c3d-1",
            "its Owner tag reads 'teammate', not 'erfan'",
            ("running", "running"),
            id="another-owners-box-left-alone",
        ),
        pytest.param(
            "ours",
            "erfan-place-0a1b2c3d-9",
            "its Name tag reads 'erfan-place-0a1b2c3d-1', not 'erfan-place-0a1b2c3d-9'",
            ("running", "running"),
            id="another-name-left-alone",
        ),
    ],
)
def test_destroy_reads_the_owner_and_name_back_and_leaves_any_other_box(account, target, name, expected, states):
    """With our box launched and guarded beside a teammate's, a destroy of ours terminates it, waits until it reads
    terminated and deletes its guard; a destroy aimed at the teammate's box, or at ours under another name, reads the
    tags back, calls no terminate, and says why it left the box. A destroy that trusted the id alone would end a
    teammate's box the moment a record held the wrong id."""
    aws = Aws(region="us-east-1", cli=str(account / "aws"))
    ours = launch(aws, box())
    arm_guard(aws, ours, "erfan-place-0a1b2c3d-1", owner="erfan", at_utc=DEADLINE + GRACE, target=TARGET)
    instance_id = ours if target == "ours" else target

    left = destroy(aws, instance_id, name, owner="erfan", pause_s=0.0)
    state = json.loads((account / "state.json").read_text())

    assert left == (None if expected is None else f"{instance_id}: {expected}; it was left alone")
    assert (state["instances"][ours]["state"], state["instances"]["i-0000000000000ff00"]["state"]) == states
    assert (len(calls(account, "terminate-instances")), bool(state["schedules"])) == (
        (1, False) if expected is None else (0, True)
    )


@pytest.mark.model
@pytest.mark.assertion("AWS-2")
@pytest.mark.parametrize(
    ("fault", "said", "state", "terminates"),
    [
        pytest.param(
            {"ec2 describe-instances": [0, ""]},
            "aws ec2 describe-instances: ",
            "running",
            0,
            id="a-read-back-without-its-reservations",
        ),
        pytest.param(
            {"ec2 describe-instances": [0, "", {"Reservations": []}]},
            "names no such box",
            "running",
            0,
            id="a-read-back-that-names-no-box",
        ),
        pytest.param(
            {"scheduler list-schedules": [0, ""]},
            "aws scheduler list-schedules: ",
            "terminated",
            1,
            id="a-guard-listing-without-its-schedules",
        ),
    ],
)
def test_a_destroy_whose_reply_lacks_its_result_counts_neither_the_box_nor_its_guard_gone(
    account, fault, said, state, terminates
):
    """A destroy whose read-back of the box, or whose look for its guard after the terminate, is answered as the AWS
    CLI answers an HTTP 200 whose body holds none of the reply, exit 0 and nothing printed, says the destroy failed on
    that call, and one whose read-back holds an empty Reservations list, as EC2 answers for a box the session doesn't
    own, says the reply names no such box; each leaves the guard listed. Read as no box, the release recorded a live
    box destroyed with no terminate sent, so it billed until its boot guard; read as no schedule, the guard stayed
    armed with the box counted gone."""
    aws = Aws(region="us-east-1", cli=str(account / "aws"))
    ours = launch(aws, box())
    arm_guard(aws, ours, "erfan-place-0a1b2c3d-1", owner="erfan", at_utc=DEADLINE + GRACE, target=TARGET)
    (account / "faults.json").write_text(json.dumps(fault))

    left = destroy(aws, ours, "erfan-place-0a1b2c3d-1", owner="erfan", pause_s=0.0)
    held = json.loads((account / "state.json").read_text())

    assert said in (left or "")
    assert (held["instances"][ours]["state"], len(calls(account, "terminate-instances")), list(held["schedules"])) == (
        state,
        terminates,
        ["erfan-guard-place-0a1b2c3d-1"],
    )


@pytest.mark.model
@pytest.mark.assertion("AWS-3")
def test_the_listing_returns_only_boxes_with_erfans_name_that_may_still_bill(account):
    """Three boxes of ours, run 0a1b2c3d (two, one then destroyed) and run 9f8e7d6c, beside a teammate's: the run's
    listing holds its one live box, and the owner's listing both live boxes, never the teammate's or a terminated one.
    A listing wider than the owner's tag would show the watcher a teammate's box as ours."""
    aws = Aws(region="us-east-1", cli=str(account / "aws"))
    kept = launch(aws, box())
    ended = launch(aws, box(name="erfan-place-0a1b2c3d-2"))
    other = launch(aws, box(name="erfan-place-9f8e7d6c-1", run="9f8e7d6c"))
    destroy(aws, ended, "erfan-place-0a1b2c3d-2", owner="erfan", pause_s=0.0)

    run = owned(aws, "erfan", run="0a1b2c3d")
    everything = owned(aws, "erfan")

    assert sorted(run) == [kept] == ["i-00000000000000002"]
    assert sorted(everything) == [kept, other] == ["i-00000000000000002", "i-00000000000000004"]


@pytest.mark.model
@pytest.mark.assertion("AWS-4")
@pytest.mark.skipif(sys.platform != "linux", reason="the boot guard runs on the box's Linux, with GNU date")
@pytest.mark.parametrize(
    ("deadline", "extension", "units", "queued", "timer"),
    [
        pytest.param(
            DEADLINE, None, ".", ARMED, "OnCalendar=2099-01-01 00:00:00 UTC", id="deadline-ahead-arms-the-timer"
        ),
        pytest.param(
            DEADLINE,
            "4070912400\n4070916000\n",
            ".",
            ARMED,
            "OnCalendar=2099-01-01 01:00:00 UTC",
            id="a-later-first-line-moves-the-timer",
        ),
        pytest.param(
            1_000_000_000,
            "4070912400",
            ".",
            ARMED,
            "OnCalendar=2099-01-01 01:00:00 UTC",
            id="a-later-extension-outlives-a-passed-deadline",
        ),
        pytest.param(
            DEADLINE,
            "1000000000",
            ".",
            ARMED,
            "OnCalendar=2099-01-01 00:00:00 UTC",
            id="an-earlier-extension-keeps-the-deadline",
        ),
        pytest.param(1_000_000_000, None, ".", ["--no-block poweroff"], None, id="deadline-passed-powers-off"),
        pytest.param(
            1_000_000_000, "04070912400", ".", ["--no-block poweroff"], None, id="a-leading-zero-extension-is-ignored"
        ),
        pytest.param(SOON, None, ".", ["--no-block poweroff"], None, id="deadline-a-minute-ahead-powers-off"),
        pytest.param(
            DEADLINE, None, "missing", ["--no-block poweroff"], None, id="a-unit-folder-it-cannot-write-powers-off"
        ),
    ],
)
def test_the_boot_guard_queues_its_jobs_without_waiting_and_arms_the_later_deadline(
    tmp_path, deadline, extension, units, queued, timer
):
    """The boot guard under sh, with a systemctl that fails any start or power-off called without --no-block, as
    systemd would hang it inside cloud-init: a deadline ahead writes the service that powers off and a timer at that
    instant, and queues the timer's start; an extension file whose first line is 4070912400, an hour later, moves the
    timer to 01:00:00, and its second line (02:00:00) is never read; that extension also outlives a passed first
    deadline after a reboot; an extension earlier than the deadline keeps the deadline; a deadline passed (2001-09-09),
    or a minute ahead, inside the margin a timer may start too late to fire in, queues the power-off and writes no
    timer; a unit folder that doesn't exist, so no unit can be written there, queues the power-off. A start that waited
    would stop the boot before sshd with no timer armed, so the box would bill until someone found it; a guard that
    read the extension after its check would power off a box whose deadline was moved; one that stopped at a write it
    couldn't make would leave the box running with no timer."""
    (tmp_path / "bin").mkdir()
    (tmp_path / "bin" / "systemctl").write_text(SYSTEMCTL)
    (tmp_path / "bin" / "systemctl").chmod(0o755)
    if extension is not None:
        (tmp_path / "extension").write_text(extension)
    env = {**os.environ, "PATH": f"{tmp_path / 'bin'}:{os.environ['PATH']}", "SYSTEMCTL_LOG": str(tmp_path / "log")}
    at = int(time.time()) + 60 if deadline is SOON else deadline
    script = boot_guard(at, unit_dir=str(tmp_path / units), extension_file=str(tmp_path / "extension"))

    done = subprocess.run(["sh", "-c", script], env=env, capture_output=True, text=True, timeout=30, check=False)
    written, service = tmp_path / "deadline-guard.timer", tmp_path / "deadline-guard.service"

    assert (done.returncode, (tmp_path / "log").read_text().splitlines()) == (0, queued)
    assert (written.read_text().splitlines()[3] if written.exists() else None) == timer
    assert (service.read_text().splitlines()[4] if service.exists() else None) == (
        "ExecStart=/usr/bin/systemctl poweroff" if timer else None
    )


@pytest.mark.model
@pytest.mark.assertion("AWS-4")
@pytest.mark.skipif(sys.platform != "linux", reason="the boot guard runs on the box's Linux, with GNU date")
def test_the_boot_guard_powers_off_past_its_deadline_with_its_output_closed(tmp_path):
    """The boot guard past its deadline (2001-09-09), run with its standard output closed, as when cloud-init's output
    pipe is gone, still queues the power-off and exits 0. A guard whose power-off waited on its own message would leave
    the box up past its deadline with no timer, billing until someone found it."""
    (tmp_path / "bin").mkdir()
    (tmp_path / "bin" / "systemctl").write_text(SYSTEMCTL)
    (tmp_path / "bin" / "systemctl").chmod(0o755)
    env = {**os.environ, "PATH": f"{tmp_path / 'bin'}:{os.environ['PATH']}", "SYSTEMCTL_LOG": str(tmp_path / "log")}
    script = boot_guard(1_000_000_000, unit_dir=str(tmp_path), extension_file=str(tmp_path / "extension"))

    done = subprocess.run(["sh", "-c", f"exec >&-; {script}"], env=env, capture_output=False, timeout=30, check=False)

    assert (done.returncode, (tmp_path / "log").read_text().splitlines()) == (0, ["--no-block poweroff"])


@pytest.mark.model
@pytest.mark.assertion("AWS-1")
def test_a_spot_launch_is_a_one_time_request_at_its_max_price_on_a_gp3_disk(account):
    """A spot box launches as a one-time request at its MaxPrice, 2.4 USD an hour, that terminates on interruption,
    its 200 GB root disk gp3 and deleted with it. A persistent request would relaunch a box no guard names after a
    terminate, and a disk of the image's default type would bill at a price the seed never read."""
    aws = Aws(region="us-east-1", cli=str(account / "aws"))

    launch(aws, Launch(**{**{f: getattr(box(), f) for f in Launch.__dataclass_fields__}, "max_price": 2.4}))
    (call,) = calls(account, "run-instances")

    assert json.loads(call[call.index("--instance-market-options") + 1]) == {
        "MarketType": "spot",
        "SpotOptions": {
            "SpotInstanceType": "one-time",
            "InstanceInterruptionBehavior": "terminate",
            "MaxPrice": "2.4",
        },
    }
    assert json.loads(call[call.index("--block-device-mappings") + 1]) == [
        {"DeviceName": "/dev/sda1", "Ebs": {"VolumeSize": 200, "VolumeType": "gp3", "DeleteOnTermination": True}}
    ]


@pytest.mark.model
@pytest.mark.assertion("AWS-5")
def test_a_runs_group_admits_exactly_its_members_and_the_operator_and_shuts_a_gone_address_first(account):
    """The run's group is made once with Owner, CreatedBy, Name and Run on it, and found again by name and owner; its
    rules for members 192.0.2.1 and 192.0.2.2 and operator 198.51.100.7 are the probe's TCP ports with the ring's TCP
    port (40000 to 40003), the UDP port and ICMP echo (type 8, every code) from each member, and ssh, the ring's TCP
    port and UDP from the operator, nine /32 rules worked out by hand; when member .1 is replaced by .3, its three
    rules are revoked before .3's are authorized; a shut that keeps the members the group admits, with the operator
    measured since at 203.0.113.9, moves its three rules there and keeps the members' six; 19 members fill the
    group's 60 rules, and 20 members, 63 rules, are refused before any call. A group that kept a gone address would
    let whoever holds it next reach the ring's ports; one opened to a range would let anyone; one that gave a member
    ssh would let one box reach another's sshd, which the operator alone reaches; one that kept the operator's old
    address would refuse its machine's ssh from the new one; one without the ring's TCP port would shut a TLS ring's
    links out."""
    aws = Aws(region="us-east-1", cli=str(account / "aws"))

    group = aws_groups.run_group(aws, name="erfan-place-0a1b2c3d", owner="erfan", run="0a1b2c3d")
    again = aws_groups.run_group(aws, name="erfan-place-0a1b2c3d", owner="erfan", run="0a1b2c3d")
    aws_groups.allow(aws, group, members=["192.0.2.1", "192.0.2.2"], operator="198.51.100.7")
    first = json.loads((account / "state.json").read_text())["groups"][group]
    aws_groups.allow(aws, group, members=["192.0.2.2", "192.0.2.3"], operator="198.51.100.7")
    second = json.loads((account / "state.json").read_text())["groups"][group]
    changes = [row[1] for row in json.loads(f"[{','.join((account / 'calls.jsonl').read_text().splitlines())}]")]
    aws_groups.shut(aws, name="erfan-place-0a1b2c3d", owner="erfan", members=None, operator="203.0.113.9")
    third = json.loads((account / "state.json").read_text())["groups"][group]
    aws_groups.allow(aws, group, members=[f"192.0.2.{n}" for n in range(19)], operator="198.51.100.7")
    full = json.loads((account / "state.json").read_text())["groups"][group]["rules"]

    assert (again, first["tags"]) == (
        group,
        {"Owner": "erfan", "CreatedBy": "erfan", "Name": "erfan-place-0a1b2c3d", "Run": "0a1b2c3d"},
    )
    assert sorted(first["rules"]) == [
        ["icmp", 8, -1, "192.0.2.1/32"],
        ["icmp", 8, -1, "192.0.2.2/32"],
        ["tcp", 22, 22, "198.51.100.7/32"],
        ["tcp", 40000, 40003, "192.0.2.1/32"],
        ["tcp", 40000, 40003, "192.0.2.2/32"],
        ["tcp", 40003, 40003, "198.51.100.7/32"],
        ["udp", 40003, 40003, "192.0.2.1/32"],
        ["udp", 40003, 40003, "192.0.2.2/32"],
        ["udp", 40003, 40003, "198.51.100.7/32"],
    ]
    assert sorted(set(map(tuple, second["rules"])) ^ set(map(tuple, first["rules"]))) == [
        ("icmp", 8, -1, "192.0.2.1/32"),
        ("icmp", 8, -1, "192.0.2.3/32"),
        ("tcp", 40000, 40003, "192.0.2.1/32"),
        ("tcp", 40000, 40003, "192.0.2.3/32"),
        ("udp", 40003, 40003, "192.0.2.1/32"),
        ("udp", 40003, 40003, "192.0.2.3/32"),
    ]
    assert changes[-2:] == ["revoke-security-group-ingress", "authorize-security-group-ingress"]
    assert sorted(third["rules"]) == [
        ["icmp", 8, -1, "192.0.2.2/32"],
        ["icmp", 8, -1, "192.0.2.3/32"],
        ["tcp", 22, 22, "203.0.113.9/32"],
        ["tcp", 40000, 40003, "192.0.2.2/32"],
        ["tcp", 40000, 40003, "192.0.2.3/32"],
        ["tcp", 40003, 40003, "203.0.113.9/32"],
        ["udp", 40003, 40003, "192.0.2.2/32"],
        ["udp", 40003, 40003, "192.0.2.3/32"],
        ["udp", 40003, 40003, "203.0.113.9/32"],
    ]
    assert len(full) == aws_groups.RULES_LIMIT
    with pytest.raises(AwsError, match="63 rules, over the 60"):
        aws_groups.allow(aws, group, members=[f"192.0.2.{n}" for n in range(20)], operator="198.51.100.7")


@pytest.mark.model
@pytest.mark.assertion("AWS-8")
@pytest.mark.parametrize(
    ("fault", "printed", "act"),
    [
        pytest.param("ec2 describe-instances", [], lambda aws, _: owned(aws, "erfan"), id="the-boxes-listing"),
        pytest.param("ec2 describe-security-groups", [], drop_group, id="the-groups-listing"),
        pytest.param("ec2 describe-security-groups", [], members_2_and_3, id="the-groups-rules-read-back"),
        pytest.param(
            "ec2 describe-security-groups",
            [{"SecurityGroups": []}],
            members_2_and_3,
            id="the-groups-rules-read-back-naming-no-group",
        ),
        pytest.param("ec2 revoke-security-group-ingress", [], members_2_and_3, id="a-revoke"),
        pytest.param("ec2 authorize-security-group-ingress", [], members_2_and_3, id="an-authorize"),
        pytest.param("ec2 delete-security-group", [], drop_group, id="the-groups-delete"),
        pytest.param(
            "scheduler create-schedule",
            [],
            lambda aws, _: arm_guard(
                aws, "i-0000000000000ff00", "erfan-place-0a1b2c3d-1", owner="erfan", at_utc=DEADLINE, target=TARGET
            ),
            id="the-guards-schedule",
        ),
    ],
)
def test_a_reply_without_its_operations_result_is_a_failed_call(account, fault, printed, act):
    """With the run's group admitting members 192.0.2.1 and .2, a call answered as the AWS CLI 2.36.8 answers an HTTP
    200 whose body holds none of the operation's reply, exit 0 and nothing printed, raises AwsError naming the call:
    the boxes' listing, the group's listing for its drop, its rules read back, a revoke, an authorize, the group's
    delete and a guard's schedule; so does a read-back of the group's rules whose reply names no group. Read as an
    empty answer or a done action, the release's listing named no box and no provider left while one billed, the gone
    .1 stayed admitted while the release said the rules were shut, and a box counted a guard it never had."""
    aws = Aws(region="us-east-1", cli=str(account / "aws"))
    group = aws_groups.run_group(aws, name="erfan-place-0a1b2c3d", owner="erfan", run="0a1b2c3d")
    aws_groups.allow(aws, group, members=["192.0.2.1", "192.0.2.2"], operator="198.51.100.7")
    (account / "faults.json").write_text(json.dumps({fault: [0, "", *printed]}))

    with pytest.raises(AwsError, match=f"^aws {fault}: "):
        act(aws, group)


@pytest.mark.model
@pytest.mark.assertion("AWS-6")
@pytest.mark.parametrize(
    ("market", "state", "expected"),
    [
        pytest.param(
            "on-demand",
            {"prices": {"instance:us-east-1": "3.36312", "gp3:us-east-1": "0.073"}},
            (3.36312, None, 3.37452),
            id="on-demand-from-the-price-list",
        ),
        pytest.param(
            "spot",
            {
                "prices": {"gp3:us-east-1": "0.073"},
                "spot": {
                    "us-east-1": [
                        {"AvailabilityZone": "us-east-1a", "SpotPrice": "1.60", "Timestamp": "2026-11-11T00:00:00Z"},
                        {"AvailabilityZone": "us-east-1a", "SpotPrice": "2.40", "Timestamp": "2026-11-10T00:00:00Z"},
                        {"AvailabilityZone": "us-east-1b", "SpotPrice": "1.92", "Timestamp": "2026-11-11T00:00:00Z"},
                    ]
                },
            },
            (2.4, 2.4, 2.4114),
            id="spot-at-the-dearest-zones-latest-price-plus-the-margin",
        ),
    ],
)
def test_an_offer_prices_the_box_its_disk_and_its_address(account, market, state, expected):
    """Under the read-only profile, an on-demand g7e.2xlarge in us-east-1 reads 3.36312 USD an hour from the Price List
    and its 64 GB gp3 disk 0.073 USD a GB-month, 0.0064 an hour, so with the address's 0.005 the box costs 3.37452 an
    hour; on spot, each zone's latest price (1.60 in a, an older 2.40 passed over, 1.92 in b), the dearest times 1.25
    is the MaxPrice, 2.4, which the cap counts. The stand-in's Price List holds the box and the disk under other terms
    and in another region beside them, so the box's six filters and the disk's three each read one product only when
    all are sent. A Price List reply of no product is refused by name. A price that left the disk or the address out,
    or a spot price from an old row or the cheapest zone, would let the run pass its cap, and a filter left out or
    changed would price another box."""
    with_state(account, **state)

    found = aws_prices.offer("us-east-1", market, cli=str(account / "aws"), profile="example-read")

    assert (found.instance_usd_per_hour, found.max_price, found.usd_per_hour(64)) == pytest.approx(expected)
    with_state(account, prices={})
    with pytest.raises(AwsError, match="0 products for gp3 in us-east-1, not one"):
        aws_prices.offer("us-east-1", market, cli=str(account / "aws"), profile="example-read")


@pytest.mark.model
@pytest.mark.assertion("AWS-6")
@pytest.mark.parametrize("price", ["0", "-1.5", "NaN", "Infinity"], ids=["zero", "negative", "nan", "infinite"])
def test_a_spot_price_that_is_no_finite_price_above_zero_is_refused(account, price):
    """A spot price history whose newest row in us-east-1b reads 0, a negative price, NaN or infinity is refused by
    name, beside a sound 1.60 in us-east-1a. A MaxPrice of 0 would count the box as free against the cap, and one of
    NaN would pass every comparison with the cap, so the seed would rent past it."""
    rows = [
        {"AvailabilityZone": "us-east-1a", "SpotPrice": "1.60", "Timestamp": "2026-11-11T00:00:00Z"},
        {"AvailabilityZone": "us-east-1b", "SpotPrice": price, "Timestamp": "2026-11-11T00:00:00Z"},
    ]
    with_state(account, prices={"gp3:us-east-1": "0.073"}, spot={"us-east-1": rows})

    with pytest.raises(AwsError, match=f"a spot price of '{price}' in us-east-1b, no finite price above 0"):
        aws_prices.offer("us-east-1", "spot", cli=str(account / "aws"), profile="example-read")


@pytest.mark.unit
@pytest.mark.assertion("AWS-7")
@pytest.mark.parametrize(
    ("text", "refusal"),
    [
        pytest.param('s "active"\nt 4070909460000000\n', "passes", id="armed"),
        pytest.param('s "inactive"\nt 18446744073709551615\n', "its deadline timer is inactive", id="off"),
        pytest.param("", "its deadline timer is missing", id="never-written"),
        pytest.param(
            's "active"\nt 4070909400000000\n',
            "its deadline timer fires at epoch microsecond 4070909400000000, not 4070909460000000",
            id="other-instant",
        ),
    ],
)
def test_the_host_check_reads_the_boxs_timer_armed_for_its_deadline(text, refusal):
    """busctl's two reads of the timer, its ActiveState and its NextElapseUSecRealtime in microseconds, read armed only
    active and due at the guard's instant, 4070909460 s: inactive (due at no instant, 2^64 - 1), never written, or due
    a minute early, each refused by name. A check that took any active timer would admit a box whose guard fires at
    another instant than its record says, and one that compared the microseconds with the seconds would refuse every
    armed box."""
    assert (timer_refusal(text, 4_070_909_460) or "passes").startswith(refusal)


@pytest.mark.model
@pytest.mark.assertion("AWS-7")
@pytest.mark.skipif(sys.platform != "linux", reason="the extension runs on the box's Linux, with GNU date")
def test_an_extension_renames_the_file_and_timer_into_place_and_restarts_the_timer(tmp_path):
    """Moving the deadline to 4070912400 (01:00:00) under sh, over the extension file and the timer an earlier deadline
    left, writes each whole and renames it into place, a new inode where the old file stood, moves the timer to that
    instant and restarts it; a deadline past the rental's cap, or one inside the arming margin, is refused before any
    script. A file written in place keeps its inode and could read as a short line after a power loss, which the boot
    guard ignores, and a deadline past the cap would let the box outlive the spend its guards were sized for."""
    (tmp_path / "bin").mkdir()
    (tmp_path / "bin" / "systemctl").write_text('#!/bin/sh\nprintf \'%s\\n\' "$*" >> "$SYSTEMCTL_LOG"\n')
    (tmp_path / "bin" / "systemctl").chmod(0o755)
    env = {**os.environ, "PATH": f"{tmp_path / 'bin'}:{os.environ['PATH']}", "SYSTEMCTL_LOG": str(tmp_path / "log")}
    extension, timer = tmp_path / "guard" / "extension", tmp_path / "deadline-guard.timer"
    extension.parent.mkdir()
    extension.write_text("4070909460\n")
    timer.write_text("[Timer]\nOnCalendar=2099-01-01 00:11:00 UTC\n")
    old = (extension.stat().st_ino, timer.stat().st_ino)
    script = extension_script(
        4_070_912_400, cap_utc=4_070_912_400, unit_dir=str(tmp_path), extension_file=str(extension)
    )

    done = subprocess.run(["sh", "-c", script], env=env, capture_output=True, text=True, timeout=30, check=False)

    assert (done.returncode, extension.read_text(), sorted(p.name for p in extension.parent.iterdir())) == (
        0,
        "4070912400\n",
        ["extension"],
    )
    assert (extension.stat().st_ino == old[0], timer.stat().st_ino == old[1]) == (False, False)
    assert timer.read_text().splitlines()[3] == "OnCalendar=2099-01-01 01:00:00 UTC"
    assert (tmp_path / "log").read_text().splitlines() == ["daemon-reload", "restart deadline-guard.timer"]
    with pytest.raises(PreconditionError, match="past the rental's cap 4070912399"):
        extension_script(4_070_912_400, cap_utc=4_070_912_399)
    with pytest.raises(PreconditionError, match="past or within 300 s"):
        extension_script(int(time.time()) + 60, cap_utc=4_070_912_400)


@pytest.mark.model
@pytest.mark.assertion("AWS-7")
@pytest.mark.parametrize(
    ("held", "clock", "said"),
    [
        pytest.param("4070915000", "4070000000", "the box's deadline 4070915000 is later than 4070912400", id="later"),
        pytest.param("4070909460", "4070912200", "4070912400 is past or close", id="an-instant-past-on-the-box"),
    ],
)
def test_an_extension_never_puts_a_boxs_deadline_back_or_arms_a_past_timer(tmp_path, held, clock, said):
    """The extension to 4070912400 refuses on the box, exit 3 before it writes, when the box's extension file holds a
    later deadline, or when the box's clock (a stand-in date) is 200 s from the instant, inside the 300 s arming
    margin: the file, the timer and systemd are left as they were. A script whose controller died while its ssh ran on
    can reach the box after a later extension confirmed, and without this would put the deadline back, or arm a timer
    that never fires and leave the box billing past every deadline the records name."""
    (tmp_path / "bin").mkdir()
    (tmp_path / "bin" / "systemctl").write_text('#!/bin/sh\nprintf \'%s\\n\' "$*" >> "$SYSTEMCTL_LOG"\n')
    (tmp_path / "bin" / "date").write_text(f"#!/bin/sh\necho {clock}\n")
    (tmp_path / "bin" / "systemctl").chmod(0o755)
    (tmp_path / "bin" / "date").chmod(0o755)
    env = {**os.environ, "PATH": f"{tmp_path / 'bin'}:{os.environ['PATH']}", "SYSTEMCTL_LOG": str(tmp_path / "log")}
    extension, timer = tmp_path / "guard" / "extension", tmp_path / "deadline-guard.timer"
    extension.parent.mkdir()
    extension.write_text(f"{held}\n")
    timer.write_text("[Timer]\nOnCalendar=2099-01-01 00:11:00 UTC\n")
    script = extension_script(
        4_070_912_400, cap_utc=4_070_912_400, unit_dir=str(tmp_path), extension_file=str(extension)
    )

    done = subprocess.run(["sh", "-c", script], env=env, capture_output=True, text=True, timeout=30, check=False)

    assert (done.returncode, done.stdout.strip()) == (3, f"not extended: {said}")
    assert (extension.read_text(), timer.read_text(), (tmp_path / "log").exists()) == (
        f"{held}\n",
        "[Timer]\nOnCalendar=2099-01-01 00:11:00 UTC\n",
        False,
    )
