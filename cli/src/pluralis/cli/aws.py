"""AWS EC2 as the rental tools call it: the AWS CLI under the operator's profile, which the environment names
(`PROFILE_VARIABLE`), every call bounded, launching a G7e box with the owner's name on it, arming the box's own
deadline schedule, listing the boxes that carry that name for the watcher, and destroying a box only after reading its
owner and name back.

An account may enforce the ownership rule itself, and the tools hold to the strictest such account: one whose
permission set launches only with `Owner=<the session's userName>` on the instance and its volume, mutates only
resources tagged so, can't change a tag after creation, and refuses a tag on the network interface, so a launch that
tags the interface is refused whole. So every launch carries the tags in `--tag-specifications` on the instance and its
volume alone, the owner is the session's own userName, read from STS before the first launch, `CreatedBy` carries the
same name for the watcher, which finds the owner's boxes by it, and every destroy reads `Owner` and `Name` back and
leaves a box that doesn't match. No call here touches IAM; the guard's role and queue are the account's own, made by
its admin (`GuardTarget`).

Each box has two guards that need no laptop: `InstanceInitiatedShutdownBehavior=terminate` with a boot script that
powers the box off at its deadline (`user_data`), and a one-time EventBridge Scheduler schedule in the box's region,
`<owner>-guard-<purpose>-<run>-<n>`, that terminates that instance id alone at the deadline plus grace (`arm_guard`).
Ring placement arms no schedule yet (its seed's `--no-outside-guard`), and the host check reads the timer back over the
box's ssh (`TIMER_QUERY`). `extend` moves a running box's deadline: it writes
the extension file by rename, so a power loss leaves the old line or the new, and moves the timer, never past the
rental's cap and never earlier than the deadline the box holds. A box's port id, which
`pluralis.cli.placement.cloud.AwsProvider` lists and destroys it by, is `aws:<region>:<instance id>` (`box_id`).
"""

import json
import re
import shlex
import subprocess
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import Final, cast

from pluralis.cli import logins, stops
from pluralis.cli.box import Box
from pluralis.cli.deadline import Deadline, Wait
from pluralis.cli.provider import Listed, ProviderError
from pluralis.cli.rental import PreconditionError, fingerprint, setting

# why: the environment variable that names the AWS CLI profile every call that changes something runs under, as the
# operator's `.env` sets it; no profile is assumed
PROFILE_VARIABLE: Final = "AWS_PROFILE"
# why: an AWS CLI profile's name as the CLI's configuration file holds it: letters, digits, `.`, `_`, `@` and `-`,
# never a leading `-`, since the name goes after `--profile` as a word of its own
PROFILE_NAME: Final = re.compile(r"[A-Za-z0-9][A-Za-z0-9._@-]*")
AWS: Final = "aws"
INSTANCE_TYPE: Final = "g7e.2xlarge"
# why: the regions a box may rent in, each with the country its egress trace names: the three a guard's dead-letter
# queue is made in, one a region
REGIONS: Final = {"us-east-1": "US", "eu-west-2": "GB", "eu-central-1": "DE"}
# why: the image every box boots, Amazon's own with NVIDIA's open driver on Ubuntu 24.04, the newest of its name in
# each region
IMAGE_NAME: Final = "Deep Learning Base OSS Nvidia Driver GPU AMI (Ubuntu 24.04) *"
# why: a box's own ports, which no provider maps: ssh; the probe's three TCP ports and above them the ring's TCP port,
# the highest, which the host check takes for a TLS ring's link (`pluralis.cli.placement.ring_port.picked_ports`); and
# the ring's QUIC UDP port; the ones its security group opens (`pluralis.cli.aws_groups`)
SSH_PORT: Final = 22
RING_TCP_PORT: Final = 40003
TCP_PORTS: Final = (40000, 40001, 40002, RING_TCP_PORT)
UDP_PORT: Final = 40003
# why: the sshd drop-in a box boots with, read before the image's and cloud-init's own files, since sshd keeps the
# first value it reads: root logs in by key alone and no account by password
SSHD_DROP_IN: Final = "/etc/ssh/sshd_config.d/00-root-key.conf"
SSHD_KEY_ONLY: Final = "PermitRootLogin prohibit-password\nPasswordAuthentication no\n"
# units: seconds. An AWS call past AWS_TIMEOUT_S is a wedged CLI; a destroy looks AWS_LISTINGS times, LIST_PAUSE_S
# apart
AWS_TIMEOUT_S: Final = 120.0
LIST_PAUSE_S: Final = 15.0
AWS_LISTINGS: Final = 20
OWNER_TAG: Final = "Owner"
# why: the resources a launch tags, the only two an account that enforces the ownership rule lets a launch tag; the
# network interface goes with the instance, so it needs no tag of its own
TAGGED_RESOURCES: Final = ("instance", "volume")
# why: the word between the owner and the rest of a box's name in its schedule's name
GUARD_WORD: Final = "guard"
# why: the states of a box that may still bill, which every listing of ours reads
LIVE_STATES: Final = ("pending", "running", "shutting-down", "stopping", "stopped")
GONE: Final = "terminated"
# why: the boot script's own files on the root volume: the later deadline `gpu-run extend` writes, and systemd's
# folder for the timer and the service it starts
EXTENSION_FILE: Final = "/var/lib/deadline-guard/extension"
UNIT_DIR: Final = "/etc/systemd/system"
# why: the units the boot guard writes and an extension moves: `deadline-guard.service`, which powers the box off, and
# `deadline-guard.timer`, which starts it at the deadline
GUARD_UNIT: Final = "deadline-guard"
# units: seconds. A box that boots this close to its deadline powers off at once: the boot guard's timer starts only
# once cloud-init's boot stage ends, and a timer started after its one instant has passed never fires
ARM_MARGIN_S: Final = 300
TERMINATE_TARGET: Final = "arn:aws:scheduler:::aws-sdk:ec2:terminateInstances"
# why: the timer's object on systemd's bus, its unit's name escaped as the bus escapes a unit's name, each byte but a
# letter or a digit as `_` and its two hex digits
TIMER_OBJECT: Final = "/org/freedesktop/systemd1/unit/" + f"{GUARD_UNIT}.timer".replace("-", "_2d").replace(".", "_2e")
# why: the timer's state and its next instant read off systemd's bus, which busctl prints as `s "<state>"` and
# `t <microseconds>` in every locale and timestamp style; `systemctl show` prints the instant as a date in the box's
# own style whatever its --timestamp asks
_PROPERTY: Final = f"busctl get-property org.freedesktop.systemd1 {TIMER_OBJECT} org.freedesktop.systemd1"
TIMER_QUERY: Final = f"{_PROPERTY}.Unit ActiveState && {_PROPERTY}.Timer NextElapseUSecRealtime"


class AwsError(ProviderError):
    """An AWS CLI call that failed, timed out or answered with something it cannot read."""

    def __init__(self, call: Sequence[str], reason: str) -> None:
        super().__init__(f"aws {' '.join(call[:2])}: {reason}")


@dataclass(frozen=True, slots=True, kw_only=True)
class Aws:
    """The AWS CLI at `cli` in one region, every call under `profile`, PROFILE_VARIABLE's unless given and refused by
    name when that is unset (`rental.setting`), and bounded by AWS_TIMEOUT_S, by what is left of a rental's `deadline`
    when it has one, and, for a client that serves a call to a box (`public_address.Admission`), by that call's `wait`,
    its end and at once its stop."""

    region: str
    cli: str = "aws"
    profile: str = field(default_factory=partial(setting, PROFILE_VARIABLE, "AWS profile", PROFILE_NAME))
    deadline: Deadline | None = None
    wait: Wait | None = None

    @property
    def accounts(self) -> dict[str, str]:
        """The account every call reaches, as `rental.fingerprint` of its profile by the variable naming it, which a
        record keeps and a later step's client must match (`rental.same_accounts`)."""
        return {PROFILE_VARIABLE: fingerprint(self.profile)}

    def call(self, *args: str) -> object:
        """One call's JSON reply, None for a call that prints nothing; AwsError on a CLI that does not run, a non-zero
        exit, with the first 300 characters of its stderr on one line, after the lapse and the command that renews it
        when its whole stderr shows the SSO session lapsed (`logins.called`, which takes every finished call), a reply
        that is not JSON, or no answer within its bound, which is refused before it starts once the deadline has passed
        or the client's wait has ended, and cut at once at that wait's stop (`Wait.run`)."""
        timeout_s = AWS_TIMEOUT_S if self.deadline is None else self.deadline.bound(AWS_TIMEOUT_S)
        if timeout_s <= 0:
            raise AwsError(args, "the rental's deadline has passed, so no call starts")
        wait = Wait.of(timeout_s) if self.wait is None else self.wait.within(timeout_s)
        if (timeout_s := wait.left_s()) <= 0:
            raise AwsError(args, "its caller's wait has ended, so no call starts")
        argv = [self.cli, *args, "--profile", self.profile, "--region", self.region, "--output", "json"]
        try:  # boundary: the AWS CLI and its API; a hang and a reply that does not read are each a failed call
            done = wait.run(argv)
            lapse = logins.called(AWS, logins.AWS_SSO, self.profile, done)
            if done.returncode != 0:
                said = f"exit {done.returncode}: {' '.join(done.stderr.split())[:300]}"
                raise AwsError(args, said if lapse is None else f"{lapse} ({said})")
            return json.loads(done.stdout) if done.stdout.strip() else None
        except subprocess.TimeoutExpired as error:
            ended = "cut at its caller's stop" if wait.stopped else f"no answer within {timeout_s:.1f} s"
            raise AwsError(args, ended) from error
        except OSError as error:
            raise AwsError(args, f"the AWS CLI {self.cli} does not run ({error.strerror or error})") from error
        except json.JSONDecodeError as error:
            raise AwsError(args, "a reply that is not JSON") from error


def result_list(call: Sequence[str], reply: object, key: str) -> list[object]:
    """The list under `key` in the reply to `call`, which the AWS CLI prints for every answer of the operation, an
    empty listing's included (`{"Reservations": []}`). A reply without it raises AwsError naming the keys it holds: the
    CLI exits 0 and prints nothing, `null` or other keys for an HTTP 200 whose body holds none of the operation's
    reply, so such a reply is a failed call, never an empty listing."""
    fields = cast("dict[str, object]", reply) if isinstance(reply, dict) else {}
    rows = fields.get(key)
    if not isinstance(rows, list):
        raise AwsError(call, f"a reply without its {key} list (its keys: {', '.join(sorted(fields)) or 'none'})")
    return cast("list[object]", rows)


@dataclass(frozen=True, slots=True, kw_only=True)
class Identity:
    """The session's account and the userName the account writes in `Owner`, the last part of its role's ARN."""

    account: str
    owner: str


def identity(aws: Aws) -> Identity:
    """The session's identity from STS, refused when its ARN is not an assumed role's."""
    reply = aws.call("sts", "get-caller-identity")
    fields = cast("dict[str, object]", reply) if isinstance(reply, dict) else {}
    arn, account = fields.get("Arn"), fields.get("Account")
    if not isinstance(arn, str) or not isinstance(account, str) or ":assumed-role/" not in arn:
        raise AwsError(("sts", "get-caller-identity"), f"no assumed role's ARN in {reply!r}")
    return Identity(account=account, owner=arn.rsplit("/", 1)[-1])


@dataclass(frozen=True, slots=True, kw_only=True)
class Launch:
    """One box to launch: its name `<owner>-<purpose>-<run>-<n>`, its run, the session's owner, its deadline in UTC
    seconds, the instance type and image, its security groups, the rental's public key, its root disk in GB, and for a
    spot box the most it pays an hour in USD, None on demand."""

    name: str
    run: str
    owner: str
    deadline_utc: int
    instance_type: str
    image_id: str
    security_groups: Sequence[str]
    public_key: str
    disk_gb: int
    max_price: float | None = None


def tags(launch: Launch) -> list[dict[str, str]]:
    """The tags every resource of the launch carries from its create: the owner, the owner again as `CreatedBy`, which
    the watcher finds the owner's boxes by, the name, the run and the deadline the watcher compares."""
    return [
        {"Key": OWNER_TAG, "Value": launch.owner},
        {"Key": "CreatedBy", "Value": launch.owner},
        {"Key": "Name", "Value": launch.name},
        {"Key": "Run", "Value": launch.run},
        {"Key": "Deadline", "Value": str(launch.deadline_utc)},
    ]


def boot_guard(deadline_utc: int, *, unit_dir: str = UNIT_DIR, extension_file: str = EXTENSION_FILE) -> str:
    """The shell script the box runs at every boot, before anything else. Its deadline is the later of `deadline_utc`
    and the first line of `extension_file` when that line is an epoch in seconds. When the deadline is past, or within
    ARM_MARGIN_S, it powers the box off; otherwise it writes a systemd timer in `unit_dir` for that instant and starts
    it, and powers the box off when a step of that fails, through an exit trap the timer's start clears, so no box runs
    on without its timer. It says which it did on its output, and a write that fails there, cloud-init's pipe gone or
    closed, never stops the power-off. It runs inside cloud-init, which systemd orders before sysinit.target, and a
    timer's start waits for sysinit.target, so the start passes `--no-block` and returns once the job is queued;
    without it the boot stops there, sshd never starts and no timer is armed. `unit_dir` and `extension_file` are the
    box's own paths everywhere but in tests."""
    units, extension, unit = shlex.quote(unit_dir), shlex.quote(extension_file), GUARD_UNIT
    power_off = "exec systemctl --no-block poweroff"
    return (
        f"set -eu; d={deadline_utc}; e=0; if [ -r {extension} ]; then IFS= read -r e < {extension} || true; fi; "
        'case $e in \'\'|0*|*[!0-9]*) e=0 ;; esac; if [ "$e" -gt "$d" ]; then d=$e; fi; '
        f'if [ "$(date +%s)" -ge "$((d - {ARM_MARGIN_S}))" ]; then '
        f'(echo "deadline guard: $d is past or close; powering off") 2>/dev/null || :; {power_off}; fi; '
        f"trap '(echo \"deadline guard: its timer did not arm; powering off\") 2>/dev/null || :; {power_off}' EXIT; "
        "printf '[Unit]\\nDescription=deadline guard\\n[Service]\\nType=oneshot\\n"
        "ExecStart=/usr/bin/systemctl poweroff\\n' "
        f"> {units}/{unit}.service; "
        "printf '[Unit]\\nDescription=deadline guard\\n[Timer]\\nOnCalendar=%s\\nAccuracySec=1s\\n' "
        f"\"$(date -u -d @$d '+%Y-%m-%d %H:%M:%S UTC')\" > {units}/{unit}.timer; "
        f"systemctl daemon-reload; systemctl --no-block start {unit}.timer; trap - EXIT; "
        '(echo "deadline guard: armed for $d") 2>/dev/null || :'
    )


def user_data(public_key: str, deadline_utc: int) -> str:
    """The cloud-config every box boots with: root's key alone (no key for the image's default user, no EC2 key pair),
    an sshd drop-in that takes root's key and no password, named to sort before the image's and cloud-init's own since
    sshd keeps the first value it reads, as GCP's startup script writes it (`gcp.startup_script`),
    `ec2-instance-connect` purged so no account principal can push a key, and the boot guard (`boot_guard`) as its
    first boot command, run on every boot."""
    config = {
        "disable_root": False,
        "ssh_deletekeys": True,
        "bootcmd": [["sh", "-c", boot_guard(deadline_utc)]],
        "write_files": [
            {"path": "/root/.ssh/authorized_keys", "content": public_key.strip() + "\n", "permissions": "0600"},
            {"path": SSHD_DROP_IN, "content": SSHD_KEY_ONLY, "permissions": "0644"},
        ],
        "runcmd": [["sh", "-c", "apt-get purge -y -qq ec2-instance-connect || true"]],
    }
    return "#cloud-config\n" + json.dumps(config, indent=1) + "\n"


def launch(aws: Aws, box: Launch) -> str:
    """Launch `box` and return its instance id: one instance under the box's name as its `ClientToken`, so a retried
    call returns the same box, tagged with `tags` on the instance and its volume (TAGGED_RESOURCES), IMDSv2 required,
    terminated by its own shutdown, its gp3 root volume deleted with it, and for a spot box a one-time request at its
    `max_price` that terminates on interruption, since a persistent one relaunches a box no guard names. The tag
    specifications go as one JSON list, the form the CLI reads as JSON; a JSON tag list inside its shorthand form is
    refused before any request."""
    specs = json.dumps([{"ResourceType": kind, "Tags": tags(box)} for kind in TAGGED_RESOURCES], separators=(",", ":"))
    spot = {
        "SpotInstanceType": "one-time",
        "InstanceInterruptionBehavior": "terminate",
        "MaxPrice": f"{box.max_price}",
    }
    market = (
        []
        if box.max_price is None
        else ["--instance-market-options", json.dumps({"MarketType": "spot", "SpotOptions": spot})]
    )
    reply = aws.call(
        "ec2",
        "run-instances",
        "--image-id",
        box.image_id,
        "--instance-type",
        box.instance_type,
        "--count",
        "1",
        "--client-token",
        box.name,
        "--security-group-ids",
        *box.security_groups,
        "--instance-initiated-shutdown-behavior",
        "terminate",
        "--metadata-options",
        "HttpTokens=required,HttpPutResponseHopLimit=1,HttpEndpoint=enabled",
        "--block-device-mappings",
        json.dumps(
            [
                {
                    "DeviceName": "/dev/sda1",
                    "Ebs": {"VolumeSize": box.disk_gb, "VolumeType": "gp3", "DeleteOnTermination": True},
                }
            ]
        ),
        "--user-data",
        user_data(box.public_key, box.deadline_utc),
        "--tag-specifications",
        specs,
        *market,
    )
    instances = cast("dict[str, list[dict[str, object]]]", reply).get("Instances") if isinstance(reply, dict) else None
    instance_id = instances[0].get("InstanceId") if instances else None
    if not isinstance(instance_id, str):
        raise AwsError(("ec2", "run-instances"), f"no instance id in {json.dumps(reply)[:200]}")
    return instance_id


def guard_name(name: str, owner: str) -> str:
    """The schedule's name for `owner`'s box `<owner>-<purpose>-<run>-<n>`: `<owner>-guard-<purpose>-<run>-<n>`, so
    the owner's name leads it as it leads the box's."""
    return f"{owner}-{GUARD_WORD}-{name.removeprefix(f'{owner}-')}"


@dataclass(frozen=True, slots=True, kw_only=True)
class GuardTarget:
    """What a box's schedule acts through in the session's `account`: the IAM `role` it terminates the box under and
    the SQS `queue` a failed invocation goes to in the box's region, both the account's own, made by its admin."""

    account: str
    role: str
    queue: str


def arm_guard(aws: Aws, instance_id: str, name: str, *, owner: str, at_utc: int, target: GuardTarget) -> str:
    """Create `owner`'s box's one-time schedule in its own region (`guard_name`), at `at_utc` (the deadline plus
    grace), which terminates `instance_id` alone through the target's role, a failed invocation going to its queue, the
    schedule deleted once it ran; return its name. A reply without the schedule's ARN raises AwsError, since the CLI
    prints nothing for an HTTP 200 whose body isn't the create's reply, and such a box would be counted guarded with no
    schedule."""
    schedule = guard_name(name, owner)
    at = datetime.fromtimestamp(at_utc, UTC).strftime("%Y-%m-%dT%H:%M:%S")
    account = target.account
    action = {
        "Arn": TERMINATE_TARGET,
        "RoleArn": f"arn:aws:iam::{account}:role/{target.role}",
        "Input": json.dumps({"InstanceIds": [instance_id]}),
        "DeadLetterConfig": {"Arn": f"arn:aws:sqs:{aws.region}:{account}:{target.queue}"},
    }
    reply = aws.call(
        "scheduler",
        "create-schedule",
        "--name",
        schedule,
        "--schedule-expression",
        f"at({at})",
        "--schedule-expression-timezone",
        "UTC",
        "--flexible-time-window",
        "Mode=OFF",
        "--action-after-completion",
        "DELETE",
        "--target",
        json.dumps(action),
    )
    arn = cast("dict[str, object]", reply).get("ScheduleArn") if isinstance(reply, dict) else None
    if not isinstance(arn, str):
        raise AwsError(("scheduler", "create-schedule"), f"no schedule ARN in {json.dumps(reply)[:200]}")
    return schedule


def owned(aws: Aws, owner: str, *, run: str | None = None) -> dict[str, dict[str, object]]:
    """The boxes in this region that carry `owner` (and `run`, when given) and may still bill, by instance id, each
    with its state, tags, public address and launch time: what the watcher reads and what settles an unknown launch.
    Read-only; no box outside the filter is ever returned."""
    filters = [f"Name=tag:{OWNER_TAG},Values={owner}", f"Name=instance-state-name,Values={','.join(LIVE_STATES)}"]
    filters += [f"Name=tag:Run,Values={run}"] if run is not None else []
    reply = aws.call("ec2", "describe-instances", "--filters", *filters)
    return _instances(reply)


def _instances(reply: object) -> dict[str, dict[str, object]]:
    """describe-instances' reply as rows by instance id: state, tags as a mapping, public address and launch time. A
    reply without its Reservations list raises AwsError (`result_list`)."""
    found: dict[str, dict[str, object]] = {}
    for reservation in result_list(("ec2", "describe-instances"), reply, "Reservations"):
        held = (
            cast("dict[str, list[object]]", reservation).get("Instances", []) if isinstance(reservation, dict) else []
        )
        for row in held:
            fields = cast("dict[str, object]", row) if isinstance(row, dict) else {}
            instance_id = fields.get("InstanceId")
            if not isinstance(instance_id, str):
                continue
            state = cast("dict[str, object]", fields.get("State") or {}).get("Name")
            pairs = cast("list[dict[str, str]]", fields.get("Tags") or [])
            found[instance_id] = {
                "state": state,
                "tags": {pair.get("Key", ""): pair.get("Value", "") for pair in pairs},
                "public_ip": fields.get("PublicIpAddress"),
                "launched": fields.get("LaunchTime"),
            }
    return found


def tag_refusal(row: Mapping[str, object], *, owner: str, name: str) -> str | None:
    """Why a listed box is not this rental's: its `Owner` or `Name` read back is another, or missing; None when both
    match."""
    held = cast("dict[str, str]", row.get("tags") or {})
    for key, wanted in ((OWNER_TAG, owner), ("Name", name)):
        if held.get(key) != wanted:
            return f"its {key} tag reads {held.get(key)!r}, not {wanted!r}"
    return None


def by_id(aws: Aws, instance_id: str) -> dict[str, object] | None:
    """The box `instance_id` names in this region, as `owned` gives a row, whatever its state; None when AWS's reply
    names no box under that id, which `destroy` counts a failed read and an owner read counts not this run's. AwsError
    when the read fails, as it does for an id AWS doesn't know, or for a reply without its Reservations list."""
    return _instances(aws.call("ec2", "describe-instances", "--instance-ids", instance_id)).get(instance_id)


def destroy(
    aws: Aws, instance_id: str, name: str, *, owner: str, pause_s: float = LIST_PAUSE_S, schedule: bool = True
) -> str | None:
    """Terminate this rental's box after reading its owner and name back, wait until it reads `terminated`, then
    delete its schedule unless the rental armed none (`schedule`). None when it is gone; otherwise why the operator
    must look, a box whose tags read back as another's among them, which is left alone. Only a box read `terminated` is
    gone: EC2 answers `--instance-ids` with the box, terminated for about an hour after, InvalidInstanceID.NotFound, or
    a reply without a box the session doesn't own (the CLI's describe-instances help), so a reply that names no such
    box is a failed read, never proof that it is gone."""
    try:  # boundary: the provider while a box is destroyed; a failed call is why the box is left
        for _ in range(AWS_LISTINGS):
            row = by_id(aws, instance_id)
            if row is None:
                return f"{instance_id}: the provider's reply names no such box, so it isn't proven gone"
            if row["state"] == GONE:
                if schedule:
                    _drop_guard(aws, name, owner)
                return None
            if (refused := tag_refusal(row, owner=owner, name=name)) is not None:
                return f"{instance_id}: {refused}; it was left alone"
            if row["state"] != "shutting-down":
                aws.call("ec2", "terminate-instances", "--instance-ids", instance_id)
            stops.pause(pause_s if aws.deadline is None else aws.deadline.bound(pause_s))
    except AwsError as error:
        return f"the destroy failed on the provider: {error}"
    return f"{instance_id} still not terminated after {AWS_LISTINGS} listings"


def _drop_guard(aws: Aws, name: str, owner: str) -> None:
    """Delete `owner`'s box's schedule when it is still listed; one that ran deleted itself, one never armed is absent.
    A reply without its Schedules list raises AwsError (`result_list`)."""
    schedule = guard_name(name, owner)
    reply = aws.call("scheduler", "list-schedules", "--name-prefix", schedule)
    rows = cast("list[dict[str, object]]", result_list(("scheduler", "list-schedules"), reply, "Schedules"))
    if any(row.get("Name") == schedule for row in rows):
        aws.call("scheduler", "delete-schedule", "--name", schedule)


def newest_image(aws: Aws) -> str:
    """The id of the newest available x86_64 image of IMAGE_NAME that Amazon publishes in this region, refused when
    there is none."""
    filters = [f"Name=name,Values={IMAGE_NAME}", "Name=state,Values=available", "Name=architecture,Values=x86_64"]
    reply = aws.call("ec2", "describe-images", "--owners", "amazon", "--filters", *filters)
    rows = cast("list[dict[str, object]]", result_list(("ec2", "describe-images"), reply, "Images"))
    dated = [(str(row.get("CreationDate", "")), row.get("ImageId")) for row in rows]
    found = max((pair for pair in dated if isinstance(pair[1], str)), default=None)
    if found is None:
        raise AwsError(("ec2", "describe-images"), f"no image named {IMAGE_NAME!r} in {aws.region}")
    return cast("str", found[1])


def box_id(region: str, instance_id: str) -> str:
    """The port's id of an AWS box: `aws:<region>:<instance id>`."""
    return f"{AWS}:{region}:{instance_id}"


def listed_from_aws(row: Mapping[str, object]) -> Listed:
    """One row of `owned` as the port lists a box, its label the `Name` tag: starting while pending; running with its
    public address, ssh on SSH_PORT and its own ports, which nothing maps; lost when it runs with no public address, or
    stops or terminates, which a box terminated on its own shutdown does."""
    label = cast("dict[str, str]", row.get("tags") or {}).get("Name")
    state, address = row.get("state"), row.get("public_ip")
    if state == "pending":
        return Listed(label=label, state="starting")
    if state != "running":
        return Listed(label=label, state="lost", note=f"the provider shows it {state}")
    if not isinstance(address, str):
        return Listed(label=label, state="lost", note="it runs with no public IPv4 address")
    return Listed(
        label=label,
        state="running",
        public_ip=address,
        ssh_port=SSH_PORT,
        tcp_ports={str(port): port for port in TCP_PORTS},
        udp_ports={str(UDP_PORT): UDP_PORT},
    )


def timer_refusal(text: str, deadline_utc: int) -> str | None:
    """Why TIMER_QUERY's output `text` does not show the box's deadline timer active and due at `deadline_utc`: the
    last `s "<state>"` line busctl printed, its ActiveState, and the last `t <microseconds>` line, its
    NextElapseUSecRealtime, each property's type its own; None when they read active and `deadline_utc` in
    microseconds. Unverified: systemd 255 on the image gives the timer's calendar instant there to the microsecond,
    which a live box's first check shows."""
    lines = text.splitlines()
    states = [line[3:-1] for line in lines if line.startswith('s "') and line.endswith('"')]
    dues = [int(line[2:]) for line in lines if line.startswith("t ") and line[2:].isdecimal()]
    state, due = (states[-1] if states else None), (dues[-1] if dues else None)
    if state != "active":
        return f"its deadline timer is {state or 'missing'}, not active"
    if due is None:
        return "its deadline timer names no next instant"
    if due != deadline_utc * 1_000_000:
        return f"its deadline timer fires at epoch microsecond {due}, not {deadline_utc * 1_000_000}"
    return None


def extension_script(
    deadline_utc: int, *, cap_utc: int, unit_dir: str = UNIT_DIR, extension_file: str = EXTENSION_FILE
) -> str:
    """The shell script that moves a running box's deadline to `deadline_utc`: it writes the extension file the boot
    guard reads at every boot beside it and renames it over the old, so a power loss leaves one whole line, writes the
    timer for the new instant the same way and restarts it, stopping at the first step that fails. Refused before any
    script when the new deadline is past `cap_utc`, the rental's cap, or within ARM_MARGIN_S of now, since a timer
    started past its one instant never fires. The script refuses on the box, exit 3 before it writes, an instant
    earlier than the extension file's, read as the boot guard reads it, or within ARM_MARGIN_S of the box's clock: a
    script whose controller died with its ssh still under way can run after a later extension, and would otherwise put
    the box's deadline back, or arm a timer that never fires."""
    if deadline_utc > cap_utc:
        message = f"the deadline {deadline_utc} is past the rental's cap {cap_utc}; extend to {cap_utc} at most"
        raise PreconditionError(message)
    if deadline_utc <= time.time() + ARM_MARGIN_S:
        message = f"the deadline {deadline_utc} is past or within {ARM_MARGIN_S} s; extend to a later one"
        raise PreconditionError(message)
    units, extension, unit = shlex.quote(unit_dir), shlex.quote(extension_file), GUARD_UNIT
    folder = shlex.quote(str(Path(extension_file).parent))
    return (
        f"set -eu; d={deadline_utc}; mkdir -p {folder}; e=0; if [ -r {extension} ]; then IFS= read -r e < {extension} "
        "|| true; fi; case $e in ''|0*|*[!0-9]*) e=0 ;; esac; "
        'if [ "$e" -gt "$d" ]; then echo "not extended: the box\'s deadline $e is later than $d"; exit 3; fi; '
        f'if [ "$(date +%s)" -ge "$((d - {ARM_MARGIN_S}))" ]; then echo "not extended: $d is past or close"; exit 3; '
        "fi; "
        f"printf '%s\\n' \"$d\" > {extension}.new; "
        f"mv -f {extension}.new {extension}; "
        "printf '[Unit]\\nDescription=deadline guard\\n[Timer]\\nOnCalendar=%s\\nAccuracySec=1s\\n' "
        f"\"$(date -u -d @$d '+%Y-%m-%d %H:%M:%S UTC')\" > {units}/{unit}.timer.new; "
        f"mv -f {units}/{unit}.timer.new {units}/{unit}.timer; "
        f"systemctl daemon-reload; systemctl restart {unit}.timer"
    )


def extend(box: Box, deadline_utc: int, *, cap_utc: int, log: Path, timeout_s: float = AWS_TIMEOUT_S) -> str | None:
    """Move the box's deadline to `deadline_utc` over its ssh (`extension_script`) and read its timer back; None when
    it is armed there, otherwise why not: the old deadline then still stands at the next boot unless the file moved."""
    if (status := box.ssh(extension_script(deadline_utc, cap_utc=cap_utc), timeout_s=timeout_s, log=log)) != 0:
        return f"the extension exited {status}; see {log}"
    if (status := box.ssh(TIMER_QUERY, timeout_s=timeout_s, log=log)) != 0:
        return f"the timer's read exited {status}; see {log}"
    return timer_refusal(log.read_text(encoding="utf-8", errors="replace"), deadline_utc)
