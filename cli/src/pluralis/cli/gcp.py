"""GCP Compute Engine as the rental tools call it: gcloud under the operator's configuration in their project, on
their network for the boxes, each named by the environment (CONFIGURATION_VARIABLE, PROJECT_VARIABLE,
NETWORK_VARIABLE), every call bounded, creating a spot box, a G4 or a C4D, with the owner's name on it and its
termination time as its guard, listing the boxes that carry the owner's name, and deleting a box only after reading its
name, labels and numeric id back.

Every call names the configuration and the project, so the active configuration, another account's, is never read or
switched. An organisation's policy may refuse a VM without the `createdby` label, so the label goes on at the create,
beside `run` and `deadline`. Any editor in the project can delete a VM or change a label, so labels alone are weak:
every destroy reads the name, the labels and the numeric id back and deletes by that id in the box's zone, since GCP
lets a new VM take a gone VM's name and a delete by name would reach it.

The guard needs no laptop, and takes one of two forms (`guard_flags`). A ring placement's box is spot with
`--instance-termination-action=DELETE` and `--termination-time` at the run's deletion instant, so GCP deletes it there,
disk and all, and deletes it at once on a preemption; until the deleting job's service account exists, the ring's boxes
delete on preemption rather than stop, and a lost box's recovery is the ring's spare and one replacement rental. A
single box of the CLI's `box` group (`pluralis.testing.gcp_rental`) keeps its disk instead: it stops at a preemption
and once its `--max-run-duration` has run since it last started, and `revive` starts it again with the duration set to
the time left, so its environment and any checkpoint survive a preemption; past its deadline a stopped box bills its
disk alone until it is deleted. A box takes no power-off timer: a stopped VM loses its termination time (gcloud's help:
"The terminationTimestamp is removed whenever the VM is stopped"), so a timer's power-off would leave its disk billing
with no guard. A running VM's termination time and run duration can't move (`set-scheduling` needs a stopped VM), so a
GCP box is never extended; a ring's time sits at the run's deletion instant, the guards' own with no cap, else where
the spend reaches the cap with every box billing on (`placement.cloud.limit_utc`).

GA gcloud can't label a boot disk at its create (`--create-disk` has no labels key there), so the boot disk is made by
the VM's create, named as the VM, so it carries the owner's name from its create, and deleted with it, so no disk
outlives its VM; its labels go on right after (`label_disk`), and the host check keeps out and destroys a box whose
disk doesn't read them back (`guard_refusal`). A box's port id is `gcp:<zone>:<numeric id>` (`box_id`).
"""

import json
import os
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
from pluralis.cli.aws import SSH_PORT, TCP_PORTS, UDP_PORT
from pluralis.cli.deadline import Deadline, Wait
from pluralis.cli.lines import say
from pluralis.cli.provider import Listed, ProviderError
from pluralis.cli.rental import fingerprint, setting

GCP: Final = "gcp"
# why: the environment variables that name the operator's gcloud configuration, their project and the dedicated
# network every box joins, which holds only the rules a run makes, since a project's default network opens ssh to
# every address; the operator's `.env` sets them, and none is assumed
CONFIGURATION_VARIABLE: Final = "GCP_CONFIGURATION"
PROJECT_VARIABLE: Final = "GCP_PROJECT"
NETWORK_VARIABLE: Final = "GCP_NETWORK"
# why: a configuration's, a project id's and a network's name as GCP takes each: lowercase letters, digits and `-`,
# starting with a letter and not ending with `-`, so none can widen a `--filter` or start a flag
GCP_NAME: Final = re.compile(r"[a-z]([-a-z0-9]*[a-z0-9])?")
MACHINE_TYPE: Final = "g4-standard-48"
# why: Google's deep learning image with CUDA on Ubuntu 24.04, the newest of its family; the lock's torch is built for
# CUDA 13, which needs the 580 driver series
IMAGE_FAMILY: Final = "common-cu129-ubuntu-2404-nvidia-580"
IMAGE_PROJECT: Final = "deeplearning-platform-release"
# why: G4 and C4D boxes take Hyperdisk only; the baseline IOPS and throughput a Hyperdisk Balanced disk's capacity
# price includes, so only its capacity bills
DISK_TYPE: Final = "hyperdisk-balanced"
DISK_IOPS: Final = 3000
DISK_MIB_PER_S: Final = 140
# why: each region that offers g4-standard-48, its country as the egress trace names it, and its zones' letters
# (`compute machine-types list`)
REGIONS: Final = {
    "asia-east1": ("TW", "a"),
    "asia-northeast1": ("JP", "b"),
    "asia-northeast3": ("KR", "a"),
    "asia-south1": ("IN", "c"),
    "asia-south2": ("IN", "ac"),
    "asia-southeast1": ("SG", "abc"),
    "asia-southeast2": ("ID", "bc"),
    "australia-southeast2": ("AU", "c"),
    "europe-north1": ("FI", "abc"),
    "europe-west1": ("BE", "bc"),
    "europe-west10": ("DE", "b"),
    "europe-west2": ("GB", "bc"),
    "europe-west4": ("NL", "abc"),
    "europe-west8": ("IT", "bc"),
    "me-central2": ("SA", "a"),
    "southamerica-east1": ("BR", "ab"),
    "us-central1": ("US", "bcf"),
    "us-east1": ("US", "bd"),
    "us-east4": ("US", "bc"),
    "us-east5": ("US", "abc"),
    "us-south1": ("US", "ab"),
    "us-west1": ("US", "abc"),
    "us-west3": ("US", "a"),
    "us-west4": ("US", "abc"),
}
ZONES: Final = {f"{region}-{z}": country for region, (country, letters) in REGIONS.items() for z in letters}
# why: the card a g4-standard-48 holds, by the name the GPU checks and the stage memory records use
G4_GPU: Final = "RTX PRO 6000 S"
CPU_MACHINE_TYPE: Final = "c4d-highcpu-32"
# why: each region whose zones offer c4d-highcpu-32, and those zones' letters (`compute machine-types list`)
CPU_REGIONS: Final = {
    "asia-east1": "a",
    "asia-northeast1": "bc",
    "asia-south1": "bc",
    "asia-southeast1": "abc",
    "australia-southeast2": "b",
    "europe-southwest1": "b",
    "europe-west1": "bcd",
    "europe-west10": "abc",
    "europe-west2": "abc",
    "europe-west3": "abc",
    "europe-west4": "abc",
    "me-central2": "b",
    "me-west1": "b",
    "us-central1": "abcf",
    "us-east1": "bcd",
    "us-east4": "abc",
    "us-east5": "abc",
    "us-west1": "abc",
    "us-west3": "a",
    "us-west4": "abc",
}


@dataclass(frozen=True, slots=True, kw_only=True)
class Machine:
    """A machine type a box rents as: its name, the image family and project its boot disk starts from and that
    image's own GB, its card by name, or None for a machine without one, and the zones that offer it."""

    name: str
    image_family: str
    image_project: str
    image_gb: int
    gpu: str | None
    zones: frozenset[str]


G4: Final = Machine(
    name=MACHINE_TYPE,
    image_family=IMAGE_FAMILY,
    image_project=IMAGE_PROJECT,
    image_gb=50,
    gpu=G4_GPU,
    zones=frozenset(ZONES),
)
# why: a box with no GPU for the CPU lanes, such as the commit hooks': C4D's Zen 5 core is the fastest GCP rents, and
# 32 vCPUs are a 16-core desktop's threads; Ubuntu's own image, 10 GB, since nothing on it needs CUDA
CPU: Final = Machine(
    name=CPU_MACHINE_TYPE,
    image_family="ubuntu-2404-lts-amd64",
    image_project="ubuntu-os-cloud",
    image_gb=10,
    gpu=None,
    zones=frozenset(f"{region}-{z}" for region, letters in CPU_REGIONS.items() for z in letters),
)
MACHINES: Final = {machine.name: machine for machine in (G4, CPU)}
# units: seconds. A call past GCP_TIMEOUT_S is a wedged CLI; a create waits CREATE_TIMEOUT_S, since one ran 7 min 40 s
# before its quota refusal; a delete waits DELETE_TIMEOUT_S, since gcloud waits for its operation and a running G4's
# took 92 s, and a stop, which waits the same way, STOP_TIMEOUT_S; a destroy looks GCP_LISTINGS times, LIST_PAUSE_S
# apart
GCP_TIMEOUT_S: Final = 120.0
CREATE_TIMEOUT_S: Final = 600.0
DELETE_TIMEOUT_S: Final = 600.0
STOP_TIMEOUT_S: Final = DELETE_TIMEOUT_S
LIST_PAUSE_S: Final = 15.0
GCP_LISTINGS: Final = 20
# why: gcloud's hidden `compute/allow_partial_error` defaults to True, under which an instance listing whose requests
# fail exits 0 with `[]` and a warning, so a failed listing would read as no VM; false makes it exit 1, and a clean
# empty listing still exits 0
PARTIAL_LISTINGS_FAIL: Final = {"CLOUDSDK_COMPUTE_ALLOW_PARTIAL_ERROR": "false"}
OWNER_LABEL: Final = "createdby"
ACTION: Final = "DELETE"
# why: the action of a box that keeps its disk through a preemption, which its run duration's end takes too
KEEP_ACTION: Final = "STOP"
# why: the words GCP's refusal of a create carries when the zone, or its region's quota, can't hold the box now, so
# another zone may
ZONE_REFUSALS: Final = (
    "STOCKOUT",
    "ZONE_RESOURCE_POOL_EXHAUSTED",
    "does not have enough resources available",
    "QUOTA_EXCEEDED",
    "exceeded. Limit",
)
# units: seconds. A revive asks a refused start again REVIVE_PAUSE_S apart for REVIVE_WAIT_S at most
# why: a stopped box gets 10 minutes to restart, and one that doesn't is replaced by a fresh rental
REVIVE_WAIT_S: Final = 600.0
REVIVE_PAUSE_S: Final = 30.0
# why: a VM between its create and its boot, which the port lists as starting
STARTING: Final = ("PROVISIONING", "STAGING")


class GcpError(ProviderError):
    """A gcloud call that failed, timed out or answered with something it cannot read."""

    def __init__(self, call: Sequence[str], reason: str) -> None:
        super().__init__(f"gcloud {' '.join(call[:3])}: {reason}")


@dataclass(frozen=True, slots=True, kw_only=True)
class Gcp:
    """gcloud at `cli`, every call under `configuration` in `project`, its boxes on `network`, each the environment's
    unless given and refused by name when that is unset (`rental.setting`), bounded by its own bound, by what is left
    of a rental's `deadline` when it has one, and, for a client that serves a call to a box
    (`public_address.Admission`), by that call's `wait`, its end and at once its stop."""

    cli: str = "gcloud"
    configuration: str = field(
        default_factory=partial(setting, CONFIGURATION_VARIABLE, "gcloud configuration", GCP_NAME)
    )
    project: str = field(default_factory=partial(setting, PROJECT_VARIABLE, "GCP project", GCP_NAME))
    network: str = field(default_factory=partial(setting, NETWORK_VARIABLE, "GCP network", GCP_NAME))
    deadline: Deadline | None = None
    wait: Wait | None = None

    @property
    def accounts(self) -> dict[str, str]:
        """The project and network as `rental.fingerprint`s by variable, which a record keeps and a later step must
        match (`rental.same_accounts`); not the configuration, since any login that reaches the project reaches it."""
        return {PROJECT_VARIABLE: fingerprint(self.project), NETWORK_VARIABLE: fingerprint(self.network)}

    def _run(self, args: Sequence[str], bound_s: float, *, reply: bool) -> object:
        """One call's JSON reply when `reply`, None for a call that prints nothing, else its standard output as text;
        GcpError on a CLI that does not run, a non-zero exit, with the first 300 characters of its stderr on one line
        from its first ERROR on, after the lapse and the command that renews it when its whole stderr shows the login
        lapsed (`logins.called`, which takes every finished call), a reply that is not JSON, or no answer within its
        bound, refused before it starts once the deadline has passed or the client's wait has ended, and cut at once
        at that wait's stop (`Wait.run`). Every call runs with PARTIAL_LISTINGS_FAIL, so a listing whose requests fail
        is a non-zero exit. The output is never part of an error, so a token printed there never reaches a log."""
        timeout_s = bound_s if self.deadline is None else self.deadline.bound(bound_s)
        if timeout_s <= 0:
            raise GcpError(args, "the rental's deadline has passed, so no call starts")
        wait = Wait.of(timeout_s) if self.wait is None else self.wait.within(timeout_s)
        if (timeout_s := wait.left_s()) <= 0:
            raise GcpError(args, "its caller's wait has ended, so no call starts")
        shape = ["--format=json"] if reply else []
        flags = [f"--configuration={self.configuration}", f"--project={self.project}", "--quiet"]
        argv = [self.cli, *args, *shape, *flags]
        try:  # boundary: gcloud and its API; a hang, a failed exit or a reply that does not read is a failed call
            done = wait.run(argv, env=os.environ | PARTIAL_LISTINGS_FAIL)
            # why: `config get` reads this machine's own configuration, which still reads while its login is lapsed
            lapse = logins.called(GCP, logins.GCLOUD, self.configuration, done, clears=args[0] != "config")
            if done.returncode != 0:
                # why: gcloud prints its warnings first, a create's about the boot disk outgrowing the image among
                # them, so the refusal's words, which decide whether another zone may take the create, start at ERROR
                errors = done.stderr[max(done.stderr.find("ERROR:"), 0) :]
                said = f"exit {done.returncode}: {' '.join(errors.split())[:300]}"
                raise GcpError(args, said if lapse is None else f"{lapse} ({said})")
            if not reply:
                return done.stdout
            return json.loads(done.stdout) if done.stdout.strip() else None
        except subprocess.TimeoutExpired as error:
            ended = "cut at its caller's stop" if wait.stopped else f"no answer within {timeout_s:.1f} s"
            raise GcpError(args, ended) from error
        except OSError as error:
            raise GcpError(args, f"gcloud {self.cli} does not run ({error.strerror or error})") from error
        except json.JSONDecodeError as error:
            raise GcpError(args, "a reply that is not JSON") from error

    def call(self, *args: str, bound_s: float = GCP_TIMEOUT_S) -> object:
        """One call's JSON reply, None for a call that prints nothing (`_run`)."""
        return self._run(args, bound_s, reply=True)

    def token(self) -> str:
        """An OAuth access token for the configuration's account, for one REST read: held in memory for that read
        alone, never logged or written, and never in an error, which names the call only."""
        token = str(self._run(("auth", "print-access-token"), GCP_TIMEOUT_S, reply=False)).strip()
        if not token or any(c.isspace() for c in token):
            raise GcpError(("auth", "print-access-token"), "no single token in its output")
        return token


def account_owner(gcp: Gcp) -> str:
    """The configuration's account name before its `@`, the owner its labels must carry; refused when it names none."""
    account = gcp.call("config", "get", "account")
    if not isinstance(account, str) or "@" not in account:
        raise GcpError(("config", "get", "account"), f"no account in {account!r}")
    return account.split("@", 1)[0]


@dataclass(frozen=True, slots=True, kw_only=True)
class Launch:
    """One box to create: its name `<owner>-<purpose>-<run>-<n>`, its zone, the run and its owner, its termination
    time in UTC seconds, the network tag the run's rules admit, the rental's public key, the file its startup script
    is written to, its root disk in GB, for a box that keeps its disk, its run duration in seconds, and its machine,
    a g4-standard-48 unless named: a box with a run duration stops at a preemption and once it has run that long
    since it last started, and a box without one is deleted at its termination time and at a preemption."""

    name: str
    zone: str
    run: str
    owner: str
    termination_utc: int
    tag: str
    public_key: str
    startup_file: Path
    disk_gb: int
    run_s: int | None = None
    machine: Machine = G4


def labels(launch: Launch) -> dict[str, str]:
    """The labels the VM and its disk carry: the owner as `createdby`, which an organisation's policy and the watcher
    read, the run, and the termination time the watcher compares, which nothing trusts."""
    return {OWNER_LABEL: launch.owner, "run": launch.run, "deadline": str(launch.termination_utc)}


def _flag(values: Mapping[str, str]) -> str:
    """A mapping as gcloud's `key=value,...` flag value; each value is a label's or a fixed word, with no comma."""
    return ",".join(f"{key}={value}" for key, value in values.items())


def startup_script(public_key: str) -> str:
    """The script the box runs at every boot: root's key alone, written by rename so a reboot mid-write leaves the
    old file or the new, and an sshd drop-in that takes root's key and no password, read first since sshd keeps the
    first value it reads, then sshd reloaded if it runs (Ubuntu 24.04 starts it on the first connection, which reads
    the drop-in). The image's default user gets no key: the metadata blocks project keys and OS Login."""
    key = shlex.quote(public_key.strip())
    return (
        "#!/bin/sh\nset -eu\ninstall -d -m 700 /root/.ssh\n"
        f"printf '%s\\n' {key} > /root/.ssh/authorized_keys.new\n"
        "chmod 600 /root/.ssh/authorized_keys.new\nmv -f /root/.ssh/authorized_keys.new /root/.ssh/authorized_keys\n"
        "printf 'PermitRootLogin prohibit-password\\nPasswordAuthentication no\\n' "
        "> /etc/ssh/sshd_config.d/00-root-key.conf\n"
        "systemctl try-reload-or-restart ssh.service\n"
    )


def rfc3339(utc: int) -> str:
    """UTC epoch seconds as the RFC 3339 instant gcloud's `--termination-time` takes."""
    return datetime.fromtimestamp(utc, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def guard_flags(box: Launch) -> tuple[str, str]:
    """The create's guard: a box with a run duration stops once it has run that long since it last started and at a
    preemption; any other is deleted at its termination time and at a preemption."""
    if box.run_s is not None:
        return f"--instance-termination-action={KEEP_ACTION}", f"--max-run-duration={box.run_s}s"
    return f"--instance-termination-action={ACTION}", f"--termination-time={rfc3339(box.termination_utc)}"


def create(gcp: Gcp, box: Launch) -> str:
    """Create `box` and return its numeric id: a spot box of its machine, from that machine's image, under its guard
    (`guard_flags`), no service account or scopes, a Standard-tier ephemeral address on the network under the run's
    tag, its boot disk Hyperdisk Balanced at the baseline its price includes and deleted with it, the labels on the VM,
    and the metadata that blocks project keys and OS Login and runs `startup_script` at each boot. The create waits up
    to CREATE_TIMEOUT_S for GCP's answer."""
    box.startup_file.write_text(startup_script(box.public_key), encoding="utf-8")
    reply = gcp.call(
        "compute",
        "instances",
        "create",
        box.name,
        f"--zone={box.zone}",
        f"--machine-type={box.machine.name}",
        "--provisioning-model=SPOT",
        *guard_flags(box),
        "--maintenance-policy=TERMINATE",
        "--no-restart-on-failure",
        f"--image-family={box.machine.image_family}",
        f"--image-project={box.machine.image_project}",
        f"--boot-disk-size={box.disk_gb}GB",
        f"--boot-disk-type={DISK_TYPE}",
        f"--boot-disk-provisioned-iops={DISK_IOPS}",
        f"--boot-disk-provisioned-throughput={DISK_MIB_PER_S}",
        "--boot-disk-auto-delete",
        f"--network={gcp.network}",
        "--network-tier=STANDARD",
        f"--tags={box.tag}",
        "--no-service-account",
        "--no-scopes",
        f"--labels={_flag(labels(box))}",
        "--metadata=block-project-ssh-keys=TRUE,enable-oslogin=FALSE",
        f"--metadata-from-file=startup-script={box.startup_file}",
        bound_s=CREATE_TIMEOUT_S,
    )
    rows = cast("list[dict[str, object]]", reply) if isinstance(reply, list) else []
    numeric = rows[0].get("id") if len(rows) == 1 else None
    if not isinstance(numeric, str) or not numeric.isdecimal():
        raise GcpError(("compute", "instances", "create"), f"no numeric id in {json.dumps(reply)[:200]}")
    return numeric


def label_disk(gcp: Gcp, box: Launch) -> None:
    """Put the box's labels on its boot disk, which the create named as the VM."""
    gcp.call("compute", "disks", "add-labels", box.name, f"--zone={box.zone}", f"--labels={_flag(labels(box))}")


def zone_of(row: Mapping[str, object]) -> str:
    """The zone a listed VM or disk sits in, the last part of its `zone` URL."""
    return str(row.get("zone", "")).rsplit("/", 1)[-1]


def owned(gcp: Gcp, owner: str, *, run: str | None = None, zone: str | None = None) -> dict[str, dict[str, object]]:
    """The VMs that carry `owner` (and `run`, when given), in `zone` or every zone, by numeric id, each as GCP lists
    it: what a release reads, what settles an unknown create and what the watcher reads. Read-only; a row whose
    labels don't read back exactly so is dropped, whatever the filter matched."""
    wanted = {OWNER_LABEL: owner} | ({"run": run} if run is not None else {})
    query = " AND ".join(f"labels.{key}={value}" for key, value in wanted.items())
    reply = gcp.call("compute", "instances", "list", f"--filter={query}", *([f"--zones={zone}"] if zone else []))
    rows = cast("list[dict[str, object]]", reply) if isinstance(reply, list) else []
    return {
        str(row["id"]): row
        for row in rows
        if isinstance(row.get("id"), str)
        and all(cast("dict[str, str]", row.get("labels") or {}).get(k) == v for k, v in wanted.items())
    }


def by_id(gcp: Gcp, zone: str, numeric: str) -> dict[str, object] | None:
    """The VM in `zone` whose numeric id is `numeric`, as GCP lists it; None when no VM there has it."""
    reply = gcp.call("compute", "instances", "list", f"--filter=id={numeric}", f"--zones={zone}")
    rows = cast("list[dict[str, object]]", reply) if isinstance(reply, list) else []
    return next((row for row in rows if row.get("id") == numeric), None)


def mark_refusal(row: Mapping[str, object], *, owner: str, run: str, name: str) -> str | None:
    """Why a listed VM or disk is not this rental's: its name, or its `createdby` or `run` label read back, is
    another, or missing; None when all three match."""
    held = cast("dict[str, str]", row.get("labels") or {})
    if row.get("name") != name:
        return f"its name reads {row.get('name')!r}, not {name!r}"
    for key, wanted in ((OWNER_LABEL, owner), ("run", run)):
        if held.get(key) != wanted:
            return f"its {key} label reads {held.get(key)!r}, not {wanted!r}"
    return None


def _delete(gcp: Gcp, zone: str, numeric: str) -> GcpError | None:
    """Delete VM `numeric` in `zone`, waiting for its operation: None once it is done, else the failure."""
    try:  # boundary: any failed delete is settled by the next listing, since a VM ended first answers not found
        gcp.call("compute", "instances", "delete", numeric, f"--zone={zone}", bound_s=DELETE_TIMEOUT_S)
    except GcpError as error:
        return error
    return None


def destroy(
    gcp: Gcp, zone: str, numeric: str, name: str, *, owner: str, run: str, pause_s: float = LIST_PAUSE_S
) -> str | None:
    """Delete this rental's VM after reading its name, labels and numeric id back, the delete by `numeric` in its
    zone, so a VM made again under the name is never reached, then wait until no VM in the zone has that id. A failed
    delete is settled by the listings after it: a VM a preemption, its termination time or another account ended
    first reads as gone, one still STOPPING is waited on, and one listed otherwise returns the failure. None when it is
    gone; otherwise why the operator must look, a VM that reads back as another's among them, which is left alone."""
    asked, failed = False, None
    try:  # boundary: the provider while a box is destroyed; a failed call is why the box is left
        for _ in range(GCP_LISTINGS):
            row = by_id(gcp, zone, numeric)
            if row is None:
                return None
            if failed is not None and row.get("status") != "STOPPING":
                return f"the destroy failed on the provider: {failed}"
            if (refused := mark_refusal(row, owner=owner, run=run, name=name)) is not None:
                return f"{box_id(zone, numeric)}: {refused}; it was left alone"
            if not asked and row.get("status") != "STOPPING":
                asked, failed = True, _delete(gcp, zone, numeric)
            stops.pause(pause_s if gcp.deadline is None else gcp.deadline.bound(pause_s))
    except GcpError as error:
        return f"the destroy failed on the provider: {error}"
    if failed is not None:
        return f"the destroy failed on the provider: {failed}"
    return f"{box_id(zone, numeric)} still listed after {GCP_LISTINGS} listings"


def box_id(zone: str, numeric: str) -> str:
    """The port's id of a GCP box: `gcp:<zone>:<numeric id>`."""
    return f"{GCP}:{zone}:{numeric}"


def _address(row: Mapping[str, object]) -> object:
    """The VM's ephemeral public IPv4 address, its first interface's first access config's, None when it has none."""
    interfaces = cast("list[dict[str, object]]", row.get("networkInterfaces") or [{}])
    configs = cast("list[dict[str, object]]", interfaces[0].get("accessConfigs") or [{}])
    return configs[0].get("natIP")


def listed_from_gcp(row: Mapping[str, object]) -> Listed:
    """One VM as the port lists a box, its label its name: starting while GCP provisions or stages it; running with
    its public address, ssh on SSH_PORT and its own ports, which nothing maps; lost when it runs with no public
    address, or stops, suspends or terminates, which a preemption or a guest's power-off does."""
    label, status, address = row.get("name"), row.get("status"), _address(row)
    name = label if isinstance(label, str) else None
    if status in STARTING:
        return Listed(label=name, state="starting")
    if status != "RUNNING":
        return Listed(label=name, state="lost", note=f"the provider shows it {status}")
    if not isinstance(address, str):
        return Listed(label=name, state="lost", note="it runs with no public IPv4 address")
    return Listed(
        label=name,
        state="running",
        public_ip=address,
        ssh_port=SSH_PORT,
        tcp_ports={str(port): port for port in TCP_PORTS},
        udp_ports={str(UDP_PORT): UDP_PORT},
    )


def _instant(text: object) -> int | None:
    """An RFC 3339 instant as GCP writes it, in UTC epoch seconds; None when it is no instant."""
    try:  # boundary: GCP's reply is outside input; a field that is no instant reads as none
        return int(datetime.fromisoformat(str(text)).timestamp())
    except ValueError:
        return None


def guard_refusal(
    gcp: Gcp, zone: str, numeric: str, *, owner: str, run: str, name: str, termination_utc: int
) -> str | None:
    """Why the box's guard and marks don't read back as this rental's, read from GCP: the VM under its name and
    labels, spot, deleted at its termination time, which is `termination_utc`, and its boot disk named as the VM,
    deleted with it and with the same labels; None when all do. A box whose guard GCP doesn't show would bill on past
    the run's cap once the machine that rented it is gone, and a disk that outlives its VM would bill with no guard."""
    row = by_id(gcp, zone, numeric)
    if row is None:
        return f"GCP lists no VM {numeric} in {zone}"
    held = cast("dict[str, object]", row.get("scheduling") or {})
    disks = cast("list[dict[str, object]]", row.get("disks") or [])
    boot = next((d for d in disks if d.get("boot")), dict[str, object]())
    disk_name = str(boot.get("source", "")).rsplit("/", 1)[-1] if boot else None
    model, action, due = (
        held.get("provisioningModel"),
        held.get("instanceTerminationAction"),
        held.get("terminationTime"),
    )
    checks = (
        mark_refusal(row, owner=owner, run=run, name=name),
        None if model == "SPOT" else f"its provisioning model is {model}, not SPOT",
        None if action == ACTION else f"its termination action is {action}, not {ACTION}",
        None if _instant(due) == termination_utc else f"its termination time is {due}, not {rfc3339(termination_utc)}",
        None if disk_name == name else f"its boot disk is {disk_name!r}, not {name!r}",
        None if boot.get("autoDelete") is True else "its boot disk is not deleted with it",
    )
    if (failed := next((why for why in checks if why is not None), None)) is not None:
        return failed
    disk = gcp.call("compute", "disks", "describe", name, f"--zone={zone}")
    refused = mark_refusal(
        cast("dict[str, object]", disk) if isinstance(disk, dict) else {}, owner=owner, run=run, name=name
    )
    return None if refused is None else f"its boot disk: {refused}"


def zone_refused(error: GcpError) -> bool:
    """Whether GCP refused a create or a start because the zone alone can't hold the box now (ZONE_REFUSALS)."""
    return any(word in str(error) for word in ZONE_REFUSALS)


def revive(gcp: Gcp, zone: str, numeric: str, *, run_s: int, pause_s: float = REVIVE_PAUSE_S) -> str | None:
    """Start the stopped VM `numeric` in `zone` again, its run duration set first to `run_s`, the time left before the
    rental's deadline, since a start re-arms the whole duration from the moment the VM runs (`set-scheduling` takes it
    only on a stopped VM). A start the zone refuses for capacity is asked again `pause_s` apart for REVIVE_WAIT_S or
    until the deadline, whichever comes first, so no start begins past the deadline.
    None once GCP has started it; otherwise why it stays stopped, its disk whole. The caller has read the VM's marks
    back by its id."""
    gcp.call("compute", "instances", "set-scheduling", numeric, f"--zone={zone}", f"--max-run-duration={run_s}s")
    end = time.monotonic() + min(REVIVE_WAIT_S, run_s)
    while True:
        try:  # boundary: a start the zone refuses for capacity is asked again; any other refusal ends the revive
            gcp.call("compute", "instances", "start", numeric, f"--zone={zone}", bound_s=CREATE_TIMEOUT_S)
        except GcpError as error:
            if not zone_refused(error) or time.monotonic() + pause_s > end:
                return f"GCP didn't start it again: {error}"
            say(f"GCP has no room to start {box_id(zone, numeric)} again; asking again in {pause_s:.0f} s")
            stops.pause(pause_s)
            continue
        return None


def kept_guard_refusal(row: Mapping[str, object], *, owner: str, run: str, name: str, latest_utc: int) -> str | None:
    """Why a running box that keeps its disk doesn't read back as guarded, from its listing `row`: its name and marks,
    spot, stopped at a preemption and at its run duration's end, that end no later than `latest_utc`, and its boot disk
    named as the VM and deleted with it; None when all do. A run duration's end is GCP's output field
    `resourceStatus.scheduling.terminationTimestamp`, since `scheduling.terminationTime` holds a `--termination-time`
    alone and reads empty on a box with a run duration."""
    held = cast("dict[str, object]", row.get("scheduling") or {})
    shown = cast(
        "dict[str, object]", cast("dict[str, object]", row.get("resourceStatus") or {}).get("scheduling") or {}
    )
    disks = cast("list[dict[str, object]]", row.get("disks") or [])
    boot = next((d for d in disks if d.get("boot")), dict[str, object]())
    disk_name = str(boot.get("source", "")).rsplit("/", 1)[-1] if boot else None
    model, action = held.get("provisioningModel"), held.get("instanceTerminationAction")
    due = _instant(shown.get("terminationTimestamp"))
    checks = (
        mark_refusal(row, owner=owner, run=run, name=name),
        None if model == "SPOT" else f"its provisioning model is {model}, not SPOT",
        None if action == KEEP_ACTION else f"its termination action is {action}, not {KEEP_ACTION}",
        None
        if due is not None and due <= latest_utc
        else f"its run duration ends at {shown.get('terminationTimestamp')}, not by the deadline",
        None if disk_name == name else f"its boot disk is {disk_name!r}, not {name!r}",
        None if boot.get("autoDelete") is True else "its boot disk is not deleted with it",
    )
    return next((why for why in checks if why is not None), None)
