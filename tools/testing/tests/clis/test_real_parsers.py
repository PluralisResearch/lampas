"""Each argument list the rental tools build for a CLI they call, handed to that CLI's real parser (`conftest.Clis`),
with no credential of the operator's and nothing answering where it connects but gcloud's refusing compute endpoint.

Each case drives our code through the stand-in its own tests use, with a recorder in front (`conftest.recorder`), so
the code reaches each call it makes on a real provider, then runs every recorded argument list on the real CLI. A case
passes only when each one got through the parser and then failed at the local endpoint or on the network, and when the
log holds every call the case names, so a case whose flow stopped early can't pass on the calls before the stop. A flag
the real CLI refuses fails here even while a stand-in takes it, as gcloud 587.0.0 refused the delete's `--async`.
"""

import itertools
import json
import sys
from argparse import Namespace
from collections.abc import Sequence
from pathlib import Path

import pytest

from pluralis.cli import aws, aws_groups, aws_prices, gcp_rules, provision
from pluralis.cli.box import Box
from pluralis.cli.deadline import Deadline
from pluralis.cli.gcp import Gcp, Launch, box_id, guard_refusal, owned, revive
from pluralis.cli.gcp import create as create_vm
from pluralis.cli.placement import arguments, fleet, gcp_boxes, hunt
from pluralis.cli.placement.gcp_boxes import GcpProvider
from pluralis.cli.vast import Vast, VastProvider, create, limited_key
from pluralis.testing import renting
from pluralis.testing.gcp_rental import GcpRenter
from pluralis.testing.renters import VastRenter

NAME = "erfan-place-0a1b2c3d-1"
LABEL = "erfan-place-0a1b2c3d"
RUN = "0a1b2c3d"
ZONE = "us-east4-c"
# why: a gpu-run box, named and labelled by its rental's label
KEPT = "erfan-gpu-dev-0a1b2c3d"
KEY = "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIEXAMPLE erfan-place-0a1b2c3d-1"
# units: UTC epoch seconds. A box's termination time, decades past any run, so no clock makes it a past time
LIMIT = 4_070_908_800
# why: documentation addresses (RFC 5737), a member's and the operator's
MEMBER, OTHER_MEMBER, OPERATOR = "203.0.113.7", "203.0.113.8", "198.51.100.1"
# why: a trace that names this machine OPERATOR with no server behind it, which a rule change measures it at
TRACE_URL = f"data:,ip={OPERATOR}"
AWS_STAND_IN = Path(__file__).parent.parent / "aws_stand_in.py"


# why: the box a vast create makes, running at a direct ssh address, so a rental's bring-up reads it running at once
CREATED = {
    "id": 7001,
    "actual_status": "running",
    "intended_status": "running",
    "public_ipaddr": "127.0.0.1",
    "ports": {"22/tcp": [{"HostPort": "2222"}]},
}
REGION = "us-east-1"
# why: the account's state the AWS stand-in starts from: the Price List's gp3 and g7e.2xlarge prices, a spot price, and
# the image a launch boots, under the name `aws.newest_image` asks for
AWS_STATE = {
    "instances": {},
    "schedules": {},
    "prices": {f"gp3:{REGION}": "0.08", f"instance:{REGION}": "3.0"},
    "spot": {REGION: [{"AvailabilityZone": "us-east-1a", "Timestamp": "2026-11-13T00:00:00Z", "SpotPrice": "1.6"}]},
    "images": [
        {
            "ImageId": "ami-04d7347cf1033bb39",
            "Name": "Deep Learning Base OSS Nvidia Driver GPU AMI (Ubuntu 24.04) 20261101",
            "State": "available",
            "Architecture": "x86_64",
            "OwnerAlias": "amazon",
            "CreationDate": "2026-11-01T00:00:00.000Z",
        }
    ],
}


def heads(calls: Sequence[Sequence[str]], words: int) -> set[str]:
    """Each call's command, as a case names the calls it must reach: its first `words` words, up to its first flag."""
    return {" ".join(itertools.takewhile(lambda word: not word.startswith("-"), call[:words])) for call in calls}


def gcp_lifecycle(gcloud: Path, tmp_path: Path, catalog_url: str) -> None:
    """A placement's GCP part from the plan to the release: the plan's reads (the account, the network, the
    strangers' rules, the catalog's token, the machine type), a box rented and its guard read back, the run's rules
    made, changed and deleted, its listings and its destroy."""
    gcp = Gcp(cli=str(gcloud))
    provider = GcpProvider(gcp, owner="erfan", run=RUN, label=LABEL, trace_url=TRACE_URL)
    plan_args = Namespace(owner="erfan", catalog_url=catalog_url, trace_url=TRACE_URL)
    gcp_boxes.plan(plan_args, {ZONE: 1}, run=RUN, label=LABEL, gcp=gcp)
    box = Launch(
        name=NAME,
        zone=ZONE,
        run=RUN,
        owner="erfan",
        termination_utc=LIMIT,
        tag=LABEL,
        public_key=KEY,
        startup_file=tmp_path / f"{NAME}.sh",
        disk_gb=64,
    )
    box_id, _ = provider.rent(box)
    assert box_id is not None, "the stand-in made no box"
    numeric = str(box_id).rsplit(":", 1)[-1]
    guard_refusal(gcp, ZONE, numeric, owner="erfan", run=RUN, name=NAME, termination_utc=LIMIT)
    owned(gcp, "erfan", run=RUN, zone=ZONE)
    gcp_rules.admit(gcp, label=LABEL, owner="erfan", run=RUN, members=[MEMBER], operator=OPERATOR)
    provider.drop_rules([OTHER_MEMBER])
    provider.listing()
    provider.destroy({box_id: NAME}, pause_s=0.0)
    provider.drop_rules([])


def vast_rental(vastai: Path, run_dir: Path, offer: dict[str, object]) -> None:
    """A gpu-run rental and a placement's vast calls: each offer search (gpu-run's, the seed's and a hunt's), the
    create with the rental's on-start and with the probe ports' docker options, the box's record and the key's attach,
    the key's two proofs, the listing, the destroy and the gone box's invoice. extend, devbox and the ring's teardown
    read a box's record in the same words as the bring-up."""
    vast = Vast(cli=str(vastai))
    deadline = Deadline.after(1.0)
    rule = provision.offer_rule(["RTX 5090"], 1.0, deadline, disk_gb=64, download_gb=10.0, min_gpu_bytes={})
    commit = provision.commit_of("HEAD")
    order = provision.Order(label=NAME, commit=commit, run_dir=run_dir, rule=rule, deadline=deadline, max_usd=1.0)
    rental = renting.rent(vast, order, lambda rental: rental)
    assert rental is not None, "the stand-in's offer passed no rule, so no call after the search was made"
    provision.bring_up(vast, rental)
    words = ["seed", "--run-dir", str(run_dir), "--owner", "erfan", "--gpu", "RTX 5090", "--hours", "1"]
    words += ["--max-usd", "1"]
    fleet.search(arguments.parse_arguments(words), vast, deadline)
    terms = hunt.Terms(deadline=deadline, guarded=deadline, rule=rule)
    hunt.find(vast, [hunt.Wanted(machine=int(str(offer["machine_id"])))], lambda: terms, run_dir=run_dir, wait_s=0.0)
    assert limited_key(vast) is None, "the stand-in answered a key proof, so the proofs after it were never made"
    VastProvider(vast).listing()
    VastRenter(vast).destroy(rental.instance_id, NAME, pause_s=0.0)
    VastRenter(vast).spent(rental.instance_id, NAME)
    create(vast, int(str(offer["id"])), f"{LABEL}-2", disk_gb=64, onstart="true", env=fleet.PORTS_ENV)


def aws_lifecycle(cli: Path) -> None:
    """A placement's AWS part: the session's identity, the image and both markets' prices, the run's security group
    made and its rules written twice, so one is revoked, a spot box and an on-demand one launched, the guard's
    schedule armed, the listings with and without the run, a destroy that deletes the schedule, and the group's rules
    shut and the group dropped."""
    client = aws.Aws(region=REGION, cli=str(cli))
    me = aws.identity(client)
    image = aws.newest_image(client)
    for market in ("spot", "on-demand"):
        aws_prices.offer(REGION, market, cli=str(cli), profile=aws_prices.read_profile())
    group = aws_groups.run_group(client, name=LABEL, owner=me.owner, run=RUN)
    aws_groups.allow(client, group, members=[MEMBER], operator=OPERATOR)
    aws_groups.allow(client, group, members=[OTHER_MEMBER], operator=OPERATOR)
    boxes = [
        aws.Launch(
            name=f"{LABEL}-{n}",
            run=RUN,
            owner=me.owner,
            deadline_utc=LIMIT,
            instance_type=aws.INSTANCE_TYPE,
            image_id=image,
            security_groups=[group],
            public_key=KEY,
            disk_gb=200,
            max_price=price,
        )
        for n, price in ((1, 2.0), (2, None))
    ]
    launched = [aws.launch(client, box) for box in boxes]
    target = aws.GuardTarget(account=me.account, role="ring-guard", queue="ring-guard-dlq")
    aws.arm_guard(client, launched[0], boxes[0].name, owner=me.owner, at_utc=LIMIT + 660, target=target)
    aws.owned(client, me.owner)
    aws.owned(client, me.owner, run=RUN)
    for instance, box in zip(launched, boxes, strict=True):
        aws.destroy(client, instance, box.name, owner=me.owner, pause_s=0.0)
    aws_groups.shut(client, name=LABEL, owner=me.owner, members=[], operator=OPERATOR)
    aws_groups.drop(client, name=LABEL, owner=me.owner)


def box_calls(port: int, tmp_path: Path) -> None:
    """A rented box's three calls: a command over ssh with its script on stdin, a folder fetched and a file sent."""
    (tmp_path / "id_ed25519").write_text("")
    box = Box(host="127.0.0.1", port=port, run_dir=tmp_path)
    box.ssh("true", timeout_s=30.0, script="exit 0\n")
    box.fetch("/root/out", tmp_path / "out", timeout_s=30.0)
    box.send(tmp_path / "id_ed25519", "/root/key", timeout_s=30.0)


def gpu_run_box(gcloud: Path, gcp_project: Path, tmp_path: Path) -> None:
    """gpu-run's GCP box from its create to its destroy: the create that stops at a preemption and once its run
    duration has run, a revive's run duration and start after GCP stopped it, the stop of a box a refused destroy
    started again, and the destroy."""
    gcp = Gcp(cli=str(gcloud))
    startup = tmp_path / "gpu-run-startup.sh"
    startup.write_text("#!/bin/sh\n", encoding="utf-8")
    launch = Launch(
        name=KEPT,
        zone=ZONE,
        run=KEPT,
        owner="erfan",
        termination_utc=LIMIT,
        tag=KEPT,
        public_key=KEY,
        startup_file=startup,
        disk_gb=114,
        run_s=3600,
    )
    numeric = create_vm(gcp, launch)
    state = json.loads((gcp_project / "state.json").read_text(encoding="utf-8"))
    state["vms"][numeric]["status"] = "TERMINATED"
    (gcp_project / "state.json").write_text(json.dumps(state), encoding="utf-8")
    assert revive(gcp, ZONE, numeric, run_s=1800, pause_s=0.0) is None, "the stand-in refused the start"
    renter = GcpRenter(gcp=gcp, owner="erfan", revived={box_id(ZONE, numeric)})
    renter.rest(box_id(ZONE, numeric), KEPT)
    assert renter.destroy(box_id(ZONE, numeric), KEPT, pause_s=0.0) is None, "the stand-in left the box"


@pytest.mark.assertion("CLI-1")
def test_gcloud_parses_every_argument_list_the_gcp_provider_builds(clis, recorder, gcp_project, catalog_url, tmp_path):
    """Every gcloud call of a placement's GCP part, from the plan's reads to the release's delete, and of gpu-run's GCP
    box, its stopping guard, revive and stop among them, gets through the real gcloud's checks, those made once
    credentials load among them, and fails only at the local endpoint. A flag gcloud refuses, as 587.0.0 refused the
    delete's `--async`, or a listing filter it can't read, would leave every GCP box billing until its termination
    time while the stand-in passed it."""
    gcloud, log = recorder("gcloud", gcp_project / "gcloud")

    gcp_lifecycle(gcloud, tmp_path, catalog_url)
    gpu_run_box(gcloud, gcp_project, tmp_path)
    calls = log.calls()

    assert heads(calls, 3) >= {
        "config get account",
        "auth print-access-token",
        "compute networks list",
        "compute machine-types describe",
        "compute instances create",
        "compute disks add-labels",
        "compute disks describe",
        "compute instances list",
        "compute instances delete",
        "compute instances set-scheduling",
        "compute instances start",
        "compute instances stop",
        "compute firewall-rules list",
        "compute firewall-rules create",
        "compute firewall-rules update",
        "compute firewall-rules delete",
    }
    assert clis.refusals("gcloud", calls) == []


@pytest.mark.assertion("CLI-1")
@pytest.mark.usefixtures("repository")
def test_vast_cli_parses_every_argument_list_a_rental_and_a_placement_build(clis, recorder, stand_in, offer, tmp_path):
    """Every call of vast CLI 1.5.1 a gpu-run rental and a placement make, each offer search's query among them, gets
    through its parser and fails only on the refused connection, read from its output since it exits 0 on some
    refusals. A flag or query field it refuses would fail every rental, or, on the destroy, leave the box billing."""
    vast = stand_in(tmp_path / "vast", [], offers=[offer], created=CREATED)
    vastai, log = recorder("vastai", Path(vast.vast.cli))
    run_dir = tmp_path / "run"
    run_dir.mkdir()

    vast_rental(vastai, run_dir, offer)
    calls = log.calls()

    assert heads(calls, 2) >= {
        "search offers",
        "create instance",
        "show instance",
        "attach ssh",
        "show user",
        "show invoices",
        "show instances",
        "destroy instance",
    }
    assert clis.refusals("vastai", calls) == []


@pytest.mark.assertion("CLI-1")
def test_aws_cli_parses_every_argument_list_the_aws_provider_builds(clis, recorder, tmp_path, monkeypatch):
    """Every AWS CLI call of a placement's AWS part, from the identity and the prices to the group's drop, gets
    through the real CLI's parsers, its shorthand and JSON values and botocore's checks of each request, and fails only
    on the refused connection. A value it refuses would refuse every launch, or, on the terminate, leave the box
    billing."""
    (tmp_path / "state.json").write_text(json.dumps(AWS_STATE))
    (tmp_path / "aws-stand-in").write_text(f"#!{sys.executable}\n" + AWS_STAND_IN.read_text())
    (tmp_path / "aws-stand-in").chmod(0o755)
    monkeypatch.setenv("STAND_IN_AWS", str(tmp_path))
    cli, log = recorder("aws", tmp_path / "aws-stand-in")

    aws_lifecycle(cli)
    calls = log.calls()

    assert heads(calls, 2) >= {
        "sts get-caller-identity",
        "ec2 describe-images",
        "pricing get-products",
        "ec2 describe-spot-price-history",
        "ec2 describe-security-groups",
        "ec2 create-security-group",
        "ec2 authorize-security-group-ingress",
        "ec2 revoke-security-group-ingress",
        "ec2 run-instances",
        "scheduler create-schedule",
        "ec2 describe-instances",
        "ec2 terminate-instances",
        "scheduler list-schedules",
        "scheduler delete-schedule",
        "ec2 delete-security-group",
    }
    assert clis.refusals("aws", calls) == []


@pytest.mark.assertion("CLI-1")
def test_ssh_and_scp_parse_every_argument_list_a_box_builds(clis, recorder, tmp_path, monkeypatch):
    """A box's ssh command, its folder fetch and its file send, asked again while it fails (`box.SEND_TRIES`), parse
    on the real ssh and scp and fail only on the refused connection. An option either refuses, a misspelt `-o` among
    them, would fail every call to every box."""
    ssh, ssh_log = recorder("ssh")
    scp, scp_log = recorder("scp")
    monkeypatch.setenv("PATH", f"{ssh.parent}:{scp.parent}:{clis.path}")

    box_calls(clis.port, tmp_path)

    assert (len(ssh_log.calls()), len({tuple(call) for call in scp_log.calls()})) == (1, 2)
    assert clis.refusals("ssh", ssh_log.calls()) + clis.refusals("scp", scp_log.calls()) == []
