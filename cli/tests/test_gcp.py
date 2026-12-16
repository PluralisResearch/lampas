"""GCP's provider against a stand-in gcloud (`gcp_stand_in.py`) that answers as project example-project does, and a
stand-in billing catalog on localhost (`conftest.py`): a create carries the owner's name and its own guard and no
credential, a destroy reads the name, labels and numeric id back and leaves any other VM, the listing holds only the
owner's run's VMs, the guard reads back armed only as created, the run's rules admit exactly its addresses, and an
offer prices the machine from the spot SKUs. The termination time is 4,070,908,800 (2099-01-01T00:00:00Z).
"""

import json
from pathlib import Path

import pytest

from pluralis.cli import gcp_prices, gcp_rules
from pluralis.cli.gcp import (
    Gcp,
    GcpError,
    Launch,
    create,
    destroy,
    guard_refusal,
    label_disk,
    listed_from_gcp,
    owned,
)
from pluralis.cli.placement.gcp_boxes import GcpProvider

LIMIT = 4_070_908_800
NAME = "erfan-place-0a1b2c3d-1"
TAG = "erfan-place-0a1b2c3d"
ZONE = "us-east4-c"
KEY = "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIEXAMPLE erfan-place-0a1b2c3d-1"
TEAMMATES_VM = "4000000000000000999"
# why: the first VM the stand-in makes, and the second
FIRST, SECOND = "4000000000000000001", "4000000000000000002"
LABELS = {"createdby": "erfan", "run": "0a1b2c3d", "deadline": "4070908800"}


def box(tmp_path: Path, name: str = NAME, run: str = "0a1b2c3d") -> Launch:
    """A spot box in us-east4-c under `name` in `run` for erfan, deleted at LIMIT, its startup script in `tmp_path`."""
    return Launch(
        name=name,
        zone=ZONE,
        run=run,
        owner="erfan",
        termination_utc=LIMIT,
        tag=TAG,
        public_key=KEY,
        startup_file=tmp_path / f"{name}.sh",
        disk_gb=64,
    )


def state(home: Path) -> dict[str, dict]:
    """The stand-in project's state now."""
    return json.loads((home / "state.json").read_text())


def calls(home: Path, verb: str) -> list[list[str]]:
    """The stand-in's recorded calls that hold the word `verb`, none when gcloud was never called."""
    held = home / "calls.jsonl"
    rows = [json.loads(line) for line in held.read_text().splitlines()] if held.exists() else []
    return [row for row in rows if verb in row]


@pytest.mark.model
@pytest.mark.assertion("GCP-1")
def test_a_create_carries_erfans_name_and_its_own_guard_and_no_credential(gcp_project, tmp_path):
    """A create under the example configuration, which the stand-in refuses for any call that doesn't name it, makes a
    spot g4-standard-48 deleted by GCP at 2099-01-01T00:00:00Z, labelled createdby erfan, run and deadline, on
    example-ring's Standard tier under the run's tag, with no service account or scopes, project keys and OS Login
    blocked, its boot disk deleted with it; once its disk is labelled the same, its guard reads back armed; its startup
    script gives root the rental's key alone and no password login. A VM without the termination time, or with a
    service account, would bill on or hold a credential once the operator's machine is gone."""
    gcp = Gcp(cli=str(gcp_project / "gcloud"))

    numeric = create(gcp, box(tmp_path))
    label_disk(gcp, box(tmp_path))
    armed = guard_refusal(gcp, ZONE, numeric, owner="erfan", run="0a1b2c3d", name=NAME, termination_utc=LIMIT)
    (call,) = calls(gcp_project, "create")
    script = (tmp_path / f"{NAME}.sh").read_text()

    assert (numeric, armed, state(gcp_project)["disks"][f"{ZONE}/{NAME}"]["labels"]) == (FIRST, None, LABELS)
    assert {
        "--machine-type=g4-standard-48",
        "--provisioning-model=SPOT",
        "--instance-termination-action=DELETE",
        "--termination-time=2099-01-01T00:00:00Z",
        "--boot-disk-auto-delete",
        "--network=example-ring",
        "--network-tier=STANDARD",
        f"--tags={TAG}",
        "--no-service-account",
        "--no-scopes",
        "--labels=createdby=erfan,run=0a1b2c3d,deadline=4070908800",
        "--metadata=block-project-ssh-keys=TRUE,enable-oslogin=FALSE",
    } <= set(call)
    assert f"printf '%s\\n' '{KEY}' > /root/.ssh/authorized_keys.new" in script
    assert "PermitRootLogin prohibit-password\\nPasswordAuthentication no" in script


@pytest.mark.model
@pytest.mark.assertion("GCP-1")
@pytest.mark.parametrize(
    ("faults", "expected"),
    [
        pytest.param(
            ["compute disks add-labels", "compute instances list"],
            (f"gcp:{ZONE}:{FIRST}", "gcloud compute disks add-labels: exit 1: ERROR: (gcloud) Quota exceeded"),
            id="a-refused-disk-label-keeps-its-id-with-no-listing",
        ),
        pytest.param(
            ["compute instances create"],
            (None, "gcloud compute instances create: exit 1: ERROR: (gcloud) Quota exceeded"),
            id="a-refused-create-names-none",
        ),
    ],
)
def test_a_rent_that_fails_still_names_the_box_it_made(gcp_project, tmp_path, faults, expected):
    """A rent whose disk label GCP refuses, with the listing failing too, records the id the create gave, with the
    failure, so the host check finds the box and destroys it; one whose create GCP refuses names no box, with the
    failure. A rent that settled a refused label from the listing would lose the box's id when the listing fails as
    well, leaving a box billing that no record names until a release lists it."""
    refusal = [1, "ERROR: (gcloud) Quota exceeded"]
    (gcp_project / "faults.json").write_text(json.dumps(dict.fromkeys(faults, refusal)))
    gcp = Gcp(cli=str(gcp_project / "gcloud"))
    provider = GcpProvider(gcp, owner="erfan", run="0a1b2c3d", label=TAG, trace_url="data:,ip=198.51.100.7")

    rented = provider.rent(box(tmp_path))

    assert rented == expected


@pytest.mark.model
@pytest.mark.assertion("GCP-2")
@pytest.mark.parametrize(
    ("labels", "recreated", "faults", "expected"),
    [
        pytest.param(LABELS, {}, {}, (None, [TEAMMATES_VM], False, 1), id="ours-gone-with-its-disk"),
        pytest.param(
            LABELS | {"createdby": "teammate"},
            {},
            {},
            (
                f"gcp:{ZONE}:{FIRST}: its createdby label reads 'teammate', not 'erfan'; it was left alone",
                [FIRST, TEAMMATES_VM],
                True,
                0,
            ),
            id="relabelled-as-a-teammates-left-alone",
        ),
        pytest.param(
            LABELS,
            {NAME: SECOND},
            {},
            (None, [SECOND, TEAMMATES_VM], True, 1),
            id="a-vm-made-again-under-its-name",
        ),
        pytest.param(
            LABELS,
            {},
            {"compute instances delete": [1, "ERROR: (gcloud) Quota exceeded"]},
            (
                (
                    "the destroy failed on the provider: gcloud compute instances delete: exit 1: ERROR: (gcloud) "
                    "Quota exceeded"
                ),
                [FIRST, TEAMMATES_VM],
                True,
                1,
            ),
            id="a-refused-delete-of-a-vm-still-listed-fails",
        ),
        pytest.param(
            LABELS,
            {},
            {"compute instances list": [1, "Backend Error"]},
            (
                (
                    "the destroy failed on the provider: gcloud compute instances list: exit 1: ERROR: "
                    "(gcloud.compute.instances.list) Some requests did not succeed: - Backend Error"
                ),
                [FIRST, TEAMMATES_VM],
                True,
                0,
            ),
            id="a-failed-listing-fails-with-no-delete",
        ),
    ],
)
def test_destroy_reads_the_name_labels_and_id_back_and_leaves_any_other_vm(
    gcp_project, tmp_path, labels, recreated, faults, expected
):
    """With our VM made beside a teammate's, a destroy of ours deletes it and its disk and waits until it is gone; one
    whose VM now reads the teammate's createdby deletes nothing and says why; one whose VM another account deleted
    and made again under the name, which GCP allows, leaves the new VM and its disk, since the delete names the
    recorded id, and reads ours as gone once the delete's not-found is settled by a listing, as after a preemption.
    A destroy that trusted the name alone would end whichever VM holds it, a teammate's among them; one that took the
    not-found as a failure would hold a gone box outstanding. A delete GCP refuses with the VM still listed names the
    refusal; one that read it as gone would leave the box billing with no record. A listing whose requests fail, which
    gcloud answers with `[]` and exit 0 unless `compute/allow_partial_error` is false, fails the destroy with no
    delete; one read as an empty zone would record a running box gone. The stand-in refuses a flag gcloud doesn't
    take, so the first case fails on a delete that passes one, as `--async` was."""
    (gcp_project / "faults.json").write_text(json.dumps(faults))
    gcp = Gcp(cli=str(gcp_project / "gcloud"))
    numeric = create(gcp, box(tmp_path))
    held = state(gcp_project)
    held["vms"][numeric]["labels"], held["recreated"] = labels, recreated
    (gcp_project / "state.json").write_text(json.dumps(held))

    why = destroy(gcp, ZONE, numeric, NAME, owner="erfan", run="0a1b2c3d", pause_s=0.0)
    after = state(gcp_project)

    deletes = len(calls(gcp_project, "delete"))
    assert (why, sorted(after["vms"]), f"{ZONE}/{NAME}" in after["disks"], deletes) == expected


@pytest.mark.model
@pytest.mark.assertion("GCP-3")
def test_the_listing_returns_only_the_owners_vms_of_the_run(gcp_project, tmp_path):
    """Our VMs of run 0a1b2c3d and 9f8e7d6c beside a teammate's of run 0a1b2c3d: the run's listing holds ours of that
    run alone, the owner's both of ours. A listing wider than the owner's label would show a release a teammate's VM as
    the run's."""
    gcp = Gcp(cli=str(gcp_project / "gcloud"))
    ours = create(gcp, box(tmp_path))
    other = create(gcp, box(tmp_path, name="erfan-place-9f8e7d6c-1", run="9f8e7d6c"))

    assert (sorted(owned(gcp, "erfan", run="0a1b2c3d")), sorted(owned(gcp, "erfan"))) == ([ours], [ours, other])


@pytest.mark.unit
@pytest.mark.assertion("GCP-3")
@pytest.mark.parametrize(
    ("status", "address", "expected"),
    [
        pytest.param("STAGING", "192.0.2.20", ("starting", None, None, ""), id="staging"),
        pytest.param("RUNNING", "192.0.2.20", ("running", "192.0.2.20", 22, ""), id="running"),
        pytest.param(
            "RUNNING", None, ("lost", None, None, "it runs with no public IPv4 address"), id="running-with-no-address"
        ),
        pytest.param(
            "TERMINATED", "192.0.2.20", ("lost", None, None, "the provider shows it TERMINATED"), id="preempted"
        ),
    ],
)
def test_a_vm_reads_as_the_ports_box_state(status, address, expected):
    """A VM GCP stages starts; one running with its address runs there, ssh on 22; one running with no public address,
    or stopped as a preemption or a power-off leaves it, is lost. A wait that took a stopped VM as starting would hold
    the seed until its deadline; one that took a VM with no address as running would hand the ring a box no peer
    reaches."""
    row = {
        "name": NAME,
        "status": status,
        "networkInterfaces": [{"accessConfigs": [{"natIP": address}]}],
    }

    seen = listed_from_gcp(row)

    assert (seen.state, seen.public_ip, seen.ssh_port, seen.note) == expected


@pytest.mark.model
@pytest.mark.assertion("GCP-4")
@pytest.mark.parametrize(
    ("scheduling", "boot", "labelled", "refusal"),
    [
        pytest.param(
            {"terminationTime": "2099-01-01T01:00:00.000Z"},
            {},
            True,
            "its termination time is 2099-01-01T01:00:00.000Z, not 2099-01-01T00:00:00Z",
            id="a-later-termination-time",
        ),
        pytest.param(
            {"instanceTerminationAction": "STOP"},
            {},
            True,
            "its termination action is STOP, not DELETE",
            id="stopped-not-deleted",
        ),
        pytest.param(
            {"provisioningModel": "STANDARD"},
            {},
            True,
            "its provisioning model is STANDARD, not SPOT",
            id="on-demand",
        ),
        pytest.param(
            {}, {}, False, "its boot disk: its createdby label reads None, not 'erfan'", id="an-unlabelled-disk"
        ),
        pytest.param(
            {}, {"autoDelete": False}, True, "its boot disk is not deleted with it", id="a-disk-that-outlives-it"
        ),
    ],
)
def test_the_guard_reads_back_armed_only_as_created(gcp_project, tmp_path, scheduling, boot, labelled, refusal):
    """A VM made as GCP-1's, but deleted an hour after the run's cap's limit, stopped rather than deleted there, made
    on demand, with its boot disk never labelled, or with its boot disk kept past it: the guard's read names what
    differs. A read that passed a later time would let the box bill past the cap; one that passed STOP would leave its
    disk billing with no guard; one that passed the unlabelled disk would leave a disk the watcher can't see as
    Erfan's; one that passed a kept disk would leave it billing once GCP deletes the VM."""
    gcp = Gcp(cli=str(gcp_project / "gcloud"))
    numeric = create(gcp, box(tmp_path))
    if labelled:
        label_disk(gcp, box(tmp_path))
    held = state(gcp_project)
    held["vms"][numeric]["scheduling"] |= scheduling
    held["vms"][numeric]["disks"][0] |= boot
    (gcp_project / "state.json").write_text(json.dumps(held))

    why = guard_refusal(gcp, ZONE, numeric, owner="erfan", run="0a1b2c3d", name=NAME, termination_utc=LIMIT)

    assert why == refusal


@pytest.mark.model
@pytest.mark.assertion("GCP-5")
def test_the_runs_rules_admit_exactly_its_addresses_and_never_an_empty_source(gcp_project):
    """The operator at 198.51.100.7 and members 192.0.2.20 and 192.0.2.21: the run's two rules on example-ring admit
    the operator's ssh, the ring's TCP port and UDP, and the members' probe ports, the ring's TCP and UDP ports and
    ICMP, and no member's ssh, each a /32, both under the run's tag and mark; a member replaced by 192.0.2.22 shuts
    192.0.2.21 in the same update, the operator's rule taking 203.0.113.9, where its machine was measured since, in
    place of 198.51.100.7, and a members' rule made with neither ICMP nor the ring's TCP port takes both in that
    update; with no member left the members' rule is deleted, since GCP reads a rule with no source as every address;
    a drop then deletes the operator's. A rule left with no source would open the ring's ports to the internet, an
    operator's rule kept at its old source would refuse the machine's ssh, and one without the ring's TCP port would
    keep a TLS ring's links and its host check out."""
    gcp = Gcp(cli=str(gcp_project / "gcloud"))
    mark = gcp_rules.mark("erfan", "0a1b2c3d")
    run = {"label": TAG, "owner": "erfan", "run": "0a1b2c3d"}

    opened = gcp_rules.admit(gcp, **run, members=["192.0.2.21", "192.0.2.20"], operator="198.51.100.7")
    first = state(gcp_project)["rules"]
    older = state(gcp_project)
    older["rules"][f"{TAG}-ring"]["allowed"] = "tcp:40000-40002,udp:40003"
    (gcp_project / "state.json").write_text(json.dumps(older))
    moved = gcp_rules.admit(gcp, **run, members=["192.0.2.20", "192.0.2.22"], operator="203.0.113.9")
    second = {name: (r["allowed"], r["sourceRanges"]) for name, r in state(gcp_project)["rules"].items()}
    emptied = gcp_rules.admit(gcp, **run, members=[], operator="203.0.113.9")
    third = sorted(state(gcp_project)["rules"])
    gcp_rules.drop(gcp, label=TAG, owner="erfan", run="0a1b2c3d")

    assert (opened, moved, emptied, third, state(gcp_project)["rules"]) == ([], [], [], [f"{TAG}-op"], {})
    assert {
        name: (r["allowed"], r["sourceRanges"], r["targetTags"], r["description"]) for name, r in first.items()
    } == {
        f"{TAG}-op": ("tcp:22,tcp:40003,udp:40003", ["198.51.100.7/32"], [TAG], mark),
        f"{TAG}-ring": ("tcp:40000-40003,udp:40003,icmp", ["192.0.2.20/32", "192.0.2.21/32"], [TAG], mark),
    }
    assert second == {
        f"{TAG}-op": ("tcp:22,tcp:40003,udp:40003", ["203.0.113.9/32"]),
        f"{TAG}-ring": ("tcp:40000-40003,udp:40003,icmp", ["192.0.2.20/32", "192.0.2.22/32"]),
    }


@pytest.mark.model
@pytest.mark.assertion("GCP-5")
def test_a_rule_under_the_runs_name_that_reads_as_anothers_is_left_alone(gcp_project):
    """A rule named as the run's members' rule whose description is a teammate's: admitting the run's members leaves
    its sources as they were and names it, and a drop leaves it too. Rewriting it would open or shut a teammate's
    boxes."""
    gcp = Gcp(cli=str(gcp_project / "gcloud"))
    held = state(gcp_project)
    teammate = {"name": f"{TAG}-ring", "network": "x/networks/example-ring", "sourceRanges": ["203.0.113.5/32"]}
    held["rules"][f"{TAG}-ring"] = teammate | {"description": "createdby=teammate"}
    (gcp_project / "state.json").write_text(json.dumps(held))
    run = {"label": TAG, "owner": "erfan", "run": "0a1b2c3d"}

    left = gcp_rules.admit(gcp, **run, members=["192.0.2.20"], operator="198.51.100.7")
    gcp_rules.drop(gcp, **run)

    assert left == [f"rule {TAG}-ring reads as another's ('createdby=teammate'), so it was left alone"]
    assert list(state(gcp_project)["rules"]) == [f"{TAG}-ring"]
    assert state(gcp_project)["rules"][f"{TAG}-ring"]["sourceRanges"] == ["203.0.113.5/32"]


@pytest.mark.model
@pytest.mark.assertion("GCP-6")
def test_an_offer_prices_the_machine_its_disk_address_and_egress_from_the_catalog(gcp_project, catalog_url):
    """us-east4-c from the catalog's two pages, past the spot core in us-east5 and the on-demand core in us-east4: 48
    vCPUs at 0.0181, 180 GiB at 0.002177 and one card at 0.5527 make 1.81336 USD an hour, and with a 64 GiB disk at
    us-east4's 0.10 a GiB-month over 730 hours and the 0.0025 address, 1.824627; its egress at the highest of its
    tiers, 0.11 a GiB, makes 2 GiB cost 0.22. A price that took the other region's core, disk or egress, the
    on-demand core, or the free or cheaper egress tier would set the cap's limit from the wrong rate."""
    gcp = Gcp(cli=str(gcp_project / "gcloud"))

    offer = gcp_prices.offer(gcp, ZONE, gcp_prices.catalog(gcp, url=catalog_url))

    assert (offer.instance_usd_per_hour, offer.usd_per_hour(64), offer.egress_usd(2 * 2**30 / 3600, 1.0)) == (
        pytest.approx(1.81336),
        pytest.approx(1.8246271, abs=1e-6),
        pytest.approx(0.22),
    )


@pytest.mark.model
@pytest.mark.assertion("GCP-6")
@pytest.mark.parametrize(
    ("url", "zone", "match", "token_read"),
    [
        pytest.param(
            "https://catalog.example/skus", ZONE, "catalog.example is not cloudbilling.googleapis.com", False, id="far"
        ),
        pytest.param(None, "us-east5-a", "0 spot ram SKUs in us-east5, not one", True, id="a-region-missing-a-sku"),
        pytest.param(
            None, "us-west1-a", "no disk or egress SKU priced above 0 in us-west1", True, id="a-region-with-no-disk"
        ),
        pytest.param("/moved", ZONE, r"a page failed \(HTTPError 302\)", True, id="a-redirect"),
    ],
)
def test_a_catalog_elsewhere_or_a_missing_sku_is_refused_by_name(
    gcp_project, catalog_url, url, zone, match, token_read
):
    """A catalog at any host but Google's or this machine's is refused before the login's token is read, so the token
    never leaves for it; a catalog reply that redirects ends the read, since urllib would follow it with the token; a
    region whose spot memory SKU the catalog doesn't list is refused by name. A price read from elsewhere would hand
    the account's token to that host; a missing SKU priced at 0 would pass any cap."""
    gcp = Gcp(cli=str(gcp_project / "gcloud"))
    target = catalog_url + url if url == "/moved" else url or catalog_url

    with pytest.raises(GcpError, match=match):
        gcp_prices.offer(gcp, zone, gcp_prices.catalog(gcp, url=target))

    assert bool(calls(gcp_project, "print-access-token")) is token_read
