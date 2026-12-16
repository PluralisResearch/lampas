"""A stand-in for gcloud at the calls `pluralis.cli.gcp` and `pluralis.cli.gcp_rules` make, over the state in
STAND_IN_GCP (`state.json`), each call's words appended to `calls.jsonl` there. It answers as project PROJECT does for
the state's `account` (erfan@example.com unless set): every call must name the configuration CONFIGURATION, the project
and `--quiet`, or it is refused with gcloud's usage exit 2, so no call reads the active configuration; a VM create
without the `createdby` label is refused as the org policy refuses it, and a create under a name the zone already holds
as a name conflict, each with exit 1; any account may delete any VM, as a project editor may, since only the tools' own
reads keep another's VM safe. A call that passes a flag outside TAKES is refused with gcloud's exit 2 and its
`unrecognized arguments` line, so a flag gcloud doesn't take fails here too. A VM is created RUNNING at the state's
`address` (127.0.0.1 unless set), its boot disk named as the VM and made with no labels, its termination time written
back in GCP's own form, with milliseconds and a Pacific offset. A delete by name or numeric id answers `[]`, as gcloud
does once the delete's operation is done; the VM then lists once as STOPPING and is gone after, with its disk. A name
in the state's `recreated` stands for a VM another account deleted and created again under that name between a read and
a delete: a delete then meets the new VM under the id `recreated` names, so a delete by the old id finds nothing and
one by name ends the new VM. A call that `faults.json` there names, by its first three words or `*` for every call,
fails with its exit status and stderr, as every call does once the login lapses; one naming `compute instances list` is
a listing whose requests fail, answered as gcloud's lister answers it (`answer_fault`).

A VM created with `--max-run-duration` instead of a termination time ends that long after it runs, which GCP shows in
`resourceStatus.scheduling.terminationTimestamp` and never in `scheduling.terminationTime`; `set-scheduling` changes
the duration of a stopped VM alone, `start` runs it again from now, and `stop` stops it, listed TERMINATED without
that timestamp, as GCP lists a stopped VM. A zone in the state's `stockouts` refuses every create there as GCP does
when it has no room, `start_refusals` refuses that many starts for room first, and `create_fails_after` names a
create's failure that comes after the VM was made, as a
create that timed out. After each call, a VM whose record names a test's fake box's `home` gets the ssh sources of the
rules that target its network tag written to `firewall` there, one CIDR a line, which the stand-in ssh reaches it
through.
"""

import json
import os
import re
import sys
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path

# why: the account the tests' environment names (`fixtures.ACCOUNTS`), as an operator's `.env` names theirs
CONFIGURATION = "example"
PROJECT = "example-project"
ZONES_URL = f"https://www.googleapis.com/compute/v1/projects/{PROJECT}/zones"
NETWORKS_URL = f"https://www.googleapis.com/compute/v1/projects/{PROJECT}/global/networks"
# why: what `auth print-access-token` prints, the bearer the catalog stand-in takes
ISSUED = "ya29.stand-in"
# why: GCP writes its instants in the project's Pacific time, with milliseconds
PACIFIC = timezone(timedelta(hours=-8))
# why: the shapes `compute machine-types describe` gives: g4-standard-48's memory 180 GiB in MB, c4d-highcpu-32's 60
# GiB, with no accelerators field, as GCP leaves it out for a machine without a card
SHAPES = {
    "g4-standard-48": {"guestCpus": 48, "memoryMb": 184_320, "accelerators": [{"guestAcceleratorCount": 1}]},
    "c4d-highcpu-32": {"guestCpus": 32, "memoryMb": 61_440},
}
FIRST_ID = 4_000_000_000_000_000_001
# why: the warning gcloud 587.0.0 prints before a create's refusal when the boot disk outgrows the image, longer than
# the 300 characters of stderr an error keeps
DISK_WARNING = (
    "WARNING: Some requests generated warnings:\n - Disk size: '114 GB' is larger than image size: '50 GB'. You might "
    "need to resize the root repartition manually if the operating system does not support automatic resizing. See "
    "https://cloud.google.com/compute/docs/disks/add-persistent-disk#resize_pd for details.\n"
)
# why: the flags each call the tools make takes beside --configuration, --project, --quiet and --format, each read from
# that command's help in gcloud 587.0.0; a flag the tools start to pass joins its set only once that help lists it
TAKES: dict[str, set[str]] = {
    "compute instances create": {
        "--zone",
        "--machine-type",
        "--provisioning-model",
        "--instance-termination-action",
        "--termination-time",
        "--max-run-duration",
        "--maintenance-policy",
        "--no-restart-on-failure",
        "--image-family",
        "--image-project",
        "--boot-disk-size",
        "--boot-disk-type",
        "--boot-disk-provisioned-iops",
        "--boot-disk-provisioned-throughput",
        "--boot-disk-auto-delete",
        "--network",
        "--network-tier",
        "--tags",
        "--no-service-account",
        "--no-scopes",
        "--labels",
        "--metadata",
        "--metadata-from-file",
    },
    "compute instances delete": {"--zone"},
    "compute instances set-scheduling": {"--zone", "--max-run-duration"},
    "compute instances start": {"--zone"},
    "compute instances stop": {"--zone"},
    "compute instances list": {"--filter", "--zones"},
    "compute disks add-labels": {"--zone", "--labels"},
    "compute disks describe": {"--zone"},
    "compute machine-types describe": {"--zone"},
    "compute networks list": {"--filter"},
    "compute firewall-rules create": {
        "--network",
        "--direction",
        "--action",
        "--rules",
        "--source-ranges",
        "--target-tags",
        "--description",
    },
    "compute firewall-rules update": {"--source-ranges", "--rules"},
    "compute firewall-rules delete": set(),
    "compute firewall-rules list": {"--filter"},
}
# why: the one call gcloud answers through its multi-scope lister, which reads a failed request as a partial result
INSTANCE_LISTING = "compute instances list"
GLOBAL_FLAGS = {"--configuration", "--project", "--quiet", "--format"}


def parse(words: list[str]) -> tuple[list[str], dict[str, str]]:
    """A call's positional words and its options, `--key=value` by key, a bare flag's value empty."""
    positional = [word for word in words if not word.startswith("--")]
    options = dict([*word.split("=", 1), ""][:2] for word in words if word.startswith("--"))
    return positional, options


def answer_fault(fault: list, *, listing: bool) -> int:
    """A call whose requests fail: an instance listing answers as gcloud's lister does, `[]` and exit 0 with its
    warning unless `compute/allow_partial_error` is false in its environment, then `[]` and exit 1 with its error;
    every other call, and a failure of every call such as a lapsed login, prints the fault's stderr and exits with its
    status."""
    if listing:
        if os.environ.get("CLOUDSDK_COMPUTE_ALLOW_PARTIAL_ERROR") != "false":
            print("[]")
            print(f"WARNING: Some requests did not succeed.\n - {fault[1]}", file=sys.stderr)
            return 0
        print("[]")
        print(f"ERROR: (gcloud.compute.instances.list) Some requests did not succeed:\n - {fault[1]}", file=sys.stderr)
        return 1
    print(fault[1], file=sys.stderr)
    return fault[0]


def pairs(text: str) -> dict[str, str]:
    """gcloud's `key=value,...` as a mapping."""
    return dict(item.split("=", 1) for item in text.split(",") if item)


def main(words: list[str]) -> int:
    """Answer one call and save the state."""
    home = Path(os.environ["STAND_IN_GCP"])
    with (home / "calls.jsonl").open("a") as calls:
        calls.write(json.dumps(words) + "\n")
    positional, options = parse(words)
    faults = json.loads((home / "faults.json").read_text()) if (home / "faults.json").exists() else {}
    if (fault := faults.get(" ".join(positional[:3]), faults.get("*"))) is not None:
        listing = " ".join(positional[:3]) == INSTANCE_LISTING and INSTANCE_LISTING in faults
        return answer_fault(fault, listing=listing)
    wanted = (CONFIGURATION, PROJECT, True)
    if (options.get("--configuration"), options.get("--project"), "--quiet" in options) != wanted:
        refusal = f"ERROR: (gcloud) every call names --configuration={CONFIGURATION}, the project and --quiet"
        print(refusal, file=sys.stderr)
        return 2
    command = " ".join(positional[:3])
    if unknown := sorted(set(options) - GLOBAL_FLAGS - TAKES.get(command, set())):
        where = command.replace(" ", ".")
        print(f"ERROR: (gcloud.{where}) unrecognized arguments: {' '.join(unknown)}", file=sys.stderr)
        return 2
    state = json.loads((home / "state.json").read_text())
    reply, status = answer(positional, options, state)
    (home / "state.json").write_text(json.dumps(state))
    fenced(state)
    if status:
        print(reply, file=sys.stderr)
        return status
    if reply is not None:
        print(reply if isinstance(reply, str) and "--format" not in options else json.dumps(reply))
    return 0


def answer(positional: list[str], options: dict[str, str], state: dict) -> tuple[object, int]:  # noqa: PLR0911  # why: one answer per call the stand-in serves, as the match reads
    """The reply to one call and its exit status."""
    vms, zone = state.setdefault("vms", {}), options.get("--zone", "")
    match positional:
        case ["config", "get", "account"]:
            return state.get("account", "erfan@example.com"), 0
        case ["auth", "print-access-token"]:
            return ISSUED, 0
        case ["compute", "networks", "list"]:
            name = options["--filter"].removeprefix("name=")
            return [{"name": n} for n in state.get("networks", []) if n == name], 0
        case ["compute", "machine-types", "describe", machine] if machine in SHAPES:
            return SHAPES[machine], 0
        case ["compute", "instances", "create", name]:
            return create(name, options, state)
        case ["compute", "instances", "list"]:
            return listed(options, vms), 0
        case ["compute", "instances", "delete", key]:
            return delete(key, zone, state)
        case ["compute", "instances", "set-scheduling" | "start" | "stop" as verb, key]:
            return restarted(verb, key, options, state)
        case ["compute", "disks", "add-labels" | "describe" as verb, name]:
            disk = state.setdefault("disks", {}).get(f"{zone}/{name}")
            if disk is None:
                return f"ERROR: (gcloud.compute.disks.{verb}) The resource 'disks/{name}' was not found", 1
            disk["labels"] |= pairs(options.get("--labels", ""))
            return disk, 0
    return rules(positional, options, state.setdefault("rules", {}))


def create(name: str, options: dict[str, str], state: dict) -> tuple[object, int]:
    """A VM create's reply: refused without the `createdby` label or under a name its zone holds, else the VM."""
    zone, labels = options["--zone"], pairs(options.get("--labels", ""))
    if zone in state.get("stockouts", []):
        return f"{DISK_WARNING}ERROR: (gcloud.compute.instances.create) ZONE_RESOURCE_POOL_EXHAUSTED: {zone}", 1
    if "createdby" not in labels:
        return "ERROR: (gcloud.compute.instances.create) Constraint violated: the label createdby is required", 1
    if any(vm["name"] == name and vm["zone"].endswith(f"/{zone}") for vm in state["vms"].values()):
        return f"ERROR: (gcloud.compute.instances.create) The resource '{name}' already exists", 1
    numeric = str(FIRST_ID + state.setdefault("made", 0))
    state["made"] += 1
    run_s = int(options.get("--max-run-duration", "0s").removesuffix("s"))
    ends = options.get("--termination-time") or datetime.now(UTC) + timedelta(seconds=run_s)
    due = (ends if isinstance(ends, datetime) else datetime.fromisoformat(ends)).astimezone(PACIFIC)
    stamp = due.isoformat(timespec="milliseconds")
    vm = {
        "id": numeric,
        "name": name,
        "zone": f"{ZONES_URL}/{zone}",
        "status": "RUNNING",
        "labels": labels,
        "tags": {"items": [options["--tags"]]},
        "scheduling": {
            "provisioningModel": options["--provisioning-model"],
            "instanceTerminationAction": options["--instance-termination-action"],
            **({"maxRunDuration": {"seconds": str(run_s)}} if run_s else {"terminationTime": stamp}),
        },
        **({"resourceStatus": {"scheduling": {"terminationTimestamp": stamp}}} if run_s else {}),
        "disks": [
            {
                "boot": True,
                "autoDelete": "--boot-disk-auto-delete" in options,
                "source": f"{ZONES_URL}/{zone}/disks/{name}",
            }
        ],
        "networkInterfaces": [{"accessConfigs": [{"natIP": state.get("address", "127.0.0.1")}]}],
    }
    state["vms"][numeric] = vm
    state.setdefault("disks", {})[f"{zone}/{name}"] = {"name": name, "zone": f"{ZONES_URL}/{zone}", "labels": {}}
    if (late := state.pop("create_fails_after", None)) is not None:
        return f"ERROR: (gcloud.compute.instances.create) {late}", 1
    return [vm], 0


def restarted(verb: str, key: str, options: dict[str, str], state: dict) -> tuple[object, int]:
    """A `set-scheduling` of a stopped VM's run duration, a `start` that runs it again from now unless the zone
    refuses it for room first, or a `stop`."""
    zone = options["--zone"]
    found = next((vm for vm in state["vms"].values() if vm["zone"].endswith(f"/{zone}") and vm["id"] == key), None)
    if found is None:
        return f"ERROR: (gcloud.compute.instances.{verb}) The resource 'instances/{key}' was not found", 1
    held = found["scheduling"]
    if verb == "set-scheduling":
        if found["status"] != "TERMINATED":
            return "ERROR: (gcloud.compute.instances.set-scheduling) The instance must be stopped", 1
        held["maxRunDuration"] = {"seconds": options["--max-run-duration"].removesuffix("s")}
        return None, 0
    if verb == "stop":
        found["status"] = "TERMINATED"
        found.pop("resourceStatus", None)
        return [found], 0
    if state.get("start_refusals", 0) > 0:
        state["start_refusals"] -= 1
        return f"ERROR: (gcloud.compute.instances.start) ZONE_RESOURCE_POOL_EXHAUSTED: {zone} has no room", 1
    found["status"] = "RUNNING"
    due = datetime.now(UTC) + timedelta(seconds=int(held["maxRunDuration"]["seconds"]))
    found["resourceStatus"] = {
        "scheduling": {"terminationTimestamp": due.astimezone(PACIFIC).isoformat(timespec="milliseconds")}
    }
    return [found], 0


def listed(options: dict[str, str], vms: dict[str, dict]) -> list[dict]:
    """The VMs every `key=value` term of `--filter` matches, `id` or `labels.<key>`, in `--zones` when given; a VM
    listed STOPPING is gone after."""
    terms = [term.split("=", 1) for term in options.get("--filter", "").split(" AND ") if term]
    zones = options.get("--zones", "")
    shown = [
        vm
        for vm in vms.values()
        if (not zones or vm["zone"].endswith(f"/{zones}"))
        and all(
            (vm["id"] if key == "id" else vm["labels"].get(key.removeprefix("labels."))) == value
            for key, value in terms
        )
    ]
    for vm in shown:
        if vm["status"] == "STOPPING":
            vms.pop(vm["id"])
    return shown


def delete(key: str, zone: str, state: dict) -> tuple[object, int]:
    """A delete by name or numeric id, after the swaps `recreated` names: the zone's VM `key` names set STOPPING with
    its disk gone, and gcloud's `[]` once the delete is done."""
    vms = state["vms"]
    in_zone = [vm for vm in vms.values() if vm["zone"].endswith(f"/{zone}")]
    for vm in in_zone:
        if (new := state.get("recreated", {}).pop(vm["name"], None)) is not None:
            vms[new] = vms.pop(vm["id"]) | {"id": new}
    in_zone = [vm for vm in vms.values() if vm["zone"].endswith(f"/{zone}")]
    found = next((vm for vm in in_zone if key in {vm["name"], vm["id"]}), None)
    if found is None:
        return f"ERROR: (gcloud.compute.instances.delete) The resource 'instances/{key}' was not found", 1
    found["status"] = "STOPPING"
    state["disks"].pop(f"{zone}/{found['name']}", None)
    return [], 0


def fenced(state: dict) -> None:
    """Write each VM whose record names a fake box's home the ssh sources of the rules that target its network tag,
    into `firewall` there."""
    for vm in state.get("vms", {}).values():
        if "home" in vm:
            tags = set(vm.get("tags", {}).get("items", []))
            reaching = [rule for rule in state.get("rules", {}).values() if tags & set(rule["targetTags"])]
            ssh = sorted(
                {cidr for rule in reaching if "tcp:22" in rule["allowed"].split(",") for cidr in rule["sourceRanges"]}
            )
            Path(vm["home"], "firewall").write_text("".join(f"{cidr}\n" for cidr in ssh))


def rules(positional: list[str], options: dict[str, str], held: dict[str, dict]) -> tuple[object, int]:
    """The reply to a firewall rule call: a list filtered by `<field>~<regex>`, and a rule with no source admitting
    every address, as GCP reads it."""
    match positional:
        case ["compute", "firewall-rules", "list"]:
            field, _, pattern = options["--filter"].partition("~")
            return [rule for rule in held.values() if re.search(pattern, str(rule.get(field, "")))], 0
        case ["compute", "firewall-rules", "create", name]:
            if name in held:
                return f"ERROR: (gcloud.compute.firewall-rules.create) The resource '{name}' already exists", 1
            held[name] = {
                "name": name,
                "network": f"{NETWORKS_URL}/{options['--network']}",
                "direction": options["--direction"],
                "allowed": options["--rules"],
                "sourceRanges": options.get("--source-ranges", "0.0.0.0/0").split(","),
                "targetTags": options["--target-tags"].split(","),
                "description": options.get("--description", ""),
            }
            return [held[name]], 0
        case ["compute", "firewall-rules", "update", name]:
            held[name]["sourceRanges"] = options["--source-ranges"].split(",")
            held[name]["allowed"] = options.get("--rules", held[name]["allowed"])
            return None, 0
        case ["compute", "firewall-rules", "delete", name]:
            held.pop(name)
            return None, 0
    return f"ERROR: (gcloud) unknown call {positional}", 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
