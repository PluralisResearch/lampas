"""A stand-in for the AWS CLI at the calls `pluralis.cli.aws` makes, over the state in STAND_IN_AWS (`state.json`),
each call's words appended to `calls.jsonl` there. It answers as an account that enforces the ownership rule does for
the session STAND_IN_AWS_USER: a launch without `Owner=<that user>` on its instance and its volume is refused, as is a
launch that tags any other resource (the account denies `ec2:CreateTags` on a network interface) and a terminate of a
box whose `Owner` is another's, each with the CLI's `UnauthorizedOperation` and exit 254; a launch repeating a
`ClientToken` returns the first launch's instance; a terminated box reads `shutting-down` once, then `terminated`, and
an id the account doesn't hold reads `InvalidInstanceID.NotFound` with exit 254, as EC2 answers `--instance-ids` for an
id it doesn't know. The tag specifications are read only in the one form the tools send, a single JSON list, and any
other form is refused with the CLI's parameter error and exit 252 before any request; the CLI itself refuses JSON tags
inside its shorthand, the form the tools sent before. Before any of that, a call that passes a flag with no value after
it, or one its operation's help doesn't list (TAKES), or lacks one its synopsis requires (REQUIRED), is refused as the
CLI's argument parser refuses it, with exit 252 and the CLI's line. A security group is made, changed and deleted only
by its owner, its rules sent as one JSON list, each change and the delete answered `"Return": true`, and deleted only
once no box that may bill holds it; a group whose name or description holds a character outside the set EC2 documents
for a VPC's groups is refused with InvalidParameterValue. The read-only profile READ_PROFILE alone reads the Price List
and the spot price history, and every other call takes `--profile PROFILE`, as the account allows. The Price List
answers with the products whose attributes match every filter, each price held beside the same product under other
terms and in another region (`products`), and `describe-images` with the images whose owner and fields match its
filters. A launch runs at once at STAND_IN_AWS_ADDRESS (127.0.0.1 unless set), in the state STAND_IN_AWS_LAUNCH_STATE
names (running unless set), as a box its provider stops at once does. A call that `faults.json` there names, by
`<service> <operation>` or `*` for every call, fails with its exit status and stderr, as every call does once the
session's login lapses, and prints the reply a third entry gives, as the CLI prints what it read from an HTTP 200 that
isn't the operation's whole answer. After each call, a box whose record names a test's fake box's `home` gets the ssh
sources its groups admit written to `firewall` there, one CIDR a line, which the stand-in ssh reaches it through.
"""

import fnmatch
import json
import os
import re
import sys
from pathlib import Path
from typing import NotRequired, TypedDict, cast

ACCOUNT = "111122223333"
# why: the profiles the tests' environment names (`fixtures.ACCOUNTS`), as an operator's `.env` names theirs
PROFILE = "example-agent"
READ_PROFILE = "example-read"
DENIED = "An error occurred (UnauthorizedOperation) when calling the {} operation: You are not authorized"
NOT_FOUND = "An error occurred (InvalidInstanceID.NotFound) when calling the DescribeInstances operation: {} not found"
# why: the resource types an account that enforces the ownership rule lets a launch tag
TAGGABLE = frozenset({"instance", "volume"})
# why: the characters EC2 takes in a VPC security group's name and description (CreateSecurityGroupRequest in the CLI's
# own EC2 model), at most 255 of them
GROUP_TEXT = re.compile(r"[a-zA-Z0-9 ._\-:/()#,@\[\]+=&;{}!$*]{1,255}")
# why: the Price List's attributes of the one on-demand product each price names, and the other terms the Price List
# lists the same instance or volume under: another operating system, tenancy, software, capacity or volume type
INSTANCE = {
    "instanceType": "g7e.2xlarge",
    "operatingSystem": "Linux",
    "tenancy": "Shared",
    "preInstalledSw": "NA",
    "capacitystatus": "Used",
}
INSTANCE_TERMS = (
    {"operatingSystem": "Windows"},
    {"tenancy": "Dedicated"},
    {"preInstalledSw": "SQL Std"},
    {"capacitystatus": "UnusedCapacityReservation"},
    {"instanceType": "g7e.4xlarge"},
)
DISK = {"productFamily": "Storage", "volumeApiName": "gp3"}
DISK_TERMS = ({"volumeApiName": "gp2"}, {"productFamily": "Storage Snapshot"})
# why: the describe-images filters by their image field
IMAGE_FIELDS = {"name": "Name", "state": "State", "architecture": "Architecture"}


class Box(TypedDict):
    """One instance in the stand-in's state: its state name, its tags, its volume's tags and the client token it was
    launched under."""

    state: str
    tags: dict[str, str]
    volume_tags: NotRequired[dict[str, str]]
    token: str
    address: NotRequired[str]
    groups: NotRequired[list[str]]
    home: NotRequired[str]


class Group(TypedDict):
    """One security group: its name, its tags and its inbound rules as [protocol, first port, last port, CIDR]."""

    name: str
    tags: dict[str, str]
    rules: list[list[object]]


class State(TypedDict):
    """The stand-in account: its instances by id, its schedules by name, its security groups by id, the USD price of
    each `<kind>:<region>` (kind `instance` an hour, `gp3` a GB-month), each region's spot rows and the images."""

    instances: dict[str, Box]
    schedules: dict[str, dict[str, object]]
    groups: NotRequired[dict[str, Group]]
    prices: NotRequired[dict[str, str]]
    spot: NotRequired[dict[str, list[dict[str, str]]]]
    images: NotRequired[list[dict[str, str]]]


# why: the calls only the read-only profile may make, since the profile that launches can't read the Price List
READS = (["pricing", "get-products"], ["ec2", "describe-spot-price-history"])
# why: the flags each call the tools make takes beside --profile, --region and --output, each read from that
# operation's `aws <service> <operation> help` in aws-cli 2.36.8, and those its synopsis requires; a flag the tools
# start to pass joins its set only once that help lists it
TAKES: dict[str, frozenset[str]] = {
    "sts get-caller-identity": frozenset(),
    "ec2 run-instances": frozenset(
        {
            "--image-id",
            "--instance-type",
            "--count",
            "--client-token",
            "--security-group-ids",
            "--instance-initiated-shutdown-behavior",
            "--metadata-options",
            "--block-device-mappings",
            "--user-data",
            "--tag-specifications",
            "--instance-market-options",
        }
    ),
    "ec2 describe-instances": frozenset({"--filters", "--instance-ids"}),
    "ec2 terminate-instances": frozenset({"--instance-ids"}),
    "scheduler create-schedule": frozenset(
        {
            "--name",
            "--schedule-expression",
            "--schedule-expression-timezone",
            "--flexible-time-window",
            "--action-after-completion",
            "--target",
        }
    ),
    "scheduler list-schedules": frozenset({"--name-prefix"}),
    "scheduler delete-schedule": frozenset({"--name"}),
    "pricing get-products": frozenset({"--service-code", "--filters"}),
    "ec2 describe-spot-price-history": frozenset({"--instance-types", "--product-descriptions", "--start-time"}),
    "ec2 describe-images": frozenset({"--owners", "--filters"}),
    "ec2 create-security-group": frozenset({"--group-name", "--description", "--tag-specifications"}),
    "ec2 describe-security-groups": frozenset({"--filters", "--group-ids"}),
    "ec2 authorize-security-group-ingress": frozenset({"--group-id", "--ip-permissions"}),
    "ec2 revoke-security-group-ingress": frozenset({"--group-id", "--ip-permissions"}),
    "ec2 delete-security-group": frozenset({"--group-id"}),
}
REQUIRED: dict[str, frozenset[str]] = {
    "ec2 terminate-instances": frozenset({"--instance-ids"}),
    "scheduler create-schedule": frozenset({"--name", "--schedule-expression", "--flexible-time-window", "--target"}),
    "scheduler delete-schedule": frozenset({"--name"}),
    "pricing get-products": frozenset({"--service-code"}),
    "ec2 create-security-group": frozenset({"--group-name", "--description"}),
}
GLOBAL_FLAGS = frozenset({"--profile", "--region", "--output"})
# why: the dash-led words argparse reads as a value rather than an option: a lone dash, a negative number as Python
# 3.12 reads one, or a word holding a space but for `--name=value` with no space in the name, which argparse reads
# first as the option it names or abbreviates (`_parse_optional`); for a name the operation lacks and under the CLI's
# own Python, which may be 3.13 or later and take any word starting with a dash and a digit as a number, the stand-in
# refuses more than the CLI does, never less
VALUE_LIKE = re.compile(r"-|-\d+|-\d*\.\d+|(?!--[^ =]*=).* .*", re.DOTALL)


def option(words: list[str], name: str) -> list[str]:
    """The values after `name`, up to the next option."""
    if name not in words:
        return []
    rest = words[words.index(name) + 1 :]
    return list(rest[: next((i for i, w in enumerate(rest) if w.startswith("--")), len(rest))])


def tag_specs(words: list[str]) -> dict[str, dict[str, str]] | None:
    """The `--tag-specifications` value's tags by resource type, or None when the value isn't one JSON list."""
    values = option(words, "--tag-specifications")
    if len(values) != 1 or not values[0].startswith("["):
        return None
    return {spec["ResourceType"]: {tag["Key"]: tag["Value"] for tag in spec["Tags"]} for spec in json.loads(values[0])}


def usage_refusal(words: list[str]) -> str | None:
    """What the CLI's argument parser says of a call before it reads a profile or sends a request: a known flag with no
    value, where the next word is missing or one argparse reads as an option, as it reads `-x`; a flag its operation's
    help doesn't list; or a flag its synopsis requires and the call lacks; None when it takes the call. A list flag
    (`--instance-ids`, `--filters`) may take no value in the CLI, which sends the call with an empty list or calls the
    next word an unknown option, so there the stand-in refuses more than the CLI does, with the same status."""
    operation, rest = " ".join(words[:2]), words[2:]
    known = GLOBAL_FLAGS | TAKES.get(operation, frozenset())
    for flag, after in zip(rest, [*rest[1:], "--"], strict=True):
        if flag in known and after.startswith("-") and not VALUE_LIKE.fullmatch(after):
            return f"argument {flag}: expected one argument"
    given = {word for word in rest if word.startswith("--")}
    if unknown := sorted(given - known):
        return f"Unknown options: {', '.join(unknown)}"
    if missing := sorted(REQUIRED.get(operation, frozenset()) - given):
        return f"the following arguments are required: {', '.join(missing)}"
    return None


def main(words: list[str]) -> int:
    """Answer one call and save the state."""
    home = Path(os.environ["STAND_IN_AWS"])
    user = os.environ.get("STAND_IN_AWS_USER", "erfan")
    with (home / "calls.jsonl").open("a") as calls:
        calls.write(json.dumps(words) + "\n")
    if (refused := usage_refusal(words)) is not None:
        print(f"aws: [ERROR]: {refused}", file=sys.stderr)
        return 252
    faults = json.loads((home / "faults.json").read_text()) if (home / "faults.json").exists() else {}
    if (fault := faults.get(" ".join(words[:2]), faults.get("*"))) is not None:
        print(fault[1], file=sys.stderr)
        for reply in fault[2:]:
            print(json.dumps(reply))
        return fault[0]
    wanted = [READ_PROFILE] if words[:2] in READS else [PROFILE]
    if option(words, "--profile") != wanted and words[:2] != ["sts", "get-caller-identity"]:
        print(f"the profile must be {wanted[0]}", file=sys.stderr)
        return 255
    state = json.loads((home / "state.json").read_text())
    reply, status = answer(words, state, user)
    (home / "state.json").write_text(json.dumps(state))
    fenced(state)
    if status:
        print(reply, file=sys.stderr)
        return status
    if reply is not None:
        print(json.dumps(reply))
    return 0


def answer(words: list[str], state: State, user: str) -> tuple[object, int]:  # noqa: PLR0911  # why: one answer per call the stand-in serves, as the match reads
    """The reply to one call and its exit status."""
    instances, schedules = state["instances"], state["schedules"]
    match words[:2]:
        case ["sts", "get-caller-identity"]:
            arn = f"arn:aws:sts::{ACCOUNT}:assumed-role/AWSReservedSSO_Operator_0a1b/{user}"
            return {"Account": ACCOUNT, "Arn": arn, "UserId": f"AROAEXAMPLE:{user}"}, 0
        case ["ec2", "run-instances"]:
            specs = tag_specs(words)
            if specs is None:
                return "Error parsing parameter '--tag-specifications': Expected: '=', received: '\"'", 252
            if set(specs) - TAGGABLE or any(specs.get(kind, {}).get("Owner") != user for kind in TAGGABLE):
                return DENIED.format("RunInstances"), 254
            token = option(words, "--client-token")[0]
            known = [i for i, row in instances.items() if row["token"] == token]
            instance_id = known[0] if known else f"i-{len(instances) + 1:017x}"
            address = os.environ.get("STAND_IN_AWS_ADDRESS", "127.0.0.1")
            launched = os.environ.get("STAND_IN_AWS_LAUNCH_STATE", "running")
            box = {"state": launched, "tags": specs["instance"], "volume_tags": specs["volume"], "token": token}
            instances.setdefault(
                instance_id, cast("Box", box | {"address": address, "groups": option(words, "--security-group-ids")})
            )
            return {"Instances": [{"InstanceId": instance_id}]}, 0
        case ["ec2", "describe-instances"]:
            return described_instances(words, instances)
        case ["ec2", "terminate-instances"]:
            (instance_id,) = option(words, "--instance-ids")
            row = instances[instance_id]
            if row["tags"].get("Owner") != user:
                return DENIED.format("TerminateInstances"), 254
            row["state"] = "shutting-down"
            return {"TerminatingInstances": [{"InstanceId": instance_id}]}, 0
        case ["scheduler", "create-schedule"]:
            schedules[option(words, "--name")[0]] = {
                "expression": option(words, "--schedule-expression")[0],
                "target": json.loads(option(words, "--target")[0]),
                "after": option(words, "--action-after-completion")[0],
            }
            return {"ScheduleArn": "arn"}, 0
        case ["scheduler", "list-schedules"]:
            prefix = option(words, "--name-prefix")[0]
            return {"Schedules": [{"Name": name} for name in schedules if name.startswith(prefix)]}, 0
        case ["scheduler", "delete-schedule"]:
            schedules.pop(option(words, "--name")[0])
            return None, 0
    if words[:2] in (*READS, ["ec2", "describe-images"]):
        return offers(words, state)
    return network(words, state, user)


def offers(words: list[str], state: State) -> tuple[object, int]:
    """The reply to a price or image call: the Price List's products whose attributes match every TERM_MATCH filter,
    and the images of the `--owners` whose fields match every filter, a name filter's `*` matching any text."""
    match words[:2]:
        case ["pricing", "get-products"]:
            terms = [f.removeprefix("Type=TERM_MATCH,Field=").split(",Value=", 1) for f in option(words, "--filters")]
            if option(words, "--service-code") != ["AmazonEC2"] or any(len(term) != 2 for term in terms):
                return "An error occurred (InvalidParameterException): the service code or a filter", 254
            matched = [
                (usd, unit)
                for attributes, usd, unit in products(state)
                if all(attributes.get(field) == value for field, value in terms)
            ]
            rows = [{"unit": unit, "pricePerUnit": {"USD": usd}} for usd, unit in matched]
            return {
                "PriceList": [
                    json.dumps({"terms": {"OnDemand": {"T": {"priceDimensions": {"R": rate}}}}}) for rate in rows
                ]
            }, 0
        case ["ec2", "describe-spot-price-history"]:
            return {"SpotPriceHistory": state.get("spot", {}).get(option(words, "--region")[0], [])}, 0
        case ["ec2", "describe-images"]:
            filters = [f.removeprefix("Name=").split(",Values=", 1) for f in option(words, "--filters")]
            if any(len(pair) != 2 or pair[0] not in IMAGE_FIELDS for pair in filters):
                return f"An error occurred (InvalidParameterValue): an image filter in {filters}", 254
            owners = option(words, "--owners")
            shown = [
                image
                for image in state.get("images", [])
                if (not owners or image.get("OwnerAlias") in owners)
                and all(
                    any(fnmatch.fnmatchcase(image.get(IMAGE_FIELDS[name], ""), value) for value in values.split(","))
                    for name, values in filters
                )
            ]
            return {"Images": shown}, 0
    return f"unknown call {words[:2]}", 252


def products(state: State) -> list[tuple[dict[str, str], str, str]]:
    """The Price List's products, each its attributes, its on-demand USD and its unit: for every `instance:<region>`
    price the stand-in account holds, the g7e.2xlarge under Linux, shared tenancy, no software and used capacity at
    that price, and for every `gp3:<region>` price the gp3 volume, each beside the same product under another term
    and in another region at another price, as the Price List lists them, so a filter left out reads two products."""
    rows: list[tuple[dict[str, str], str, str]] = []
    for key, usd in state.get("prices", {}).items():
        kind, region = key.split(":")
        base, others, unit = (INSTANCE, INSTANCE_TERMS, "Hrs") if kind == "instance" else (DISK, DISK_TERMS, "GB-Mo")
        attributes = base | {"regionCode": region}
        rows.append((attributes, usd, unit))
        for n, change in enumerate((*others, {"regionCode": "ap-south-1"}), start=1):
            rows.append((attributes | change, f"{float(usd) + n:.5f}", unit))
    return rows


def network(words: list[str], state: State, user: str) -> tuple[object, int]:  # noqa: PLR0911  # why: one answer per call, as the match reads
    """The reply to a security group call and its exit status."""
    groups = state.setdefault("groups", {})
    match words[:2]:
        case ["ec2", "create-security-group"]:
            specs = tag_specs(words)
            if specs is None:
                return "Error parsing parameter '--tag-specifications': Expected: '=', received: '\"'", 252
            if specs.get("security-group", {}).get("Owner") != user:
                return DENIED.format("CreateSecurityGroup"), 254
            texts = (*option(words, "--group-name"), *option(words, "--description"))
            if len(texts) != 2 or not all(GROUP_TEXT.fullmatch(text) for text in texts):
                return f"An error occurred (InvalidParameterValue): invalid group name or description {texts}", 254
            group = f"sg-{len(groups) + 1:017x}"
            groups[group] = {"name": option(words, "--group-name")[0], "tags": specs["security-group"], "rules": []}
            return {"GroupId": group}, 0
        case ["ec2", "describe-security-groups"]:
            return {"SecurityGroups": described(words, groups)}, 0
        case ["ec2", "authorize-security-group-ingress" | "revoke-security-group-ingress" as verb]:
            group = groups[option(words, "--group-id")[0]]
            if group["tags"].get("Owner") != user:
                return DENIED.format(verb), 254
            values = option(words, "--ip-permissions")
            if len(values) != 1 or not values[0].startswith("["):
                return "Error parsing parameter '--ip-permissions': Expected: '=', received: '\"'", 252
            rules = [
                [p["IpProtocol"], p["FromPort"], p["ToPort"], r["CidrIp"]]
                for p in json.loads(values[0])
                for r in p["IpRanges"]
            ]
            group["rules"] = [r for r in group["rules"] if r not in rules] + (
                rules if verb.startswith("authorize") else []
            )
            return {"Return": True}, 0
        case ["ec2", "delete-security-group"]:
            (group,) = option(words, "--group-id")
            if groups[group]["tags"].get("Owner") != user:
                return DENIED.format("DeleteSecurityGroup"), 254
            if any(
                group in row.get("groups", []) and row["state"] != "terminated" for row in state["instances"].values()
            ):
                return f"An error occurred (DependencyViolation): resource {group} has a dependent object", 254
            groups.pop(group)
            return {"Return": True, "GroupId": group}, 0
    return f"unknown call {words[:2]}", 252


def fenced(state: State) -> None:
    """Write each box whose record names a fake box's home the ssh sources its groups admit, into `firewall` there."""
    groups = state.get("groups", {})
    for box in state["instances"].values():
        if "home" in box:
            rules = [rule for group in box.get("groups", []) if group in groups for rule in groups[group]["rules"]]
            ssh = sorted({str(rule[3]) for rule in rules if rule[:3] == ["tcp", 22, 22]})
            Path(box["home"], "firewall").write_text("".join(f"{cidr}\n" for cidr in ssh))


def described(words: list[str], groups: dict[str, Group]) -> list[dict[str, object]]:
    """describe-security-groups' rows for `--group-ids`, or for the group name and owner `--filters` name."""
    filters = dict(f.removeprefix("Name=").split(",Values=", 1) for f in option(words, "--filters"))
    wanted = option(words, "--group-ids")
    return [
        {
            "GroupId": group,
            "GroupName": row["name"],
            "Tags": [{"Key": k, "Value": v} for k, v in row["tags"].items()],
            "IpPermissions": [
                {"IpProtocol": p, "FromPort": a, "ToPort": b, "IpRanges": [{"CidrIp": c}]}
                for p, a, b, c in row["rules"]
            ],
        }
        for group, row in groups.items()
        if (not wanted or group in wanted)
        and filters.get("group-name", row["name"]) == row["name"]
        and filters.get("tag:Owner", row["tags"].get("Owner")) == row["tags"].get("Owner")
    ]


def described_instances(words: list[str], instances: dict[str, Box]) -> tuple[object, int]:
    """describe-instances' reply and its exit status: InvalidInstanceID.NotFound and exit 254 when `--instance-ids`
    names an id the account doesn't hold, as EC2 answers it, and the rows `listed` gives otherwise."""
    if unknown := sorted(set(option(words, "--instance-ids")) - set(instances)):
        return NOT_FOUND.format(", ".join(unknown)), 254
    return {"Reservations": [{"Instances": listed(words, instances)}]}, 0


def listed(words: list[str], instances: dict[str, Box]) -> list[dict[str, object]]:
    """describe-instances' rows for `--instance-ids` or `--filters`, a box shutting down read as terminated after."""
    wanted = option(words, "--instance-ids")
    filters = [f.removeprefix("Name=").split(",Values=", 1) for f in option(words, "--filters")]
    rows: list[dict[str, object]] = []
    for instance_id, row in instances.items():
        tags = row["tags"]
        values = {
            name: (row["state"] if name == "instance-state-name" else tags.get(name.removeprefix("tag:")))
            for name, _ in filters
        }
        if (wanted and instance_id not in wanted) or any(
            values[name] not in allowed.split(",") for name, allowed in filters
        ):
            continue
        shown: dict[str, object] = {
            "InstanceId": instance_id,
            "State": {"Name": row["state"]},
            "Tags": [{"Key": k, "Value": v} for k, v in tags.items()],
        }
        if "address" in row and row["state"] == "running":
            shown["PublicIpAddress"] = row["address"]
        rows.append(shown)
        if row["state"] == "shutting-down":
            row["state"] = "terminated"
    return rows


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
