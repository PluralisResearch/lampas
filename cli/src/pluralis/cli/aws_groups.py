"""A ring placement run's security group in one AWS region, the only way in to its boxes there: made before the run's
first box in the region, tagged with the owner's name from its create, since an account that enforces the ownership
rule changes only what carries it, and its inbound rules written from the run's addresses (`allow`), each a /32: the
probe's TCP ports, which the gate's hops connect to, with the ring's TCP port above them in one range, which a TLS
ring's links take, the ring's QUIC UDP port and ICMP echo, which the survey's echoes and path MTU sweep send, from
every member of the run, and ssh, over which the operator's machine starts and stops every stage with that box's own
key, and the ring's TCP and UDP ports, which the host check's echoes probe, from the operator alone, so no member
reaches another's sshd. Every box's sshd takes keys alone (`aws.user_data`). Such an account refuses a tag on a rule,
so the rules carry none. The operator's address is always the one its caller measured just before, never one read from
the rules, since a rule can't tell the operator from a member at the same address, nor show where the operator's
machine is now. Each release shuts the addresses of the boxes it destroyed (`shut`), and the group is dropped (`drop`)
once its boxes are gone, its name and owner read back first. A rule change or a drop counts as done only when EC2's
reply says so (`done`), and a listing only when the reply holds its SecurityGroups list (`result_list`), since the CLI
prints nothing for an HTTP 200 whose body isn't the reply.
"""

import ipaddress
import json
from collections.abc import Collection, Iterable, Sequence
from typing import Final, cast

from pluralis.cli.aws import (
    OWNER_TAG,
    RING_TCP_PORT,
    SSH_PORT,
    TCP_PORTS,
    UDP_PORT,
    Aws,
    AwsError,
    result_list,
    tag_refusal,
)

# why: the inbound rules a security group holds by the account's default quota (read); each address a rule
# names counts once, so the run's rules are three a member and three for the operator, and a group holds 19 members
RULES_LIMIT: Final = 60
# why: ICMP's echo request, type 8, every code (-1), as an inbound rule names it; its reply goes back on the request's
# state, so no rule admits replies
ECHO_REQUEST: Final = (8, -1)

# why: one inbound rule: its protocol, its first and last port, and the /32 it admits
type Rule = tuple[str, int, int, str]


def rules_needed(members: int) -> int:
    """The inbound rules a run of `members` boxes needs: each one's TCP and UDP ports and ICMP echo, the operator's
    ssh, ring TCP port and UDP."""
    return 3 * members + 3


def wanted(members: Iterable[str], operator: str) -> frozenset[Rule]:
    """The run's rules for these members' public IPv4 addresses and the operator's, each address refused unless it is
    one (`ipaddress`), so no rule opens a range."""
    every = [str(ipaddress.IPv4Address(address)) for address in members]
    me = str(ipaddress.IPv4Address(operator))
    member_rules = {("tcp", TCP_PORTS[0], TCP_PORTS[-1], f"{a}/32") for a in every}
    echo_rules = {("icmp", *ECHO_REQUEST, f"{a}/32") for a in every}
    udp_rules = {("udp", UDP_PORT, UDP_PORT, f"{a}/32") for a in (*every, me)}
    operator_rules = {("tcp", SSH_PORT, SSH_PORT, f"{me}/32"), ("tcp", RING_TCP_PORT, RING_TCP_PORT, f"{me}/32")}
    return frozenset({*member_rules, *echo_rules, *operator_rules, *udp_rules})


def ring(rules: Collection[Rule]) -> list[str]:
    """The members' addresses a group's rules admit: those with a rule for the probe's TCP ports, which `wanted` gives
    every member and never the operator alone."""
    probed = {cidr for protocol, first, _, cidr in rules if (protocol, first) == ("tcp", TCP_PORTS[0])}
    return sorted(cidr.removesuffix("/32") for cidr in probed)


def groups(aws: Aws, *, name: str, owner: str) -> list[dict[str, object]]:
    """The security groups in this region named `name` and tagged with `owner`, with their ids and tags, read-only."""
    filters = [f"Name=group-name,Values={name}", f"Name=tag:{OWNER_TAG},Values={owner}"]
    reply = aws.call("ec2", "describe-security-groups", "--filters", *filters)
    rows = cast("list[dict[str, object]]", result_list(("ec2", "describe-security-groups"), reply, "SecurityGroups"))
    return [
        {**row, "tags": {pair["Key"]: pair["Value"] for pair in cast("list[dict[str, str]]", row.get("Tags") or [])}}
        for row in rows
    ]


def run_group(aws: Aws, *, name: str, owner: str, run: str) -> str:
    """The id of the run's group in this region, named `name` (the run's whole label) and tagged Owner, CreatedBy, Name
    and Run at its create in the region's default network, its description in the characters EC2 takes there (letters,
    digits, spaces and `._-:/()#,@[]+=&;{}!$*`, so no apostrophe); one a lost answer made is found by its name and
    owner."""
    if found := groups(aws, name=name, owner=owner):
        return str(found[0]["GroupId"])
    tags = [{"Key": OWNER_TAG, "Value": owner}, {"Key": "CreatedBy", "Value": owner}]
    tags += [{"Key": "Name", "Value": name}, {"Key": "Run", "Value": run}]
    reply = aws.call(
        "ec2",
        "create-security-group",
        "--group-name",
        name,
        "--description",
        f"ring placement run {run}: member ports and operator ssh",
        "--tag-specifications",
        json.dumps([{"ResourceType": "security-group", "Tags": tags}], separators=(",", ":")),
    )
    group = cast("dict[str, object]", reply).get("GroupId") if isinstance(reply, dict) else None
    if not isinstance(group, str):
        raise AwsError(("ec2", "create-security-group"), f"no group id in {json.dumps(reply)[:200]}")
    return group


def held(aws: Aws, group: str) -> frozenset[Rule]:
    """The group's inbound rules as AWS reads them back, one per address range of each permission; a permission of
    every protocol, which names no port, reads with ports -1, so `allow` revokes it. A reply that doesn't name the one
    group raises AwsError, so no reply reads as a group holding no rules, after which `allow` would revoke nothing."""
    reply = aws.call("ec2", "describe-security-groups", "--group-ids", group)
    rows = cast("list[dict[str, object]]", result_list(("ec2", "describe-security-groups"), reply, "SecurityGroups"))
    if [row.get("GroupId") for row in rows] != [group]:
        raise AwsError(
            ("ec2", "describe-security-groups"), f"a reply that names {len(rows)} groups, not {group} alone"
        )
    permissions = cast("list[dict[str, object]]", rows[0].get("IpPermissions") or [])
    return frozenset(
        (
            str(p["IpProtocol"]),
            int(cast("int", p.get("FromPort", -1))),
            int(cast("int", p.get("ToPort", -1))),
            r["CidrIp"],
        )
        for p in permissions
        for r in cast("list[dict[str, str]]", p.get("IpRanges") or [])
    )


def done(aws: Aws, *args: str) -> None:
    """One EC2 action whose reply says it was done, `"Return": true`, as EC2 answers an authorize, a revoke and a
    group's delete. Any other reply, such as the nothing the CLI prints for an HTTP 200 whose body isn't the action's
    reply, raises AwsError, so a rule never reads as shut or open, nor a group as dropped, unless EC2 said so."""
    reply = aws.call(*args)
    if not isinstance(reply, dict) or cast("dict[str, object]", reply).get("Return") is not True:
        raise AwsError(args, f"a reply that doesn't say it was done: {json.dumps(reply)[:200]}")


def _permissions(rules: Iterable[Rule]) -> str:
    """Rules as the one JSON list of `--ip-permissions` the CLI reads, a permission per protocol and port range."""
    ranges: dict[tuple[str, int, int], list[dict[str, str]]] = {}
    for protocol, first, last, cidr in sorted(rules):
        ranges.setdefault((protocol, first, last), []).append({"CidrIp": cidr})
    return json.dumps(
        [{"IpProtocol": p, "FromPort": a, "ToPort": b, "IpRanges": r} for (p, a, b), r in ranges.items()],
        separators=(",", ":"),
    )


def allow(aws: Aws, group: str, *, members: Sequence[str] | None, operator: str) -> None:
    """Make the group's inbound rules exactly the run's (`wanted`) for `members`, or, when None, for the members it
    admits now (`ring`), and for the operator at `operator`: revoke every rule it holds that they don't name first, so
    a gone address is shut before a new one is opened, then authorize the missing ones. Refused, before any change,
    past RULES_LIMIT."""
    have = held(aws, group)
    rules = wanted(ring(have) if members is None else members, operator)
    if len(rules) > RULES_LIMIT:
        raise AwsError(("ec2", "authorize-security-group-ingress"), f"{len(rules)} rules, over the {RULES_LIMIT}")
    if stale := have - rules:
        done(aws, "ec2", "revoke-security-group-ingress", "--group-id", group, "--ip-permissions", _permissions(stale))
    if missing := rules - have:
        done(
            aws,
            "ec2",
            "authorize-security-group-ingress",
            "--group-id",
            group,
            "--ip-permissions",
            _permissions(missing),
        )


def shut(aws: Aws, *, name: str, owner: str, members: Collection[str] | None, operator: str) -> None:
    """Make each group `groups` finds, its Owner and Name tags read back as `owner` and `name`, admit only `members`,
    or, when None, the members it admits now, beside the operator at `operator`, the address its caller measured
    (`allow`), so an address the run no longer holds is shut and the one the operator's machine left with it."""
    for row in groups(aws, name=name, owner=owner):
        if tag_refusal(row, owner=owner, name=name) is None and isinstance(group := row.get("GroupId"), str):
            allow(aws, group, members=None if members is None else sorted(members), operator=operator)


def drop(aws: Aws, *, name: str, owner: str) -> None:
    """Delete each group `groups` finds whose Owner and Name tags read back as `owner` and `name`, by its id alone."""
    for row in groups(aws, name=name, owner=owner):
        if tag_refusal(row, owner=owner, name=name) is None and isinstance(group := row.get("GroupId"), str):
            done(aws, "ec2", "delete-security-group", "--group-id", group)
