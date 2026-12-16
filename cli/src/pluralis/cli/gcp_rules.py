"""A ring placement run's firewall rules on the operator's network for the boxes (`Gcp.network`), the only way in to
its GCP boxes: two ingress rules on the run's network tag, `<label>-op` for ssh, over which the operator's machine
starts and stops every stage with that box's own key, and the ring's TCP and UDP ports, which the host check's echoes
probe, from the operator, and `<label>-ring` for the probe's TCP ports, which the gate's hops connect to, with the
ring's TCP port above them, which a TLS ring's links take, the ring's QUIC UDP port and ICMP, which the survey's echoes
and path MTU sweep send, from every member, each source a /32, so no member reaches another's sshd. A box's sshd takes
root's keys alone and no password (`gcp.startup_script`). A firewall rule carries no labels, so each rule's description
holds the owner's mark and every update or delete reads the rule's name, network and description back first. A rule
with no source range admits every address, so the members' rule exists only while the run holds a member: `admit`
deletes it rather than leave it empty. An update replaces a rule's sources and its ports in one call, so a gone address
is shut in the call that opens a new one, and a rule made before its ports changed takes the new ones. The operator's
source is always the address its caller measured just before, never the one its rule holds, which shows only where the
operator's machine was. Any other enabled ingress rule on the network with no target, or whose target is the run's tag,
reaches the run's boxes too, so the seed and the host check refuse while one exists (`strangers`).
"""

import ipaddress
from collections.abc import Collection, Mapping
from dataclasses import replace
from functools import partial
from typing import Final, cast

from pluralis.cli.aws import RING_TCP_PORT, SSH_PORT, TCP_PORTS, UDP_PORT
from pluralis.cli.deadline import Wait
from pluralis.cli.gcp import Gcp, GcpError
from pluralis.cli.public_address import Admission

OPERATOR: Final = "op"
MEMBERS: Final = "ring"
# why: each rule's ports as gcloud's `--rules` takes them; a GCP rule admits ICMP of every type or none
PORTS: Final = {
    OPERATOR: f"tcp:{SSH_PORT},tcp:{RING_TCP_PORT},udp:{UDP_PORT}",
    MEMBERS: f"tcp:{TCP_PORTS[0]}-{TCP_PORTS[-1]},udp:{UDP_PORT},icmp",
}


def mark(owner: str, run: str) -> str:
    """The description each of the run's rules carries, its owner's mark, since a rule takes no labels."""
    return f"createdby={owner} run={run}: ring placement's member ports and operator ssh"


def _sources(addresses: Collection[str]) -> str:
    """The addresses as gcloud's `--source-ranges`, each refused unless it is one IPv4 address (`ipaddress`), so no
    rule opens a range."""
    return ",".join(f"{ipaddress.IPv4Address(address)}/32" for address in sorted(addresses))


def held(gcp: Gcp, label: str) -> dict[str, dict[str, object]]:
    """The run's rules on the network whose names start with `label`, by name, as GCP lists them, read-only."""
    reply = gcp.call("compute", "firewall-rules", "list", f"--filter=name~^{label}-")
    rows = cast("list[dict[str, object]]", reply) if isinstance(reply, list) else []
    return {str(row["name"]): row for row in rows if _on_network(row, gcp)}


def _on_network(row: Mapping[str, object], gcp: Gcp) -> bool:
    """Whether a listed rule sits on the operator's network for the boxes, the last part of its `network` URL."""
    return str(row.get("network", "")).endswith(f"/networks/{gcp.network}")


def _ours(row: Mapping[str, object], owner: str, run: str) -> bool:
    """Whether a listed rule reads back as the run's: its description the run's mark."""
    return row.get("description") == mark(owner, run)


def _put(
    gcp: Gcp, rows: Mapping[str, dict[str, object]], name: str, rule: str, *, sources: str, description: str, tag: str
) -> str | None:
    """Make rule `name` admit `sources` to the run's tag on `rule`'s ports: an update when it is listed as the run's,
    a create when it isn't listed; None when done, else why a listed rule of that name was left alone."""
    if name not in rows:
        gcp.call(
            "compute",
            "firewall-rules",
            "create",
            name,
            f"--network={gcp.network}",
            "--direction=INGRESS",
            "--action=ALLOW",
            f"--rules={PORTS[rule]}",
            f"--source-ranges={sources}",
            f"--target-tags={tag}",
            f"--description={description}",
        )
        return None
    if rows[name].get("description") != description:
        return f"rule {name} reads as another's ({rows[name].get('description')!r}), so it was left alone"
    gcp.call("compute", "firewall-rules", "update", name, f"--source-ranges={sources}", f"--rules={PORTS[rule]}")
    return None


def admit(gcp: Gcp, *, label: str, owner: str, run: str, members: Collection[str] | None, operator: str) -> list[str]:
    """Make the run's rules admit exactly `members`, or, when None, the members its members' rule admits now, and the
    operator at `operator`, the address its caller measured, so a step run from another network takes the operator's
    place and a gone member is shut; the members' rule is deleted when the run holds none. What is left and why, a rule
    that reads as another's, one entry a rule; empty when every rule is the run's."""
    rows, description, left = held(gcp, label), mark(owner, run), list[str]()
    op, ring = f"{label}-{OPERATOR}", f"{label}-{MEMBERS}"
    rules = [(op, OPERATOR, [operator])] + ([] if members is None else [(ring, MEMBERS, members)])
    for name, rule, sources in rules:
        if sources:
            why = _put(gcp, rows, name, rule, sources=_sources(sources), description=description, tag=label)
            left += [why] if why else []
        elif name in rows and _ours(rows[name], owner, run):
            gcp.call("compute", "firewall-rules", "delete", name)
    return left


def admit_rental(gcp: Gcp, operator: str, wait: Wait | None = None, *, label: str, owner: str) -> None:
    """`admit` for a `box` rental, whose run is its label and whose one rule, `<label>-op`, admits the operator at
    `operator` alone, each gcloud call within `wait` when one is given (`Gcp.wait`); GcpError when the rule reads
    as another's, since nothing reaches the rental's box then."""
    if left := admit(replace(gcp, wait=wait), label=label, owner=owner, run=label, members=(), operator=operator):
        raise GcpError(("compute", "firewall-rules"), "; ".join(left))


def readmitting(gcp: Gcp, admitted: str, *, label: str, owner: str, trace_url: str) -> Admission:
    """The `Admission` of a `box` rental's rule, which admits this machine at `admitted` now: after a call to the
    rental's box fails, this machine's address measured again at `trace_url` and, when it moved, admitted in its place
    (`admit_rental`)."""
    return Admission(trace_url, partial(admit_rental, gcp, label=label, owner=owner), admitted=admitted)


def strangers(gcp: Gcp, *, label: str, owner: str, run: str) -> list[str]:
    """The names of the rules on the network that reach the run's boxes and aren't the run's: every enabled ingress
    rule with no target, which GCP applies to every VM on the network, or whose target tags name the run's tag `label`,
    except the run's own two with its mark. Read-only. The run's boxes carry no service account, so a rule that targets
    service accounts reaches none of them."""
    reply = gcp.call("compute", "firewall-rules", "list", f"--filter=network~/networks/{gcp.network}$")
    rows = cast("list[dict[str, object]]", reply) if isinstance(reply, list) else []
    own = {f"{label}-{OPERATOR}", f"{label}-{MEMBERS}"}
    return sorted(
        str(row.get("name"))
        for row in rows
        if _on_network(row, gcp)
        and row.get("direction") == "INGRESS"
        and not row.get("disabled")
        and not row.get("targetServiceAccounts")
        and (not row.get("targetTags") or label in cast("list[str]", row["targetTags"]))
        and not (row.get("name") in own and _ours(row, owner, run))
    )


def drop(gcp: Gcp, *, label: str, owner: str, run: str) -> None:
    """Delete each of the run's rules whose name, network and description read back as the run's."""
    for name, row in held(gcp, label).items():
        if name in {f"{label}-{OPERATOR}", f"{label}-{MEMBERS}"} and _ours(row, owner, run):
            gcp.call("compute", "firewall-rules", "delete", name)
