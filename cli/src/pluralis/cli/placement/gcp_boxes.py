"""The GCP boxes a ring placement's seed rents beside vast's and AWS's: spot g4-standard-48 boxes in the zones `--cloud
gcp:<zone>=<n>` names, each under the next candidate's label with a key of its own, which GCP deletes at the run's
deletion instant (`cloud.limit_utc`) and at once on a preemption. Before anything is rented the seed reads, read-only,
the configuration's account, whose name must be the labels' owner, that the operator's network for the boxes
(`Gcp.network`) exists and holds no rule that would reach every box on it, and each zone's machine and spot price, so a
lapsed login or a refusal costs nothing. The run's rules on that network admit the operator before its first box and
every member once all run (`pluralis.cli.gcp_rules`), and the host check keeps out a box any other rule reaches.

`GcpProvider` is GCP behind the provider port (`pluralis.cli.provider`): one run's boxes in every zone, listed by
the `createdby` and `run` labels, each named `gcp:<zone>:<numeric id>`, its owner read by that id, deleted with its
name, labels and numeric id read back, and the run's rules, dropped once its boxes are gone. A box GCP preempts is
deleted with its disk, so the port lists it gone, and placement's spare and a replacement rental stand in for it.
"""

import argparse
import shutil
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from typing import Final

from pluralis.cli import gcp_prices, gcp_rules
from pluralis.cli.deadline import Wait
from pluralis.cli.gcp import (
    GCP,
    Gcp,
    GcpError,
    Launch,
    account_owner,
    box_id,
    by_id,
    create,
    destroy,
    guard_refusal,
    label_disk,
    listed_from_gcp,
    mark_refusal,
    owned,
    zone_of,
)
from pluralis.cli.placement.seed_records import Candidate, Seed
from pluralis.cli.provider import BoxId, Listed, each_at_once, provider_of
from pluralis.cli.public_address import operator_address
from pluralis.cli.rental import PreconditionError, rental_label

# why: the startup script's file in each box's folder, kept beside its key as the record of what the box ran
STARTUP_FILE: Final = "startup-script.sh"


class GcpProvider:
    """GCP behind the provider port (`provider.Provider`) for one run: its boxes in every zone, listed by the run's
    owner and run labels, and its rules on the network for the boxes, each named after `label`, the run's whole label,
    which is also the network tag its boxes carry, and each change of them admitting this machine's address as the
    trace at `trace_url`, the seed's, names it then."""

    def __init__(self, gcp: Gcp, *, owner: str, run: str, label: str, trace_url: str) -> None:
        self.gcp = gcp
        self.owner = owner
        self.run = run
        self.label = label
        self.trace_url = trace_url

    def listing(self) -> dict[BoxId, Listed]:
        """Every VM of the run in every zone, whatever its status, since a stopped VM's disk still bills, by its port
        id (`listed_from_gcp`)."""
        rows = owned(self.gcp, self.owner, run=self.run)
        return {box_id(zone_of(row), n): listed_from_gcp(row) for n, row in rows.items()}

    def rent(self, box: Launch) -> tuple[BoxId | None, str]:
        """Create `box` and label its disk: its port id and no note; when the create failed, the id the run's listing
        in its zone shows under the box's name, None when it shows none, and the failure; when only the label failed,
        the id the create gave and the failure, so a box whose disk carries no labels is still recorded, and the host
        check keeps it out and destroys it."""
        try:  # boundary: a create whose answer is lost may still have made the box, so the run's listing settles it
            numeric = create(self.gcp, box)
        except GcpError as error:
            rows = owned(self.gcp, self.owner, run=self.run, zone=box.zone)
            found = sorted(n for n, row in rows.items() if row.get("name") == box.name)
            return (box_id(box.zone, found[0]) if found else None), str(error)
        try:  # boundary: a disk label GCP refuses leaves a box the host check destroys, so its id is kept
            label_disk(self.gcp, box)
        except GcpError as error:
            return box_id(box.zone, numeric), str(error)
        return box_id(box.zone, numeric), ""

    def owner_refusal(self, box_id: BoxId, label: str) -> str | None:
        """Why the VM `box_id` names is not this run's, read from GCP now by its numeric id in its zone: no VM there
        under it, or its name, owner or run label another's or missing (`mark_refusal`, the marks `destroy` reads
        back); None when all three are this run's. Another provider's box is not this run's to reach."""
        if not isinstance(box_id, str) or provider_of(box_id) != GCP:
            return f"{box_id} is no GCP box"
        _, zone, numeric = box_id.split(":")
        row = by_id(self.gcp, zone, numeric)
        if row is None:
            return f"GCP lists no VM {numeric} in {zone}"
        refused = mark_refusal(row, owner=self.owner, run=self.run, name=label)
        return None if refused is None else f"{box_id}: {refused}"

    def destroy(self, boxes: Mapping[BoxId, str], *, pause_s: float) -> dict[BoxId, str | None]:
        """Each VM `boxes` names destroyed at once (`each_at_once`), its name and labels read back first
        (`_destroyed`)."""
        return each_at_once(boxes, partial(self._destroyed, pause_s=pause_s))

    def _destroyed(self, box_id: BoxId, label: str, *, pause_s: float) -> str | None:
        """`gcp.destroy` of the VM `box_id` names after its name and labels read back as the run's; another
        provider's box is left alone."""
        if not isinstance(box_id, str) or provider_of(box_id) != GCP:
            return f"left alone: {box_id} is no GCP box; destroy it through its own provider"
        _, zone, numeric = box_id.split(":")
        return destroy(self.gcp, zone, numeric, label, owner=self.owner, run=self.run, pause_s=pause_s)

    def drop_rules(self, members: Collection[str]) -> str | None:
        """Make the run's rules admit only `members` beside this machine's address as the trace names it now
        (`gcp_rules.admit`), or delete them once the listing shows none of the run's boxes (`gcp_rules.drop`); what is
        left and why, a failed call or a trace that named no address, or None when nothing is."""
        try:  # boundary: the provider and the trace while a rule changes; a failure leaves the rules as they were
            if owned(self.gcp, self.owner, run=self.run):
                operator = operator_address(self.trace_url)
                left = gcp_rules.admit(
                    self.gcp, label=self.label, owner=self.owner, run=self.run, members=members, operator=operator
                )
                return "; ".join(left) or None
            gcp_rules.drop(self.gcp, label=self.label, owner=self.owner, run=self.run)
        except (GcpError, PreconditionError) as error:
            return f"the run's rules were left as they were: {error}"
        return None


@dataclass(frozen=True, slots=True, kw_only=True)
class GcpPart:
    """The seed's GCP boxes before any is rented: gcloud, the run's provider, the boxes each zone gets and each
    zone's offer."""

    cli: str
    provider: GcpProvider
    counts: Mapping[str, int]
    offers: Mapping[str, gcp_prices.GcpOffer]


def gcloud(name: str) -> str:
    """The absolute path of gcloud `name`, an executable file or a command on PATH, refused otherwise."""
    if (found := shutil.which(name)) is None:
        message = f"gcloud {name!r} is neither an executable file nor a command on PATH; pass --gcloud PATH"
        raise PreconditionError(message)
    return str(Path(found).absolute())


def plan(args: argparse.Namespace, zones: Mapping[str, int], *, run: str, label: str, gcp: Gcp) -> GcpPart:
    """The seed's GCP boxes, `zones` with each one's count, every input read before any rent: refused when a GCP read
    fails, since nothing exists yet to release, when the account's name is not the labels' owner, when the network
    for the boxes doesn't exist, since a box on any other network would take that network's rules, or when that
    network holds a rule that isn't the run's and reaches every box on it (`gcp_rules.strangers`)."""
    try:  # boundary: GCP's reads before any rent; a failed one is a refusal, since nothing exists to release
        owner = account_owner(gcp)
        networks = gcp.call("compute", "networks", "list", f"--filter=name={gcp.network}")
        open_to_all = gcp_rules.strangers(gcp, label=label, owner=args.owner, run=run) if networks else []
        skus = gcp_prices.catalog(gcp, url=args.catalog_url)
        offers = {zone: gcp_prices.offer(gcp, zone, skus) for zone in zones}
    except GcpError as error:
        message = f"{error}; nothing was rented, so run the seed again"
        raise PreconditionError(message) from error
    if owner != args.owner:
        message = f"the gcloud configuration {gcp.configuration} is {owner}'s, not {args.owner}'s; "
        message += f"pass --owner {owner}"
        raise PreconditionError(message)
    if not networks:
        create_it = f"gcloud compute networks create {gcp.network} --subnet-mode=auto "
        create_it += f"--configuration={gcp.configuration}"
        message = f"the network {gcp.network} doesn't exist in {gcp.project}; create it once with {create_it}"
        raise PreconditionError(message)
    if open_to_all:
        message = f"the network {gcp.network} holds rules that reach every box on it ({', '.join(open_to_all)}); "
        message += "give them target tags or delete them, then run the seed again"
        raise PreconditionError(message)
    provider = GcpProvider(gcp, owner=args.owner, run=run, label=label, trace_url=args.trace_url)
    return GcpPart(cli=gcp.cli, provider=provider, counts=dict(zones), offers=offers)


def launch(
    part: GcpPart, zone: str, *, label: str, folder: Path, public_key: str, disk_gb: int, limit_utc: int
) -> Launch:
    """The box to create in `zone` under `label`, deleted by GCP at `limit_utc`, its startup script in `folder`."""
    provider = part.provider
    return Launch(
        name=label,
        zone=zone,
        run=provider.run,
        owner=provider.owner,
        termination_utc=limit_utc,
        tag=provider.label,
        public_key=public_key,
        startup_file=folder / STARTUP_FILE,
        disk_gb=disk_gb,
    )


def guard_reader(seed: Seed, gcp: Gcp) -> Callable[[Candidate], str | None]:
    """What the host check asks of a GCP candidate's guard: None when GCP shows it spot, deleted at the seed's cap's
    limit, its name and labels the run's on the VM and its disk (`gcp.guard_refusal`), and no rule on its network but
    the run's own reaches it (`gcp_rules.strangers`); otherwise why it is kept out and destroyed at once, a GCP call
    that fails among them."""
    label = rental_label(seed.owner, seed.purpose, seed.run)

    def read(candidate: Candidate) -> str | None:
        if not isinstance(candidate.instance_id, str) or seed.limit_utc is None:
            return "its deadline guard is not armed: the seed records no GCP box or no deletion instant for it"
        _, zone, numeric = candidate.instance_id.split(":")
        reaching: list[str] = []
        try:  # boundary: GCP while a guard is read; a failed read keeps the box out, so its release follows
            why = guard_refusal(
                gcp,
                zone,
                numeric,
                owner=seed.owner,
                run=seed.run,
                name=candidate.label,
                termination_utc=seed.limit_utc,
            )
            reaching = gcp_rules.strangers(gcp, label=label, owner=seed.owner, run=seed.run) if why is None else []
        except GcpError as error:
            why = f"its guard's read failed ({error})"
        if why is not None:
            return f"its deadline guard is not armed: {why}"
        return f"rules on {gcp.network} that aren't the run's reach it ({', '.join(reaching)})" if reaching else None

    return read


def admit(provider: GcpProvider, members: Collection[str] | None, operator: str, *, wait: Wait | None = None) -> None:
    """Make the run's rules admit `members`, or, when None, the members they admit now, and the operator at
    `operator`, and nothing else, each gcloud call within `wait` when one is given (`Gcp.wait`); a rule that reads
    as another's is a failure, since a run whose rules it can't write can't reach its boxes."""
    gcp = replace(provider.gcp, wait=wait)
    left = gcp_rules.admit(
        gcp, label=provider.label, owner=provider.owner, run=provider.run, members=members, operator=operator
    )
    if left:
        raise GcpError(("compute", "firewall-rules"), "; ".join(left))
