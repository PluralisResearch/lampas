"""The cloud boxes a ring placement's seed rents beside vast's: AWS G7e boxes on demand in the regions
`--cloud aws:<region>=<n>` names and GCP G4 boxes on spot in the zones `--cloud gcp:<zone>=<n>` names, each under the
next candidate's label with a key of its own. Before anything is rented the seed reads, read-only, each cloud's
session owner, which must be the labels' owner, the operator's public address and each place's price, and on AWS each
region's newest image, on GCP the run's network (`placement.gcp_boxes`), so a lapsed login or a refusal costs nothing.
Each AWS region's boxes join the run's security group there and each GCP box the run's rules on its network, made with
the operator's ssh rule and its rules for the ring's TCP and UDP ports before the first box, and once every candidate
runs, they admit every member's address (`admit`). The operator's address in them is always measured just before they
change, at the trace the seed records (`Seed.trace_url`), and every later step that reaches a cloud box over ssh admits
it again first (`admit_operator`), so a step run from another network, or from a member's own address, still reaches
the boxes, and after a call to one of them fails it is measured and admitted again wherever it has moved
(`readmitting`). An AWS box's only guard is its own boot timer and terminate on shutdown, under the seed's
`--no-outside-guard`, until a seed arms its schedule; a GCP box's is its termination time at the run's deletion
instant (`limit_utc`), where GCP deletes it. Each cloud's account is the operator's, which the environment names
(`aws.PROFILE_VARIABLE`, `aws_prices.READ_PROFILE_VARIABLE` and `gcp`'s three), read before any call.

`AwsProvider` is AWS behind the provider port (`pluralis.cli.provider`): one run's boxes in the regions it rents
in, listed by `tag:Owner` and `tag:Run`, each named `aws:<region>:<instance id>`, its owner read by that id and
destroyed with its tags read back,
and the run's security group in each region, which `pluralis.cli.aws_groups` makes and fills, dropped once its
boxes are gone; `placement.gcp_boxes.GcpProvider` is GCP's.

AWS boxes rent on demand (`MARKET`) until a dry run of a spot launch shows an account that enforces the ownership rule
takes an untagged spot request; `aws_prices.offer` and `aws.launch` already take a spot box's `MaxPrice`. GCP rents
spot only.
"""

import argparse
import math
import shutil
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime
from functools import partial
from pathlib import Path
from typing import Final, NamedTuple, TypedDict, cast

from msgspec import structs

from pluralis.cli import aws_groups, aws_prices
from pluralis.cli.aws import (
    AWS,
    INSTANCE_TYPE,
    REGIONS,
    Aws,
    AwsError,
    Launch,
    box_id,
    by_id,
    destroy,
    identity,
    launch,
    listed_from_aws,
    newest_image,
    owned,
    tag_refusal,
)
from pluralis.cli.deadline import Deadline, Wait
from pluralis.cli.gcp import GCP, MACHINE_TYPE, ZONES, Gcp, rfc3339
from pluralis.cli.gcp_prices import GIB
from pluralis.cli.lines import say
from pluralis.cli.placement import gcp_boxes
from pluralis.cli.placement.fleet import (
    CREATED,
    KEYS_MODE,
    RUNNING,
    STOPPED,
    Holdings,
    candidate_label,
    guard_deadline,
    keys_of,
)
from pluralis.cli.placement.seed_records import Candidate, Seed
from pluralis.cli.provider import BoxId, Listed, Provider, ProviderError, Unreachable, each_at_once, provider_of
from pluralis.cli.provision import keypair
from pluralis.cli.public_address import Admission, operator_address
from pluralis.cli.rental import PreconditionError, rental_label, same_accounts

# why: on demand until a dry run of a spot launch shows the account takes a spot request
MARKET: Final = "on-demand"


class AwsProvider:
    """AWS behind the provider port (`provider.Provider`) for one run: its boxes in each region of `regions`, listed
    by the run's owner and run tags, and its security groups, each named `name`, the run's whole label, each change of
    them admitting this machine's address as the trace at `trace_url`, the seed's, names it then."""

    def __init__(self, regions: Mapping[str, Aws], *, owner: str, run: str, name: str, trace_url: str) -> None:
        self.regions = regions
        self.owner = owner
        self.run = run
        self.name = name
        self.trace_url = trace_url

    def listing(self) -> dict[BoxId, Listed]:
        """Every box of the run in each region that may still bill, by its port id (`listed_from_aws`)."""
        return {
            box_id(region, instance): listed_from_aws(row)
            for region, aws in self.regions.items()
            for instance, row in owned(aws, self.owner, run=self.run).items()
        }

    def rent(self, region: str, box: Launch) -> tuple[BoxId | None, str]:
        """Launch `box` in `region`: its port id and no note, or, when the launch failed, the id the run's listing
        shows under the box's name, None when it shows none, and the failure."""
        aws = self.regions[region]
        try:  # boundary: a launch whose answer is lost may still have made the box, so the run's listing settles it
            return box_id(region, launch(aws, box)), ""
        except AwsError as error:
            rows = owned(aws, self.owner, run=self.run)
            found = sorted(i for i, row in rows.items() if cast("dict[str, str]", row["tags"]).get("Name") == box.name)
            return (box_id(region, found[0]) if found else None), str(error)

    def owner_refusal(self, box_id: BoxId, label: str) -> str | None:
        """Why the box `box_id` names is not this run's, read from AWS now by its id: none listed under it, or its
        owner or name tag another's or missing (`tag_refusal`, the tags `destroy` reads back); None when both are this
        run's. Another provider's box, or one in a region this provider was not given, is not this run's to reach."""
        if not isinstance(box_id, str) or provider_of(box_id) != AWS:
            return f"{box_id} is no AWS box"
        _, region, instance = box_id.split(":")
        aws = self.regions.get(region)
        if aws is None:
            return f"{box_id} is in {region}, where this run rented nothing"
        row = by_id(aws, instance)
        if row is None:
            return f"AWS lists no box {instance} in {region}"
        refused = tag_refusal(row, owner=self.owner, name=label)
        return None if refused is None else f"{box_id}: {refused}"

    def destroy(self, boxes: Mapping[BoxId, str], *, pause_s: float) -> dict[BoxId, str | None]:
        """Each box `boxes` names destroyed at once (`each_at_once`), its tags read back first (`_destroyed`)."""
        return each_at_once(boxes, partial(self._destroyed, pause_s=pause_s))

    def _destroyed(self, box_id: BoxId, label: str, *, pause_s: float) -> str | None:
        """`destroy` of the box `box_id` names after its tags read back as the run's; no schedule is looked for, since
        none is armed until the guard's role exists. Another provider's box, or one in a region this provider was not
        given, is left alone."""
        if not isinstance(box_id, str) or provider_of(box_id) != AWS:
            return f"left alone: {box_id} is no AWS box; destroy it through its own provider"
        _, region, instance = box_id.split(":")
        aws = self.regions.get(region)
        if aws is None:
            return f"left alone: {box_id} is in {region}, which this release does not reach; destroy it in that region"
        return destroy(aws, instance, label, owner=self.owner, pause_s=pause_s, schedule=False)

    def drop_rules(self, members: Collection[str]) -> str | None:
        """Make the run's security group in each region admit only `members` beside this machine's address as the
        trace names it now (`aws_groups.shut`), and drop it where the listing shows none of the run's boxes
        (`aws_groups.drop`); what is left and why in each region, a failed call or a trace that named no address, or
        None when nothing is."""
        left: list[str] = []
        for region, aws in self.regions.items():
            try:  # boundary: the provider and the trace while a group changes; a failure leaves the group as it was
                if owned(aws, self.owner, run=self.run):
                    operator = operator_address(self.trace_url)
                    aws_groups.shut(aws, name=self.name, owner=self.owner, members=members, operator=operator)
                else:
                    aws_groups.drop(aws, name=self.name, owner=self.owner)
            except (AwsError, PreconditionError) as error:
                left.append(f"{region}: the run's group was left as it was: {error}")
        return "; ".join(left) or None


@dataclass(frozen=True, slots=True, kw_only=True)
class AwsPart:
    """The seed's AWS boxes before any is rented: the AWS CLI, the run's provider over its regions, the boxes each
    region gets, and each region's offer and image."""

    cli: str
    provider: AwsProvider
    counts: Mapping[str, int]
    offers: Mapping[str, aws_prices.AwsOffer]
    images: Mapping[str, str]


@dataclass(frozen=True, slots=True, kw_only=True)
class Plan:
    """The seed's cloud boxes before any is rented: each cloud's part, None when the seed rents none there, and the
    operator's public IPv4 address."""

    aws: AwsPart | None
    gcp: gcp_boxes.GcpPart | None
    operator_ip: str

    def providers(self) -> dict[str, Provider]:
        """Each cloud the seed rents on behind the port, by its provider name."""
        found: dict[str, Provider] = {AWS: self.aws.provider} if self.aws else {}
        return found | ({GCP: self.gcp.provider} if self.gcp else {})

    def usd(self, *, disk_gb: float, hours: float, bytes_per_s: float) -> float:
        """What the boxes cost over `hours`: each region's or zone's box with its disk and address, and its egress."""
        boxes: list[tuple[int, float, float]] = []
        if self.aws:
            egress = aws_prices.egress_usd(bytes_per_s, hours)
            boxes += [(n, self.aws.offers[r].usd_per_hour(disk_gb), egress) for r, n in self.aws.counts.items()]
        if self.gcp:
            offers = self.gcp.offers
            boxes += [
                (n, offers[z].usd_per_hour(disk_gb), offers[z].egress_usd(bytes_per_s, hours))
                for z, n in self.gcp.counts.items()
            ]
        return sum(n * (hourly * hours + egress) for n, hourly, egress in boxes)


def places(args: argparse.Namespace, provider: str) -> dict[str, int]:
    """The seed's `--cloud` shares on `provider`, each region or zone with its count."""
    return {place.partition(":")[2]: n for place, n in args.cloud if provider_of(place) == provider}


def admit_operator(providers: Mapping[str, Provider], members: Collection[str] | None = None) -> Admission | None:
    """Make the run's AWS groups and GCP rules among `providers` admit this machine's address as the run's trace names
    it now, in place of the address they admitted before, beside `members`, or, when None, the members they admit
    now, so a step run from another network than the last one's reaches the boxes and the address it left is shut;
    the run's `Admission` holding that address, which the step's boxes carry (`readmitting`), or None for a run with no
    cloud box. The trace's refusal (`PreconditionError`) and a provider's failed call (`ProviderError`) are raised."""
    if (trace_url := _trace_url(providers)) is None:
        return None
    operator = operator_address(trace_url)
    _admit(providers, members, operator)
    return readmitting(providers, operator)


class Here(NamedTuple):
    """What a step's admission of this machine's address left (`admit_here`): the run's `Admission` its boxes carry
    (`readmitting`), None for a run with no cloud box, and why each cloud that failed to admit the address may not
    admit it, by the cloud's name."""

    readmit: Admission | None
    refused: dict[str, str]


def admit_here(providers: Mapping[str, Provider]) -> Here:
    """`admit_operator` for each cloud among `providers` on its own, before a step that reaches the run's boxes over
    ssh from this machine and goes on without an admission that fails: each cloud whose trace or provider call failed
    is said in one line, and its firewall may then refuse the step's ssh, which shows nothing of its boxes, while every
    other box, on vast or on a cloud admitted, is still reached. The `Admission` the step's boxes carry holds the
    address measured now once every cloud admitted it, and none after a failure, so their first failed call admits
    one."""
    refused: dict[str, str] = {}
    operator: str | None = None
    for name, provider in providers.items():
        if (trace_url := _trace_url({name: provider})) is None:
            continue
        try:  # boundary: the trace and the provider calls that admit this machine; a failure leaves the cloud's rules
            operator = operator or operator_address(trace_url)
            _admit({name: provider}, None, operator)
        except (PreconditionError, ProviderError) as error:
            refused[name] = f"the run's {name} rules may not admit this machine's address ({error})"
            say(f"failed: {refused[name]}; the step goes on, and its ssh to that cloud's boxes may be refused")
    return Here(readmit=readmitting(providers, None if refused else operator), refused=refused)


def readmitting(providers: Mapping[str, Provider], admitted: str | None = None) -> Admission | None:
    """The run's `Admission`: after a call to one of its boxes fails, this machine's address measured again at the
    run's trace and, when it moved from `admitted`, written to the AWS groups and GCP rules among `providers`, the
    members they admit kept, which every box a step reaches over ssh carries (`Box.readmit`); None for a run with no
    cloud box, since vast's ssh takes any address."""
    trace_url = _trace_url(providers)
    return None if trace_url is None else Admission(trace_url, partial(_admit, providers, None), admitted=admitted)


def _trace_url(providers: Mapping[str, Provider]) -> str | None:
    """The trace the run's cloud providers among `providers` measure this machine's address at, the seed's; None when
    none of them is AWS or GCP."""
    urls = [p.trace_url for p in providers.values() if isinstance(p, AwsProvider | gcp_boxes.GcpProvider)]
    return urls[0] if urls else None


def _admit(
    providers: Mapping[str, Provider], members: Collection[str] | None, operator: str, wait: Wait | None = None
) -> None:
    """The run's AWS groups and GCP rules among `providers` admitting this machine at `operator` beside `members`, or,
    when None, the members they admit now, each provider call within `wait` when one is given, as a readmission
    gives the failed call's (`Aws.wait`, `Gcp.wait`). Each cloud's rules are written whatever another cloud's call
    did, so one cloud's refusal never keeps the other's from admitting this machine; the clouds' failures are then
    raised together (`ProviderError`)."""
    failed: list[str] = []
    for name, provider in providers.items():
        try:  # boundary: one cloud's rule writes; a failure is raised once the other cloud's rules are written
            if isinstance(provider, AwsProvider):
                for regional in provider.regions.values():
                    within, group, owner = replace(regional, wait=wait), provider.name, provider.owner
                    aws_groups.shut(within, name=group, owner=owner, members=members, operator=operator)
            elif isinstance(provider, gcp_boxes.GcpProvider):
                gcp_boxes.admit(provider, members, operator, wait=wait)
        except ProviderError as error:
            failed.append(f"{name}: {error}")
    if failed:
        raise ProviderError("; ".join(failed))


def aws_cli(name: str) -> str:
    """The absolute path of the AWS CLI `name`, an executable file or a command on PATH, refused otherwise."""
    if (found := shutil.which(name)) is None:
        message = f"the AWS CLI {name!r} is neither an executable file nor a command on PATH; pass --aws PATH"
        raise PreconditionError(message)
    return str(Path(found).absolute())


def _aws_part(
    args: argparse.Namespace, regions: Mapping[str, int], *, run: str, name: str, deadline: Deadline, operator: str
) -> AwsPart:
    """The seed's AWS boxes, every input read before any rent, their groups admitting `operator`: refused when a
    profile isn't named, or an AWS read fails, since nothing exists yet to release, or when the session's userName is
    not the labels' owner, since an account that enforces the ownership rule changes only what carries its own
    name."""
    cli = aws_cli(args.aws)
    clients = {region: Aws(region=region, cli=cli, deadline=deadline) for region in regions}
    first, prices = next(iter(clients.values())), aws_prices.read_profile()
    try:  # boundary: AWS's reads before any rent; a failed one is a refusal, since nothing exists to release
        session = identity(first)
        offer = partial(aws_prices.offer, market=MARKET, cli=cli, profile=prices, deadline=deadline)
        offers = {region: offer(region) for region in regions}
        images = {region: newest_image(aws) for region, aws in clients.items()}
    except AwsError as error:
        message = f"{error}; nothing was rented, so run the seed again"
        raise PreconditionError(message) from error
    if session.owner != args.owner:
        message = f"the AWS session is {session.owner}'s, not {args.owner}'s; pass --owner {session.owner}"
        raise PreconditionError(message)
    provider = AwsProvider(clients, owner=args.owner, run=run, name=name, trace_url=args.trace_url)
    return AwsPart(cli=cli, provider=provider, counts=dict(regions), offers=offers, images=images)


def plan(args: argparse.Namespace, *, run: str, name: str, deadline: Deadline) -> Plan:
    """The seed's cloud boxes, the shares its `--cloud` names, every input read before any rent: AWS's (`_aws_part`),
    GCP's (`gcp_boxes.plan`) and the operator's address."""
    regions, zones = places(args, AWS), places(args, GCP)
    operator_ip = operator_address(args.trace_url)
    aws = _aws_part(args, regions, run=run, name=name, deadline=deadline, operator=operator_ip) if regions else None
    gcp = None
    if zones:
        client = Gcp(cli=gcp_boxes.gcloud(args.gcloud), deadline=deadline)
        gcp = gcp_boxes.plan(args, zones, run=run, label=name, gcp=client)
    return Plan(aws=aws, gcp=gcp, operator_ip=operator_ip)


def share_usd(plan: Plan | None, args: argparse.Namespace, *, disk_gb: int, hours: float, verify_bytes: int) -> float:
    """What the seed's cloud boxes cost over `hours` with their egress, `--rounds-per-s` verify frames of
    `verify_bytes` a second, 0 with none; refused when that reaches a given `--max-usd`, as vast's set gets nothing."""
    if plan is None:
        return 0.0
    usd = plan.usd(disk_gb=disk_gb, hours=hours, bytes_per_s=verify_bytes * args.rounds_per_s)
    if args.max_usd is not None and usd >= args.max_usd:
        message = f"the cloud boxes alone cost about {usd:.2f} USD over {hours:.2f} h, over {args.max_usd:.2f}; "
        message += "raise --max-usd or rent fewer"
        raise PreconditionError(message)
    return usd


def limit_utc(guarded: Deadline, estimate_usd: float, max_usd: float | None) -> int:
    """The run's deletion instant, where GCP deletes its boxes, in UTC seconds rounded down: with no cap the guards'
    own instant; under the cap `max_usd` the instant the spend reaches it with every box billing on, the guarded hours
    scaled by the cap over their `estimate_usd`. The estimate is linear in hours plus fixed charges (vast's downloads),
    which the scaling counts again, so the spend there never passes the cap; and it is never before the guards'
    instant, as when the estimate passes a cap that prices the boxes outside the ring to their release (`ends`)."""
    if max_usd is None:
        return guarded.utc
    seconds = guarded.hours * 3600.0
    return math.floor(guarded.utc - seconds + seconds * max(max_usd / estimate_usd, 1.0))


class CloudFields(TypedDict):
    """The seed record's cloud fields (`seed_records.Seed`)."""

    clouds: dict[str, int]
    aws: str | None
    gcloud: str | None
    accounts: dict[str, str]
    limit_utc: int | None
    trace_url: str


def seed_fields(plan: Plan | None, args: argparse.Namespace, guarded: Deadline, estimate_usd: float) -> CloudFields:
    """What the seed records of its clouds: the shares by `<provider>:<place>`, each cloud's CLI and accounts, for a
    run with a GCP box the instant its boxes are deleted at (`limit_utc`), and the trace that names this machine's
    address, where every later step measures it."""
    aws, gcp = (plan.aws, plan.gcp) if plan else (None, None)
    accounts = next(iter(aws.provider.regions.values())).accounts if aws else {}
    return CloudFields(
        clouds=dict(args.cloud),
        aws=aws.cli if aws else None,
        gcloud=gcp.cli if gcp else None,
        accounts=accounts | (gcp.provider.gcp.accounts if gcp else {}),
        limit_utc=limit_utc(guarded, estimate_usd, args.max_usd) if gcp else None,
        trace_url=args.trace_url,
    )


def priced(seed: Seed, plan: Plan | None, args: argparse.Namespace, guarded: Deadline, estimate_usd: float) -> Seed:
    """`seed` with `estimate_usd` and the cloud fields that follow from it (`seed_fields`), for the set the seed's vast
    creates went to. An offer that took the place of one vast refused can cost more, and under a cap the instant GCP
    deletes the run's boxes scales the guarded hours by the cap over the estimate (`limit_utc`), so an estimate of the
    set first picked would put that instant past the cap."""
    return structs.replace(seed, estimate_usd=estimate_usd, **seed_fields(plan, args, guarded, estimate_usd))


def _cli(named: str | None, recorded: str | None, default: str) -> str:
    """The CLI a later step reaches a cloud through: the one it names, else the seed's, else `default`, an absolute
    path when it is a command on PATH, and else passed on as named, so each call fails with why."""
    name = named or recorded or default
    return str(Path(found).absolute()) if (found := shutil.which(name)) else name


def _clouds_of(seed: Seed) -> list[str]:
    """The clouds the seed rented in beside vast, by provider name."""
    return sorted({provider_of(place) for place in seed.clouds})


def _provider_of(seed: Seed, name: str, deadline: Deadline | None, args: argparse.Namespace | None) -> Provider:
    """The cloud `name` behind the port over the places the seed rented in there, through the CLI `args` names
    (`--aws`, `--gcloud`) or else the seed's, each call within what is left of `deadline` when there is one. A CLI
    that is gone is passed on as named, so each call fails with why. Refused before any call when the environment names
    no account there or another than the seed's (`rental.same_accounts`)."""
    label = rental_label(seed.owner, seed.purpose, seed.run)
    if name == AWS:
        regions = [place.partition(":")[2] for place in seed.clouds if provider_of(place) == AWS]
        cli = _cli(getattr(args, "aws", None), seed.aws, AWS)
        clients = {region: Aws(region=region, cli=cli, deadline=deadline) for region in regions}
        same_accounts(seed.accounts, clients[regions[0]].accounts)
        return AwsProvider(clients, owner=seed.owner, run=seed.run, name=label, trace_url=seed.trace_url)
    client = Gcp(cli=_cli(getattr(args, "gcloud", None), seed.gcloud, "gcloud"), deadline=deadline)
    same_accounts(seed.accounts, client.accounts)
    return gcp_boxes.GcpProvider(client, owner=seed.owner, run=seed.run, label=label, trace_url=seed.trace_url)


def providers_of_seed(seed: Seed, deadline: Deadline, args: argparse.Namespace | None = None) -> dict[str, Provider]:
    """Each cloud the seed rented in behind the port, by its provider name (`_provider_of`), for a step before the
    teardown, so each call takes what is left of `deadline`, the rental's; none when it rented on vast alone. Refused
    before any call when the environment names no account or another than the seed's."""
    return {name: _provider_of(seed, name, deadline, args) for name in _clouds_of(seed)}


def releasing_providers(
    seed: Seed, deadline: Deadline | None, args: argparse.Namespace | None = None
) -> dict[str, Provider]:
    """`providers_of_seed` for a step that destroys, or one that goes on without a cloud the environment refuses: a
    cloud whose account the environment refuses stands in as `provider.Unreachable` with the refusal, so its boxes stay
    outstanding and named while the other providers' boxes are still released or reached. A step before the teardown
    passes the rental's `deadline`, and each call takes what is left of it; a release or a teardown, which runs past
    it, passes None, and each call runs to its own bound."""
    return {name: _reached(partial(_provider_of, seed, name, deadline, args)) for name in _clouds_of(seed)}


def _reached(build: Callable[[], Provider]) -> Provider:
    """The provider `build` makes, or `Unreachable` with why the environment's account was refused."""
    try:  # boundary: one cloud's account from the environment; a refused one leaves its boxes, never the others'
        return build()
    except PreconditionError as error:
        return Unreachable(f"{error}, so its boxes stay until a release runs under that account")


def guard_reader(seed: Seed, deadline: Deadline) -> Callable[[Candidate], str | None]:
    """What the host check asks of a GCP candidate's guard (`gcp_boxes.guard_reader`), through the seed's gcloud in
    the seed's accounts (`rental.same_accounts`), each call within what is left of `deadline`, the rental's. A seed
    that rented no GCP box has no guard there to read, so it names no GCP account and every candidate it reads is
    refused as unguarded."""
    if not any(provider_of(place) == GCP for place in seed.clouds):
        return lambda _: "its deadline guard is not armed: the seed records no GCP box"
    client = Gcp(cli=_cli(None, seed.gcloud, "gcloud"), deadline=deadline)
    same_accounts(seed.accounts, client.accounts)
    return gcp_boxes.guard_reader(seed, client)


def open_rules(plan: Plan, run: str) -> dict[str, str]:
    """The run's group in each AWS region by its id, made, and its GCP rules, each admitting the operator alone until
    the members run."""
    made: dict[str, str] = {}
    if plan.aws:
        provider = plan.aws.provider
        for region, aws in provider.regions.items():
            made[region] = aws_groups.run_group(aws, name=provider.name, owner=provider.owner, run=run)
            aws_groups.allow(aws, made[region], members=(), operator=plan.operator_ip)
    if plan.gcp:
        gcp_boxes.admit(plan.gcp.provider, (), plan.operator_ip)
    return made


class Slot(NamedTuple):
    """One candidate a cloud box fills: its name in the run, its label, and its folder for its key."""

    name: str
    label: str
    folder: Path


class Rented(NamedTuple):
    """One cloud box's rent: its port id, None when it wasn't created, why, its USD an hour, its location, and its
    egress's USD a GB when it's priced per zone, as a GCP box's is; None for an AWS box, whose one price
    `aws_prices.egress_usd` holds."""

    instance: BoxId | None
    note: str
    hourly: float
    location: str
    usd_per_upload_gb: float | None


def _rent_aws(
    part: AwsPart,
    groups: Mapping[str, str],
    region: str,
    slot: Slot,
    *,
    disk_gb: int,
    guard_utc: int,
    stopped: bool,
) -> Rented:
    """Launch one AWS box in `region` for `slot`, with a key of its own in its folder and its boot guard at
    `guard_utc`; none once vast's rental `stopped`, the place left at the price the seed's estimate holds."""
    hourly, provider, where = part.offers[region].usd_per_hour(disk_gb), part.provider, f"{region}, {REGIONS[region]}"
    if stopped:
        return Rented(None, STOPPED, hourly, where, None)
    say(f"renting {slot.name}: AWS {INSTANCE_TYPE} in {region} {MARKET} at {hourly:.3f} USD/h, {slot.label}")
    box = Launch(
        name=slot.label,
        run=provider.run,
        owner=provider.owner,
        deadline_utc=guard_utc,
        instance_type=INSTANCE_TYPE,
        image_id=part.images[region],
        security_groups=[groups[region]],
        public_key=keypair(slot.folder, slot.label),
        disk_gb=disk_gb,
    )
    return Rented(*provider.rent(region, box), hourly, where, None)


def _rent_gcp(part: gcp_boxes.GcpPart, zone: str, slot: Slot, *, disk_gb: int, limit: int, stopped: bool) -> Rented:
    """Create one GCP box in `zone` for `slot`, with a key of its own and its startup script in its folder, which GCP
    deletes at `limit`, the run's deletion instant; none once vast's rental `stopped`, as `_rent_aws` leaves its
    place."""
    offer, at, where = part.offers[zone], rfc3339(limit), f"{zone}, {ZONES[zone]}"
    hourly, upload = offer.usd_per_hour(disk_gb), offer.egress_usd_per_gib * 1e9 / GIB
    if stopped:
        return Rented(None, STOPPED, hourly, where, upload)
    say(f"renting {slot.name}: GCP {MACHINE_TYPE} spot in {zone} at {hourly:.3f} USD/h, deleted at {at}, {slot.label}")
    key = keypair(slot.folder, slot.label)
    box = gcp_boxes.launch(
        part, zone, label=slot.label, folder=slot.folder, public_key=key, disk_gb=disk_gb, limit_utc=limit
    )
    return Rented(*part.provider.rent(box), hourly, where, upload)


def rent(  # noqa: PLR0913  # why: the plan and its groups, the run's holdings and record, the candidates and the stop
    plan: Plan,
    groups: Mapping[str, str],
    holdings: Holdings,
    record: Callable[[list[Candidate]], None],
    candidates: list[Candidate],
    *,
    disk_gb: int,
    seed: Seed,
    stopped: bool = False,
) -> list[Candidate]:
    """Rent each AWS region's boxes, then each GCP zone's, after `candidates`, numbered on from them, each with a key
    of its own in `boxes/<name>/`: an AWS box with its boot guard at the grace past the seed's deadline, a GCP box
    deleted at the seed's deletion instant; each id a rent or its settling listing names appended to the ownership
    log before `record` is called with every candidate. Once vast's rental `stopped`, none is made: each place is said
    and recorded as not created at the price the seed's estimate holds, as `fleet.rent` leaves a place its stop never
    reached, so a later add credits its unused hours (`extensions.priced`)."""
    renters: list[tuple[int, Callable[..., Rented]]] = []
    if plan.aws:
        guard = guard_deadline(int(datetime.fromisoformat(seed.deadline_utc).timestamp()))
        renter = partial(_rent_aws, plan.aws, groups, guard_utc=guard, stopped=stopped)
        renters += [(n, partial(renter, region)) for region, n in plan.aws.counts.items()]
    if plan.gcp:
        if seed.limit_utc is None:
            message = "a seed that rents a GCP box records the instant its boxes are deleted at"
            raise ValueError(message)
        renter = partial(_rent_gcp, plan.gcp, limit=seed.limit_utc, stopped=stopped)
        renters += [(n, partial(renter, zone)) for zone, n in plan.gcp.counts.items()]
    for count, rent_one in renters:
        for _ in range(count):
            index = len(candidates) + 1
            name, label = f"c{index}", candidate_label(holdings.label, index)
            folder = keys_of(holdings.run_dir, seed) / name
            if stopped:
                say(f"{name} has no box: {STOPPED}")
            else:
                folder.mkdir(parents=True, exist_ok=True, mode=KEYS_MODE)
            rented = rent_one(Slot(name, label, folder), disk_gb=disk_gb)
            holdings.saw({rented.instance: label} if rented.instance is not None else {}, "created")
            candidates.append(
                Candidate(
                    name=name,
                    label=label,
                    offer_id=None,
                    instance_id=rented.instance,
                    host_id=None,
                    machine_id=None,
                    location=rented.location,
                    listed_ip=None,
                    usd_per_hour=rented.hourly,
                    usd_per_download_gb=0.0,
                    usd_per_upload_gb=rented.usd_per_upload_gb,
                    state=CREATED if rented.instance is not None else "not_created",
                    note=rented.note,
                )
            )
            record(candidates)
    return candidates


def admit(plan: Plan, groups: Mapping[str, str], candidates: Sequence[Candidate]) -> Admission | None:
    """Admit every running candidate's public address, and the operator's, to each AWS region's group and to the run's
    GCP rules, and nothing else; the run's `Admission` holding the operator's address (`readmitting`)."""
    members = sorted({c.public_ip for c in candidates if c.state == RUNNING and c.public_ip is not None})
    if plan.aws:
        for region, aws in plan.aws.provider.regions.items():
            aws_groups.allow(aws, groups[region], members=members, operator=plan.operator_ip)
    if plan.gcp:
        gcp_boxes.admit(plan.gcp.provider, members, plan.operator_ip)
    return readmitting(plan.providers(), plan.operator_ip)
