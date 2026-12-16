"""GCP behind `box`'s renter port (`pluralis.testing.renters`): one spot box, which keeps its disk through a
preemption, a g4-standard-48 by default or the machine `--machine` names, such as a c4d-highcpu-32 with no GPU. The
calls are `pluralis.cli.gcp`, the prices `pluralis.cli.gcp_prices` and the firewall rule
`pluralis.cli.gcp_rules`, as ring placement's GCP boxes use them (`pluralis.cli.placement.gcp_boxes`).

Before anything is rented it reads the configuration's account, whose name must be `--owner`, that the operator's
network (`Gcp.network`) exists and holds no rule that reaches every box on it, the operator's public address, and one
billing catalog, which prices every zone offering the machine from its shape read once; a failed read of the account or
the network rents nothing, its error naming the command that renews a lapsed login, as every gcloud call's error does
(`pluralis.cli.logins`). A catalog read that fails is read again, CATALOG_TRIES reads at most; when all fail, the zones
rank by the prices the last read that priced kept on this machine, their age said, and nothing is rented only when
none are kept. Zones whose price over the rental's hours stays within `--max-usd`
are tried by GCP's capacity advice, then price (`pluralis.cli.gcp_capacity`), at most ZONE_TRIES, `--zone` narrowing
them. A create GCP refuses for its zone or its region's quota moves to the next zone; any other failure and a create
that timed out are settled by listing the VMs that carry the rental's labels, so a VM found is the rental and none
found rents nothing.

The box is named and labelled by its rental's label, `<owner>-<purpose>-<nonce>`, with `createdby=<owner>`,
`run=<label>` and `deadline=<UTC s>`, holds no credential, and admits ssh from the operator's address alone through the
rule `<label>-op`. Its guard is GCP's own: it stops at a preemption and once its run duration, set to the time left
before the deadline, has run, which `ready` reads back before any work reaches it. A stopped box is started again when
a command reaches it before its deadline (`gcp.revive`), its run duration set to the time left, so its environment and
outputs survive a preemption, and a wait on a script ends once GCP shows the box stopped: a rental's wait reads that at
most a minute apart, and a wait on a kept box (`exec`'s) after a call to the box fails. GCP gives no bill per VM in
time, so a rental's spend is its estimate, hours times the zone's spot price, and its record says so.
"""

import argparse
import math
import shutil
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Final, cast

from pluralis.cli import gcp_capacity, gcp_prices, gcp_rules
from pluralis.cli.aws import SSH_PORT
from pluralis.cli.box import Box
from pluralis.cli.gcp import (
    CREATE_TIMEOUT_S,
    G4,
    G4_GPU,
    GCP,
    LIST_PAUSE_S,
    MACHINES,
    REVIVE_PAUSE_S,
    REVIVE_WAIT_S,
    STOP_TIMEOUT_S,
    Gcp,
    GcpError,
    Launch,
    Machine,
    account_owner,
    box_id,
    by_id,
    create,
    destroy,
    kept_guard_refusal,
    label_disk,
    listed_from_gcp,
    mark_refusal,
    owned,
    revive,
    zone_refused,
)
from pluralis.cli.lines import BOX_COMMAND, say
from pluralis.cli.provider import BoxId
from pluralis.cli.provision import (
    BUNDLE_FILE,
    POLL_S,
    RUNNING_WAIT_S,
    SSH_WAIT_S,
    Order,
    Rental,
    bundle,
    keypair,
    read_record,
    wait_ssh,
    write_record,
)
from pluralis.cli.public_address import TRACE_URL, operator_address
from pluralis.cli.rental import PreconditionError, same_accounts
from pluralis.testing.renting import NOTHING_RENTED

PROVIDER: Final = GCP
# units: bytes. The card's memory as its driver reports it, 97,887 MiB, which a checkpoint run's largest stage must fit
G4_GPU_BYTES: Final = 97_887 << 20
# why: the zones one rental tries at most, in the capacity advisor's order (`gcp_capacity.ranked`), which puts each
# region's first before its second among zones scored alike, since a stockout holds a whole region; one answers in 6
# to 15 s, so sixteen tries take about three minutes, each create bounded by CREATE_TIMEOUT_S
ZONE_TRIES: Final = 16
# units: seconds. GCP counts a run duration from when the VM runs, after the create's or a revive's call that set it,
# so its end may sit past the deadline by that call's bound and a revive's retries, never more
GUARD_SLACK_S: Final = int(CREATE_TIMEOUT_S + REVIVE_WAIT_S)
# units: seconds. A wait on a script reads the VM's state at most this often, so a stopped box ends it within a minute
STOP_LOOK_S: Final = 60.0
# why: the VM states in which a box runs nothing until it is started again
STOPPED: Final = frozenset({"STOPPING", "STOPPED", "TERMINATED", "SUSPENDING", "SUSPENDED"})
STARTUP_FILE: Final = "startup-script.sh"
# why: the catalog's read fails now and then (an HTTP error twice in one live hour) and is only read, so it is read
# again, at most three reads CATALOG_PAUSE_S (seconds) apart, before the kept prices stand in
CATALOG_TRIES: Final = 3
CATALOG_PAUSE_S: Final = 20.0


def gcloud(name: str) -> str:
    """The absolute path of gcloud `name`, an executable file or a command on PATH, refused otherwise."""
    if (found := shutil.which(name)) is None:
        reason = f"gcloud {name!r} is neither an executable file nor a command on PATH; pass --gcloud PATH"
        raise PreconditionError(reason)
    return str(Path(found).absolute())


def zone_part(box: BoxId) -> tuple[str, str]:
    """The zone and numeric id of a GCP box's id, `gcp:<zone>:<numeric id>`."""
    _, zone, numeric = str(box).split(":")
    return zone, numeric


@dataclass(slots=True)
class StopWatch:
    """Whether GCP shows the box `label` stopped, read at most STOP_LOOK_S apart, and kept once seen, since nothing in
    this command starts it again; a failed read shows no stop, so the box counts as running, and the first is said."""

    gcp: Gcp
    zone: str
    numeric: str
    label: str
    seen_at: float = -math.inf
    stopped: bool = False
    read_failed: bool = False

    def __call__(self) -> bool:
        now = time.monotonic()
        if self.stopped or now - self.seen_at < STOP_LOOK_S:
            return self.stopped
        self.seen_at = now
        try:  # boundary: a read of the VM's state between polls; a failed one leaves the wait to its deadline
            row = by_id(self.gcp, self.zone, self.numeric)
        except GcpError as error:
            if not self.read_failed:
                self.read_failed = True
                say(f"failed: reading box {self.label}'s state ({error}); it counts as running")
            return False
        status = None if row is None else row.get("status")
        if row is None or status in STOPPED:
            self.stopped = True
            shown = f"GCP shows box {self.label} ({box_id(self.zone, self.numeric)}) {status or 'gone'}"
            then = "the next command that reaches it starts it again with its disk, or destroy ends it"
            say(f"failed: {shown} while a script ran on it; {then if row else 'destroy settles its record'}")
        return self.stopped


@dataclass(frozen=True, slots=True, kw_only=True)
class GcpRenter:
    """GCP behind the renter port for the boxes of `owner`, through gcloud `gcp`; `machine`, `zones`, `catalog_url`,
    `catalog_pause_s`, `prices_file`, `advice_url` and `zone_tries` matter only to a rental, `trace_url` to every
    command that admits the operator, and `revive_pause_s` is the pause between the starts of a revive the zone refuses
    for room. `revived` holds the boxes this command started again, which `rest` stops."""

    gcp: Gcp
    owner: str
    machine: Machine = G4
    zones: Sequence[str] = ()
    catalog_url: str = gcp_prices.CATALOG_URL
    catalog_pause_s: float = CATALOG_PAUSE_S
    prices_file: Path = field(default_factory=gcp_prices.prices_file)
    advice_url: str = gcp_capacity.ADVICE_URL
    trace_url: str = TRACE_URL
    zone_tries: int = ZONE_TRIES
    revive_pause_s: float = REVIVE_PAUSE_S
    revived: set[str] = field(default_factory=set[str])

    def checked(self, label: str) -> str:
        """The operator's public address once the account is `owner`'s and the network for the boxes exists with no
        rule reaching every box on it; refused otherwise, nothing rented."""
        gcp = self.gcp
        try:  # boundary: GCP's reads before any rent; a failed one is a refusal, since nothing exists to release
            owner = account_owner(gcp)
            networks = gcp.call("compute", "networks", "list", f"--filter=name={gcp.network}")
            open_to_all = gcp_rules.strangers(gcp, label=label, owner=self.owner, run=label) if networks else []
        except GcpError as error:
            reason = f"failed: {error}; nothing was rented"
            raise PreconditionError(reason) from error
        if owner != self.owner:
            reason = f"the gcloud configuration {gcp.configuration} is {owner}'s, not {self.owner}'s; "
            reason += f"pass --owner {owner}"
            raise PreconditionError(reason)
        if not networks:
            create_it = f"gcloud compute networks create {gcp.network} --subnet-mode=auto "
            create_it += f"--configuration={gcp.configuration}"
            reason = f"the network {gcp.network} doesn't exist in {gcp.project}; create it once with {create_it}"
            raise PreconditionError(reason)
        if open_to_all:
            reason = f"the network {gcp.network} holds rules that reach every box on it ({', '.join(open_to_all)}); "
            reason += "give them target tags or delete them, then rent again"
            raise PreconditionError(reason)
        return operator_address(self.trace_url)

    def offers(self, hours: float, max_usd: float, disk_gb: int) -> list[gcp_capacity.Choice]:
        """The zones to try whose price over `hours` and the guard's slack stays within `max_usd`, each with GCP's
        capacity advice for it (`gcp_capacity.advise`), in `gcp_capacity.ranked`'s order."""
        zones = list(self.zones) or sorted(self.machine.zones)
        span = hours + GUARD_SLACK_S / 3600.0
        within = [offer for offer in self.prices(zones).values() if offer.usd_per_hour(disk_gb) * span <= max_usd]
        scores = gcp_capacity.advise(self.gcp, [offer.zone for offer in within], self.machine, url=self.advice_url)
        return gcp_capacity.ranked(within, scores, disk_gb)

    def prices(self, zones: Sequence[str]) -> dict[str, gcp_prices.GcpOffer]:
        """Each zone's offer from the catalog read now, read again `catalog_pause_s` apart when a read fails, at most
        CATALOG_TRIES reads, and kept in `prices_file` for every zone it prices; when every read fails, the offers that
        file kept last, their age said in one line. Refused, nothing rented, when there are none."""
        failure = ""
        for attempt in range(CATALOG_TRIES):
            if attempt:
                say(f"failed: the price read ({failure}); reading again in {self.catalog_pause_s:.0f} s")
                time.sleep(self.catalog_pause_s)
            try:  # boundary: the catalog and the machine's shape, reads that change nothing, so a failure reads again
                skus = gcp_prices.catalog(self.gcp, url=self.catalog_url)
                sized = gcp_prices.shape(self.gcp, zones[0], self.machine)
            except GcpError as error:
                failure = str(error)
                continue
            return self.priced_now(zones, sized, skus)
        kept = gcp_prices.recorded(self.prices_file)
        if kept is None:
            reason = f"the price read failed {CATALOG_TRIES} times ({failure}) and no earlier prices are kept in "
            reason += f"{self.prices_file}; nothing was rented"
            raise PreconditionError(reason)
        read_utc, offers = kept
        read = time.strftime("%d %b %H:%M UTC", time.gmtime(read_utc))
        age_h = (time.time() - read_utc) / 3600.0
        say(f"failed: the price read, {CATALOG_TRIES} times; ranking zones by the prices of {read}, {age_h:.1f} h ago")
        return {zone: offers[zone] for zone in zones if zone in offers}

    def priced_now(
        self, zones: Sequence[str], sized: tuple[int, int, int], skus: Sequence[Mapping[str, object]]
    ) -> dict[str, gcp_prices.GcpOffer]:
        """Each of `zones`' offer for a machine of `sized`'s vCPUs, MB of memory and cards, kept in `prices_file` with
        every other zone's the catalog `skus` prices; a zone whose region has no spot price there is named."""
        priced: dict[str, gcp_prices.GcpOffer] = {}
        for zone in sorted(self.machine.zones | set(zones)):
            try:  # boundary: a region the catalog lists no spot price for is passed over, never guessed
                priced[zone] = gcp_prices.priced(zone, sized, skus, self.machine)
            except GcpError as error:
                if zone in zones:
                    say(f"dropped: {zone}, {error}")
        if priced:
            gcp_prices.record(self.prices_file, priced, time.time())
        return {zone: priced[zone] for zone in zones if zone in priced}

    def rent[T](self, order: Order, use: Callable[[Rental], T]) -> T | None:
        """What `use` gives for the rental's box in the first zone in `offers`' order that has room, its record written
        before and after each create. A G4's CPU always has avx512_bf16, so no box is replaced for its CPU."""
        rule, label = order.rule, order.label
        floor = rule.min_gpu_bytes.get(G4_GPU, 0)
        if floor > G4_GPU_BYTES:
            needs = f"a stage needs {floor >> 20} MiB, more than the {G4_GPU}'s {G4_GPU_BYTES >> 20}"
            say(f"failed: {needs}, {NOTHING_RENTED}")
            return None
        operator = self.checked(label)
        # why: the boot disk holds the image's own GB (`compute images describe-from-family`) beside the rental's
        # --disk-gb, which counts the room a vast box has beside its container image
        disk_gb = self.machine.image_gb + math.ceil(rule.min_disk_gb)
        offers = self.offers(rule.hours, order.max_usd, disk_gb)
        if not offers:
            over = f"no zone's spot price over {rule.hours:g} h stays within {order.max_usd:.2f} USD"
            say(f"failed: {over}, {NOTHING_RENTED}")
            return None
        if left := gcp_rules.admit(self.gcp, label=label, owner=self.owner, run=label, members=(), operator=operator):
            raise PreconditionError("; ".join(left))
        bundle(order.commit, order.run_dir / BUNDLE_FILE)
        public_key = keypair(order.run_dir, label)
        refusals: list[dict[str, object]] = []
        for choice in offers[: self.zone_tries]:
            rented = self.create_in(order, choice, (disk_gb, public_key), refusals)
            if rented is not None:
                return use(rented)
            if refusals[-1].get("zone_alone") is not True:
                break
        gcp_rules.drop(self.gcp, label=label, owner=self.owner, run=label)
        zones = ", ".join(str(refusal["zone"]) for refusal in refusals)
        say(f"failed: GCP refused the create in {zones}, {NOTHING_RENTED}")
        return None

    def create_in(
        self, order: Order, choice: gcp_capacity.Choice, box: tuple[int, str], refusals: list[dict[str, object]]
    ) -> Rental | None:
        """One create in `choice`'s zone, its record and line showing the capacity advice it was chosen by, of a box
        with `box`'s boot disk GB and public key; None, with its refusal appended to `refusals`, when it made no VM."""
        (offer, advice), (disk_gb, public_key) = choice, box
        zone, label, usd = offer.zone, order.label, offer.usd_per_hour(disk_gb)
        left_s = order.deadline.utc - time.time()
        record: dict[str, object] = {
            "label": label,
            "commit": order.commit,
            "owner": self.owner,
            "gcloud": self.gcp.cli,
            "accounts": self.gcp.accounts,
            "trace_url": self.trace_url,
            "zone": zone,
            "machine": self.machine.name,
            "gpus": 0 if self.machine.gpu is None else 1,
            "usd_per_hour": usd,
            "capacity_advice": None if advice is None else asdict(advice),
            "usd_per_download_gb": 0.0,
            "download_gb": order.rule.download_gb,
            "spend_basis": "estimate",
            "state": "creating",
            "deadline": order.deadline.utc,
            "max_usd": order.max_usd,
            "refused_creates": list(refusals),
            **order.record,
        }
        if order.measure_headroom_bytes is not None:
            record |= {"checkpoint": order.checkpoint, "measure_headroom_bytes": order.measure_headroom_bytes}
        if left_s <= 0:
            refusals.append({"zone": zone, "reason": "the rental's deadline passed before the create"})
            return None
        write_record(order.run_dir, record)
        said = f"{zone} at {usd:.3f} USD/h ({gcp_capacity.advice_text(advice)})"
        say(f"renting a spot {self.machine.name} in {said}, labelled {label}")
        say(f"at most about {usd * (order.deadline.hours + GUARD_SLACK_S / 3600.0):.2f} USD over its guard's span")
        if not refusals:
            say(f"if this command stops before its end, run: {BOX_COMMAND} destroy --run-dir {order.run_dir}")
        launch = self.launch(order, zone, (int(left_s), disk_gb), public_key)
        try:  # boundary: GCP's create; a refusal for the zone moves on, and any other outcome is settled by a listing
            numeric: str | None = create(self.gcp, launch)
        except GcpError as error:
            found = list(owned(self.gcp, self.owner, run=label))
            if len(found) > 1:
                raise GcpError(
                    ("compute", "instances", "list"), f"{len(found)} VMs carry the label {label}"
                ) from error
            numeric = found[0] if found else None
            if numeric is None:
                refusals.append({"zone": zone, "reason": str(error), "zone_alone": zone_refused(error)})
                write_record(order.run_dir, record | {"state": "not_created", "refused_creates": refusals})
                say(f"dropped: {zone}, {error}" if zone_refused(error) else f"failed: {error}")
                return None
        created = record | {"instance": box_id(zone, numeric), "state": "created", "created_utc": time.time()}
        write_record(order.run_dir, created)
        return self.watched(
            Rental(
                instance_id=box_id(zone, numeric),
                label=label,
                commit=order.commit,
                run_dir=order.run_dir,
                usd_per_hour=usd,
                usd_per_download_gb=0.0,
                download_gb=order.rule.download_gb,
                max_usd=order.max_usd,
                created=time.monotonic(),
                deadline=order.deadline.monotonic,
                public_key=public_key,
                profile=order.profile,
                checkpoint=order.checkpoint,
                measure_headroom_bytes=order.measure_headroom_bytes,
            )
        )

    def launch(self, order: Order, zone: str, sizes: tuple[int, int], public_key: str) -> Launch:
        """The box `order` asks for in `zone` with the rental's `public_key`, stopped by GCP once it has run the first
        of `sizes`, in seconds, since it last started, its boot disk the second, in GB."""
        run_s, disk_gb = sizes
        return Launch(
            name=order.label,
            zone=zone,
            run=order.label,
            owner=self.owner,
            termination_utc=order.deadline.utc,
            tag=order.label,
            public_key=public_key,
            startup_file=order.run_dir / STARTUP_FILE,
            disk_gb=disk_gb,
            run_s=run_s,
            machine=self.machine,
        )

    def bring_up(self, rental: Rental) -> Box | str | None:
        """The boot disk labelled as the VM, then the wait."""
        zone, _ = zone_part(rental.instance_id)
        deadline = cast("int", read_record(rental.run_dir)["deadline"])
        labelled = Launch(
            name=rental.label,
            zone=zone,
            run=rental.label,
            owner=self.owner,
            termination_utc=deadline,
            tag=rental.label,
            public_key=rental.public_key,
            startup_file=rental.run_dir / STARTUP_FILE,
            disk_gb=0,
        )
        label_disk(self.gcp, labelled)
        return self.wait_running(rental)

    def wait_running(self, rental: Rental) -> Box | str | None:
        """The box once it runs at its address, admitted from this machine's address now and waited on for
        RUNNING_WAIT_S from now or to the deadline, started again first when GCP stopped it before the deadline and
        then its guard read back, as `attach` reaches a box long after its create."""
        deadline = cast("int", read_record(rental.run_dir)["deadline"])
        end = min(rental.deadline, time.monotonic() + RUNNING_WAIT_S)
        reached = self.running(rental.instance_id, rental.label, rental.run_dir, deadline=deadline, end=end)
        if not isinstance(reached, Box) or str(rental.instance_id) not in self.revived:
            return reached
        why = self.guard_refusal(rental.instance_id, rental.label, deadline)
        return reached if why is None else f"{rental.instance_id}: its deadline guard is not armed: {why}"

    def running(  # noqa: PLR0911  # why: the wait's outcomes, the rule's refusal first, are one state machine
        self, box: BoxId, label: str, run_dir: Path, *, deadline: float, end: float
    ) -> Box | str | None:
        """The box `box` under `label` once GCP shows it running at a public address, its rule admitting this machine's
        address now and after a call to the box fails (`gcp_rules.readmitting`), revived when stopped while `deadline`
        (UTC epoch seconds) allows, its ssh waited on after a revive; None when it is gone, its deadline passed or
        `end` (monotonic) came first; why it is left alone otherwise, a rule that reads as another's among them."""
        operator = operator_address(self.trace_url)
        if left := gcp_rules.admit(self.gcp, label=label, owner=self.owner, run=label, members=(), operator=operator):
            return "; ".join(left)
        readmit = gcp_rules.readmitting(self.gcp, operator, label=label, owner=self.owner, trace_url=self.trace_url)
        zone, numeric = zone_part(box)
        shown, revived = "", False
        while True:
            row = by_id(self.gcp, zone, numeric)
            if row is None:
                say(f"GCP lists no VM {box}, so nothing is on it")
                return None
            if (refused := mark_refusal(row, owner=self.owner, run=label, name=label)) is not None:
                return f"{box}: {refused}; it was left alone"
            status = str(row.get("status"))
            if status != shown:
                say(f"GCP shows the box {status}")
                shown = status
            address = listed_from_gcp(row).public_ip
            if status == "RUNNING" and address is not None:
                reached = Box(host=address, port=SSH_PORT, run_dir=run_dir, readmit=readmit)
                return self.answered(reached, box) if revived else reached
            if status in STOPPED - {"STOPPING"}:
                if deadline - time.time() <= 0:
                    say("the box's deadline passed while GCP held it stopped, so it is not started again")
                    return None
                why = revive(self.gcp, zone, numeric, run_s=self.left(deadline), pause_s=self.revive_pause_s)
                if why is not None:
                    return f"{box}: {why}; it stays stopped with its disk, so reach it again later or destroy it"
                revived = True
                self.revived.add(str(box))
                continue
            if time.monotonic() >= end:
                say("GCP never showed the box running before the wait ended")
                return None
            time.sleep(min(POLL_S, max(end - time.monotonic(), 0.0)))

    def left(self, deadline: float) -> int:
        """Whole seconds left before `deadline`, UTC epoch seconds, at least 1, which a revive's run duration takes."""
        return max(int(deadline - time.time()), 1)

    def answered(self, reached: Box, box: BoxId) -> Box | str:
        """`reached` once its ssh answers after a revive, within SSH_WAIT_S; otherwise why it is left alone."""
        end = time.monotonic() + SSH_WAIT_S
        while reached.ssh("true", timeout_s=max(end - time.monotonic(), 1.0)) != 0:
            if time.monotonic() >= end:
                return f"{box}: no ssh answer in the {SSH_WAIT_S:.0f} s after GCP started it again; it was left alone"
            time.sleep(POLL_S)
        say(f"GCP started {box} again, its disk whole")
        return reached

    def ready(self, box: Box, rental: Rental, deadline: int, *, ssh_wait_s: float, guard_wait_s: float) -> str | None:
        """None once the box's ssh answers within `ssh_wait_s` and GCP shows its guard (`guard_refusal`); the box
        runs no guard of its own, so `guard_wait_s` asks nothing."""
        del guard_wait_s
        if not wait_ssh(box, rental, wait_s=ssh_wait_s):
            return f"no ssh answer in the {ssh_wait_s:.0f} s after the box first ran"
        why = self.guard_refusal(rental.instance_id, rental.label, deadline)
        if why is not None:
            return f"its deadline guard is not armed: {why}"
        say(f"GCP's guard stops the box by {deadline + GUARD_SLACK_S} UTC s, spot, its disk deleted only with the box")
        return None

    def guard_refusal(self, box: BoxId, label: str, deadline: int) -> str | None:
        """Why the box's guard and marks don't read back from GCP (`gcp.kept_guard_refusal`), its boot disk's labels
        among them; None when they do."""
        zone, numeric = zone_part(box)
        row = by_id(self.gcp, zone, numeric)
        if row is None:
            return f"GCP lists no VM {box}"
        latest = deadline + GUARD_SLACK_S
        if (why := kept_guard_refusal(row, owner=self.owner, run=label, name=label, latest_utc=latest)) is not None:
            return why
        disk = self.gcp.call("compute", "disks", "describe", label, f"--zone={zone}")
        held = cast("dict[str, object]", disk) if isinstance(disk, dict) else {}
        refused = mark_refusal(held, owner=self.owner, run=label, name=label)
        return None if refused is None else f"its boot disk: {refused}"

    def reached(self, box_id: BoxId, label: str, run_dir: Path, *, deadline: float) -> Box | str:
        """The kept box over ssh, from this machine's address now, revived when stopped, its guard read back, and
        GCP's state read again after a call to it fails (`stop_watch`), so a script's poll there ends on a stop."""
        reached = self.running(box_id, label, run_dir, deadline=deadline, end=time.monotonic() + RUNNING_WAIT_S)
        if not isinstance(reached, Box):
            return reached or f"{box_id} is not running"
        if (why := self.guard_refusal(box_id, label, int(deadline))) is not None:
            return f"{box_id}: its deadline guard is not armed: {why}"
        return replace(reached, provider_stopped=self.stop_watch(box_id, label))

    def rest(self, box_id: BoxId, label: str) -> None:
        """The box stopped again once its marks read back, when this command started it (`running`) and it still runs,
        so a command that refuses after a revive leaves it as it found it, billing its disk alone."""
        if str(box_id) not in self.revived:
            return
        zone, numeric = zone_part(box_id)
        row = by_id(self.gcp, zone, numeric)
        if row is None or row.get("status") in STOPPED:
            return
        if (refused := mark_refusal(row, owner=self.owner, run=label, name=label)) is not None:
            say(f"refused: stopping {box_id} again, {refused}; it was left alone")
            return
        self.gcp.call("compute", "instances", "stop", numeric, f"--zone={zone}", bound_s=STOP_TIMEOUT_S)
        say(f"stopped {box_id} again, as this command found it, its disk whole")

    def destroy(self, box_id: BoxId, label: str, *, pause_s: float = LIST_PAUSE_S) -> str | None:
        """The VM deleted by its numeric id once its name and marks read back, then the rental's firewall rule."""
        zone, numeric = zone_part(box_id)
        why = destroy(self.gcp, zone, numeric, label, owner=self.owner, run=label, pause_s=pause_s)
        if why is not None:
            return why
        try:  # boundary: the VM is gone, so a rule left behind admits the operator to nothing; say how to end it
            gcp_rules.drop(self.gcp, label=label, owner=self.owner, run=label)
        except GcpError as error:
            say(f"failed: the rule {label}-op stays ({error}); delete it with gcloud compute firewall-rules delete")
        return None

    def spent(self, box_id: BoxId, label: str) -> dict[str, object]:
        """No bill: GCP bills by SKU a day later, never per VM, so the record keeps the estimate alone."""
        del box_id
        say(f"GCP bills no VM by itself, so {label}'s spend is the estimate")
        return {"invoice_usd": None, "invoice": "GCP bills by SKU, not per VM", "spend_basis": "estimate"}

    def watched(self, rental: Rental) -> Rental:
        """`rental` whose waits end once GCP shows its box stopped (`StopWatch`)."""
        return replace(rental, stopped=self.stop_watch(rental.instance_id, rental.label))

    def stop_watch(self, box_id: BoxId, label: str) -> StopWatch:
        """Whether GCP shows the box `box_id`, labelled `label`, stopped, read at most STOP_LOOK_S apart."""
        zone, numeric = zone_part(box_id)
        return StopWatch(self.gcp, zone, numeric, label)


def renter_of(record: Mapping[str, object], run_dir: Path, *, gcloud_cli: str | None) -> GcpRenter:
    """The renter of the GCP box a record names, through `gcloud_cli`, else the record's gcloud, else gcloud on PATH,
    under the owner and trace the record keeps; refused under other accounts than it keeps (`rental.same_accounts`)."""
    owner, kept, trace = record.get("owner"), record.get("gcloud"), record.get("trace_url")
    if not isinstance(owner, str):
        reason = f"{run_dir}'s record names no owner of its GCP box"
        raise PreconditionError(reason)
    gcp = Gcp(cli=gcloud(gcloud_cli or (kept if isinstance(kept, str) else "gcloud")))
    same_accounts(record.get("accounts"), gcp.accounts)
    return GcpRenter(gcp=gcp, owner=owner, trace_url=trace if isinstance(trace, str) else TRACE_URL)


def settled(record: Mapping[str, object], run_dir: Path, *, gcloud_cli: str | None) -> dict[str, object] | None:
    """A record whose create never named its VM (its command killed mid-create, or every zone refused), with the one
    VM GCP lists under its owner and run labels as its instance, written back; None, the rental's firewall rule
    deleted, when GCP lists none. Refused when it lists several, which the operator sorts out."""
    label = record.get("label")
    if not isinstance(label, str):
        reason = f"{run_dir}'s record names no label to find its GCP box by"
        raise PreconditionError(reason)
    renter = renter_of(record, run_dir, gcloud_cli=gcloud_cli)
    found = owned(renter.gcp, renter.owner, run=label)
    if len(found) > 1:
        raise GcpError(
            ("compute", "instances", "list"), f"{len(found)} VMs carry the label {label}: {', '.join(found)}"
        )
    if not found:
        gcp_rules.drop(renter.gcp, label=label, owner=renter.owner, run=label)
        return None
    numeric, row = next(iter(found.items()))
    box = box_id(str(row.get("zone", "")).rsplit("/", 1)[-1], numeric)
    say(f"GCP lists {box} under {label}, which its record never named, so it is the box to destroy")
    named = dict(record) | {"instance": box, "state": "created"}
    write_record(run_dir, named)
    return named


def from_arguments(args: argparse.Namespace) -> GcpRenter:
    """The renter `run` and `keep` rent through: gcloud `--gcloud`, the boxes `--owner`'s, of `--machine`, in
    `--zone`s or any zone that offers it, its prices kept apart from another machine's."""
    machine = MACHINES[args.machine]
    return GcpRenter(
        gcp=Gcp(cli=gcloud(args.gcloud)),
        owner=args.owner,
        machine=machine,
        zones=tuple(args.zone or ()),
        prices_file=gcp_prices.prices_file(machine.name),
    )
