"""`place extend`: the rental's deadline moved later together with the guard of every box the run holds, so a benchmark
session that outruns the seed's hours keeps its ring, and no box is left with a guard the records don't name.

Usage, from the repository root and under `op run`, as `placement.command` says:

    CLI place extend --run-dir DIR --hours H [--max-usd USD] [--rounds-per-s N] [--vastai PATH] [--aws PATH]

The new deadline is `--hours` after the rental's deadline now (`extensions.deadline`), and each box's guard ends it
GUARD_GRACE_S after that (`fleet.guard_deadline`). `--max-usd` is the run's new spend ceiling over its whole life, the
run's own by default (`extensions.cap_usd`), none for a run with none, each box priced to the instant that ends it,
each vast and AWS box outside the ring's places to its release after choose (`ends`): the estimate is the last
confirmed extension's, or the seed's with each held GCP box's hours from the seed's guard instant to its deletion, and
every addition's since (`place add`), plus each vast and AWS box's hourly price over the added hours and every box's
traffic of `--rounds-per-s` verify frames a second over them, a vast box's download and upload, a GCP box's egress at
the price its seed recorded and an AWS box's egress.

A GCP box's guard is GCP's deletion of the VM at its termination time, the seed's cap's limit, or the guards' own
instant for a seed with no cap (`cloud.limit_utc`), which can't move while the VM runs (`set-scheduling` needs a
stopped VM). So an extension leaves it as it is, holds the box only while that deletion already lies at or past the new
guard instant, as the seed held it past its own, and prices it to that deletion, since it bills until then whatever the
deadline. A seed whose GCP boxes are to outlast extensions puts their deletion at a far backstop through its
`--max-usd`, and the first extension's ceiling then covers each GCP box to that backstop.

Every refusal comes before any guard moves, exit 2, and says why in one line: another ring-run, check or extend command
holds the placement; the deadline has passed, since the guards are then ending the boxes; an earlier extension to a
later instant is unconfirmed, since a guard may already end its box then; a box the run holds (its ownership log joined
with the providers' listings) that no candidate names, that its provider doesn't list running under its whole label,
whose provider is none of vast, AWS and GCP, or that sits on GCP and doesn't read back spot, under the run's labels and
deleted at the seed's deletion instant with its disk (`gcp.guard_refusal`); a provider call that fails; a vast host
whose own rental of the machine ends before the new guard instant, or whose record gives no such end, since the host
stops the box then and its storage keeps billing; a GCP box that GCP deletes before the new guard instant, or whose
seed record holds no egress price; or a spend over the ceiling. Then the extension is appended to `extensions.jsonl`
and flushed to the disk as asked, naming every box, so the records hold the latest instant any guard may end a box at
before one moves. Each vast and AWS box's guard is
then moved at the address its provider lists, with the box's own key, and read back: a vast box's on-start guard
through its extension file (`guard.extend_guard`), an AWS box's boot timer (`aws.extend`), all at once. Neither moves a
guard earlier than the instant it holds, so a stale ask a dead controller's ssh still carries can't undo a later one. A
placement's AWS box has no outside schedule (the seed's `--no-outside-guard`), so its timer is its only guard; the seed
that first arms one must have this move it too. Only when every guard reads back armed for the new instant does a
`confirmed` line move the rental's deadline, which every step and the ring launcher then read; otherwise an
`unconfirmed` line names each box and why, the deadline stays, and the command says those boxes may end at either
instant, or at neither if a guard has died. A rerun with the same hours asks the same instant, since the deadline it
adds to hasn't moved, and a guard already moved there reads back armed at once.

Exit 0 when every guard and the deadline hold the new instant; 2 when refused before any guard moved; 3 when a guard
did not confirm. The precedent is `box extend` (`pluralis.testing.extend`), which moves one kept box's guard and then
its record; this moves every box's guard and keeps the asked instant in the log until all confirm.
"""

import argparse
import math
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import Final

from msgspec import structs

from pluralis.cli import aws, aws_prices, names
from pluralis.cli.box import Box, Readmit
from pluralis.cli.deadline import Deadline
from pluralis.cli.durable import flushed
from pluralis.cli.gcp import GCP, guard_refusal
from pluralis.cli.guard import GUARD_EXTEND_WAIT_S, GUARD_POLL_S, Guard, extend_guard
from pluralis.cli.lines import PLACE_COMMAND, say
from pluralis.cli.placement import cloud, extensions, fleet, gcp_boxes, network, records
from pluralis.cli.placement.extensions import Extension
from pluralis.cli.placement.seed_records import Candidate, Seed
from pluralis.cli.provider import VAST, BoxId, Listed, Provider, provider_of
from pluralis.cli.provision import EXIT_BOX_LEFT, EXIT_PASS, checked_key, found_cli, held
from pluralis.cli.rental import PreconditionError, rental_label
from pluralis.cli.stops import Threads
from pluralis.cli.vast import Vast, VastProvider, listed_from_vast

# why: the commands that hold a placement's folder while they act on its boxes' guards or records, named in the refusal
# one of them meets
HOLDERS: Final = f"{names.command()} down, tools/ring-run or {PLACE_COMMAND} check, add, extend or release"


@dataclass(frozen=True, slots=True, kw_only=True)
class Target:
    """One box the run holds through the extension: the candidate the seed names it by, its id, and either the box over
    ssh at the address its provider lists now, with its own key, whose guard the extension moves, or, for a GCP box,
    no box and the instant GCP deletes it at, UTC epoch seconds, which no extension moves."""

    candidate: Candidate
    box_id: BoxId
    box: Box | None
    deleted_utc: int | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class Looked:
    """What the providers showed before any guard moved (`_looked`): the boxes the run holds by id with their labels,
    the providers' listing, when each listed held vast box's host ends its own rental of the machine, UTC epoch
    seconds, None when its record gives no end, and for each listed held GCP box the instant GCP deletes it at, or why
    its guard doesn't read back as the seed armed it."""

    owned: dict[BoxId, str]
    listed: dict[BoxId, Listed]
    host_ends: dict[BoxId, float | None]
    deletions: dict[BoxId, int | str]


def extend_step(
    args: argparse.Namespace, *, guard_wait_s: float = GUARD_EXTEND_WAIT_S, guard_poll_s: float = GUARD_POLL_S
) -> int:
    """The `extend` step: the placement's folder held, as the ring launcher and the check hold it, so no session's
    part, teardown or check acts on the boxes while their guards move, and no two extensions interleave. Each vast
    box's guard's word is waited for up to `guard_wait_s`, looked for `guard_poll_s` apart (`guard.extend_guard`)."""
    checked_key()
    run_dir = args.run_dir.resolve()
    with held(run_dir, command=HOLDERS):
        return _extended(args, run_dir, wait_s=guard_wait_s, poll_s=guard_poll_s)


def _extended(args: argparse.Namespace, run_dir: Path, *, wait_s: float, poll_s: float) -> int:
    """The extension once the placement is held: every refusal, the asked line, the guards moved, each vast box's
    word waited for up to `wait_s` and looked for `poll_s` apart, the outcome."""
    seed = records.read(run_dir, records.SEED, Seed)
    deadline = extensions.deadline(run_dir, seed)
    if deadline.left_s() <= 0:
        reason = f"the rental's deadline {deadline.iso} has passed, so the guards are ending its boxes; "
        reason += f"run {PLACE_COMMAND} release --run-dir {run_dir} --all"
        raise PreconditionError(reason)
    later = Deadline.at(deadline.utc + math.ceil(args.hours * 3600.0), deadline.hours + args.hours)
    guard_utc = fleet.guard_deadline(later.utc)
    if (asked := extensions.unconfirmed(run_dir, seed)) is not None and asked.guard_utc > guard_utc:
        hours = args.hours + (asked.guard_utc - guard_utc) / 3600.0
        reason = f"the extension to {asked.deadline_utc} is unconfirmed, so a guard may end its box then; "
        reason += f"extend to it or later (--hours {hours:g} or more)"
        raise PreconditionError(reason)
    vast = Vast(cli=found_cli(args.vastai or seed.vastai), deadline=deadline)
    providers = {VAST: VastProvider(vast)} | cloud.providers_of_seed(seed, deadline, args)
    # why: an AWS box's guard moves over ssh from this machine, wherever it is now, so its address is admitted first
    readmit = cloud.admit_operator(providers)
    holdings = fleet.Holdings(run_dir, rental_label(seed.owner, seed.purpose, seed.run))
    targets = _targets(seed, run_dir, _looked(providers, holdings, vast, seed), guard_utc=guard_utc, readmit=readmit)
    added_h = (later.utc - deadline.utc) / 3600.0
    estimate = _estimate(run_dir, seed, targets, hours=added_h, rounds_per_s=args.rounds_per_s)
    cap = extensions.cap_usd(run_dir, seed) if args.max_usd is None else args.max_usd
    own = _own_end(run_dir, seed, targets, estimate, guard_utc=guard_utc)
    # why: a spend that overflowed to NaN fails this too
    if cap is not None and not own <= cap:
        last = max([guard_utc, *(t.deleted_utc for t in targets if t.deleted_utc is not None)])
        reason = f"the run would cost about {own:.2f} USD to {_iso(last)} with the boxes outside its ring released "
        reason += f"once it's chosen, over its cap of {cap:.2f}; raise it with --max-usd or extend by fewer hours"
        raise PreconditionError(reason)
    boxes = {records.box_key(target.box_id): target.candidate.name for target in targets}
    line = Extension(
        utc=datetime.now(UTC).isoformat(),
        event="asked",
        deadline_utc=later.iso,
        guard_utc=guard_utc,
        max_usd=cap,
        estimate_usd=estimate,
        boxes=boxes,
    )
    _logged(run_dir, line)
    moving = sum(target.box is not None for target in targets)
    say(f"extending: {moving} guards to {_iso(guard_utc)}, the deadline to {later.iso}, about {own:.2f} USD")
    logs = run_dir / network.LOGS / f"extend-{datetime.now(UTC).strftime(records.TRACE_STAMP)}"
    logs.mkdir(parents=True)
    with Threads(len(targets), finishing=True) as pool:
        moved = partial(_moved, guard_utc=guard_utc, logs=logs, wait_s=wait_s, poll_s=poll_s, left_s=deadline.left_s)
        whys = list(pool.map(moved, targets))
    left = {records.box_key(t.box_id): why for t, why in zip(targets, whys, strict=True) if why is not None}
    event = "unconfirmed" if left else "confirmed"
    _logged(run_dir, structs.replace(line, utc=datetime.now(UTC).isoformat(), event=event, unconfirmed=left))
    ends = {records.box_key(target.box_id): _end(target, guard_utc) for target in targets}
    for key, name in boxes.items():
        say(f"{name} ({key}): {left.get(key, ends[key])}")
    if left:
        names = ", ".join(boxes[key] for key in left)
        say(
            f"failed: the guards of {names} did not confirm {_iso(guard_utc)}, so the rental's deadline stays "
            f"{deadline.iso} and those boxes may end at either instant, or at neither if a guard has died; run this "
            f"extend again, or {PLACE_COMMAND} release --run-dir {run_dir} --all"
        )
        return EXIT_BOX_LEFT
    say(f"extended: the rental's deadline is now {later.iso}, and no box's guard ends it before {_iso(guard_utc)}")
    return EXIT_PASS


def _end(target: Target, guard_utc: int) -> str:
    """When the target's guard ends it once the extension confirms: a moved guard at `guard_utc`, a GCP box at the
    instant GCP deletes it."""
    if target.deleted_utc is not None:
        return f"GCP deletes it at {_iso(target.deleted_utc)}"
    return f"its guard ends it at {_iso(guard_utc)}"


def _looked(providers: Mapping[str, Provider], holdings: fleet.Holdings, vast: Vast, seed: Seed) -> Looked:
    """What the run holds, its ownership log joined with every provider's listing (`fleet.Holdings`), and what the
    providers' records say of each listed held box's end: a vast host's own rental's end from the box's row in vast's
    listing, the one vast read for every box (`_host_end`), a GCP box's deletion from GCP's (`_deletion`). These and
    the admission of this machine's address before them are the extension's only provider calls, so a provider's error
    raised here, which `command.main` reports as a refusal, comes before any guard moves."""
    rows = vast.listing()
    clouds = {name: provider for name, provider in providers.items() if name != VAST}
    listed = {box: listed_from_vast(fields) for box, fields in rows.items()} | fleet.listing(clouds)
    holdings.listed(listed)
    owned = holdings.held()
    host_ends: dict[BoxId, float | None] = {
        box: _host_end(rows[box]) for box in owned if isinstance(box, int) and box in rows
    }
    gcp = providers.get(GCP)
    deletions: dict[BoxId, int | str] = {
        box: _deletion(gcp, seed, box, label)
        for box, label in owned.items()
        if isinstance(gcp, gcp_boxes.GcpProvider)
        and isinstance(box, str)
        and provider_of(box) == GCP
        and box in listed
    }
    return Looked(owned=owned, listed=listed, host_ends=host_ends, deletions=deletions)


def _deletion(provider: gcp_boxes.GcpProvider, seed: Seed, box_id: str, label: str) -> int | str:
    """The instant GCP deletes the held GCP box `box_id`, UTC epoch seconds, read from GCP now: the seed's deletion
    instant, once the VM reads back under `label` and the run's labels, spot and deleted at that limit with its boot
    disk (`gcp.guard_refusal`), as the seed made it and the host check read it; otherwise why it doesn't."""
    if seed.limit_utc is None:
        return "the seed records no deletion instant for its GCP boxes"
    _, zone, numeric = box_id.split(":")
    refused = guard_refusal(
        provider.gcp, zone, numeric, owner=seed.owner, run=seed.run, name=label, termination_utc=seed.limit_utc
    )
    return seed.limit_utc if refused is None else refused


def _host_end(fields: Mapping[str, object]) -> float | None:
    """When the host's own rental of the instance's machine ends, UTC epoch seconds, from the instance's row in the
    provider's listing (`end_date`); None when the row gives no number from zero to the largest float, which leaves
    out NaN, the infinities and an integer past every float, checked before any conversion as the offer parser checks
    it (`rental._number`), and which `_targets` refuses."""
    end = fields.get("end_date")
    if isinstance(end, bool) or not isinstance(end, int | float) or not 0 <= end <= sys.float_info.max:
        return None
    return float(end)


def _targets(seed: Seed, run_dir: Path, looked: Looked, *, guard_utc: int, readmit: Readmit | None) -> list[Target]:
    """Every box the run holds as a target, each admitting this machine's address again through `readmit` after a
    call to it fails, refused by name when any one can't be one (`_target`), when its vast host's rental of the machine
    ends before `guard_utc` or its record gives no end, or when GCP deletes it before `guard_utc`."""
    if not looked.owned:
        reason = f"the run in {run_dir} holds no box, so no guard is left to extend"
        raise PreconditionError(reason)
    named = {candidate.instance_id: candidate for candidate in seed.candidates if candidate.instance_id is not None}
    keys = fleet.keys_of(run_dir, seed)
    found = [_target(box_id, label, named, looked, keys, readmit) for box_id, label in looked.owned.items()]
    if unreachable := [why for why in found if isinstance(why, str)]:
        reason = f"{'; '.join(unreachable)}; nothing was extended, so release those boxes ({PLACE_COMMAND} "
        reason += f"release --run-dir {run_dir} --unchosen, or --all for a ring's box), then extend again"
        raise PreconditionError(reason)
    targets = [target for target in found if isinstance(target, Target)]
    vast_ends = {t.candidate.name: looked.host_ends.get(t.box_id) for t in targets if isinstance(t.box_id, int)}
    if unknown := sorted(name for name, end in vast_ends.items() if end is None):
        reason = f"vast's record of {', '.join(unknown)} gives no end of its host's rental of the machine "
        reason += "(end_date), so a guard could outlast it; nothing was extended, so extend again once vast gives "
        reason += "one, or release those boxes"
        raise PreconditionError(reason)
    late = [
        f"{name}'s host ends its rental of the machine at {_iso(end)}"
        for name, end in vast_ends.items()
        if end is not None and end < guard_utc
    ]
    late += [
        f"GCP deletes {t.candidate.name} at {_iso(t.deleted_utc)}"
        for t in targets
        if t.deleted_utc is not None and t.deleted_utc < guard_utc
    ]
    if late:
        reason = f"{'; '.join(late)}, before the guards' new instant {_iso(guard_utc)}; nothing was "
        reason += "extended, so extend by fewer hours or release those boxes"
        raise PreconditionError(reason)
    return targets


def _target(
    box_id: BoxId,
    label: str,
    named: Mapping[BoxId, Candidate],
    looked: Looked,
    keys: Path,
    readmit: Readmit | None,
) -> Target | str:
    """The held box `box_id`, under `label` in the ownership log, as a target: a vast or AWS box over ssh at the
    address its provider lists with its own key in `keys` (`fleet.keys_of`), a GCP box with the instant GCP deletes it
    at; or why it can't be one: it sits on another provider, no candidate names it, its provider doesn't list it
    running under its candidate's whole label, or, on GCP, its guard doesn't read back as the seed armed it."""
    key, provider = records.box_key(box_id), provider_of(box_id)
    if provider not in {VAST, aws.AWS, GCP}:
        return f"{label} ({key}) is a {provider} box, whose guard this command can't read or move"
    if (candidate := named.get(box_id)) is None:
        return f"{label} ({key}) is held but no candidate names it, so nothing reaches its guard"
    name = f"{candidate.name} ({key})"
    if isinstance(address := _address(name, candidate, looked.listed.get(box_id)), str):
        return address
    if provider == GCP:
        deleted = looked.deletions.get(box_id, "GCP's record of it wasn't read")
        if isinstance(deleted, str):
            return f"{name}'s guard doesn't read back as the seed armed it: {deleted}"
        return Target(candidate=candidate, box_id=box_id, box=None, deleted_utc=deleted)
    host, port = address
    return Target(
        candidate=candidate,
        box_id=box_id,
        box=Box(host=host, port=port, run_dir=keys / candidate.name, readmit=readmit),
    )


def _address(name: str, candidate: Candidate, shown: Listed | None) -> tuple[str, int] | str:
    """The ssh address, host and port, that the provider lists the held box `name` running at under its candidate's
    whole label, `shown` its listing; or why there is none: it isn't listed, it carries another label, or it isn't
    running at an ssh address."""
    if shown is None:
        return f"{name} is not in its provider's listing"
    if shown.label != candidate.label:
        return f"{name} carries the label {shown.label!r}, not {candidate.label!r}"
    if shown.state != "running" or shown.public_ip is None or shown.ssh_port is None:
        return f"{name} is listed {shown.state}, not running at an ssh address"
    return shown.public_ip, shown.ssh_port


def _estimate(run_dir: Path, seed: Seed, targets: Sequence[Target], *, hours: float, rounds_per_s: float) -> float:
    """The run's spend over its whole life, in USD, each box priced to the instant that ends it, a GCP box to GCP's
    deletion: the last confirmed extension's estimate, which priced it so, or the seed's, which priced each box to the
    seed's guard instant, plus each GCP target's hourly price from there to its deletion, and every addition's since
    (`extensions.added_usd`), which priced its boxes to the guard instant it armed them for; then each vast and AWS
    target's hourly price over the `hours` added, and every target's `rounds_per_s` verify frames a second over them,
    taken in at its download price (0 on AWS and GCP), as many sent at the upload price its record holds, a vast
    host's or a GCP box's egress, and an AWS box's egress of as many. Each box is priced as a stage, which takes in
    one frame a round and sends one. A vast record without an upload price comes from a seed made before seeds
    recorded one, whose estimate left uploads out too, so they stay out; a GCP record without one is refused, since
    its seed priced that egress."""
    unpriced = [
        t.candidate.name for t in targets if t.deleted_utc is not None and t.candidate.usd_per_upload_gb is None
    ]
    if unpriced:
        reason = f"the seed records no egress price for {', '.join(unpriced)}, so the extension can't price the "
        reason += "frames sent; nothing was extended, and the run ends at its deadline"
        raise PreconditionError(reason)
    if (since := extensions.last_confirmed(run_dir)) is not None:
        prior = since.estimate_usd
    else:
        seed_guard_utc = fleet.guard_deadline(int(datetime.fromisoformat(seed.deadline_utc).timestamp()))
        kept = [
            t.candidate.usd_per_hour * (t.deleted_utc - seed_guard_utc) for t in targets if t.deleted_utc is not None
        ]
        prior = seed.estimate_usd + sum(kept) / 3600.0
    prior += extensions.added_usd(run_dir, since)
    taken_gb = seed.verify_bytes * rounds_per_s * 3600.0 * hours / 1e9
    egress = aws_prices.egress_usd(seed.verify_bytes * rounds_per_s, hours)
    added = [
        (t.candidate.usd_per_hour * hours if t.deleted_utc is None else 0.0)
        + t.candidate.usd_per_download_gb * taken_gb
        + (t.candidate.usd_per_upload_gb or 0.0) * taken_gb
        + (egress if provider_of(t.box_id) == aws.AWS else 0.0)
        for t in targets
    ]
    return prior + sum(added)


def _own_end(run_dir: Path, seed: Seed, targets: Sequence[Target], estimate: float, *, guard_utc: int) -> float:
    """The run's spend, `estimate` with each vast and AWS box priced to its own end (`ends`), in USD: each target to
    `guard_utc`, the instant the extension moves its guard to, while it may hold one of the ring's places, any other
    target to its release after choose, and every box the run no longer holds to now (`extensions.priced`). The
    extension's line keeps `estimate`, every box to its guard, which later steps add to."""
    boxes = extensions.priced(run_dir, seed, {t.candidate.label for t in targets}, guard_utc=guard_utc)
    return estimate - seed.ends().past_usd(boxes)


def _moved(
    target: Target, *, guard_utc: int, logs: Path, wait_s: float, poll_s: float, left_s: Callable[[], float]
) -> str | None:
    """Why the target's guard doesn't read back armed for `guard_utc` once asked to move there, None when it does: a
    vast box's on-start guard through its extension file, its word waited for up to `wait_s`, and never past the
    rental's deadline now, `left_s()` seconds away, and looked for `poll_s` apart, an AWS box's boot timer; its log
    under `logs`. A GCP box's guard isn't asked to move: GCP deletes it at the instant read back before any guard
    moved, which `_targets` held at or past `guard_utc`."""
    name, box = target.candidate.name, target.box
    if box is None:
        return None
    if isinstance(target.box_id, int):
        log = logs / f"{name}-guard.log"
        label = target.candidate.label
        word, detail = extend_guard(
            box,
            log,
            instance_id=target.box_id,
            label=label,
            later=guard_utc,
            left_s=left_s,
            wait_s=wait_s,
            poll_s=poll_s,
        )
        return None if word is Guard.ARMED else f"its guard is {word}: {detail}"
    # why: every provider call before this ended by the deadline (`Vast`'s and `Aws`'s bound), so `guard_utc`, at least
    # GUARD_GRACE_S past it, is beyond the timer's arming margin, and it is the cap the spend check held, so the script
    # is never refused here; on the box it refuses an instant earlier than the one the box holds, which reads back as
    # unconfirmed
    return aws.extend(box, guard_utc, cap_utc=guard_utc, log=logs / f"{name}-timer.log")


def _logged(run_dir: Path, line: Extension) -> None:
    """Append `line` to the extension log and flush the log and its folder's entry to the disk itself, so a power loss
    after this keeps it."""
    records.append(run_dir, extensions.EXTENSIONS, [line])
    flushed(run_dir / extensions.EXTENSIONS, run_dir)


def _iso(utc: float) -> str:
    """UTC epoch seconds as an ISO time."""
    return datetime.fromtimestamp(utc, UTC).isoformat()
