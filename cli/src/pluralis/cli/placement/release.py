"""`place release`: destroy every box a placement's run holds, or every one outside its chosen ring and spare, each
after its label reads back, and record what was held, kept, destroyed and not proven gone (release.json), with the
placement held for it when it runs as a command of its own. The steps around it and its usage are
`placement.command`'s.

A box a measuring step refuses (check, probe, survey) leaves the run at once through `refuse` and its reason stays in
that step's record, since no ring can seat it: a box the run still held would be measured again by the next step that
reads every box the run holds, and its new entry would stale every record made from the old one. A step refuses a box
only for a fault it pins on that box (`faults.pins`): a call that got no answer refuses its box only once a second try
fails on it beside boxes that answer (`faults.settle`), and a fault on most of the boxes at once refuses none.

The operator's lines at a stop are here too: the release notes each one and goes on (`release_noted`), and the stop
that ends any other step names the command that finishes what the step may have left (`step_stopped`), the one its
provider's failure names (`recovery`).
"""

import argparse
from collections.abc import Collection, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Final

from pluralis.cli.lines import PLACE_COMMAND, say
from pluralis.cli.placement import cloud, extend, fleet, grow, readings, records
from pluralis.cli.placement.seed_records import Seed
from pluralis.cli.provider import VAST
from pluralis.cli.provision import EXIT_BOX_LEFT, EXIT_FAIL, EXIT_PASS, checked_key, found_cli, held
from pluralis.cli.rental import rental_label
from pluralis.cli.vast import LIST_PAUSE_S, Vast, VastProvider


def release_step(
    args: argparse.Namespace, *, pause_s: float = LIST_PAUSE_S, pinned: records.Pinned | None = None
) -> int:
    """Destroy every instance the run holds, its ownership log joined with the listing, or every one outside the ring
    and its spare, but the candidates `--keep` names, each after its label is read back; record what the run held,
    kept, destroyed and has not proven gone, which exits 3 on each release until a destroy sees it gone. A `--keep`
    name of no candidate, a choice made without a box the run holds (`--unchosen`), as one made before an add is, or a
    record not at the digest a caller's `pinned` gives, is refused before any destroy. It runs past the rental's
    deadline too, each provider call bounded on its own, but under a caller's `pinned` each call and listing pause ends
    at the deadline that caller fixed. The seed's record is left as written."""
    checked_key()
    run_dir = args.run_dir.resolve()
    reading = records.Reading(run_dir, pinned=pinned)
    seed = reading.root(records.SEED, Seed)
    vast = Vast(cli=found_cli(args.vastai or seed.vastai), deadline=reading.deadline)
    names = set(args.keep)
    if unknown := sorted(names - {candidate.name for candidate in seed.candidates}):
        reading.refuse(f"--keep names {', '.join(unknown)}, no candidate of this run; nothing was released")
    if args.unchosen:
        chosen = reading.current(records.CHOICE, records.Choice, held=[c.name for c in readings.held(reading, seed)])
        names |= {*chosen.order, *([chosen.spare] if chosen.spare else [])}
    kept = [c for c in seed.candidates if c.name in names]
    keep = {c.instance_id: c.public_ip for c in kept if c.instance_id is not None}
    keep_labels = [c.label for c in kept if c.instance_id is None]
    holdings = fleet.Holdings(run_dir, rental_label(seed.owner, seed.purpose, seed.run))
    providers = {VAST: VastProvider(vast)} | cloud.releasing_providers(seed, reading.deadline, args)
    released = fleet.release(providers, holdings, keep=keep, keep_labels=keep_labels, pause_s=pause_s)
    record = records.Released(
        inputs=reading.inputs,
        utc=datetime.now(UTC).isoformat(),
        scope="unchosen" if args.unchosen else "all",
        held={records.box_key(box_id): label for box_id, label in released.held.items()},
        kept=list(released.kept),
        destroyed=list(released.destroyed),
        outstanding={records.box_key(box_id): why for box_id, why in released.outstanding.items()},
        left=dict(released.left),
    )
    records.write(run_dir, records.RELEASE, record)
    say(
        f"held {dict(released.held)}; kept {list(released.kept)}; destroyed {list(released.destroyed)}; "
        f"not proven gone {dict(released.outstanding)}"
    )
    fleet.say_left(released)
    return EXIT_BOX_LEFT if record.outstanding or record.left else EXIT_PASS


def release_all_but(run_dir: Path, kept: Collection[str], *, pause_s: float = LIST_PAUSE_S) -> int:
    """`release --all` of every box the run in `run_dir` holds but the candidates `kept` names, through the CLIs its
    seed recorded (`release_step`, its listings `pause_s` apart)."""
    # why: release's own options, as `place release --all --keep NAME ...` parses them, the CLIs left to the seed's
    asked = argparse.Namespace(run_dir=run_dir, all=True, unchosen=False, keep=sorted(kept), vastai=None)
    return release_step(asked, pause_s=pause_s)


def refuse(run_dir: Path, seed: Seed, refused: Mapping[str, str], *, pause_s: float = LIST_PAUSE_S) -> int:
    """Release at once each box of the run a step refused, `refused` naming each and why (`faults`), every other
    box the run holds kept (`release_all_but`), each with a line that says why it left, the placement held for it as
    `release_command` holds it; EXIT_PASS when none is refused, else the release's exit."""
    if not refused:
        return EXIT_PASS
    for name, why in sorted(refused.items()):
        say(f"{name}: released, {why}")
    with held(run_dir, command=extend.HOLDERS):
        labels = set(fleet.Holdings(run_dir, rental_label(seed.owner, seed.purpose, seed.run)).held().values())
        kept = [c.name for c in seed.candidates if c.label in labels and c.name not in refused]
        return release_all_but(run_dir, kept, pause_s=pause_s)


def release_command(args: argparse.Namespace, *, pause_s: float = LIST_PAUSE_S) -> int:
    """`release` as a command of its own (`placement.command.main`): the release (`release_step`, its listings
    `pause_s` apart) with the placement held for it, as `down`, the launcher, check and extend hold it while they act
    on its boxes (`provision.held`), so no destroy of it, nor the `gone` line that records one, falls between another
    command's read of the ownership log and what that command writes from that read, as `down`'s give-up does. A
    placement another command holds refuses the release, exit 2, before it reads a record or reaches a box."""
    with held(args.run_dir.resolve(), command=extend.HOLDERS):
        return release_step(args, pause_s=pause_s)


def release_noted(signum: int) -> None:
    """The operator's line for a stop the release notes and goes on past (`stops.releasing`)."""
    say(f"signal {signum} noted: the release runs on and ends every box it began on")


def place_step_noted(signum: int) -> None:
    """The operator's line for a stop after the first in any other step, which the first ends."""
    say(f"signal {signum} noted: the step already ends at the first stop")


# why: the steps that rent and release no box, so one that ends partway leaves none of its own
LEAVES_NO_BOX: Final = frozenset({"census", "burst", "choose", "trace", "qualify", "gate"})
# why: the steps that release each box they refuse at once, the rest of the pool kept (`refuse`, `release_all_but`)
REFUSING: Final = frozenset({"check", "probe", "survey"})


def recovery(step: str) -> str:
    """What finishes what `step` may have left when a provider's failure or the operator's stop ended it partway. Every
    step but the seed writes over or beside its last record, so its rerun finishes it, and a release of every box would
    end the pool the later steps measure: an add's rerun waits for each box it made before it rents more, and a
    check's, probe's or survey's releases each box it refuses with the rest kept. A seed's folder takes no second
    seed, so what a stopped seed rented is the release's."""
    if step in LEAVES_NO_BOX:
        return f"it rents and releases no box: run this {step} again"
    if step == "seed":
        return f"a box may exist: see seed.json, then {PLACE_COMMAND} release --run-dir DIR --all"
    if step == "add":
        return f"a box may exist: {grow.AGAIN}"
    why = ", which releases each box it refuses" if step in REFUSING else ""
    return f"a box may exist: run this {step} again{why}"


def step_stopped(step: str) -> int:
    """The operator's line once a stop ended `step`, any step but the release, and the step's exit status, 3, or 1 for
    the census, which runs before any box does: an extension's guards may have moved or not, so its line says a box
    may end at either deadline and names its rerun with the same hours; every other step's names what finishes what it
    may have left (`recovery`)."""
    ended = f"interrupted: {PLACE_COMMAND} {step} ended at a stop"
    if step == "extend":
        say(
            f"{ended}, so a box's guard may end it at the old deadline or the new one; run this extend again with the "
            "same --hours"
        )
        return EXIT_BOX_LEFT
    say(f"{ended}; {recovery(step)}")
    return EXIT_FAIL if step == "census" else EXIT_BOX_LEFT
