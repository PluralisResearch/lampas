"""The plan of a `reproduce` run before anything rents, as `up` plans its own (`up.plan_lines`). A run whose seed takes
no options (`options_of`) reads vast's listing, picks the area its seed rents in and prices the run through
`areas.plan`, with the preregistration's model and stages and every guard armed for the run's hours, a backstop: what
it's expected to bill at most counts the ring to the guard, and what it's expected to spend counts the run itself
(`serving_of`). It is refused before anything rents when no area seats the ring on vast. Its seed then rents the
plan's set from the plan's own read, with no cap, at most `--candidates` or twice the stages plus one (`seed_of`). An
operator's run, whose seed options place the ring, skips the plan and rents `--candidates`, under a cap only when its
seed options give one. Either kind then makes `up`'s last checks (`up.preflight`): the seed's words read by the
seed's own parser, the warning that the run can cost a lot, with the plan's figures when it has one, and the refusal of
a vast balance under what the plan expects the run to bill at most. The dry run of either makes every check its run
makes. Both check for live earlier runs and parts left to measure (`earlier`) before checking the seed (`checked`).
When a run would rent, its dry run names the command that starts it (`next_command`).

It takes `reproduce.Asked` as an annotation only, so `reproduce` imports this module one way, as `areas` imports
`pricing`.
"""

import contextlib
import os
import shlex
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from pluralis.cli import models, run_steps, runs
from pluralis.cli.accounts import Setup
from pluralis.cli.console import Lines
from pluralis.cli.names import command
from pluralis.cli.placement import areas
from pluralis.cli.placement.arguments import parse_arguments
from pluralis.cli.placement.pricing import Approved
from pluralis.cli.provision import EXIT_NOT_RENTED, EXIT_PASS
from pluralis.cli.record import Record, built_on, records_of, wall_hours
from pluralis.cli.run_steps import logged, told
from pluralis.cli.runs import PLACE
from pluralis.cli.up import Said, planned_run, planned_words, preflight
from pluralis.cli.waits import timings

if TYPE_CHECKING:
    from pluralis.cli.prereg import PartAsked
    from pluralis.cli.reproduce import Asked


def live(run_dir: Path, prereg: Path) -> str | None:
    """The refusal of a rerun of the preregistration at `prereg` while its earlier run in `run_dir` is live, None once
    that run has ended. A run is live while a command holds its lock (`runs.locked`), the run's own until it ends
    however it ends, and while its ownership log holds a box no destroy has proven gone (`runs.held`), whatever its
    command is doing, as `down` reads it: a run that ended at exit 3 keeping a box, or whose command was killed, still
    bills for that box until `down` of the run ends it."""
    with runs.locked(run_dir, wait_s=0.0) as taken:
        held = len(runs.held(run_dir)) if taken else 0
    if not taken:
        return f"refused: the run {run_dir.name} still measures {prereg}; rerun once it has ended"
    if not held:
        return None
    boxes = "1 box" if held == 1 else f"{held} boxes"
    ends = f"{command()} down {run_dir.name}"
    return f"refused: the run {run_dir.name} of {prereg} still holds {boxes}; end it with {ends}, then rerun"


@dataclass(frozen=True, slots=True, kw_only=True)
class Earlier:
    """The record the run builds on and its folder, with the requested parts split by what that record measured."""

    folder: Path | None
    record: Record | None
    pending: list["PartAsked"]
    skipped: list["PartAsked"]


def earlier(root: Path, asked: "Asked") -> Earlier | str:
    """Refuse while any matching run is live. Otherwise use the newest record unless judged (`record.built_on`)
    to find which requested parts still need a ring."""
    published = None if asked.against is None else asked.against.published
    found = records_of(root, asked.read.sha256, published)
    for folder, _ in found:
        if (refused := live(folder, asked.read.path)) is not None:
            return refused
    folder, record = built_on(found) or (None, None)
    pending, skipped = asked.pending_parts(record)
    return Earlier(folder=folder, record=record, pending=pending, skipped=skipped)


def options_of(asked: "Asked") -> tuple[str, ...]:
    """The seed options the run's seed takes, which place its ring as an operator says: the preregistration's own but
    for a published record's rerun, a user's run of it, then those after `--`."""
    own = asked.read.prereg.seed_options if asked.against is None else ()
    return (*own, *asked.seed_options)


def seed_of(run_dir: Path, asked: "Asked", setup: Setup, *, planned: areas.Planned | None = None) -> list[str]:
    """The seed's words for the run in `run_dir`: `run_steps.seed_words` labelled with the preregistration's name,
    with no cap and every guard armed for the run's hours, renting the set of the area `planned` chose,
    else `--candidates`; with no seed options, the plan's words (`up.planned_words`); then the transport, the
    preregistration, which a GCP box rents under, but for a published record's rerun, and the seed options
    (`options_of`)."""
    prereg = asked.read.prereg
    chosen = planned.chosen if planned else None
    words = run_steps.seed_words(
        run_dir / PLACE,
        owner=setup.owner,
        purpose=prereg.name,
        hours=asked.hours,
        model=prereg.model,
        shape=asked.shape,
        pool=len(chosen.picks) if chosen else asked.candidates,
    )
    options = options_of(asked)
    words += [] if options else planned_words(asked.shape, planned)
    ours = ["--prereg", str(asked.read.path.resolve())] if asked.against is None else []
    return [*words, "--transport", prereg.transport, *ours, *options]


def plan_lines(
    asked: "Asked", setup: Setup, *, run_dir: Path | None, sources: areas.Sources
) -> tuple[Said, int | None, areas.Planned]:
    """The plan of a run whose seed takes no options (`up.planned_run`), with its records under `run_dir`, None for a
    dry run: the preregistration's model, which its plan line names with no default mark, the seed's words, every
    guard armed for the run's hours, the modelled setup time (`run_steps.modelled_setup_hours`) and what the run's
    expected spend counts after it (`serving_of`)."""
    words = seed_of(Path(run_dir or "."), asked, setup)
    setup_h = run_steps.modelled_setup_hours(timings(sources.timings))
    run = areas.Run(
        model=asked.read.prereg.model,
        shape=asked.shape,
        setup=setup,
        args=parse_arguments(["seed", *words]),
        setup_hours=setup_h,
        serving=serving_of(asked, setup_h),
        run_dir=run_dir,
        default=False,
    )
    return planned_run(run, sources)


def serving_of(asked: "Asked", setup_h: float) -> float | Approved:
    """What the run's expected spend counts once it has placed and loaded in `setup_h`, from the run itself and never
    from its guard, which only a dead session reaches: a published record's rerun serves the record's own wall time
    (`record.wall_hours`) less that, and a preregistration's run, which holds no hours its parts serve, expects the
    spend the preregistration approves."""
    if asked.against is None:
        return Approved(asked.read.prereg.expected_usd)
    return max(wall_hours(asked.against.record) - setup_h, 0.0)


def next_command(asked: "Asked") -> str:
    """The command that runs `asked`, which reads back as the run the dry run checked: its record's name as given, or
    its preregistration's path, with `./` before every relative path so it parses as a path even when its first
    component starts with a dash or its name has no suffix; with the user's other
    options, a preregistration's with the hours its guards are armed for, and an operator's seed options after `--`."""
    path = asked.read.path
    relative = asked.against is None and not path.is_absolute()
    words = [command(), "reproduce", f"./{path}" if relative else str(path)]
    words += ["--hours", f"{asked.hours:g}"] if asked.against is None else []
    words += [] if asked.candidates is None else ["--candidates", str(asked.candidates)]
    words += [] if asked.store == models.engine().public_store else ["--store", asked.store]
    words += [word for part in asked.parts for word in ("--part", part)]
    words += ["--", *asked.seed_options] if asked.seed_options else []
    return shlex.join(words)


@dataclass(frozen=True, slots=True, kw_only=True)
class Seeded:
    """A run's seed: its words, and the plan's price in USD/h for the pool they rent, None without a plan."""

    words: list[str]
    usd_per_hour: float | None


def checked(
    asked: "Asked", setup: Setup, *, run_dir: Path | None, sources: areas.Sources
) -> tuple[Said, int | None, list[str], areas.Planned | None]:
    """Every check the run of `asked` in `run_dir` makes before it rents, None for a dry run, which makes them all: the
    plan when its seed takes no options (`plan_lines`), then the seed's words (`seed_of`) through the last checks
    (`up.preflight`). The lines, the exit status when the run ends here, None when it may rent, the seed's words and
    the plan, None for a run whose seed options place its ring."""
    said: Said = []
    planned = None
    if not options_of(asked):
        said, status, planned = plan_lines(asked, setup, run_dir=run_dir, sources=sources)
        if status is not None:
            return said, status, [], planned
    words = seed_of(Path(run_dir or "."), asked, setup, planned=planned)
    last, status = preflight(words, planned, setup)
    return [*said, *last], status, words, planned


def seeded(lines: Lines, run_dir: Path, asked: "Asked", setup: Setup, sources: areas.Sources) -> Seeded | int:
    """The seed for the run in `run_dir`, after the lines of every check it makes before it rents (`checked`); their
    exit status instead when one ends the run before anything rents."""
    said, status, words, planned = checked(asked, setup, run_dir=run_dir, sources=sources)
    if planned is not None:
        logged(lines, planned.logged)
    told(lines, said)
    if status is not None:
        return status
    return Seeded(words=words, usd_per_hour=planned.chosen.usd_per_hour if planned and planned.chosen else None)


def dry_run(
    asked: "Asked", setup: Setup, *, root: Path | None = None, sources: areas.Sources | None = None
) -> tuple[Said, int]:
    """The lines and status of `reproduce --dry-run` after setup. Check earlier runs under `root` first, ending
    here if one is live or all requested parts are measured. Otherwise check the seed with its output captured
    and name the command that starts the run once it may rent."""
    prior = earlier(root or runs.root(), asked)
    if isinstance(prior, str):
        return [("", prior)], EXIT_NOT_RENTED
    if not prior.pending:
        return [("measure", "all requested parts are already measured")], EXIT_PASS
    with open(os.devnull, "w", encoding="utf-8") as dropped, contextlib.redirect_stdout(dropped):
        said, status, _, _ = checked(asked, setup, run_dir=None, sources=sources or areas.Sources())
    if status is not None:
        return said, status
    return [*said, ("next", next_command(asked))], EXIT_PASS
