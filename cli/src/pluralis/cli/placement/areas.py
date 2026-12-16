"""The plan before anything rents: where vast can seat a user's ring, the area its seed rents in and what the run can
bill. A user's run rents on vast alone, so the plan seats the ring from vast's listing alone. A dry run's first line
names the model, the default when the user named none, and a ring of more stages than the default model's says vast
seats it less often (`harder`); then each area's line and the price. A real run, whose `run` line names the model,
shows the warnings, one line for the chosen area's machines and the price, and keeps the rest in its log (`PlanLines`).

1. The listing, through the seed's own search and offer rule (`fleet.search`, `fleet.passed`), its words parsed by
   its own parser with no cap, so the plan judges what the seed would rent, at the run's deadline for both of the
   card's editions, and one origin lookup over the passing offers' listed addresses (`origin.lookup`).
2. The areas: each listing's place (`places.place_of`); the places joined by hops predicted at most the seed's mean
   bar (`modelled_ring.joined`, `choice.Bar`); and inside each, the places of its shortest modelled ring over every
   site an offer passes on there within the seed's bar, its mean and its hop ceiling (`modelled_ring.ring`). A hop's
   round trip comes from the placement history, the starter file the wheel ships with the user's own lines from the
   command's state folder over it (`history.read`): the two sites' own measured median, else the line through
   distance, or the median of their two networks' measured pairs where that is higher. Only a ring's own hops are
   held to the bar, so two places its hops don't join may sit further apart.
3. Each area judged as the census judges a location set (`census.census_of`), counting up to the pool, down to the
   fewest sites that seat the ring (`sites.fewest_sites`), with no cap, its set the cheapest that seats the most stages
   its passing offers seat (`modelled_ring.Seating`): kept when its set seats a modelled ring of the stages within the
   bar, each hop between two networks (`lap_ms`), a short pool when that set holds fewer than the pool.
4. The kept areas ranked by that ring's modelled lap, then the set's USD an hour, less any a wider area covers with no
   longer a lap (`covers`), which would only shorten the pool. The lap counts latency alone, and `choose` still
   measures the real one. With no area kept, the plan refuses, naming the most stages vast seats and the bar, which
   `up --mean-hop-ms` raises (`refusal`).
5. The price, from `pricing.priced`: at most is the ring's stages to their guard and every other candidate to its
   release after choose, with each one's transfers as the seed bounds them (`offer_sets.own_end_usd`), and the minute
   pulls; expected counts the run's own time, not its guard's: every candidate for the setup hours, then the stages
   for the hours it serves, or the spend its preregistration approves. `up` and `reproduce` warn of the spend expected
   and the worst case, every candidate to its guard, before anything rents, and that any machine rented beyond the
   plan's set, a fill or one in place of a machine refused, costs extra (`pricing.warning_line`).

A real run writes its read as parsed, the origins it looked up and the plan's record under its folder (AREA_DIR), and
its seed takes the read as `--listing` and the origins as `--origins`, so it rents from the read the plan priced
(`census.searched`) the set the plan chose (`modelled_ring.seed_admits`); a dry run writes nothing.
"""

import argparse
import math
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Final

import msgspec

from pluralis.cli import models, names
from pluralis.cli.accounts import Setup
from pluralis.cli.deadline import Deadline
from pluralis.cli.placement import census, choice, fleet, history, modelled_ring, origin, places, records, sites
from pluralis.cli.placement.history import History
from pluralis.cli.placement.modelled_ring import location_sets
from pluralis.cli.placement.offer_sets import Pick, SeedRefusedError
from pluralis.cli.placement.places import Place
from pluralis.cli.placement.pricing import Approved, Price, price_line, priced
from pluralis.cli.provider import ProviderError
from pluralis.cli.provision import found_cli
from pluralis.cli.rental import PreconditionError
from pluralis.cli.up_inputs import Shape
from pluralis.cli.vast import Vast
from pluralis.cli.waits import TIMINGS_FILE

# why: the areas a plan shows, best first, as the CLI UX proposal's table does
SHOWN: Final = 5
# units: ms two laps may differ by and count as one, the summing order of one ring's hops aside
LAP_EPSILON_MS: Final = 1e-6
AREA_DIR: Final = "area"
AREA_FILE: Final = f"{AREA_DIR}/area.json"
LISTING_FILE: Final = f"{AREA_DIR}/listing.json"
ORIGINS_FILE: Final = f"{AREA_DIR}/origins.json"


def counted(n: int, word: str) -> str:
    """`n` of `word`, its plural past one."""
    return f"{n} {word}" if n == 1 else f"{n} {word.removesuffix('x')}{'xes' if word.endswith('x') else 's'}"


@dataclass(frozen=True, slots=True, kw_only=True)
class Sources:
    """Where the plan reads what can't run on this machine, Team Cymru's bulk whois, and the step times it prices a
    run's setup by, the timings table that ships with the CLI (`waits.TIMINGS_FILE`)."""

    whois: tuple[str, int] = (origin.WHOIS_HOST, origin.WHOIS_PORT)
    timings: Path = TIMINGS_FILE


@dataclass(frozen=True, slots=True, kw_only=True)
class Area:
    """An area and its vast set: its listings' locations and their places; how many offers the rule passes there; the
    census of its set and the set's picks, one a cluster; the modelled lap, infinite while
    the ring doesn't close; and the most stages, up to the ring's, a ring over every offer passing there seats
    (`Seating.most`), which the set is chosen to seat."""

    locations: tuple[str, ...]
    places: tuple[Place, ...]
    passing: int
    census: census.CensusSet
    picks: tuple[Pick, ...]
    lap_ms: float = math.inf
    ring: int = 0

    @property
    def name(self) -> str:
        """The area's places in the user's words, listed as a sentence lists them."""
        names = sorted({place.name for place in self.places})
        return names[0] if len(names) == 1 else f"{', '.join(names[:-1])} and {names[-1]}"

    @property
    def usd_per_hour(self) -> float:
        """The vast set's USD an hour."""
        return self.census.usd_per_hour


@dataclass(frozen=True, slots=True, kw_only=True)
class Planned:
    """The plan: its lines, each a step line's word and text or, with no word, a refusal's or a failure's one line;
    the area vast seats the ring in, with the read the seed rents from and the origins it chooses by when they were
    written and its price, None when the plan refused or failed; and the lines a real run keeps in its log alone, the
    model's, every area's and the short pool's, which a dry run shows among its lines."""

    said: list[tuple[str, str]]
    chosen: Area | None = None
    listing: Path | None = None
    origins: Path | None = None
    price: Price | None = None
    logged: list[tuple[str, str]] = field(default_factory=list[tuple[str, str]])


class AreaRow(msgspec.Struct, frozen=True, kw_only=True):
    """One area the plan judged: its locations, the offers passing there, its set by offer id at its USD an hour, the
    most stages its offers seat with each hop within the bar between two networks, why vast doesn't seat
    it, and its modelled lap in ms, None when it doesn't close."""

    locations: list[str]
    passing: int
    offers: list[int]
    usd_per_hour: float
    ring: int
    problems: list[str]
    lap_ms: float | None


class AreaRecord(msgspec.Struct, frozen=True, kw_only=True):
    """The plan's record: when it read, the model, its stages and pool, the GPU names, the setup and serving hours its
    expected spend counts, the serving None when its preregistration approves that spend, how many offers the search
    listed and the rule passed, how many each refusal passed over, the passing offers whose place no table holds by
    location, the area chosen first and the rest after it, whether one is chosen, and its price, None when none is."""

    utc: str
    model: str
    stages: int
    pool: int
    gpu_names: list[str]
    setup_hours: float
    serving_hours: float | None
    listed: int
    passed: int
    refused: dict[str, int]
    unplaced: dict[str, int]
    areas: list[AreaRow]
    chosen: bool
    expected_usd: float | None
    at_most_usd: float | None


@dataclass(frozen=True, slots=True, kw_only=True)
class Run:
    """What the plan is for: the model's id, its ring's shape, the setup it rents under, the seed's words parsed,
    whose `--hours` every guard is armed for, and the run's own time apart from that guard, which its expected spend
    counts: the hours it takes to place and load, then the hours it serves, or the spend its preregistration approves
    for a run that holds no hours its parts serve (`pricing.Approved`); the folder its records go in, None for a dry
    run; whether the user named no model, so the run serves the default (`models.DEFAULT`); and whether the user sets
    the mean bar (`up --mean-hop-ms`), which a refusal then offers, where a rerun holds its record's."""

    model: str
    shape: Shape
    setup: Setup
    args: argparse.Namespace
    setup_hours: float
    serving: float | Approved
    run_dir: Path | None
    default: bool
    mean_option: bool = False


def plan(run: Run, sources: Sources) -> Planned:
    """The plan for `run`, reading through `sources`: for a dry run, its first line led by the model's name, then for
    a bar other than the decided one the line that names it, each area's line and the price; a real run keeps the
    model's and the areas' lines in its log alone (`Planned.logged`), since its `run` line names the model, and names
    its machines in their place (`machines_line`). A read that fails is its one `failed:` line."""
    dry = "; nothing is rented by --dry-run" if run.run_dir is None else ""
    name = f"{models.name_of(run.model)}{', the default' if run.default else ''}"
    stages = f"{name}: {run.shape.stages} stages on {run.shape.card} cards, owner {run.setup.owner}{dry}"
    bar = choice.Bar.of(run.args)
    held = [] if bar == choice.DEFAULT_BAR else [("plan", f"the ring is held to {bar}")]
    lines = PlanLines(head=[("plan", stages)], warned=[*harder(run.shape), *held])
    try:  # boundary: vast's listing; a read that fails is the plan's one line
        return judged(run, sources, lines)
    except (ProviderError, PreconditionError, SeedRefusedError) as error:
        reason = str(error).removeprefix("refused: ")
        failed = ("", f"failed: {reason}" + ("" if ";" in reason else "; rerun later"))
        said, logged = lines.of(run, [failed])
        return Planned(said=said, logged=logged)


type Line = tuple[str, str]


@dataclass(frozen=True, slots=True, kw_only=True)
class PlanLines:
    """A plan's lines as it builds them: the model's line, the warnings every run shows, and each area's line and the
    short pool's, which a real run keeps in its log alone."""

    head: list[Line]
    warned: list[Line]
    detail: list[Line] = field(default_factory=list[Line])

    def of(self, run: Run, ending: Sequence[Line], machines: Line | None = None) -> tuple[list[Line], list[Line]]:
        """The lines a plan for `run` shows and those it keeps in its log alone, `ending` last: a dry run shows them
        all, a real run its warnings, the line naming its `machines` when the plan chose an area, and `ending`."""
        if run.run_dir is None:
            return [*self.head, *self.warned, *self.detail, *ending], []
        return [*self.warned, *([machines] if machines else []), *ending], [*self.head, *self.detail]


def machines_line(area: Area, shape: Shape) -> Line:
    """The plan's line naming the machines a ring of `shape` takes in `area`: how many, each with one card of the
    ring's, and where vast lists them."""
    return ("plan", f"{counted(shape.stages, 'machine')} with one {shape.card} each, rented on vast in {area.name}")


def harder(shape: Shape) -> list[tuple[str, str]]:
    """The line that says vast lists the ring's cards close together less often than the default model's, for a ring
    of more stages than its (`models.stages`); none for a ring of as many or fewer."""
    fewest = models.stages(models.DEFAULT)
    if shape.stages <= fewest:
        return []
    cards = f"{shape.stages} {shape.card} cards close together"
    return [("plan", f"harder to set up: vast lists {cards} less often than {models.DEFAULT}'s {fewest}")]


def judged(run: Run, sources: Sources, lines: PlanLines) -> Planned:
    """Steps 1 to 5 of the plan, its lines after those `lines` holds, and its records written for a real run."""
    args, deadline, bar = run.args, Deadline.after(run.args.hours), choice.Bar.of(run.args)
    search = fleet.search(args, Vast(cli=found_cli(str(args.vastai)), deadline=deadline), deadline)
    picks, refused = fleet.passed(search.offers, search.rule)
    origins = origin.lookup([pick.listed_ip for pick in picks], server=sources.whois)
    if picks and not any(isinstance(found, origin.Origin) for found in origins.values()):
        why = next(iter(origins.values()))
        said, logged = lines.of(run, [("", f"failed: no listed address has an origin AS ({why}); rerun later")])
        return Planned(said=said, logged=logged)
    located = {loc: found for loc in {p.offer.location for p in picks} if (found := places.place_of(loc))}
    fewest = sites.fewest_sites(args.stages)
    terms = census.Terms(
        count=args.count,
        fewest=fewest,
        stages=args.stages,
        alternate=False,
        rule=search.rule,
        max_usd=None,
    )
    known = history.read(names.state_dir())
    groups = location_sets(picks, origins, located, terms, bar, known)
    areas = [area_of(group, picks, terms, origins, located, bar, known) for group in groups]
    kept = sorted((a for a in areas if not a.census.problems), key=lambda a: (a.lap_ms, a.usd_per_hour, a.name))
    shown = [area for area in kept if not any(covers(other, area) for other in kept)]
    chosen = shown[0] if shown else None
    price = priced(chosen, search.rule, run) if chosen else None
    lines.detail.extend(("area", area_line(a, chosen=a is chosen)) for a in shown[:SHOWN])
    if chosen and price:
        lines.detail.extend(short_pool(chosen, args))
        said, logged = lines.of(run, [("price", price_line(price, run))], machines_line(chosen, run.shape))
    else:
        said, logged = lines.of(run, [("", refusal(areas, run))])
    listing = looked_up = None
    if run.run_dir is not None:
        listing = records.write(run.run_dir, LISTING_FILE, search.offers)
        looked_up = records.write(run.run_dir, ORIGINS_FILE, sorted(origins.items()))
        unplaced = Counter(p.offer.location for p in picks if p.offer.location not in located)
        record = AreaRecord(
            utc=datetime.now(UTC).isoformat(),
            model=run.model,
            stages=args.stages,
            pool=args.count,
            gpu_names=list(args.gpu),
            setup_hours=run.setup_hours,
            serving_hours=None if isinstance(run.serving, Approved) else run.serving,
            listed=len(search.offers),
            passed=len(picks),
            refused=refused,
            unplaced=dict(unplaced),
            areas=[row(a) for a in ([chosen] if chosen else []) + [a for a in areas if a is not chosen]],
            chosen=chosen is not None,
            expected_usd=round(price.expected, 2) if price else None,
            at_most_usd=round(price.at_most, 2) if price else None,
        )
        records.write(run.run_dir, AREA_FILE, record)
    return Planned(said=said, chosen=chosen, listing=listing, origins=looked_up, price=price, logged=logged)


def area_of(
    locations: tuple[str, ...],
    picks: Sequence[Pick],
    terms: census.Terms,
    origins: Mapping[str, origin.Origin | str],
    located: Mapping[str, Place],
    bar: choice.Bar,
    known: History,
) -> Area:
    """An area's census (`census.census_of`), its set chosen to seat the most stages every offer passing there seats
    within `bar` (`Seating.admitting`), its hops predicted from `known`, and its lap when its set's sites seat a
    modelled ring of the stages (`Seating.lap_ms`), else those most stages and why it falls short."""
    seating = modelled_ring.Seating.of(picks, locations, origins, located, bar, known)
    most = seating.most(terms.stages)
    judged_set = census.census_of(picks, locations, terms, origins, seating.admitting(most))
    chosen = tuple(pick for pick in picks if pick.offer.offer_id in judged_set.offers)
    area = Area(
        locations=locations,
        places=tuple(located[loc] for loc in locations),
        passing=sum(judged_set.passed.values()),
        census=judged_set,
        picks=chosen,
    )
    if not judged_set.problems and math.isfinite(lap := seating.lap_ms(chosen, terms.stages, seating.clusters)):
        return replace(area, lap_ms=lap, ring=terms.stages)
    area = replace(area, ring=most)
    if judged_set.problems:
        return area
    short = f"no ring of {terms.stages}, each hop between two hosts and two networks, keeps {bar}"
    return replace(area, census=msgspec.structs.replace(judged_set, problems=[short]))


def covers(wider: Area, area: Area) -> bool:
    """Whether `wider` holds every place of `area` and more with no longer a lap, so `area` would seat the same ring or
    a longer one with a shorter pool."""
    return set(area.locations) < set(wider.locations) and wider.lap_ms <= area.lap_ms + LAP_EPSILON_MS


def area_line(area: Area, *, chosen: bool) -> str:
    """An area's line: vast's offers and set, its modelled lap and its USD an hour, and whether it's chosen."""
    hosts = f"{counted(area.passing, 'offer')} on {counted(len({pick.offer.host_id for pick in area.picks}), 'host')}"
    lap = f"modelled lap {area.lap_ms:.1f} ms, {area.usd_per_hour:.2f} USD/h"
    return f"{area.name}: {hosts}, {lap}, seats the ring on vast alone{', chosen' if chosen else ''}"


def short_pool(area: Area, args: argparse.Namespace) -> list[tuple[str, str]]:
    """The line that says the chosen set holds fewer candidates than the pool: how many failed checks the run survives,
    and that the user needn't act, only rerun if the run ends; none when it fills the pool."""
    pool, stages = len(area.picks), args.stages
    if pool >= args.count:
        return []
    spare, fits = pool - stages, f"only {counted(pool, 'machine')} fit here"
    means = (
        f"{fits}, the ring's {stages}, so the run ends if one fails its check"
        if spare == 0
        else f"{fits} for the ring's {stages}, so the run goes on if {spare} "
        f"{'fails its check' if spare == 1 else 'fail their checks'} and ends if {spare + 1} do"
    )
    return [("plan", f"{means}; no need to act, and if it ends, rerun later")]


def refusal(areas: Sequence[Area], run: Run) -> str:
    """Why no area seats the ring on vast: the largest ring any area's passing offers seat with each hop within the
    bar between two networks, which that area's set seats (`Area.ring`), short of the model's stages; and, where the
    user sets the mean bar, that a higher one may seat it."""
    seated = max((a.ring for a in areas), default=0)
    hosts = f"vast's {run.shape.card} hosts seat at most {counted(seated, 'stage')} within {choice.Bar.of(run.args)}"
    again = "try later, or raise the mean with --mean-hop-ms" if run.mean_option else "try later"
    return f"refused: {hosts}, and {run.model} needs {run.shape.stages} stages; {again}"


def row(area: Area) -> AreaRow:
    """An area as the plan's record keeps it."""
    return AreaRow(
        locations=list(area.locations),
        passing=area.passing,
        offers=[pick.offer.offer_id for pick in area.picks],
        usd_per_hour=round(area.usd_per_hour, 6),
        ring=area.ring,
        problems=area.census.problems,
        lap_ms=round(area.lap_ms, 3) if math.isfinite(area.lap_ms) else None,
    )
