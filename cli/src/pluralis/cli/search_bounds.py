"""The bounds a run's search for a ring keeps once an add falls short of seating it (`run_steps.placed`): it rents what
the pool still lacks, as that add's own next step names it (`grow.shortfall`), only while the machines it has rented
with those stay within the most it rents, `--candidates` or twice the stages plus one (`run_steps.pool_of`), and its
spend stays within its stop, one hour of the ring's price. A run whose seed was given a cap, `--max-usd` as its
expected spend, has the add refuse before it rents past it (`grow`), so a search that reaches it ends as one whose add
rented no more; a run with none, as every user's run is, is bound by the most it rents and its stop alone. Each ending
is a refusal its run command words (`refusals.Reason.SHORT`, `run_said.ended_at`).

The stop is checked before the next wave rents, at the spend that wave would reach by its choice, which releases the
machines outside the ring: the spend so far (`costs.billed`), then every machine held and the wave's own at their
hourly prices for the wave's rental, check, probe, burst and choice, each its median in our runs (`waits.timings`).
The ring isn't chosen yet, so its price is its stages at the mean hourly price of every machine the search rented.
"""

import statistics
from pathlib import Path
from typing import Final

from msgspec import structs

from pluralis.cli import costs
from pluralis.cli.placement import grow, records
from pluralis.cli.placement.refusals import Reason, Refusal
from pluralis.cli.placement.seed_records import Seed
from pluralis.cli.waits import Planned, timings

# units: hours of the ring's price a search spends at most before it stops renting
STOP_HOURS: Final = 1.0
# why: the steps a wave takes from its rental to its choice, whose medians time how long every machine held bills
# before the choice; the seed's rental stands in for the add's, which rents and waits as the seed does
WAVE: Final = ("seed", "check", "probe", "burst", "choose")


def bounded(place_dir: Path, rentals: int) -> tuple[int, Refusal | None]:
    """The machines the placement in `place_dir` still lacks to seat its ring, and why its search ends instead of
    renting them, None while it may: the machines it has rented with them would pass `rentals`, the most it rents; or
    the spend the next wave would reach by its choice passes STOP_HOURS of the ring's price (the module's)."""
    seed = records.read(place_dir, records.SEED, Seed)
    lacked = short_of(place_dir)
    short = lacked.short or 0
    prices = [c.usd_per_hour for c in seed.candidates if c.instance_id is not None]
    if len(prices) + short > rentals:
        return short, structs.replace(lacked, rentals=rentals)
    price = statistics.fmean(prices)
    billed = costs.billed(place_dir, costs.now_utc())
    wave_h = sum(Planned(step=step).p50_s(timings()) for step in WAVE) / costs.SECONDS_PER_HOUR
    stop_usd = STOP_HOURS * seed.stages * price
    if billed.spent_usd + (billed.usd_per_hour + short * price) * wave_h > stop_usd:
        return short, structs.replace(lacked, stop_usd=stop_usd)
    return short, None


def short_of(place_dir: Path) -> Refusal:
    """Why the search of the placement in `place_dir` ends once the machines that answer are short of its ring and it
    rented and started no more, as when an add after a short one is refused before it rents: the ring's stages and the
    machines it still lacks (`grow.shortfall`), with no bound of the module's."""
    seed = records.read(place_dir, records.SEED, Seed)
    return Refusal(reason=Reason.SHORT, step="add", stages=seed.stages, short=grow.shortfall(place_dir))
