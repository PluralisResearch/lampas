"""The seed's hunt for named vast machines (`place seed --machine`). Each look reads the offers of every machine in the
hunt, which rents nothing, and the first machine, in the order the operator named them, with an offer of the seed's GPU
count that the seed's offer rule passes, its GPU name and its host's reliability aside, ends the hunt: the seed then
rents that offer first, as c1, beside the other candidates. Each machine joins the hunt at its own offset from the
start (`ID@S`), the looks come LOOK_S apart on a fixed schedule from the start, the last at the hunt's end, and every
look goes to the run's hunt log (`records.HUNT`) before the next, so the run keeps what each machine offered while the
hunt waited.

Precedent: the QUIC link-loss prechecks' `ql2.py hunt`, which read machine 150468's offers every 15 s, after its first
30 minutes 150468's, 150040's and 150436's in that order, and rented the first rentable 1-GPU offer. Changed: the order
and the offsets are the operator's, an offer passes the seed's whole offer rule but the GPU name and the reliability
floor, since naming the machine names its card and takes its host as it is, and the looks are recorded. Kept: a look
whose search fails says so and the next look asks again, since a search rents nothing and the hunt's own bound ends it.
"""

import argparse
import math
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import Final, NamedTuple, Protocol, cast

from pluralis.cli import stops
from pluralis.cli.console import clock_time
from pluralis.cli.deadline import Clock, Deadline, SystemClock
from pluralis.cli.lines import PLACE_COMMAND, say
from pluralis.cli.placement import records, seed_records
from pluralis.cli.placement.fleet import named_verdict
from pluralis.cli.placement.offer_sets import Pick
from pluralis.cli.placement.seed_records import HuntOffer
from pluralis.cli.provision import POLL_S
from pluralis.cli.quantities import MAX_HOURS, positive_finite
from pluralis.cli.rental import OfferRule, parse_offer
from pluralis.cli.vast import Vast, VastError

# units: seconds between looks, the POLL_S every wait on the provider asks it at, and the prechecks' hunt's 15 s
LOOK_S: Final = POLL_S
# why: a machine lists a few offers for each GPU count it rents out, one per card model it holds; the prechecks' hunt
# read 20, and snapshot 4's Dallas machines listed 2 to 5
MACHINE_OFFERS: Final = 20
# why: `--machine`'s form, a vast machine id above zero in ASCII digits, then after `@` the seconds after the hunt's
# start at which it joins, SECONDS's form; and `--machine-wait-s`'s, digits with an optional fraction, so no sign,
# exponent, NaN or infinity can pass and argparse never names a parser in its refusal
SECONDS: Final = r"[0-9]+(?:\.[0-9]+)?"
WANTED: Final = re.compile(rf"([1-9][0-9]*)(?:@({SECONDS}))?", re.ASCII)
WAIT: Final = re.compile(SECONDS, re.ASCII)


class HuntClock(Clock, Protocol):
    """The clock the hunt reads, a command's wall and monotonic readings (`Clock`), and waits on between its looks."""

    def sleep(self, seconds: float) -> None:
        """Wait `seconds` on the monotonic clock."""
        ...


class SystemHuntClock(SystemClock):
    """The system's clocks (`SystemClock`), and `time.sleep` to wait on them."""

    def sleep(self, seconds: float) -> None:
        """Wait `seconds` on the operating system's monotonic clock."""
        stops.pause(seconds)


SYSTEM_CLOCK: Final[HuntClock] = SystemHuntClock()


@dataclass(frozen=True, slots=True, kw_only=True)
class Wanted:
    """A vast machine the hunt looks for, and the seconds after the hunt's start at which it joins the hunt."""

    machine: int
    joins_s: float = 0.0


def wanted(text: str) -> Wanted:
    """`--machine` as argparse's type, in WANTED's form: a vast machine id, an integer above zero, then after `@` the
    seconds from the hunt's start at which the machine joins it, 0 when none is given; refused at parse otherwise."""
    if (match := WANTED.fullmatch(text)) is None:
        message = (
            f"{text!r} names no vast machine and time; give the machine's id as ID, or ID@SECONDS for the seconds "
            "after the hunt starts that it joins"
        )
        raise argparse.ArgumentTypeError(message)
    machine, joins = match.groups()
    return Wanted(machine=int(machine), joins_s=float(joins or 0))


def hunt_wait(text: str) -> float:
    """`--machine-wait-s` as argparse's type: a finite number of seconds above zero (`positive_finite`), at most
    MAX_HOURS, the longest the tools let a box with a GPU run, so no hunt outwaits any rental it could start; refused
    at parse otherwise."""
    if WAIT.fullmatch(text) is None:
        message = f"{text!r} names no number of seconds; give the longest the hunt may wait, such as 7200"
        raise argparse.ArgumentTypeError(message)
    seconds = positive_finite(text)
    if seconds > MAX_HOURS * 3600.0:
        longest = f"{MAX_HOURS:g} hours, the longest a box with a GPU runs"
        message = f"{text!r} s is more than {longest}; wait {MAX_HOURS:g} h or less"
        raise argparse.ArgumentTypeError(message)
    return seconds


class Terms(NamedTuple):
    """A rental's terms fixed at one instant: its deadline, the later instant its boxes' guards end them, and the
    offer rule priced to that instant, which also holds each host's rental of the machine to it."""

    deadline: Deadline
    guarded: Deadline
    rule: OfferRule


@dataclass(frozen=True, slots=True, kw_only=True)
class Found:
    """The offer the hunt found, and the terms of the look that found it, which the seed rents under."""

    terms: Terms
    pick: Pick


def _search(vast: Vast, machine: int, disk_gb: float) -> list[object] | str:
    """The machine's offers as the provider lists them, rentable or not, with `disk_gb` of disk priced in, or why its
    search failed."""
    query = f"machine_id={machine} verified=any rentable=any rented=any"
    try:  # boundary: the provider's search; a failed one is this look's reason for the machine, and the next one asks
        found = vast.call("search", "offers", query, "--limit", str(MACHINE_OFFERS), "--storage", f"{disk_gb:g}")
    except VastError as error:
        return f"its search failed ({error})"
    return cast("list[object]", found) if isinstance(found, list) else []


def _sighted(
    machine: int, found: list[object] | str, rule: OfferRule, locations: Sequence[str]
) -> tuple[Pick | None, list[HuntOffer]]:
    """The cheapest of the machine's offers of the rule's GPU count the rule passes for a named machine, in the metros
    named when any are, the lower offer id at one price, or None; and every such offer it listed, each with why the
    rule passes over it, or one line saying why there was none. Each row is judged as every read of a named machine's
    offer judges it (`fleet.named_verdict`), so one of another machine or GPU count is left out."""
    if isinstance(found, str):
        return None, [HuntOffer(machine=machine, offer=None, refused=found)]
    best: Pick | None = None
    seen: list[HuntOffer] = []
    for record in found:
        fields = cast("dict[str, object]", record) if isinstance(record, dict) else {}
        if (verdict := named_verdict(machine, fields, rule, locations)) is None:
            continue
        seen.append(_seen(machine, fields, verdict))
        if isinstance(verdict, Pick) and (best is None or _cost(verdict) < _cost(best)):
            best = verdict
    return best, seen or [HuntOffer(machine=machine, offer=None, refused=f"no {rule.gpus}-GPU offer listed")]


def _seen(machine: int, fields: dict[str, object], verdict: Pick | str) -> HuntOffer:
    """The hunt log's line for one listed offer: its id, the rule's verdict and the terms the provider listed."""
    number, offer = fields.get("id"), parse_offer(fields)
    return HuntOffer(
        machine=machine,
        offer=number if isinstance(number, int) and not isinstance(number, bool) else None,
        refused=None if isinstance(verdict, Pick) else str(verdict),
        gpu_name=offer.gpu_name if offer else None,
        usd_per_hour=offer.usd_per_hour if offer else None,
        reliability=offer.reliability if offer else None,
        location=offer.location if offer else None,
        end_date=offer.end_date if offer else None,
    )


def _cost(pick: Pick) -> tuple[float, int]:
    return pick.offer.usd_per_hour, pick.offer.offer_id


def _reasons(seen: Sequence[HuntOffer]) -> str:
    """Why each machine looked at has no offer the rule passes, in the order named, each reason once."""
    by_machine: dict[int, list[str]] = {}
    for sighted in seen:
        reasons = by_machine.setdefault(sighted.machine, [])
        if sighted.refused is not None and sighted.refused not in reasons:
            reasons.append(sighted.refused)
    joined = ", ".join(f"machine {machine}: {' or '.join(reasons)}" for machine, reasons in by_machine.items())
    return joined or "no machine named has joined the hunt yet"


def _look(
    vast: Vast, machines: Sequence[Wanted], rule: OfferRule, locations: Sequence[str], elapsed_s: float
) -> tuple[Pick | None, list[HuntOffer]]:
    """One look: the machines whose offset `elapsed_s` has passed, in the order named, each searched until the first
    whose offer passes, which wins the look, so no machine after it is asked; that offer, or None, and every offer
    seen."""
    seen: list[HuntOffer] = []
    for machine in (entry.machine for entry in machines if entry.joins_s <= elapsed_s):
        best, sightings = _sighted(machine, _search(vast, machine, rule.min_disk_gb), rule, locations)
        seen += sightings
        if best is not None:
            return best, seen
    return None, seen


def find(
    vast: Vast,
    machines: Sequence[Wanted],
    terms: Callable[[], Terms],
    *,
    run_dir: Path,
    wait_s: float,
    locations: Sequence[str] = (),
    clock: HuntClock = SYSTEM_CLOCK,
) -> Found | None:
    """Look at the machines in the hunt on `clock` for at most `wait_s`: each look at the first LOOK_S slot from the
    hunt's start after the last look's and not before the time the last one ended, the last at `wait_s` itself, and
    none once a look ends past it, so a slow search costs slots and never stretches the hunt. Each look takes every
    machine whose offset has passed, under `terms()` fixed as it starts, and goes to the hunt log in the run folder
    before the next; the first machine in `machines`' order whose offer passes ends the hunt with that offer and those
    terms, and a line names the host's reliability when it is under the rule's floor, which the hunt waived. None
    after the last look finds none, with nothing rented. A wait's line is said when its reasons change and a look is
    still to come, so the operator sees each change once."""
    started = clock.monotonic_ns()
    until = clock_time(clock.wall() + timedelta(seconds=wait_s), clock.wall())
    said = ""
    seen: list[HuntOffer] = []
    due_s = 0.0
    # why: each look takes a slot LOOK_S after the last one's at least, and the last slot is wait_s, so this many looks
    # bound the loop whatever the clock does
    for _ in range(math.ceil(wait_s / LOOK_S) + 1):
        clock.sleep(max(0.0, due_s - _since(clock, started)))
        began, began_s = clock.wall().isoformat(), _since(clock, started)
        now = terms()
        found, seen = _look(vast, machines, now.rule, locations, began_s)
        records.append(
            run_dir, records.HUNT, [seed_records.Look(began=began, utc=clock.wall().isoformat(), offers=seen)]
        )
        if found is not None:
            _say_found(found, now.rule)
            return Found(terms=now, pick=found)
        ended_s = _since(clock, started)
        if due_s >= wait_s or ended_s >= wait_s:
            break
        line = (
            f"waiting: no machine named has an offer the offer rule passes ({_reasons(seen)}); looking again every "
            f"{LOOK_S:g} s until {until}"
        )
        if line != said:
            say(line)
            said = line
        due_s = min(max(due_s + LOOK_S, math.ceil(ended_s / LOOK_S) * LOOK_S), wait_s)
    say(
        f"failed: no machine named had an offer the offer rule passes within {wait_s:g} s ({_reasons(seen)}); nothing "
        "was rented; seed again in a new --run-dir, with --machine to hunt again or without it to place without one"
    )
    return None


def _since(clock: HuntClock, started_ns: int) -> float:
    """Seconds on `clock`'s monotonic reading since `started_ns`."""
    return (clock.monotonic_ns() - started_ns) / 1e9


def _say_found(found: Pick, rule: OfferRule) -> None:
    """The found line, after a line naming the host's reliability and the floor when the hunt waived it."""
    offer = found.offer
    if offer.reliability < rule.min_reliability:
        say(
            f"waived: machine {offer.machine_id}'s reliability is {offer.reliability:.4f}, under the offer rule's "
            f"{rule.min_reliability:g} floor, since --machine names it; seed without it to keep the floor"
        )
    say(
        f"found: machine {offer.machine_id}'s offer {offer.offer_id} ({offer.gpu_name}, {offer.usd_per_hour:.3f} "
        "USD/h) passes the offer rule; the seed rents it first, as c1"
    )


def unseated_line(first: seed_records.Candidate, up: int, run_dir: Path) -> str:
    """The line that fails a seed whose c1, the hunt's machine, is not up once the seed's release has run: its state
    and why, and what the operator can do with the `up` other candidates that answer and were kept, if any."""
    rest = (
        f"the {up} other candidates that answer stay up; release them with {PLACE_COMMAND} release --run-dir "
        f"{run_dir} --all, or go on without it"
        if up
        else "no other candidate is up; seed again in a new --run-dir to hunt for it again"
    )
    why = f"{first.state}: {first.note}" if first.note else first.state
    return f"failed: c1, machine {first.machine_id}'s offer {first.offer_id}, is not up ({why}); {rest}"
