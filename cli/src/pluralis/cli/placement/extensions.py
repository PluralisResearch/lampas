"""The rental's deadline, its spend ceiling and estimate, and the logs that move them. The deadline is the seed's
`deadline_utc` until `place extend` (`placement.extend`) moves it, and every move is a line of the run's extension log
(`EXTENSIONS`); every `place add` (`placement.grow`) is a line of its addition log (`ADDITIONS`). Both are only ever
appended to, by one writer at a time under the placement's lock. No record carries either log's digest, so an
extension leaves every record current; rewriting the seed instead would change its digest and make every later record
stale, as an addition's new candidates do on purpose. Every estimate the logs hold prices each box to its guard; the
cap's checks price each to its own end (`priced`, `ends`).
"""

from collections.abc import Collection
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import Final, Literal

import msgspec

from pluralis.cli.deadline import Deadline
from pluralis.cli.gcp import GCP
from pluralis.cli.placement import fleet
from pluralis.cli.placement.ends import Priced
from pluralis.cli.placement.records import lines
from pluralis.cli.placement.seed_records import Candidate, Seed
from pluralis.cli.provider import VAST, provider_of
from pluralis.cli.rental import rental_label

EXTENSIONS: Final = "extensions.jsonl"
ADDITIONS: Final = "additions.jsonl"


class Extension(msgspec.Struct, frozen=True, kw_only=True, omit_defaults=True):
    """One line of the run's extension log (`EXTENSIONS`): an extension of the rental's deadline as asked, written
    before any guard moves (`asked`), or how it ended once every box's guard was asked to move: `confirmed` when each
    read back armed for the new instant, `unconfirmed` otherwise, with why, by box. Each names the deadline the steps
    would keep to, the instant each box's guard is to end it (`fleet.guard_deadline`'s, UTC epoch seconds), the spend
    ceiling, None for a run with none, and the run's estimated spend to that instant, in USD, and every box the run
    held, by the text of its id (`records.box_key`) with its candidate's name."""

    utc: str
    event: Literal["asked", "confirmed", "unconfirmed"]
    deadline_utc: str
    guard_utc: int
    max_usd: float | None = None
    estimate_usd: float
    boxes: dict[str, str]
    unconfirmed: dict[str, str] = {}


def deadline(run_dir: Path, seed: Seed) -> Deadline:
    """The rental's deadline, read on this machine's monotonic clock: the seed's, or the latest one a `confirmed` line
    of the extension log names, since every guard the run held then ends its box past it. An extension that is asked or
    unconfirmed moves nothing, since a box may still end at the old instant. Every step and the ring launcher read it,
    and it reads the log again each time a step asks what is left (`latest_utc`), so a step that runs while an
    extension confirms, a session's part among them, runs on to the new deadline."""
    fixed, utc = _utc(seed.deadline_utc), latest_utc(run_dir, seed)
    return Deadline.at(utc, seed.hours + (utc - fixed) / 3600.0, later=partial(latest_utc, run_dir, seed))


def latest_utc(run_dir: Path, seed: Seed) -> float:
    """The rental's deadline in UTC epoch seconds as the extension log stands now (`deadline`)."""
    moved = [_utc(line.deadline_utc) for line in confirmed(run_dir)]
    return max([_utc(seed.deadline_utc), *moved])


def confirmed(run_dir: Path) -> list[Extension]:
    """The extension log's `confirmed` lines, in the order they were written."""
    return [line for line in lines(run_dir, EXTENSIONS, Extension) if line.event == "confirmed"]


def unconfirmed(run_dir: Path, seed: Seed) -> Extension | None:
    """The latest extension asked past the rental's deadline (`deadline`) that no `confirmed` line settled, None when
    there is none: some box's guard may already end it at that extension's instant, and others at the deadline's."""
    held = deadline(run_dir, seed).utc
    asked = [line for line in lines(run_dir, EXTENSIONS, Extension) if line.event == "asked"]
    return max(
        (line for line in asked if _utc(line.deadline_utc) > held), key=lambda line: line.guard_utc, default=None
    )


class Addition(msgspec.Struct, frozen=True, kw_only=True):
    """One line of the run's addition log (`ADDITIONS`): a `place add` as asked, appended before its first create, or a
    later line for the same add before the create that moves a pick vast refused to another offer: when; the
    candidates it rents or whose offer moves, by name; the instant their guards end them (`fleet.guard_deadline`'s,
    UTC epoch seconds); the spend it adds to the run's estimate to that instant, less for a cheaper offer; and the
    run's spend ceiling from then on, in USD, None for a run with none."""

    utc: str
    names: list[str]
    guard_utc: int
    estimate_usd: float
    max_usd: float | None


def additions(run_dir: Path) -> list[Addition]:
    """The addition log's lines, in the order they were written."""
    return lines(run_dir, ADDITIONS, Addition)


def last_confirmed(run_dir: Path) -> Extension | None:
    """The confirmed extension whose guard instant is latest, which priced every box the run held then to that instant
    (`extend._estimate`); None before any."""
    return max(confirmed(run_dir), key=lambda line: line.guard_utc, default=None)


def added_usd(run_dir: Path, since: Extension | None) -> float:
    """The spend, in USD, of every addition logged after `since` confirmed, or of every one with no `since`: the boxes
    added that neither the seed's estimate nor that extension's priced."""
    after = _utc(since.utc) if since is not None else float("-inf")
    return sum(line.estimate_usd for line in additions(run_dir) if _utc(line.utc) > after)


def estimate_usd(run_dir: Path, seed: Seed) -> float:
    """The estimated spend over the whole life of a run on vast alone, in USD: the last confirmed extension's, else the
    seed's, plus every addition since. A run with cloud boxes adds their hours past the seed's guard instant, which
    `extend._estimate` prices from each box's deletion."""
    since = last_confirmed(run_dir)
    return (seed.estimate_usd if since is None else since.estimate_usd) + added_usd(run_dir, since)


def priced(run_dir: Path, seed: Seed, held: Collection[str], *, guard_utc: float | None = None) -> list[Priced]:
    """Each candidate of the run on vast or AWS as the run's estimate prices it (`ends.Priced`), held while its label
    is in `held`: for the hours from now to the instant the estimate prices its compute to, the guard instant of the
    latest confirmed extension that named it, else of the addition that rented it, else the seed's, or `guard_utc`
    when given for a held one, which an extension prices the boxes it holds to. A GCP box is left out, as the estimate
    prices it on to GCP's deletion while it's held (`projected`)."""
    ends = dict.fromkeys((c.name for c in seed.candidates), float(fleet.guard_deadline(int(_utc(seed.deadline_utc)))))
    for added in additions(run_dir):
        ends.update(dict.fromkeys(added.names, float(added.guard_utc)))
    for line in confirmed(run_dir):
        ends.update({name: max(ends[name], line.guard_utc) for name in line.boxes.values() if name in ends})
    now = datetime.now(UTC).timestamp()
    return [
        Priced(
            c.usd_per_hour,
            ((guard_utc if guard_utc is not None and c.label in held else ends[c.name]) - now) / 3600.0,
            held=c.label in held,
        )
        for c in seed.candidates
        if _on(c) != GCP
    ]


def projected(run_dir: Path, seed: Seed, deadline: Deadline, held: Collection[str]) -> tuple[float, str]:
    """The run's estimate over its whole life, in USD, each box priced to the instant that ends it, as extend prices it
    (`extend._estimate`): the last confirmed extension's, which priced each so, else the seed's, which priced each to
    the seed's guard instant, plus each GCP box under a label in `held` on from there to GCP's deletion at the seed's
    deletion instant (`Seed.limit_utc`), which can't move; then every addition since (`estimate_usd`). With it, when
    the last of those instants falls, as a refusal names it: GCP's deletion, while the run holds a GCP box, or the
    guards' instant."""
    usd, guard = estimate_usd(run_dir, seed), fleet.guard_deadline(deadline.utc)
    gcp = [c.usd_per_hour for c in seed.candidates if c.label in held and _on(c) == GCP]
    if seed.limit_utc is None or seed.limit_utc <= guard or not gcp:
        return usd, f"the guards' instant, {datetime.fromtimestamp(guard, UTC).isoformat()}"
    if last_confirmed(run_dir) is None:
        seed_guard = fleet.guard_deadline(int(datetime.fromisoformat(seed.deadline_utc).timestamp()))
        usd += sum(gcp) * (seed.limit_utc - seed_guard) / 3600.0
    return usd, f"GCP's deletion of its boxes at {datetime.fromtimestamp(seed.limit_utc, UTC).isoformat()}"


def _on(candidate: Candidate) -> str:
    """The provider the candidate's box is on, vast before it has one."""
    return provider_of(candidate.instance_id) if candidate.instance_id is not None else VAST


def movable(run_dir: Path, seed: Seed) -> bool:
    """Whether `extend` can move the run's deadline at all: not while the run holds a GCP box, by its ownership log as
    extend reads it (`fleet.Holdings`), that GCP deletes at or before the guards' instant, which can't move while a VM
    runs, as it deletes an uncapped seed's there (`cloud.limit_utc`). A GCP box the run released bounds nothing, so a
    run whose ring is on vast alone stays movable."""
    held = fleet.Holdings(run_dir, rental_label(seed.owner, seed.purpose, seed.run)).held()
    if seed.limit_utc is None or all(provider_of(box) != GCP for box in held):
        return True
    return seed.limit_utc > fleet.guard_deadline(int(latest_utc(run_dir, seed)))


def cap_usd(run_dir: Path, seed: Seed) -> float | None:
    """The run's spend ceiling over its whole life, in USD: the one the latest confirmed extension or addition set, by
    time, else the seed's; None while the run has none, as when its seed was given none."""
    moves = [(_utc(line.utc), line.max_usd) for line in [*confirmed(run_dir), *additions(run_dir)]]
    return max(moves, key=lambda move: move[0], default=(0.0, seed.max_usd))[1]


def _utc(iso: str) -> float:
    """An ISO time as UTC epoch seconds."""
    return datetime.fromisoformat(iso).timestamp()
