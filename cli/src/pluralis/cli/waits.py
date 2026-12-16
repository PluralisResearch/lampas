"""What the console knows while a run command waits on a step: each step's label and what it does in a first-time
user's words (WORDS), its time in our runs (TIMINGS_FILE, `estimate`), the run's steps to come and their time
(`Planned`, `left_s`, `time_line`), the run's spend so far (`Meter`) and each dataset's row while a part measures it
(`Dataset`).

The estimate has three forms: `usually X to Y` from the step's p10 and p90 in our runs, one figure when both round
alike, a part's scaled by its prompts; `about X in our runs` for a step with fewer than FEW_RUNS runs; and `longer
than usual` past its p90. It rounds to ROUND_COARSE_MIN over ROUND_FINE_MIN, to the minute under it, and reads
`under 1 min` under a minute. The run's time in all, on the `time` line, and its time left, on the run line, round to
the minute (`to_the_minute`), so the time left starts at the plan's figure and steps down each minute the run keeps
to its plan. The money is the run's spend by the accounting its cap and its record use
(`costs.billed`): each box's hours at its hourly price, the search's transfer and the ring's traffic so far, which
the watch over its serving hands over at each look (`Meter.served`). It is read from the placement's own records at
most every METER_EVERY_S and runs on at the boxes' hourly price between reads, so it ticks with no call to a
provider.
"""

import functools
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Final

import msgspec

from pluralis.cli import costs
from pluralis.cli.bench_results import ALL, ClassSummary, RequestRecord, class_summary, summaries
from pluralis.cli.costs import Billed
from pluralis.cli.metrics import Acceptance

# why: each step's p10, p50 and p90 seconds in our runs
TIMINGS_FILE: Final = Path(__file__).with_name("placement") / "timings.json"
# why: a step with fewer runs than this in TIMINGS_FILE reads its median alone, since its p10 and p90 aren't yet spread
FEW_RUNS: Final = 3
# units: minutes. Over ROUND_FINE_MIN an estimate rounds to ROUND_COARSE_MIN, under it to the minute
ROUND_FINE_MIN: Final = 10
ROUND_COARSE_MIN: Final = 5
SECONDS_PER_MINUTE: Final = 60.0
# units: seconds between two reads of the placement's records for the money
METER_EVERY_S: Final = 5.0
# why: the run's phases, which the `time` line adds each step's time into and the run line names
FINDING, LOADING, MEASURING, SERVING, ENDING = "finding", "loading", "measuring", "serving", "ending"
# why: the run line's phase once the run ends early, by the outcome word its failure line opens with, so the user
# reads that it failed or was stopped and is ending, not the phase it had reached
FAILED, STOPPED = "failed", "stopped"
ENDED_BY: Final = {FAILED: "ending after a failure", STOPPED: "ending after a stop"}


@dataclass(frozen=True, slots=True, kw_only=True)
class Wording:
    """A step as the user reads it: its label in the word column, what it does while it runs, what it did, for the
    final line the console writes when it ends (None when its caller writes that line with the step's facts, and empty
    when the line is the machines it shut down), and the run's phase it belongs to."""

    label: str
    doing: str
    done: str | None
    phase: str


WORDS: Final = {
    "seed": Wording(label="rent", doing="renting machines and waiting for each to start", done=None, phase=FINDING),
    "add": Wording(
        label="rent",
        doing="renting the machines the ring still needs and waiting for each to start",
        done=None,
        phase=FINDING,
    ),
    "check": Wording(
        label="check",
        doing="checking each machine's GPU and network",
        done="checked each machine's GPU and network",
        phase=FINDING,
    ),
    "probe": Wording(
        label="rtt",
        doing="timing round trips between every pair of machines",
        done="timed round trips between every pair of machines",
        phase=FINDING,
    ),
    "burst": Wording(
        label="speed",
        doing="measuring each connection's speed",
        done="measured each connection's speed",
        phase=FINDING,
    ),
    "choose": Wording(
        label="choose", doing="choosing the machines with the shortest round trips", done=None, phase=FINDING
    ),
    "trace": Wording(
        label="trace",
        doing="tracing each connection's route over the internet",
        done="traced each connection's route over the public internet",
        phase=FINDING,
    ),
    "survey": Wording(
        label="survey",
        doing="measuring the speed of each of the ring's connections",
        done="measured the speed of each of the ring's connections",
        phase=FINDING,
    ),
    "qualify": Wording(
        label="ring", doing="timing messages around the ring", done="timed messages around the ring", phase=FINDING
    ),
    "release": Wording(
        label="release", doing="shutting down the machines the run no longer needs", done="", phase=FINDING
    ),
    "setup": Wording(label="setup", doing="setting up the ring", done=None, phase=LOADING),
    "install": Wording(
        label="install",
        doing="installing the engine on each machine",
        done="installed the engine on each machine",
        phase=LOADING,
    ),
    "weights": Wording(
        label="weights",
        doing="downloading the model and loading it onto each GPU",
        done="each machine downloaded its part of the model and loaded it onto its GPU",
        phase=LOADING,
    ),
    "part": Wording(label="measure", doing="", done=None, phase=MEASURING),
    "serve": Wording(label="serve", doing="starting the endpoint", done=None, phase=SERVING),
    "down": Wording(
        label="down", doing="copying each machine's records home, then shutting it down", done=None, phase=ENDING
    ),
}


def wording(step: str) -> Wording:
    """`step`'s wording, or for a step WORDS doesn't name its own name with nothing more."""
    return WORDS.get(step) or Wording(label=step, doing="", done=None, phase="")


class Timing(msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True):
    """One step's time in our runs: the unit it scales by, empty for a step that takes its time whatever its size, its
    10th, 50th and 90th percentiles in seconds a unit, and the runs they're over."""

    unit: str
    p10_s: float
    p50_s: float
    p90_s: float
    runs: int


class Timings(msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True):
    """TIMINGS_FILE: each step's time by its name."""

    version: int
    steps: dict[str, Timing]


@functools.cache
def timings(path: Path = TIMINGS_FILE) -> dict[str, Timing]:
    """Each step's time in our runs, by its name, from `path`, TIMINGS_FILE unless named, which ships beside the
    placement's history."""
    return msgspec.json.decode(path.read_bytes(), type=Timings).steps


def rounded(seconds: float) -> str:
    """`seconds` as an estimate says it: `under 1 min`, whole minutes under ROUND_FINE_MIN, ROUND_COARSE_MIN steps
    over, and hours with their minutes from an hour."""
    if seconds < SECONDS_PER_MINUTE:
        return "under 1 min"
    minutes = seconds / SECONDS_PER_MINUTE
    whole = (
        max(round(minutes), 1) if minutes < ROUND_FINE_MIN else round(minutes / ROUND_COARSE_MIN) * ROUND_COARSE_MIN
    )
    return _minutes_said(whole)


def to_the_minute(seconds: float) -> str:
    """`seconds` to the nearest minute, as the run's time in all and its time left say it: `under 1 min` under a
    minute, else as `rounded` writes whole minutes."""
    if seconds < SECONDS_PER_MINUTE:
        return "under 1 min"
    return _minutes_said(round(seconds / SECONDS_PER_MINUTE))


def _minutes_said(whole: int) -> str:
    """`whole` minutes as a line says them: minutes under an hour, then hours with their minutes."""
    hours, rest = divmod(whole, 60)
    if not hours:
        return f"{whole} min"
    return f"{hours} h {rest:02d} min" if rest else f"{hours} h"


def span(low_s: float, high_s: float) -> str:
    """The range from `low_s` to `high_s` as an estimate says it: one figure when both round alike, `up to` one under
    a minute, and one unit said once when both are minutes."""
    low, high = rounded(low_s), rounded(high_s)
    if low == high:
        return low if low.startswith("under") else f"about {low}"
    if low.startswith("under"):
        return f"up to {high}"
    if " h" not in low + high:
        return f"{low.removesuffix(' min')} to {high}"
    return f"{low} to {high}"


type Times = Mapping[str, Timing]


def estimate(times: Times, step: str, ran_s: float, units: float = 1.0) -> str:
    """The estimate for `step` after `ran_s` seconds by `times`, a part's scaled by its `units` prompts (the module's
    forms); empty for a step with no time in our runs."""
    timing = times.get(step)
    if timing is None:
        return ""
    scale = units if timing.unit else 1.0
    if ran_s > timing.p90_s * scale:
        return "longer than usual"
    if timing.runs < FEW_RUNS:
        return f"{span(timing.p50_s * scale, timing.p50_s * scale)} in our runs"
    return f"usually {span(timing.p10_s * scale, timing.p90_s * scale)}"


@dataclass(frozen=True, slots=True, kw_only=True)
class Planned:
    """One step a run will take: its name, its part's name, the prompts it scales by, and its seconds when the run
    sets them, as `up`'s serving hours, rather than our runs."""

    step: str
    name: str = ""
    units: float = 1.0
    seconds: float | None = None

    def p50_s(self, times: Times) -> float:
        """Its median time: its own seconds, else its step's median in `times`, scaled; 0 for a step with none."""
        if self.seconds is not None:
            return self.seconds
        timing = times.get(self.step)
        if timing is None:
            return 0.0
        return timing.p50_s * (self.units if timing.unit else 1.0)


def phase_s(plan: Sequence[Planned], times: Times) -> dict[str, float]:
    """Each phase's time in the order the plan reaches it, the medians in `times` of its steps."""
    phases: dict[str, float] = {}
    for planned in plan:
        phase = wording(planned.step).phase
        phases[phase] = phases.get(phase, 0.0) + planned.p50_s(times)
    return phases


def time_line(plan: Sequence[Planned], times: Times) -> str:
    """The `time` line: the run's time in all, to the minute, which the run line's time left counts down from, and
    each phase's, in order, each the medians in `times` of its steps."""
    phases = phase_s(plan, times)
    each = ", ".join(f"{phase} {rounded(seconds)}" for phase, seconds in phases.items() if phase)
    return f"about {to_the_minute(sum(phases.values()))}: {each}"


class Meter:
    """The run's spend (`costs.billed`) from the records of the placement in `place_dir` and the ring's traffic the
    last look handed over (`served`), read at most every METER_EVERY_S on the monotonic clock and run on at the held
    boxes' hourly price between reads."""

    def __init__(self, place_dir: Path, every_s: float = METER_EVERY_S) -> None:
        self._place_dir, self._every_s = place_dir, every_s
        self._read: tuple[float, Billed] | None = None
        self._ring: tuple[tuple[str, ...], costs.Traffic | None] = ((), None)

    def served(self, order: Sequence[str], traffic: costs.Traffic) -> None:
        """The ring `order` and the `traffic` its records show so far, which each read from now on prices."""
        self._ring, self._read = (tuple(order), traffic), None

    def billed(self, now_s: float, now: datetime, *, fresh: bool = False) -> Billed:
        """The run's spend at `now_s` on the monotonic clock, `now` on the wall clock; `fresh` reads the records
        whatever the time since the last read."""
        if fresh or self._read is None or now_s - self._read[0] >= self._every_s:
            self._read = now_s, costs.billed(self._place_dir, now, *self._ring)
        at_s, read = self._read
        ran = read.usd_per_hour * (now_s - at_s) / costs.SECONDS_PER_HOUR
        return Billed(spent_usd=read.spent_usd + ran, usd_per_hour=read.usd_per_hour, held=read.held)


@dataclass(frozen=True, slots=True, kw_only=True)
class Dataset:
    """One dataset of a part as its records come home: its class, its prompts done of its total, the median rate in
    tok/s per sequence so far, the 95th percentile of its first tokens' times in seconds, E[C] and the share of drafts
    accepted, each None before any request gives it; and the rate the published record expects of it on this ring,
    which only the final report's rows carry (`run_said.compared`), None unless the published part and this ring are
    both validations (`judge.projected`)."""

    label: str
    done: int
    total: int
    tok_s: float | None = None
    first_token_s: float | None = None
    e_c: float | None = None
    accepted: float | None = None
    expected_tok_s: float | None = None

    @property
    def finished(self) -> bool:
        """Whether every prompt of it has come home."""
        return self.done >= self.total


# why: each class as a user reads it, the workload's `gates_label` to the dataset's words
DATASET_NAMES: Final = {
    "prose": "chat and writing",
    "reasoning": "maths",
    "novel code": "code",
    "agentic turn": "agent turns",
    "canonical code": "HumanEval code",
    "long reasoning": "long maths",
    "long prose": "long writing",
    "long novel code": "long code",
}
# why: a first-token class's label, `ttft-1k`, as the prompt length it measures
_TTFT: Final = re.compile(r"\Attft-(\d+k)\Z")
# units: characters. The dataset column's width, its longest name's (`chat and writing`)
DATASET_WIDTH: Final = 16
# why: a dataset row's columns after its name, each its header and width in characters, right-aligned under it; the
# expected rate's shows only in a rerun's final report, so a row fits 100 columns with its word column
COLUMNS: Final = (
    ("prompts", 8),
    ("tok/s", 5),
    ("expected", 8),
    ("first token p95", 15),
    ("tokens a step", 13),
    ("drafts accepted", 15),
)
EXPECTED: Final = "expected"
COLUMN_GAP: Final = "  "


def dataset_name(label: str) -> str:
    """A class's words: DATASET_NAMES's, `first token, 1k` for a first-token class, else its own label."""
    if found := _TTFT.match(label):
        return f"first token, {found[1]}"
    return DATASET_NAMES.get(label, label)


def _cells(first: str, cells: Sequence[str], expected: bool) -> str:
    """A row of the dataset table: `first` in the name column, then each of `cells` right-aligned under its COLUMNS
    header, the expected rate's column only when `expected`."""
    shown = [(cell, width) for cell, (name, width) in zip(cells, COLUMNS, strict=True) if expected or name != EXPECTED]
    return COLUMN_GAP.join([f"{first:<{DATASET_WIDTH}}", *(f"{cell:>{width}}" for cell, width in shown)]).rstrip()


def dataset_header(expected: bool) -> str:
    """The dataset table's header: each column's name, the expected rate's only when `expected`."""
    return _cells("dataset", [name for name, _ in COLUMNS], expected)


def dataset_row(row: Dataset, expected: bool) -> str:
    """A dataset's row under `dataset_header`: its name, its prompts done of its total, then each figure it has so
    far, blank until it has one; the median tok/s per sequence and the expected one, the first token's p95 in seconds,
    the tokens a decode step commits (E[C]) and the share of drafts accepted."""

    def said(value: float | None, spec: str) -> str:
        return format(value, spec) if value is not None else ""

    first = said(row.first_token_s, ".2f")
    cells = [
        f"{row.done} of {row.total}",
        said(row.tok_s, ".1f"),
        said(row.expected_tok_s, ".1f"),
        f"{first} s" if first else "",
        said(row.e_c, ".1f"),
        said(row.accepted, ".0%"),
    ]
    return _cells(dataset_name(row.label), cells, expected)


def overall(acceptances: Iterable[Acceptance]) -> tuple[float | None, float | None]:
    """E[C], the tokens a decode step commits, and the share of drafts accepted over every class whose `acceptances`
    are given, each class weighted by its rounds and its drafted rounds, as a part's record says them; None for a
    figure no class gives."""
    given = list(acceptances)
    return (
        _weighted([(each.expected_committed, each.rounds) for each in given if each.expected_committed is not None]),
        _weighted([(each.share_accepted, each.drafted_rounds) for each in given if each.share_accepted is not None]),
    )


def _weighted(pairs: Sequence[tuple[float, int]]) -> float | None:
    """The mean of `pairs`' values, each weighted by its count; None when the counts sum to none."""
    total = sum(count for _, count in pairs)
    return sum(value * count for value, count in pairs) / total if total else None


def served_so_far(served: Sequence[RequestRecord], draft_length: int | None) -> tuple[float | None, float | None]:
    """E[C] and the share of drafts accepted over the requests `served` so far at K = `draft_length`, by the classes
    the part's record will sum (`bench_results.summaries`, `overall`); None for each before K is known."""
    if draft_length is None:
        return None, None
    return overall(summary.acceptance for label, summary in summaries(served, draft_length).items() if label != ALL)


def dataset_rows(
    records: Sequence[RequestRecord], totals: Mapping[str, int], draft_length: int | None
) -> list[Dataset]:
    """Each class of `totals`, in its order, over its first-occurrence requests among `records` so far, by the
    report's own summary at K = `draft_length` (`bench_results.class_summary`), so a row's figures are the ones its
    part's record will hold once every request is home; its prompts done alone while K is unknown."""
    rows: list[Dataset] = []
    for label, total in totals.items():
        mine = [record for record in records if record.gates_label == label and record.occurrence == 0]
        summary = class_summary(mine, draft_length) if mine and draft_length is not None else None
        rows.append(dataset_of(label, len(mine), total, summary, None))
    return rows


def reported_rows(
    summaries: Mapping[str, ClassSummary], totals: Mapping[str, int], expected: Mapping[str, float]
) -> list[Dataset]:
    """Each class of `totals` its part's record reports, in their order, from the record's own `summaries`, with the
    rate `expected` of it, by class, where it has one."""
    return [
        dataset_of(label, summary.requests, total, summary, expected.get(label))
        for label, total in totals.items()
        if (summary := summaries.get(label)) is not None
    ]


def dataset_of(label: str, done: int, total: int, summary: ClassSummary | None, expected: float | None) -> Dataset:
    """A dataset's row from its class `summary`: the median rate, the first token's p95 (`ttft`), E[C] and the share of
    drafts accepted, beside the rate the published record `expected` of it."""
    if summary is None:
        return Dataset(label=label, done=done, total=total, expected_tok_s=expected)
    return Dataset(
        label=label,
        done=done,
        total=total,
        tok_s=summary.median_tok_s,
        first_token_s=summary.ttft.p95_s,
        e_c=summary.acceptance.expected_committed,
        accepted=summary.acceptance.share_accepted,
        expected_tok_s=expected,
    )
