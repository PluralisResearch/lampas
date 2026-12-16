"""The waiting view of a run command: the steps running, each from its start to its end (`progress.Progress`), the
run's plan of steps to come, the run's spend so far (`waits.Meter`) and a part's datasets, and the lines
`console.Lines` draws from them.

On a terminal two lines sit under the last final line while a step runs: the step's label, what it does, its time so
far and its estimate (`waits.estimate`); then the run line, its phase, its time so far and left, and the run's spend
so far, with the held boxes' hourly price now. A part's datasets that are still measuring sit above them as a
table of measured figures alone, and a dataset whose last prompt comes home prints its row once, at once (`status`);
the published record's expected rates show only in a rerun's final report (`run_said.compared`), since the rings a
part counts decide them only once it ends. When a step passes it leaves one
final line, its words and its time, with the machines it shut down; a step that failed, by its own result or an
exception (`progress.Outcome`), whose caller says why, a step whose caller writes that line with its facts, as the
seed's `rent` and the choice's `choose`, and a step whose children have their own, leave none.

A step that starts while another runs is the other's child, as the setup's install inside `setup`, and the view shows
the newest. The run line's time left is the running step's median less its time so far, none once that step has
ended, plus the median of each step after it in the plan, the step found from where the last one was; a step the plan
doesn't hold, as a measurement again after a failed qualify, leaves the plan where it was. It reads to the minute
(`waits.to_the_minute`), so it starts at the `time` line's figure and steps down each minute the run keeps to its
plan, and holds while a step runs past its median. Once the run ends early (`ending`), after a failure or a stop, the
plan's later steps never run: the run line says so in place of the phase (`waits.ENDED_BY`), and its time left is the
running step's alone, the release or the teardown that ends the run.
"""

import threading
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from pluralis.cli import waits
from pluralis.cli.console import SPINNER_AFTER_S, WORD_WIDTH, Status, counted, duration
from pluralis.cli.costs import Billed, Traffic
from pluralis.cli.deadline import NS_PER_S, Clock, SystemClock
from pluralis.cli.progress import Progress
from pluralis.cli.waits import Meter, Planned, wording

# why: the step whose waiting view takes the run's statuses, a part's, so its datasets and its spend show in the view
ABSORBS: Final = "part"
# why: the line's three parts are this far apart, so each reads as its own at a glance
GAP: Final = "   "


@dataclass(slots=True, kw_only=True)
class _Running:
    """One step running: its first state, its start on the monotonic clock, the machines held then, and whether a
    step started inside it."""

    progress: Progress
    started_s: float
    held: int
    parent: bool = False


def ran_said(seconds: float) -> str:
    """The run's time so far in whole minutes, `under 1 min` for less."""
    minutes = int(seconds // waits.SECONDS_PER_MINUTE)
    if not minutes:
        return "under 1 min"
    hours, rest = divmod(minutes, 60)
    return f"{hours} h {rest:02d} min" if hours else f"{minutes} min"


class Waiting:
    """The run's waiting view (the module's), on `clock`, its estimates from `times`, our runs' unless given: its plan
    once the run knows it (`planned`), the steps running, and the run's statuses while a part runs. Its own lock holds
    every read and change, since Rich's redraws read it from their thread while the run's steps change it."""

    def __init__(self, clock: Clock | None = None, times: waits.Times | None = None) -> None:
        self._clock = clock or SystemClock()
        self.times: Final = waits.timings() if times is None else times
        self._lock = threading.Lock()
        self._started_s = self._now_s()
        self._steps: list[_Running] = []
        self._plan: tuple[Planned, ...] = ()
        self._at = -1
        self._meter: Meter | None = None
        self._status: tuple[Status, float] | None = None
        self._said: set[str] = set()
        self._ending: str | None = None

    def _now_s(self) -> float:
        return self._clock.monotonic_ns() / NS_PER_S

    def planned(self, plan: Sequence[Planned], *, place_dir: Path) -> None:
        """The run's steps to come and the placement whose records price its boxes."""
        with self._lock:
            self._plan, self._at = tuple(plan), -1
            self._meter = Meter(place_dir)

    def ending(self, outcome: str) -> None:
        """The run ends early from here, by `outcome`, the word its failure line opens with (`failed`, `stopped`): only
        the steps that end it run on."""
        with self._lock:
            self._ending = outcome

    @property
    def running(self) -> bool:
        """Whether a step runs."""
        with self._lock:
            return bool(self._steps)

    def started(self, progress: Progress) -> bool:
        """A step's start, the child of the step running if one is; whether it's the only step running, so the view
        starts drawing."""
        with self._lock:
            now_s = self._now_s()
            if self._steps:
                self._steps[-1].parent = True
            self._steps.append(_Running(progress=progress, started_s=now_s, held=self._billed(now_s, fresh=True).held))
            following = range(self._at + 1, len(self._plan))
            self._at = next((i for i in following if self._is(self._plan[i], progress)), self._at)
            if progress.step == ABSORBS:
                self._status, self._said = None, set()
            return len(self._steps) == 1

    @staticmethod
    def _is(planned: Planned, progress: Progress) -> bool:
        return planned.step == progress.step and planned.name in {"", progress.name}

    def ended(self, progress: Progress) -> list[tuple[str, str]]:
        """A step's end, and its final line as its word and text (the module's): none for a step that leaves none,
        for one that failed (`progress.Outcome`), whose caller says why, and for one whose start never reached the
        view, as when a stop lands while its start is sent."""
        with self._lock:
            held = reversed(range(len(self._steps)))
            index = next((i for i in held if self._steps[i].progress.step == progress.step), None)
            if index is None:
                return []
            step = self._steps[index]
            del self._steps[index:]
            words = wording(progress.step)
            if words.done is None or step.parent or progress.failed:
                return []
            now_s = self._now_s()
            ran_s = now_s - step.started_s
            took = f" in {duration(ran_s)}" if ran_s >= 1 else ""
            billed = self._billed(now_s, fresh=True)
            shut = step.held - billed.held
            if not words.done:
                said = "nothing to shut down" if shut <= 0 else f"{counted(shut, 'machine')} shut down"
                return [(words.label, f"{said}{took}; now {billed.usd_per_hour:.2f} USD/h")]
            return [
                (words.label, f"{words.done}{took}{f'; {counted(shut, "machine")} shut down' if shut > 0 else ''}")
            ]

    def absorbs(self) -> bool:
        """Whether the step running takes the run's statuses, a part's."""
        with self._lock:
            return bool(self._steps) and self._steps[-1].progress.step == ABSORBS

    def status(self, status: Status) -> None:
        """A status while a part runs, kept for its lines."""
        with self._lock:
            self._status = status, self._now_s()

    def finished(self, rows: Sequence[waits.Dataset], *, ended: bool = False) -> list[tuple[str, str]]:
        """The row of each dataset of `rows` whose last prompt has come home, or every one once its part `ended`, and
        whose row hasn't been said, once, its measured figures alone."""
        with self._lock:
            done = [row for row in rows if (row.finished or ended) and row.label not in self._said]
            return [(row.label, waits.dataset_row(row, False)) for row in done]

    def said(self, label: str) -> None:
        """The line for this dataset reached the run's output."""
        with self._lock:
            self._said.add(label)

    def money(self, *, fresh: bool = False) -> Billed:
        """The run's spend now and the held boxes' hourly price (`Meter`); `fresh` reads the placement's records
        whatever the time since the last read, as after a release."""
        with self._lock:
            return self._billed(self._now_s(), fresh=fresh)

    def served(self, order: Sequence[str], traffic: Traffic) -> None:
        """The ring `order` and the `traffic` its records show so far, from the watch over its serving, which the
        run's money prices from now on (`Meter.served`), as the watch prices its own status and cap."""
        with self._lock:
            if self._meter is not None:
                self._meter.served(order, traffic)

    def left_s(self) -> float:
        """The run's time left: the running step's median less its time so far, none once it has ended, then each
        later step's median; once the run ends early, the running step's alone."""
        with self._lock:
            return self._left_s(self._now_s())

    def _left_s(self, now_s: float) -> float:
        if self._ending is not None:
            if not self._steps:
                return 0.0
            ends = self._steps[-1]
            return max(Planned(step=ends.progress.step).p50_s(self.times) - (now_s - ends.started_s), 0.0)
        later = sum(planned.p50_s(self.times) for planned in self._plan[self._at + 1 :])
        if self._at < 0:
            return later
        current = self._plan[self._at]
        running = [step for step in self._steps if self._is(current, step.progress)]
        current_s = max(current.p50_s(self.times) - (now_s - running[-1].started_s), 0.0) if running else 0.0
        return current_s + later

    def _billed(self, now_s: float, *, fresh: bool = False) -> Billed:
        if self._meter is None:
            return Billed(spent_usd=0.0, usd_per_hour=0.0, held=0)
        return self._meter.billed(now_s, self._clock.wall(), fresh=fresh)

    def live(self, frame: str, width: int) -> list[tuple[str, str]]:
        """The view's lines at a redraw with the spinner at `frame` on a terminal `width` wide, each a word and its
        text: a part's datasets still measuring, the step's line, then the run line; none while nothing runs or until
        the first step running has run SPINNER_AFTER_S, so a quick step draws nothing."""
        with self._lock:
            now_s = self._now_s()
            if not self._steps or now_s - self._steps[0].started_s < SPINNER_AFTER_S:
                return []
            step = self._steps[-1]
            ran_s = now_s - step.started_s
            words = wording(step.progress.step)
            units = step.progress.total or 1.0
            tail = ", ".join(
                said
                for said in (duration(ran_s), waits.estimate(self.times, step.progress.step, ran_s, units))
                if said
            )
            doing = self._doing(step, words.doing)
            line = f"{frame} {doing}{GAP}{tail}" if doing else f"{frame} {tail}"
            if WORD_WIDTH + len(line) > width:
                line = f"{frame} {tail}"
            rows = [("", waits.dataset_row(row, False)) for row in self._datasets(step) if not row.finished]
            return [*rows, (words.label, line), *([("run", run)] if (run := self._run_line(now_s, step)) else [])]

    def _doing(self, step: _Running, doing: str) -> str:
        """What the step does: a part's name and its prompts so far, else its wording's."""
        if step.progress.step != ABSORBS:
            return doing
        done = self._status[0].prompts_done if self._status is not None else None
        return f"{step.progress.name}: {done or 0} of {step.progress.total:g} prompts"

    def _datasets(self, step: _Running) -> tuple[waits.Dataset, ...]:
        if step.progress.step != ABSORBS or self._status is None:
            return ()
        return self._status[0].datasets

    def _run_line(self, now_s: float, step: _Running) -> str:
        """The run line: its phase, its time so far and left, and the money; empty before the run has a plan."""
        if self._meter is None:
            return ""
        phase = wording(step.progress.step).phase or (
            wording(self._plan[self._at].step).phase if self._at >= 0 else ""
        )
        if self._ending is not None:
            phase = waits.ENDED_BY.get(self._ending, waits.ENDING)
        said = waits.to_the_minute(self._left_s(now_s))
        left = said if said.startswith("under") else f"about {said}"
        when = f"{phase}, {ran_said(now_s - self._started_s)} in, {left} left"
        billed = self._billed(now_s)
        if not billed.held and not billed.spent_usd:
            return f"{when}{GAP}nothing rented yet"
        return f"{when}{GAP}{billed.spent_usd:.2f} USD so far, {billed.usd_per_hour:.2f} USD/h"
