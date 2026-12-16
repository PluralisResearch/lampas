"""The minute watch over the parts `reproduce` runs (`ring_session.ran`'s `watch`). Each LOOK_S while a part's poll
runs, it reads the extension log's confirmed lines, says each new one in an `extend` line, and reads the run's cap
(`extensions.cap_usd`), the seed's own, none when it was given none, or the one a later extension or addition set;
prices the spend so far as `up`'s loop prices it (`serve_loop.spend_now`): the boxes' hours, the search, each stage's
weights, the bytes every box's minute pulls landed here and the prompts and rounds every part's tail records show,
which it hands to the run's waiting view so its run line prices the same; stops the part once the spend is within
CAP_MARGIN_H of the ring's hourly price of the cap, if there is one; warns once when the deadline or the cap is within
WARN_S of the ring's time, with the command that extends the run when it's a preregistration's, since a published
record's rerun keeps its deadline and ends there with a partial result; and shows the footer, with the prompts whose
records came home, each dataset's measured row (`waits.dataset_rows`), the tokens a step and the drafts accepted over
them as the part's record will sum them (`waits.served_so_far`), the run's own time left from its waiting view's plan
and the clock time at which the rental's deadline shuts each box down; and says when the part's ring stalled and when
it caught up, as `up`'s loop does (`serve_loop.Stalls`).
Between looks the poll keeps to the rental's deadline, which follows a confirmed extension at once
(`extensions.deadline`).
"""

import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Final

from pluralis.cli import costs
from pluralis.cli.bench_results import RESULT_FILE, RequestRecord, joined_requests
from pluralis.cli.console import Lines, Status, clock_time
from pluralis.cli.lines import PLACE_COMMAND
from pluralis.cli.part_bytes import Bounds
from pluralis.cli.part_pull import SO_FAR, Tally
from pluralis.cli.part_resume import final_lines, key
from pluralis.cli.placement.extensions import Extension, cap_usd, confirmed, movable
from pluralis.cli.ring_cut import TAIL
from pluralis.cli.ring_part import MAIN
from pluralis.cli.ring_run import Placed
from pluralis.cli.serve_loop import (
    CAP_MARGIN_H,
    LOOK_S,
    ROUND_RECORDS_FILE,
    Deliveries,
    Stalls,
    request_records,
    served_requests,
)
from pluralis.cli.waits import dataset_rows, served_so_far
from pluralis.telemetry.sink import EVENTS_FILE

# units: seconds of the ring's time before the deadline or the cap at which the watch warns, once a run
WARN_S: Final = 3600.0


def part_stalls() -> Stalls:
    """A part's stalls, said as a benchmark part's: its end ends the part, and its prompts are what was in flight."""
    return Stalls(ends="the part ends", work="the prompts")


@dataclass(slots=True, kw_only=True)
class Watch:
    """The watch over a run's parts: its lines, the ring and its folder, the lap, each stage's weight bytes by its
    box's name, whether the run may be extended, a preregistration's and not a published record's rerun, the seconds
    between looks, the tail's minute pulls' tally and each other box's by its name (`box_tallies`), the confirmed
    extensions read so far, the spend at the last look, why it stopped the part (None while it runs), whether it has
    warned, the running part's folder and its deliveries so far, and when the next look is due on the monotonic
    clock."""

    lines: Lines
    ring: Placed
    ring_dir: Path
    lap_ms: float
    weight_bytes: Mapping[str, int]
    extendable: bool = True
    look_s: float = LOOK_S
    tally: Tally = field(default_factory=Tally)
    box_tallies: Mapping[str, Tally] = field(default_factory=dict[str, Tally])
    extensions: list[Extension] = field(default_factory=list[Extension])
    spent_usd: float = 0.0
    stopped: str | None = None
    warned: bool = False
    part: Path | None = None
    bounds: dict[str, Bounds] = field(default_factory=dict[str, Bounds])
    deliveries: Deliveries = field(default_factory=Deliveries)
    next_s: float = 0.0
    totals: Mapping[str, int] = field(default_factory=dict[str, int])
    current: list[RequestRecord] = field(default_factory=list[RequestRecord])
    held: list[RequestRecord] = field(default_factory=list[RequestRecord])
    read: dict[Path, int] = field(default_factory=dict[Path, int])
    draft_length: int | None = None
    stalls: Stalls = field(default_factory=part_stalls)

    def watching(
        self,
        folder: Path,
        bounds: Bounds,
        totals: Mapping[str, int] | None = None,
        draft_length: int | None = None,
        held_lines: Sequence[bytes] = (),
    ) -> None:
        """A part starting in `folder` at K = `draft_length`, its prompts by dataset `totals`: its footer and its
        datasets counted afresh and the first look due at once."""
        self.part, self.deliveries, self.next_s = folder, Deliveries(), 0.0
        self.bounds[folder.name] = bounds
        self.held = request_records(held_lines)
        self.totals, self.current, self.read = totals or {}, [], {}
        self.draft_length, self.stalls = draft_length, part_stalls()

    def left_s(self) -> float:
        """The seconds the part's poll has left, read at each poll: none once the watch stopped it, otherwise the
        rental's deadline's, after a look when one is due."""
        if self.stopped is None and time.monotonic() >= self.next_s:
            self.next_s = time.monotonic() + self.look_s
            self.stopped = self.look()
        return 0.0 if self.stopped is not None else self.ring.deadline.left_s()

    def look(self) -> str | None:
        """One look (the module's steps); the line that stops the part, None while it may run on."""
        for line in confirmed(self.ring.place_dir)[len(self.extensions) :]:
            self.extensions.append(line)
            until = clock_time(datetime.fromisoformat(line.deadline_utc), costs.now_utc())
            capped = "" if line.max_usd is None else f", cap {line.max_usd:g} USD"
            self.lines.step("extend", f"deadline {until}{capped}")
        cap = cap_usd(self.ring.place_dir, self.ring.seed)
        order = [ring_box.candidate.name for ring_box in self.ring.boxes.values()]
        hourly = costs.ring_usd_per_hour(self.ring.seed, order)
        self.spent_usd = spent = self.spend(order, costs.now_utc())
        margin = CAP_MARGIN_H * hourly
        if cap is not None and spent + margin >= cap:
            return f"stopped: the spend reached {spent:.2f} USD, within {margin:.2f} of the {cap:g} USD cap"
        left_s = self.ring.deadline.left_s()
        near = [
            *(["deadline"] if left_s <= WARN_S else []),
            *(["cap"] if cap is not None and spent + margin + hourly * WARN_S / 3600.0 >= cap else []),
        ]
        if near and not self.warned:
            self.warned = True
            self.warn(" and ".join(near), raised="cap" in near)
        if self.part is not None:
            self.deliveries.take(self.part / SO_FAR)
            self.current += served_requests(self.part / SO_FAR, self.read)
            for word, text in self.stalls.take(self.part / SO_FAR):
                self.lines.step(word, text)
        tok_s, requests = self.deliveries.rate()
        served = joined_requests(self.held, self.current, key)
        rows = dataset_rows(served, self.totals, self.draft_length)
        e_c, accepted = served_so_far(served, self.draft_length)
        status = Status(
            tok_s=tok_s,
            requests=requests,
            e_c=e_c,
            accepted=accepted,
            lap_ms=self.lap_ms,
            spent_usd=spent,
            minutes_left=(waits.left_s() if (waits := self.lines.waits) is not None else left_s) / 60,
            shutdown=clock_time(costs.now_utc() + timedelta(seconds=left_s), costs.now_utc()),
            prompts_done=len(served),
            datasets=tuple(rows),
        )
        self.lines.status(status, time.monotonic())
        return None

    def finished(self) -> None:
        """Print the remaining finished rows from the newest whole requests home after teardown."""
        if self.part is not None and (lines := final_lines(self.part, self.bounds, self.lines.note)) is not None:
            served = joined_requests(self.held, request_records(lines), key)
            self.lines.finished(dataset_rows(served, self.totals, self.draft_length))

    def warn(self, near: str, *, raised: bool) -> None:
        """The one warning that the run's `near`, its deadline, its cap or both, is under WARN_S away: with the command
        that extends the run, its cap too when `raised`, since an extension keeps the run's cap unless given one; or,
        for a published record's rerun, whose deadline never moves, and a run `extend` can't move, as one still holding
        a GCP box that GCP deletes at the guards' instant (`extensions.movable`), that it ends there with a partial
        result."""
        if not (self.extendable and movable(self.ring.place_dir, self.ring.seed)):
            self.lines.step("warn", f"under an hour to the run's {near}; it ends there with a partial result")
            return
        self.lines.step("warn", f"under an hour to the run's {near}; extend the run")
        cap = " --max-usd USD" if raised else ""
        self.lines.step("fix", f"{PLACE_COMMAND} extend --run-dir {self.ring.place_dir} --hours H{cap}")

    def spend(self, order: list[str], now: datetime) -> float:
        """The run's spend to `now` (`costs.spent_usd`), each part's traffic read from its whole records once its end
        unpacked them here, else from its minute pulls; the ring and that traffic go to the run's waiting view too, so
        its run line prices the spend the status and the cap read (`Waiting.served`)."""
        sources = [
            folder / MAIN if (folder / MAIN / RESULT_FILE).is_file() else folder / SO_FAR
            for folder in sorted((self.ring_dir / "parts").glob("*"))
        ]
        events = costs.lines_of(path for source in sources for path in sorted(source.glob(f"**/{EVENTS_FILE}")))
        rounds = costs.lines_of(path for source in sources for path in sorted(source.glob(f"**/{ROUND_RECORDS_FILE}")))
        tail = self.ring.boxes[TAIL].candidate.name
        pulled = {name: tally.copied_bytes for name, tally in self.box_tallies.items()}
        pulled[tail] = pulled.get(tail, 0) + self.tally.copied_bytes
        served = costs.traffic(events, len(rounds), pulled_bytes=pulled, weight_bytes=self.weight_bytes)
        if (waits := self.lines.waits) is not None:
            waits.served(order, served)
        return costs.spent_usd(self.ring.place_dir, order, served, now)
