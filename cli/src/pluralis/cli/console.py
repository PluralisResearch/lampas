"""The only code that writes what the CLI shows its user: one step line per step, `<word> <text>` with the word in a
column of WORD_WIDTH, a refusal or a failure as one line `<outcome>: <reason>; <action>`, the endpoint alone on stdout,
and the views that show what a line can't: the ring table once the ring is chosen, a serving footer while it serves,
and while a step runs, the waiting view (`waiting`): the step, its time so far and its estimate, and the whole run's
time left and money spent, redrawn in place under the last line.

Each stream's form is chosen once, by `rich_form`: the rich form when the stream is a terminal at least
RICH_MIN_COLUMNS wide, NO_COLOR is unset and TERM isn't `dumb`; otherwise the plain form (`Plain`), with no escape byte
and no redraw, where the table is a line per machine, the footer a `status` line every STATUS_EVERY_S, and a step shows
its final line alone. The rich form colours a line in the terminal's own 16 colours, so the user's theme applies, in
the roles `Style` names (`spans`), and Rich draws it (`views`), imported only once a stream is chosen for the rich
form, so the help, a plain run and a run off a terminal never load it. `Lines` adds the run's log: every line, in
either form, is appended to it as plain text, so the record of what the user saw outlives the terminal; a write to a
terminal that has closed fails, and from then on the lines go to the log alone (`awake`).
"""

import contextlib
import os
import re
import sys
import threading
import time
from collections.abc import Callable, Generator, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import IO, TYPE_CHECKING, Final, Protocol, TextIO

from pluralis.cli import progress, stops
from pluralis.cli.lines import written
from pluralis.cli.progress import Outcome, Progress

if TYPE_CHECKING:
    # why: types only, since waits prices boxes through costs, which imports every provider, and `-h` imports this
    from pluralis.cli.waiting import Waiting
    from pluralis.cli.waits import Dataset

# units: characters. A step line's first word sits in a column this wide
WORD_WIDTH: Final = 8
# units: seconds a step runs before its waiting view or spinner shows
SPINNER_AFTER_S: Final = 1.0
# units: columns. The narrowest terminal the rich form draws on
RICH_MIN_COLUMNS: Final = 80
# units: seconds between the plain form's status lines
STATUS_EVERY_S: Final = 600.0


class Style(StrEnum):
    """The roles colour plays in the rich form, each one of the terminal's own 16 colours, which Rich reads by name:
    secondary text, the number that matters, and the outcomes that went well and badly."""

    SECONDARY = "dim"
    ACCENT = "cyan"
    GOOD = "green"
    BAD = "red"


# why: the outcome words that carry a colour where one opens its clause; every other word keeps the terminal's own
OUTCOMES: Final = {"within": Style.GOOD, "reproduced": Style.GOOD, "failed": Style.BAD, "refused": Style.BAD}
# why: the units a measured quantity carries in a line (a duration's, money's, a rate's, bytes'), so a line that holds
# one such quantity shows it as its number
UNITS: Final = ("tok/s", "USD/h", "GB/s", "MB/s", "USD", "min", "ms", "GB", "MB", "h", "s")
_OUTCOME: Final = re.compile(rf"(?:^|(?<=[,;] ))(?:{'|'.join(OUTCOMES)})\b")
_UNIT: Final = "|".join(map(re.escape, UNITS))
# why: a number and its unit, with a second pair after it as `duration` writes `1 h 05 min`
_QUANTITY: Final = re.compile(rf"(?<![\w.])\d+(?:\.\d+)? (?:{_UNIT})(?: \d+ (?:{_UNIT}))?(?![\w/])")

# why: a stretch of a line, its start and end, that the rich form draws in a style
type Span = tuple[int, int, Style]


def spans(text: str, *, start: int = 0) -> list[Span]:
    """Where the rich form colours `text`, which starts `start` characters into its line: each outcome word of
    OUTCOMES that opens a clause, at the text's start or after `, ` or `; `, in its colour, and the text's quantity, a
    number with one of UNITS, in the accent when the text holds exactly one, since that one is the number that
    matters. A word mid-clause, as `failed` in `the hop failed its gate`, keeps the terminal's own colour."""
    found = [(start + hit.start(), start + hit.end(), OUTCOMES[hit[0]]) for hit in _OUTCOME.finditer(text)]
    quantities = list(_QUANTITY.finditer(text))
    if len(quantities) == 1:
        found.append((start + quantities[0].start(), start + quantities[0].end(), Style.ACCENT))
    return found


def step_line(word: str, text: str) -> tuple[str, list[Span]]:
    """A step's line, `word` in its column and then `text`, and where the rich form colours it: the word as secondary
    text, `fix` and `see` among them, and the text as `spans` reads it."""
    line = f"{word:<{WORD_WIDTH}}{text}"
    return line, [(0, len(word), Style.SECONDARY), *spans(text, start=len(line) - len(text))]


def stop_line(line: str) -> tuple[str, list[Span]]:
    """A refusal's or a failure's line, and where the rich form colours it: its outcome first, as `spans` reads it."""
    return line, spans(line)


@dataclass(frozen=True, slots=True, kw_only=True)
class HopRow:
    """One row of the ring table: the machine's number in ring order, from 1, its city, and its round trip to the
    next machine in ms, the last machine's to the first."""

    machine: int
    place: str
    rtt_ms: float


@dataclass(frozen=True, slots=True, kw_only=True)
class Status:
    """What the serving footer shows: the median rate in tok/s per sequence and the requests it is over, None before
    any request has two deliveries; E[C], the tokens a decode step commits, and the share of drafts accepted, None
    before a decode round; the lap, a message's time round the ring; the money spent in USD; the minutes the run has
    left; and the clock time at which each box's guard shuts it down (`clock_time`), empty when unknown.
    `up`'s serving adds what its chat's toolbar shows: the ring's USD an hour, its stages and how many answered their
    last minute pull, and the sessions admitted and not yet finished in the tail's records; `reproduce`'s part, the
    prompts whose records came home and each dataset's row."""

    tok_s: float | None
    requests: int
    e_c: float | None
    accepted: float | None
    lap_ms: float
    spent_usd: float
    minutes_left: float
    usd_per_hour: float | None = None
    stages: int = 0
    stages_up: int = 0
    in_flight: frozenset[str] = frozenset()
    prompts_done: int | None = None
    datasets: "tuple[Dataset, ...]" = ()
    shutdown: str = ""

    def rate(self) -> str:
        """The rate's words: the median over the requests, or that none has one yet."""
        if self.tok_s is None:
            return "no answer has streamed twice yet"
        plural = "" if self.requests == 1 else "s"
        return f"{self.tok_s:.1f} tok/s per sequence (median of {self.requests} prompt{plural})"

    def acceptance(self, between: str = ", ") -> str:
        """The tokens a step commits and the share of drafts accepted with `between` them, empty before a decode
        round."""
        if self.e_c is None or self.accepted is None:
            return ""
        return f"{self.e_c:.1f} tokens a step{between}{self.accepted:.0%} of drafts accepted"

    def spend(self) -> str:
        """The money and the time: spent so far, the run's time left, and the guards' clock time when known."""
        guards = f"; each machine shuts itself down by {self.shutdown}" if self.shutdown else ""
        return f"{self.spent_usd:.2f} USD so far, {duration(self.minutes_left * 60)} left{guards}"

    def lines(self) -> list[str]:
        """The status as plain lines: the rate and the acceptance, then the money and the time; the lap, which holds
        for the run, is the rich footer's and the ring table's."""
        return [", ".join(part for part in (self.rate(), self.acceptance()) if part), self.spend()]


@dataclass(frozen=True, slots=True, kw_only=True)
class Terminal:
    """The terminal `up`'s chat runs on: the stream its keys come in on and the stream it draws on."""

    keys: TextIO
    shows: TextIO


def terminal_of(chat: bool) -> Terminal | None:
    """The terminal `up`'s chat opens on when `chat` is asked and this process's stdin, stdout and stderr are all
    terminals: the keys from stdin and the drawing on stderr, so stdout holds the endpoint alone; None otherwise, and
    `up` serves as it did before the chat. Whether this process still holds the terminal is the chat's to check as it
    opens, an hour or so later (`chat`)."""
    streams = (sys.stdin, sys.stdout, sys.stderr)
    if not chat or not all(stream is not None and stream.isatty() for stream in streams):
        return None
    return Terminal(keys=sys.stdin, shows=sys.stderr)


def duration(seconds: float) -> str:
    """`seconds` as the CLI writes a duration: `1 h 05 min`, `17 min 04 s` or `9 s`."""
    whole = max(round(seconds), 0)
    hours, rest = divmod(whole, 3600)
    minutes, secs = divmod(rest, 60)
    if hours:
        return f"{hours} h {minutes:02d} min"
    if minutes:
        return f"{minutes} min {secs:02d} s"
    return f"{secs} s"


def clock_time(at: datetime, now: datetime | None = None) -> str:
    """`at` as the CLI writes every clock time it shows, in UTC: `14:05 UTC` on the day `now` falls on, the wall
    clock's unless given, else with its day, `Sat 28 Nov, 14:05 UTC`, so a time on another day, as a guard's two days
    out, never reads as today's."""
    at = at.astimezone(UTC)
    day = "" if at.date() == (now or datetime.now(UTC)).astimezone(UTC).date() else f"{at:%a} {at.day} {at:%b}, "
    return f"{day}{at:%H:%M} UTC"


def counted(count: int, noun: str) -> str:
    """`count` of `noun`, plural past one."""
    return f"{count} {noun}{'' if count == 1 else 's'}"


def rich_form(stream: IO[str], environ: Mapping[str, str], columns: int) -> bool:
    """Whether the rich form draws on `stream`: a terminal at least RICH_MIN_COLUMNS wide, NO_COLOR unset and TERM
    not `dumb`."""
    return (
        stream.isatty() and "NO_COLOR" not in environ and environ.get("TERM") != "dumb" and columns >= RICH_MIN_COLUMNS
    )


def cities(rows: Sequence[HopRow]) -> bool:
    """Whether the ring spans more than one city, so its table names each machine's."""
    return len({row.place for row in rows}) > 1


def hop_lines(rows: Sequence[HopRow]) -> list[str]:
    """The ring table's plain form: a row per machine in ring order, its city when the ring spans more than one, and
    its round trip to the next machine, each column aligned."""
    pairs = [f"{row.machine} to {rows[(index + 1) % len(rows)].machine}" for index, row in enumerate(rows)]
    pair_w, place_w = max(map(len, pairs)), max(len(row.place) for row in rows)
    lines: list[str] = []
    for index, (pair, row) in enumerate(zip(pairs, rows, strict=True)):
        where = f"  {row.place:<{place_w}}" if cities(rows) else ""
        lines.append(f"machine {pair:<{pair_w}}{where}  {row.rtt_ms:5.1f} ms{' round trip' if index == 0 else ''}")
    return lines


class Borrower(Protocol):
    """What holds the terminal while `Lines` lends it (`Lines.lend`), as `up`'s chat does: each line the run says,
    which it shows where its own drawing allows, and each serving status."""

    def show(self, line: str, spans: Sequence[Span]) -> None:
        """One line the run says, coloured at `spans` in the rich form."""
        ...

    def status(self, status: Status) -> None:
        """The serving status."""
        ...


# why: the waiting view's lines at a redraw, given the spinner's frame and the terminal's width, each with its spans
type Draw = Callable[[str, int], list[tuple[str, list[Span]]]]


class Screen(Protocol):
    """What one stream shows the person reading it, in the form chosen for it once: lines, with where each is
    coloured; the chosen ring; the serving status; and the waiting view while a step runs, which `settle` ends early,
    before a write to another stream on the same terminal. A write raises the stream's own OSError."""

    @property
    def rich(self) -> bool:
        """Whether the rich form draws."""
        ...

    def show(self, line: str, spans: Sequence[Span]) -> None:
        """One line, coloured at `spans` in the rich form."""
        ...

    def ring(self, rows: Sequence[HopRow]) -> None:
        """The chosen ring."""
        ...

    def status(self, status: Status, now_s: float) -> None:
        """The serving status at `now_s` on the monotonic clock."""
        ...

    def waiting(self, draw: Draw) -> None:
        """Draw the waiting view's lines, as `draw` gives them at each redraw, until `settle`."""
        ...

    def settle(self) -> None:
        """End the waiting view, if one draws."""
        ...

    def close(self) -> None:
        """End whatever draws."""
        ...


@contextlib.contextmanager
def spinning(shown: Screen, word: str) -> Generator[None]:
    """`word`'s step running for the block on `shown`, outside a run's waiting view: in the rich form a spinner with
    the time it has run, gone however the block ends. A terminal that closed draws nothing and fails nothing here
    (`written`), so the step goes on."""
    started_s = time.monotonic()

    def drawn(frame: str, _width: int) -> list[tuple[str, list[Span]]]:
        ran_s = time.monotonic() - started_s
        return [step_line(word, f"{frame} {duration(ran_s)}")] if ran_s >= SPINNER_AFTER_S else []

    written(lambda: shown.waiting(drawn))
    try:  # why: the spinner ends however the block does
        yield
    finally:
        written(shown.settle)


class Plain:
    """The plain form on `stream`: each line as it is, the ring a line per machine, the serving status a line at most
    every STATUS_EVERY_S, and no waiting view."""

    def __init__(self, stream: TextIO) -> None:
        self._stream = stream
        self._last_status_s: float | None = None

    @property
    def rich(self) -> bool:
        """The plain form never draws rich."""
        return False

    def show(self, line: str, spans: Sequence[Span]) -> None:
        """`line` alone, since the plain form has no colour."""
        self._stream.write(f"{line}\n")
        self._stream.flush()

    def ring(self, rows: Sequence[HopRow]) -> None:
        """A line per machine under the word column."""
        for text in hop_lines(rows):
            self.show(*step_line("", text))

    def status(self, status: Status, now_s: float) -> None:
        """A `status` line, the first and then one each STATUS_EVERY_S, so a log of the run never floods."""
        if self._last_status_s is None or now_s - self._last_status_s >= STATUS_EVERY_S:
            self._last_status_s = now_s
            for index, text in enumerate(status.lines()):
                self.show(*step_line("" if index else "status", text))

    def waiting(self, draw: Draw) -> None:
        """No redraw: a plain stream holds whole lines alone, so a step shows its final line only."""

    def settle(self) -> None:
        """Nothing draws, so nothing ends."""

    def close(self) -> None:
        """Nothing draws, so nothing ends."""


def screen(stream: TextIO, *, rich: bool | None = None) -> Screen:
    """`stream`'s screen, in the form `rich_form` chooses for it unless `rich` names one."""
    if rich is None:
        columns = os.get_terminal_size(stream.fileno()).columns if stream.isatty() else 0
        rich = rich_form(stream, os.environ, columns)
    if not rich:
        return Plain(stream)
    from pluralis.cli import views  # noqa: PLC0415  # why: Rich loads only for a stream the rich form draws on

    return views.RichScreen(views.terminal(stream))


class Lines:
    """What a run command shows: step lines and views on `err` in the form chosen once, every line also appended to the
    log at `log`, and its answer on `out`. The two streams are the process's own, taken when the run starts, before any
    step's lines are sent to the run's log. Each write to the log and to the terminal holds one lock, so a line another
    thread says, as a lapsed login's (`logins.telling`), is written whole. The lock is reentrant, so a line a signal's
    handler says in the main thread while that thread writes one, as a held stop's does (`stops.held`), never waits on
    the write it interrupted. A run command gives it the run's waiting view (`waiting.Waiting`), which each step's
    start and end and every `Progress` reach (`progressed`); without one a step shows nothing while it runs."""

    def __init__(
        self, log: Path, *, err: TextIO, out: TextIO, rich: bool | None = None, waits: "Waiting | None" = None
    ) -> None:
        self._screen = screen(err, rich=rich)
        self._waits = waits
        self._out = out
        self._log = log.open("a", encoding="utf-8", buffering=1)
        self._logging = True
        self._open = True
        self._out_open = True
        self._lock = threading.RLock()
        self._borrower: Borrower | None = None
        self._last: tuple[Status, float] | None = None

    @property
    def rich(self) -> bool:
        """Whether the rich form draws."""
        return self._screen.rich

    @property
    def waits(self) -> "Waiting | None":
        """The run's waiting view, None for a command that shows none."""
        return self._waits

    def _write(self, line: str, spans: Sequence[Span]) -> None:
        """`line` to the log (`_logged`) and to the terminal while it's open, coloured at `spans` in the rich form, or
        to the terminal's borrower while it's lent."""
        self._logged(line)
        self._terminal(lambda: (self._borrower or self._screen).show(line, spans))

    def _logged(self, text: str) -> None:
        """`text`, one line, to the log while it takes writes. A log write that fails, as on a full disk, ends the log
        here and the terminal alone takes lines from then, so no line raises out of the failure or the stop whose
        teardown follows it."""
        with self._lock:
            if self._logging:
                log = self._log
                self._logging = written(lambda: log.write(f"{text}\n"))

    def _terminal(self, draw: Callable[[], object]) -> None:
        """Run `draw`, one write to stderr, while it is open; a write a closed terminal fails closes it here, and the
        run's lines go to its log alone from then on."""
        with self._lock:
            if self._open:
                self._open = written(draw)

    def step(self, word: str, text: str) -> None:
        """One step line: `word` in its column, then `text`."""
        self._write(*step_line(word, text))

    def stop(self, line: str, fix: str | None = None) -> None:
        """A refusal's or a failure's one line, with the `fix` line under it when one command fixes it."""
        self._write(*stop_line(line))
        if fix is not None:
            self.step("fix", fix)

    def ending(self, outcome: str) -> None:
        """The run ends early from here, by `outcome`, the word its failure line opens with, for the waiting view's
        run line (`waiting.Waiting.ending`)."""
        if self._waits is not None:
            self._waits.ending(outcome)

    def answer(self, text: str) -> None:
        """The command's answer, `up`'s endpoint or `reproduce`'s record, alone on `out` while it is open, whatever
        became of stderr, and in the log; a running step's spinner ends first, since on a terminal the two streams
        share its lines."""
        self._logged(text)
        self._terminal(self._screen.settle)
        if self._out_open:
            self._out_open = written(lambda: (self._out.write(f"{text}\n"), self._out.flush()))

    def ring(self, rows: Sequence[HopRow]) -> None:
        """The chosen ring: the ring table in the rich form, a line per machine in the plain form and the log."""
        for text in hop_lines(rows):
            self._logged(step_line("", text)[0])
        self._terminal(lambda: self._screen.ring(rows))

    def status(self, status: Status, now_s: float) -> None:
        """The serving status: the footer redrawn in the rich form; in the plain form a `status` line every
        STATUS_EVERY_S, and in the log every call. The footer leaves stdout and stderr as they are, so what the steps
        write there still reaches the run's log. While a part's waiting view shows its datasets, a status updates the
        view instead of the footer, and each dataset whose last prompt came home prints its row once."""
        for index, text in enumerate(status.lines()):
            self._logged(step_line("" if index else "status", text)[0])
        self._last = status, now_s
        if self._waits is not None and self._waits.absorbs():
            self._waits.status(status)
            self.finished(status.datasets)
            if self._screen.rich:
                return
        self._terminal(lambda: self._status(status, now_s))

    def _status(self, status: Status, now_s: float) -> None:
        """`status` to the borrower while the terminal is lent, else to the screen; called under the lock."""
        if self._borrower is not None:
            self._borrower.status(status)
        else:
            self._screen.status(status, now_s)

    def finished(self, rows: "Sequence[Dataset]", *, ended: bool = False) -> None:
        """The row of each dataset of `rows` whose last prompt came home, or every one once its part `ended`, and
        whose row the waiting view hasn't said, once."""
        if self._waits is not None:
            for label, row in self._waits.finished(rows, ended=ended):
                with stops.held():
                    self.step("", row)
                    self._waits.said(label)

    def note(self, word: str, text: str) -> None:
        """One step line in the log alone, as `up`'s chat logs a reply's numbers it draws itself."""
        self._logged(step_line(word, text)[0])

    def lend(self, borrower: Borrower) -> None:
        """Hand the terminal to `borrower` (`Borrower`): the footer or a spinner ends first, and from then on the run's
        lines and statuses go to it, and to the log as before, until `take_back`."""
        with self._lock:
            if self._open:
                self._open = written(self._screen.close)
            self._borrower = borrower

    def take_back(self, *, footer: bool = True) -> None:
        """End the loan `lend` made; with `footer`, the footer draws again at once from the last status, so it shows
        before the next one comes, and without it, as when the serving has ended, nothing draws until the next line."""
        with self._lock:
            self._borrower = None
            if footer and self._open and (last := self._last) is not None:
                self._open = written(lambda: self._status(*last))

    def running(
        self, word: str, *, name: str = "", total: float = 0.0, unit: str = ""
    ) -> contextlib.AbstractContextManager[Outcome]:
        """`word`'s step running for the block (`progress.step`), its start and its end sent to the waiting view
        (`progressed`), the end with its outcome, which the block sets from the step's own result and an exception
        leaving the block fails; a part's `name` and its `total` prompts in `unit`."""
        return progress.step(word, name=name, total=total, unit=unit, to=self.progressed)

    def progressed(self, state: Progress) -> None:
        """A step's state to the waiting view: its start draws the view once nothing else runs, and its end prints
        its final line, after the view and any footer the step started end when no step runs on."""
        if (waits := self._waits) is None:
            return
        if not state.ended:
            if waits.started(state):
                self._terminal(lambda: self._screen.waiting(self._drawn))
            return
        said = waits.ended(state)
        if not waits.running:
            self._terminal(self._screen.close)
        for word, text in said:
            self.step(word, text)

    def _drawn(self, frame: str, width: int) -> list[tuple[str, list[Span]]]:
        """The waiting view's lines at a redraw, each a step line in its colours."""
        return [step_line(word, text) for word, text in self._waits.live(frame, width)] if self._waits else []

    def close(self) -> None:
        """End the footer or a spinner, if one draws, and the log."""
        self._terminal(self._screen.close)
        # why: a log whose last write failed still holds that line, and its close fails the same way
        written(self._log.close)


def flushed_or_dropped(*streams: TextIO) -> None:
    """Flush each of `streams` as the command ends. One whose reader has gone, a closed terminal or a pipe no one
    reads, has its descriptor pointed at the null device, so the interpreter's own flush at exit takes what it still
    holds and the command's exit status stands, where Python's would be 120."""
    for stream in streams:
        if not written(stream.flush):
            null = os.open(os.devnull, os.O_WRONLY)
            os.dup2(null, stream.fileno())
            os.close(null)
