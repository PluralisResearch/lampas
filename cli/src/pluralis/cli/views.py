"""The rich form (`console.Screen` on a terminal that takes colour), drawn by Rich: a line in its colours, the ring
table, the serving footer and the waiting view a running step shows (`waiting`), and `up`'s chat's drawing
(`RichPane`): a reply's text as it streams and its live region before the answer. Each view is a function of its data
and a width, so its golden is plain text; `console` imports this module only for a stream the rich form draws on, so
nothing else pays for Rich's import.

A line is printed whole and never wrapped by us, so its scrollback matches the plain form's and a terminal wraps a long
one itself. A live region, the waiting view or the footer, is one at a time: the footer ends the view, and the view
waits while the footer draws. The view shows once its first step has run `console.SPINNER_AFTER_S`, so a quick step
draws nothing, and it leaves nothing behind: each step's final line takes its place.
"""

import threading
import time
from collections.abc import Callable, Sequence
from typing import Final, TextIO

from rich.console import Console, ConsoleOptions, Group, RenderResult
from rich.live import Live
from rich.padding import Padding
from rich.spinner import Spinner
from rich.table import Table
from rich.text import Text

from pluralis.cli.console import WORD_WIDTH, Draw, HopRow, Span, Status, Style, cities, step_line
from pluralis.cli.lines import written

# units: characters. The longest bar of the ring table, the slowest hop's
BAR_WIDTH: Final = 20
BAR: Final = "━"
# units: seconds between two of a spinner's redraws
REDRAW_S: Final = 0.1
# why: Rich's spinner the running steps show, by its name
SPINNER: Final = "dots"


def terminal(stream: TextIO) -> Console:
    """A Rich console on `stream` that adds no colour of its own: no highlighting of numbers or paths in a line."""
    return Console(file=stream, highlight=False)


def styled(line: str, spans: Sequence[Span]) -> Text:
    """`line` with each of `spans` drawn in its style."""
    text = Text(line)
    for start, end, style in spans:
        text.stylize(style, start, end)
    return text


def ring_table(rows: Sequence[HopRow]) -> Table:
    """The ring table: a row per machine in ring order with a bar for its round trip to the next, scaled to the
    slowest, so the connection that costs the ring most shows at once, its time the one number in the accent; a place
    column only when the ring spans more than one city, since the `choose` line names the city of one."""
    slowest = max((row.rtt_ms for row in rows), default=0.0)
    table = Table(box=None, show_edge=False, pad_edge=False, header_style=Style.SECONDARY)
    places = cities(rows)
    for name in ("", "machine", *(["place"] if places else []), "round trip to the next"):
        table.add_column(name, no_wrap=True)
    for index, row in enumerate(rows):
        gutter = "╭─▶" if index == 0 else "╰──" if index == len(rows) - 1 else "│"
        share = row.rtt_ms / slowest if slowest > 0 else 0.0
        accent = Style.ACCENT if share == 1.0 else ""
        bar = Text(f"{BAR * max(round(share * BAR_WIDTH), 1):<{BAR_WIDTH}}")
        cost = Text.assemble(bar, (f" {row.rtt_ms:5.1f} ms", accent), (" slowest" if accent else "", Style.SECONDARY))
        cells = [Text(gutter, style=Style.SECONDARY), str(row.machine), *([row.place] if places else []), cost]
        table.add_row(*cells)
    return table


def footer(status: Status) -> Group:
    """The serving footer's three lines, each a step line: the rate with its acceptance, the ring's lap, and the money
    and time left."""
    acceptance = f"   {status.acceptance('   ')}" if status.acceptance() else ""
    lines = (
        ("rate", f"{status.rate()}{acceptance}"),
        ("ring", f"messages go round it in {status.lap_ms:.1f} ms"),
        ("spend", status.spend()),
    )
    return Group(*(styled(*step_line(word, text)) for word, text in lines))


class Running:
    """The waiting view, drawn afresh each time Rich draws it: the lines `draw` gives at the spinner's frame and the
    console's width, none while it gives none, as before a step has run `console.SPINNER_AFTER_S`. `clock` gives
    seconds on the monotonic clock, which turns the spinner."""

    def __init__(self, draw: Draw, clock: Callable[[], float] = time.monotonic) -> None:
        self._draw, self._clock = draw, clock
        self._started_s = clock()
        self._spinner = Spinner(SPINNER)

    def __rich_console__(self, console: Console, options: ConsoleOptions) -> RenderResult:
        del console
        ran_s = self._clock() - self._started_s
        frames = self._spinner.frames
        frame = frames[int(ran_s * 1000 / self._spinner.interval) % len(frames)]
        yield from (styled(line, spans) for line, spans in self._draw(frame, options.max_width))


class _Spinning:
    """The waiting view on `console`, redrawn every REDRAW_S by a thread of its own until `stop`. A redraw that a
    closed terminal refuses ends the redraws; `stop` then fails as the next line's write would. What the step writes
    to stderr meanwhile prints above the view."""

    def __init__(self, console: Console, draw: Draw) -> None:
        self._live = Live(
            Running(draw),
            console=console,
            auto_refresh=False,
            transient=True,
            redirect_stdout=False,
            redirect_stderr=True,
        )
        self._done = threading.Event()
        self._thread = threading.Thread(target=self._redraw, name="waiting view", daemon=True)

    def start(self) -> None:
        """Draw the spinner and start its redraws."""
        self._live.start()
        self._thread.start()

    def _redraw(self) -> None:
        """Redraw every REDRAW_S until stopped or a redraw fails."""
        while not self._done.wait(REDRAW_S):
            if not written(self._live.refresh):
                return

    def stop(self) -> None:
        """End the redraws, then the spinner, leaving its line empty for the next."""
        self._done.set()
        self._thread.join()
        self._live.stop()


class RichScreen:
    """The rich form on `console`: each line in its colours, the ring table, the serving footer, and the waiting view
    while a step runs (`console.Screen`)."""

    def __init__(self, console: Console) -> None:
        self._console = console
        self._footer: Live | None = None
        self._spinning: _Spinning | None = None

    @property
    def rich(self) -> bool:
        """The rich form draws."""
        return True

    def show(self, line: str, spans: Sequence[Span]) -> None:
        """`line` coloured at `spans`, whole: a terminal wraps a long one itself."""
        self._console.print(styled(line, spans), soft_wrap=True)

    def ring(self, rows: Sequence[HopRow]) -> None:
        """The ring table, under the word column."""
        self._console.print(Padding(ring_table(rows), (0, 0, 0, WORD_WIDTH)))

    def status(self, status: Status, now_s: float) -> None:
        """The footer, started the first time, ending a running step's spinner, then redrawn with `status` at every
        call, whatever `now_s`."""
        self.settle()
        if self._footer is None:
            self._footer = Live(
                footer(status),
                console=self._console,
                auto_refresh=False,
                transient=True,
                redirect_stdout=False,
                redirect_stderr=False,
            )
            self._footer.start()
        self._footer.update(footer(status), refresh=True)

    def waiting(self, draw: Draw) -> None:
        """Draw the waiting view's lines `draw` gives until `settle`, unless a live region already draws."""
        if self._footer is not None or self._spinning is not None:
            return
        spinning = _Spinning(self._console, draw)
        spinning.start()
        self._spinning = spinning

    def settle(self) -> None:
        """End the waiting view, if one draws."""
        spinning, self._spinning = self._spinning, None
        if spinning is not None:
            spinning.stop()

    def close(self) -> None:
        """End the waiting view and the footer."""
        self.settle()
        live, self._footer = self._footer, None
        if live is not None:
            live.stop()


class Pending:
    """A chat reply's live region before its answer, drawn afresh each time Rich draws it: the newest rows of its
    reasoning, dim, that `rows` gives at the width drawn, once there are any, else its `reply` line with the spinner's
    frame and what `doing` says it waits on."""

    def __init__(self, rows: Callable[[int], list[str]], doing: Callable[[], str]) -> None:
        self._rows, self._doing = rows, doing
        self._started_s = time.monotonic()
        self._spinner = Spinner(SPINNER)

    def __rich_console__(self, console: Console, options: ConsoleOptions) -> RenderResult:
        del console
        if rows := self._rows(options.max_width):
            yield from (Text(row, style=Style.SECONDARY, no_wrap=True, overflow="crop") for row in rows)
            return
        frames = self._spinner.frames
        frame = frames[int((time.monotonic() - self._started_s) * 1000 / self._spinner.interval) % len(frames)]
        yield styled(*step_line("reply", f"{frame} {self._doing()}"))


class RichPane:
    """`up`'s chat on a terminal the rich form draws on (`chat.Pane`): whole lines in their colours, a reply's text as
    it streams, dim or not, and its live region before the answer (`Pending`), redrawn REDRAW_S apart by Rich's own
    thread and gone, leaving nothing, at `settle`."""

    def __init__(self, stream: TextIO) -> None:
        self._console = terminal(stream)
        self._live: Live | None = None

    def show(self, line: str, spans: Sequence[Span]) -> None:
        """`line` coloured at `spans`, whole."""
        self._console.print(styled(line, spans), soft_wrap=True)

    def text(self, text: str, *, dim: bool) -> None:
        """`text` as it streams, with no line break added, dim when `dim`."""
        self._console.print(Text(text, style=Style.SECONDARY if dim else ""), end="", soft_wrap=True)

    def pending(self, rows: Callable[[int], list[str]], doing: Callable[[], str]) -> None:
        """Draw a reply's live region (`Pending`) until `settle`."""
        self.settle()
        self._live = Live(
            Pending(rows, doing),
            console=self._console,
            refresh_per_second=1 / REDRAW_S,
            transient=True,
            redirect_stdout=False,
            redirect_stderr=False,
        )
        self._live.start()

    def settle(self) -> None:
        """End the live region, if one draws, leaving its rows empty for what follows."""
        live, self._live = self._live, None
        if live is not None:
            live.stop()
