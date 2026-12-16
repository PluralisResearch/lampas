"""What `up` shows its user (UP-6): in the plain form, a step line per step, a failure with its fix line, a line per
machine of the ring and a `status` line at most every STATUS_EVERY_S on stderr, the endpoint alone on stdout, and every
line in the run's log; a terminal that closes under the run leaves the log taking every line, and a log that refuses a
write leaves the terminal taking every line; and the rich form's ring table, which marks the slowest round trip and
names each machine's city only across cities, and its footer, each in its colours. Real streams; the terminal that
closes is a stream whose writes fail, as a closed terminal's do."""

import io
import os
from dataclasses import replace
from typing import override

import pytest
from rich.console import Console

from pluralis.cli.console import HopRow, Lines, Status
from pluralis.cli.views import BAR, footer, ring_table

ROWS = [
    HopRow(machine=1, place="Prague", rtt_ms=5.0),
    HopRow(machine=2, place="Frankfurt", rtt_ms=12.0),
    HopRow(machine=3, place="Vienna", rtt_ms=7.5),
]
STATUS = Status(tok_s=12.34, requests=4, e_c=3.21, accepted=0.5, lap_ms=24.5, spent_usd=1.5, minutes_left=65.0)
# why: the status's two plain lines, its rate and acceptance, then the money and the run's time left
RATE = "12.3 tok/s per sequence (median of 4 prompts), 3.2 tokens a step, 50% of drafts accepted"
MONEY = "1.50 USD so far, 1 h 05 min left"
URL = "http://localhost:8400/v1"
# why: what Rich writes for the terminal's own dim and cyan, and at a style's end
DIM, CYAN, END = "\x1b[2m", "\x1b[36m", "\x1b[0m"
# why: the slowest round trip's cell in the rich ring table: its bar full length in the terminal's own colour, its
# time the accent and its mark dim
SLOWEST = f"{BAR * 20}{CYAN}  12.0 ms{END}{DIM} slowest{END}"


class ClosingTerminal(io.StringIO):
    """A terminal whose writes fail once it has closed, as a closed terminal's do."""

    closed_now = False

    @override
    def write(self, text: str) -> int:
        if self.closed_now:
            raise BrokenPipeError(32, "Broken pipe")
        return super().write(text)


@pytest.mark.unit
@pytest.mark.assertion("UP-6")
def test_the_plain_form_puts_the_endpoint_alone_on_stdout_and_every_line_in_the_log(tmp_path):
    """The user's terminal gets the step, the failure and its fix, a line per machine and one status line in the
    first STATUS_EVERY_S, and stdout gets only the endpoint, so `URL=$(up ...)` works; the log gets every line, both
    status lines among them. A status line every call would flood a terminal, and a step line on stdout would break
    the endpoint's capture."""
    err, out = io.StringIO(), io.StringIO()
    lines = Lines(tmp_path / "lines.log", err=err, out=out, rich=False)
    lines.step("rent", "3 candidates, 3 stages")
    lines.stop("failed: the tail's setup didn't pass; see up.log in the run's folder", fix="down 1a2b")
    lines.ring(ROWS)
    lines.status(STATUS, now_s=0.0)
    lines.status(STATUS, now_s=60.0)
    lines.answer("http://localhost:8400/v1")
    lines.close()
    said = [
        "rent    3 candidates, 3 stages",
        "failed: the tail's setup didn't pass; see up.log in the run's folder",
        "fix     down 1a2b",
        "        machine 1 to 2  Prague       5.0 ms round trip",
        "        machine 2 to 3  Frankfurt   12.0 ms",
        "        machine 3 to 1  Vienna       7.5 ms",
        f"status  {RATE}",
        f"        {MONEY}",
    ]
    assert err.getvalue().splitlines() == said
    assert out.getvalue() == "http://localhost:8400/v1\n"
    logged = (tmp_path / "lines.log").read_text(encoding="utf-8").splitlines()
    assert logged == [*said, f"status  {RATE}", f"        {MONEY}", "http://localhost:8400/v1"]


@pytest.mark.unit
@pytest.mark.assertion("UP-6")
@pytest.mark.parametrize(("out_closes", "captured"), [(True, ""), (False, f"{URL}\n")], ids=["both", "stderr alone"])
def test_a_terminal_that_closes_under_the_run_leaves_the_log_taking_every_line(tmp_path, out_closes, captured):
    """Once the terminal's writes fail, the run goes on: later lines and the endpoint go to the log and raise
    nothing, and while stdout still takes writes the endpoint reaches it. A raise there would end the serving and
    tear the ring down because a laptop's terminal closed, and an endpoint held back once stderr's reader has gone
    would leave a caller that captures stdout, `URL=$(up ...)`, with nothing."""
    err, out = ClosingTerminal(), ClosingTerminal()
    lines = Lines(tmp_path / "lines.log", err=err, out=out, rich=False)
    lines.step("rent", "before")
    err.closed_now, out.closed_now = True, out_closes
    lines.step("serve", "after")
    lines.answer(URL)
    lines.close()
    assert (err.getvalue(), out.getvalue()) == ("rent    before\n", captured)
    logged = (tmp_path / "lines.log").read_text(encoding="utf-8").splitlines()
    assert logged == ["rent    before", "serve   after", URL]


@pytest.mark.unit
@pytest.mark.assertion("UP-6")
def test_a_log_that_refuses_a_write_leaves_the_terminal_taking_every_line(tmp_path):
    """A run's log whose writes fail, as on a full disk (here a pipe whose reader has gone), raises nothing out of
    the line that met it, nor out of a later endpoint or the close: `up`'s failure line and its `down` line come before
    the teardown, and the endpoint before the serving, so a raise there would skip the teardown and leave every box
    billing. The terminal takes that line and every one after it, and stdout the endpoint."""
    log = tmp_path / "lines.log"
    os.mkfifo(log)
    reader = os.open(log, os.O_RDONLY | os.O_NONBLOCK)
    err, out = io.StringIO(), io.StringIO()
    lines = Lines(log, err=err, out=out, rich=False)
    os.close(reader)
    lines.stop("failed: the serving ended")
    lines.answer(URL)
    lines.step("down", "copying")
    lines.close()
    assert (err.getvalue().splitlines(), out.getvalue()) == (
        ["failed: the serving ended", "down    copying"],
        f"{URL}\n",
    )


@pytest.mark.unit
@pytest.mark.assertion("UP-6")
@pytest.mark.parametrize(
    ("ring", "rows"),
    [
        (
            ROWS,
            [
                f"{DIM}╭─▶{END}  1        Prague     {BAR * 8}{' ' * 12}   5.0 ms",
                f"{DIM}│  {END}  2        Frankfurt  {SLOWEST}",
                f"{DIM}╰──{END}  3        Vienna     {BAR * 12}{' ' * 8}   7.5 ms",
            ],
        ),
        (
            [replace(row, place="Prague") for row in ROWS],
            [
                f"{DIM}╭─▶{END}  1        {BAR * 8}{' ' * 12}   5.0 ms",
                f"{DIM}│  {END}  2        {SLOWEST}",
                f"{DIM}╰──{END}  3        {BAR * 12}{' ' * 8}   7.5 ms",
            ],
        ),
    ],
    ids=["three cities", "one city"],
)
def test_the_ring_table_marks_the_slowest_round_trip_and_names_cities_only_across_them(ring, rows):
    """In the terminal's 16 colours, the ring table marks the 12.0 ms round trip, machine 2's, as the slowest, its time
    the one number in the accent and every bar in the terminal's own colour, and names each machine's city only when
    the ring spans more than one, since the `choose` line names a single city once. The header, Rich's layout of dim
    cells, is left out. A mark or the accent on another row would send the user after the wrong machine, a cyan bar
    beside the time would spread the accent past its one number, and a city column repeating one city is noise."""
    drawn_to = io.StringIO()
    Console(file=drawn_to, width=100, color_system="standard", no_color=False).print(ring_table(ring))
    assert [line.rstrip() for line in drawn_to.getvalue().splitlines()[1:]] == rows


@pytest.mark.unit
@pytest.mark.assertion("UP-6")
@pytest.mark.parametrize(
    ("status", "rate"),
    [
        (
            STATUS,
            (
                f"{DIM}rate{END}    {CYAN}12.3 tok/s{END} per sequence (median of 4 prompts)   3.2 tokens a step   "
                "50% of drafts accepted"
            ),
        ),
        (replace(STATUS, tok_s=None, requests=0, e_c=None), f"{DIM}rate{END}    no answer has streamed twice yet"),
    ],
    ids=["serving", "before a second delivery"],
)
def test_the_rich_footer_shows_the_rate_over_its_requests_the_lap_and_the_spend(status, rate):
    """The rich form's footer gives the median rate with the requests it is over and the acceptance beside it, the
    lap, and the spend against the cap with the time left, each line's word dim and the rate and the lap in the
    accent; before any request has a second delivery it says so and shows no number. A footer that drew 0.0 tok/s
    there would read as a dead ring, one that left out the count would pass one request's rate off as the ring's, and
    a colour past its budget, as on E[C], would pull the eye off the rate."""
    drawn_to = io.StringIO()
    Console(file=drawn_to, width=100, color_system="standard", no_color=False).print(footer(status))
    drawn = drawn_to.getvalue().splitlines()
    assert drawn == [
        rate,
        f"{DIM}ring{END}    messages go round it in {CYAN}24.5 ms{END}",
        f"{DIM}spend{END}   1.50 USD so far, 1 h 05 min left",
    ]
