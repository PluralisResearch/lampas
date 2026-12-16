"""What a run command shows while it waits (WAIT-1): on a terminal, two live lines under the last final line while a
step runs, the step's and the run's, and a part's datasets above them, then each step's final line in their place;
every final line in the run's log; once a run fails, that it is ending. Real Lines, a stream that says it is a terminal
so Rich draws its live region as on one, and a placement of three fake boxes whose ownership log prices the money; the
clock is the fake one."""

import io
import re
import shutil
import time
from datetime import UTC, datetime
from typing import override

import pytest

from pluralis.cli import models, progress, runs, views
from pluralis.cli.console import Lines, Status
from pluralis.cli.costs import Traffic
from pluralis.cli.names import command
from pluralis.cli.run_said import part_heading, stop_lines
from pluralis.cli.run_steps import plan_of, seed_words, told_plan
from pluralis.cli.up_inputs import Shape
from pluralis.cli.waiting import Waiting
from pluralis.cli.waits import FAILED, Dataset, Timing
from pluralis.testing.clock import FakeClock

NS_PER_S = 1_000_000_000
# why: Rich's cursor moves, erases and colours, which leave the text each frame drew
CSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
ERASE = "\x1b[2K"
# why: the stop line's guard time, today's clock time or, after 20:00 UTC, tomorrow's with its day
STOP_LINE = (
    r"        each machine also shuts itself down at (\w{3} \d{1,2} \w{3}, )?\d\d:\d\d UTC"
    r" if the run is still going then"
)
# units: seconds a redraw of the waiting view may take to land, REDRAW_S apart, with time to spare on a loaded runner
REDRAWN_WITHIN_S = 10.0
# why: Flash's 76 GB stage on each of the three fake boxes, as each one's fetch record shows it downloaded
WEIGHTS = dict.fromkeys(("b1", "b2", "b3"), 76 * 10**9)
# why: a part's status at 13 min: 51 prompts home, chat and writing finished, maths part way, agent turns not started
STATUS = Status(
    tok_s=60.0,
    requests=51,
    e_c=3.5,
    accepted=0.5,
    lap_ms=13.5,
    spent_usd=0.31,
    minutes_left=200.0,
    prompts_done=51,
    datasets=(
        Dataset(label="prose", done=30, total=30, tok_s=57.1, first_token_s=0.42, e_c=3.12, accepted=0.46),
        Dataset(label="reasoning", done=18, total=30, tok_s=74.9, first_token_s=0.22, e_c=4.15, accepted=0.61),
        Dataset(label="agentic turn", done=0, total=30),
    ),
)


# why: each step's p10, p50 and p90 in seconds and its runs, a measurement's per prompt, so the estimates and times
# below are derived by hand from these and not from the times the CLI ships, which each new run moves
TIMES = {
    "seed": (90, 103, 346, 7),
    "check": (13, 24, 31, 7),
    "probe": (206, 333, 353, 7),
    "burst": (380, 383, 392, 7),
    "choose": (0, 0, 0, 7),
    "trace": (18, 32, 37, 6),
    "qualify": (71, 74, 79, 3),
    "release": (14, 34, 44, 3),
    "install": (433, 500, 524, 3),
    "weights": (573, 668, 763, 2),
    "part": (11.9, 14.9, 18.2, 8),
    "down": (154, 155.5, 157, 2),
}
TIMINGS = {
    name: Timing(unit="requests" if name == "part" else "", p10_s=p10, p50_s=p50, p90_s=p90, runs=count)
    for name, (p10, p50, p90, count) in TIMES.items()
}


class Terminal(io.StringIO):
    """A stream that says it is a terminal, so Rich redraws its live region in place on it as on a real one."""

    @override
    def isatty(self) -> bool:
        return True


def shown(drawn: str) -> list[str]:
    """Each line the terminal showed in `drawn`, every frame Rich redrew among them, as text."""
    return [line.rstrip() for line in CSI.sub("", drawn.replace("\r", "\n")).splitlines()]


@pytest.fixture
def terminal(monkeypatch: pytest.MonkeyPatch) -> Terminal:
    """A terminal 100 columns wide that takes colour, so Rich draws its live region on it as on a real one."""
    monkeypatch.setenv("COLUMNS", "100")
    monkeypatch.setenv("TERM", "xterm-256color")
    monkeypatch.delenv("NO_COLOR", raising=False)
    return Terminal()


def redrawn(err: Terminal, line: str) -> None:
    """Wait until the waiting view has drawn `line`, a pattern, REDRAWN_WITHIN_S at most, since its own thread redraws
    it."""
    end_s = time.monotonic() + REDRAWN_WITHIN_S
    while not any(re.fullmatch(line, each) for each in shown(err.getvalue())) and time.monotonic() < end_s:
        time.sleep(views.REDRAW_S)


@pytest.mark.model
@pytest.mark.assertion("WAIT-1")
def test_a_run_shows_each_step_live_then_leaves_its_final_line(fake_net, tmp_path, terminal):
    """A Flash benchmark's plan says its time by phase and how to stop it; while the round trips are timed the
    terminal shows the step, its time and our runs' estimate, then the run's phase, time left and money against the
    cap, and the step's final line takes their place; while the benchmark measures, the maths and agent turns rows sit
    above the two lines under the part's heading and its table's header, the plain status says its rate, tokens a
    step and acceptance, and chat and writing, finished, prints its row once as a final line. The money is the
    boxes' 0.30 USD/h over the 220 s since they were rented, then, once the watch hands the view the ring's traffic,
    their 1,000 s and the three stages' 76 GB of weights at the boxes' 0.001 USD/GB, 0.31 USD, which the status says
    too. A view that drew nothing would leave a long step looking stuck, one that stayed would put a stale frame in the
    scrollback, a wrong time left or spend would mislead the user about the run, a run line that priced the boxes'
    hours alone would say 0.08 USD against the status's 0.31, and a finished dataset left in the table would hide the
    ones still measuring."""
    run_dir = tmp_path / "a1b2"
    shutil.copytree(fake_net(["b1", "b2", "b3"]).placed(tmp_path / "vast"), run_dir / runs.PLACE)
    clock = FakeClock(start_wall=datetime.now(UTC))
    waits = Waiting(clock, TIMINGS)
    lines = Lines(tmp_path / "lines.log", err=terminal, out=io.StringIO(), rich=True, waits=waits)
    plan = plan_of([("the 20-prompt check", 20.0), ("the benchmark", 419.0)])
    shape = Shape(stages=3, drafts=5, stage_gb=76)
    seed = seed_words(
        run_dir / runs.PLACE,
        owner="erfan",
        purpose="bench",
        hours=4.0,
        model=models.NAMES["deepseek-v4-flash"],
        shape=shape,
    )
    live = [
        r"rtt     \S timing round trips between every pair of machines   2 min 40 s, usually 3 to 6 min",
        r"run     finding, 3 min in, about 2 h 23 min left   0\.02 USD so far, 0\.30 USD/h",
        r"        maths {13}18 of 30 {3}74\.9 {11}0\.22 s {12}4\.2 {14}61%",
        r"        agent turns {8}0 of 30",
        r"measure \S the benchmark: 51 of 419 prompts   13 min 00 s, usually 1 h 25 min to 2 h 05 min",
        r"run     measuring, 16 min in, about 1 h 34 min left   0\.31 USD so far, 0\.30 USD/h",
    ]

    with progress.listening(lines.progressed):
        told_plan(lines, run_dir, seed, plan, 0.80)
        clock.advance(ns=60 * NS_PER_S)
        with lines.running("probe"):
            clock.advance(ns=160 * NS_PER_S)
            redrawn(terminal, live[1])
        for word, text in part_heading("the benchmark", 419, {"prose": 30, "reasoning": 30, "agentic turn": 30}):
            lines.step(word, text)
        with lines.running("part", name="the benchmark", total=419.0, unit="prompts"):
            clock.advance(ns=780 * NS_PER_S)
            waits.served(["b1", "b2", "b3"], Traffic(prompt_tokens=0, rounds=0, weight_bytes=WEIGHTS))
            lines.status(STATUS, now_s=0.0)
            redrawn(terminal, live[-1])
    lines.close()

    drawn = terminal.getvalue()
    logged = (tmp_path / "lines.log").read_text().splitlines()
    assert [any(re.fullmatch(each, line) for line in shown(drawn)) for each in live] == [True] * len(live)
    assert "run     " not in CSI.sub("", drawn.rpartition(ERASE)[2])
    assert sum("chat and writing" in line for line in shown(drawn)) == 1
    # why: finding is seed, check, probe, burst, choose, trace, qualify and release, 983 s, so the pool at 0.80 USD/h
    # costs 0.80 x 983 / 3600 = 0.22 USD while the search runs
    final = [
        "search  rents 7 machines for about 15 min, about 0.22 USD, to time the connections between them",
        "        it may find no 3 that connect fast enough; then every machine shuts down and the run ends",
        "time    about 2 h 27 min: finding 15 min, loading 20 min, measuring 1 h 50 min, ending 3 min",
        f"stop    Ctrl-C ends the run and shuts down every machine; from another terminal, {command()} down a1b2",
        STOP_LINE,
        "rtt     timed round trips between every pair of machines in 2 min 40 s",
        "measure the benchmark: 419 prompts over 3 datasets",
        "        dataset            prompts  tok/s  first token p95  tokens a step  drafts accepted",
        r"status  60\.0 tok/s per sequence \(median of 51 prompts\), 3\.5 tokens a step, 50% of drafts accepted",
        "        0.31 USD so far, 3 h 20 min left",
        r"        chat and writing  30 of 30 {3}57\.1 {11}0\.42 s {12}3\.1 {14}46%",
    ]
    assert [re.fullmatch(each, line) is not None for each, line in zip(final, logged, strict=True)] == [True] * 11


@pytest.mark.model
@pytest.mark.assertion("WAIT-1")
def test_a_run_that_fails_says_it_is_ending_and_counts_down_only_the_release(fake_net, tmp_path, terminal):
    """A run whose round trips fail 3 min 40 s in says, while the release shuts its machines down, that it is ending
    after a failure with under 1 min left: the release's 34 s median less its 10 s so far, and none of the plan's
    later steps. A view that took the ending release for the setup's would say "finding, 3 min in, about 2 h 07 min
    left", the setup, the benchmark and the teardown still to come, for a run that is about to end."""
    run_dir = tmp_path / "a1b2"
    shutil.copytree(fake_net(["b1", "b2", "b3"]).placed(tmp_path / "vast"), run_dir / runs.PLACE)
    clock = FakeClock(start_wall=datetime.now(UTC))
    waits = Waiting(clock, TIMINGS)
    lines = Lines(tmp_path / "lines.log", err=terminal, out=io.StringIO(), rich=True, waits=waits)
    waits.planned(plan_of([("the benchmark", 419.0)]), place_dir=run_dir / runs.PLACE)
    ending = r"run     ending after a failure, 3 min in, under 1 min left   0\.02 USD so far, 0\.30 USD/h"

    clock.advance(ns=60 * NS_PER_S)
    with lines.running("probe") as probe:
        clock.advance(ns=160 * NS_PER_S)
        probe.failed = True
    lines.ending(FAILED)
    with lines.running("release"):
        clock.advance(ns=10 * NS_PER_S)
        redrawn(terminal, ending)
    lines.close()

    assert any(re.fullmatch(ending, line) for line in shown(terminal.getvalue()))


@pytest.mark.unit
@pytest.mark.assertion("WAIT-1")
@pytest.mark.parametrize(
    ("hours", "until"),
    [(4.0, "18:05 UTC"), (48.0, "Sat 28 Nov, 14:05 UTC")],
    ids=["later the same day", "two days on, reproduce's default"],
)
def test_the_stop_line_names_the_day_each_machine_shuts_itself_down_unless_it_is_today(hours, until):
    """A run started at 14:05 UTC on Thursday 26 November whose guards are armed for 4 h says its machines shut
    themselves down at 18:05 UTC, and one armed for 48 h, `reproduce`'s default, names that day too. A clock time with
    no day two days out reads as today's, so the user would expect the machines to stop billing two days early."""
    started = datetime(2026, 11, 26, 14, 5, tzinfo=UTC)

    said = stop_lines("b96e", hours, started)[1]

    assert said == f"each machine also shuts itself down at {until} if the run is still going then"
