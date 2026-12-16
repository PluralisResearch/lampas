"""The operator's stops while a command's steps run (RINGRUN-2): the first SIGINT, SIGTERM or SIGHUP raises
KeyboardInterrupt and each later one is only reported, so none cuts short the cleanup the first set going. The
signals are this process's own, raised with `signal.raise_signal`, two of them from inside the standard library, as
a box call's ssh starts and as a hold puts the stops' handlers back, or sent to one of its threads with
`signal.pthread_kill`, as the kernel hands a `kill` to that thread; an interrupt is also raised at a chosen line of the
wake's setup by a trace function, as an operator's interrupt lands there, and a wake is lost at `signal.pthread_kill`,
as one is when it lands before the main thread's wait began; nothing of ours is faked."""

import inspect
import signal
import subprocess
import sys
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from functools import partial
from types import FrameType
from typing import TYPE_CHECKING, Final

import pytest

from pluralis.cli.box import Box
from pluralis.cli.stops import STOPS, WAKE, held, interrupts, shielded, woken

# why: the trace function's type is typeshed's alone, with no module to import at run time
if TYPE_CHECKING:
    from _typeshed import TraceFunction

# units: s, how long the stopped thread waits for the main thread's interrupt before it ends without it; only a main
# thread that is never woken waits that out
UNWOKEN_S = 30.0
# units: s, how long a wake's forwarding thread may take to end once its setup was interrupted; one that is still
# running then reads a pipe nobody closes and never ends
FORWARDER_END_S = 5.0
# why: the thread `woken` starts to forward each stop to the main thread
FORWARDER: Final = "stops-wake"


def interrupted_twice(second: signal.Signals, finished: list[str]) -> None:
    """The steps' stops on, a SIGTERM, then `second` while the cleanup the first set going runs, which says when it
    has ended by `finished`."""
    with interrupts():
        try:
            signal.raise_signal(signal.SIGTERM)
        finally:
            signal.raise_signal(second)
            finished.append("cleanup")


def stop_in_the_steps() -> None:
    """Stops of the steps' own, nested as run's and keep's are, which a SIGTERM ends."""
    with interrupts():
        signal.raise_signal(signal.SIGTERM)


def stop_in_the_teardown() -> None:
    """Stops of the steps' own that end with no stop, then a SIGTERM in the teardown's shield, which only notes it."""
    with interrupts():
        pass
    signal.raise_signal(signal.SIGTERM)


def stop_before_the_steps() -> None:
    """A SIGTERM the teardown's shield notes before the steps' own stops take over, as one that lands while they are
    set up is, then those stops."""
    signal.raise_signal(signal.SIGTERM)
    with interrupts():
        pass


def stopped_again_after_the_shield(first: Callable[[], None], second: signal.Signals) -> list[str]:
    """A command's stops on and, inside them, run's and keep's shape: a shield around the steps and the teardown, in
    which `first` takes the command's first stop; once the shield has ended, `second`. What happened, in order."""
    happened: list[str] = []
    with interrupts():
        with shielded():
            try:
                first()
            except KeyboardInterrupt:
                happened.append("the steps ended")
        try:
            signal.raise_signal(second)
        except KeyboardInterrupt:
            happened.append("the command raised again")
        happened.append("the command ended")
    return happened


def held_through(first: signal.Signals, second: signal.Signals) -> None:
    """The steps' stops on, `first` and then `second` raised in a hold whose release is never called."""
    with interrupts(), held():
        signal.raise_signal(first)
        signal.raise_signal(second)


def stopped_as_the_stops_go_back(monkeypatch: pytest.MonkeyPatch) -> None:
    """A SIGTERM held, then the release called, which raises the stop whose handler it puts back first right after
    that handler is back, before it puts back the next."""
    real = signal.signal

    def second_back(earlier: int, stop: int, handler: Callable[[int, FrameType | None], object]) -> object:
        monkeypatch.setattr(signal, "signal", real)
        signal.raise_signal(earlier)
        return real(stop, handler)

    def first_back(stop: int, handler: Callable[[int, FrameType | None], object]) -> object:
        monkeypatch.setattr(signal, "signal", partial(second_back, stop))
        return real(stop, handler)

    with held() as release:
        signal.raise_signal(signal.SIGTERM)
        monkeypatch.setattr(signal, "signal", first_back)
        release()


def stopped_while_another_thread_runs() -> bool:
    """A worker sends itself SIGTERM while the main thread waits on its result inside the steps' stops: whether the
    worker still ran when the main thread's KeyboardInterrupt came."""
    inside, release = threading.Event(), threading.Event()

    def stopped_here() -> bool:
        inside.wait(UNWOKEN_S)
        signal.pthread_kill(threading.get_ident(), signal.SIGTERM)
        return release.wait(UNWOKEN_S)

    def waited_on_inside_the_stops() -> bool:
        # why: the worker's SIGTERM goes only once the stops' handlers are in place, since its default ends the process
        inside.set()
        return waited_on.result()

    with ThreadPoolExecutor(max_workers=1) as pool:
        waited_on = pool.submit(stopped_here)
        with pytest.raises(KeyboardInterrupt, match=r"^$"), interrupts():
            waited_on_inside_the_stops()
        still_running = not waited_on.done()
        release.set()
    return still_running


def setup_lines() -> list[int]:
    """The lines `woken` runs before its block's body, each once, in the order they first run: every place an
    interrupt can land while the wake is set up."""
    code = inspect.unwrap(woken).__code__
    lines: list[int] = []
    previous = sys.gettrace()

    def traced(frame: FrameType, event: str, _: object) -> "TraceFunction | None":
        if event == "return":
            # why: the generator's first return is its yield, where the setup ends
            frame.f_trace = None
            return None
        if event == "line" and frame.f_lineno not in lines:
            lines.append(frame.f_lineno)
        return traced

    def called(frame: FrameType, _event: str, _: object) -> "TraceFunction | None":
        return traced if frame.f_code is code and not lines else None

    sys.settrace(called)
    try:
        with woken():
            pass
    finally:
        sys.settrace(previous)
    return lines


def interrupted_at(line: int) -> None:
    """`woken` set up with a KeyboardInterrupt raised as its `line` starts, as an operator's interrupt lands there
    while Python's own handler still holds SIGINT."""
    code = inspect.unwrap(woken).__code__
    previous = sys.gettrace()

    def traced(frame: FrameType, event: str, _: object) -> "TraceFunction | None":
        if event == "line" and frame.f_lineno == line:
            raise KeyboardInterrupt
        return traced

    def called(frame: FrameType, _event: str, _: object) -> "TraceFunction | None":
        return traced if frame.f_code is code else None

    sys.settrace(called)
    try:
        with woken():
            pass
    finally:
        sys.settrace(previous)


@pytest.mark.unit
@pytest.mark.assertion("RINGRUN-2")
@pytest.mark.parametrize("second", [signal.SIGTERM, signal.SIGHUP, signal.SIGINT], ids=["sigterm", "sighup", "sigint"])
def test_a_stop_after_the_first_while_the_steps_run_cuts_no_cleanup_short(second, capsys):
    """A SIGTERM ends the steps with KeyboardInterrupt, and a second stop, SIGTERM, SIGHUP or SIGINT, while the first's
    cleanup runs is only reported, so the cleanup ends and the first interrupt goes on. A second stop that raised again
    would cut short the kill and reap of the box call the first interrupted, leaving its child running unreaped."""
    finished: list[str] = []

    with pytest.raises(KeyboardInterrupt, match=r"^$"):
        interrupted_twice(second, finished)

    assert (finished, "noted" in capsys.readouterr().out) == (["cleanup"], True)


@pytest.mark.unit
@pytest.mark.assertion("RENTAL-17")
@pytest.mark.parametrize(
    ("first", "happened"),
    [
        (stop_in_the_steps, ["the steps ended", "the command ended"]),
        (stop_in_the_teardown, ["the command ended"]),
        (stop_before_the_steps, ["the steps ended", "the command ended"]),
    ],
    ids=["first-in-the-steps", "first-in-the-teardown", "first-before-the-steps"],
)
def test_a_stop_after_the_teardowns_shield_is_only_noted_once_one_came(first, happened, capsys):
    """Once the stops of run's or keep's steps, nested in the command's inside the teardown's shield, took the first
    stop, or the shield noted it, a ^C after the shield is only noted, and steps whose stops start after the shield
    noted one end as they start. Nested stops that counted afresh would leave the command's armed, so that ^C would
    say no teardown could start, after the teardown had run, and cut short the record the command was writing; steps
    that ran on after a noted stop would only note every later one, the box billed until they ended."""
    shown = stopped_again_after_the_shield(first, signal.SIGINT)

    assert (shown, "noted: the steps already end" in capsys.readouterr().out) == (happened, True)


@pytest.mark.unit
@pytest.mark.assertion("RINGRUN-2")
def test_a_stop_another_thread_takes_ends_the_main_threads_wait_on_that_thread_at_once():
    """A SIGTERM taken by a thread other than the main one, while the main thread waits for that thread's result inside
    the steps' stops, raises KeyboardInterrupt in the main thread while that thread still runs. The kernel hands a
    `kill` to any thread that doesn't block it and only the main thread runs handlers, so stops that woke only the main
    thread's own wait let an operator's SIGTERM wait out a whole stage setup or probe ring, every box billed."""
    assert stopped_while_another_thread_runs()


@pytest.mark.unit
@pytest.mark.assertion("RINGRUN-2")
def test_a_wake_that_ends_no_wait_goes_again_until_the_main_thread_takes_it(monkeypatch):
    """The same stop with its first wake lost, as a wake is when it lands after the main thread let go of the
    interpreter and before its wait began, still raises in the main thread while the thread it waits on runs. A wake
    sent once left that main thread asleep until the thread it waited on ended: 30 s in #423's two merge groups, in
    the unit lane under coverage on two-CPU runners."""
    real = signal.pthread_kill
    lost: list[int] = []

    def first_wake_lost(thread_id: int, signum: int) -> None:
        if signum == WAKE and not lost:
            lost.append(signum)
            return
        real(thread_id, signum)

    monkeypatch.setattr(signal, "pthread_kill", first_wake_lost)
    still_running = stopped_while_another_thread_runs()

    assert (lost, still_running) == ([WAKE], True)


@pytest.mark.unit
@pytest.mark.assertion("RINGRUN-2")
@pytest.mark.timeout(60)
def test_an_interrupt_anywhere_in_the_wakes_setup_ends_it_at_once_and_leaves_no_thread_running():
    """An interrupt that lands at any line of the wake's setup raises at once and leaves no forwarding thread running
    and WAKE's handler as it was. A setup that took the interrupt after it started the thread and before it put the
    pipe's close ahead of the thread's join waited on that join forever, since the thread reads until the pipe closes,
    so the command never reached its teardown and every box billed; one interrupted just after the thread started left
    it reading an open pipe for the rest of the process."""
    lines = setup_lines()
    handler = signal.getsignal(WAKE)
    left: dict[int, str] = {}
    for line in lines:
        before = set(threading.enumerate())
        with pytest.raises(KeyboardInterrupt, match=r"^$"):
            interrupted_at(line)
        started = [thread for thread in threading.enumerate() if thread.name == FORWARDER and thread not in before]
        for thread in started:
            thread.join(FORWARDER_END_S)
        if running := [thread for thread in started if thread.is_alive()]:
            left[line] = f"{len(running)} forwarding thread running"
        if signal.getsignal(WAKE) != handler:
            left[line] = f"WAKE's handler is {signal.getsignal(WAKE)}"

    assert (len(lines) > 1, left) == (True, {})


@pytest.mark.model
@pytest.mark.assertion("RINGRUN-2")
def test_a_stop_while_a_box_calls_ssh_starts_ends_and_reaps_that_ssh_before_the_interrupt_goes_on(
    tmp_path, box_home, monkeypatch
):
    """A SIGTERM that arrives once a box call's ssh process exists, before `Popen` hands it back, kills that ssh and
    reaps it before the interrupt goes on. The stop is raised right after the real `_execute_child` starts the child,
    the one instant no test can reach by timing. A call that let it escape there left its ssh to the box running,
    unreaped, while the teardown ran, and one that held it until the ssh ended let the box's command run on to its
    end, as long as the call's deadline."""
    started: list[subprocess.Popen[str]] = []
    real = vars(subprocess.Popen)["_execute_child"]

    def started_then_stopped(child: subprocess.Popen[str], *rest: object) -> None:
        real(child, *rest)
        monkeypatch.setattr(subprocess.Popen, "_execute_child", real)
        started.append(child)
        signal.raise_signal(signal.SIGTERM)

    monkeypatch.setattr(subprocess.Popen, "_execute_child", started_then_stopped)

    with pytest.raises(KeyboardInterrupt, match=r"^$"), interrupts():
        Box(host="127.0.0.1", port=2222, run_dir=tmp_path).ssh("sleep 5", timeout_s=10.0)

    assert started[0].returncode == -signal.SIGKILL


@pytest.mark.unit
@pytest.mark.assertion("RINGRUN-2")
@pytest.mark.parametrize(
    ("first", "second", "noted"),
    [
        (signal.SIGTERM, signal.SIGHUP, "signal 1 noted"),
        (signal.SIGHUP, signal.SIGINT, "signal 2 noted"),
        (signal.SIGINT, signal.SIGTERM, "signal 15 noted"),
    ],
    ids=["sigterm-then-sighup", "sighup-then-sigint", "sigint-then-sigterm"],
)
def test_two_stops_held_until_the_block_ends_go_on_in_the_order_they_came(first, second, noted, capsys):
    """Two stops held through a block that never calls its release both go on as it ends, in the order they came:
    the first raises KeyboardInterrupt and the second is only reported. A hold that let either stop through would let
    it raise as a box call's child starts, and a release that stopped at the first one's interrupt, or went last in
    first out, would drop the second or raise it in the first one's place."""
    with pytest.raises(KeyboardInterrupt, match=r"^$"):
        held_through(first, second)

    assert noted in capsys.readouterr().out


@pytest.mark.unit
@pytest.mark.assertion("RINGRUN-2")
@pytest.mark.timeout(10)
def test_a_stop_while_held_stops_go_back_leaves_every_handler_where_it_was(monkeypatch, capsys):
    """A stop that raises while a release puts the stops' handlers back, after one is back and before the next,
    leaves every handler as it was once the block ends, and the SIGTERM held before it is reported. A release that
    lost the handler it was putting back left that stop on the hold, which took the held SIGTERM back each time it went
    on, so the release never returned and the teardown never ran."""
    with interrupts():
        before = [signal.getsignal(stop) for stop in STOPS]
        with pytest.raises(KeyboardInterrupt, match=r"^$"):
            stopped_as_the_stops_go_back(monkeypatch)
        after = [signal.getsignal(stop) for stop in STOPS]

    assert (after, "signal 15 noted" in capsys.readouterr().out) == (before, True)


@pytest.mark.unit
@pytest.mark.assertion("RINGRUN-2")
@pytest.mark.parametrize(
    ("stop", "disposition"),
    [(signal.SIGTERM, signal.SIG_DFL), (signal.SIGHUP, signal.SIG_IGN)],
    ids=["default", "ignored"],
)
def test_a_hold_leaves_a_stop_at_its_default_or_ignored_as_it_was(stop, disposition):
    """Inside a hold, a stop at its default stays at its default and an ignored one stays ignored: only a stop with a
    handler of this process's own is held. A hold that took a stop at its default would end the process only after a
    box call's ssh had started, leaving that ssh running, and one that took an ignored stop would start the ssh with
    that stop at its default, since exec puts a caught signal back to its default."""
    with ExitStack() as stack:
        stack.callback(signal.signal, stop, signal.signal(stop, disposition))
        with held():
            inside = signal.getsignal(stop)

    assert inside == disposition
