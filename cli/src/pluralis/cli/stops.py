"""The operator's stops for the commands that rent boxes (the CLI's `box` group): an interrupt (SIGINT), SIGTERM and
SIGHUP each end a command's steps in its teardown, and none cuts a teardown short, so no box is left without the step
that proves what it holds and destroys or leaves it. A command whose work is a release, as `down`, `place release`
and `box destroy` are, takes every stop as a note (`releasing`). A stop this process ignores stays ignored in every
block here (`not_ignored`). A stop raises in the main thread alone, so the steps' other threads run in a pool of this
module's (`Threads`), whose workers it reaches at their next wait (`check`, `pause`, `exited`, `ready`)."""

import math
import os
import select
import signal
import socket
import subprocess
import threading
import time
from collections.abc import Callable, Generator, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from types import FrameType, TracebackType
from typing import Any, Final, override

from pluralis.cli.lines import say

# why: the signals an operator's session sends, each raised as an interrupt so the run's teardown follows it
STOPS: Final = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)
# why: a signal whose default is to be ignored, so a wake that lands after its handler went back does nothing, and
# that nothing else sends this process, which reads no socket's urgent data
WAKE: Final = signal.SIGURG
# units: bytes, one a signal; a read takes whatever numbers have come
WAKE_READ_BYTES: Final = 64
# units: s, how long a wake waits for the main thread to run WAKE's handler before it goes again; a wait the main
# thread begins just after a wake landed outlasts it by this much at most
WAKE_AGAIN_S: Final = 0.01
# why: the stops taken in each `interrupts` block that no other encloses, shared by the blocks and shields nested in
# it, as run's and keep's steps nest in the command's, so only a command's first stop raises, whichever block took it
TAKEN: Final[list[list[int]]] = []
# units: s. A wait that can't sleep on one event, such as a process's or a pause's on two stops, looks at what ends it
# every LOOK_S, the longest sleep between the looks of CPython's own Popen.wait
LOOK_S: Final = 0.05


class _Worker(threading.local):
    """The stop of the pool a thread works in (`Threads`), set as each of its workers starts; None in the main thread
    and in every thread no pool started."""

    stop: threading.Event | None = None


_WORKER: Final = _Worker()


class Threads(ThreadPoolExecutor):
    """The CLI's thread pool: `workers` threads, which the operator's stop ends as it ends the main thread's steps. A
    stop an `interrupts` block took (`taken`) that leaves the pool's block, or lands while the block's end joins the
    workers, cancels the work no worker has started and sets the pool's stop, and each wait a worker makes from then
    on raises KeyboardInterrupt (`check`): a box's or a provider's call is killed and reaped and a sleep or a socket's
    wait ends at its next look. The block then ends once every call it submitted has ended (`_joined`), within one
    look of the stop, so the steps' teardown runs at once and never beside a call. A pool made in a worker shares its
    pool's stop, so the stop reaches every thread under the block it left. A `finishing` pool, as the providers'
    destroys, extend's guard moves and the teardown's copies home are, ends none of its calls at a stop and starts
    each one queued, since a destroy cut short leaves its box billing, a guard move cut short can leave a box
    unguarded and a copy cut short loses its records. A stop that raises nowhere, as one a teardown or a release notes
    (`shielded`, `releasing`), ends nothing here, so no teardown's own pool is cut short; nor does an interrupt no such
    block took, as Python's own handler raises it outside every block here: the calls run to their own ends, the block
    waiting for them when the interrupt left its body and the interpreter at its exit when it landed in the join."""

    def __init__(self, workers: int, *, finishing: bool = False) -> None:
        # why: a finishing pool's stop is its own and nothing sets it, so no stop reaches its workers or a pool one of
        # them makes
        stop = threading.Event() if finishing else _WORKER.stop or threading.Event()
        super().__init__(max_workers=workers, initializer=_work_under, initargs=(stop,))
        self._stop, self._finishing = stop, finishing
        # why: the calls submitted that haven't ended, which the block's end waits for before it joins the workers
        self._calls: set[Future[Any]] = set()

    @override
    def submit[**P, T](self, fn: Callable[P, T], /, *args: P.args, **kwargs: P.kwargs) -> Future[T]:
        call = super().submit(fn, *args, **kwargs)
        # why: added before its callback is, so a call that has already ended leaves the set at once
        self._calls.add(call)
        call.add_done_callback(self._calls.discard)
        return call

    @override
    def __exit__(
        self, exc_type: type[BaseException] | None, exc_val: BaseException | None, exc_tb: TracebackType | None
    ) -> None:
        joined = False
        try:  # why: the operator's stop that lands while the workers are joined stops them, then the join goes on
            if exc_type is not None and issubclass(exc_type, KeyboardInterrupt) and taken():
                self._stopped()
            self._joined()
            joined = True
        finally:
            if not joined and taken():
                self._stopped()
                self._joined()

    def _joined(self) -> None:
        """Every call submitted has ended, then every worker. The calls are waited for first, each on its own future,
        since a stop that lands in a wait on a future leaves the worker as it was, where one that lands in CPython
        3.12's `Thread.join` marks the thread it joins as ended while it still runs (bpo-45274's handler), so the join
        after the stop, and the interpreter's own at exit, would not wait for that thread's call. A call cancelled
        before it started has no end to wait for, and `concurrent.futures.wait` never counts one `shutdown` cancelled
        as done, so it is skipped."""
        self.shutdown(wait=False)
        for call in tuple(self._calls):
            if not call.cancelled():
                call.exception()
        self.shutdown(wait=True)

    def _stopped(self) -> None:
        """No work starts that hasn't, and every wait of the workers raises from now on (`check`); a finishing pool
        goes on with all of its work."""
        if self._finishing:
            return
        # why: the queue is emptied before the stop is set, so no worker that ends its work at the stop starts more
        self.shutdown(wait=False, cancel_futures=True)
        self._stop.set()


def _work_under(stop: threading.Event) -> None:
    """A worker of the pool whose stop is `stop`, as it starts (`Threads`)."""
    _WORKER.stop = stop


def taken() -> bool:
    """Whether the `interrupts` block running now has taken the operator's stop, or a shield in it noted one
    (`TAKEN`)."""
    return bool(TAKEN and TAKEN[-1])


def check() -> None:
    """KeyboardInterrupt in a worker of a pool the operator's stop has reached (`Threads`), as the stop's own handler
    raises it in the main thread (`interrupts`); nothing in any other thread. Each of the CLI's waits looks here
    (`pause`, `exited`, `ready`, `pluralis.cli.deadline.Wait.left_s`), so a stop ends a worker's call in flight at its
    next look."""
    if (stop := _WORKER.stop) is not None and stop.is_set():
        raise KeyboardInterrupt


def pause(seconds: float, stop: threading.Event | None = None) -> None:
    """Sleep `seconds`, or less once the caller's `stop` is set, which wakes it at once outside a pool's workers; in a
    worker of a pool, KeyboardInterrupt as soon as the operator's stop reaches the pool (`check`), so no sleep of a
    worker outlasts it. A worker sleeps through `time.sleep` in slices of LOOK_S, as many as `seconds` holds, looking
    at both stops between them, so a `time.sleep` that returns at once, as a test's double of the clock does, ends it
    too."""
    if _WORKER.stop is None:
        if stop is None:
            time.sleep(seconds)
        else:
            stop.wait(seconds)
        return
    end = time.monotonic() + seconds
    for _ in range(math.ceil(seconds / LOOK_S)):
        check()
        if (left := end - time.monotonic()) <= 0 or (stop is not None and stop.is_set()):
            break
        time.sleep(min(left, LOOK_S))
    check()


def not_ignored() -> list[signal.Signals]:
    """The stops this process doesn't ignore, which a block here takes. One that is ignored, as `nohup` and `up` leave
    SIGHUP and a shell without job control leaves SIGINT in a command it runs in the background, stays ignored, since a
    handler set in its place would end the steps at a stop the process was told to ignore, whichever thread the kernel
    hands it to."""
    return [stop for stop in STOPS if signal.getsignal(stop) != signal.SIG_IGN]


def steps_noted(signum: int) -> None:
    """The operator's line for a stop after the first, in a command whose steps end in a teardown."""
    say(f"signal {signum} noted: the steps already end in their teardown")


def teardown_noted(signum: int) -> None:
    """The operator's line for a stop a teardown's shield notes (`shielded`)."""
    say(f"signal {signum} noted: the teardown runs on and ends the box")


@contextmanager
def interrupts(later: Callable[[int], None] = steps_noted) -> Generator[None]:
    """SIGTERM and SIGHUP raise KeyboardInterrupt as SIGINT does, while a command runs, so each ends in the teardown
    that takes an interrupt, and a closed terminal or a `kill` never leaves a box without one. A stop this process
    ignores stays ignored (`not_ignored`). Only the first raises, however these blocks nest (`TAKEN`): each one after
    it, or after one a shield inside them noted, is only reported, by `later` with its number, the caller's line for
    what its command does once stopped, so none cuts short what the first set going, the kill and reap of the box call
    it interrupted among them, which a second interrupt would leave running. A block that starts once a shield around
    it noted a stop raises at once, so the steps it holds never run. Each one wakes the main thread (`woken`), so it
    raises at once whichever thread the kernel handed it to."""
    taken: list[int] = TAKEN[-1] if TAKEN else []

    def first(signum: int, _: FrameType | None) -> None:
        if taken:
            later(signum)
            return
        taken.append(signum)
        raise KeyboardInterrupt

    with ExitStack() as stack:
        TAKEN.append(taken)
        stack.callback(TAKEN.pop)
        stack.enter_context(woken())
        for stop in not_ignored():
            stack.callback(signal.signal, stop, signal.signal(stop, first))
        if taken:
            raise KeyboardInterrupt
        yield


@contextmanager
def woken() -> Generator[None]:
    """Inside, each stop that arrives wakes the main thread with WAKE, whichever thread took it. The kernel hands a
    process's signal to any thread that doesn't block it, and Python runs a handler only in the main thread, at its
    next bytecode, so a main thread asleep in a wait on other threads (a pool's results, a join) would run a stop that
    another thread took only once those threads end, as long as a stage setup or a probe ring. Python writes each
    signal's number to its wakeup fd from the thread that took it; a thread here reads them and sends the main thread
    WAKE for each stop, which ends its wait, so the stop's handler runs. A stop the main thread took itself runs at
    once and its wake does nothing. A wake that lands after the main thread let go of the interpreter and before its
    wait began ends nothing, so each goes again every WAKE_AGAIN_S until the main thread has run WAKE's handler, which
    runs only once the stop's own has. As the block ends, the wakeup fd goes back first, then the thread forwards what
    is left and ends, and WAKE's handler goes back last, so no wake lands on a handler that isn't this one's. An
    interrupt anywhere in the setup ends it at once with no thread left reading."""
    read, write = os.pipe()
    os.set_blocking(write, False)
    # why: Python takes a wakeup fd only from the main thread, so this block runs there
    main = threading.get_ident()
    stops = {int(stop) for stop in STOPS}
    taken = True

    def woke(_signum: int, _frame: FrameType | None) -> None:
        # why: the main thread runs the signals it has taken in one pass, lowest number first, and WAKE's is above
        # every stop's, so this runs once the stop the wake came for has run its own handler
        nonlocal taken
        taken = True

    def forward() -> None:
        # why: the read ends once the pipe's write end is closed, and the read end is closed here after the last read,
        # so no close lands on a descriptor this thread still reads, even when the join below is cut short
        nonlocal taken
        try:
            while numbers := os.read(read, WAKE_READ_BYTES):
                if stops.intersection(numbers):
                    taken = False
                    while not taken:
                        signal.pthread_kill(main, WAKE)
                        time.sleep(WAKE_AGAIN_S)
        finally:
            os.close(read)

    forwarder = threading.Thread(target=forward, name="stops-wake", daemon=True)

    def ended() -> None:
        # why: the write end closes before the join, in one callback on the stack before the thread starts, so an
        # interrupt anywhere in the setup leaves no join waiting on an open pipe and no thread reading one
        os.close(write)
        if forwarder.ident is not None:
            forwarder.join()

    with ExitStack() as stack:
        stack.callback(signal.signal, WAKE, signal.signal(WAKE, woke))
        stack.callback(ended)
        forwarder.start()
        stack.callback(signal.set_wakeup_fd, signal.set_wakeup_fd(write, warn_on_full_buffer=False))
        yield


@contextmanager
def shielded(said: Callable[[int], None] = teardown_noted) -> Generator[Sequence[int]]:
    """While a teardown runs, an interrupt, SIGTERM or SIGHUP is only reported, by `said` with its number, so nothing
    cuts short the teardown that ends the box, and one this process ignores stays ignored (`not_ignored`). It yields
    the stops noted, in the order they came, so a caller that would go on past the teardown, as `renting.rent` does
    after a box destroyed for its CPU, ends there instead. Inside an `interrupts` block each one counts as taken there
    too, so no stop after the shield raises."""
    noted: list[int] = []

    def note(signum: int, _: FrameType | None) -> None:
        noted.append(signum)
        if TAKEN:
            TAKEN[-1].append(signum)
        said(signum)

    with ExitStack() as stack:
        for stop in not_ignored():
            stack.callback(signal.signal, stop, signal.signal(stop, note))
        yield noted


@contextmanager
def releasing(said: Callable[[int], None]) -> Generator[Sequence[int]]:
    """The block of a command whose work is a release, as `down`, `place release` and `box destroy` are: an interrupt,
    SIGTERM or SIGHUP, any number of them, is only noted and said by `said` with its number at once, whichever thread
    the kernel handed it to (`woken`), and none ends the block (`shielded`), so a ^C, a `kill` or a closed terminal
    never leaves a box the release began on billing until its guard, nor a destroy without its record. It yields the
    stops noted, in the order they came."""
    with woken(), shielded(said) as noted:
        yield noted


@contextmanager
def held(told: Callable[[], None] | None = None) -> Generator[Callable[[], None]]:
    """Inside, a stop is held rather than handled, and `told`, given one, runs once as the first is held, so a hold
    that lasts seconds says the stop was noted. Once the caller calls the release this yields, or as the block ends,
    every handler goes back and each held stop goes on to it in the order the stops came, a later one even after an
    earlier one raised. A box call, a call `pluralis.cli.deadline.Wait.run` makes (gcloud's, the AWS CLI's) and uvx's
    lookup each start their child while a stop is held and release it inside the `try` that kills and reaps that
    child, so no interrupt lands after the fork and before that `try`, where it would leave the child running and
    unreaped. Only a stop with a handler of this process's own is held. One at its default stays there: it ends this
    process wherever it lands, so holding it would only move that end past the child's start. An ignored one stays
    ignored, and the child inherits that at exec. Only the main thread runs signal handlers, so in any other thread
    nothing is held."""
    if threading.current_thread() is not threading.main_thread():
        yield lambda: None
        return
    arrived: list[int] = []
    found = {stop: handler for stop in STOPS if callable(handler := signal.getsignal(stop))}

    def hold(signum: int, _: FrameType | None) -> None:
        arrived.append(signum)
        if told is not None and len(arrived) == 1:
            told()

    def release() -> None:
        # why: `found` keeps every handler, so a stop whose handler raises while they go back leaves the rest to the
        # release as the block ends, and all are back before a held stop goes on, so none goes on to the hold itself
        for stop, handler in found.items():
            signal.signal(stop, handler)
        # why: an exit stack runs its callbacks last in first out, each one after another raised, so every held stop
        # goes on in the order it came
        with ExitStack() as delivered:
            while arrived:
                delivered.callback(signal.raise_signal, arrived.pop())

    with ExitStack() as stack:
        stack.callback(release)
        for stop in found:
            signal.signal(stop, hold)
        yield release


def exited[T: (str, bytes)](child: subprocess.Popen[T], timeout_s: float) -> None:
    """Return once `child` has exited, looked at every LOOK_S: subprocess.TimeoutExpired once `timeout_s` pass first,
    and in a worker of a pool the operator's stop has reached, KeyboardInterrupt at the next look (`pause`)."""
    end = time.monotonic() + timeout_s
    while child.poll() is None:
        if (left := end - time.monotonic()) <= 0:
            raise subprocess.TimeoutExpired(child.args, timeout_s)
        pause(min(left, LOOK_S))


def ready(sock: socket.socket, timeout_s: float, *, sending: bool = False) -> bool:
    """Whether `sock` has bytes to read, or with `sending` room to send, a connect's end among them, within
    `timeout_s`, looked at every LOOK_S: in a worker of a pool the operator's stop has reached, KeyboardInterrupt at
    the next look (`check`)."""
    reads, sends = ([], [sock]) if sending else ([sock], [])
    end = time.monotonic() + timeout_s
    while (left := end - time.monotonic()) > 0:
        check()
        readable, writable, _ = select.select(reads, sends, [], min(left, LOOK_S))
        if readable or writable:
            return True
    check()
    return False


def ended_with_session[T: (str, bytes)](child: subprocess.Popen[T]) -> None:
    """A child started in a session of its own, killed with that whole session while it still runs, since no stop from
    the terminal reaches it, then reaped. A child that has ended is reaped by the look and never signalled, since macOS
    refuses a kill of a group whose only member is its unreaped leader."""
    if child.poll() is None:
        os.killpg(child.pid, signal.SIGKILL)
        child.wait()
