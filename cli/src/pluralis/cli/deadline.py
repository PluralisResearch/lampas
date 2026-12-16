"""A rental's deadline, fixed once: the hours it may run, the UTC instant they end, and that instant on this machine's
monotonic clock, from which every wait before its teardown takes what is left. A command that rents fixes one as it
starts (`Deadline.after`, `pluralis.cli.provision`), and a later command reads one a record fixed (`Deadline.at`),
as ring placement's steps and the cross-box ring's launcher read the seed's. A deadline that a confirmed extension can
move while a step runs reads its latest instant each time a step asks what is left (`later`), never earlier than the
one fixed, so a wait begun before the extension runs on to the new instant.

A wait before the teardown takes one `Wait`: the end of its time on the monotonic clock, never after the rental's
deadline, and the stop that ends it at once, such as the operator's interrupt. Every call, pause, process and lock of
the wait reads both from it, so no step of it can take one and forget the other.

A command that reads a clock a test moves takes a `Clock`, the engine's clock port's two readings (`ClockPort`), so
the test kit's fake clock stands in for it, and the command imports no engine code.
"""

import contextlib
import math
import subprocess
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Final, Protocol, Self

from pluralis.cli import stops
from pluralis.cli.stops import LOOK_S, ended_with_session, held

NS_PER_S: Final = 1_000_000_000


class Clock(Protocol):
    """The two clocks a command reads: the wall clock for timestamps and the monotonic clock for durations and
    deadlines."""

    def wall(self) -> datetime:
        """The wall-clock time, timezone-aware, in UTC."""
        ...

    def monotonic_ns(self) -> int:
        """A monotonic reading in nanoseconds that never decreases; only differences of two readings mean anything."""
        ...


class SystemClock:
    """The system's two clocks: `datetime.now(UTC)` and `time.monotonic_ns()`."""

    def wall(self) -> datetime:
        """The wall-clock time, timezone-aware, in UTC."""
        return datetime.now(UTC)

    def monotonic_ns(self) -> int:
        """The operating system's monotonic clock, in nanoseconds."""
        return time.monotonic_ns()


@dataclass(frozen=True, slots=True, kw_only=True)
class Deadline:
    """When a rental must end, fixed once as its command starts: the hours it may run and the instant they end, in UTC
    epoch seconds for the offer rule and the box's guard, and on this machine's monotonic clock for its waits."""

    hours: float
    utc: int
    monotonic: float
    # why: the instant a moved deadline ends at now, UTC epoch seconds, read again at each ask, None for a fixed one
    later: Callable[[], float] | None = field(default=None, compare=False, repr=False)

    @classmethod
    def after(cls, hours: float, clock: Clock | None = None) -> Self:
        """The deadline `hours` from now on `clock`, the system's clocks when none is given, its UTC instant a whole
        second, which the guard's shell counts down to."""
        now, monotonic = (
            (time.time(), time.monotonic())
            if clock is None
            else (clock.wall().timestamp(), clock.monotonic_ns() / NS_PER_S)
        )
        utc = math.floor(now + hours * 3600.0)
        return cls(hours=hours, utc=utc, monotonic=monotonic + (utc - now))

    @classmethod
    def at(cls, utc: float, hours: float, *, later: Callable[[], float] | None = None) -> Self:
        """The deadline a record fixed at `utc`, UTC epoch seconds, for a rental of `hours`, as a later command reads
        it from a placement's seed; its instant on this machine's monotonic clock is read off the two clocks now. With
        `later`, it moves to each instant `later` reads, as a confirmed extension moves a placement's."""
        return cls(hours=hours, utc=math.floor(utc), monotonic=time.monotonic() + (utc - time.time()), later=later)

    @property
    def iso(self) -> str:
        """The deadline's UTC instant as an ISO time, as a record writes it."""
        return datetime.fromtimestamp(self.utc, UTC).isoformat()

    def left_s(self) -> float:
        """The seconds left before the deadline on the monotonic clock, 0 or less once it has passed; for one that
        moves, before the later of its fixed instant and the one `later` reads now."""
        left = self.monotonic - time.monotonic()
        return left if self.later is None else max(left, self.later() - time.time())

    def bound(self, seconds: float) -> float:
        """At most `seconds` and at most what is left before the deadline; 0 once it has passed, so no call starts."""
        return max(0.0, min(seconds, self.left_s()))


@dataclass(frozen=True, slots=True)
class Wait:
    """A wait that ends at `ends`, an instant on this machine's monotonic clock, or at once when `stop` is set,
    whichever comes first, and in a worker of a pool at once as the operator's stop reaches the pool, by raising
    KeyboardInterrupt at its next look (`pluralis.cli.stops.check`). Every call it makes runs within what is left
    (`left_s`) and every pause wakes at either stop (`pause`), so neither the rental's deadline nor an interrupt is a
    bound a step can leave out, whichever thread runs it. Made with a deadline (`of`), it never ends after the
    deadline."""

    ends: float
    stop: threading.Event | None = None

    @classmethod
    def of(cls, seconds: float, *, deadline: Deadline | None = None, stop: threading.Event | None = None) -> Self:
        """A wait of at most `seconds` from now, and at most what is left before `deadline` when one is given, ended
        at once by `stop`."""
        bound = seconds if deadline is None else deadline.bound(seconds)
        return cls(ends=time.monotonic() + bound, stop=stop)

    @property
    def stopped(self) -> bool:
        """Whether the wait's stop is set."""
        return self.stop is not None and self.stop.is_set()

    def left_s(self) -> float:
        """The seconds left: 0 once the stop is set or the end has passed, so no call starts; KeyboardInterrupt in a
        worker of a pool the operator's stop has reached (`pluralis.cli.stops.check`), so a call that looks here ends
        at its next look."""
        stops.check()
        return 0.0 if self.stopped else max(0.0, self.ends - time.monotonic())

    def pause(self, seconds: float) -> bool:
        """Sleep `seconds`, or less when the wait ends first, waking at once when its stop is set, and in a worker of
        a pool raising at once when the operator's stop reaches the pool (`pluralis.cli.stops.pause`); whether the
        wait is over, stopped or past its end."""
        if (left := min(seconds, self.left_s())) > 0:
            stops.pause(left, self.stop)
        return self.left_s() == 0

    def within(self, seconds: float) -> "Wait":
        """A wait of at most `seconds` from now inside this one, ended by the same stop."""
        return Wait(ends=min(self.ends, time.monotonic() + seconds), stop=self.stop)

    def acquired(self, lock: threading.Lock) -> bool:
        """Whether `lock` was taken before this wait ended, by its end or at once by its stop, looked at every
        LOOK_S."""
        while (left_s := self.left_s()) > 0:
            if lock.acquire(timeout=min(left_s, LOOK_S)):
                return True
        return False

    def run(self, argv: Sequence[str], *, env: Mapping[str, str] | None = None) -> subprocess.CompletedProcess[str]:
        """`argv` run within this wait, with no stdin and its output and errors read as text: the process once it
        ends, or `subprocess.TimeoutExpired` once the wait ends first, by its end or at once by its stop, looked at
        every LOOK_S, and at once, nothing started, when the wait has ended. The process runs in a session of its own,
        so the operator's ^C at the terminal never kills a call that a teardown which only notes it still needs
        (`pluralis.cli.stops.shielded`), and a stop that lands while it starts waits until it can be ended
        (`stops.held`). A process the wait ended, or one any exception leaves running, is killed with its whole session
        and reaped before this returns or the exception goes on."""
        if (span_s := self.left_s()) <= 0:
            raise subprocess.TimeoutExpired(argv, span_s)
        with (
            held() as release,
            subprocess.Popen(  # noqa: S603  # why: the caller's fixed program, its arguments a list, no shell
                argv,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                env=env,
                start_new_session=True,
            ) as child,
        ):
            try:  # why: a process this leaves running, however it ends, is killed with its session and reaped
                release()
                if (read := communicated(child, self.left_s)) is None:
                    raise subprocess.TimeoutExpired(argv, span_s)
                return subprocess.CompletedProcess(argv, child.returncode, *read)
            finally:
                ended_with_session(child)


def communicated[T: (str, bytes)](child: subprocess.Popen[T], left_s: Callable[[], float]) -> tuple[T, T] | None:
    """The output and errors of `child`, whose standard output and error are pipes, once it ends, read in looks of
    LOOK_S while `left_s()`, the seconds its wait has left, stays above 0; None once it doesn't first, the process
    still running. In a worker of a pool the operator's stop has reached, KeyboardInterrupt at the next look
    (`pluralis.cli.stops.check`). The caller kills and reaps a process this leaves running."""
    while (left := left_s()) > 0:
        stops.check()
        # boundary: a look that finds the process still running looks again while the wait lasts
        with contextlib.suppress(subprocess.TimeoutExpired):
            return child.communicate(timeout=min(left, LOOK_S))
    return None
