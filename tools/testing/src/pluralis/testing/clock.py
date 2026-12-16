"""The fake clock is, with the rented box, the only double the test rules allow.

It is an adapter of `pluralis.engine.ports.ClockPort`. `wall()` is a timezone-aware UTC datetime, and
`monotonic_ns()` is an integer count of nanoseconds that never decreases. Both move only when a test calls
`advance`, and always together, so a deadline computed on one clock and checked on the other cannot drift in a test
while it holds in production. CLOCKPORT-1 runs this fake and the system clock through one suite.
"""

from datetime import UTC, datetime, timedelta

_NS_PER_US = 1_000


class NaiveStartError(ValueError):
    """The fake clock was started at a datetime without a timezone."""

    def __init__(self) -> None:
        super().__init__("the fake clock's start time must be timezone-aware; event timestamps are UTC")


class BackwardsError(ValueError):
    """A test asked a monotonic clock to move backwards, which no production clock does."""

    def __init__(self, ns: int) -> None:
        super().__init__(f"a monotonic clock never moves backwards; advance by ns >= 0, not {ns}")


class FakeClock:
    """A wall clock and a monotonic clock that move only when the test advances them, by the same interval.

    The wall reading has the microsecond resolution of `datetime`; it is the start time plus the whole microseconds of
    the total elapsed nanoseconds, so sub-microsecond advances accumulate instead of being dropped one by one.
    """

    def __init__(self, *, start_wall: datetime, start_monotonic_ns: int = 0) -> None:
        if start_wall.utcoffset() is None:
            raise NaiveStartError
        if start_monotonic_ns < 0:
            raise BackwardsError(start_monotonic_ns)
        self._start_wall = start_wall.astimezone(UTC)
        self._start_monotonic_ns = start_monotonic_ns
        self._elapsed_ns = 0

    def wall(self) -> datetime:
        """The wall-clock reading, timezone-aware, in UTC."""
        return self._start_wall + timedelta(microseconds=self._elapsed_ns // _NS_PER_US)

    def monotonic_ns(self) -> int:
        """The monotonic reading in nanoseconds."""
        return self._start_monotonic_ns + self._elapsed_ns

    def advance(self, *, ns: int) -> None:
        """Move both clocks forward by `ns` nanoseconds; a negative interval raises `BackwardsError`."""
        if ns < 0:
            raise BackwardsError(ns)
        self._elapsed_ns += ns
