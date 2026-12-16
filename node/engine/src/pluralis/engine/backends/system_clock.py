"""The adapter behind `ClockPort` reads the system's two clocks, the wall clock in UTC and the monotonic clock in
nanoseconds.

Precedent: the test kit's fake clock (`pluralis.testing.clock.FakeClock`), whose two readings this adapter gives from
the operating system; CLOCKPORT-1 runs both through one suite. Left out: a clock source other than the standard
library's, which no part needs.
"""

import time
from datetime import UTC, datetime


class SystemClock:
    """`datetime.now(UTC)` and `time.monotonic_ns()`."""

    def wall(self) -> datetime:
        """The wall-clock time, timezone-aware, in UTC."""
        return datetime.now(UTC)

    def monotonic_ns(self) -> int:
        """The operating system's monotonic clock, in nanoseconds."""
        return time.monotonic_ns()
