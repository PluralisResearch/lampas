"""The fake clock and the system clock behind one ClockPort suite (CLOCKPORT-1), so a test on the fake cannot pass on a
behaviour the production clock lacks."""

from collections.abc import Callable
from datetime import UTC, datetime, timedelta

import pytest

from pluralis.engine.backends.system_clock import SystemClock
from pluralis.engine.ports import ClockPort
from pluralis.testing.clock import FakeClock

READINGS = 1_000
START = datetime(2030, 1, 1, tzinfo=UTC)
# units: nanoseconds; a still clock, the smallest step, and a step below one microsecond of the wall reading
FAKE_STEPS = (0, 1, 999)


def fake() -> tuple[ClockPort, Callable[[int], None]]:
    """The fake clock and the step that advances it between two readings."""
    clock = FakeClock(start_wall=START, start_monotonic_ns=17)
    return clock, lambda reading: clock.advance(ns=FAKE_STEPS[reading % len(FAKE_STEPS)])


def system() -> tuple[ClockPort, Callable[[int], None]]:
    """The system clock, which moves by itself between two readings."""
    return SystemClock(), lambda reading: None


@pytest.mark.unit
@pytest.mark.assertion("CLOCKPORT-1")
@pytest.mark.parametrize("make", [fake, system], ids=["fake-clock", "system-clock"])
def test_the_wall_reads_aware_utc_and_the_monotonic_reading_never_decreases(make):
    """Both clocks read the wall in UTC with a timezone and give integer monotonic readings that never decrease; a fake
    that returned naive datetimes or let its monotonic reading fall would pass tests the system clock fails."""
    clock, step = make()
    readings = []
    for reading in range(READINGS):
        readings.append(clock.monotonic_ns())
        step(reading)
    wall = clock.wall()
    assert all(isinstance(value, int) for value in readings)
    assert readings == sorted(readings)
    assert wall.tzinfo is UTC
    assert wall.utcoffset() == timedelta(0)
