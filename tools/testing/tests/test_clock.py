"""The fake clock is the one double every lane relies on, so its arithmetic is checked here, against hand values."""

from datetime import UTC, datetime, timedelta, timezone

import pytest

from pluralis.testing.clock import BackwardsError, FakeClock, NaiveStartError

START = datetime(2030, 1, 1, tzinfo=UTC)


@pytest.mark.unit
@pytest.mark.assertion("CLOCK-1")
@pytest.mark.parametrize(
    ("advances_ns", "expected_monotonic_ns", "expected_wall"),
    [
        pytest.param([1_000_000], 1_000_000, START + timedelta(milliseconds=1), id="one-millisecond"),
        pytest.param([400, 400, 400], 1_200, START + timedelta(microseconds=1), id="sub-microsecond-steps-accumulate"),
        pytest.param([0], 0, START, id="zero-advance"),
    ],
)
def test_advancing_moves_wall_and_monotonic_by_the_same_interval(advances_ns, expected_monotonic_ns, expected_wall):
    """Both readings move together; a fake whose clocks drifted apart would hide deadline bugs that compare a monotonic
    deadline with a wall timestamp, and one that dropped sub-microsecond steps would stall a busy-loop test forever."""
    clock = FakeClock(start_wall=START)
    for ns in advances_ns:
        clock.advance(ns=ns)
    assert clock.monotonic_ns() == expected_monotonic_ns
    assert clock.wall() == expected_wall


@pytest.mark.unit
@pytest.mark.assertion("CLOCK-2")
def test_a_negative_advance_is_refused_and_moves_nothing():
    """A monotonic clock never runs backwards; a fake that allowed it would let a test pass on a sequence no production
    clock can produce."""
    clock = FakeClock(start_wall=START, start_monotonic_ns=5)
    with pytest.raises(BackwardsError, match="never moves backwards"):
        clock.advance(ns=-1)
    assert clock.monotonic_ns() == 5
    assert clock.wall() == START


@pytest.mark.unit
@pytest.mark.assertion("CLOCK-2")
def test_a_negative_monotonic_start_is_refused():
    """A negative monotonic start is the same backwards clock, entered through the constructor."""
    with pytest.raises(BackwardsError, match="never moves backwards"):
        FakeClock(start_wall=START, start_monotonic_ns=-1)


@pytest.mark.unit
@pytest.mark.assertion("CLOCK-3")
def test_a_naive_start_time_is_refused():
    """Event timestamps are timezone-aware UTC; a naive start would leak naive datetimes into every event a test
    renders."""
    with pytest.raises(NaiveStartError, match="timezone-aware"):
        FakeClock(start_wall=datetime(2030, 1, 1))  # noqa: DTZ001  # why: the naive value is the input under test


@pytest.mark.unit
@pytest.mark.assertion("CLOCK-3")
def test_an_aware_start_reads_back_in_utc():
    """A start given in another zone reads back as the same instant in UTC, so rendered timestamps compare as text."""
    plus_two = timezone(timedelta(hours=2))
    clock = FakeClock(start_wall=datetime(2030, 1, 1, 2, tzinfo=plus_two))
    assert clock.wall() == START
    assert clock.wall().tzinfo is UTC
