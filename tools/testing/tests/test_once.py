"""A value computed once per key, its failure kept (`pluralis.testing.once`)."""

import pytest

from pluralis.testing.once import Once


class TimedOut(BaseException):
    """A failure outside `Exception`, as pytest-timeout's `Failed` is."""


PAST_THE_BOUND = "the stage ran past its bound"


@pytest.mark.unit
@pytest.mark.assertion("HEADROOM-5")
def test_a_computation_that_failed_fails_again_without_running_again():
    """A computation that raised a `BaseException`, as a test that pytest-timeout ended does, raises the same
    exception at the next call for its key and is not run again, while another key still computes. A cache that kept
    only successes would start a checkpoint step's hours of stage runs over at every later test."""
    calls: list[str] = []

    def compute(key: str) -> str:
        calls.append(key)
        if key == "flash":
            raise TimedOut(PAST_THE_BOUND)
        return key.upper()

    once = Once(compute)
    with pytest.raises(TimedOut, match=PAST_THE_BOUND):
        once("flash")
    with pytest.raises(TimedOut, match=PAST_THE_BOUND):
        once("flash")
    assert (once("pro"), once("pro"), calls) == ("PRO", "PRO", ["flash", "pro"])
