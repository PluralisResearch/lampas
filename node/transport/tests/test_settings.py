"""The bridge's settings boundary. A window override may narrow the production window, never widen it."""

import uuid

import pytest

from pluralis.transport import Transport


def memory_name() -> str:
    """A fresh name for a memory endpoint."""
    return f"endpoint-{uuid.uuid4().hex}"


@pytest.mark.assertion("CONFIG-3")
@pytest.mark.parametrize(
    ("window", "value"),
    [("decode_window", 17), ("decode_window", 0), ("prefill_window", 3), ("prefill_window", 0)],
    ids=["decode-widened", "decode-zero", "prefill-widened", "prefill-zero"],
)
def test_a_window_override_outside_the_production_window_is_refused_by_name(window, value):
    """A window above the production one lets a peer hold more frames than the pools were sized for, and a zero window
    never lets a frame through; a bridge that accepted either would hand the Rust transport a setting it never
    validated."""
    with pytest.raises(ValueError, match=f"{window} is {value}, outside its range"):
        Transport("memory", memory_name(), **{window: value})


@pytest.mark.assertion("CONFIG-3")
@pytest.mark.parametrize(
    ("window", "value"),
    [("decode_window", 1), ("decode_window", 16), ("prefill_window", 1), ("prefill_window", 2)],
    ids=["decode-one", "decode-production", "prefill-one", "prefill-production"],
)
def test_a_window_override_within_the_production_window_binds(window, value):
    """One frame and the production window itself are the bounds of the override; a check that refused either would
    leave a stage no window it could narrow to."""
    endpoint = Transport("memory", memory_name(), **{window: value})
    assert endpoint.address.startswith("endpoint-")
