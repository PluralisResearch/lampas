"""The tail writes only the prompt positions a draft reads into DSpark's window (TAIL-5), on the tiny DeepSeek V4 on
the CPU; the case and its twin state are `pluralis.testing.tail_window`'s, which the gpu lane runs on CUDA."""

import pytest

from pluralis.engine.backends.cpu import CpuBackend
from pluralis.testing.tail_window import window_case


@pytest.mark.assertion("TAIL-5")
@pytest.mark.parametrize(
    ("chunk", "calls"),
    [
        pytest.param(
            16,
            (("advance", 0, 16), ("advance", 16, 8), ("commit", 24, 8), ("commit", 32, 8)),
            id="the-lanes-16-split-mid-prompt",
        ),
        pytest.param(
            10,
            (("advance", 0, 10), ("advance", 10, 10), ("advance", 20, 4), ("commit", 24, 6), ("commit", 30, 10)),
            id="10-split-mid-prompt",
        ),
        pytest.param(20, (("advance", 0, 20), ("advance", 20, 4), ("commit", 24, 16)), id="20-split-in-the-last"),
    ],
)
def test_a_prompt_writes_only_the_window_and_drafts_what_writing_every_position_drafts(chunk, calls):
    """A 40-token prompt prefilled in chunks of 16, 10 or 20 positions advances positions 0 to 23 and commits 24 to 39,
    the 16 DSpark's window keeps, splitting the chunk that holds position 24 (a middle one, or the last at 20). Its
    state then counts 40 committed positions, and the windows of DSpark's three layers and the first block's three
    slots of logits equal by bits those of a twin state that committed every position, the kept ones in calls of the
    same widths. A tail that wrote every position fails the calls; one that sliced a split chunk's taps at the wrong
    offset, or advanced the wrong count, fails a window or the count."""
    backend = CpuBackend()
    case = window_case(backend, chunk)
    assert (case.calls, case.committed, case.windows, case.logits) == (
        calls,
        40,
        (None, None, None),
        (None, None, None),
    )
