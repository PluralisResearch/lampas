"""The bug signature a record of batch variance is held to, as `jump_without_flip` applies it (JUMPFLIP-1)."""

import math

import pytest
import torch

from pluralis.testing.reference import Routes, jump_without_flip

# why: rows at positions 1 to 3 of a sequence whose routes cover positions 0 to 3, so a flip at position 0 lies before
# every row and one at position 3 behind the last row only
FIRST = 1
EXPECTED = [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]
MOVED = [[1.0, 0.001], [0.001, 1.0], [1.0, 1.001]]
# why: [1, 0.5] against [1, 1] is a relative error of 0.5 and a cosine of 0.9487, past 0.05 and 0.999
JUMP_AT_ROW_0 = [[1.0, 0.5], [0.0, 1.0], [1.0, 1.0]]
JUMP_AT_ROW_1 = [[1.0, 0.0], [0.5, 1.0], [1.0, 1.0]]
JUMP_AT_ROW_2 = [[1.0, 0.0], [0.0, 1.0], [1.0, 0.5]]
NAN_AT_ROW_1 = [[1.0, 0.0], [math.nan, 1.0], [1.0, 1.0]]
NO_FLIP = "no flip at or before it"


def routes(
    *, flips: tuple[tuple[int, int], ...] = (), apart: tuple[tuple[int, int], ...] = (), positions: int = 4
) -> Routes:
    """Two routed layers choosing experts {0, 1} and {2, 3} at every position from inputs of ones, with each of
    `flips`' layers at its position choosing {2, 4} instead, from the input [-1, 1] (a cosine of 0 to [1, 1]) where
    `apart` names it."""
    experts = torch.tensor([[0, 1], [2, 3]]).repeat(positions, 1, 1)
    inputs = torch.ones(positions, 2, 2)
    for flip in flips:
        experts[flip] = torch.tensor([2, 4])
    for flip in apart:
        inputs[flip] = torch.tensor([-1.0, 1.0])
    return Routes(experts=experts, inputs=inputs)


@pytest.mark.unit
@pytest.mark.assertion("JUMPFLIP-1")
@pytest.mark.parametrize(
    ("found", "found_routes", "outside"),
    [
        (MOVED, routes(), None),
        (JUMP_AT_ROW_2, routes(flips=((3, 1),)), None),
        (JUMP_AT_ROW_2, routes(flips=((0, 0),)), None),
        (JUMP_AT_ROW_1, routes(), f"row 1, position 2, past the margin with {NO_FLIP}"),
        (NAN_AT_ROW_1, routes(), f"row 1, position 2, past the margin with {NO_FLIP}"),
        (JUMP_AT_ROW_0, routes(flips=((3, 1),)), f"row 0, position 1, past the margin with {NO_FLIP}"),
        (
            JUMP_AT_ROW_2,
            routes(flips=((3, 1),), apart=((3, 1),)),
            "the first flip, routed layer 1 at position 3, has router inputs past the margin",
        ),
        (JUMP_AT_ROW_1, routes(flips=((1, 1), (3, 0)), apart=((3, 0),)), None),
        (
            JUMP_AT_ROW_2,
            routes(flips=((1, 0), (3, 1)), apart=((1, 0),)),
            "the first flip, routed layer 0 at position 1, has router inputs past the margin",
        ),
        (MOVED, routes(positions=3), "the routes cover 3 positions, short of the rows' 4"),
    ],
    ids=[
        "moved-by-rounding",
        "a-jump-behind-a-flip-at-its-position",
        "a-jump-behind-a-flip-before-the-rows",
        "a-jump-with-no-flip",
        "a-nan-with-no-flip",
        "a-jump-before-the-first-flip",
        "a-first-flip-from-another-input",
        "a-later-flip-from-another-input",
        "a-first-flip-from-another-input-before-one-from-rounding",
        "routes-short-of-the-rows",
    ],
)
def test_a_row_past_the_margin_passes_only_behind_a_flip_that_rounding_made(found, found_routes, outside):
    """A row moved by rounding passes, and so does a row past the margin behind a flip at its position or an earlier
    one whose router inputs sit within it, while a jump or a NaN with no flip at or before it, a jump before the first
    flip, a first flip whose router inputs point elsewhere, whatever later flips' inputs, and routes short of the rows
    are refused. A check that counts a later flip as behind a row, reads the rows' positions from 0, skips the router
    inputs, judges a flip other than the first by position or reads routes past their end lets a wrong row through
    as batch variance or refuses a row that rounding moved."""
    reason = jump_without_flip(
        torch.tensor(found),
        torch.tensor(EXPECTED),
        found_routes,
        routes(),
        first=FIRST,
        rel_err_max=0.05,
        cosine_min=0.999,
    )
    assert (reason if reason is None else reason.split(":")[0]) == outside
