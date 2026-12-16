"""The row check that records keep in place of the kernel gate, as `rows_out_of_place` applies it (ROWPLACE-1)."""

import math

import pytest
import torch

from pluralis.testing.reference import rows_out_of_place

# why: three positions' rows, the third at 45 degrees to the other two, so a row of one is far from the others'
EXPECTED = [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]
OUT_OF_PLACE = "rows out of place, nearer another row of the expected than their own or pointing away from it"


@pytest.mark.unit
@pytest.mark.assertion("ROWPLACE-1")
@pytest.mark.parametrize(
    ("found", "expected", "outside"),
    [
        ([[1.0, 0.01], [0.01, 1.0], [1.0, 0.99]], EXPECTED, None),
        ([[0.0, 1.0], [0.0, 1.0], [1.0, 1.0]], EXPECTED, f"1 of 3 {OUT_OF_PLACE}; the first, row 0"),
        ([[1.0, 0.0], [0.0, math.nan], [1.0, 1.0]], EXPECTED, f"1 of 3 {OUT_OF_PLACE}; the first, row 1"),
        ([[1.0, 0.0], [0.0, 0.0], [1.0, 1.0]], EXPECTED, f"1 of 3 {OUT_OF_PLACE}; the first, row 1"),
        (
            [[-1.0, -2.0]],
            [[1.0, 2.0]],
            f"1 of 1 {OUT_OF_PLACE}; the first, row 0",
        ),
        ([[1.0, 0.0], [0.0, 1.0]], EXPECTED, "shape (2, 2) against (3, 2)"),
        (torch.tensor(EXPECTED, dtype=torch.float64), EXPECTED, "dtype torch.float64 against torch.float32"),
    ],
    ids=[
        "moved-by-rounding",
        "another-positions-row",
        "not-a-number",
        "written-over-with-zeros",
        "negated-alone-in-its-call",
        "a-row-missing",
        "another-dtype",
    ],
)
def test_a_row_nearer_another_positions_row_than_its_own_is_refused(found, expected, outside):
    """Each row is held nearer, by cosine, its own position's expected row than any other's, and pointing its way: a
    row moved a little passes, while a row that is position 1's, a NaN, a row of zeros, a negated row alone in its
    call, a call short of a row and a call in float64 against float32 are refused. A check that passes every row,
    compares a row with itself, or reads a row with no other row to beat as in place, lets a row from another
    position's state through."""
    reason = rows_out_of_place(torch.as_tensor(found), torch.as_tensor(expected))
    assert (reason if reason is None else reason.split(":")[0]) == outside
