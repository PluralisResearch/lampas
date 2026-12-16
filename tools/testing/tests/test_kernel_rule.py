"""The kernel check of the validation rule as `outside_kernel_rule` applies it (KERNELRULE-1)."""

import math

import pytest
import torch

from pluralis.testing.reference import MARGIN_FLOOR_ULPS, outside_kernel_rule, outside_margins


@pytest.mark.unit
@pytest.mark.assertion("KERNELRULE-1")
@pytest.mark.parametrize(
    ("actual", "outside"),
    [
        ([[1.0, 0.0], [2.0, 3e-6]], None),
        ([[1.0, 0.01], [2.0, 0.0]], "1 of 2 rows past 4 times the reference's error; the first, row 0"),
        ([[1.0, 0.0], [2.0, math.nan]], "1 of 2 rows past 4 times the reference's error; the first, row 1"),
    ],
    ids=["within-four-times", "the-gate-passes-it-the-rule-does-not", "not-finite"],
)
def test_a_row_past_four_times_the_references_own_error_is_refused(actual, outside):
    """Rows held to an fp64 oracle at 4 times the reference's own error, each row on its own: the reference is off by
    1e-6 in each row. Row 0 of the second case is within the old gate's relative error and cosine yet 10,000 times the
    reference's error. A check by the old gate, or one that lets a NaN through, passes a row that fails."""
    oracle = torch.tensor([[1.0, 1e-6], [2.0, 0.0]], dtype=torch.float64)
    reference = torch.tensor([[1.0, 0.0], [2.0, 1e-6]])
    found = outside_kernel_rule(torch.tensor(actual), reference, oracle)
    assert (found if found is None else found.split(":")[0]) == outside


@pytest.mark.unit
@pytest.mark.assertion("KERNELRULE-1")
@pytest.mark.parametrize(
    ("ulps_off", "floor_ulps", "outside"),
    [
        (3, 0, "1 of 1 rows past 4 times the reference's error; the first, row 0"),
        (3, MARGIN_FLOOR_ULPS, None),
        (17, MARGIN_FLOOR_ULPS, "1 of 1 rows past 4 times the reference's error; the first, row 0"),
    ],
    ids=["no-floor-an-exact-reference-allows-nothing", "within-four-times-the-floor", "past-four-times-the-floor"],
)
def test_margin_ones_floor_lets_a_row_round_where_the_reference_is_exact(ulps_off, floor_ulps, outside):
    """A reference row equal to its oracle allows no error without a floor; with MARGIN-1's floor of 4 ulps of the
    output's fp32 at the row's largest value, both errors start there, so 3 ulps off passes and 17 is past 4 times 4.
    A floor left out, or one in the oracle's float64 ulps, refuses the second row."""
    oracle = torch.tensor([[1.0, 0.5]], dtype=torch.float64)
    actual = torch.tensor([[1.0 + ulps_off * torch.finfo(torch.float32).eps, 0.5]])
    found = outside_kernel_rule(actual, oracle.float(), oracle, floor_ulps=floor_ulps)
    assert (found if found is None else found.split(":")[0]) == outside


@pytest.mark.unit
@pytest.mark.assertion("KERNELRULE-1")
@pytest.mark.parametrize(
    ("reference", "oracle", "floor_ulps"),
    [
        ([1.0, 0.5], [math.inf, 0.5], 0),
        ([1.0, 0.5], [math.inf, 0.5], MARGIN_FLOOR_ULPS),
        ([math.inf, 0.5], [1.0, 0.5], 0),
        ([math.inf, 0.5], [1.0, 0.5], MARGIN_FLOOR_ULPS),
    ],
    ids=["infinite-oracle", "infinite-oracle-floored", "infinite-reference", "infinite-reference-floored"],
)
def test_a_row_whose_oracle_or_reference_is_not_finite_is_refused_at_any_floor(reference, oracle, floor_ulps):
    """A row whose oracle or reference holds an infinity is refused, with or without MARGIN-1's floor, and the finite
    row beside it passes. Taken as numbers, an infinite oracle at the floor makes the floor and both errors infinite,
    and an infinite reference makes its own error infinite at any floor, so the finite row would sit within 4 times it
    and pass; with no floor an infinite oracle makes them not a number, which the comparison refuses either way."""
    found = outside_kernel_rule(
        torch.tensor([[1.0, 0.5], [1.0, 0.5]]),
        torch.tensor([[1.0, 0.5], reference]),
        torch.tensor([[1.0, 0.5], oracle], dtype=torch.float64),
        floor_ulps=floor_ulps,
    )
    assert found == "1 of 2 rows past 4 times the reference's error; the first, row 1: a value that is not finite"


@pytest.mark.unit
@pytest.mark.assertion("KERNELRULE-1")
def test_the_margins_refuse_a_row_past_the_gate_that_the_whole_tensor_would_hide():
    """`outside_margins` holds each row to KERNEL-1's gate on its own. Row 1 is 10% off a reference that is itself 5%
    off the oracle, so MARGIN-1 passes it, and beside a row ten times larger it passes the whole tensor's gate (a
    relative error of 0.01 and a cosine of 0.99995), so a gate over the whole tensor would let it through."""
    oracle = torch.tensor([[10.0, 0.0], [0.0, 1.05]], dtype=torch.float64)
    reference = torch.tensor([[10.0, 0.0], [0.0, 1.0]])
    actual = torch.tensor([[10.0, 0.0], [0.0, 1.1]])
    expected = (
        "1 of 2 rows outside the gate; the first, row 1: relative error 1.000e-01 (at most 0.02), cosine 1.000000 "
        "(at least 0.9999)"
    )
    assert outside_margins(actual, reference, oracle) == expected
