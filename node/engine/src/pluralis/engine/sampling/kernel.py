"""This module decides how a 53-bit draw k becomes a kept or rejected draft, or a token drawn from a row, by exact
rules.

Acceptance: draft x is kept when u < min(1, p(x) / q(x)) in float64, with u = k x 2^-53, which float64 holds
exactly. A token from a row r: integer weights w_i = floor(r_i x 2^53), their running sums C_i and their total W,
t = (k x W) >> 53 in exact integer arithmetic, and the token is the first i with C_i > t. Each token's chance is
w_i / W to within 2^-53, a token below 2^-53 is never drawn, and a GPU prefix scan reproduces the running sums bit for
bit because integer addition is associative. A residual is normalised in float64 before it is quantised,
r = max(p - q, 0) / sum(max(p - q, 0)), so the floor removes at most 2^-53 of mass per token; flooring the
unnormalised residual can erase all of it and send the draw outside the residual's support. Only a residual whose
float64 sum is exactly 0, which only rounding reaches, is replaced by p. Each decision has a scalar form, which the
round uses, and a vector form over a tensor of draws; both apply the same rule.

Every row here is finite and in [0, 1]: a processed row (`rows.processed_row` refuses logits that give no
distribution), a point mass, or a residual of those, so this module does not check the rows again.

Precedent: DeepInfer's `random_sampling_ref` and the verification in `fused_sample_ref`
(`deepinfer/model_executor/layers/tilelang_ops/random_sampling.py:70-84`, `fused_sample.py:227-246`, Apache-2.0).
Kept: one uniform per decision and the residual max(p - q, 0). Changed: the inverse CDF runs over integer weights,
where DeepInfer inverts a float64 cumulative sum that a GPU scan rounds differently. Left out: its residual's penalty,
which subtracts q x e^(-5e-5) instead of q so that the residual is never empty, at the price of a residual that is
not max(p - q, 0).
"""

from typing import Final

import torch
from torch import Tensor

_FRACTION_BITS: Final = 53
# units: 2^53 as a float, so r x 2^53 is exact in float64
_SCALE: Final = float(1 << _FRACTION_BITS)
# units: 2^-53, the spacing of the uniforms
_UNIT: Final = 2.0**-_FRACTION_BITS
# units: integer weight. why: a distribution's weights total at most 2^53 + V for any vocabulary V below 2^53
_MAX_TOTAL: Final = 1 << 54
# units: bits. The vector form splits a draw k = a x 2^26 + b and the total W = c x 2^27 + d
_DRAW_LOW_BITS: Final = 26
_TOTAL_LOW_BITS: Final = _FRACTION_BITS - _DRAW_LOW_BITS


class RowWeightError(ValueError):
    """Integer weights whose total is outside [1, 2^54], which no distribution's is. A total of 0 would return a token
    id past the vocabulary, and a larger one could overflow the running sums."""

    def __init__(self, total: int) -> None:
        super().__init__(
            f"the row's integer weights total {total}, outside 1 to 2^54, so the row is not a distribution"
        )


class DraftOutsideProposalError(ValueError):
    """A draft with probability 0 under the proposal law, so it was not drawn from that law."""

    def __init__(self, token: int) -> None:
        super().__init__(f"draft {token} has probability 0 under the proposal law, so it was not drawn from it")


def weights(row: Tensor) -> Tensor:
    """The integer weights floor(r x 2^53) of a float64 row [V] with values in [0, 1], int64 [V]; the multiply by 2^53
    and the floor are exact."""
    return torch.floor(row * _SCALE).to(torch.int64)


def _cumulative(weights: Tensor) -> tuple[Tensor, int]:
    """The running sums C_i of integer weights and their total W; raises `RowWeightError` unless W is in [1, 2^54]."""
    cumulative = torch.cumsum(weights, dim=0)
    total = int(cumulative[-1])
    if not 0 < total <= _MAX_TOTAL:
        raise RowWeightError(total)
    return cumulative, total


def pick(weights: Tensor, k: int) -> int:
    """The token that the 53-bit draw k selects from integer weights [V]. It is the first i whose running sum passes
    t = (k x W) >> 53, computed in Python integers."""
    cumulative, total = _cumulative(weights)
    return int(torch.searchsorted(cumulative, (k * total) >> _FRACTION_BITS, right=True))


def _scaled_each(ks: Tensor, total: int) -> Tensor:
    """t = (k x W) >> 53 for every draw in ks, int64 [D], exact in int64 arithmetic. With k = a x 2^26 + b and W = c x
    2^27 + d, t = a x c + ((a x d + 2 x b x c + ((b x d) >> 26)) >> 27), and for k below 2^53 and W at most 2^54 every
    partial sum stays below 2^56."""
    high, low = ks >> _DRAW_LOW_BITS, ks & ((1 << _DRAW_LOW_BITS) - 1)
    total_high, total_low = total >> _TOTAL_LOW_BITS, total & ((1 << _TOTAL_LOW_BITS) - 1)
    carry = (low * total_low) >> _DRAW_LOW_BITS
    return high * total_high + ((high * total_low + 2 * low * total_high + carry) >> _TOTAL_LOW_BITS)


def pick_each(weights: Tensor, ks: Tensor) -> Tensor:
    """`pick` for every 53-bit draw in ks, int64 [D] on the weights' device, to int64 [D] tokens; the arithmetic is
    tensor arithmetic, so it runs where the tensors are."""
    cumulative, total = _cumulative(weights)
    return torch.searchsorted(cumulative, _scaled_each(ks, total), right=True)


def _threshold(p: Tensor, q: Tensor, x: int) -> float:
    """min(1, p(x) / q(x)) in float64; raises `DraftOutsideProposalError` when q(x) is 0."""
    proposed = float(q[x])
    if proposed <= 0.0:
        raise DraftOutsideProposalError(x)
    return min(1.0, float(p[x]) / proposed)


def accept(p: Tensor, q: Tensor, x: int, k: int) -> bool:
    """Whether the 53-bit draw k keeps draft x against the target row p, under the proposal law q it was drawn from.
    The test is u = k x 2^-53 below min(1, p(x) / q(x))."""
    return k * _UNIT < _threshold(p, q, x)


def accept_each(p: Tensor, q: Tensor, x: int, ks: Tensor) -> Tensor:
    """`accept` for every 53-bit draw in ks [D], bool [D]."""
    return ks.to(torch.float64) * _UNIT < _threshold(p, q, x)


def residual(p: Tensor, q: Tensor) -> Tensor:
    """The residual law after a rejection, float64 [V], is max(p - q, 0) over its float64 sum. It sums to 1 before
    `weights` quantises it, and it is p itself when that sum is exactly 0, which only rounding reaches."""
    excess = torch.clamp(p - q, min=0.0)
    total = excess.sum()
    if float(total) == 0.0:
        return p
    return excess / total


def residual_token(p: Tensor, q: Tensor, k: int) -> int:
    """The token that the 53-bit draw k selects from the residual of p and q."""
    return pick(weights(residual(p, q)), k)


def residual_token_each(p: Tensor, q: Tensor, ks: Tensor) -> Tensor:
    """`residual_token` for every 53-bit draw in ks [D], int64 [D] tokens."""
    return pick_each(weights(residual(p, q)), ks)
