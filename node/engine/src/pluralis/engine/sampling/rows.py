"""The rows the verifier compares, in float64, are the processed target row p and the proposal law q of each draft.

The processed row: the logits (fp32 from the model) become float64, are divided by the temperature and pass through a
softmax. Top-p then orders the tokens by probability, ties by token id, keeps each token while the mass before it is
below top-p, so the kept set is the smallest whose mass reaches top-p (Holtzman et al. 2020), and renormalises; top-p
1 keeps every token. The order comes from the logits. The softmax is strictly increasing in the logit, so the logits
carry the exact order of the probabilities, while the float64 row can round two different probabilities to one value:
logits 0 and 2^-57 at temperature 0.6 give two probabilities of exactly 0.5. Only equal logits tie. The mass before a
token is the sum of the probabilities before it, added in that order. Logits
that give no distribution (a NaN or +inf logit, or every logit at -inf) are refused here, where model output enters
the sampler, so every row the kernel sees is finite.

The cut never sorts the whole row, because a stable sort of V4's 129,280 float64 probabilities takes 7.6 ms on one
core, nearly all of a top-p row's cost. A partial selection takes the most probable tokens instead, with every token
tied with the least probable of them, and widens until their mass reaches top-p (`_nucleus`). The kept set and the sums
are the same as over the whole sorted row, bit for bit, because the candidates are exactly the first tokens of its
order.

The proposal law q is the law the draft was drawn from. Under the sampled rule, the default, it is the processed row of
the drafter's logits under the request's temperature and top-p. Under the point-mass rule, it is a point mass at the
argmax of those logits, the lowest token id on a tie. Passing the softmax as q for an argmax draft is the known error
of point-mass drafting. The acceptance probability of such a draft is p(x), not min(1, p(x) / q(x)) with q a softmax.

Temperature 0 is greedy decoding, which a request may ask for on any ring and a greedy test ring's profile gives by
default (`ExecutionProfile.test_ring_greedy`). Its processed row is the point mass at the argmax of the logits, with
no division by the temperature. That is the softmax's limit as the temperature falls to 0, except on a tie, which the
limit splits and the point mass gives to the lowest token id, as the point-mass rule does; top-p keeps it whatever its
value. A sampled draft's law is then a point mass too, so under either rule p(x) / q(x) is 1 for a draft that is the
target's argmax and 0 for any other. So the verifier keeps a draft exactly when it is the target's argmax, a rejected
draft's residual is the target's argmax, and a session commits the target's greedy tokens, which the identity check
holds against plain decoding.

Precedent: DeepInfer, Apache-2.0. Its `apply_top_p_top_k_ref` and `fused_sample_ref` sort stably and process the
target (`deepinfer/model_executor/layers/tilelang_ops/fused_sample.py:121-248`), and its `sample_drafts` draws each
draft through the same processing (`deepinfer/model_executor/models/mtp/dflash.py:308-334`). Kept: the stable order
and one processing for target and draft. Changed: float64 instead of fp32, a division by the temperature instead of a
multiply by its reciprocal, a token kept while the mass before it is below top-p, where DeepInfer keeps it while
that mass, computed as a running sum minus the token, is at most top-p, and the partial selection in place of a sort
of the whole row. Left out: top-k, penalties and grammar masks; the sampler takes only a temperature and a top-p.
"""

import math
from dataclasses import dataclass
from typing import Final

import torch
from torch import Tensor
from torch.nn import functional

from pluralis.contracts.profile import DraftingRule

# why: the first selection's size; a row whose top-p cut keeps fewer tokens than this needs one selection
NUCLEUS_CANDIDATES: Final = 1024
# why: each widening takes four times as many; measured fastest on a flat 129,280-token row whose cut keeps 10,303
# tokens (3.3 ms, against 5.3 ms when doubling and 6.7 ms at eight times, which overshoots to a 65,536-token sort)
NUCLEUS_GROWTH: Final = 4


class SamplingParamsError(ValueError):
    """A sampling parameter outside its range."""

    def __init__(self, name: str, value: float, allowed: str) -> None:
        super().__init__(f"{name} = {value} is refused: {allowed}")


class NonFiniteLogitsError(ValueError):
    """Logits that give no distribution, such as a NaN or +inf logit, or every logit at -inf."""

    def __init__(self) -> None:
        super().__init__("the logits give no distribution: a logit is NaN or +inf, or every logit is -inf")


@dataclass(frozen=True, slots=True, kw_only=True)
class SamplingParams:
    """A request's sampling parameters: the temperature, finite and at least 0, and top-p, in (0, 1].

    Temperature 0 is greedy decoding, the point mass at the argmax. Top-p 0 keeps no token.
    """

    temperature: float
    top_p: float

    def __post_init__(self) -> None:
        if not (math.isfinite(self.temperature) and self.temperature >= 0):
            raise SamplingParamsError("temperature", self.temperature, "a temperature is finite and at least 0")
        if not 0 < self.top_p <= 1:
            raise SamplingParamsError("top_p", self.top_p, "top-p is in (0, 1]")


def processed_row(logits: Tensor, params: SamplingParams) -> Tensor:
    """The processed target row turns one row of logits, [V] in any float dtype, into a float64 distribution [V] under
    the temperature and top-p; at temperature 0 it is the point mass at their argmax, the lowest token id on a tie.
    Raises `NonFiniteLogitsError` for logits that give no distribution."""
    if params.temperature == 0:
        # why: the largest logit is NaN when any logit is, +inf for a +inf logit and -inf when every logit is, the
        # rows a softmax at any temperature refuses
        if not math.isfinite(float(torch.max(logits))):
            raise NonFiniteLogitsError
        return _point_mass(logits)
    values = logits.to(torch.float64)
    row = torch.softmax(values / params.temperature, dim=-1)
    if not bool(torch.isfinite(row).all()):
        raise NonFiniteLogitsError
    if params.top_p == 1:
        return row
    kept = torch.where(_nucleus(values, row, params.top_p), row, 0.0)
    return kept / kept.sum(dim=-1, keepdim=True)


def _nucleus(values: Tensor, row: Tensor, top_p: float) -> Tensor:
    """The tokens top-p keeps from one float64 row [V] of the float64 logits `values` [V], as a bool mask [V].
    Tokens are ordered by probability, the order of their logits, ties by token id, and a token is kept while the mass
    before it is below `top_p`.

    The candidates are every token whose logit is at least the `count`-th largest, so the ties at their edge join and
    they are exactly the first tokens of the whole order, and their running sums, added in that order, are the whole
    order's. Once the candidates' mass reaches `top_p`, every token after them has at least that much mass before it
    and is cut, so the mask is the one the whole sorted row gives; until then the count widens.
    """
    vocab = row.shape[-1]
    count = min(NUCLEUS_CANDIDATES, vocab)
    candidates, mass = _candidates(values, row, count)
    # invariant: the count grows to the whole row, whose candidates are every token, so the loop ends
    while float(mass[-1]) < top_p and candidates.numel() < vocab:
        count = min(NUCLEUS_GROWTH * count, vocab)
        candidates, mass = _candidates(values, row, count)
    mass_before = functional.pad(mass[:-1], (1, 0))
    return torch.zeros_like(row, dtype=torch.bool).index_fill_(0, candidates[mass_before < top_p], value=True)


def _candidates(values: Tensor, row: Tensor, count: int) -> tuple[Tensor, Tensor]:
    """The tokens whose logit in `values` is at least the `count`-th largest, in order of logit, ties by token id,
    and the running mass of `row` in that order."""
    floor = torch.topk(values, count, sorted=False).values.min()
    candidates = torch.nonzero(values >= floor).squeeze(-1)
    # invariant: a stable descending sort of candidates in token-id order orders tied logits by token id
    order = torch.sort(values[candidates], descending=True, stable=True).indices
    ordered = candidates[order]
    return ordered, torch.cumsum(row[ordered], dim=-1)


def proposal_law(logits: Tensor, rule: DraftingRule, params: SamplingParams) -> Tensor:
    """The law q a draft was drawn from, float64 [V]. Under the sampled rule, it is the processed row of the drafter's
    logits [V], a point mass at temperature 0. Under the point-mass rule, it is a point mass at their argmax, the
    lowest token id on a tie."""
    match rule:
        case DraftingRule.SAMPLED:
            return processed_row(logits, params)
        case DraftingRule.POINT_MASS:
            return _point_mass(logits)


def _point_mass(logits: Tensor) -> Tensor:
    """The point mass at the argmax of one row of logits [V], float64 [V], the lowest token id on a tie."""
    law = torch.zeros(logits.shape[-1], dtype=torch.float64, device=logits.device)
    # why: torch.argmax returns the first index of the largest value, so a tie takes the lowest token id
    law[int(torch.argmax(logits))] = 1.0
    return law
