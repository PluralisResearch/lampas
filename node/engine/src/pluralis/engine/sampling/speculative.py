"""The speculative round holds its laws and its decision loop, so that the committed tokens have the target model's
distribution.

A round verifies the drafts d_1 to d_K' against the processed target rows p_0 to p_K', where p_{j-1} is the target's
row at the position before d_j given every token before it. Draft d_j, drawn from its proposal law q_j, is kept with
probability min(1, p_{j-1}(d_j) / q_j(d_j)); on the first rejection one token is drawn from the normalised residual
max(p_{j-1} - q_j, 0) and the round ends; when every draft is kept, one bonus token is drawn from p_K' (Leviathan et
al. 2023; Chen et al. 2023, Algorithm 2). At every step the token emitted, given the tokens before it, then follows the
target's row. Each decision takes its own draw, `draws(offset, role)`. The acceptance and the residual of d_j are at
offset j, and the bonus is at offset K' + 1. The tail binds offset j of a round anchored at position n to the draw
address (n + j, n, role). The round verifies every draft it is given: a trim of the drafts must decide from the
position and the accepted prefix only, never from the draft it trims, since choosing after seeing a token biases the
output (DSpark's appendix A shows that a target of 70/30 under a proposal of 50/50 comes out 85/15).

Precedent: DeepInfer's verification in `fused_sample_ref` and its prefix cut `get_accept_result_ref`
(`deepinfer/model_executor/layers/tilelang_ops/fused_sample.py:227-246`, `sampler.py:227-249`, Apache-2.0). Kept: the
rule. Changed: the drafts are decided one at a time and the loop stops at the first rejection, where DeepInfer decides
every row at once and cuts the decisions to their accepted prefix afterwards; a batched form must give the same
verdicts.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass

from torch import Tensor

from pluralis.engine.sampling import kernel
from pluralis.engine.sampling.address import Role


class RoundShapeError(ValueError):
    """Target rows or proposal laws that do not match the drafts of a round."""

    def __init__(self, drafts: int, targets: int, proposals: int) -> None:
        super().__init__(
            f"{drafts} drafts need {drafts + 1} target rows and {drafts} proposal rows, got {targets} and {proposals}"
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class Verdict:
    """A round's outcome: the number of drafts kept, and the committed tokens, which are the kept drafts followed by
    one residual or bonus token."""

    accepted_count: int
    tokens: tuple[int, ...]


def accept_probability(p: Tensor, q: Tensor, x: int) -> float:
    """The chance min(1, p(x) / q(x)) that draft x, drawn from the proposal law q, is kept against the target row p;
    raises `kernel.DraftOutsideProposalError` when q(x) is 0."""
    proposed = float(q[x])
    if proposed <= 0.0:
        raise kernel.DraftOutsideProposalError(x)
    return min(1.0, float(p[x]) / proposed)


def bonus(p: Tensor) -> Tensor:
    """The law of the bonus token, after every draft is kept, is the target's processed row at the last position, p."""
    return p


def speculative_round(
    targets: Sequence[Tensor], proposals: Sequence[Tensor], drafts: Sequence[int], draws: Callable[[int, Role], int]
) -> Verdict:
    """Verify the drafts d_1 to d_K' with the target rows p_0 to p_K' and the proposal laws q_1 to q_K', each row
    float64 [V]; `draws(j, role)` gives the 53-bit draw of offset j. Raises `RoundShapeError` unless there are K' + 1
    target rows and K' proposal laws."""
    if len(targets) != len(drafts) + 1 or len(proposals) != len(drafts):
        raise RoundShapeError(len(drafts), len(targets), len(proposals))
    tokens: list[int] = []
    for offset, (draft, p, q) in enumerate(zip(drafts, targets[:-1], proposals, strict=True), start=1):
        if kernel.accept(p, q, draft, draws(offset, Role.ACCEPTANCE)):
            tokens.append(draft)
            continue
        tokens.append(kernel.residual_token(p, q, draws(offset, Role.RESIDUAL)))
        return Verdict(accepted_count=offset - 1, tokens=tuple(tokens))
    tokens.append(kernel.pick(kernel.weights(bonus(targets[-1])), draws(len(drafts) + 1, Role.BONUS)))
    return Verdict(accepted_count=len(drafts), tokens=tuple(tokens))
