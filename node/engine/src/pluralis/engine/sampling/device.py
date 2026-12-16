"""The round's sampler as tensor operations on the logits' own device, so a GPU tail samples without reading the host
for any decision.

The rules are the scalar sampler's (`rows`, `kernel`, `speculative`): the processed row is the float64 softmax of the
logits over the temperature, cut by top-p over tokens ordered by logit, then token id, and at temperature 0, greedy
decoding, the point mass at the argmax, the lowest token id on a tie, whatever the top-p; a draft is kept when its
uniform is below p(x) / q(x); the first rejection draws from the normalised residual max(p - q, 0), or from p when its
float64 sum is 0; a round that keeps every draft draws its bonus from the last target row; a token is drawn from a row
by the integer inverse CDF of its weights floor(r x 2^53). On the CPU these functions give the scalar sampler's bits,
since they call the same torch operators on the same rows in the same order. On a GPU torch's own kernels compute the
softmax and the top-p running mass in standard arithmetic, as vLLM and FlashInfer sample: deterministic on one card
under deterministic algorithms, which the CUDA backend turns on and without which `torch.cumsum` over floats is not,
and not the same bits across cards. Everything after the rows is exact on any device: the integer weights, their
running sums and the scaled draw in int64, the acceptance comparison in float64 with 53-bit uniforms, and the draws
themselves (`DrawTable`).

On a GPU a row's softmax, its sums and the running mass over a batch of rows are taken in two stages, over the row's
128-token pieces and then over the pieces. Torch reduces or scans a long last dimension in one block a row, so at V4's
129,280 tokens on an RTX PRO 6000 its float64 softmax took 1.26 ms for one row or six, and its running sum over six
rows 0.33 ms against 0.03 ms in two stages; a K = 3 round at top-p 1.0 went from 5.45 to 0.84 ms. The row's sum is
then also its finiteness check: it is NaN exactly when a logit is NaN or +inf or every logit is -inf, where the
softmax's values would not be finite. A vocabulary that is no multiple of 128 takes torch's own one-stage kernels.

The top-p cut sorts the logits once, with -0.0 folded into +0.0 so that equal logits tie whatever their sign, as the
CPU's comparison sort ties them. The running mass in that order gives the kept count, and the cut row comes back in
token order by comparisons against the last kept token's logit and id, with no scatter: under deterministic
algorithms a scatter on CUDA runs as an index put that sorts its indices, a second sort of the row.

Each function's flags are counts in int64, 0 when the rows are sound, so the caller reads them with the round's tokens
in one copy and raises the scalar sampler's errors from them. A refused proposal drafts token 0 meanwhile, since the
drafter embeds each draft in its next slot before that read. A finite row is a distribution, so its integer weights
total within the vocabulary of 2^53 and the scaled draw stays below 2^56; no weight check is repeated here.

Precedent: vLLM's sort-based top-p (`apply_top_k_top_p` in `vllm/v1/sample/ops/topk_topp_sampler.py`, v0.32.0,
Apache-2.0), which sorts the logits, takes the running mass and masks in one pass on the device, and its rejection
sampler (`vllm/v1/sample/rejection_sampler.py`), which decides every draft of a round at once and cuts the decisions
to their accepted prefix. Kept: the sort and the running mass on the device, every draft decided at once with the
count of the leading kept drafts. Changed: float64 rows where vLLM samples in fp32, the cut's order and ties from the
logits and token ids, the decided integer inverse CDF where vLLM races exponentials or Gumbel noise, and the
counter-based draw chain where vLLM keys Philox or Murmur3. Left out: vLLM's and FlashInfer's own kernels, whose
arithmetic, generators and tie rules are not the decided ones.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Final

import torch
from torch import Tensor
from torch.nn import functional

from pluralis.contracts.profile import DraftingRule
from pluralis.engine.sampling.address import Role, chain_head, draw_after, top53_each
from pluralis.engine.sampling.rows import SamplingParams

_FRACTION_BITS: Final = 53
# units: 2^53 as a float, so r x 2^53 is exact in float64
_SCALE: Final = float(1 << _FRACTION_BITS)
# units: 2^-53, the spacing of the uniforms
_UNIT: Final = 2.0**-_FRACTION_BITS
# units: bits. The scaled draw splits a draw k = a x 2^26 + b and the total W = c x 2^27 + d, as kernel._scaled_each
_DRAW_LOW_BITS: Final = 26
_TOTAL_LOW_BITS: Final = _FRACTION_BITS - _DRAW_LOW_BITS
# units: branches. why: one call of the chain makes the draws of this many consecutive branches; a round moves the
# branch by the tokens it commits, so at 4 tokens a round the table is made again about every 16 rounds, and its 60
# or so operators are spread over them instead of spent every round
DRAW_WINDOW: Final = 64
# units: tokens. why: a GPU reduces and scans a row in pieces this wide and then over the pieces; 128 divides V4's
# 129,280 and Qwen3.8-27B's 248,320 tokens
PIECE: Final = 128


def processed_rows(logits: Tensor, params: SamplingParams) -> tuple[Tensor, Tensor]:
    """The processed rows of logits [..., V] in any float dtype: float64 [..., V] under the temperature and top-p, and
    an int64 [] count, nonzero exactly where `rows.processed_row` would raise `NonFiniteLogitsError` for some row."""
    return rows_under(logits, params.temperature, params.top_p if params.top_p < 1 else None)


def rows_under(logits: Tensor, temperature: float | Tensor, top_p: float | Tensor | None) -> tuple[Tensor, Tensor]:
    """`processed_rows` under a temperature and a top-p given as floats or as float64 [] tensors on the logits'
    device, as a captured call reads them, with None for top-p 1, which cuts nothing. A temperature of 0, given as a
    float, gives each row's point mass (`_greedy_rows`), so a captured call at temperature 0 is captured as one."""
    if not isinstance(temperature, Tensor) and temperature == 0:
        return _greedy_rows(logits)
    if logits.is_cuda and not isinstance(temperature, Tensor):
        # why: torch's CUDA division by a host scalar multiplies by its reciprocal, which rounds otherwise than the
        # division the CPU and a captured call make; a device scalar divides
        temperature = torch.full((), temperature, dtype=torch.float64, device=logits.device)
    scaled = logits.to(torch.float64) / temperature
    if _in_pieces(scaled):
        exponentials = torch.exp(scaled - _pieces(scaled).amax(dim=-1).amax(dim=-1, keepdim=True))
        total = _row_sum(exponentials)
        rows, nonfinite = exponentials / total, total.isnan().sum()
    else:
        rows = torch.softmax(scaled, dim=-1)
        nonfinite = torch.isfinite(rows).logical_not_().sum()
    if top_p is None:
        return rows, nonfinite
    return _cut(logits, rows, top_p), nonfinite


def _greedy_rows(logits: Tensor) -> tuple[Tensor, Tensor]:
    """The point mass at each row's argmax of logits [..., V], float64 [..., V], the lowest token id on a tie, and the
    int64 [] count of rows whose largest logit is NaN, +inf or -inf, the rows `rows.processed_row` refuses at
    temperature 0. A comparison with the token ids makes the rows, with no scatter, as `_cut` does."""
    # why: torch.argmax returns the first index of the largest value, so a tie takes the lowest token id
    rows = torch.arange(logits.size(-1), device=logits.device) == torch.argmax(logits, dim=-1, keepdim=True)
    return rows.to(torch.float64), torch.isfinite(logits.amax(dim=-1)).logical_not_().sum()


def _in_pieces(rows: Tensor) -> bool:
    """Whether rows [..., V] are on a GPU, where a long row's reductions run faster in pieces, and V is a multiple of
    PIECE."""
    return rows.is_cuda and rows.size(-1) % PIECE == 0


def _pieces(rows: Tensor) -> Tensor:
    """Rows [..., V] as [..., V / PIECE, PIECE], a view of contiguous rows."""
    return rows.reshape(*rows.shape[:-1], rows.size(-1) // PIECE, PIECE)


def _row_sum(rows: Tensor) -> Tensor:
    """The sum of each row of `rows` [..., V], [..., 1], int64 for bool rows; in two stages where `_in_pieces`."""
    if _in_pieces(rows):
        return _pieces(rows).sum(dim=-1).sum(dim=-1, keepdim=True)
    return rows.sum(dim=-1, keepdim=True)


def _running_sum(rows: Tensor) -> Tensor:
    """The running sums along each row of float `rows` [..., V]. A batch of rows on a GPU sums in two stages: each
    piece's running sum, plus the running sum of the pieces before it, so a row's sums stay nondecreasing; a single
    row takes torch's own scan, which already runs across the GPU."""
    if not _in_pieces(rows) or rows.numel() == rows.size(-1):
        return torch.cumsum(rows, dim=-1)
    inner = torch.cumsum(_pieces(rows), dim=-1)
    before = functional.pad(torch.cumsum(inner[..., -1], dim=-1)[..., :-1], (1, 0))
    return (inner + before.unsqueeze(-1)).flatten(-2)


def _cut(logits: Tensor, rows: Tensor, top_p: float | Tensor) -> Tensor:
    """The top-p cut of float64 `rows` [..., V], renormalised. The order is the logits' [..., V], then token id; a
    token is kept while the mass before it is below `top_p`, so the kept tokens are the first c of the order, with c
    one more than the running masses below `top_p` before the order's last token."""
    # why: x + 0.0 is x for every x but -0.0, which it makes +0.0, so the sort and the comparisons see one zero
    keys = logits + 0.0
    ordered, order = torch.sort(keys, dim=-1, descending=True, stable=True)
    mass = _running_sum(rows.gather(-1, order))
    below = mass < top_p
    # why: the count runs over every token but the order's last, whose mass before it decides nothing
    last = _row_sum(below) - below[..., -1:].to(torch.int64)
    boundary, boundary_id = ordered.gather(-1, last), order.gather(-1, last)
    ids = torch.arange(keys.size(-1), device=keys.device)
    kept = torch.where(keys == boundary, ids <= boundary_id, keys > boundary)
    cut = torch.where(kept, rows, 0.0)
    return cut / _row_sum(cut)


def proposal_rows(logits: Tensor, rule: DraftingRule, params: SamplingParams) -> tuple[Tensor, Tensor | None]:
    """The law q a draft is drawn from, float64 [V], from the drafter's logits [V], with the count of its values that
    are not finite. Under the sampled rule it is the processed row; under the point-mass rule it is a point mass at the
    argmax, the lowest token id on a tie, with no count, since the scalar law checks none there either."""
    match rule:
        case DraftingRule.SAMPLED:
            return processed_rows(logits, params)
        case DraftingRule.POINT_MASS:
            return _point_mass(logits), None


def _point_mass(logits: Tensor) -> Tensor:
    """The point mass at the argmax of logits [V], float64 [V]."""
    law = torch.zeros(logits.shape, dtype=torch.float64, device=logits.device)
    # why: torch.argmax returns the first index of the largest value, so a tie takes the lowest token id
    return law.index_fill_(-1, torch.argmax(logits, dim=-1, keepdim=True), 1.0)


def proposal(
    logits: Tensor, draw: Tensor, rule: DraftingRule, temperature: float | Tensor, top_p: float | Tensor | None
) -> tuple[Tensor, Tensor, Tensor]:
    """One slot's proposal from the drafter's logits [V] and its 53-bit draw, int64 []: the law, float64 [V], the int64
    [] count of its values that are not finite (0 under the point-mass rule, as `proposal_rows` checks none there),
    and the draft, int64 [], the token the draw selects from the law, or token 0 where the count refuses the law. The
    drafter embeds each draft in the next slot before the caller reads the count, and the token picked from a law
    that is not finite can be V itself, outside every embedding table. Token 0 is inside it, so the slots after a
    refused one run on a valid index until the caller raises (TAIL-4)."""
    if rule is DraftingRule.POINT_MASS:
        law = _point_mass(logits)
        return law, torch.zeros((), dtype=torch.int64, device=logits.device), picks(law, draw)
    law, nonfinite = rows_under(logits, temperature, top_p)
    return law, nonfinite, torch.where(nonfinite > 0, 0, picks(law, draw))


def _scaled(draws: Tensor, totals: Tensor) -> Tensor:
    """t = (k x W) >> 53 for 53-bit draws and integer totals broadcast together, exact in int64. With k = a x 2^26 +
    b and W = c x 2^27 + d, t = a x c + ((a x d + 2 x b x c + ((b x d) >> 26)) >> 27), and for k below 2^53 and W at
    most 2^54 every partial sum stays below 2^56."""
    high, low = draws >> _DRAW_LOW_BITS, draws & ((1 << _DRAW_LOW_BITS) - 1)
    total_high, total_low = totals >> _TOTAL_LOW_BITS, totals & ((1 << _TOTAL_LOW_BITS) - 1)
    carry = (low * total_low) >> _DRAW_LOW_BITS
    middle = torch.addcmul(torch.addcmul(carry, high, total_low), low, total_high, value=2)
    return torch.addcmul(middle >> _TOTAL_LOW_BITS, high, total_high)


def picks(rows: Tensor, draws: Tensor) -> Tensor:
    """The token each 53-bit draw selects from its row by the integer inverse CDF: rows float64 [..., V] of finite
    distributions and draws int64 [...], one a row, give int64 [...] tokens. A token's weight is floor(r x 2^53), and
    the token is the first whose running sum passes (k x W) >> 53, as `kernel.pick` decides."""
    # why: a row's values are in [0, 1], where the conversion's truncation toward 0 is the floor
    cumulative = torch.cumsum((rows * _SCALE).to(torch.int64), dim=-1)
    scaled = _scaled(draws.unsqueeze(-1), cumulative[..., -1:])
    return torch.searchsorted(cumulative, scaled, right=True).squeeze(-1)


def verify_round(
    targets: Tensor, nonfinite: Tensor, proposals: Tensor, drafts: Tensor, acceptance: Tensor, finals: Tensor
) -> Tensor:
    """The round's outcome for drafts d_1 to d_K', int64 [K'] on the rows' device, against the processed target rows
    p_0 to p_K', float64 [K' + 1, V], with `nonfinite`, the int64 [] count `processed_rows` gave for them, and the
    proposal laws q_1 to q_K' followed by a row of zeros, float64 [K' + 1, V]. `acceptance` holds the uniforms of the
    K' acceptance draws, float64 [K'], and `finals` the 53-bit residual draws of offsets 1 to K' and then the bonus
    draw of offset K' + 1, int64 [K' + 1].

    The outcome is int64 [2K' + 3]: the accepted count a; `nonfinite`; for each draft, 1 when it is outside its law
    and the scalar round reaches it, with q(x) = 0 after only kept drafts, where `speculative_round` raises, else 0;
    then the committed tokens d_1 to d_a and the residual or bonus token, padded to K' + 1 with that token. Draft d_j
    is kept when u_j < p(d_j) / q(d_j), which for u_j below 1 is u_j < min(1, p / q).
    """
    count = drafts.size(0)
    at_drafts = drafts.unsqueeze(-1)
    target_at = targets[:-1].gather(-1, at_drafts).squeeze(-1)
    law_at = proposals[:-1].gather(-1, at_drafts).squeeze(-1)
    leading = torch.cumprod(acceptance < target_at / law_at, dim=0)
    accepted = leading.sum()
    reached = torch.cat((torch.ones(1, dtype=torch.int64, device=drafts.device), leading[:-1]))
    outside = (law_at <= 0.0) * reached
    at_rejection = accepted.view(1)
    target, law = targets.index_select(0, at_rejection), proposals.index_select(0, at_rejection)
    excess = (target - law).clamp_(min=0.0)
    mass = _row_sum(excess).view(())
    # invariant: the law after the last draft is the row of zeros, so a round that keeps every draft takes p_K' itself
    row = torch.where((mass > 0.0) & (accepted < count), excess / mass, target)
    token = picks(row, finals.index_select(0, at_rejection))
    slots = torch.arange(count + 1, device=drafts.device)
    padded = torch.cat((drafts, token))
    committed = torch.where(slots < accepted, padded, token)
    return torch.cat((at_rejection, nonfinite.view(1), outside, committed))


def table_rows(start: Tensor, head: Tensor, offsets: Tensor, roles: Tensor, width: int) -> tuple[Tensor, Tensor]:
    """The draws of DRAW_WINDOW consecutive branches from `start`, int64 [], after the chain's `head`, int64 []: the
    53-bit draws, int64 [DRAW_WINDOW, C], one column for each of the C `offsets` and `roles`, int64 [C], and the
    uniforms of columns `width` to 2 x `width`, the acceptance draws, float64 [DRAW_WINDOW, width]."""
    branches = (torch.arange(DRAW_WINDOW, dtype=torch.int64, device=start.device) + start).unsqueeze(-1)
    draws = top53_each(draw_after(head, position=branches + offsets, branch=branches, role=roles))
    return draws, draws[:, width : 2 * width].to(torch.float64) * _UNIT


# why: the verifier hands a tail's captured call on a GPU, which gives `table_rows`' bits and a replay's one launch
type TableRows = Callable[[Tensor, Tensor, Tensor, Tensor, int], tuple[Tensor, Tensor]]


@dataclass(frozen=True, slots=True, kw_only=True)
class BlockDraws:
    """The draws of one block, the K drafts after the newest committed token at a branch n and their verification:
    the 53-bit proposal draws of offsets 1 to K, int64 [K]; the acceptance uniforms of offsets 1 to K, float64 [K];
    the 53-bit residual draws of offsets 1 to K, int64 [K]; the 53-bit bonus draws of offsets 1 to K + 1, int64
    [K + 1], since a round of K' drafts draws its bonus at offset K' + 1; and `finals`, int64 [K + 1], the residual
    draws followed by the bonus of offset K + 1, which `verify_round` takes for a round of K drafts."""

    proposals: Tensor
    acceptance: Tensor
    residuals: Tensor
    bonuses: Tensor
    finals: Tensor


class DrawTable:
    """One session's draws for DRAW_WINDOW consecutive branches at a time, made on a device by one call of the chain.

    Branch n's block holds the draws at the addresses the verifier uses: proposal, acceptance and residual at (n + j,
    n) for offsets j from 1 to K, and the bonus at (n + j, n) for j from 1 to K + 1, under the session's seed and
    namespace. A block outside the window moves the window to start at its branch. The last block stays made, since a
    round drafts on a branch and the next round verifies on it. A table row holds the bonus of offset K + 1 twice,
    after the residuals and among the bonuses, so a round of K drafts takes its final draws as one view, with no copy.
    `rows` makes a window's draws, `table_rows` by default; what it returns is copied before its next call. A block's
    tensors are views of the table, which the next window's refill overwrites in place, so a caller that keeps a block
    past a refill copies it first.
    """

    def __init__(
        self, *, seed: int, namespace: int, draft_length: int, device: torch.device, rows: TableRows = table_rows
    ) -> None:
        self._rows, self._device = rows, device
        self._head = torch.full((), chain_head(seed=seed, namespace=namespace), dtype=torch.int64, device=device)
        width = draft_length
        # why: the columns are made on the device, since a host tensor's copy there would wait for the GPU
        steps = torch.arange(1, width + 2, dtype=torch.int64, device=device)
        self._offsets = torch.cat((steps[:width], steps[:width], steps[:width], steps[width:], steps))
        counts = ((Role.PROPOSAL, width), (Role.ACCEPTANCE, width), (Role.RESIDUAL, width), (Role.BONUS, width + 2))
        self._roles = torch.cat(
            [torch.full((count,), int(role), dtype=torch.int64, device=device) for role, count in counts]
        )
        self._width = width
        self._start = -DRAW_WINDOW
        self._made: tuple[int, BlockDraws] | None = None
        self._draws = torch.empty((DRAW_WINDOW, self._offsets.size(0)), dtype=torch.int64, device=device)
        self._uniforms = torch.empty((DRAW_WINDOW, width), dtype=torch.float64, device=device)

    def block(self, branch: int) -> BlockDraws:
        """The draws of the block after the newest committed token at `branch`, as views of the table."""
        if self._made is not None and self._made[0] == branch:
            return self._made[1]
        if not self._start <= branch < self._start + DRAW_WINDOW:
            self._fill(branch)
        row, width = branch - self._start, self._width
        draws = self._draws[row]
        block = BlockDraws(
            proposals=draws[:width],
            acceptance=self._uniforms[row],
            residuals=draws[2 * width : 3 * width],
            bonuses=draws[3 * width + 1 :],
            finals=draws[2 * width : 3 * width + 1],
        )
        self._made = branch, block
        return block

    def _fill(self, start: int) -> None:
        """Draw the window of branches `start` onwards."""
        first = torch.full((), start, dtype=torch.int64, device=self._device)
        draws, uniforms = self._rows(first, self._head, self._offsets, self._roles, self._width)
        self._draws.copy_(draws)
        self._uniforms.copy_(uniforms)
        self._start = start
