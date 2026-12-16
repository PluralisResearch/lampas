"""The exact sampler is checked at every verification step. The emitted token follows the target's row, the rows are
built as declared, and each draw becomes a decision by the declared rules. The oracles are written here from Chen et
al. 2023 (Algorithm 2) and DSpark's appendix A, and none calls the code under test to compute an expected value."""

import bisect
import itertools
import math
from collections import defaultdict

import numpy as np
import pytest
import torch
from hypothesis import given
from hypothesis import strategies as st
from torch.nn import functional

from pluralis.contracts.profile import DraftingRule
from pluralis.engine.sampling import kernel
from pluralis.engine.sampling.address import Role
from pluralis.engine.sampling.rows import (
    NUCLEUS_CANDIDATES,
    NonFiniteLogitsError,
    SamplingParams,
    SamplingParamsError,
    processed_row,
    proposal_law,
)
from pluralis.engine.sampling.speculative import (
    RoundShapeError,
    Verdict,
    accept_probability,
    bonus,
    speculative_round,
)

V = 4
LAW_TOLERANCE = 1e-12
SCALE = 1 << 53
# units: 53-bit draws. Every 16-bit cell's midpoint, u = (g + 0.5) / 2^16, and both ends of the range
SIXTEEN_BIT_DRAWS = [(g << 37) + (1 << 36) for g in range(1 << 16)] + [0, SCALE - 1]
EIGHT_BIT_DRAWS = [(g << 45) + (1 << 44) for g in range(1 << 8)] + [0, SCALE - 1]
# units: 53-bit draws at u = (g + 0.5) / 16, the grid of SAMPLER-6
SIXTEEN_POINTS = [(2 * g + 1) << 48 for g in range(16)]


def tensor(values):
    return torch.tensor(values, dtype=torch.float64)


def rows(table):
    """A target or proposal that depends only on the step. Step j reads row j, and every step past the table reads the
    last row."""
    tensors = [tensor(row) for row in table]
    return lambda j, history: tensors[min(j, len(tensors) - 1)]


def prefix_dependent(base, shift):
    """A row rolled by `shift` times the sum of the accepted prefix, so a residual from another prefix shows."""
    row = tensor(base)
    return lambda j, history: torch.roll(row, shift * sum(history))


def step_laws(target, proposal, draft_length, verify=lambda j, history: True):
    """Enumerate every draft and every acceptance outcome exactly, with the production laws.

    Returns, for each step j reached with accepted prefix h, the mass of reaching it, and the mass of each token
    emitted there. Each emitted token is an accepted draft, a residual token after a rejection, or the bonus token."""
    reached, emitted = defaultdict(float), defaultdict(float)

    def emit(j, history, row, mass):
        for token, chance in enumerate(row.tolist()):
            emitted[(j, history, token)] += mass * chance

    def walk(j, history, mass):
        reached[(j, history)] += mass
        p = target(j, history)
        if j >= draft_length:
            emit(j, history, bonus(p), mass)
            return
        if not verify(j, history):
            emit(j, history, p, mass)
            return
        q = proposal(j, history)
        for draft, chance in enumerate(q.tolist()):
            if chance == 0:
                continue
            kept = accept_probability(p, q, draft)
            emitted[(j, history, draft)] += mass * chance * kept
            if kept > 0:
                walk(j + 1, (*history, draft), mass * chance * kept)
            if kept < 1:
                emit(j, history, kernel.residual(p, q), mass * chance * (1 - kept))

    walk(0, (), 1.0)
    return reached, emitted


def law_gap(reached, emitted, target):
    """The largest gap, over every step reached, between the mass emitted there and the mass of reaching it, and
    between the law of the token emitted there and the target's row."""
    gaps = [0.0]
    for (j, history), mass in reached.items():
        tokens = [emitted[(j, history, token)] for token in range(V)]
        gaps.append(abs(sum(tokens) - mass))
        gaps.extend(abs(m / mass - chance) for m, chance in zip(tokens, target(j, history).tolist(), strict=True))
    return max(gaps)


CASES = [
    pytest.param([[0.7, 0.3, 0, 0]], [[0.5, 0.5, 0, 0]], 1, id="two-token-target-uniform-proposal"),
    pytest.param([[0.7, 0.3, 0, 0]], [[1, 0, 0, 0]], 1, id="point-mass-proposal"),
    pytest.param([[0.5, 0.5, 0, 0]], [[0, 0, 0.5, 0.5]], 1, id="disjoint-support-always-rejects"),
    pytest.param([[0.4, 0.3, 0.2, 0.1]], [[0.4, 0.3, 0.2, 0.1]], 2, id="proposal-equals-target-never-rejects"),
    pytest.param(
        [[0.6, 0.4, 0, 0], [0.1, 0.2, 0.3, 0.4]],
        [[0.1, 0.9, 0, 0], [0.25, 0.25, 0.25, 0.25]],
        2,
        id="two-positions-with-bonus",
    ),
    pytest.param([[0.9, 0.1, 0, 0]], [[0.05, 0.95, 0, 0]], 3, id="mostly-rejecting-three-drafts"),
]

POSITIVE_SIMPLEX = st.lists(st.integers(1, 1000), min_size=V, max_size=V).map(lambda w: tensor(w) / sum(w))
SIMPLEX = (
    st.lists(st.integers(0, 1000), min_size=V, max_size=V)
    .filter(lambda w: sum(w) > 0)
    .map(lambda w: tensor(w) / sum(w))
)


@pytest.mark.unit
@pytest.mark.assertion("SAMPLER-1")
@pytest.mark.parametrize(("p", "q", "draft_length"), CASES)
def test_every_committed_token_follows_the_target(p, q, draft_length):
    """At every verification step the emitted token, an accepted draft, a residual token or the bonus, follows the
    target's row, one token per visit; a wrong acceptance ratio, a wrong residual or a missing bonus breaks it."""
    assert law_gap(*step_laws(rows(p), rows(q), draft_length), rows(p)) < LAW_TOLERANCE


@pytest.mark.unit
@pytest.mark.assertion("SAMPLER-1")
def test_exactness_holds_when_the_target_depends_on_the_prefix():
    """A target and a proposal whose rows depend on the accepted prefix keep the law exact at every step; only such
    rows catch a residual or a bonus taken from the row of another prefix."""
    target, proposal = prefix_dependent([0.5, 0.3, 0.15, 0.05], 1), prefix_dependent([0.4, 0.3, 0.2, 0.1], 2)
    assert law_gap(*step_laws(target, proposal, 3), target) < LAW_TOLERANCE


@pytest.mark.model
@pytest.mark.assertion("SAMPLER-1")
@given(p=POSITIVE_SIMPLEX, q=SIMPLEX, draft_length=st.integers(1, 3))
def test_exactness_holds_for_any_proposal(p, q, draft_length):
    """Any proposal law, zeros included, keeps every step's emitted token on the target's row."""
    target, proposal = (lambda j, history: p), (lambda j, history: q)
    assert law_gap(*step_laws(target, proposal, draft_length), target) < LAW_TOLERANCE


def numpy_processed(logits, temperature, top_p):
    """The declared processing, in numpy, runs float64 logits through the temperature and a softmax, then top-p over
    tokens ordered by probability with ties by token id. The order is the logits' order, which is the probabilities'
    exact order; the rounded row can tie two of them. A token is kept while the mass before it is below top-p, and the
    row is renormalised."""
    values = np.asarray(logits, dtype=np.float32).astype(np.float64)
    z = values / temperature
    p = np.exp(z - z.max())
    p /= p.sum()
    if top_p < 1:
        order = np.argsort(-values, kind="stable")
        before = np.concatenate(([0.0], np.cumsum(p[order])[:-1]))
        keep = np.zeros(len(p), dtype=bool)
        keep[order[before < top_p]] = True
        p = np.where(keep, p, 0.0)
        p /= p.sum()
    return p


@pytest.mark.model
@pytest.mark.assertion("SAMPLER-2")
@given(
    logits=st.lists(st.floats(-5, 5), min_size=2, max_size=8),
    temperature=st.sampled_from([0.6, 1.0, 1.5]),
    top_p=st.sampled_from([0.5, 0.9, 1.0]),
)
def test_the_processed_row_equals_the_numpy_pipeline(logits, temperature, top_p):
    """The processed row equals the numpy pipeline on fp32 logits; a temperature applied twice, or a top-p cut that
    keeps the wrong tokens, moves some token's probability."""
    params = SamplingParams(temperature=temperature, top_p=top_p)
    row = processed_row(torch.tensor(logits, dtype=torch.float32), params)
    assert row.dtype == torch.float64
    assert row.tolist() == pytest.approx(numpy_processed(logits, temperature, top_p).tolist(), abs=LAW_TOLERANCE)


E = math.e


@pytest.mark.unit
@pytest.mark.assertion("SAMPLER-2")
@pytest.mark.parametrize(
    ("logits", "temperature", "top_p", "expected"),
    [
        pytest.param([1, 1, 1, 0], 1.0, 0.5, [0.5, 0.5, 0, 0], id="tied-cut-keeps-the-lower-ids"),
        pytest.param([0, 1, 1, 1], 1.0, 0.5, [0, 0.5, 0.5, 0], id="tied-cut-after-a-lower-id"),
        pytest.param([0, 0, 0, 0], 1.0, 0.5, [0.5, 0.5, 0, 0], id="mass-before-equal-to-top-p-is-cut"),
        pytest.param(
            [1, 1, 1, 0], 1.0, 1.0, [E / (3 * E + 1)] * 3 + [1 / (3 * E + 1)], id="top-p-one-keeps-every-token"
        ),
        pytest.param([2, 0, 0, 0], 2.0, 1.0, [E / (E + 3)] + [1 / (E + 3)] * 3, id="temperature-divides-once"),
        pytest.param([0, -math.inf, 0, 0], 1.0, 1.0, [1 / 3, 0, 1 / 3, 1 / 3], id="a-masked-logit-is-a-zero"),
        # why: the case Hypothesis found; exp, a sum and a division give all three tokens fl(1/3), so a cut that read
        # the rounded quotients would keep tokens 0 and 1, while token 2's logit, and so its probability, is larger
        pytest.param([0, 0, 2.0**-52], 1.5, 0.5, [0.5, 0, 0.5], id="a-logit-larger-by-2-to-the-minus-52-goes-first"),
        pytest.param([0, 2.0**-57], 0.6, 0.5, [0, 1], id="probabilities-rounded-to-a-tie-keep-the-logits-order"),
        pytest.param([2, 1, 0, -1], 0.0, 1.0, [1, 0, 0, 0], id="temperature-zero-is-the-argmax"),
        pytest.param([0, 3, 3, -1], 0.0, 1.0, [0, 1, 0, 0], id="temperature-zero-gives-a-tie-to-the-lowest-id"),
        pytest.param([1, 0, 2, 2], 0.0, 0.5, [0, 0, 1, 0], id="temperature-zero-keeps-its-argmax-under-top-p"),
        pytest.param([-math.inf, -math.inf, 0, -math.inf], 0.0, 1.0, [0, 0, 1, 0], id="temperature-zero-past-masks"),
    ],
)
def test_the_processed_row_on_hand_derived_rows(logits, temperature, top_p, expected):
    """Hand-derived rows check that tied tokens at the top-p cut are kept in token-id order, that the cut is the
    smallest set whose mass reaches top-p, that top-p 1 keeps every token, that the temperature divides the logits
    once, that logits closer than the float64 row can resolve keep their order (a cut that sorts the rounded row
    keeps token 0 of logits 0 and 2^-57, whose probabilities both round to 0.5), and that temperature 0, greedy
    decoding, gives the point mass at the argmax, the lowest id on a tie, whatever the top-p and with masked
    logits beside it."""
    row = processed_row(
        torch.tensor(logits, dtype=torch.float32), SamplingParams(temperature=temperature, top_p=top_p)
    )
    assert row.tolist() == pytest.approx(expected, abs=LAW_TOLERANCE)


def whole_row_cut(logits, params):
    """The top-p cut over the whole row sorts every token stably by its logit, the order of its probability, so ties
    stay in token-id order. It adds the mass before each token in that order, keeps a token while that mass is below
    top-p, and then renormalises."""
    row = torch.softmax(logits.to(torch.float64) / params.temperature, dim=-1)
    order = torch.sort(logits.to(torch.float64), descending=True, stable=True).indices
    mass_before = functional.pad(torch.cumsum(row[order], dim=-1)[:-1], (1, 0))
    kept = torch.where(torch.zeros_like(row, dtype=torch.bool).scatter(0, order, mass_before < params.top_p), row, 0.0)
    return kept / kept.sum()


@st.composite
def long_logit_rows(draw):
    """Rows longer than the sampler's first selection. They carry logits on two or five levels, so ties straddle the
    edge of every selection, or distinct normal logits, flat enough at a small spread that the cut needs the whole
    row."""
    vocab = draw(st.sampled_from([NUCLEUS_CANDIDATES + 1, 4 * NUCLEUS_CANDIDATES, 20 * NUCLEUS_CANDIDATES]))
    spread = draw(st.sampled_from([0.25, 2.0, 8.0]))
    generator = torch.Generator().manual_seed(draw(st.integers(0, 2**32 - 1)))
    levels = draw(st.sampled_from([2, 5, None]))
    if levels is None:
        return torch.randn(vocab, generator=generator) * spread
    return torch.randint(0, levels, (vocab,), generator=generator).float() * spread


@pytest.mark.model
@pytest.mark.assertion("SAMPLER-2")
@given(logits=long_logit_rows(), top_p=st.floats(0.01, 0.999))
def test_the_top_p_cut_of_a_long_row_equals_the_cut_over_the_whole_sorted_row(logits, top_p):
    """On rows longer than the first selection, the processed row equals the cut over the whole sorted row, bit for
    bit; a selection that drops a token tied with its least probable candidate, or stops widening before the
    candidates' mass reaches top-p, keeps another set of tokens."""
    params = SamplingParams(temperature=1.0, top_p=top_p)
    assert torch.equal(processed_row(logits, params), whole_row_cut(logits, params))


@pytest.mark.unit
@pytest.mark.assertion("SAMPLER-2")
@pytest.mark.parametrize(
    ("temperature", "top_p", "refused"),
    [
        pytest.param(-1.0, 1.0, "temperature", id="negative-temperature"),
        pytest.param(math.nan, 1.0, "temperature", id="nan-temperature"),
        pytest.param(math.inf, 1.0, "temperature", id="infinite-temperature"),
        pytest.param(1.0, 0.0, "top_p", id="top-p-zero-keeps-nothing"),
        pytest.param(1.0, 1.5, "top_p", id="top-p-above-one"),
        pytest.param(1.0, math.nan, "top_p", id="nan-top-p"),
    ],
)
def test_sampling_params_refuse_values_outside_their_range(temperature, top_p, refused):
    """A temperature below 0 or not finite, and a top-p outside (0, 1], are refused; a negative temperature turns the
    softmax upside down, and top-p 0 keeps no token."""
    with pytest.raises(SamplingParamsError, match=rf"^{refused} = "):
        SamplingParams(temperature=temperature, top_p=top_p)


@pytest.mark.unit
@pytest.mark.assertion("SAMPLER-2")
@pytest.mark.parametrize("temperature", [1.0, 0.0], ids=["card-temperature", "temperature-zero"])
@pytest.mark.parametrize("top_p", [1.0, 0.9], ids=["whole-row", "top-p-cut"])
@pytest.mark.parametrize(
    "logits",
    [
        pytest.param([0.0, math.nan, 1.0, 0.0], id="nan"),
        pytest.param([0.0, math.inf, 1.0, 0.0], id="plus-infinity"),
        pytest.param([-math.inf] * 4, id="every-logit-masked"),
    ],
)
def test_logits_that_give_no_distribution_are_refused(logits, top_p, temperature):
    """A NaN or +inf logit, or every logit at -inf, gives no distribution and is refused where the logits enter the
    sampler, at temperature 0 as at any other; a NaN row would keep every draft, since the acceptance threshold
    min(1, NaN) is 1 in Python, and an argmax would take the NaN's or the +inf's token, or token 0 of a masked row."""
    with pytest.raises(NonFiniteLogitsError, match="no distribution"):
        processed_row(torch.tensor(logits, dtype=torch.float32), SamplingParams(temperature=temperature, top_p=top_p))


def step_laws_with_retrospective_admission(target, proposal, draft_length, admit):
    """A test-local model of the defect in DSpark's appendix A, where whether draft j is verified is decided after
    seeing it. Production has no interface for it; the model shows the oracle sees the bias."""
    reached, emitted = defaultdict(float), defaultdict(float)

    def emit(j, history, row, mass):
        for token, chance in enumerate(row.tolist()):
            emitted[(j, history, token)] += mass * chance

    def walk(j, history, mass):
        reached[(j, history)] += mass
        p = target(j, history)
        if j >= draft_length:
            emit(j, history, bonus(p), mass)
            return
        q = proposal(j, history)
        for draft, chance in enumerate(q.tolist()):
            if chance == 0:
                continue
            if not admit(j, history, draft):
                emit(j, history, p, mass * chance)
                continue
            kept = accept_probability(p, q, draft)
            emitted[(j, history, draft)] += mass * chance * kept
            if kept > 0:
                walk(j + 1, (*history, draft), mass * chance * kept)
            if kept < 1:
                emit(j, history, kernel.residual(p, q), mass * chance * (1 - kept))

    walk(0, (), 1.0)
    return reached, emitted


@pytest.mark.unit
@pytest.mark.assertion("SAMPLER-3")
def test_retrospective_admission_biases_the_law_to_85_15():
    """Admitting a draft for verification after seeing it gives 85/15 for the target 70/30 under the proposal 50/50,
    DSpark's appendix A to the digit, and the oracle reports the gap; an oracle too weak to see it would pass."""
    target, proposal = rows([[0.7, 0.3, 0, 0]]), rows([[0.5, 0.5, 0, 0]])
    reached, emitted = step_laws_with_retrospective_admission(
        target, proposal, 1, admit=lambda j, h, draft: draft == 0
    )
    assert [emitted[(0, (), token)] for token in range(2)] == pytest.approx([0.85, 0.15], abs=LAW_TOLERANCE)
    assert law_gap(reached, emitted, target) > 0.1


@pytest.mark.unit
@pytest.mark.assertion("SAMPLER-3")
@pytest.mark.parametrize(
    "verify",
    [
        pytest.param(lambda j, history: True, id="verify-everything"),
        pytest.param(lambda j, history: not (history and history[-1] == 1), id="stop-after-a-low-confidence-token"),
        pytest.param(lambda j, history: j < 1 + history.count(0), id="budget-grows-with-a-confident-prefix"),
    ],
)
def test_a_causal_trim_keeps_the_law_exact(verify):
    """A trim that decides from the position and the accepted prefix only, never from the draft it trims, keeps every
    step's emitted token on the target's row."""
    target, proposal = rows([[0.7, 0.3, 0, 0]]), rows([[0.5, 0.5, 0, 0]])
    assert law_gap(*step_laws(target, proposal, 3, verify), target) < LAW_TOLERANCE


@pytest.mark.unit
@pytest.mark.assertion("SAMPLER-4")
@pytest.mark.parametrize(
    ("rule", "logits", "params", "expected"),
    [
        pytest.param(
            DraftingRule.POINT_MASS,
            [2.0, 1.0, 0.0, -1.0],
            SamplingParams(temperature=1.0, top_p=1.0),
            [1, 0, 0, 0],
            id="argmax-draft-is-a-point-mass",
        ),
        pytest.param(
            DraftingRule.POINT_MASS,
            [0.0, 3.0, 3.0, -1.0],
            SamplingParams(temperature=1.0, top_p=1.0),
            [0, 1, 0, 0],
            id="tied-argmax-takes-the-lowest-id",
        ),
        pytest.param(
            DraftingRule.SAMPLED,
            [0.0, 0.0, 0.0, 0.0],
            SamplingParams(temperature=1.0, top_p=1.0),
            [0.25, 0.25, 0.25, 0.25],
            id="sampled-draft-is-its-softmax",
        ),
        pytest.param(
            DraftingRule.SAMPLED,
            [2.0, 2.0, 0.0, 0.0],
            SamplingParams(temperature=1.0, top_p=0.5),
            [0.5, 0.5, 0, 0],
            id="truncated-draft-is-the-truncated-softmax",
        ),
        pytest.param(
            DraftingRule.SAMPLED,
            [2.0, 1.0, 0.0, -1.0],
            SamplingParams(temperature=0.0, top_p=1.0),
            [1, 0, 0, 0],
            id="sampled-draft-at-temperature-zero-is-a-point-mass",
        ),
        pytest.param(
            DraftingRule.SAMPLED,
            [0.0, 3.0, 3.0, -1.0],
            SamplingParams(temperature=0.0, top_p=0.95),
            [0, 1, 0, 0],
            id="sampled-draft-at-temperature-zero-gives-a-tie-to-the-lowest-id",
        ),
    ],
)
def test_the_proposal_law_is_the_one_actually_sampled(rule, logits, params, expected):
    """An argmax draft's law is a point mass and a sampled draft's is its processed softmax, at temperature 0 the
    point mass at the argmax; passing the softmax as q for an argmax draft is the known error of point-mass drafting,
    and a softmax at temperature 0 would draw drafts the greedy target never keeps."""
    law = proposal_law(torch.tensor(logits, dtype=torch.float32), rule, params)
    assert law.dtype == torch.float64
    assert law.tolist() == pytest.approx(expected, abs=LAW_TOLERANCE)


@pytest.mark.model
@pytest.mark.assertion("SAMPLER-4")
@given(pair=st.tuples(POSITIVE_SIMPLEX, SIMPLEX).filter(lambda pair: bool((pair[0] > pair[1]).any())))
def test_the_residual_is_a_distribution_on_the_tokens_the_target_favours(pair):
    """Where the target favours some token over the proposal, the residual sums to 1 and is positive exactly where
    p > q; a residual of max(q - p, 0) sits on the wrong tokens."""
    p, q = pair
    residual = kernel.residual(p, q)
    assert (residual > 0).tolist() == (p > q).tolist()
    assert float(residual.sum()) == pytest.approx(1.0, abs=LAW_TOLERANCE)


@pytest.mark.unit
@pytest.mark.assertion("SAMPLER-4")
def test_a_residual_below_2_to_the_minus_53_per_token_keeps_its_support():
    """A residual whose unnormalised mass is 2^-54 per token keeps its support after quantising, because it is
    normalised first, to (0.5, 0.5, 0, 0). Flooring it unnormalised gives zero weights and sends the draw outside
    its support."""
    p = tensor([0.25 + 2**-54, 0.25 + 2**-54, 0.25 - 2**-54, 0.25 - 2**-54])
    q = tensor([0.25, 0.25, 0.25, 0.25])
    residual = kernel.residual(p, q)
    assert residual.tolist() == [0.5, 0.5, 0.0, 0.0]
    assert kernel.weights(residual).tolist() == [1 << 52, 1 << 52, 0, 0]


@pytest.mark.unit
@pytest.mark.assertion("SAMPLER-4")
def test_a_residual_whose_float64_sum_is_zero_samples_from_the_target():
    """When rounding leaves p at or below q everywhere, the residual's float64 sum is exactly 0 and the residual is p
    itself, a distribution, instead of 0/0."""
    p = tensor([0.5, 0.5 - 2**-54, 0, 0])
    q = tensor([0.5, 0.5, 0, 0])
    assert kernel.residual(p, q).tolist() == p.tolist()


@pytest.mark.unit
@pytest.mark.assertion("SAMPLER-4")
@pytest.mark.parametrize(
    "decide",
    [
        pytest.param(lambda p, q: accept_probability(p, q, 2), id="accept-probability"),
        pytest.param(lambda p, q: kernel.accept(p, q, 2, 0), id="accept"),
        pytest.param(lambda p, q: kernel.accept_each(p, q, 2, torch.tensor([0])), id="accept-each"),
    ],
)
def test_a_draft_outside_the_proposal_law_is_refused(decide):
    """A draft with probability 0 under q was not drawn from q; the verifier refuses it instead of accepting it with
    the ratio p/0, which would keep every such draft."""
    with pytest.raises(kernel.DraftOutsideProposalError, match="probability 0 under the proposal law"):
        decide(tensor([0.25, 0.25, 0.25, 0.25]), tensor([0.5, 0.5, 0, 0]))


def declared_accepts(p, q, draft, draws):
    """The declared acceptance test passes when u = k x 2^-53 is below min(1, p(x) / q(x)), in float64."""
    threshold = min(1.0, p[draft] / q[draft])
    return [k * 2**-53 < threshold for k in draws]


def declared_picks(row, draws):
    """The declared integer inverse CDF in Python integers, built from weights floor(r x 2^53), their running sums C
    and total W, t = (k x W) >> 53, and the first token whose running sum passes t."""
    cumulative = list(itertools.accumulate(math.floor(r * SCALE) for r in row))
    return [bisect.bisect_right(cumulative, (k * cumulative[-1]) >> 53) for k in draws]


def declared_residual(p, q):
    """max(p - q, 0) over its float64 sum."""
    excess = [max(pi - qi, 0.0) for pi, qi in zip(p, q, strict=True)]
    return [e / sum(excess) for e in excess]


def acceptance_boundary(p, q, draft):
    """The draws on both sides of the acceptance threshold are the smallest k with k x 2^-53 at or above min(1, p/q),
    and its neighbours. A threshold of at least 0.5 is itself a multiple of 2^-53, so `<` and `<=` differ there."""
    smallest = math.ceil(min(1.0, p[draft] / q[draft]) * SCALE)
    return [k for k in (smallest - 1, smallest, smallest + 1) if 0 <= k < SCALE]


def pick_boundaries(row):
    """The draws on both sides of every running sum C_i below the total are the smallest k whose scaled draw (k x W) >>
    53 reaches C_i, and k - 1. A scaled draw off by one, which a dropped carry gives, changes the token only at such
    draws."""
    cumulative = list(itertools.accumulate(math.floor(r * SCALE) for r in row))
    smallest = [-(-(c * SCALE) // cumulative[-1]) for c in cumulative[:-1]]
    return [d for k in smallest for d in (k - 1, k) if 0 <= d < SCALE]


KERNEL_CASES = [
    pytest.param([0.7, 0.3, 0, 0], [0.5, 0.5, 0, 0], 1, id="likely-rejection"),
    pytest.param([0.4, 0.3, 0.2, 0.1], [0.1, 0.2, 0.3, 0.4], 3, id="four-way-residual"),
    pytest.param([0.3, 0, 0.4, 0.3], [0.1, 0.2, 0.3, 0.4], 3, id="zero-weight-tokens-between"),
]


@pytest.mark.unit
@pytest.mark.assertion("SAMPLER-5")
@pytest.mark.parametrize(("p", "q", "draft"), KERNEL_CASES)
def test_accept_decides_as_the_declared_rule_on_every_16_bit_draw(p, q, draft):
    """The acceptance decision is u < min(1, p/q) on every 16-bit draw, at both ends of the range and on both sides of
    the threshold; a drift from the declared rule breaks the recomputation of a decision from a recorded draw."""
    draws = SIXTEEN_BIT_DRAWS + acceptance_boundary(p, q, draft)
    scalar_draws = EIGHT_BIT_DRAWS + acceptance_boundary(p, q, draft)
    assert kernel.accept_each(tensor(p), tensor(q), draft, torch.tensor(draws)).tolist() == (
        declared_accepts(p, q, draft, draws)
    )
    assert [kernel.accept(tensor(p), tensor(q), draft, k) for k in scalar_draws] == (
        declared_accepts(p, q, draft, scalar_draws)
    )


@pytest.mark.unit
@pytest.mark.assertion("SAMPLER-5")
@pytest.mark.parametrize(
    "row",
    [
        pytest.param([0.7, 0.3, 0, 0], id="two-tokens"),
        pytest.param([0.5, 0.5, 0, 0], id="two-equal-tokens"),
        pytest.param([0.4, 0.3, 0.2, 0.1], id="four-tokens-falling"),
        pytest.param([0.1, 0.2, 0.3, 0.4], id="four-tokens-rising"),
        pytest.param([0.3, 0, 0.4, 0.3], id="a-zero-weight-token-between"),
    ],
)
def test_pick_is_the_integer_inverse_cdf_on_every_16_bit_draw(row):
    """A token drawn from a row is the declared integer inverse CDF of its weights on every 16-bit draw and on both
    sides of every running sum; a float cumulative sum, another scaling or a scaled draw off by one drifts from it."""
    weights = kernel.weights(tensor(row))
    draws, scalar_draws = SIXTEEN_BIT_DRAWS + pick_boundaries(row), EIGHT_BIT_DRAWS + pick_boundaries(row)
    assert kernel.pick_each(weights, torch.tensor(draws)).tolist() == declared_picks(row, draws)
    assert [kernel.pick(weights, k) for k in scalar_draws] == declared_picks(row, scalar_draws)


@pytest.mark.unit
@pytest.mark.assertion("SAMPLER-5")
@pytest.mark.parametrize(("p", "q", "draft"), KERNEL_CASES)
def test_residual_token_is_the_inverse_cdf_of_the_normalised_residual(p, q, draft):
    """A residual token is the declared integer inverse CDF of the normalised residual on every 16-bit draw and on
    both sides of every running sum of its weights."""
    residual = declared_residual(p, q)
    draws, scalar_draws = SIXTEEN_BIT_DRAWS + pick_boundaries(residual), EIGHT_BIT_DRAWS + pick_boundaries(residual)
    assert kernel.residual_token_each(tensor(p), tensor(q), torch.tensor(draws)).tolist() == (
        declared_picks(residual, draws)
    )
    assert [kernel.residual_token(tensor(p), tensor(q), k) for k in scalar_draws] == (
        declared_picks(residual, scalar_draws)
    )


@pytest.mark.model
@pytest.mark.assertion("SAMPLER-5")
@given(row=SIMPLEX, k=st.integers(min_value=0, max_value=SCALE - 1))
def test_both_forms_of_pick_follow_the_declared_rule_on_any_draw(row, k):
    """On any 53-bit draw, its low bits included, both forms of `pick` give the declared integer inverse CDF; the
    grid's midpoints leave the low bits at zero, and the vector form splits the draw at bit 26."""
    weights = kernel.weights(row)
    expected = declared_picks(row.tolist(), [k])
    assert kernel.pick_each(weights, torch.tensor([k])).tolist() == expected
    assert [kernel.pick(weights, k)] == expected


@pytest.mark.unit
@pytest.mark.assertion("SAMPLER-5")
@pytest.mark.parametrize(
    "pick",
    [
        pytest.param(lambda weights: kernel.pick(weights, 0), id="pick"),
        pytest.param(lambda weights: kernel.pick_each(weights, torch.tensor([0])), id="pick-each"),
    ],
)
@pytest.mark.parametrize(
    "row",
    [pytest.param([0, 2**-54, 0, 0], id="no-weight"), pytest.param([1, 1, 1, 0], id="three-times-a-distribution")],
)
def test_weights_that_are_not_a_distribution_are_refused(pick, row):
    """Weights that total 0 or more than 2^54 are refused. A total of 0 would return the vocabulary size, a token id
    that does not exist, and a larger total is no distribution's and could overflow the running sums."""
    with pytest.raises(kernel.RowWeightError, match="so the row is not a distribution"):
        pick(kernel.weights(tensor(row)))


ROUND_TARGETS = [[0.6, 0.4, 0, 0], [0.1, 0.2, 0.3, 0.4], [0.3, 0.3, 0.2, 0.2]]
ROUND_PROPOSALS = [[0.1, 0.9, 0, 0], [0.25, 0.25, 0.25, 0.25]]


def grid_draws(first, second, last):
    """The round's draws are the acceptance of draft j from the first two points, and the residual or the bonus from
    the last. Any other address is a KeyError, so a round that asks for one fails."""
    table = {
        (1, Role.ACCEPTANCE): first,
        (2, Role.ACCEPTANCE): second,
        (1, Role.RESIDUAL): last,
        (2, Role.RESIDUAL): last,
        (3, Role.BONUS): last,
    }
    return lambda offset, role: table[(offset, role)]


def algorithm_2(drafts, first, second, last):
    """Chen et al. 2023, Algorithm 2, with the declared draw mapping. It keeps draft j while u_j < min(1, p/q), takes
    one residual token and stops at the first rejection, and after every draft takes the bonus token from the last
    target row."""
    accepted = []
    for j, (draft, u) in enumerate(zip(drafts, (first, second), strict=True)):
        p, q = ROUND_TARGETS[j], ROUND_PROPOSALS[j]
        if declared_accepts(p, q, draft, [u])[0]:
            accepted.append(draft)
            continue
        token = declared_picks(declared_residual(p, q), [last])[0]
        return Verdict(accepted_count=j, tokens=(*accepted, token))
    token = declared_picks(ROUND_TARGETS[len(drafts)], [last])[0]
    return Verdict(accepted_count=len(drafts), tokens=(*accepted, token))


@pytest.mark.unit
@pytest.mark.assertion("SAMPLER-6")
@pytest.mark.parametrize(
    "first_draws", list(itertools.batched(SIXTEEN_POINTS, 4)), ids=[f"first-draws-{i}-of-4" for i in range(1, 5)]
)
@pytest.mark.parametrize("drafts", list(itertools.product([0, 1], range(V))), ids=lambda d: f"drafts-{d[0]}-{d[1]}")
def test_the_round_matches_algorithm_2_on_a_16_point_draw_grid(drafts, first_draws):
    """For each draft pair in the proposal's support and every point of a 16-point grid per draw, the production round
    gives Algorithm 2's verdict; a loop that stops at the wrong step or draws the bonus from the wrong row differs. A
    case takes a quarter of the first draw's points, so it stays inside the unit budget."""
    targets, proposals = [tensor(row) for row in ROUND_TARGETS], [tensor(row) for row in ROUND_PROPOSALS]
    grid = list(itertools.product(first_draws, SIXTEEN_POINTS, SIXTEEN_POINTS))
    assert [speculative_round(targets, proposals, drafts, grid_draws(*point)) for point in grid] == [
        algorithm_2(drafts, *point) for point in grid
    ]


@pytest.mark.unit
@pytest.mark.assertion("SAMPLER-6")
@pytest.mark.parametrize(
    ("target_count", "proposal_count"),
    [
        pytest.param(2, 2, id="no-bonus-row"),
        pytest.param(4, 2, id="a-row-past-the-bonus"),
        pytest.param(3, 1, id="a-draft-without-its-law"),
    ],
)
def test_a_round_whose_rows_do_not_match_its_drafts_is_refused(target_count, proposal_count):
    """A round with two drafts needs three target rows and two proposal rows; any other count is refused, since a
    missing row would be read from the wrong position and an extra row ignored."""
    targets = [tensor(ROUND_TARGETS[-1])] * target_count
    proposals = [tensor(ROUND_PROPOSALS[-1])] * proposal_count
    with pytest.raises(RoundShapeError, match="2 drafts need 3 target rows and 2 proposal rows"):
        speculative_round(targets, proposals, (0, 1), grid_draws(*SIXTEEN_POINTS[:3]))


GREEDY = SamplingParams(temperature=0.0, top_p=1.0)
# why: the target's argmaxes are 1, 3 and 0; its first row ties tokens 1 and 2 at the top, and the greedy row is
# token 1's
GREEDY_TARGET_LOGITS = [[0.0, 2.0, 2.0, -1.0], [0.5, -1.0, 0.0, 1.5], [3.0, 1.0, 1.0, 0.0]]
# units: 53-bit draws, the least, the middle and the greatest
GREEDY_DRAWS = [0, SCALE // 2, SCALE - 1]


@pytest.mark.unit
@pytest.mark.assertion("SAMPLER-6")
@pytest.mark.parametrize("draw", GREEDY_DRAWS, ids=["least-draw", "middle-draw", "greatest-draw"])
@pytest.mark.parametrize("rule", list(DraftingRule), ids=lambda rule: rule.value)
@pytest.mark.parametrize(
    ("draft_logits", "drafts", "expected"),
    [
        pytest.param(
            [[0, 1, 0, 0], [0, 0, 0, 1]],
            (1, 3),
            Verdict(accepted_count=2, tokens=(1, 3, 0)),
            id="argmax-drafts-are-kept-and-the-bonus-is-the-argmax",
        ),
        pytest.param(
            [[0, 1, 0, 0], [0, 0, 1, 0]],
            (1, 2),
            Verdict(accepted_count=1, tokens=(1, 3)),
            id="a-draft-off-the-argmax-is-replaced-by-it",
        ),
        pytest.param(
            [[0, 0, 1, 0], [0, 0, 0, 1]],
            (2, 3),
            Verdict(accepted_count=0, tokens=(1,)),
            id="a-draft-tied-at-the-top-above-the-lowest-id-is-replaced",
        ),
    ],
)
def test_at_temperature_zero_the_round_keeps_exactly_the_drafts_that_are_the_targets_argmax(
    draft_logits, drafts, expected, rule, draw
):
    """At temperature 0 the target's rows and the drafts' laws, under either rule, are point masses at their
    argmaxes, so on any draw the round keeps drafts while they are the target's argmax and then commits the target's
    argmax, the tokens of greedy decoding. A draft kept off the argmax, a residual or bonus off it, or a target that
    gives a tie to another token than the lowest id changes the verdict."""
    targets = [processed_row(torch.tensor(row, dtype=torch.float32), GREEDY) for row in GREEDY_TARGET_LOGITS]
    proposals = [proposal_law(torch.tensor(row, dtype=torch.float32), rule, GREEDY) for row in draft_logits]
    assert speculative_round(targets, proposals, drafts, lambda offset, role: draw) == expected
