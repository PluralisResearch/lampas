"""The sampler's tensor operations on the CPU give the scalar sampler's bits (SAMPLER-13), and a session's draw table
holds the draws at the verifier's addresses (RNG-6). The scalar sampler is the oracle where the two are compared, and
the declared rules, written here in Python integers and floats, where the tensor form is checked on its own."""

import bisect
import itertools
import math

import pytest
import torch
from hypothesis import given
from hypothesis import strategies as st

from pluralis.contracts.profile import DraftingRule
from pluralis.engine.executor import SessionPolicy
from pluralis.engine.sampling.address import ADDRESS_VERSION, DrawAddress, Role, draw, top53, uniform
from pluralis.engine.sampling.device import DrawTable, picks, processed_rows, proposal, proposal_rows, verify_round
from pluralis.engine.sampling.rows import NUCLEUS_CANDIDATES, SamplingParams, processed_row, proposal_law
from pluralis.engine.stage.verifier import UnknownDraftsError, Verifier

SCALE = 1 << 53
CPU = torch.device("cpu")
# units: 53-bit draws. Every 16-bit cell's midpoint, u = (g + 0.5) / 2^16, and both ends of the range
SIXTEEN_BIT_DRAWS = [(g << 37) + (1 << 36) for g in range(1 << 16)] + [0, SCALE - 1]
# units: 53-bit draws at u = (g + 0.5) / 8, a grid of eight points a draw
EIGHT_POINTS = [(2 * g + 1) << 49 for g in range(8)]
ROUND_TARGETS = [[0.6, 0.4, 0, 0], [0.1, 0.2, 0.3, 0.4], [0.3, 0.3, 0.2, 0.2]]
ROUND_PROPOSALS = [[0.1, 0.9, 0, 0], [0.25, 0.25, 0.25, 0.25]]
E = math.e


def tensor(values):
    return torch.tensor(values, dtype=torch.float64)


def declared_accepts(p, q, draft, draws):
    """The declared acceptance test passes when u = k x 2^-53 is below min(1, p(x) / q(x)), in float64."""
    threshold = min(1.0, p[draft] / q[draft])
    return [k * 2**-53 < threshold for k in draws]


def declared_picks(row, draws):
    """The declared integer inverse CDF in Python integers: weights floor(r x 2^53), their running sums C and total W,
    t = (k x W) >> 53, and the first token whose running sum passes t."""
    cumulative = list(itertools.accumulate(math.floor(r * SCALE) for r in row))
    return [bisect.bisect_right(cumulative, (k * cumulative[-1]) >> 53) for k in draws]


def declared_residual(p, q):
    """max(p - q, 0) over its float64 sum."""
    excess = [max(pi - qi, 0.0) for pi, qi in zip(p, q, strict=True)]
    return [e / sum(excess) for e in excess]


def pick_boundaries(row):
    """The draws on both sides of every running sum C_i below the total: the smallest k whose scaled draw reaches C_i,
    and k - 1, where a scaled draw off by one changes the token."""
    cumulative = list(itertools.accumulate(math.floor(r * SCALE) for r in row))
    smallest = [-(-(c * SCALE) // cumulative[-1]) for c in cumulative[:-1]]
    return [d for k in smallest for d in (k - 1, k) if 0 <= d < SCALE]


def algorithm_2(targets, proposals, drafts, firsts, last):
    """Chen et al. 2023, Algorithm 2, with the declared draw mapping: keep draft j while u_j < min(1, p/q), take one
    residual token and stop at the first rejection, and after every draft take the bonus from the last target row.
    The accepted count and the committed tokens."""
    accepted = []
    for j, (draft, u) in enumerate(zip(drafts, firsts, strict=True)):
        p, q = targets[j], proposals[j]
        if declared_accepts(p, q, draft, [u])[0]:
            accepted.append(draft)
            continue
        return j, (*accepted, declared_picks(declared_residual(p, q), [last])[0])
    return len(drafts), (*accepted, declared_picks(targets[len(drafts)], [last])[0])


def device_round(targets, proposals, drafts, firsts, last):
    """The tensor round on the CPU for target rows and proposal laws given as lists, the acceptance draws `firsts` and
    one draw `last` for the residual and the bonus; the accepted count, the outside-law flags and the tokens."""
    count = len(drafts)
    laws = torch.cat((tensor(proposals), torch.zeros(1, len(targets[0]), dtype=torch.float64)))
    acceptance = torch.tensor(firsts, dtype=torch.int64).to(torch.float64) * 2.0**-53
    finals = torch.full((count + 1,), last, dtype=torch.int64)
    zero = torch.zeros((), dtype=torch.int64)
    outcome = verify_round(tensor(targets), zero, laws, torch.tensor(drafts), acceptance, finals).tolist()
    accepted, _nonfinite, *rest = outcome
    return accepted, rest[:count], tuple(rest[count:][: accepted + 1])


@pytest.mark.unit
@pytest.mark.assertion("RNG-6")
@pytest.mark.parametrize("draft_length", [3, 0], ids=["k3", "k0"])
def test_the_draw_table_holds_each_blocks_draws_at_the_verifiers_addresses(draft_length):
    """Every entry of the blocks at branches 0, 1, 1 again, 63, 64, 65, 200 and 63 again, in that order, so the table
    fills four times, is the draw at its address: proposal, acceptance and residual at (n + j, n) for j from 1 to K,
    the bonus at (n + j, n) for j from 1 to K + 1, the acceptance as its uniform, and the final draws the residuals
    and the bonus of offset K + 1. A column taken from another role, an offset or a branch one off, or a refill or a
    kept block that held the old window, gives another draw."""
    seed, namespace = (1 << 64) - 1, 7
    table = DrawTable(seed=seed, namespace=namespace, draft_length=draft_length, device=CPU)

    def scalar(branch, offset, role):
        address = DrawAddress(
            version=ADDRESS_VERSION,
            seed=seed,
            namespace=namespace,
            position=branch + offset,
            branch=branch,
            role=role,
            index=0,
        )
        return draw(address)

    seen, expected = [], []
    for branch in (0, 1, 1, 63, 64, 65, 200, 63):
        block = table.block(branch)
        offsets = range(1, draft_length + 1)
        residuals = [top53(scalar(branch, j, Role.RESIDUAL)) for j in offsets]
        bonuses = [top53(scalar(branch, j, Role.BONUS)) for j in range(1, draft_length + 2)]
        seen.append(
            (
                block.proposals.tolist(),
                block.acceptance.tolist(),
                block.residuals.tolist(),
                block.bonuses.tolist(),
                block.finals.tolist(),
            )
        )
        expected.append(
            (
                [top53(scalar(branch, j, Role.PROPOSAL)) for j in offsets],
                [uniform(scalar(branch, j, Role.ACCEPTANCE)) for j in offsets],
                residuals,
                bonuses,
                [*residuals, bonuses[-1]],
            )
        )
    assert seen == expected


HAND_ROWS = [
    pytest.param([1, 1, 1, 1], 1.0, 0.5, id="ties-at-the-cut-keep-the-lowest-ids"),
    pytest.param([3, 1, 0, -1], 1.0, 0.9, id="the-smallest-set-reaching-top-p"),
    pytest.param([2, 0, 0, 0], 2.0, 1.0, id="temperature-divides-once"),
    pytest.param([0, -math.inf, 0, 0], 1.0, 0.7, id="a-masked-logit-is-a-zero"),
    pytest.param([0, 0, 2.0**-52], 1.5, 0.5, id="a-logit-larger-by-2-to-the-minus-52-goes-first"),
    pytest.param([0, 2.0**-57], 0.6, 0.5, id="probabilities-rounded-to-a-tie-keep-the-logits-order"),
    pytest.param([-0.0, 0.0, -0.0, -1.0], 1.0, 0.5, id="minus-zero-ties-plus-zero"),
    pytest.param([-2.0, -1.0, -1.0, -3.0], 0.8, 0.6, id="negative-logits"),
    pytest.param([2, 1, 0, -1], 0.0, 1.0, id="temperature-zero-is-the-argmax"),
    pytest.param([0, 3, 3, -1], 0.0, 1.0, id="temperature-zero-gives-a-tie-to-the-lowest-id"),
    pytest.param([1, 0, 2, 2], 0.0, 0.5, id="temperature-zero-keeps-its-argmax-under-top-p"),
    pytest.param([-math.inf, -math.inf, 0, -math.inf], 0.0, 1.0, id="temperature-zero-past-masks"),
]


@pytest.mark.unit
@pytest.mark.assertion("SAMPLER-13")
@pytest.mark.parametrize(("logits", "temperature", "top_p"), HAND_ROWS)
def test_the_processed_rows_are_the_scalar_rows_bit_for_bit(logits, temperature, top_p):
    """On hand-chosen rows, ties at the cut, logits closer than the float64 row resolves, -0.0 beside +0.0, negative
    logits and temperature 0's point masses among them, the tensor rows, alone and as a batch of two, have the scalar
    rows' bits. A cut that breaks a tie by anything but the token id, leaves -0.0 apart from +0.0, reads the mass
    before a token as the mass through it minus the token, or renormalises over the whole row, keeps another set, and
    a temperature 0 that divided the logits, gave a tie to another id or cut its point mass gives another row."""
    row = torch.tensor(logits, dtype=torch.float32)
    params = SamplingParams(temperature=temperature, top_p=top_p)
    expected = processed_row(row, params)
    alone, _ = processed_rows(row, params)
    batch, _ = processed_rows(torch.stack((row, row.flip(0))), params)
    assert (alone.tolist(), batch[0].tolist(), batch[1].tolist()) == (
        expected.tolist(),
        expected.tolist(),
        processed_row(row.flip(0), params).tolist(),
    )


@st.composite
def long_logit_rows(draw):
    """Three rows longer than the scalar sampler's first selection, on two or five logit levels, so ties straddle every
    selection's edge, or distinct normal logits flat enough that the cut needs the whole row."""
    vocab = draw(st.sampled_from([NUCLEUS_CANDIDATES + 1, 4 * NUCLEUS_CANDIDATES]))
    spread = draw(st.sampled_from([0.25, 2.0, 8.0]))
    generator = torch.Generator().manual_seed(draw(st.integers(0, 2**32 - 1)))
    levels = draw(st.sampled_from([2, 5, None]))
    if levels is None:
        return torch.randn(3, vocab, generator=generator) * spread
    return torch.randint(0, levels, (3, vocab), generator=generator).float() * spread


@pytest.mark.model
@pytest.mark.assertion("SAMPLER-13")
@given(logits=long_logit_rows(), top_p=st.floats(0.01, 1.0))
def test_the_processed_rows_of_long_rows_are_the_scalar_rows_bit_for_bit(logits, top_p):
    """On rows longer than the scalar sampler's first selection, tied or flat, the tensor rows of a batch of three have
    each row's scalar bits, and the non-finite count is 0; a cut whose kept count is one off at a tie, or a batch whose
    rows share a normaliser, differs."""
    params = SamplingParams(temperature=1.0, top_p=top_p)
    rows, nonfinite = processed_rows(logits, params)
    assert (torch.equal(rows, torch.stack([processed_row(row, params) for row in logits])), int(nonfinite)) == (
        True,
        0,
    )


@pytest.mark.unit
@pytest.mark.assertion("SAMPLER-13")
@pytest.mark.parametrize(
    ("rule", "logits", "temperature", "top_p"),
    [
        pytest.param(DraftingRule.POINT_MASS, [2.0, 1.0, 0.0, -1.0], 1.0, 1.0, id="argmax-draft"),
        pytest.param(DraftingRule.POINT_MASS, [0.0, 3.0, 3.0, -1.0], 1.0, 1.0, id="tied-argmax-takes-the-lowest-id"),
        pytest.param(DraftingRule.SAMPLED, [0.0, 0.5, 0.0, 1.0], 1.0, 1.0, id="sampled-draft"),
        pytest.param(DraftingRule.SAMPLED, [2.0, 2.0, 0.0, 0.0], 1.0, 0.5, id="truncated-draft"),
        pytest.param(DraftingRule.SAMPLED, [0.0, 3.0, 3.0, -1.0], 0.0, 0.5, id="greedy-sampled-draft"),
    ],
)
def test_the_proposal_rows_are_the_scalar_laws_bit_for_bit(rule, logits, temperature, top_p):
    """A point-mass law sits at the argmax, the lowest id on a tie, and a sampled law is the processed row, at
    temperature 0 the point mass, with the scalar law's bits; passing the softmax as q for an argmax draft is the known
    error of point-mass drafting."""
    params = SamplingParams(temperature=temperature, top_p=top_p)
    row = torch.tensor(logits, dtype=torch.float32)
    law, _ = proposal_rows(row, rule, params)
    assert law.tolist() == proposal_law(row, rule, params).tolist()


@pytest.mark.unit
@pytest.mark.assertion("SAMPLER-13")
@pytest.mark.parametrize(
    "row",
    [
        pytest.param([0.7, 0.3, 0, 0], id="two-tokens"),
        pytest.param([0.5, 0.5, 0, 0], id="two-equal-tokens"),
        pytest.param([0.4, 0.3, 0.2, 0.1], id="four-tokens-falling"),
        pytest.param([0.3, 0, 0.4, 0.3], id="a-zero-weight-token-between"),
    ],
)
def test_picks_are_the_declared_integer_inverse_cdf_on_every_16_bit_draw(row):
    """A token drawn from a row is the declared integer inverse CDF of its weights on every 16-bit draw and on both
    sides of every running sum; a float running sum, another scaling or a scaled draw off by one drifts from it."""
    draws = SIXTEEN_BIT_DRAWS + pick_boundaries(row)
    rows = tensor(row).expand(len(draws), len(row))
    assert picks(rows, torch.tensor(draws)).tolist() == declared_picks(row, draws)


@pytest.mark.unit
@pytest.mark.assertion("SAMPLER-13")
@pytest.mark.parametrize("drafts", list(itertools.product([0, 1], range(4))), ids=lambda d: f"drafts-{d[0]}-{d[1]}")
def test_the_tensor_round_is_algorithm_2_on_an_8_point_draw_grid(drafts):
    """For each draft pair, at every point of an 8-point grid per draw, the tensor round gives Algorithm 2's count and
    tokens, and no outside-law flag where the scalar round reaches no draft outside its law. A round that counts the
    kept drafts past the first rejection, takes the residual of another row or the bonus from the anchor's row, or
    pads the tokens with a draft, differs."""
    grid = list(itertools.product(EIGHT_POINTS, EIGHT_POINTS, EIGHT_POINTS))
    expected = []
    for first, second, last in grid:
        accepted, tokens = algorithm_2(ROUND_TARGETS, ROUND_PROPOSALS, drafts, (first, second), last)
        outside = [int(j <= accepted and ROUND_PROPOSALS[j][d] == 0) for j, d in enumerate(drafts)]
        expected.append((accepted, outside, tokens))
    got = [
        device_round(ROUND_TARGETS, ROUND_PROPOSALS, list(drafts), [first, second], last)
        for first, second, last in grid
    ]
    assert got == expected


@pytest.mark.unit
@pytest.mark.assertion("SAMPLER-13")
def test_a_rejected_drafts_residual_is_drawn_at_its_own_offset():
    """Two drafts of token 0 against SAMPLER-6's rows, the first kept at u = 0 (p / q = 6) and the second rejected at
    u = 1 - 2^-53 (p / q = 0.4), take the second's residual, normalised to (0, 0, 0.25, 0.75), with its own offset's
    draw, 2^53 - 1, which picks token 3. The first offset's draw, 0, picks token 2, so a round that read another
    offset's residual draw commits (0, 2)."""
    laws = torch.cat((tensor(ROUND_PROPOSALS), torch.zeros(1, 4, dtype=torch.float64)))
    acceptance = torch.tensor([0.0, 1.0 - 2.0**-53], dtype=torch.float64)
    finals = torch.tensor([0, SCALE - 1, 0], dtype=torch.int64)
    zero = torch.zeros((), dtype=torch.int64)
    accepted, _nonfinite, *rest = verify_round(
        tensor(ROUND_TARGETS), zero, laws, torch.tensor([0, 0]), acceptance, finals
    ).tolist()
    assert (accepted, tuple(rest[2:][: accepted + 1])) == (1, (0, 3))


@pytest.mark.unit
@pytest.mark.assertion("SAMPLER-13")
def test_a_point_mass_draft_is_kept_with_the_targets_probability():
    """A point-mass draft x, q(x) = 1, is kept exactly when u < p(x), at both sides of p(x) = 0.6 and on every 256th
    cell of the 16-bit grid; a round that compared u with a softmax's q(x) would keep it at another rate."""
    target, law = [0.6, 0.3, 0.1, 0.0], [1.0, 0.0, 0.0, 0.0]
    smallest = math.ceil(0.6 * SCALE)
    # why: a round costs about 0.1 ms of tensor calls, so 1,024 cells take the test past a unit test's 0.1 s; the pair
    # at p(x) pins any threshold to one 53-bit step, and the grid is there for a keep rule that isn't a threshold in u,
    # such as one that reads the wrong bits of the draw, which 256 cells catch
    draws = [(g << 37) + (1 << 36) for g in range(0, 1 << 16, 256)] + [smallest - 1, smallest]
    got = [device_round([target, target], [law], [0], [k], 0)[0] for k in draws]
    assert got == [int(k * 2**-53 < 0.6) for k in draws]


@pytest.mark.unit
@pytest.mark.assertion("SAMPLER-13")
@pytest.mark.parametrize(
    ("laws", "firsts", "flags"),
    [
        pytest.param([[0, 1, 0, 0], [0.25] * 4], [0, 0], [1, 0], id="the-first-draft-outside-is-reached"),
        pytest.param([[1, 0, 0, 0], [0, 1, 0, 0]], [0, 0], [0, 1], id="outside-after-a-kept-draft-is-reached"),
        pytest.param([[0.5, 0.5, 0, 0], [0, 1, 0, 0]], [SCALE - 1, 0], [0, 0], id="outside-after-a-rejection-is-not"),
    ],
)
def test_a_draft_outside_its_law_is_flagged_where_the_scalar_round_raises(laws, firsts, flags):
    """Draft 0 then draft 0 against the laws: a draft with q(x) = 0 is flagged when every draft before it was kept,
    which is where `speculative_round` raises `DraftOutsideProposalError`; after a rejection the scalar round stops,
    so a later draft outside its law raises nothing and is not flagged."""
    targets = [[0.4, 0.3, 0.2, 0.1], [0.4, 0.3, 0.2, 0.1], [0.25] * 4]
    assert device_round(targets, laws, [0, 0], firsts, 0)[1] == flags


@pytest.mark.unit
@pytest.mark.assertion("SAMPLER-13")
@pytest.mark.parametrize("temperature", [1.0, 0.0], ids=["temperature-1", "temperature-0"])
@pytest.mark.parametrize("top_p", [1.0, 0.9], ids=["whole-row", "top-p-cut"])
@pytest.mark.parametrize(
    ("logits", "refused"),
    [
        pytest.param([0.0, math.nan, 1.0, 0.0], True, id="nan"),
        pytest.param([0.0, math.inf, 1.0, 0.0], True, id="plus-infinity"),
        pytest.param([-math.inf] * 4, True, id="every-logit-masked"),
        pytest.param([0.0, -math.inf, 1.0, 0.0], False, id="one-logit-masked"),
    ],
)
def test_the_non_finite_count_is_nonzero_exactly_where_the_scalar_row_raises(logits, refused, top_p, temperature):
    """A NaN or +inf logit, or every logit at -inf, gives a nonzero count of non-finite values, where `processed_row`
    raises `NonFiniteLogitsError`, at temperature 1 and at temperature 0; one masked logit gives 0. A count that saw
    nothing would let a NaN row keep every draft."""
    params = SamplingParams(temperature=temperature, top_p=top_p)
    _rows, nonfinite = processed_rows(torch.tensor(logits, dtype=torch.float32), params)
    assert (int(nonfinite) > 0) == refused


@pytest.mark.unit
@pytest.mark.assertion("TAIL-4")
@pytest.mark.parametrize("top_p", [None, 0.9], ids=["whole-row", "top-p-cut"])
@pytest.mark.parametrize(
    "logits",
    [
        pytest.param([math.nan] * 4, id="every-logit-nan"),
        pytest.param([0.0, math.inf, 1.0, 0.0], id="plus-infinity"),
        pytest.param([-math.inf] * 4, id="every-logit-masked"),
    ],
)
def test_a_refused_proposal_drafts_a_token_inside_the_vocabulary(logits, top_p):
    """A sampled proposal from logits that give no distribution is refused by its count and still drafts a token
    inside the vocabulary, since the drafter embeds each draft in its next slot before the count is read. The token
    picked from such a law is the vocabulary's size, an index no embedding table holds."""
    draw = torch.tensor(1 << 52)
    _law, nonfinite, draft = proposal(torch.tensor(logits), draw, DraftingRule.SAMPLED, 1.0, top_p)
    assert (int(nonfinite) > 0, 0 <= int(draft) < len(logits)) == (True, True)


class FixedRows:
    """A drafter that hands each slot's `propose` its own fixed row and keeps no state."""

    def __init__(self, rows: torch.Tensor) -> None:
        self._rows = rows

    @property
    def window(self) -> None:
        return None

    def new_state(self) -> object:
        return self

    def release_state(self, state) -> None:
        del state

    def commit(self, state, start_position, taps, token_ids) -> None:
        del state, start_position, taps, token_ids

    def advance(self, state, start_position, count) -> None:
        del state, start_position, count

    def draft(self, state, anchor_position, anchor_token, count, propose) -> torch.Tensor:
        del state, anchor_position, anchor_token
        return torch.stack([propose(slot, self._rows[slot]) for slot in range(count)])


@pytest.mark.unit
@pytest.mark.assertion("TAIL-2")
@pytest.mark.parametrize(
    ("anchor", "changed", "fresh"),
    [
        pytest.param(5, True, False, id="a-changed-draft"),
        pytest.param(6, False, False, id="another-anchor"),
        pytest.param(5, False, True, id="drafts-with-none-pending"),
    ],
)
def test_the_verifier_refuses_drafts_it_did_not_draft(anchor, changed, fresh):
    """After a block of three drafts at anchor 5, a round with one draft changed, the same drafts at anchor 6, or
    drafts brought to a verifier that drafted none, is refused by name; verifying them against the laws held for
    another block would keep drafts at rates no law sets."""
    policy = SessionPolicy(
        seed=7,
        namespace=1,
        params=SamplingParams(temperature=1.0, top_p=1.0),
        drafting_rule=DraftingRule.SAMPLED,
        draft_length=3,
        prompt_length=5,
        max_new_tokens=64,
        stop_token_ids=(),
    )
    drafter = FixedRows(torch.randn(3, 64, generator=torch.Generator().manual_seed(5)))
    verifier = Verifier()
    drafts = verifier.draft(policy, drafter, drafter.new_state(), 5, 1)
    sent = ((drafts[0] + 1) % 64, *drafts[1:]) if changed else drafts
    with pytest.raises(UnknownDraftsError, match=rf"at anchor {anchor} are not the block the last draft made"):
        (Verifier() if fresh else verifier).verify(policy, anchor, torch.zeros(4, 64), sent)
