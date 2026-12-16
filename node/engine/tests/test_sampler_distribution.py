"""The production round with addressed draws serves the target's law. Over 10,000 independent generations, the first
committed token, and the second given the first, stay inside Hoeffding's band around the target's rows."""

import math
from collections import Counter

import pytest
import torch

from pluralis.engine.sampling import kernel
from pluralis.engine.sampling.address import ADDRESS_VERSION, DrawAddress, Role, draw, top53
from pluralis.engine.sampling.speculative import speculative_round

DRAFT_LENGTH = 2
# why: 10,000 keeps the test inside the 2 s model budget under coverage on a 2-CPU runner, where 20,000 took 2.04 s;
# the first token's band is then 0.029, so a shift of 0.045 in one cell fails with a chance above 99.9%
GENERATIONS = 10_000
ALPHA = 1e-6
SEED = 0x5A3D0C7E19F24B81
# why: the position of the newest committed token when each generation starts; any value works, a fixed one replays
ANCHOR = 15
FIRST_TARGET = (0.4, 0.3, 0.2, 0.1)
FIRST_PROPOSAL = (0.1, 0.2, 0.3, 0.4)
# why: hand-derived from the rows below. After token t, the target's row is its first row rolled right by 1 + t
EXPECTED = {
    "first": FIRST_TARGET,
    "second after 0": (0.1, 0.4, 0.3, 0.2),
    "second after 1": (0.2, 0.1, 0.4, 0.3),
}
CELLS = sum(len(law) for law in EXPECTED.values())


def rolled(first_row):
    """One row per newest token. Before any token it is the first row, and after token t it is the first row rolled
    right by 1 + t, so both the target and the proposal depend on the prefix."""
    row = torch.tensor(first_row, dtype=torch.float64)
    return {None: row} | {token: torch.roll(row, 1 + token) for token in range(len(first_row))}


TARGET_ROWS, PROPOSAL_ROWS = rolled(FIRST_TARGET), rolled(FIRST_PROPOSAL)


def row_after(rows, prefix):
    return rows[prefix[-1] if prefix else None]


def address(namespace, anchor, offset, role):
    """Offset j of a round anchored at n draws at position n + j on branch n, as the tail binds it."""
    return DrawAddress(
        version=ADDRESS_VERSION,
        seed=SEED,
        namespace=namespace,
        position=anchor + offset,
        branch=anchor,
        role=role,
        index=0,
    )


def one_round(namespace, anchor, history):
    """Draft a block from the proposal at its proposal addresses, then verify it with the production round."""
    drafts = []
    for offset in range(1, DRAFT_LENGTH + 1):
        law = row_after(PROPOSAL_ROWS, (*history, *drafts))
        k = top53(draw(address(namespace, anchor, offset, Role.PROPOSAL)))
        drafts.append(kernel.pick(kernel.weights(law), k))
    prefixes = [(*history, *drafts[:j]) for j in range(DRAFT_LENGTH + 1)]
    targets = [row_after(TARGET_ROWS, prefix) for prefix in prefixes]
    proposals = [row_after(PROPOSAL_ROWS, prefix) for prefix in prefixes[:-1]]
    verdict = speculative_round(
        targets, proposals, drafts, lambda offset, role: top53(draw(address(namespace, anchor, offset, role)))
    )
    return verdict.tokens


def first_two_tokens(namespace):
    """The first two committed tokens of one generation. A second round runs when the first commits one token."""
    tokens = one_round(namespace, ANCHOR, ())
    if len(tokens) == 1:
        tokens += one_round(namespace, ANCHOR + 1, tokens)
    return tokens[0], tokens[1]


def hoeffding_band(samples):
    """The half-width of one cell's two-sided Hoeffding band, with the false-alarm rate shared by every cell, so the
    chance that any cell of a correct sampler leaves its band is at most ALPHA."""
    return math.sqrt(math.log(2 * CELLS / ALPHA) / (2 * samples))


def cells_outside_their_band(pairs):
    """Every cell whose observed frequency is at least its band away from the target's probability."""
    laws = {
        "first": Counter(first for first, _ in pairs),
        "second after 0": Counter(second for first, second in pairs if first == 0),
        "second after 1": Counter(second for first, second in pairs if first == 1),
    }
    outside = {}
    for name, counts in laws.items():
        samples = sum(counts.values())
        for token, chance in enumerate(EXPECTED[name]):
            observed = counts[token] / samples
            if abs(observed - chance) >= hoeffding_band(samples):
                outside[(name, token)] = (round(observed, 4), chance, round(hoeffding_band(samples), 4))
    return outside


@pytest.mark.model
@pytest.mark.assertion("SAMPLER-7")
def test_addressed_rounds_serve_the_target_law():
    """Over 10,000 namespaces, the first committed token follows (0.4, 0.3, 0.2, 0.1) under the proposal
    (0.1, 0.2, 0.3, 0.4), and the second follows the target's row after each of the two most frequent first tokens,
    each cell inside a Hoeffding band of 0.029 for the first token at a family-wise false-alarm rate of 1e-6. Reusing
    the acceptance draw for the residual moves the first token's chance of token 1 from 0.300 to 0.375."""
    pairs = [first_two_tokens(namespace) for namespace in range(1, GENERATIONS + 1)]
    assert cells_outside_their_band(pairs) == {}
