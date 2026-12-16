"""Speculative decoding against plain decoding above temperature 0, by the law of the token at each position (DIST-2).

Speculative decoding is exact. A session drafted at K = 3 commits each token with the law plain decoding (K = 0) gives
it, however many drafts a round keeps (Leviathan et al. 2023; Chen et al. 2023, Algorithm 2). The test serves one
one-token prompt on the one-process ring of the tiny V4 at eight tokens, `deepseek-v4-tiny-vocab-8`, to a run of
sessions drafted at K = 3 and to a run decoded plain, five tokens a session, and compares the two runs position by
position. The tiny V4 at eight tokens keeps every token's count large at a few hundred sessions, where the toy's 512
tokens would leave most counts near zero. Each session has its own seed, and the plain run's seeds are not the drafted
run's, since two sessions with one seed draw the same first token and so are not independent samples. The first token
is the prefill's bonus in both runs, drawn the same way, so positions 2 to 5 are compared. They hold the verdicts of
the first round's three drafts and its bonus, or the verdicts of later rounds after a rejection.

How the test decides. At each compared position it counts how often each of the eight tokens appears in either run and
sums (a - b)^2 / (a + b) over the tokens, with a and b a token's counts in the two runs. This sum is Pearson's
two-sample chi-square statistic. When both runs follow one law, the counts differ only by chance, and as the runs grow
the statistic's distribution approaches the chi-square distribution with 7 degrees of freedom, the distribution of the
sum of the squares of 7 independent standard normal variables (mean 0, variance 1). Each token's term behaves like
one such square, and the degrees of freedom are eight tokens less one, since each run's counts sum to its sessions.
That distribution's mean is 7. This limit is the statistic's asymptotic distribution, and runs of a finite size follow
it only approximately. The threshold, 43.6, is the value a chi-square variable with 7 degrees of freedom exceeds with
probability 1e-6 / 4, computed below from that distribution's tail. That probability is the test's nominal
significance level at one position. It is the chance of a false alarm there, a correct engine failing, if the
statistic followed the limit exactly, and over the four positions the four levels add up to 1e-6. The seeds are fixed,
so a run gives the same statistics every time, and the test cannot flake. Another platform's torch computes slightly
different rows and so draws another sample of the same law, which a correct engine passes with the same probability.

Why the limit is close enough here. The approximation is good when no token's expected count in a run, the sessions
a run times the token's probability, is small; the usual rule (Cochran 1954) asks for at least 1 for every token and
at least 5 for four tokens in five. With only eight tokens, and so 7 degrees of freedom, a run's sessions spread over
few tokens, and most counts are large. At 1.0 every token is expected 8 to 19 times in a run of 100, which meets the
rule. At 0.25 the least likely token at a position is expected about 3.3 to 4.2 times in a run of 150, and at the
second, fourth and fifth positions two of the eight fall below 5; the nightly runs expect ten times as many and meet
the rule everywhere.
A small count also does little harm in this two-sample form. A token's term is at most a + b, the number of times the
two runs drew that token, so a rare token adds little, and a token neither run drew adds nothing and lowers the
degrees of freedom, which makes the threshold stricter than it needs to be. The chance of a false alarm can also be
computed exactly for the counts a run gives. When both runs follow one law, each way to split the 2n tokens drawn at
a position, n sessions a run, into the two runs is equally likely, and the chance is the share of splits whose
statistic reaches 43.6. On Linux x86_64 (torch 2.14.1+cu130 on the CPU) that share was 4.0e-8 to 6.5e-8 per position
at the pull-request sizes, under a third of the nominal 2.5e-7, so the nominal level overstates the false alarms
here.

Power is the chance that a defect fails the test. A defect that moves a position's law from p to p' raises the
statistic's mean from 7 to about 7 + n x S, with n sessions a run and S the sum over the tokens of
(p' - p)^2 / (p' + p), which for a small change is half the chi-square divergence, the sum of (p' - p)^2 / p. The
mutation check plants two defects: acceptance with min(1, q / p) in place of min(1, p / q), and a residual built from
max(q - p, 0), with the target's row and the draft's law exchanged. At the card's temperature 1.0 the tiny model's rows
are nearly flat (the first token's law has entropy 2.04 nats of the 2.08 that eight tokens allow), and each defect
moves the second token's law so little that S is about 0.07. At 100 sessions the mean rises to about 14, far below the
threshold, and at the nightly run's 1,000 to about 75, where the two defects measured 71 to 97 at the second and third
positions. At 0.25 the rows are peaked and S is about 0.88, so at 150 sessions the second token's mean is about 139;
the two defects measured 58 to 145 at positions 2 to 4. The pull-request run's power therefore comes from the setting
at 0.25, and the setting at 1.0 checks the card's temperature, with power against these defects at the nightly size. A
residual built from the next draft's law moves the second token's law by S below 0.05 at either temperature, too little
for these sizes (it measured 3 to 11 at 0.25); SAMPLER-6, which checks the production round against Algorithm 2 on a
grid of draws, fails on it. The drafted run's records must show rounds that keep 0, 1, 2 and 3 drafts and deliver the
token after them, the residual or the bonus, so every verdict path feeds the counts. A round the token limit cut does
not count, since its residual or bonus never reached them. Nothing of ours is faked.
"""

import asyncio
import math
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import pytest

from pluralis.contracts.plan import Operation
from pluralis.contracts.round_record import RoundRecord
from pluralis.engine.coordinator.endpoint import FinishReason, Request
from pluralis.engine.plugins.deepseek_v4.config import TINY_VOCAB_8
from pluralis.testing.manifests import DEEPSEEK_V4_TINY_VOCAB_8, profile
from pluralis.testing.ring import Outcome, one_process_ring, outcome

# why: one prompt token keeps each session's prefill to one position, about a fifth of a plain session's cost. After
# token 0 the two planted defects move the law at 0.25 far past the threshold (58 to 145 at positions 2 to 4 at 150
# sessions). After token 6, of the seven besides the drafter's noise token 7 the one whose drafted rounds at 0.25 keep
# 1, 2 and 3 drafts most often (40, 20 and 26 rows in 100 sessions, against token 0's 58, 4 and 2), they reached 55
# and 64, at two positions and at one
PROMPT: Final = (0,)
NEW_TOKENS: Final = 5
# why: the first token is drawn the same way in both runs, so positions 2 to 5, as offsets into a session's tokens
COMPARED: Final = range(1, NEW_TOKENS)
# why: the significance level over the four positions, nominal because the threshold comes from the statistic's
# chi-square limit; the exact rate at this test's counts is lower (the module docstring)
NOMINAL_FALSE_ALARM: Final = 1e-6
DEGREES_OF_FREEDOM: Final = TINY_VOCAB_8.vocab_size - 1
# why: the plain run's seeds start past any drafted run's, at any size this test runs
PLAIN_SEEDS: Final = 1_000_000
# why: the nightly job serves ten times the pull-request sessions, as it does for DIST-1
NIGHTLY_SCALE: Final = 10


@dataclass(frozen=True)
class Setting:
    """One DIST-2 setting is the requests' temperature, the sessions a run at the pull-request size, and the fewest
    decode rows that keep each number of drafts, 0 to 3, and deliver the token after them, that the drafted run must
    show."""

    temperature: float
    sessions: int
    fewest_kept: Counter[int]


# why: at 0.25 and 150 sessions a run the two planted defects measured 58 to 145 at positions 2 to 4 against the
# threshold of 43.6, and a correct engine's drafted rows that the token limit did not cut kept 0, 1, 2 and 3 drafts
# 271, 88, 15 and 5 times; at the card's 1.0 the defects measured below 17 at 100 sessions, and the uncut rows kept 0,
# 1, 2 and 3 drafts 29, 29, 5 and 52 times. A setting asks for under half of each count it measured, and at least 2,
# so a run that skips a verdict path fails
SETTINGS = [
    pytest.param(Setting(0.25, 150, Counter({0: 100, 1: 40, 2: 7, 3: 2})), id="temperature-0-25"),
    pytest.param(Setting(1.0, 100, Counter({0: 10, 1: 10, 2: 2, 3: 25})), id="the-cards-temperature"),
]


@pytest.fixture(scope="module")
def scale(nightly: bool) -> int:
    """How many times the pull-request sessions this run serves. It is ten in the nightly run and one otherwise."""
    return NIGHTLY_SCALE if nightly else 1


def chi_square_survival(x: float, df: int) -> float:
    """P(X > x) for X with a chi-square distribution of `df` degrees of freedom, exactly, from the closed forms at 1
    and 2 degrees, erfc(sqrt(x / 2)) and e^(-x / 2), and the step Q(x; k + 2) = Q(x; k) + (x / 2)^(k / 2) e^(-x / 2) /
    Gamma(k / 2 + 1)."""
    if x <= 0:
        return 1.0
    tail, degrees = (math.erfc(math.sqrt(x / 2)), 1) if df % 2 else (math.exp(-x / 2), 2)
    while degrees < df:
        tail += math.exp((degrees / 2) * math.log(x / 2) - x / 2 - math.lgamma(degrees / 2 + 1))
        degrees += 2
    return tail


def chi_square_threshold(alpha: float, df: int) -> float:
    """The x at which a chi-square variable of `df` degrees of freedom exceeds x with probability `alpha`, by
    bisection on the tail, which falls as x grows."""
    low, high = 0.0, float(df)
    while chi_square_survival(high, df) > alpha:
        high *= 2
    for _ in range(100):
        middle = (low + high) / 2
        low, high = (middle, high) if chi_square_survival(middle, df) > alpha else (low, middle)
    return high


def two_sample_statistic(first: Sequence[int], second: Sequence[int]) -> float:
    """Pearson's two-sample chi-square statistic of two equal-sized samples of tokens, the sum over the tokens either
    holds of (a - b)^2 / (a + b), with a and b the token's counts in each."""
    a, b = Counter(first), Counter(second)
    return sum((a[token] - b[token]) ** 2 / (a[token] + b[token]) for token in a.keys() | b.keys())


def kept_counts(records: Sequence[RoundRecord]) -> Counter[int]:
    """How many decode rows of the records kept each number of drafts and delivered the token after them, the
    residual after a rejection or the bonus after a fully kept round. A row the token limit cut delivered fewer tokens
    than its verdict committed (`committed_count` below `accepted_count + 1`), so its residual or bonus never reached
    the counts, and the row is left out."""
    return Counter(
        row.accepted_count
        for record in records
        if record.operation is Operation.DECODE
        for row in record.rows
        if row.committed_count == row.accepted_count + 1
    )


def serve(
    draft_length: int, seeds: range, temperature: float, record_dir: Path
) -> tuple[list[Outcome], list[RoundRecord]]:
    """Serve one session per seed, one after another, on a one-process ring of the tiny V4 at eight tokens at K =
    `draft_length`; the streams and the round records."""

    async def scenario() -> tuple[list[Outcome], list[RoundRecord]]:
        ring = one_process_ring(profile(draft_length=draft_length), record_dir, model=DEEPSEEK_V4_TINY_VOCAB_8)
        async with ring:
            served = [
                await outcome(
                    ring.endpoint.submit(
                        Request(prompt=PROMPT, max_new_tokens=NEW_TOKENS, seed=seed, temperature=temperature)
                    )
                )
                for seed in seeds
            ]
        return served, ring.round_records()

    return asyncio.run(scenario())


@pytest.mark.slow
@pytest.mark.assertion("DIST-2")
@pytest.mark.parametrize("setting", SETTINGS)
def test_drafted_sessions_commit_each_position_with_plain_decodings_law(tmp_path, scale, setting):
    """Sessions drafted at K = 3 and sessions decoded plain, 150 a run at 0.25 and 100 at 1.0, ten times as many in
    the nightly run, give position-by-position token counts whose two-sample chi-square statistic stays below the
    threshold at positions 2 to 5, every session delivers its five tokens, and at least as many of the drafted run's
    rounds keep 0, 1, 2 and 3 drafts and deliver the token after them as the setting asks. A drafted run whose verdicts
    accept a draft by another rule than min(1, p / q), draw its residual from another law than max(p - q, 0), or draw
    its bonus from another row moves a position's law off plain decoding's and fails."""
    sessions = setting.sessions * scale
    drafted, records = serve(3, range(sessions), setting.temperature, tmp_path / "drafted")
    plain, _ = serve(0, range(PLAIN_SEEDS, PLAIN_SEEDS + sessions), setting.temperature, tmp_path / "plain")
    threshold = chi_square_threshold(NOMINAL_FALSE_ALARM / len(COMPARED), DEGREES_OF_FREEDOM)
    statistics = {
        offset + 1: two_sample_statistic(
            [served.tokens[offset] for served in drafted], [served.tokens[offset] for served in plain]
        )
        for offset in COMPARED
    }
    assert {served.reason for served in (*drafted, *plain)} == {FinishReason.MAX_TOKENS}
    assert {len(served.tokens) for served in (*drafted, *plain)} == {NEW_TOKENS}
    assert {position: statistic for position, statistic in statistics.items() if statistic >= threshold} == {}
    assert kept_counts(records) >= setting.fewest_kept
