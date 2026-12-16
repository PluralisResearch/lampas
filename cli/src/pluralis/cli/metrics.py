"""The benchmark's statistics, each defined once.

The precedent is the previous harness's `v4ring/stats.py`, whose definitions this keeps.

Rate. Tokens per second per sequence is the interval estimator: the committed tokens a request's client received after
its first delivery, over the seconds from the first delivery to the last, `v = (C - b_first) / (t_last - t_first)`,
where a delivery is one round's tokens arriving together and `b_first` is the first one's count. A request answered in
one delivery has no interval and no rate; it is counted apart, never as zero or as infinity.

Effective rate. A request's effective rate is `v_eff = L / (F + (L - b_first) / v)`, its committed tokens L over its
turn's seconds: F is its first content event's time from submission (`ttft_s`), and here b_first and v count from the
delivery that carries that content, not from the first delivery as the rate's do, so (L - b_first) / v is the seconds
from it to the last delivery and the sum is the turn's seconds from submission to its last delivery; a record's
`first_delivery_tokens` and `rate_tok_s` keep the rate's. A delivery before the first content, ids that render no text,
is part of the first burst, so its wait counts once, and a slow first token costs the rate what it costs the user. A
one-delivery answer takes L / F. A class reports its median and its slow tail, the 10th, 5th and 1st percentiles by
`quantile`; the share of a class at or above one reaches 90%, 95% or 99% only in a class large enough to resolve it
(about 10, 20 and 100 requests), so a small class's p1 is close to its slowest rate.

Bound. A class's median passes a floor when its one-sided 95% lower confidence bound is at or above it. The bound is
the k-th smallest of the n rates, with k the largest integer for which P(Binomial(n, 0.5) <= k - 1) <= 0.05, so k = 19
at n = 50, 42 at n = 100 and 88 at n = 200; below n = 5 no k qualifies and there is no bound. By the median's symmetry
the one-sided 95% upper bound is the (n + 1 - k)-th smallest, and the two bound the median's interval.

Floor. A gate class's median rate is read against its model's floor (RATE_FLOORS_TOK_S): it passes when the lower bound
is at or above the floor, fails when the upper bound is below it, and is inconclusive when the interval holds the floor
or n admits no bound, since missing evidence never reads as pass. A model without a floor has no verdict.

Stall. A gap is the seconds between two consecutive deliveries of one sequence, and a stall is a gap over STALL_ROUNDS
times R0, the ring's unloaded round, which the median decode round of a ring serving one session at a time measures.
A set of gaps reports its stalls, their share of the decode seconds (the stalls' seconds over all the gaps') and its
99th-percentile gap.

Acceptance. A drafted round offered `draft_count` drafts, kept `accepted_count` and committed `committed_count`. At K
drafts a round, E[C], the expected committed tokens per round, is `1 + sum_j P(the first j drafts kept)` for j = 1 to
K, estimated over the rounds that offered all K drafts and did not end their request, the rounds the previous
harness's `stats.survival` takes (`offered == k and not stop`, its `stop` set on the round that ended a request, each
request's last; on the 2026-10-01 Flash run's records the two selections hold the same 261 rounds). A round that ended
its request is left out whether or not the stop token or the token limit cut it short, so the estimate is like for like
with the run it repeats. Accepted drafts per round is the mean of `accepted_count` over the drafted rounds, the share
accepted is the kept drafts over the offered drafts, and first-draft acceptance is the share of drafted rounds that
kept their first draft.

Quantiles interpolate linearly between order statistics, numpy's and R's type 7 default.

Comparison. Two arms served the same prompts in paired blocks, each block both arms in turn, so each prompt rated by
both is a pair of rates. The statistic is the treatment's median over the control's, less one, never the median of the
paired differences: 18 pairs of (1, 1), 18 of (100, 1) and 14 of (101, 101) have a median difference of 0 while the
medians are 100 and 1 tok/s. Its bound is the 5th percentile of the statistic over RESAMPLES resamples of the pairs,
each block's pairs drawn with replacement within the block, so drift between blocks stays out of the spread. The
treatment is non-inferior when the bound lies above -NON_INFERIORITY_MARGIN, inferior when the 95th percentile lies
below it, and inconclusive otherwise, missing pairs included. The sizing rule is the 17 October pre-registration's, n =
ceil((1.96 x 1.25 x s / 0.05)^2), s the standard deviation of the pairs' relative differences.

Label. A run's rates are a validation only when the gate before it measured every hop of its ring within the seed's bar
of median connect round trip, which the gate records (`choice.Bar`: the hops' mean at most 15 ms and none over 25 ms by
default), that bar is the decided one or stricter in both figures (`Bar.raised`), its seed placed no smoke ring, which
the gate records too, no stage sits on a loopback address, the run's records give every stage's cluster (a vast host,
a /24 network or a cloud zone), the gate's or, for a gate written before gates recorded them, the seed entries it was
made from (`part_rings.clustered`), and no two stages share a cluster: an address, its public /24 network, or the
cluster recorded for it, joined transitively. Any other run, one without a gate record among them, is a working check,
whose rates are never reported as a measurement.

Time to first token. A request's time to first token is its first delivery's arrival less its submission, both on the
driver's clock, so the client's wait before the ring starts it is inside; each bucket of uncached prompt tokens
(TTFT_BUCKETS, a request in the smallest bucket that holds it, a warm-up in none) reports its p50, p95 and p99. Through
the endpoint a class reports the same of its requests' first content events (`ttft_s`), its TTFT.
"""

import math
import statistics
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from types import MappingProxyType
from typing import Final

import numpy as np

from pluralis.cli import models
from pluralis.cli.link_shape import PartGate
from pluralis.cli.placement import sites
from pluralis.cli.placement.records import Gate
from pluralis.cli.ring_cut import stage_roles
from pluralis.cli.workload import WARMUP_PREFIX

# why: the one-sided bound is at 95%
ALPHA: Final = 0.05
# why: an interval needs a first and a last delivery
MIN_DELIVERIES: Final = 2
# why: the loaded comparison excludes a degradation of more than 5% of the control's median
NON_INFERIORITY_MARGIN: Final = 0.05
# why: X2's resamples of prompts within blocks
RESAMPLES: Final = 10_000
# why: the resamples' seed, fixed so that two comparisons of the same runs give the same bound
BOOTSTRAP_SEED: Final = 20261104
# why: X2's pre-registered sizing, z at 95% one-sided and its inflation for the bootstrap's spread
SIZING_Z: Final = 1.96
SIZING_INFLATION: Final = 1.25
# units: uncached prompt tokens, the upper edge of each time-to-first-token bucket; the benchmarks' prompts fit in
# 8,192 positions, whatever context a model is served at
TTFT_BUCKETS: Final = (1024, 4096, 8192)
# why: a spread needs two pairs
MIN_SPREAD_PAIRS: Final = 2
# units: tokens per second per sequence. The floor on a gate class's median rate, by model id: 5 on V4 Pro and 15 on
# the sub-1T pool, V4 Flash among it
RATE_FLOORS_TOK_S: Final[Mapping[str, float]] = MappingProxyType(
    {models.NAMES["deepseek-v4-pro"]: 5.0, models.NAMES["deepseek-v4-flash"]: 15.0}
)
# why: a gap between deliveries over three unloaded rounds is logged as a stall
STALL_ROUNDS: Final = 3


@dataclass(frozen=True, slots=True, kw_only=True)
class Delivery:
    """One round's tokens as they reached the client: when, in seconds on the driver's monotonic clock, and how
    many."""

    at_s: float
    tokens: int


@dataclass(frozen=True, slots=True, kw_only=True)
class Round:
    """One decode round of a request: the drafts it offered, kept and the tokens it committed, and whether it ended its
    request, its last round."""

    drafted: int
    accepted: int
    committed: int
    terminal: bool


@dataclass(frozen=True, slots=True, kw_only=True)
class Acceptance:
    """A set of rounds' acceptance at K drafts a round: E[C] (None without a full round that did not end its
    request), the survival P(first j kept) for j = 1 to K, the accepted drafts per drafted round, the share of offered
    drafts kept and the share of drafted rounds that kept their first draft (each None without a drafted round), and
    the round counts."""

    expected_committed: float | None
    survival: tuple[float, ...]
    accepted_per_round: float | None
    share_accepted: float | None
    first_draft_acceptance: float | None
    rounds: int
    drafted_rounds: int


def interval_rate(deliveries: Sequence[Delivery]) -> float | None:
    """Tokens per second per sequence by the interval estimator, or None for a one-delivery answer or one whose
    deliveries share one instant."""
    if len(deliveries) < MIN_DELIVERIES:
        return None
    span_s = deliveries[-1].at_s - deliveries[0].at_s
    if span_s <= 0:
        return None
    return (sum(delivery.tokens for delivery in deliveries) - deliveries[0].tokens) / span_s


def effective_rate(deliveries: Sequence[Delivery], ttft_s: float | None, submitted_s: float) -> float | None:
    """The effective rate v_eff = L / (F + (L - b1) / v) in tokens per second: L the tokens `deliveries` hold, F the
    first content event's time `ttft_s` from the submission at `submitted_s` (the deliveries' clock), and b1 and v
    counted from the delivery that carries it, which makes F + (L - b1) / v the seconds from the submission to the
    last delivery, or to the first content when that comes later. So a first delivery that renders no text adds its
    wait once, and a one-delivery answer takes L / F. None without a first content or a delivery."""
    if ttft_s is None or not deliveries:
        return None
    return sum(delivery.tokens for delivery in deliveries) / max(ttft_s, deliveries[-1].at_s - submitted_s)


def _binomial_half_cdf(k: int, n: int) -> float:
    """P(Binomial(n, 0.5) <= k), exact."""
    if k < 0:
        return 0.0
    return sum(math.comb(n, i) for i in range(min(k, n) + 1)) / 2**n


def median_lower_bound_rank(n: int, alpha: float = ALPHA) -> int | None:
    """The 1-based rank k of the one-sided (1 - alpha) lower confidence bound of the median of n values, or None when
    no rank qualifies."""
    best: int | None = None
    for k in range(1, n + 1):
        if _binomial_half_cdf(k - 1, n) > alpha:
            break
        best = k
    return best


def median_lower_bound(values: Sequence[float], alpha: float = ALPHA) -> float | None:
    """The k-th smallest value, k from `median_lower_bound_rank`, or None when n admits no bound."""
    rank = median_lower_bound_rank(len(values), alpha)
    return None if rank is None else sorted(values)[rank - 1]


def median_upper_bound(values: Sequence[float], alpha: float = ALPHA) -> float | None:
    """The one-sided (1 - alpha) upper confidence bound of the median of n values, the (n + 1 - k)-th smallest with k
    from `median_lower_bound_rank`, or None when n admits no bound."""
    rank = median_lower_bound_rank(len(values), alpha)
    return None if rank is None else sorted(values)[len(values) - rank]


class FloorVerdict(StrEnum):
    """A class's median rate against its floor."""

    PASSED = "pass"
    FAILED = "fail"
    INCONCLUSIVE = "inconclusive"


def floor_verdict(lower: float | None, upper: float | None, floor: float) -> FloorVerdict:
    """The verdict of a median whose one-sided 95% bounds are `lower` and `upper`, None when the count admits none,
    against `floor` in the same unit."""
    if lower is None or upper is None:
        return FloorVerdict.INCONCLUSIVE
    if lower >= floor:
        return FloorVerdict.PASSED
    if upper < floor:
        return FloorVerdict.FAILED
    return FloorVerdict.INCONCLUSIVE


@dataclass(frozen=True, slots=True, kw_only=True)
class Stalls:
    """A set of gaps between deliveries: how many, the stalls among them, the stalls' share of the gaps' seconds and
    the 99th-percentile gap in seconds; the stalls and their share None without R0, the share and the gap None
    without a gap."""

    gaps: int
    stalls: int | None
    stall_share: float | None
    p99_gap_s: float | None


def stalls(gaps_s: Sequence[float], round_s: float | None) -> Stalls:
    """The stalls of `gaps_s`, each in seconds, at R0 = `round_s` seconds, None for a ring with no decode round."""
    decode_s = sum(gaps_s)
    stalled = None if round_s is None else [gap for gap in gaps_s if gap > STALL_ROUNDS * round_s]
    return Stalls(
        gaps=len(gaps_s),
        stalls=None if stalled is None else len(stalled),
        stall_share=sum(stalled) / decode_s if stalled is not None and decode_s > 0 else None,
        p99_gap_s=quantile(gaps_s, 0.99),
    )


def quantile(values: Sequence[float], q: float) -> float | None:
    """The q-quantile by linear interpolation between order statistics; None for no values."""
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    low = math.floor(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def acceptance(rounds: Sequence[Round], draft_length: int) -> Acceptance:
    """The acceptance of `rounds` at `draft_length` (K) drafts a round."""
    drafted = [r for r in rounds if r.drafted > 0]
    full = [r for r in drafted if r.drafted == draft_length and not r.terminal]
    survival = (
        tuple(sum(r.accepted >= j for r in full) / len(full) for j in range(1, draft_length + 1)) if full else ()
    )
    expected: float | None = 1.0 + sum(survival) if full or draft_length == 0 else None
    offered = sum(r.drafted for r in drafted)
    return Acceptance(
        expected_committed=expected,
        survival=survival,
        accepted_per_round=sum(r.accepted for r in drafted) / len(drafted) if drafted else None,
        share_accepted=sum(r.accepted for r in drafted) / offered if offered else None,
        first_draft_acceptance=sum(r.accepted >= 1 for r in drafted) / len(drafted) if drafted else None,
        rounds=len(rounds),
        drafted_rounds=len(drafted),
    )


class Verdict(StrEnum):
    """A comparison's outcome against the non-inferiority margin."""

    NON_INFERIOR = "non-inferior"
    INFERIOR = "inferior"
    INCONCLUSIVE = "inconclusive"


@dataclass(frozen=True, slots=True, kw_only=True)
class Paired:
    """Two arms compared on the prompts both rated: the pairs and blocks counted, each arm's median, the statistic
    (the treatment's median over the control's, less one), its 5th and 95th percentiles over the resamples, and the
    verdict; each figure None without a pair."""

    pairs: int
    blocks: int
    control_median: float | None
    treatment_median: float | None
    ratio: float | None
    lower_bound: float | None
    upper_bound: float | None
    verdict: Verdict


def paired_comparison(
    blocks: Sequence[Sequence[tuple[float, float]]], *, seed: int, resamples: int = RESAMPLES
) -> Paired:
    """The comparison of each block's (control, treatment) rate pairs, resampled within blocks from `seed`."""
    kept = [np.asarray(block, dtype=np.float64) for block in blocks if block]
    if not kept:
        return Paired(
            pairs=0,
            blocks=0,
            control_median=None,
            treatment_median=None,
            ratio=None,
            lower_bound=None,
            upper_bound=None,
            verdict=Verdict.INCONCLUSIVE,
        )
    generator = np.random.default_rng(seed)
    drawn = np.concatenate([block[generator.integers(0, len(block), (resamples, len(block)))] for block in kept], 1)
    statistic = np.median(drawn[..., 1], axis=1) / np.median(drawn[..., 0], axis=1) - 1.0
    low, high = (float(value) for value in np.quantile(statistic, [ALPHA, 1.0 - ALPHA]))
    pooled = np.concatenate(kept)
    control, treatment = float(np.median(pooled[:, 0])), float(np.median(pooled[:, 1]))
    verdict = (
        Verdict.NON_INFERIOR
        if low > -NON_INFERIORITY_MARGIN
        else Verdict.INFERIOR
        if high < -NON_INFERIORITY_MARGIN
        else Verdict.INCONCLUSIVE
    )
    return Paired(
        pairs=len(pooled),
        blocks=len(kept),
        control_median=control,
        treatment_median=treatment,
        ratio=treatment / control - 1.0,
        lower_bound=low,
        upper_bound=high,
        verdict=verdict,
    )


def required_pairs(pairs: Sequence[tuple[float, float]]) -> int | None:
    """The prompts a class needs from the pre-registration's rule, s the standard deviation of the relative paired
    differences of `pairs` (the first block's); None for fewer than two pairs."""
    if len(pairs) < MIN_SPREAD_PAIRS:
        return None
    spread = statistics.stdev(treatment / control - 1.0 for control, treatment in pairs)
    return math.ceil((SIZING_Z * SIZING_INFLATION * spread / NON_INFERIORITY_MARGIN) ** 2)


@dataclass(frozen=True, slots=True, kw_only=True)
class FirstTokens:
    """A set of times to first token, a bucket's or a class's: its requests, p50, p95 and p99 in seconds (None
    without a request)."""

    requests: int
    p50_s: float | None
    p95_s: float | None
    p99_s: float | None


def time_tail(seconds: Sequence[float]) -> FirstTokens:
    """Their count and their p50, p95 and p99 in seconds, by `quantile`; each None for an empty set."""
    return FirstTokens(
        requests=len(seconds),
        p50_s=quantile(seconds, 0.5),
        p95_s=quantile(seconds, 0.95),
        p99_s=quantile(seconds, 0.99),
    )


@dataclass(frozen=True, slots=True, kw_only=True)
class RateTail:
    """A set of rates: how many, and their median, p10, p5 and p1 by `quantile`, the slow tail, in tokens per second
    (None without a rate); a set too small to resolve a tail gives it near its slowest rate."""

    rated: int
    p50_tok_s: float | None
    p10_tok_s: float | None
    p5_tok_s: float | None
    p1_tok_s: float | None


def rate_tail(rates: Sequence[float]) -> RateTail:
    """Their count, their median, and their p10, p5 and p1 in tokens per second, by `quantile`; each None for an empty
    set."""
    return RateTail(
        rated=len(rates),
        p50_tok_s=quantile(rates, 0.5),
        p10_tok_s=quantile(rates, 0.1),
        p5_tok_s=quantile(rates, 0.05),
        p1_tok_s=quantile(rates, 0.01),
    )


def ttft_bucket(label: str, tokens: int) -> int | None:
    """The TTFT bucket a request of class `label` with `tokens` uncached prompt tokens is measured in, the smallest
    edge at or above its tokens; None past the last bucket or for a request warming its length (its class starting
    WARMUP_PREFIX), which no bucket holds."""
    if label.startswith(WARMUP_PREFIX):
        return None
    return next((edge for edge in TTFT_BUCKETS if tokens <= edge), None)


def first_tokens(times: Sequence[tuple[str, int, float | None]]) -> Mapping[int, FirstTokens]:
    """Each TTFT bucket's figures from (class, uncached prompt tokens, seconds) triples; a request with no first token,
    or in no bucket (`ttft_bucket`), is in none, so a bucket holds the measured requests alone."""
    found: dict[int, list[float]] = {bucket: [] for bucket in TTFT_BUCKETS}
    for label, tokens, seconds in times:
        if (bucket := ttft_bucket(label, tokens)) is not None and seconds is not None:
            found[bucket].append(seconds)
    return {bucket: time_tail(values) for bucket, values in found.items()}


# why: the placement rule a run's label judges its ring by (`_shared`), which a record judged again names
# (`judge_record.Rebuilt`)
CLUSTER_RULE: Final = "one stage a cluster: no two stages share a vast host, a /24 network or a cloud zone"


class Label(StrEnum):
    """What a run's rates may be reported as."""

    VALIDATION = "validation"
    WORKING_CHECK = "working check"


def run_label(gate: Gate | None, addresses: Sequence[str]) -> tuple[Label, tuple[str, ...]]:
    """The label of a run on a ring whose stages have `addresses` (each `host:port`, advertised or bound), gated by
    `gate`, and why it is a working check when it is one. The hops are judged against the bar only once every hop is
    measured, since a mean over some hops is no ring's; the bar itself, the seed's smoke flag, a shape on the ring's
    links and the addresses (`_shared`) are judged whatever the hops."""
    hosts = [address.rpartition(":")[0].strip("[]") for address in addresses]
    hops = gate.hops if gate else []
    medians = {f"{h.src}->{h.dst}": h.median_ms for h in hops}
    shape = gate.shape if isinstance(gate, PartGate) else None
    measured = {hop: ms for hop, ms in medians.items() if ms is not None}
    reasons = [
        *(["no gate record"] if gate is None else []),
        *(f"{hop} unmeasured" for hop, ms in medians.items() if ms is None),
        *(gate.bar.misses(measured) if gate and len(measured) == len(medians) else []),
        *(gate.bar.raised() if gate else []),
        *(["its seed is a smoke ring's (--smoke)"] if gate and gate.smoke else []),
        *([f"its links ran shaped at {shape} (ring-run shape), an emulated ring"] if shape else []),
        *(f"{host} is loopback" for host in dict.fromkeys(hosts) if _loopback(host)),
        *(_shared(hosts, gate.clusters or {}) if gate else []),
    ]
    return (Label.WORKING_CHECK if reasons else Label.VALIDATION), tuple(reasons)


def _shared(hosts: Sequence[str], recorded: Mapping[str, str]) -> list[str]:
    """Why the stages' `hosts`, in ring order, break placement's rule of one stage a cluster, or can't be shown to keep
    it: the stages whose cluster `recorded`, the gate's by address, doesn't hold, since only the run's records name
    their vast hosts and cloud zones (`part_rings.clustered`); and each cluster that holds two or more of them, named
    with its stages by role (`stage_roles`) and in the gate's words, else by its networks or its address. Stages share
    a cluster when they share an address, a public /24 network or a recorded cluster, joined transitively as placement
    joins its boxes (`sites.joined`)."""
    roles = stage_roles(len(hosts))
    unknown = [roles[at] for at, host in enumerate(hosts) if host not in recorded]
    found = [f"its gate records no cluster for {_listed(unknown)}, so nothing shows them apart"] if unknown else []
    keys = {
        at: {f"address {host}", *_net24(host), *([recorded[host]] if host in recorded else [])}
        for at, host in enumerate(hosts)
    }
    held: dict[frozenset[str], list[int]] = {}
    for at, cluster in sites.joined(keys).items():
        held.setdefault(cluster, []).append(at)
    for cluster, stages in held.items():
        if len(stages) > 1:
            named = sorted({recorded[hosts[i]] for i in stages if hosts[i] in recorded}) or sorted(
                key for key in cluster if not key.startswith("address ")
            )
            where = "; ".join(named) or hosts[stages[0]]
            found.append(f"{_listed([roles[i] for i in stages])} share one cluster ({where})")
    return found


def _listed(words: Sequence[str]) -> str:
    """`words` as a sentence lists them: `a`, `a and b`, `a, b and c`."""
    return words[0] if len(words) == 1 else f"{', '.join(words[:-1])} and {words[-1]}"


def _net24(host: str) -> list[str]:
    """The public /24 network of an IPv4 address (`sites.net24`), none for a private one or a name, which is no
    address to parse."""
    parts = host.split(".")
    if len(parts) != 4 or not all(part.isdecimal() and int(part) < 256 for part in parts):  # noqa: PLR2004  # why: an IPv4 address has four parts
        return []
    network = sites.net24(".".join(str(int(part)) for part in parts))
    return [network] if network is not None else []


def _loopback(host: str) -> bool:
    """A loopback name or address: localhost, 127.0.0.0/8 or ::1; any other host is taken as a box of its own."""
    return host == "localhost" or host.startswith("127.") or host in {"::1", "0:0:0:0:0:0:0:1"}
