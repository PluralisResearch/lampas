"""A benchmark run's records: the files its folder holds, one record per served request, and each prompt class's
summary of their rates and acceptance, which the driver (`pluralis.testing.bench`) writes and the CLI's reports read.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Final

from pluralis.cli import metrics
from pluralis.cli.workload import PromptDigest
from pluralis.contracts.profile import DraftingRule

REQUESTS_FILE: Final = "requests.jsonl"
RESULT_FILE: Final = "result.json"
SUMMARY_FILE: Final = "summary.txt"
RING_DIR: Final = "ring"
ROUND_RECORDS: Final = "round-records.jsonl"
DIGESTS: Final = "frame-digests.jsonl"
ALL: Final = "all"


@dataclass(frozen=True, slots=True, kw_only=True)
class RequestRecord:
    """One served request: its workload identity and class, what it asked (its prompt by the digest of the token ids
    served, `workload.prompt_digest`, None for a request scored from records that hold no ids) with the temperature and
    top-p the coordinator admitted, its committed tokens and finish, its deliveries' first and last times in seconds
    from the run's start and its rate, its first token's arrival and, through the endpoint, its first text's, each in
    seconds from its submission, and the effective rate the first text gives, its decode rounds as (drafted, kept,
    committed) and its prefill chunks; the drafting rule it was admitted under, and its paired plan's arm and block."""

    id: str
    occurrence: int
    gates_label: str
    prompt_sha256: PromptDigest | None
    prompt_tokens: int
    max_new_tokens: int
    temperature: float
    top_p: float
    seed: int
    session_id: str
    finish: str
    tokens: tuple[int, ...]
    committed: int
    deliveries: int
    first_delivery_tokens: int
    t_first_s: float | None
    t_last_s: float | None
    rate_tok_s: float | None
    first_token_s: float | None
    ttft_s: float | None
    effective_tok_s: float | None
    prefill_chunks: int
    rounds: tuple[tuple[int, int, int], ...]
    drafting_rule: str = DraftingRule.SAMPLED.value
    arm: str | None = None
    block: int | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class ClassSummary:
    """One prompt class's rate and acceptance: its requests, those with a rate and those answered in one delivery,
    counted apart; the median, tenth percentile and one-sided 95% lower bound of the rates with the bound's rank (None
    when the count admits none); the acceptance of its decode rounds; its effective rates' and first texts' tails."""

    requests: int
    rated: int
    one_delivery: int
    median_tok_s: float | None
    p10_tok_s: float | None
    lower_bound_95_tok_s: float | None
    lower_bound_rank: int | None
    acceptance: metrics.Acceptance
    effective: metrics.RateTail
    ttft: metrics.FirstTokens


def joined_requests[T](
    held: Sequence[T], current: Sequence[T], identify: Callable[[T], tuple[str, int]], *, current_first: bool = False
) -> list[T]:
    """Each request once by its ID and occurrence, over a resumed part's held records and this attempt's: the first
    held copy where the held records name it, else this attempt's first, so a view counts a request recorded twice,
    within a file or across both, once. Each file keeps its order; the report lists this ring's first. The checks read
    the raw records: `part_resume.cut` and `bench_report.read_part` refuse a request named twice, and the tail's output
    checks judge every copy."""
    seen: set[tuple[str, int]] = set()

    def first_copies(rows: Sequence[T]) -> list[T]:
        kept: list[T] = []
        for row in rows:
            if (key := identify(row)) not in seen:
                seen.add(key)
                kept.append(row)
        return kept

    old = first_copies(held)
    new = first_copies(current)
    return [*new, *old] if current_first else [*old, *new]


def class_summary(records: Sequence[RequestRecord], draft_length: int) -> ClassSummary:
    """The summary of one class's requests at K = `draft_length`."""
    rates = [r.rate_tok_s for r in records if r.rate_tok_s is not None]
    rounds = [
        metrics.Round(drafted=d, accepted=a, committed=c, terminal=index == len(r.rounds) - 1)
        for r in records
        for index, (d, a, c) in enumerate(r.rounds)
    ]
    return ClassSummary(
        requests=len(records),
        rated=len(rates),
        one_delivery=len(records) - len(rates),
        median_tok_s=metrics.quantile(rates, 0.5),
        p10_tok_s=metrics.quantile(rates, 0.1),
        lower_bound_95_tok_s=metrics.median_lower_bound(rates),
        lower_bound_rank=metrics.median_lower_bound_rank(len(rates)),
        acceptance=metrics.acceptance(rounds, draft_length),
        effective=metrics.rate_tail([r.effective_tok_s for r in records if r.effective_tok_s is not None]),
        ttft=metrics.time_tail([r.ttft_s for r in records if r.ttft_s is not None]),
    )


def summaries(records: Sequence[RequestRecord], draft_length: int) -> dict[str, ClassSummary]:
    """Each prompt class's summary, in the order classes first appear, then the whole run's, each over the first
    occurrence of every prompt alone, as the previous harness's analyser selects them (`v4ring/analyze.py`,
    `class_table` and `acceptance_all`, `occurrence == 0`), so a prompt the workload repeats weighs once, as it did in
    the run this repeats."""
    first = [r for r in records if r.occurrence == 0]
    labels = list(dict.fromkeys(r.gates_label for r in first))
    by_class = {label: class_summary([r for r in first if r.gates_label == label], draft_length) for label in labels}
    return by_class | {ALL: class_summary(first, draft_length)}
