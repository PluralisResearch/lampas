"""What a published record's rerun keeps for the judge (`judge`) in its record (`record`): the published record it
reruns (`Published`), each request's counts the judge pairs (`Counted`, read from its request record by `counted`), and
the verdict with each class judged (`Judged`); and what a record judged again under a later label rule keeps of the one
it came from (`Rebuilt`, `rejudge`). The record holds them as its fields and is written and read there alone.
"""

import msgspec

from pluralis.cli import metrics
from pluralis.cli.bench_results import RequestRecord


class Published(msgspec.Struct, frozen=True, kw_only=True):
    """The published record a rerun is judged against: its name and its bytes' SHA-256, which the release pins."""

    name: str
    sha256: str


class Rebuilt(msgspec.Struct, frozen=True, kw_only=True):
    """Where a record judged again under a later label rule came from (`rejudge`): the SHA-256 of the record its run
    wrote, the commit whose rule judged it, and the placement rule it judged the ring by (`metrics.CLUSTER_RULE`)."""

    record_sha256: str
    revision: str
    rule: str


class Counted(msgspec.Struct, frozen=True, kw_only=True):
    """One request as a rerun's judge pairs it (`judge`): its id, occurrence and class, the SHA-256 of its prompt's
    token ids (None when its record holds none), how it finished, its full rounds, those that offered all K drafts and
    didn't end it, as `metrics.acceptance` selects them, and for j = 1 to K those of them that kept the first j."""

    id: str
    occurrence: int
    label: str
    prompt_sha256: str | None
    finish: str
    full: int
    kept: tuple[int, ...]


def counted(record: RequestRecord, draft_length: int) -> Counted:
    """The request `record`'s counts at K = `draft_length` (`Counted`)."""
    last = len(record.rounds) - 1
    full = [kept for index, (drafted, kept, _) in enumerate(record.rounds) if drafted == draft_length and index < last]
    return Counted(
        id=record.id,
        occurrence=record.occurrence,
        label=record.gates_label,
        prompt_sha256=record.prompt_sha256,
        finish=record.finish,
        full=len(full),
        kept=tuple(sum(kept >= j for kept in full) for j in range(1, draft_length + 1)),
    )


class ClassJudged(msgspec.Struct, frozen=True, kw_only=True):
    """One class of a part judged (`judge`): the part and class, the request pairs, the published run's and the
    rerun's acceptance and rates at p50 and p10 in tokens per second, each None for a class that run lacks, the rerun's
    E[C] over the published one's less one with its 5th and 95th percentiles over the resamples, each None without a
    pair, and its verdict; the published part's lap and the rerun's in ms, the published p50 projected onto the
    rerun's lap and the rerun's p50 over it less one, each None when unmeasured or when either part is a working
    check, whose rate is no measurement (`judge`), the rate's outcome, and why the
    rerun's part or ours is a working check, its label's reasons, each of ours after `ours,`, none when neither is."""

    part: str
    label: str
    pairs: int
    published: metrics.Acceptance | None
    rerun: metrics.Acceptance | None
    published_tok_s: tuple[float | None, float | None]
    rerun_tok_s: tuple[float | None, float | None]
    change: float | None
    low: float | None
    high: float | None
    verdict: str
    laps_ms: tuple[float | None, float | None]
    projected_tok_s: float | None
    rate_change: float | None
    rate: str
    working: tuple[str, ...] = ()


class Judged(msgspec.Struct, frozen=True, kw_only=True):
    """A rerun judged against its published record: the verdict, each class judged, why each part's outputs aren't
    correct, and each asked part the published record doesn't hold as measured, which isn't judged."""

    verdict: str
    classes: tuple[ClassJudged, ...]
    problems: dict[str, tuple[str, ...]]
    unjudged: tuple[str, ...] = ()
