"""Where a ring's decode round goes: each round's time on the coordinator's clock split into named parts, so a gap
between two engines is named part by part, never guessed.

A part is a stage's or the tail's own duration, named `<role>.<part>` with the role from the ring's order
(`ring_cut.stage_roles`), plus `network`, the round less every other part: the hops' propagation and serialisation,
the stages' framing outside their stamps and the coordinator's own handling. From the round records alone a stage
gives its wait in the run queue (`queue`, started less arrival) and its compute and send (`compute_and_send`,
departure less started; the tail stamps its departure before its verify and draft, so its part is `compute`); the
tail adds `verify` and `draft`, the coordinator's durations. When a stage's event record holds its per-frame timing
event (TIMING_EVENT, the six local durations of TIMING_PARTS on the stage's monotonic clock, keyed by the round's
epoch, fencing token and plan id), those six replace its two. Stamps are the low 32 bits of a clock in microseconds,
so each difference is taken modulo 2^32.

An engine's attribution is the mean of each part over its decode rounds, since means add and medians don't: the parts
then sum to the mean round, and an attribution whose parts miss it by more than TOLERANCE_MS is refused
(`UnattributedError`), as one that dropped or double counted a part. Precedent: the previous harness's
`v4ring/analyze.py` `decomposition`, whose per-frame terms and residual this keeps; it reported medians, which leave a
remainder no part names.
"""

import json
import statistics
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final, cast

from pluralis.cli.ring_cut import stage_roles
from pluralis.contracts.plan import Operation
from pluralis.contracts.round_record import RoundRecord, decode_round_record

# units: ms. The parts of an attribution sum to its round within this
TOLERANCE_MS: Final = 1.0
NETWORK: Final = "network"
TIMING_EVENT: Final = "stage.frame.timing"
TIMING_PARTS: Final = ("receive", "queue", "compute", "encode", "credit_wait", "egress")
_WRAP: Final = 2**32
_US_PER_MS: Final = 1000.0

type RoundKey = tuple[int, int, int]


class UnattributedError(ValueError):
    """An attribution whose parts do not sum to its round within TOLERANCE_MS."""

    def __init__(self, engine: str, round_ms: float, parts_ms: float) -> None:
        super().__init__(f"{engine}: the parts sum to {parts_ms:.3f} ms of a {round_ms:.3f} ms round")


@dataclass(frozen=True, slots=True, kw_only=True)
class Attribution:
    """One engine's decode round: its rounds counted, the mean and median round in ms (no median for a pool of runs),
    and each part's mean in ms in ring order, `network` last; refused unless the parts sum to the mean round within
    TOLERANCE_MS."""

    engine: str
    rounds: int
    round_ms: float
    round_p50_ms: float | None
    parts_ms: Mapping[str, float] = field(default_factory=dict[str, float])

    def __post_init__(self) -> None:
        total = sum(self.parts_ms.values())
        if abs(total - self.round_ms) > TOLERANCE_MS:
            raise UnattributedError(self.engine, self.round_ms, total)


def attributed(engine: str, rounds: Sequence[tuple[float, Mapping[str, float]]]) -> Attribution | None:
    """The attribution of `rounds`, each its round in ms and its parts in ms without `network`, which is the round
    less them; None without a round."""
    if not rounds:
        return None
    names = list(dict.fromkeys(name for _, parts in rounds for name in parts))
    totals = [total for total, _ in rounds]
    means = {name: statistics.fmean(parts.get(name, 0.0) for _, parts in rounds) for name in names}
    means[NETWORK] = statistics.fmean(total - sum(parts.values()) for total, parts in rounds)
    return Attribution(
        engine=engine,
        rounds=len(rounds),
        round_ms=statistics.fmean(totals),
        round_p50_ms=statistics.median(totals),
        parts_ms=means,
    )


def _span_ms(start_us: int, end_us: int) -> float:
    return ((end_us - start_us) % _WRAP) / _US_PER_MS


def _key(record: RoundRecord) -> RoundKey:
    return record.ring_epoch, record.fencing_token, record.plan_id


def timings(events: Sequence[Mapping[str, object]]) -> dict[RoundKey, dict[str, float]]:
    """A stage's per-frame timing events by round, each part in ms."""
    found: dict[RoundKey, dict[str, float]] = {}
    for event in events:
        if event.get("event_name") == TIMING_EVENT:
            key = cast(
                "RoundKey", tuple(int(cast("int", event[f])) for f in ("ring_epoch", "fencing_token", "plan_id"))
            )
            found[key] = {part: int(cast("int", event[f"{part}_us"])) / _US_PER_MS for part in TIMING_PARTS}
    return found


def ring_attribution(
    engine: str, records: Sequence[RoundRecord], stage_timings: Sequence[Mapping[RoundKey, Mapping[str, float]]]
) -> Attribution | None:
    """The attribution, under `engine`'s name, of the decode rounds of this engine's round records `records`, each
    stage's timing events, in ring order, used for the rounds they cover."""
    rounds: list[tuple[float, Mapping[str, float]]] = []
    for record in records:
        if record.operation is not Operation.DECODE:
            continue
        roles = stage_roles(len(record.stage_stamps))
        parts: dict[str, float] = {}
        for index, (role, stamp) in enumerate(zip(roles, record.stage_stamps, strict=True)):
            timed = stage_timings[index].get(_key(record)) if index < len(stage_timings) else None
            if timed is not None:
                parts |= {f"{role}.{part}": ms for part, ms in timed.items()}
                continue
            sent = "compute" if index == len(roles) - 1 else "compute_and_send"
            parts[f"{role}.queue"] = _span_ms(stamp.arrival_us, stamp.started_us)
            parts[f"{role}.{sent}"] = _span_ms(stamp.started_us, stamp.departure_us)
        parts[f"{roles[-1]}.verify"] = record.verify_us / _US_PER_MS
        parts[f"{roles[-1]}.draft"] = record.draft_us / _US_PER_MS
        rounds.append((_span_ms(record.issued_us, record.completed_us), parts))
    return attributed(engine, rounds)


def read_ring(engine: str, round_records: Path, event_records: Sequence[Path]) -> Attribution | None:
    """`ring_attribution` from the coordinator's round records and each stage's event record in ring order, a record
    that does not exist read as one without timing events."""
    records = [decode_round_record(line) for line in round_records.read_bytes().splitlines()]
    stage_timings = [
        timings([json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]) if path.is_file() else {}
        for path in event_records
    ]
    return ring_attribution(engine, records, stage_timings)


def difference(control: Attribution, treatment: Attribution) -> list[tuple[str, float, float, float]]:
    """Each part of either engine as (part, control ms, treatment ms, treatment less control), a part one engine lacks
    at 0 for it, in the control's order then the treatment's; the differences sum to the rounds' difference."""
    names = list(dict.fromkeys([*control.parts_ms, *treatment.parts_ms]))
    return [
        (name, a, b, b - a)
        for name in names
        for a, b in [(control.parts_ms.get(name, 0.0), treatment.parts_ms.get(name, 0.0))]
    ]


def pooled(engine: str, runs: Sequence[Attribution]) -> Attribution | None:
    """The attribution of every round of `runs`, each run's means weighted by its rounds; None without a round."""
    total = sum(run.rounds for run in runs)
    if not total:
        return None
    names = list(dict.fromkeys(name for run in runs for name in run.parts_ms))
    return Attribution(
        engine=engine,
        rounds=total,
        round_ms=sum(run.round_ms * run.rounds for run in runs) / total,
        round_p50_ms=None,
        parts_ms={name: sum(run.parts_ms.get(name, 0.0) * run.rounds for run in runs) / total for name in names},
    )
