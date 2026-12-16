"""X2 by projection: a frozen run of the previous engine, wan-pp, its decode rounds projected onto the hops a ring
session measured, against the ring's own rounds at the same K and context. It leaves out serving wan-pp on the
session's boxes and the ring's run of the record's workload, since the analytical model projects the round, so the
comparison is per round, not per prompt.

    python -m pluralis.testing.projection --manifest FILE --record DIR [--record DIR ...] --record-hops FILE
        --gate FILE --choice FILE --ring DIR [--ring DIR ...] --out DIR

The record is a frozen runtime manifest (`previous_engine.read_frozen`, which gives K and the stage count), each of its
runs' folders as the previous harness left them (`client.jsonl` and each stage's round log, `stage-00.jsonl` on, in
ring order) and its hops (`hops.json`). The session is a placement's gate record and choice (the CLI's `place` group)
and the ring's runs (`bench run` folders with their round records and, run with `--profile`, each stage's timing
events), at the record's K. Nothing in it is a model's: V4 Flash's 2026-10-01 record at K = 5 and V4 Pro's 2026-09-29
record at K = 3 go through the same lines.

One sequence's decode round is serial: a stage computes, then its frame crosses the next hop. Each hop is taken at its
physical floor, half its round trip plus its frame's bytes at its probed rate: the record's from its `hops.json`
(`lat_ms`, half the RTT, and `rate_bps`), the session's from its gate record (each hop's median connect RTT) and its
choice (each edge's burst rate), the hops paired in ring order, head first, so the two rings must have as many stages.
A hop's frame is wan-pp's own: the bytes its sending stage put out in a decode round, the median `bytes_out` of the
record's round-log frames of K + 1 positions; the tail's frame is its reply. Each of wan-pp's rounds that offered K
drafts (`previous_engine.logged_rounds`, its span on the client's clock and each stage's parts from its round log) is
projected by the hops' difference: its round less the record's hops at their floor plus the session's, the difference
landing in its network. The ring's rounds are its decode round records whose one row drafted K, each split into parts
as `attribution.ring_attribution` splits it. Per-round compute grows with context, so both sides' rounds fall in
CONTEXT_BIN-position bins by the positions before them (wan-pp's head frame's `start_pos`, the ring's row's
`start_position`), and a bin is covered when each side has MIN_BIN_ROUNDS rounds in it. A covered bin passes when the
ring's median round is at most `metrics.NON_INFERIORITY_MARGIN` over wan-pp's projected median, and its profile names
each part of the gap (`attribution.difference`): each stage's receive (its inbound hop's transfer, beside that hop's
floor), compute, egress, verify and draft, and the network. X2 passes when every covered bin passes and one is
covered. Each side's acceptance at K is reported beside the rounds, not judged: the ring's runs may draft by another
rule than the record's point mass. `--out` gets `projection.json`; the table goes to stdout.

Assumed: TCP reaches each hop's floor, so any cost of QUIC above it counts against the ring. Left in: the record's time
over its hops' floor, its stalls among them (157 on the 2026-10-01 head hop), stays in its rounds, so the projection
carries them. The round log carries no hop's propagation alone, since each box keeps its own clock, so a hop's transfer
is read as its receiving stage's receive and the hops' propagation as the network.
"""

import argparse
import json
import statistics
import sys
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Final

import msgspec

from pluralis.cli import attribution, metrics
from pluralis.cli.bench_results import RING_DIR, ROUND_RECORDS
from pluralis.cli.chosen_edges import Chosen
from pluralis.cli.placement.records import Gate
from pluralis.cli.ring_cut import stage_roles
from pluralis.contracts.plan import Operation
from pluralis.contracts.round_record import decode_round_record
from pluralis.testing.bench import event_records
from pluralis.testing.previous_engine import LoggedRound, logged_rounds, read_frozen

PROJECTION_FILE: Final = "projection.json"
CLIENT_FILE: Final = "client.jsonl"
# units: positions. Rounds are compared within bins this wide, since a stage's compute grows with the positions
# before it; V4 Flash's frozen K = 5 rounds reach about 5,100 positions, most of them under 1,024
CONTEXT_BIN: Final = 1024
# why: a bin's median from fewer rounds moves with one prompt's stall
MIN_BIN_ROUNDS: Final = 30
# units: microseconds. A round record's stamps are the low 32 bits of a clock in microseconds
_WRAP: Final = 2**32
EXIT_PASS, EXIT_FAIL = 0, 1


class RecordHop(msgspec.Struct, frozen=True):
    """One hop of a frozen run's ring as the previous harness recorded it (`hops.json`): its ends, half its round trip
    in ms and its probed rate in bit/s."""

    src: str
    dst: str
    lat_ms: float
    rate_bps: float


@dataclass(frozen=True, slots=True, kw_only=True)
class Hop:
    """A hop at its physical floor: half its round trip in ms and its probed rate in bit/s."""

    half_rtt_ms: float
    rate_bps: float


class ProjectionError(ValueError):
    """Inputs a projection cannot pair: hops that are no ring, two rings of different sizes, a hop not measured, or a
    ring run at another K than the record's."""


def ringed(ends: Sequence[tuple[str, str]], what: str) -> None:
    """Refuse `ends` unless each hop leaves where the one before it arrived and the last closes on the first."""
    if any(a[1] != b[0] for a, b in zip(ends, [*ends[1:], ends[0]], strict=True)):
        message = f"{what}'s hops {list(ends)} are no ring in order"
        raise ProjectionError(message)


def record_hops(path: Path) -> list[Hop]:
    """A frozen run's hops in ring order, head first, from its `hops.json`."""
    hops = msgspec.json.decode(path.read_bytes(), type=list[RecordHop])
    ringed([(h.src, h.dst) for h in hops], str(path))
    return [Hop(half_rtt_ms=h.lat_ms, rate_bps=h.rate_bps) for h in hops]


def session_hops(gate: Path, choice: Path) -> list[Hop]:
    """A ring session's hops in ring order: half each hop's median connect RTT from the gate, its burst rate from the
    choice's edge."""
    hops = msgspec.json.decode(gate.read_bytes(), type=Gate).hops
    ringed([(h.src, h.dst) for h in hops], str(gate))
    rates = {(e.src, e.dst): e.mbit_s for e in msgspec.json.decode(choice.read_bytes(), type=Chosen).edges}
    found = [(h, h.median_ms, rates.get((h.src, h.dst))) for h in hops]
    if unmeasured := [f"{h.src}->{h.dst}" for h, rtt, rate in found if rtt is None or not rate]:
        message = f"hops {', '.join(unmeasured)} have no measured RTT or burst rate"
        raise ProjectionError(message)
    return [Hop(half_rtt_ms=float(rtt or 0.0) / 2.0, rate_bps=float(rate or 0.0) * 1e6) for _, rtt, rate in found]


def floor_ms(hops: Sequence[Hop], frames: Sequence[int]) -> float:
    """The ring's hops at their floor in ms: each half its round trip plus its frame's `frames` bytes at its rate."""
    return sum(hop.half_rtt_ms + size * 8.0 / hop.rate_bps * 1e3 for hop, size in zip(hops, frames, strict=True))


def frame_bytes(round_logs: Sequence[Path], positions: int) -> list[int]:
    """Each stage's frame in a decode round, in ring order: the median `bytes_out` of its round log's frames that
    carry `positions` positions."""
    found: list[int] = []
    for path in round_logs:
        frames = [json.loads(raw) for raw in path.read_text(encoding="utf-8").splitlines()]
        sizes = sorted(int(f["bytes_out"]) for f in frames if f.get("kind") == "frame" and f.get("s") == positions)
        if not sizes:
            message = f"{path} holds no frame of {positions} positions"
            raise ProjectionError(message)
        found.append(sizes[len(sizes) // 2])
    return found


class RunSettings(msgspec.Struct, frozen=True, kw_only=True):
    """The setting of a ring run the projection reads: its K."""

    draft_length: int


class RunManifest(msgspec.Struct, frozen=True, kw_only=True):
    """The field of a ring run's manifest the projection reads: its stages' node ids in ring order."""

    stages: list[str]


class RunResult(msgspec.Struct, frozen=True, kw_only=True):
    """The fields of a ring run's result the projection reads."""

    settings: RunSettings
    manifest: RunManifest


@dataclass(frozen=True, slots=True, kw_only=True)
class Timed:
    """One decode round: the positions before it, its span in ms and its parts in ms, the network left out."""

    context: int
    round_ms: float
    parts: Mapping[str, float]


@dataclass(frozen=True, slots=True, kw_only=True)
class Bin:
    """One context bin: its first position and the one past it, each side's rounds and median in ms, the ring's median
    over wan-pp's less one, whether both sides cover it and whether it passes, each side's attribution and their
    difference part by part."""

    start: int
    end: int
    previous_rounds: int
    ring_rounds: int
    previous_median_ms: float | None
    ring_median_ms: float | None
    ratio: float | None
    covered: bool
    passed: bool
    previous: attribution.Attribution | None
    ring: attribution.Attribution | None
    difference: list[tuple[str, float, float, float]] = field(default_factory=list[tuple[str, float, float, float]])


@dataclass(frozen=True, slots=True, kw_only=True)
class Projected:
    """X2's result: each hop's frame in bytes, each side's hops and their floors, the bins, each side's acceptance at
    K, and whether it passes."""

    frame_bytes: list[int]
    record_hops: list[Hop]
    session_hops: list[Hop]
    recorded_floor_ms: float
    session_floor_ms: float
    bins: list[Bin]
    previous_acceptance: metrics.Acceptance
    ring_acceptance: metrics.Acceptance
    passed: bool


def previous_timed(rounds: Sequence[LoggedRound], k: int, shift_ms: float) -> list[Timed]:
    """wan-pp's rounds that offered `k` drafts and carried k + 1 positions, each moved by `shift_ms`."""
    return [
        Timed(context=r.context, round_ms=r.round_ms + shift_ms, parts=r.parts)
        for r in rounds
        if r.context is not None and r.offered == k and r.positions == k + 1
    ]


def ring_timed(run: Path, k: int) -> tuple[list[Timed], list[metrics.Round]]:
    """The ring's decode rounds in the run folder `run` whose one row drafted `k`, each with its parts as
    `attribution.ring_attribution` splits it, and their acceptance's rounds; `ProjectionError` for a run at another
    K."""
    result = msgspec.json.decode((run / "result.json").read_bytes(), type=RunResult)
    if result.settings.draft_length != k:
        message = f"{run} ran at K = {result.settings.draft_length}, not the record's {k}"
        raise ProjectionError(message)
    nodes = result.manifest.stages
    tail = run / RING_DIR / nodes[-1] / ROUND_RECORDS
    records = [decode_round_record(line) for line in tail.read_bytes().splitlines()]
    events = [
        attribution.timings([json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()])
        if path.is_file()
        else {}
        for path in event_records(run / RING_DIR, nodes)
    ]
    timed: list[Timed] = []
    taken: list[metrics.Round] = []
    for record in records:
        row = record.rows[0]
        if record.operation is not Operation.DECODE or len(record.rows) != 1 or row.draft_count != k:
            continue
        roles = stage_roles(len(record.stage_stamps))
        parts: dict[str, float] = {}
        for index, (role, stamp) in enumerate(zip(roles, record.stage_stamps, strict=True)):
            key = (record.ring_epoch, record.fencing_token, record.plan_id)
            if (found := events[index].get(key)) is not None:
                parts |= {f"{role}.{part}": ms for part, ms in found.items()}
                continue
            sent = "compute" if index == len(roles) - 1 else "compute_and_send"
            parts[f"{role}.queue"] = span_ms(stamp.arrival_us, stamp.started_us)
            parts[f"{role}.{sent}"] = span_ms(stamp.started_us, stamp.departure_us)
        parts |= {f"{roles[-1]}.verify": record.verify_us / 1e3, f"{roles[-1]}.draft": record.draft_us / 1e3}
        timed.append(
            Timed(context=row.start_position, round_ms=span_ms(record.issued_us, record.completed_us), parts=parts)
        )
        taken.append(
            metrics.Round(drafted=k, accepted=row.accepted_count, committed=row.committed_count, terminal=False)
        )
    return timed, taken


def span_ms(start_us: int, end_us: int) -> float:
    """The span between two stamps of one clock, modulo its wrap, in ms."""
    return ((end_us - start_us) % _WRAP) / 1e3


def binned(previous: Sequence[Timed], ring: Sequence[Timed], min_rounds: int) -> list[Bin]:
    """Each context bin either side's rounds reach, in order: each side's median and attribution, and the bin's
    verdict when both sides cover it."""
    bins: list[Bin] = []
    for number in sorted({r.context // CONTEXT_BIN for r in (*previous, *ring)}):
        ours = [r for r in previous if r.context // CONTEXT_BIN == number]
        theirs = [r for r in ring if r.context // CONTEXT_BIN == number]
        a = statistics.median(r.round_ms for r in ours) if ours else None
        b = statistics.median(r.round_ms for r in theirs) if theirs else None
        covered = len(ours) >= min_rounds and len(theirs) >= min_rounds
        ratio = b / a - 1.0 if a and b else None
        found_a = attribution.attributed("previous, projected", [(r.round_ms, r.parts) for r in ours])
        found_b = attribution.attributed("ring", [(r.round_ms, r.parts) for r in theirs])
        bins.append(
            Bin(
                start=number * CONTEXT_BIN,
                end=(number + 1) * CONTEXT_BIN,
                previous_rounds=len(ours),
                ring_rounds=len(theirs),
                previous_median_ms=a,
                ring_median_ms=b,
                ratio=ratio,
                covered=covered,
                passed=covered and ratio is not None and ratio <= metrics.NON_INFERIORITY_MARGIN,
                previous=found_a,
                ring=found_b,
                difference=attribution.difference(found_a, found_b) if found_a and found_b else [],
            )
        )
    return bins


def projection(
    k: int,
    logged: Sequence[LoggedRound],
    *,
    recorded: Sequence[Hop],
    onto: Sequence[Hop],
    frames: Sequence[int],
    rings: Sequence[Path],
    min_rounds: int = MIN_BIN_ROUNDS,
) -> Projected:
    """X2's result (the module's docstring) for wan-pp's `logged` rounds at K = `k` and the ring's runs `rings`;
    `ProjectionError` for inputs it cannot pair."""
    if len(onto) != len(recorded):
        message = f"the session's ring has {len(onto)} hops and the record's {len(recorded)}"
        raise ProjectionError(message)
    recorded_ms, onto_ms = floor_ms(recorded, frames), floor_ms(onto, frames)
    ring: list[Timed] = []
    taken: list[metrics.Round] = []
    for run in rings:
        timed, rounds = ring_timed(run, k)
        ring += timed
        taken += rounds
    bins = binned(previous_timed(logged, k, onto_ms - recorded_ms), ring, min_rounds)
    theirs = [
        metrics.Round(drafted=r.offered, accepted=r.accepted, committed=r.committed, terminal=r.terminal)
        for r in logged
        if r.offered == k
    ]
    return Projected(
        frame_bytes=list(frames),
        record_hops=list(recorded),
        session_hops=list(onto),
        recorded_floor_ms=recorded_ms,
        session_floor_ms=onto_ms,
        bins=bins,
        previous_acceptance=metrics.acceptance(theirs, k),
        ring_acceptance=metrics.acceptance(taken, k),
        passed=any(b.covered for b in bins) and all(b.passed for b in bins if b.covered),
    )


def table(found: Projected) -> str:
    """The projection's lines for the operator."""
    lines = [f"hops at their floor: record {found.recorded_floor_ms:.3f} ms, session {found.session_floor_ms:.3f} ms"]
    for b in found.bins:
        verdict = ("passes" if b.passed else "fails") if b.covered else "not covered"
        lines.append(
            f"context {b.start} to {b.end}: wan-pp {b.previous_rounds} rounds, median "
            f"{number(b.previous_median_ms)} ms projected; ring {b.ring_rounds} rounds, median "
            f"{number(b.ring_median_ms)} ms; ratio {number(b.ratio)}: {verdict}"
        )
        lines.extend(f"  {part}: {x:.3f} -> {y:.3f} ms ({d:+.3f})" for part, x, y, d in b.difference if b.covered)
    lines.append(
        f"E[C] at K: wan-pp {number(found.previous_acceptance.expected_committed)}, ring "
        f"{number(found.ring_acceptance.expected_committed)}; X2 {'passes' if found.passed else 'fails'}"
    )
    return "\n".join(lines) + "\n"


def number(value: float | None) -> str:
    """A figure to three places, or none."""
    return "none" if value is None else f"{value:.3f}"


def main(argv: Sequence[str]) -> int:
    """Project the record onto the session's hops, write the result, print the table; exit 0 when X2 passes."""
    parser = argparse.ArgumentParser(prog="python -m pluralis.testing.projection", description="X2 by projection.")
    parser.add_argument("--manifest", type=Path, required=True, help="the record's frozen runtime manifest")
    parser.add_argument("--record", type=Path, action="append", required=True, help="a run folder of the record")
    parser.add_argument("--record-hops", type=Path, required=True, help="the record's hops.json")
    parser.add_argument("--gate", type=Path, required=True, help="the session's gate record of the ring's hops")
    parser.add_argument("--choice", type=Path, required=True, help="the session's placement choice, its burst rates")
    parser.add_argument("--ring", type=Path, action="append", required=True, help="a ring run at the record's K")
    parser.add_argument("--out", type=Path, required=True, help="a new folder for the result")
    args = parser.parse_args(argv)
    frozen = read_frozen(args.manifest)
    stages, k = len(frozen.partition), frozen.sampling.K
    logs = [[run / f"stage-{n:02d}.jsonl" for n in range(stages)] for run in args.record]
    logged: list[LoggedRound] = []
    for run, log in zip(args.record, logs, strict=True):
        lines = [json.loads(line) for line in (run / CLIENT_FILE).read_text(encoding="utf-8").splitlines()]
        logged += logged_rounds([line for line in lines if line.get("kind") == "request"], log, stages)
    found = projection(
        k,
        logged,
        recorded=record_hops(args.record_hops),
        onto=session_hops(args.gate, args.choice),
        frames=frame_bytes(logs[0], k + 1),
        rings=args.ring,
    )
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / PROJECTION_FILE).write_text(json.dumps(asdict(found), indent=2) + "\n", encoding="utf-8")
    sys.stdout.write(table(found))
    return EXIT_PASS if found.passed else EXIT_FAIL


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
