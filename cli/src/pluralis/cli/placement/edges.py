"""The edges a placement's records measured: each directed pair's connect statistics from the probe, and with them the
slowest of every completed burst window's rate, spread, median and mean delivery and its slowest frame, from the burst
record and every burst kept before a burst ran again (`kept_bursts`), which the burst, choose and gate steps read;
each directed hop's readings of its own connections beyond the bursts, the ring surveys' one-stream runs and the
frames each relay of a qualify's laps timed, which choose prices every hop of the boxes it holds by (`own_readings`,
`priced`); and the rows of every edge the choice records.

A hop is priced from readings of its own connections, so a pair whose connections don't share one rate, as a path
that hashes each connection onto one of several links runs some free and some held, is priced by the slowest one the
run met on it, never by whichever connection a single reading happened to take. A fill's hop takes its scouts' pair's
figures, the readings of the site pair it crosses, for each figure no reading of its own gives, and its own readings
in their place, faster or slower, for each one they do. A box whose link the laps found at fault on one side
(`localized`) prices every hop on that side at the slowest of them, since each crosses that link (`sided`).
"""

import functools
import re
import statistics
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Final, Literal, Self

from pluralis.cli.durable import made, replaced
from pluralis.cli.placement import choice, entries, messages, records, survey_records
from pluralis.cli.placement.localized import Localized
from pluralis.cli.placement.probe import WARMUP_FRAMES

# why: a ring survey's name, its UTC instant then its mode (`survey_records.SURVEYS`), so the names sort in time
RING_SURVEY: Final = re.compile(r"\d{8}T\d{12}Z-ring\.json")
# why: the folder in a placement's folder where each burst is kept before a burst under --again writes over it, so
# the search's transfer counts every burst and choose prices each pair by the slowest burst of it
EARLIER_BURSTS: Final = "earlier-bursts"

type Pair = tuple[str, str]


def burst_of(path: Path) -> records.Burst | None:
    """The burst the record at `path` holds, None for a refusal's: a burst step refused before its own work writes
    its outcome alone over its record (`Reading.refuse`), which measured and moved nothing."""
    return entries.decoded(path.read_bytes(), records.Burst)


def keep_burst(run_dir: Path) -> None:
    """Keep the run's burst under EARLIER_BURSTS before a burst under --again writes over it, the copy and the
    folder's entry in the run's folder on the disk itself once this returns (`durable`); nothing for a refusal's
    record, which holds no burst (`burst_of`)."""
    current = run_dir / records.BURST
    if not current.is_file() or burst_of(current) is None:
        return
    kept = made(run_dir / EARLIER_BURSTS)
    replaced(kept / f"{len(list(kept.iterdir()))}.json", current.read_text(encoding="utf-8"))


def kept_bursts(run_dir: Path) -> list[records.Burst]:
    """Each burst kept under EARLIER_BURSTS (`keep_burst`), none before a burst ran again and none for a refusal's
    record (`burst_of`)."""
    folder = run_dir / EARLIER_BURSTS
    paths = sorted(folder.glob("*.json")) if folder.is_dir() else []
    return [burst for path in paths if (burst := burst_of(path)) is not None]


def connect_edges(probe: records.Probe) -> dict[Pair, choice.Edge]:
    """Each directed pair's connect statistics as an edge without a burst: the median round trip, and every connect
    that failed or waited on a resent SYN counted against it."""
    edges: dict[Pair, choice.Edge] = {}
    for visit in probe.visits:
        if visit.samples_ms:
            slow = sum(sample >= choice.RETRANSMIT_MS for sample in visit.samples_ms)
            edges[visit.src, visit.dst] = choice.Edge(
                rtt_ms=statistics.median(visit.samples_ms), retransmits=slow + len(visit.failures)
            )
    return edges


def delivery(log: Path) -> tuple[float, float] | str:
    """A burst's mean and slowest frame delivery in ms from its receiver's per-frame log, over the frames after
    WARMUP_FRAMES, or why the log gives none: it never arrived, a line breaks its contract, or no frame follows the
    warm-up."""
    if not log.is_file():
        return "no log arrived"
    lines = log.read_bytes().decode(errors="replace").splitlines()
    # why: a log line carries no exit status of its own; the receiver's exit was judged with its Received message
    read = [messages.decode(0, line, messages.FrameRead) for line in lines]
    if refused := next((f"line {n}: {why}" for n, why in enumerate(read, start=1) if isinstance(why, str)), None):
        return refused
    kept = [line.read_ms for line in read if isinstance(line, messages.FrameRead)][WARMUP_FRAMES:]
    return (round(statistics.fmean(kept), 3), max(kept)) if kept else f"no frame after the first {WARMUP_FRAMES}"


def _least(*values: float | None) -> float | None:
    """The lowest of the `values` given, None when none is."""
    return min((value for value in values if value is not None), default=None)


def _most(*values: float | None) -> float | None:
    """The highest of the `values` given, None when none is."""
    return max((value for value in values if value is not None), default=None)


def _read_window(edge: choice.Edge, row: records.BurstEdge, spread_ms: float) -> choice.Edge:
    """`edge` with the completed burst window `row`, whose delivery spread is `spread_ms`, read in, each figure the
    slower of the two: the lower median rate, the wider spread and the longer median, mean and slowest delivery."""
    return replace(
        edge,
        mbit_s=_least(edge.mbit_s, row.mbit_s_p50),
        jitter_ms=_most(edge.jitter_ms, spread_ms),
        drain_ms=_most(edge.drain_ms, row.read_ms_p50),
        mean_delivery_ms=_most(edge.mean_delivery_ms, row.mean_delivery_ms),
        slowest_delivery_ms=_most(edge.slowest_delivery_ms, row.slowest_delivery_ms),
    )


def measured_edges(
    probe: records.Probe, burst: records.Burst, kept: Sequence[records.Burst] = ()
) -> dict[Pair, choice.Edge]:
    """The connect edges with the slowest figures of every completed burst window on them (`_read_window`), the burst
    record's and those of the bursts `kept` before a burst ran again. A direction is unreachable when the record's
    sender's message names a socket error, whether it never connected or its connection failed before or after its
    last frame, whatever its receiver answered, or when its receiver logged fewer frames than asked beside the sender's
    decoded message. Any other direction with a refused message is left unmeasured, as a pair no burst ran on is, and a
    kept burst, whose failures the burst after it measured again, adds only its completed windows."""
    edges = connect_edges(probe)
    for row in burst.edges:
        edge = edges.get((row.src, row.dst))
        # why: the sender's own error bars the edge alone; a receiver's short count bars it only beside the sender's
        # decoded message, as the laptop ends a receiver whose sender was refused
        short = row.sent is not None and row.logged is not None and row.logged < burst.frames
        if edge is not None and (row.sender_error is not None or short):
            edges[row.src, row.dst] = replace(edge, unreachable=True)
    for record in (burst, *kept):
        for row in record.edges:
            edge = edges.get((row.src, row.dst))
            if edge is None or edge.unreachable or row.problem is not None:
                continue
            if row.read_ms_p50 is not None and row.read_ms_p95 is not None:
                edges[row.src, row.dst] = _read_window(edge, row, round(row.read_ms_p95 - row.read_ms_p50, 3))
    return edges


@dataclass(frozen=True, slots=True, kw_only=True)
class HopReadings:
    """A directed hop's readings of its own connections beyond the bursts, the slowest of each: its frames' mean and
    slowest delivery in ms over the laps that timed them, None where none did, and the lowest rate in Mbit/s of its
    ring surveys' one-stream runs and its laps' frames, with the kind of reading that gave it."""

    mean_delivery_ms: float | None = None
    slowest_delivery_ms: float | None = None
    mbit_s: float | None = None
    mbit_s_from: Literal["survey", "lap"] | None = None

    def read(self, mbit_s: float | None, kind: Literal["survey", "lap"], timed: tuple[float, float] | None) -> Self:
        """These readings with one more of `kind` read in: its rate, and a lap's frames' mean and slowest delivery,
        `timed`, None for a survey, which times no frame."""
        slower = mbit_s is not None and (self.mbit_s is None or mbit_s < self.mbit_s)
        mean, slowest = timed or (None, None)
        return replace(
            self,
            mean_delivery_ms=_most(self.mean_delivery_ms, mean),
            slowest_delivery_ms=_most(self.slowest_delivery_ms, slowest),
            mbit_s=mbit_s if slower else self.mbit_s,
            mbit_s_from=kind if slower else self.mbit_s_from,
        )

    def joined(self, other: Self) -> Self:
        """These readings and `other`'s together, the slowest of each."""
        mean, slowest = other.mean_delivery_ms, other.slowest_delivery_ms
        timed = None if mean is None or slowest is None else (mean, slowest)
        return self.read(other.mbit_s, other.mbit_s_from or "lap", timed)


def _named(folder: Path, pattern: re.Pattern[str]) -> list[str]:
    """The names in `folder` that `pattern` matches whole, in order, which for a stamped name is time order."""
    return sorted(path.name for path in folder.glob("*.json") if pattern.fullmatch(path.name))


def own_readings(reading: records.Reading) -> dict[Pair, HopReadings]:
    """Each directed hop's own readings beyond the bursts in the run folder (`HopReadings`): every ring survey's
    one-stream iperf3 run that completed, and every qualify's laps both ways, each wide hop as the relay at its end
    timed it; each record's digest noted (`Reading.root`), so the choice names every survey and lap it read."""
    found: dict[Pair, HopReadings] = {}
    for name in _named(reading.run_dir / survey_records.SURVEYS, RING_SURVEY):
        survey = reading.root(f"{survey_records.SURVEYS}/{name}", survey_records.SurveyRing)
        for hop in survey.hops:
            for run in hop.iperf:
                if run.streams == 1 and run.refused is None and run.bulk is not None:
                    pair = (hop.src, hop.dst)
                    found[pair] = found.get(pair, HopReadings()).read(run.bulk.received_mbit_s, "survey", None)
    for qualified in qualifies(reading):
        for hop in (*qualified.forward.hops, *qualified.reverse.hops):
            pair, timed = (hop.src, hop.dst), (hop.mean_delivery_ms, hop.slowest_delivery_ms)
            found[pair] = found.get(pair, HopReadings()).read(hop.mbit_s, "lap", timed)
    return found


def qualifies(reading: records.Reading) -> list[records.Qualify]:
    """Every qualify in the run folder, in time order, each record's digest noted (`Reading.root`)."""
    names = _named(reading.run_dir / records.QUALIFIES, records.TRACE_NAME)
    return [reading.root(f"{records.QUALIFIES}/{name}", records.Qualify) for name in names]


def sided(own: Mapping[Pair, HopReadings], found: Localized, pairs: Iterable[Pair]) -> dict[Pair, HopReadings]:
    """`own` with each hop of `pairs` on a faulted side of a box `found` names, into it for `in` and out of it for
    `out`, read at the slowest readings of that side's faulted hops, since each hop of the side crosses its link."""
    slowest = {
        (box, side): functools.reduce(HopReadings.joined, (own[hop] for hop in hops if hop in own), HopReadings())
        for box, sides in found.items()
        for side, hops in sides.items()
    }
    spread = dict(own)
    for src, dst in pairs:
        for side in (slowest.get((dst, "in")), slowest.get((src, "out"))):
            if side is not None:
                spread[src, dst] = spread.get((src, dst), HopReadings()).joined(side)
    return spread


def priced(
    edges: Mapping[Pair, choice.Edge], own: Mapping[Pair, HopReadings], burst_pairs: frozenset[Pair]
) -> dict[Pair, choice.Edge]:
    """`edges`, each hop priced from readings of its own connections, the slowest winning: a hop `burst_pairs` names,
    whose bursts ran between its own two boxes, takes the slower of its bursts' figures and its own readings (`own`);
    any other, a fill's hop carrying its scouts' pair's figures, takes its own readings in their place, and its scouts'
    pair's for each figure no reading of its own gives. Pricing a priced edge again changes nothing."""
    found: dict[Pair, choice.Edge] = {}
    for pair, edge in edges.items():
        read = own.get(pair)
        if read is None:
            found[pair] = edge
            continue
        burst = edge.mbit_s if pair in burst_pairs else None
        slower = read.mbit_s is not None and (burst is None or read.mbit_s < burst)
        rate, kind = (read.mbit_s, read.mbit_s_from) if slower else (burst, "burst" if burst is not None else None)
        if read.mean_delivery_ms is None:
            mean, slowest = edge.mean_delivery_ms, edge.slowest_delivery_ms
        elif pair in burst_pairs:
            mean = _most(edge.mean_delivery_ms, read.mean_delivery_ms)
            slowest = _most(edge.slowest_delivery_ms, read.slowest_delivery_ms)
        else:
            mean, slowest = read.mean_delivery_ms, read.slowest_delivery_ms
        found[pair] = replace(edge, mean_delivery_ms=mean, slowest_delivery_ms=slowest, own_mbit_s=rate, own_from=kind)
    return found


def edge_rows(edges: Mapping[Pair, choice.Edge], frame_bytes: int, ceiling_ms: float) -> list[records.EdgeRow]:
    """Every edge the choice read, with its cost as a wide hop and as the closing hop when it can be either, each hop
    at most the hop ceiling `ceiling_ms`, and its single stream (`choice.Edge.stream_mbit_s`) with the kind of reading
    it came from."""
    return [
        records.EdgeRow(
            src=a,
            dst=b,
            rtt_ms=e.rtt_ms,
            rtt_p95_ms=None,
            n=0,
            failed=0,
            retransmits=e.retransmits,
            unreachable=e.unreachable,
            mbit_s=e.mbit_s,
            jitter_ms=e.jitter_ms,
            drain_ms=e.drain_ms,
            wide_ms=choice.wide_cost_ms(e, frame_bytes, ceiling_ms),
            closing_ms=choice.closing_cost_ms(e, ceiling_ms),
            mean_delivery_ms=e.mean_delivery_ms,
            slowest_delivery_ms=e.slowest_delivery_ms,
            stream_mbit_s=e.stream_mbit_s,
            stream_from=e.own_from or ("burst" if e.mbit_s is not None else None),
        )
        for (a, b), e in sorted(edges.items())
    ]
