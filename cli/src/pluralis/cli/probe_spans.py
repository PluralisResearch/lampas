"""Each hop's frame receive spans from a probe ring's records, beside the hop's probed rate, so a ring's records show
whether its links pace frames slower than their paths carry them.

A probe writes a `span` line for each frame it counts as received (`node/transport/crates/ring-probe/src/records.rs`):
its bytes and the time from the transport's read of its prefix to its last byte. A hop's spans are its receiver's.
The probed rate is placement's burst rate on the same pair (`choice.json`, each edge's `mbit_s`), the median of a
frame's bytes over its first-byte-to-last-byte read time on a warm TCP connection (`placement/probe.py`, `received`),
so a frame's floor on a hop is its bytes at that rate, and a median span past PACED times that floor is the link's
sender pacing the frame slower than the same path's TCP carried it. A frame of at most ONE_BURST_BYTES leaves in one
pacer burst at every rate a link paces at here, so its span holds no pacing gap and it gets no floor and no call.

Beside each hop's spans sits its transport as the sender's QUIC link saw it (`HopTransport`), from the `counters` lines
the sender's probe writes for its outbound link at its open and once a second: the RTT estimate, the congestion window,
the controller's bandwidth estimate and pacing rate, and the path's congestion events, sent and lost packets, black
holes and MTU. The sender's controller sets how fast a frame's bytes leave, so these say why a span sits past its
floor: a pacing rate under the probed rate, a small window, or loss.

`run_probe` (`pluralis.cli.ring_probe`) writes `spans.json` beside the records it brought home, each hop by its two
boxes' placement names, and `python -m pluralis.cli.probe_spans <spans.json> --place-dir <dir>` prints it as two
Markdown tables, the spans beside the rates of that placement's choice and each hop's transport, for the run's README.
"""

import argparse
import math
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Literal

import msgspec

from pluralis.cli.chosen_edges import Chosen
from pluralis.cli.lines import PLACE_COMMAND
from pluralis.cli.placement import records
from pluralis.cli.probe_verdict import Counters, Line, Span

# why: the readiness plan's rule for the pacing fix: a span past 1.5 times its bytes at the probed rate
PACED: Final = 1.5
# why: noq's pacer sends a burst of at least 10 datagrams once its rate reaches 10 datagrams in 10 ms, 9.6 Mbit/s at
# 1,200 B (noq-proto 1.4.0, `connection/pacing.rs`, `rate_capacity`), far under the 266 Mbit/s BBRv3 starts at; a
# datagram is at least 1,200 B (RFC 9000, section 14) and carries at least 1,100 B of a stream past its short header,
# STREAM frame header and 16 B tag (at most 66 B together), so a frame this size or smaller leaves in one burst: the
# probe's 364 B plan frames and the decode loads' header-only prefill frames among them
ONE_BURST_BYTES: Final = 10 * 1100  # units: bytes
SPANS_FILE: Final = "spans.json"

type Priority = Literal["decode", "prefill"]


class Spans(msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True):
    """One priority's frames on one hop: how many, the largest one's bytes, and their receive spans in ms at the
    median, the 90th and 99th percentiles by nearest rank, as the probe takes its round trips' (`records.rs`,
    `RoundTrips`), and the largest."""

    frames: int
    bytes: int
    p50_ms: float
    p90_ms: float
    p99_ms: float
    max_ms: float


class HopTransport(msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True):
    """A hop's QUIC transport as its sender saw it, from the `counters` lines of the sender's outbound link on the path
    that carries its data (`records.rs`, `Counters`): how many lines, the first its open's; the RTT estimate in ms at
    the open, from the handshake and hellos; the RTT estimate at the median and the largest of the lines after the
    open, one a second while frames flowed, and the congestion window in bytes and the controller's bandwidth estimate
    and pacing rate in Mbit/s at their median, by nearest rank, each None with no line after the open or no figure from
    the controller; and the path's counts since it opened, from the last line, with the lost PLPMTUD probes apart
    from the lost packets that count them, since a probe's loss costs no frame."""

    lines: int
    rtt_open_ms: float
    rtt_p50_ms: float | None
    rtt_max_ms: float | None
    cwnd_p50_bytes: int | None
    bandwidth_p50_mbit_s: float | None
    pacing_p50_mbit_s: float | None
    congestion_events: int
    sent_packets: int
    lost_packets: int
    lost_probes: int
    black_holes: int
    mtu_bytes: int


class HopSpans(msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True):
    """A hop's frames by priority, from `sender` to `receiver`, by their placement names; None for a priority the
    receiver's record holds no span of, or for both when it couldn't be read, with why in `unread`; and the hop's
    transport from the sender's record, None when that record couldn't be read or holds no counters line."""

    sender: str
    receiver: str
    decode: Spans | None
    prefill: Spans | None
    unread: str | None
    transport: HopTransport | None


def _rank[T: (int, float)](ordered: Sequence[T], percent: int) -> T:
    """The value at `percent` of `ordered`, sorted ascending, by nearest rank."""
    return ordered[max(0, math.ceil(len(ordered) * percent / 100) - 1)]


def spans_of(lines: Sequence[Line], priority: Priority) -> Spans | None:
    """The spans of the frames of `priority` in `lines`; None when there are none."""
    found = [line for line in lines if isinstance(line, Span) and line.priority == priority]
    if not found:
        return None
    spans_ms = sorted(line.span_us / 1e3 for line in found)
    return Spans(
        frames=len(found),
        bytes=max(line.bytes for line in found),
        p50_ms=_rank(spans_ms, 50),
        p90_ms=_rank(spans_ms, 90),
        p99_ms=_rank(spans_ms, 99),
        max_ms=spans_ms[-1],
    )


def _median[T: (int, float)](values: Sequence[T]) -> T | None:
    """The median of `values` by nearest rank; None when there are none."""
    return _rank(sorted(values), 50) if values else None


def transport_of(lines: Sequence[Line]) -> HopTransport | None:
    """The transport of the outbound link whose sender wrote `lines`, from its counters lines on the path that carries
    its data, the first of them its open's; None when there are none. The bandwidth estimate is in bits per second and
    the pacing rate in bytes per second (noq-proto 1.4.0, `PathStats`, `ControllerMetrics`)."""
    found = [line for line in lines if isinstance(line, Counters) and line.direction == "outbound" and line.selected]
    if not found:
        return None
    opened, flowing, last = found[0], found[1:], found[-1]
    rtts_ms = [line.rtt_us / 1e3 for line in flowing]
    return HopTransport(
        lines=len(found),
        rtt_open_ms=opened.rtt_us / 1e3,
        rtt_p50_ms=_median(rtts_ms),
        rtt_max_ms=max(rtts_ms, default=None),
        cwnd_p50_bytes=_median([line.cwnd_bytes for line in flowing]),
        bandwidth_p50_mbit_s=_median(
            [line.bandwidth_estimate_bps / 1e6 for line in flowing if line.bandwidth_estimate_bps is not None]
        ),
        pacing_p50_mbit_s=_median(
            [line.pacing_rate_bytes_per_s * 8 / 1e6 for line in flowing if line.pacing_rate_bytes_per_s is not None]
        ),
        congestion_events=last.congestion_events,
        sent_packets=last.sent_packets,
        lost_packets=last.lost_packets,
        lost_probes=last.lost_plpmtud_probes,
        black_holes=last.black_holes_detected,
        mtu_bytes=last.current_mtu_bytes,
    )


def hop_spans(names: Sequence[str], records_read: Sequence[Sequence[Line] | str]) -> list[HopSpans]:
    """Each hop of the ring whose boxes are `names` in ring order, head first, its spans from the next box's record and
    its transport from its own, each read as `probe_verdict.read_record` gives it: the hop from the last box closes on
    the head."""
    count = len(names)
    hops: list[HopSpans] = []
    for at, sender in enumerate(names):
        into = records_read[(at + 1) % count]
        lines: Sequence[Line] = [] if isinstance(into, str) else into
        out_of = records_read[at]
        hops.append(
            HopSpans(
                sender=sender,
                receiver=names[(at + 1) % count],
                decode=spans_of(lines, "decode"),
                prefill=spans_of(lines, "prefill"),
                unread=into if isinstance(into, str) else None,
                transport=None if isinstance(out_of, str) else transport_of(out_of),
            )
        )
    return hops


def write_spans(path: Path, hops: Sequence[HopSpans]) -> None:
    """Write `hops` to `path` whole, by one rename, so a reader never sees a part of it."""
    staged = path.with_name(f".{path.name}.part")
    staged.write_bytes(msgspec.json.format(msgspec.json.encode(list(hops))) + b"\n")
    staged.replace(path)


def probed_rates(place_dir: Path) -> dict[tuple[str, str], float | None]:
    """Each edge's burst rate in Mbit/s from the placement's choice, by its two boxes' names."""
    chosen = msgspec.json.decode((place_dir / records.CHOICE).read_bytes(), type=Chosen)
    return {(edge.src, edge.dst): edge.mbit_s for edge in chosen.edges}


@dataclass(frozen=True, slots=True, kw_only=True)
class Rated:
    """One priority's median span on a hop against the hop's probed rate: the rate in Mbit/s the median span carries
    the frame's bytes at (None at a median of 0), the frame's floor in ms at the probed rate, the median span over it
    and whether that passes PACED, each None with no probed rate or for a frame of at most ONE_BURST_BYTES, which
    leaves in one burst."""

    carried_mbit_s: float | None
    floor_ms: float | None
    over_floor: float | None
    paced: bool | None


def rated(spans: Spans, probed_mbit_s: float | None) -> Rated:
    """`spans`' median against a hop's probed rate in Mbit/s, which is bits a microsecond."""
    floor_ms = spans.bytes * 8 / (probed_mbit_s * 1e3) if probed_mbit_s and spans.bytes > ONE_BURST_BYTES else None
    over_floor = spans.p50_ms / floor_ms if floor_ms else None
    return Rated(
        carried_mbit_s=spans.bytes * 8 / (spans.p50_ms * 1e3) if spans.p50_ms > 0 else None,
        floor_ms=floor_ms,
        over_floor=over_floor,
        paced=None if over_floor is None else over_floor > PACED,
    )


def _call(spans: Spans, got: Rated) -> str:
    """The table's paced cell: `one burst` for a frame no pacing spreads out, n/a with no call, else yes or no."""
    if spans.bytes <= ONE_BURST_BYTES:
        return "one burst"
    if got.paced is None:
        return "n/a"
    return "yes" if got.paced else "no"


def _number(value: float | None, digits: int) -> str:
    return "n/a" if value is None else f"{value:,.{digits}f}"


def table(hops: Sequence[HopSpans], rates: Mapping[tuple[str, str], float | None]) -> list[str]:
    """The Markdown table of each hop's spans by priority beside its probed rate (`rated`), n/a where a value has
    nothing to divide, and `one burst` in place of a call for a frame of at most ONE_BURST_BYTES; a hop whose
    receiver's record couldn't be read, or holds no span line, gets one row saying so."""
    columns = [
        "hop",
        "priority",
        "frames",
        "bytes",
        "span p50 / p90 / p99 / max (ms)",
        "at p50 (Mbit/s)",
    ]
    columns += ["probed (Mbit/s)", "floor (ms)", "p50 / floor", "paced"]
    rows = [f"| {' | '.join(columns)} |", f"|{'---|' * len(columns)}"]
    for hop in hops:
        rate = rates.get((hop.sender, hop.receiver))
        if hop.decode is None and hop.prefill is None:
            frames, said = ("0", "no span lines") if hop.unread is None else ("n/a", f"record unread: {hop.unread}")
            rows.append(
                f"| {hop.sender} to {hop.receiver} | none | {frames} | n/a | {said} | n/a | {_number(rate, 0)} "
                "| n/a | n/a | n/a |"
            )
        for priority, spans in (("decode", hop.decode), ("prefill", hop.prefill)):
            if spans is None:
                continue
            got = rated(spans, rate)
            paced = _call(spans, got)
            percentiles = " / ".join(f"{ms:.2f}" for ms in (spans.p50_ms, spans.p90_ms, spans.p99_ms, spans.max_ms))
            rows.append(
                f"| {hop.sender} to {hop.receiver} | {priority} | {spans.frames:,} | {spans.bytes:,} | {percentiles} "
                f"| {_number(got.carried_mbit_s, 0)} | {_number(rate, 0)} | {_number(got.floor_ms, 2)} "
                f"| {_number(got.over_floor, 2)} | {paced} |"
            )
    return rows


def transport_table(hops: Sequence[HopSpans]) -> list[str]:
    """The Markdown table of each hop's transport as its sender saw it (`HopTransport`): RTTs to the hundredth of a ms,
    rates to the tenth of a Mbit/s, the lost packets with the lost PLPMTUD probes among them in brackets, and n/a for a
    figure there was none of. A hop whose sender's record couldn't be read, which the hop into the sender names, or
    holds no counters line, gets one row saying which."""
    columns = ["hop", "lines", "RTT open / p50 / max (ms)", "cwnd p50 (B)", "bandwidth estimate p50 (Mbit/s)"]
    columns += ["pacing p50 (Mbit/s)", "congestion events", "lost (probes) / sent packets", "black holes", "MTU (B)"]
    rows = [f"| {' | '.join(columns)} |", f"|{'---|' * len(columns)}"]
    unread = {hop.receiver: hop.unread for hop in hops}
    for hop in hops:
        got = hop.transport
        if got is None:
            why = unread.get(hop.sender)
            lines, said = ("0", "no counters lines") if why is None else ("n/a", f"record unread: {why}")
            rows.append(f"| {hop.sender} to {hop.receiver} | {lines} | {said} |{' n/a |' * 7}")
            continue
        rtts_ms = " / ".join(_number(ms, 2) for ms in (got.rtt_open_ms, got.rtt_p50_ms, got.rtt_max_ms))
        rows.append(
            f"| {hop.sender} to {hop.receiver} | {got.lines:,} | {rtts_ms} | {_number(got.cwnd_p50_bytes, 0)} "
            f"| {_number(got.bandwidth_p50_mbit_s, 1)} | {_number(got.pacing_p50_mbit_s, 1)} "
            f"| {got.congestion_events:,} | {got.lost_packets:,} ({got.lost_probes:,}) / {got.sent_packets:,} "
            f"| {got.black_holes:,} | {got.mtu_bytes:,} |"
        )
    return rows


def main(argv: Sequence[str]) -> int:
    """Print a probe ring's spans beside a placement's probed rates, then each hop's transport."""
    parser = argparse.ArgumentParser(
        prog="python -m pluralis.cli.probe_spans",
        description="Print each hop's frame receive spans beside its probed rate, then its transport.",
    )
    parser.add_argument("spans", type=Path, help=f"the probe ring's {SPANS_FILE}, beside its records")
    parser.add_argument(
        "--place-dir",
        type=Path,
        required=True,
        help=f"the placement run's folder ({PLACE_COMMAND})",
    )
    args = parser.parse_args(argv)
    hops = msgspec.json.decode(args.spans.read_bytes(), type=list[HopSpans])
    sys.stdout.write("\n".join([*table(hops, probed_rates(args.place_dir)), "", *transport_table(hops)]) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
