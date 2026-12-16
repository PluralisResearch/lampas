"""Measures of a kept ring's hops on the ring link's own port, each hop both ways, and their verdict against the
shape the session's links run at (`link_shape`): the operator's half of `tools/ring-run links` (`ring_links`).

A hop's round trip is its median TCP connect from its source box, timed twice in one pass: to the destination's probe
port, which no shape touches, and to its ring link's port, so the delay a shape adds is the difference of two measures
taken minutes apart at most and never read against the search's hours-old median. Both are placement's gate pointed at
a port (`network.gate`), whose own verdict against a qualified median isn't read. A hop's rate is iperf3's TCP run to
a one-off server on the destination's ring link port, through the survey's tool on the boxes (`placement.survey_box`),
at each of STREAMS: one stream, the rate one link's flow reaches, and four, which a shape holds to the same rate when
it caps the link and not each flow. The hops run in the survey's rotations (`survey.rotations`), the ring's direction
and then its reverse, so every box sends to one peer and takes from one at a time and no two measures share a link's
direction; both directions of one link are never loaded at once, since each one's acknowledgements would wait in the
other's queue.

A ring with no shape on has its round trips timed and no iperf3 run unless the measure's terms ask for the rates:
a run at an unshaped link's own rate carries tens of GB a hop, 1.2 TB over an 11-box ring of 23 Gbit/s links, which
a ring's provider may bill, while a shape bounds a run at its rate.

The ring link's port must be free, so the commands that measure hold the session's folder, as a part does, and no
part's stages run meanwhile. Precedent: `survey.ring`, whose server-first pairing and rotations this keeps. Left out:
its datagram rounds, which pace at rates past any shape a ring is asked to run at.
"""

import itertools
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from typing import Final

import msgspec

from pluralis.cli.link_shape import Shape, rate_problem, round_trip_problem, stream_count
from pluralis.cli.placement import network, survey
from pluralis.cli.placement.faults import NEVER_UP
from pluralis.cli.placement.messages import Bulk, Served
from pluralis.cli.placement.network import READY_S, SLACK_S, Node, ask, came_up
from pluralis.cli.placement.records import GateHop
from pluralis.cli.stops import Threads

# why: one stream and four, as the ring survey measures a hop (`survey.STREAMS`)
STREAMS: Final = survey.STREAMS
# units: connects a hop's round trip is the median of, on each port, 0.2 s apart (`network.GATE_PAUSE_S`)
CONNECTS: Final = 20
# units: boxes of the smallest ring, whose one link's two directions are one pass of connects and one rotation
PAIR: Final = 2

type Pair = tuple[str, str]
type LeftS = Callable[[], float]


@dataclass(frozen=True, slots=True, kw_only=True)
class Terms:
    """What a measure takes of each hop: `connects` connects to each port, and an iperf3 run of `iperf_s` seconds
    after `omit_s` omitted at each of STREAMS, which a ring with no shape on gets only with `rates`."""

    connects: int
    iperf_s: float
    omit_s: float
    rates: bool = False


class BulkRun(msgspec.Struct, frozen=True, kw_only=True):
    """One iperf3 run over a hop at `streams` streams: why it was refused, None when it ran, and then the rates its
    sender and its receiver counted in Mbit/s and the sender's retransmits, None where the kernel counts none."""

    streams: int
    refused: str | None = None
    sent_mbit_s: float | None = None
    received_mbit_s: float | None = None
    retransmits: int | None = None


class Hop(msgspec.Struct, frozen=True, kw_only=True):
    """One directed hop of the ring as a measure found it: the median connect round trip in ms to the destination's
    probe port, unshaped, and to its ring link's port, each None when no connect crossed, with the connects that
    failed there and why either pass was refused; its iperf3 runs; and why it doesn't run as the shape asks, empty
    when it does or when no shape is on."""

    src: str
    dst: str
    unshaped_ms: float | None
    median_ms: float | None
    failed: int
    refused: str | None
    bulk: list[BulkRun]
    problems: list[str]


class Measured(msgspec.Struct, frozen=True, kw_only=True):
    """A measure's record in the session's folder: when it ran, the shape it judged the hops against, None for none,
    its terms, why each box couldn't be prepared, None for one that was, every directed hop, and whether each ran as
    the shape asks and every measure came back."""

    utc: str
    shape: Shape | None
    connects: int
    iperf_s: float
    omit_s: float
    prepared: dict[str, str | None]
    hops: list[Hop]
    passed: bool


def link_nodes(nodes: Mapping[str, Node], links: Mapping[str, tuple[str, int, int]]) -> dict[str, Node]:
    """Each ring box's node with its ring link in its probe port's place: the address its peers dial, the port its
    stage binds and the host port mapped to that, as `links` gives them by box, so placement's gate and the bulk runs
    here reach the link's port as they reach a probe's."""
    return {
        name: replace(nodes[name], ip=address, probe_port=inner, probe_public=public)
        for name, (address, inner, public) in links.items()
    }


def round_trips(
    nodes: Mapping[str, Node], order: Sequence[str], *, connects: int, logs: Path, left_s: LeftS
) -> dict[Pair, GateHop]:
    """Every hop of the ring `order` and its reverse, each timed from its source box by `connects` connects to the
    destination's probe port as `nodes` names it (`network.gate`), by directed pair; a ring of two boxes has both its
    directions in one pass."""
    unjudged = dict.fromkeys(itertools.permutations(order, 2), 0.0)
    passes = [("forward", list(order))] + ([("reverse", list(reversed(order)))] if len(order) > PAIR else [])
    found: dict[Pair, GateHop] = {}
    for name, ring in passes:
        gated = network.gate(nodes, ring, unjudged, connects=connects, logs=logs / name, left_s=left_s)
        found |= {(hop.src, hop.dst): hop for hop in gated}
    return found


def bulk(nodes: Mapping[str, Node], terms: Terms, logs: Path, left_s: LeftS, streams: int, pair: Pair) -> BulkRun:
    """One iperf3 run of `streams` streams over the hop `pair`, from its source's box to a one-off server on its
    destination's probe port as `nodes` names it, the server up before the client starts and neither past the
    rental's deadline; refused, with why, when the server never came up, either call was refused, the client ran
    another count of streams or the server didn't end its test cleanly."""
    src, dst = pair
    sink, life_s = nodes[dst], terms.iperf_s + terms.omit_s + READY_S + SLACK_S
    serve = f"python3 {survey.TOOL} iperf-serve --port {sink.probe_port} --seconds {life_s:g}"
    run = (
        f"python3 {survey.TOOL} iperf {sink.ip} {sink.probe_public} --streams {streams} --seconds {terms.iperf_s:g} "
        f"--omit-s {terms.omit_s:g}"
    )
    stem = logs / f"{src}-{dst}-iperf{streams}"
    serve_log, send_log = stem.with_name(f"{stem.name}-serve.log"), stem.with_name(f"{stem.name}-send.log")

    def bound(seconds: float) -> float:
        return min(seconds, max(left_s(), 0.0))

    def asked(message: Bulk) -> str | None:
        return None if message.streams == streams else f"{message.streams} streams, not the {streams} asked"

    with Threads(1) as pool:
        serving = pool.submit(ask, sink.box, serve, Served, timeout_s=bound(life_s + SLACK_S), log=serve_log)
        if not came_up(serve_log, READY_S, serving):
            return BulkRun(streams=streams, refused=f"{NEVER_UP}: {serving.result()}")
        sent = ask(nodes[src].box, run, Bulk, timeout_s=bound(life_s), log=send_log, check=asked)
        served = serving.result()
    if isinstance(sent, str):
        return BulkRun(streams=streams, refused=f"the client was refused: {sent}")
    if isinstance(served, str) or not served.served:
        why = served if isinstance(served, str) else "it did not end its test cleanly"
        return BulkRun(streams=streams, refused=f"the server was refused: {why}")
    return BulkRun(
        streams=streams,
        sent_mbit_s=sent.sent_mbit_s,
        received_mbit_s=sent.received_mbit_s,
        retransmits=sent.retransmits,
    )


def problems(
    shape: Shape | None, unshaped: GateHop, shaped: GateHop, runs: Sequence[BulkRun], *, omit_s: float
) -> list[str]:
    """Why a hop doesn't run as `shape` asks, from its connects to the unshaped port and to the link's port and its
    iperf3 runs, each with its first `omit_s` seconds left out: each measure that was refused or lost a connect,
    whatever the shape, and under a shape a round trip or a rate outside its band (`link_shape.round_trip_problem`,
    `rate_problem`, each rate's floor taken over the hop's unshaped round trip plus twice the shape's delay, named when
    slow start outlasts the omitted seconds and not judged where no connect crossed the unshaped port); empty when it
    runs as asked."""
    passes = (("probe", unshaped), ("link", shaped))
    found = [f"its connects to the {port} port were refused: {hop.refused}" for port, hop in passes if hop.refused]
    found += [
        f"{hop.failed} of its {hop.connects} connects to the {port} port failed"
        for port, hop in passes
        if hop.refused is None and hop.failed
    ]
    found += [f"iperf3 at {stream_count(run.streams)} was refused: {run.refused}" for run in runs if run.refused]
    if shape is None:
        return found
    if unshaped.median_ms is not None and shaped.refused is None:
        found += [why] if (why := round_trip_problem(shape, unshaped.median_ms, shaped.median_ms)) else []
    round_trip_ms = None if unshaped.median_ms is None else unshaped.median_ms + 2 * shape.delay_ms
    for run in runs:
        if run.sent_mbit_s is not None and run.received_mbit_s is not None:
            why = rate_problem(shape, run.streams, round_trip_ms, omit_s, run.sent_mbit_s, run.received_mbit_s)
            found += [why] if why else []
    return found


def measured(
    probes: Mapping[str, Node],
    links: Mapping[str, Node],
    order: Sequence[str],
    shape: Shape | None,
    *,
    terms: Terms,
    logs: Path,
    left_s: LeftS,
) -> tuple[dict[str, str | None], list[Hop]]:
    """Every directed hop of the ring `order` measured and judged against `shape`: each hop's connects to its
    destination's probe port (`probes`) and to its ring link's port (`links`), both ports at once, then, under a
    shape or when the terms ask for the rates, the survey's tool copied to each box and iperf3 installed where it has
    none (`survey.prepare`) and the iperf3 runs to the link's port in the ring's direction and its reverse, a
    rotation's hops at once. Why each box couldn't be prepared, None for each when no run was asked, and the hops,
    the ring's direction first; a hop with an end not prepared has its iperf3 runs refused and its connects still
    timed."""
    bulked = shape is not None or terms.rates
    prepared: dict[str, str | None] = dict.fromkeys(order)
    if bulked:
        prepared = survey.prepare(links, order, survey.IPERF3, logs=logs / "prepare", left_s=left_s)
    # why: the two ports' connects share no listener and carry a few packets, so they are timed at once
    with Threads(2) as pool:
        timed = partial(round_trips, order=order, connects=terms.connects, left_s=left_s)
        plain = pool.submit(timed, probes, logs=logs / "probe-port")
        shaped = timed(links, logs=logs / "link-port")
        unshaped = plain.result()
    rotations = survey.rotations(order, (1, len(order) - 1))
    # why: two boxes' one rotation holds both directions of their one link, which are never loaded at once
    if len(order) == PAIR:
        rotations = [[pair] for pair in rotations[0]]
    hops: list[Hop] = []
    for rotation in rotations:
        runs: dict[Pair, list[BulkRun]] = {pair: [] for pair in rotation}
        if bulked:
            runs = _bulked(links, rotation, prepared, terms, logs, left_s)
        for pair in rotation:
            src, dst = pair
            hops.append(
                Hop(
                    src=src,
                    dst=dst,
                    unshaped_ms=unshaped[pair].median_ms,
                    median_ms=shaped[pair].median_ms,
                    failed=shaped[pair].failed,
                    refused=shaped[pair].refused,
                    bulk=runs[pair],
                    problems=problems(shape, unshaped[pair], shaped[pair], runs[pair], omit_s=terms.omit_s),
                )
            )
    return prepared, hops


def _bulked(
    links: Mapping[str, Node],
    rotation: Sequence[Pair],
    prepared: Mapping[str, str | None],
    terms: Terms,
    logs: Path,
    left_s: LeftS,
) -> dict[Pair, list[BulkRun]]:
    """One rotation's iperf3 runs by hop, at each of STREAMS in turn, the rotation's hops at once; a hop with an end
    that wasn't prepared has each run refused with why."""
    ready = [pair for pair in rotation if not any(prepared[name] for name in pair)]
    runs: dict[Pair, list[BulkRun]] = {
        (src, dst): [
            BulkRun(streams=streams, refused=f"{name} was not prepared: {prepared[name]}")
            for streams in STREAMS
            for name in (src, dst)
            if prepared[name]
        ]
        for src, dst in rotation
    }
    for streams in STREAMS:
        with Threads(max(1, len(ready))) as pool:
            ran = pool.map(partial(bulk, links, terms, logs / "bulk", left_s, streams), ready)
            for pair, run in zip(ready, ran, strict=True):
                runs[pair].append(run)
    return runs


def line(hop: Hop, shape: Shape | None) -> str:
    """A hop's line for the operator: its round trip on the link's port beside its unshaped one, the rates each
    iperf3 run's sender and receiver counted, and whether it runs as the shape asks, with why when it doesn't."""
    trip = "no round trip" if hop.median_ms is None else f"round trip {hop.median_ms:.2f} ms"
    plain = "" if hop.unshaped_ms is None else f" ({hop.unshaped_ms:.2f} unshaped)"
    rates = ", ".join(
        f"{run.sent_mbit_s:g} sent and {run.received_mbit_s:g} received Mbit/s at {stream_count(run.streams)}"
        for run in hop.bulk
        if run.sent_mbit_s is not None and run.received_mbit_s is not None
    )
    verdict = "; ".join(hop.problems) if hop.problems else "measured" if shape is None else "as shaped"
    # why: a ring with no shape on is asked for no rate unless the measure's terms say so, so its line names none
    carried = f", {rates or 'no rate'}" if hop.bulk else ""
    return f"{hop.src}->{hop.dst}: {trip}{plain}{carried}: {verdict}"
