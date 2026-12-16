"""Ring placement's survey (`place survey`, `survey_step`) and its operator's half: measures taken from the boxes
themselves and kept in the survey's records (`placement.survey_records`), of which `choose` reads each ring hop's
one-stream rate (`placement.edges.own_readings`). `--light` runs over every pair of checked candidates, both ways:
ICMP echoes to the other's public address and the don't-fragment sweep of the path MTU (`light`). `--ring` runs over
the chosen ring's hops, both ways: iperf3's TCP rate at each of STREAMS, then rounds of sequence-numbered UDP datagrams
at a frame's size, paced at noq's floor rate and at a share of the hop's one-stream rate, which count the datagrams
lost, reordered and duplicated (`ring`). The box's half (`placement.survey_box`) is copied to each box first, with ping
or iperf3 installed where the box has none (`prepare`).

In each rotation (`rotations`) every box sends to one peer and takes from one, so no two measures share a box's link
in one direction. A rotation's pairs run at once, each measure in step across them, and a hop's server or receiver is
up before its sender starts. Every call takes at most the time left before the rental's deadline, and none starts once
it has passed.

Precedent: the latency studies' ICMP, path MTU and iperf3 runs, and `placement.network.bursts`' receiver-first order.
Changed: the bursts' host-disjoint batches become rotations, which keep one sender a box and finish n boxes' ordered
pairs in n - 1 rounds; and the datagrams carry sequence numbers, so loss, reordering and duplicates are counted per
datagram at the frames' size and rate, not inferred from a TCP frame's delivery time.
"""

import argparse
import math
import statistics
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Final

from pluralis.cli.box import COPY_TIMEOUT_S, Box
from pluralis.cli.lines import say
from pluralis.cli.placement import faults, probe, readings, records, release, sites, survey_box, survey_records
from pluralis.cli.placement.faults import NEVER_UP
from pluralis.cli.placement.messages import (
    Bulk,
    Check,
    DatagramsReceived,
    DatagramsSent,
    Echoed,
    Message,
    PathMtu,
    Served,
    failed,
)
from pluralis.cli.placement.network import INSTALL_S, READY_S, SLACK_S, Node, ask, came_up
from pluralis.cli.provision import EXIT_BOX_LEFT, EXIT_FAIL, EXIT_PASS, UBUNTU_ARCHIVE, checked_key, found_cli
from pluralis.cli.stops import Threads
from pluralis.cli.vast import LIST_PAUSE_S

TOOL: Final = "place-survey.py"
# why: iperf3 at one stream, the rate one QUIC link's flow can reach, and at four, the path's capacity past one flow's
# window
STREAMS: Final = (1, 4)
# why: QUIC's own bytes in each datagram, a short header, the AEAD tag and a STREAM frame's header, about 42, so a
# frame of F bytes takes ceil(F / (datagram - QUIC_OVERHEAD_B)) datagrams, as the transport sends it
QUIC_OVERHEAD_B: Final = 42
# units: seconds ping waits for the reply to the echo it sent last
ECHO_WAIT_S: Final = 1.0
# units: bytes, IPv4's smallest MTU (RFC 791), so no sweep asks ping for a payload under nothing
MTU_FLOOR_B: Final = 68
# why: each echo's payload, ping's default, a 64 B ICMP message; each sweep size's tries, so a size fails only when
# all three echoes are lost
ECHO_BYTES: Final = 56
SWEEP_TRIES: Final = 3
# why: each datagram at QUIC's 1,200 B floor (RFC 9000, section 14); the rounds paced at stock noq 1.4.0's floor rate,
# under which its pacer never sends, and at SHARE of the hop's one-stream iperf3 rate, at most MOST_MBIT_S, which
# bracket the rates a link's pacer reaches on these paths
DATAGRAM_BYTES: Final = 1200
FLOOR_MBIT_S: Final = 266.0
SHARE: Final = 0.8
MOST_MBIT_S: Final = 1000.0

type LeftS = Callable[[], float]


def _install(program: str, package: str) -> str:
    """The shell line that installs `package` where the box has no `program`."""
    return (
        f"command -v {program} >/dev/null 2>&1 || {{ {UBUNTU_ARCHIVE}; apt-get update -qq && "
        f"DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends {package} >/dev/null; }}"
    )


PING: Final = _install("ping", "iputils-ping")
IPERF3: Final = _install("iperf3", "iperf3")


@dataclass(frozen=True, slots=True, kw_only=True)
class LightTerms:
    """What `--light` measures each pair with: `echoes` ICMP echoes of `payload` bytes `interval_s` apart, and the
    sweep of IPv4 packet sizes from `low` to `high` bytes, `tries` echoes a size."""

    echoes: int
    interval_s: float
    payload: int
    low: int
    high: int
    tries: int


@dataclass(frozen=True, slots=True, kw_only=True)
class RingTerms:
    """What `--ring` measures each hop with: iperf3 for `iperf_s` seconds after `omit_s` omitted, at each of STREAMS;
    then `rounds` rounds `period_s` apart, each a `frame_bytes` frame as datagrams of `datagram_bytes`, paced at
    `floor_mbit_s` and at `share` of the hop's one-stream rate, at most `most_mbit_s`."""

    iperf_s: float
    omit_s: float
    frame_bytes: int
    datagram_bytes: int
    rounds: int
    period_s: float
    floor_mbit_s: float
    share: float
    most_mbit_s: float

    @property
    def datagrams(self) -> int:
        """The datagrams a round's frame takes."""
        return math.ceil(self.frame_bytes / (self.datagram_bytes - QUIC_OVERHEAD_B))

    def rates(self, one_stream: Bulk | None) -> list[float | None]:
        """The rates in Mbit/s the datagrams are paced at: the floor, then `share` of the one-stream rate received, at
        most `most_mbit_s`, None where no one-stream rate came back or it was zero."""
        rate = None if one_stream is None else min(self.most_mbit_s, self.share * one_stream.received_mbit_s)
        return [self.floor_mbit_s, round(rate, 1) if rate else None]


def rotations(order: Sequence[str], shifts: Iterable[int]) -> list[list[tuple[str, str]]]:
    """For each shift k, the directed pairs (order[i], order[i + k mod n]), each pair once over all shifts: in a
    rotation every name sends to one peer and takes from one. Shifts 1 to n - 1 give every ordered pair; shifts 1 and
    n - 1 give a ring's hops in its direction and back."""
    seen: set[tuple[str, str]] = set()
    rounds: list[list[tuple[str, str]]] = []
    for shift in shifts:
        pairs = [(name, order[(index + shift) % len(order)]) for index, name in enumerate(order)]
        if fresh := [pair for pair in pairs if pair[0] != pair[1] and pair not in seen]:
            seen.update(fresh)
            rounds.append(fresh)
    return rounds


def _bound(bound_s: float, left_s: LeftS) -> float:
    """A call's time: its own bound, or the time left before the rental's deadline when that is shorter."""
    return min(bound_s, max(left_s(), 0.0))


def _at_once[T](pairs: Sequence[tuple[str, str]], measure: Callable[[str, str], T]) -> list[T]:
    """`measure` over a rotation's pairs at once, in their order."""
    with Threads(max(1, len(pairs))) as pool:
        return list(pool.map(measure, [a for a, _ in pairs], [b for _, b in pairs]))


# why: why a box couldn't be prepared once every try of the copy of the box's half failed, as a lost link fails scp too
COPY_FAILED: Final = "the copy of the survey tool failed"


def _installing(why: str) -> str:
    """Why a box couldn't be prepared once its install was refused, `why` as `messages.failed` reads its call."""
    return f"installing its tools was refused: {why}"


# why: the reasons `prepare` gives that only suspect their box: a failed copy, or an install whose call got no answer
UNANSWERED_PREPARES: Final = frozenset({COPY_FAILED, *(_installing(why) for why in faults.UNANSWERED)})


def prepare(
    nodes: Mapping[str, Node], names: Sequence[str], install: str, *, logs: Path, left_s: LeftS
) -> dict[str, str | None]:
    """Copy the box's half to each named box and run `install` there, the boxes at once: why each box couldn't be
    prepared, None for one that was, an install's call read as `ask` reads one (`messages.failed`), so a session the
    box's end closed is told from a call that got no answer."""
    logs.mkdir(parents=True, exist_ok=True)

    def one(name: str) -> str | None:
        box, log = nodes[name].box, logs / f"{name}-install.log"
        if box.send(Path(survey_box.__file__), TOOL, timeout_s=_bound(COPY_TIMEOUT_S, left_s)) != 0:
            return COPY_FAILED
        if (status := box.ssh(install, timeout_s=_bound(INSTALL_S, left_s), log=log)) == 0:
            return None
        return _installing(failed(status, log.read_text(encoding="utf-8", errors="replace") if log.is_file() else ""))

    with Threads(max(1, len(names))) as pool:
        return dict(zip(names, pool.map(one, names), strict=True))


def rtt(samples: Sequence[float]) -> survey_records.Rtt | None:
    """The round trips' summary, None with no sample."""
    if not samples:
        return None
    rank = list(samples)
    return survey_records.Rtt(
        p50=probe.percentile(rank, 0.5),
        p90=probe.percentile(rank, 0.9),
        p99=probe.percentile(rank, 0.99),
        p999=probe.percentile(rank, 0.999),
        mean=round(statistics.fmean(rank), 3),
    )


def _echo_pair(
    where: tuple[str, str, str, int], echoed: Echoed | str, swept: PathMtu | str
) -> survey_records.EchoPair:
    """A pair's record from its echoes and its sweep, each the message or why it was refused."""
    src, dst, target, number = where
    echoes = echoed if isinstance(echoed, Echoed) else None
    sweep = swept if isinstance(swept, PathMtu) else None
    return survey_records.EchoPair(
        src=src,
        dst=dst,
        target=target,
        round=number,
        refused=echoed if isinstance(echoed, str) else None,
        echoes=echoes,
        lost=echoes.sent - len(echoes.rtt_ms) if echoes else None,
        rtt=rtt(echoes.rtt_ms) if echoes else None,
        sweep_refused=swept if isinstance(swept, str) else None,
        sweep=sweep,
        mtu_bytes=max(sweep.passed, default=None) if sweep else None,
    )


def sweep_asked(low: int, high: int) -> Check[PathMtu]:
    """A path MTU sweep's check against the sizes asked, as `survey_box.sweep` tries them: its smallest size is `low`,
    none is above `high`, and with none failed its largest passed is `high`."""

    def check(message: PathMtu) -> str | None:
        sizes = [*message.passed, *message.failed]
        if min(sizes) != low or max(sizes) > high:
            return f"sizes {min(sizes)} to {max(sizes)} B, not from the {low} to {high} B asked"
        if not message.failed and max(message.passed) != high:
            return f"no size failed, but the largest passed, {max(message.passed)} B, is under the {high} B asked"
        return None

    return check


def light(
    nodes: Mapping[str, Node], *, terms: LightTerms, logs: Path, left_s: LeftS
) -> tuple[dict[str, str | None], list[survey_records.EchoPair]]:
    """Every ordered pair of `nodes`, in rotations: from the source's box, `terms.echoes` ICMP echoes to the
    destination's public address, then the don't-fragment sweep of the path MTU. Why each box couldn't be prepared,
    and each pair's measures, a refused one with why."""
    names = sorted(nodes)
    prepared = prepare(nodes, names, PING, logs=logs, left_s=left_s)
    echo_s = terms.echoes * terms.interval_s + ECHO_WAIT_S + SLACK_S
    sizes = 2 + math.ceil(math.log2(max(2, terms.high - terms.low)))
    sweep_s = sizes * (terms.tries * survey_box.SWEEP_INTERVAL_S + ECHO_WAIT_S) + SLACK_S

    def sent_all(message: Echoed) -> str | None:
        return None if message.sent == terms.echoes else f"{message.sent} echoes sent of {terms.echoes}"

    def measure(number: int, src: str, dst: str) -> survey_records.EchoPair:
        box, where = nodes[src].box, (src, dst, nodes[dst].ip, number)
        if prepared[src] is not None:
            return _echo_pair(where, why := f"{src} was not prepared: {prepared[src]}", why)
        echoes = (
            f"python3 {TOOL} echoes {where[2]} --count {terms.echoes} --interval-s {terms.interval_s:g} "
            f"--bytes {terms.payload} --wait-s {ECHO_WAIT_S:g}"
        )
        sweep = (
            f"python3 {TOOL} mtu {where[2]} --low {terms.low} --high {terms.high} --tries {terms.tries} "
            f"--wait-s {ECHO_WAIT_S:g}"
        )
        echo_log, sweep_log = logs / f"{src}-{dst}-echoes.log", logs / f"{src}-{dst}-mtu.log"
        echoed = ask(box, echoes, Echoed, timeout_s=_bound(echo_s, left_s), log=echo_log, check=sent_all)
        swept = ask(
            box,
            sweep,
            PathMtu,
            timeout_s=_bound(sweep_s, left_s),
            log=sweep_log,
            check=sweep_asked(terms.low, terms.high),
        )
        return _echo_pair(where, echoed, swept)

    pairs: list[survey_records.EchoPair] = []
    for number, rotation in enumerate(rotations(names, range(1, len(names))), start=1):
        pairs += _at_once(rotation, partial(measure, number))
    return prepared, pairs


def _paired[R: Message, S: Message](
    send: tuple[Box, str, type[R]],
    serve: tuple[Box, str, type[S]],
    *,
    life_s: float,
    stem: Path,
    left_s: LeftS,
    check: Check[R] | None = None,
) -> tuple[R | str, S | str]:
    """The sender's message once the server on the other box is up, and the server's, each the message or why it was
    refused, logged beside `stem`; the server lives `life_s` at most, and neither runs past the rental's deadline."""
    sink, serve_command, serve_kind = serve
    source, send_command, send_kind = send
    serve_log, send_log = stem.with_name(f"{stem.name}-serve.log"), stem.with_name(f"{stem.name}-send.log")
    with Threads(1) as pool:
        serving = pool.submit(
            ask, sink, serve_command, serve_kind, timeout_s=_bound(life_s + SLACK_S, left_s), log=serve_log
        )
        if not came_up(serve_log, READY_S, serving):
            return NEVER_UP, serving.result()
        sent = ask(source, send_command, send_kind, timeout_s=_bound(life_s, left_s), log=send_log, check=check)
        return sent, serving.result()


@dataclass(frozen=True, slots=True, kw_only=True)
class _Hops:
    """What every measure of a ring's hops reads: the nodes, each box's UDP port as its candidate's QUIC port, the
    (inner, mapped) pair the ring's link binds, why each box couldn't be prepared, the terms, the logs' folder and the
    time left before the rental's deadline."""

    nodes: Mapping[str, Node]
    udp: Mapping[str, tuple[int, int] | None]
    prepared: Mapping[str, str | None]
    terms: RingTerms
    logs: Path
    left_s: LeftS

    def idle(self, src: str, dst: str) -> str | None:
        """Why the hop can't be measured, an end not prepared; None when both were."""
        return next(
            (f"{name} was not prepared: {self.prepared[name]}" for name in (src, dst) if self.prepared[name]), None
        )

    def iperf(self, streams: int, src: str, dst: str) -> survey_records.IperfRun:
        """One iperf3 run of `streams` streams from `src`'s box to a one-off server on `dst`'s mapped TCP port."""
        if why := self.idle(src, dst):
            return survey_records.IperfRun(streams=streams, refused=why, bulk=None)
        sink, terms = self.nodes[dst], self.terms
        life_s = terms.iperf_s + terms.omit_s + READY_S + SLACK_S
        serve = f"python3 {TOOL} iperf-serve --port {sink.burst_port} --seconds {life_s:g}"
        run = (
            f"python3 {TOOL} iperf {sink.ip} {sink.burst_public} --streams {streams} --seconds {terms.iperf_s:g} "
            f"--omit-s {terms.omit_s:g}"
        )

        def asked(message: Bulk) -> str | None:
            return None if message.streams == streams else f"{message.streams} streams, not the {streams} asked"

        measured, served = _paired(
            (self.nodes[src].box, run, Bulk),
            (sink.box, serve, Served),
            life_s=life_s,
            stem=self.logs / f"{src}-{dst}-iperf{streams}",
            left_s=self.left_s,
            check=asked,
        )
        if isinstance(measured, str) or isinstance(served, str) or not served.served:
            client = measured if isinstance(measured, str) else None
            server = (
                served if isinstance(served, str) else None if served.served else "it did not end its test cleanly"
            )
            on, suspected = faults.hop_end(src, dst, client, server)
            refused = f"the client was refused: {client}" if client else f"the server was refused: {server}"
            return survey_records.IperfRun(streams=streams, refused=refused, on=on, suspected=suspected, bulk=None)
        return survey_records.IperfRun(streams=streams, refused=None, bulk=measured)

    def datagrams(
        self, rates: Mapping[tuple[str, str], list[float | None]], arm: int, src: str, dst: str
    ) -> survey_records.DatagramRun:
        """`terms.rounds` rounds of datagrams from `src`'s box to a receiver on `dst`'s mapped UDP port, paced at the
        hop's rate `arm`; refused before any call with an end not prepared, no rate or no mapped port."""
        mbit_s, ports, terms = rates[src, dst][arm], self.udp.get(dst), self.terms
        why = self.idle(src, dst) or (
            "no one-stream iperf3 rate to pace at"
            if mbit_s is None
            else f"the provider maps no UDP port on {dst}"
            if ports is None
            else None
        )
        if why is not None or mbit_s is None or ports is None:
            return survey_records.DatagramRun(mbit_s=mbit_s, refused=why, sender=None, receiver=None, lost=None)
        source, sink = self.nodes[src], self.nodes[dst]
        life_s = terms.rounds * terms.period_s + READY_S + SLACK_S
        expected, shape = terms.rounds * terms.datagrams, f"--rounds {terms.rounds} --datagrams {terms.datagrams}"
        receive = f"python3 {TOOL} udp-recv --port {ports[0]} --peer {source.ip} {shape} --seconds {life_s:g}"
        send = (
            f"python3 {TOOL} udp-send {sink.ip} {ports[1]} {shape} --datagram-bytes {terms.datagram_bytes} "
            f"--period-s {terms.period_s:g} --mbit-s {mbit_s:g}"
        )

        def sent_all(message: DatagramsSent) -> str | None:
            return None if message.sent == expected else f"{message.sent} datagrams sent of {expected}"

        sent, received = _paired(
            (source.box, send, DatagramsSent),
            (sink.box, receive, DatagramsReceived),
            life_s=life_s,
            stem=self.logs / f"{src}-{dst}-udp{arm}",
            left_s=self.left_s,
            check=sent_all,
        )
        if isinstance(sent, str) or isinstance(received, str) or received.expected != expected:
            sender = sent if isinstance(sent, str) else None
            receiver = (
                received
                if isinstance(received, str)
                else None
                if received.expected == expected
                else f"it expected {received.expected} datagrams, not {expected}"
            )
            on, suspected = faults.hop_end(src, dst, sender, receiver)
            return survey_records.DatagramRun(
                mbit_s=mbit_s,
                refused=f"the sender was refused: {sender}" if sender else f"the receiver was refused: {receiver}",
                on=on,
                suspected=suspected,
                sender=None if isinstance(sent, str) else sent,
                receiver=None,
                lost=None,
            )
        lost = received.expected - received.received
        return survey_records.DatagramRun(mbit_s=mbit_s, refused=None, sender=sent, receiver=received, lost=lost)


def ring(
    nodes: Mapping[str, Node],
    order: Sequence[str],
    udp: Mapping[str, tuple[int, int] | None],
    *,
    terms: RingTerms,
    logs: Path,
    left_s: LeftS,
) -> tuple[dict[str, str | None], list[survey_records.SurveyHop]]:
    """The ring `order`'s hops in its direction and back, a rotation each: iperf3 at each of STREAMS, then the
    datagram rounds at each rate (`RingTerms.rates`), each measure over the rotation's hops at once. A box's UDP port
    is its candidate's QUIC port, `udp`'s (inner, mapped) pair. Why each box couldn't be prepared, and each hop's
    measures, a refused one with why."""
    prepared = prepare(nodes, order, IPERF3, logs=logs, left_s=left_s)
    measure = _Hops(nodes=nodes, udp=udp, prepared=prepared, terms=terms, logs=logs, left_s=left_s)
    hops: list[survey_records.SurveyHop] = []
    for number, rotation in enumerate(rotations(order, (1, len(order) - 1)), start=1):
        bulk = list(zip(*(_at_once(rotation, partial(measure.iperf, streams)) for streams in STREAMS), strict=True))
        rates = {pair: terms.rates(runs[0].bulk) for pair, runs in zip(rotation, bulk, strict=True)}
        arms = range(len(terms.rates(None)))
        sent = list(zip(*(_at_once(rotation, partial(measure.datagrams, rates, arm)) for arm in arms), strict=True))
        hops += [
            survey_records.SurveyHop(
                src=src, dst=dst, target=nodes[dst].ip, round=number, iperf=list(runs), datagrams=list(rounds)
            )
            for (src, dst), runs, rounds in zip(rotation, bulk, sent, strict=True)
        ]
    return prepared, hops


def problems(
    prepared: Mapping[str, str | None],
    measured: Sequence[survey_records.EchoPair] | Sequence[survey_records.SurveyHop],
) -> list[str]:
    """Why a survey failed: each box not prepared and each measure refused, one line each."""
    lines = [f"{name} was not prepared: {why}" for name, why in prepared.items() if why]
    for item in measured:
        hop = f"{item.src}->{item.dst}"
        if isinstance(item, survey_records.EchoPair):
            lines += [f"the echoes {hop} were refused: {item.refused}"] if item.refused else []
            lines += [f"the path MTU sweep {hop} was refused: {item.sweep_refused}"] if item.sweep_refused else []
        else:
            lines += [f"iperf3 {hop} at {r.streams} streams was refused: {r.refused}" for r in item.iperf if r.refused]
            lines += [
                f"the datagrams {hop} at {r.mbit_s} Mbit/s were refused: {r.refused}"
                for r in item.datagrams
                if r.refused
            ]
    return lines


def light_line(pair: survey_records.EchoPair) -> str:
    """A pair's line: its echoes' loss and round trips, and its path MTU, or why either was refused."""
    hop = f"{pair.src}->{pair.dst}"
    echoes = (
        f"echoes refused: {pair.refused}"
        if pair.echoes is None
        else f"{pair.lost} of {pair.echoes.sent} echoes lost, no reply"
        if pair.rtt is None
        else f"{pair.lost} of {pair.echoes.sent} echoes lost, RTT median {pair.rtt.p50} ms, p99 {pair.rtt.p99} ms"
    )
    mtu = (
        f"path MTU sweep refused: {pair.sweep_refused}"
        if pair.sweep is None
        else f"path MTU {pair.mtu_bytes} B"
        if pair.mtu_bytes is not None
        else f"no echo back at {min(pair.sweep.failed)} B, the sweep's smallest size"
    )
    return f"{hop}: {echoes}; {mtu}"


def ring_line(hop: survey_records.SurveyHop) -> str:
    """A hop's line: iperf3's rate received at each stream count, and each rate's datagrams lost, reordered and
    duplicated, or why each was refused."""
    bulk = [
        f"iperf3 at {run.streams} streams refused: {run.refused}"
        if run.bulk is None
        else f"iperf3 {run.bulk.received_mbit_s} Mbit/s at {run.streams} streams"
        for run in hop.iperf
    ]
    sent = [
        f"datagrams at {run.mbit_s} Mbit/s refused: {run.refused}"
        if run.receiver is None
        else f"datagrams at {run.mbit_s} Mbit/s: {run.lost} lost, {run.receiver.reordered} reordered, "
        f"{run.receiver.duplicates} duplicated of {run.receiver.expected}"
        for run in hop.datagrams
    ]
    return f"{hop.src}->{hop.dst}: {'; '.join([*bulk, *sent])}"


def survey_step(args: argparse.Namespace, *, pause_s: float = LIST_PAUSE_S) -> int:
    """`place survey`: `--light` over every pair of direct candidates or `--ring` over the chosen ring's hops, within
    the rental's deadline, kept under `surveys/` with the time and the mode; `--ring` is refused before the choice,
    before any box is reached. Each measure a line. A box the survey pins its fault on (`faults.of_survey`,
    `faults.pins`) over the boxes it measured, one its own box answered, its end closing the session among them, is
    released once the record is written (`release.refuse`, its listings `pause_s` apart), its refusal kept there, and
    one it doesn't, as a call that got no answer, which the survey doesn't try again, stays. `--ring` exits 1 when a
    box couldn't be prepared or a measure was refused, so
    the ring is chosen again from the boxes left; `--light` exits 1 on a refusal of a box that stays, and when the
    boxes left seat no ring (`sites.short_after`). It needs the vast key and CLI that release does before it reaches a
    box."""
    checked_key()
    run_dir = args.run_dir.resolve()
    reading = records.Reading(run_dir)
    found_cli((seed := readings.seed(reading)).vastai)
    nodes = readings.nodes(reading, seed)
    chosen = readings.chosen(reading, nodes) if args.ring else None
    left_s, mode, utc = readings.deadline(reading, seed).left_s, "ring" if args.ring else "light", readings.now()
    logs = readings.logs(run_dir, f"survey-{mode}")
    record: survey_records.SurveyLight | survey_records.SurveyRing
    if chosen is None:
        terms = LightTerms(
            echoes=args.echoes,
            interval_s=args.echo_interval_s,
            payload=ECHO_BYTES,
            low=args.mtu_low,
            high=args.mtu_high,
            tries=SWEEP_TRIES,
        )
        prepared, pairs = light(nodes, terms=terms, logs=logs, left_s=left_s)
        refused = faults.pins(faults.of_survey(prepared, pairs, lost_prepares=UNANSWERED_PREPARES), nodes)
        left = [name for name in nodes if name not in refused]
        stays = problems(
            {name: why for name, why in prepared.items() if name in left},
            [pair for pair in pairs if pair.src in left and pair.dst in left],
        )
        record = survey_records.SurveyLight(
            inputs=reading.inputs,
            problems=[*stays, *sites.short_after(seed, left, readings.checked_direct(run_dir))],
            utc=utc.isoformat(),
            echoes=terms.echoes,
            interval_s=terms.interval_s,
            payload_bytes=terms.payload,
            low_bytes=terms.low,
            high_bytes=terms.high,
            tries=terms.tries,
            prepared=prepared,
            pairs=pairs,
        )
        for pair in pairs:
            say(light_line(pair))
    else:
        rings = RingTerms(
            iperf_s=args.iperf_s,
            omit_s=args.omit_s,
            frame_bytes=args.frame_bytes or seed.verify_bytes,
            datagram_bytes=DATAGRAM_BYTES,
            rounds=args.rounds,
            period_s=args.period_s,
            floor_mbit_s=FLOOR_MBIT_S,
            share=SHARE,
            most_mbit_s=MOST_MBIT_S,
        )
        udp = {c.name: c.quic_port for c in seed.candidates}
        prepared, hops = ring(nodes, chosen.order, udp, terms=rings, logs=logs, left_s=left_s)
        refused = faults.pins(faults.of_survey(prepared, hops, lost_prepares=UNANSWERED_PREPARES), chosen.order)
        record = survey_records.SurveyRing(
            inputs=reading.inputs,
            problems=problems(prepared, hops),
            utc=utc.isoformat(),
            order=list(chosen.order),
            iperf_s=rings.iperf_s,
            omit_s=rings.omit_s,
            frame_bytes=rings.frame_bytes,
            datagram_bytes=rings.datagram_bytes,
            datagrams=rings.datagrams,
            rounds=rings.rounds,
            period_s=rings.period_s,
            prepared=prepared,
            hops=hops,
        )
        for hop in hops:
            say(ring_line(hop))
    records.write(run_dir, f"{survey_records.SURVEYS}/{utc.strftime(records.TRACE_STAMP)}-{mode}.json", record)
    say(f"problems: {record.problems}")
    if release.refuse(run_dir, seed, refused, pause_s=pause_s):
        return EXIT_BOX_LEFT
    return EXIT_FAIL if record.problems else EXIT_PASS
