"""Each hop's frame receive spans from a probe ring's records, beside the hop's probed rate (PROBE-6): records built
line by line from the kinds `records.rs` writes, each expected value worked out by hand."""

import dataclasses
from typing import Final

import pytest
from msgspec.structs import replace

from pluralis.cli.probe_spans import (
    HopSpans,
    HopTransport,
    Priority,
    Rated,
    Spans,
    hop_spans,
    rated,
    table,
    transport_table,
)
from pluralis.cli.probe_verdict import Counters, Line, Span, Stalled


def span(priority: Priority, round_number: int, size: int, span_us: int) -> Span:
    """A span line of a frame of `size` bytes whose bytes took `span_us` microseconds to arrive."""
    return Span(at_ms=round_number * 53, priority=priority, round=round_number, bytes=size, span_us=span_us)


# why: the body's ten decode frames out of order, 1 to 10 ms, and its two prefill frames, beside a line that isn't one
BODY: list[Line] = [
    *(
        span("decode", at, 197_225, us)
        for at, us in enumerate([7000, 2000, 9000, 1000, 5000, 10_000, 3000, 8000, 4000, 6000])
    ),
    span("prefill", 0, 262_776, 5000),
    span("prefill", 1, 262_776, 3000),
    Stalled(at_ms=900, direction="outbound", waited_ms=10_053),
]
# why: the head's two plan frames from the tail, 80 and 120 us
HEAD: list[Line] = [span("decode", 0, 364, 120), span("decode", 1, 364, 80)]


@pytest.mark.unit
@pytest.mark.assertion("PROBE-6")
def test_each_hop_takes_its_spans_from_its_receivers_record():
    """A hop's spans are its receiver's, by priority: the hop from b1 to b2 has the body's ten decode frames at a
    median of 5 ms by nearest rank, 9 at the 90th percentile and 10 at the 99th and largest, and its two prefill
    frames at 3, 5, 5 and 5; the closing hop from b3 to b1 has the head's two plan frames at 0.08, 0.12, 0.12 and 0.12
    and no prefill; and the hop into b3, whose record couldn't be read, has none and says why. A reader that took a
    hop's spans from its sender, mixed the priorities or took the spans unsorted would put the floor on the wrong hop
    or frame, and one that dropped the reason would show an unread hop as one that received nothing."""
    found = hop_spans(["b1", "b2", "b3"], [HEAD, BODY, "[Errno 2] No such file or directory"])

    assert found == [
        HopSpans(
            sender="b1",
            receiver="b2",
            decode=Spans(frames=10, bytes=197_225, p50_ms=5.0, p90_ms=9.0, p99_ms=10.0, max_ms=10.0),
            prefill=Spans(frames=2, bytes=262_776, p50_ms=3.0, p90_ms=5.0, p99_ms=5.0, max_ms=5.0),
            unread=None,
            transport=None,
        ),
        HopSpans(
            sender="b2",
            receiver="b3",
            decode=None,
            prefill=None,
            unread="[Errno 2] No such file or directory",
            transport=None,
        ),
        HopSpans(
            sender="b3",
            receiver="b1",
            decode=Spans(frames=2, bytes=364, p50_ms=0.08, p90_ms=0.12, p99_ms=0.12, max_ms=0.12),
            prefill=None,
            unread=None,
            transport=None,
        ),
    ]


def decode(p50_ms: float) -> Spans:
    """Flash's decode frame with a median span of `p50_ms`."""
    return Spans(frames=100, bytes=197_225, p50_ms=p50_ms, p90_ms=p50_ms, p99_ms=p50_ms, max_ms=p50_ms)


@pytest.mark.unit
@pytest.mark.assertion("PROBE-6")
@pytest.mark.parametrize(
    ("spans", "probed_mbit_s", "expected"),
    [
        # why: 1,577,800 bits over 4,000 us is 394.45 Mbit/s; at 800 Mbit/s the floor is 1,972.25 us, 2.028 times less
        pytest.param(
            decode(4.0),
            800.0,
            Rated(carried_mbit_s=394.45, floor_ms=1.97225, over_floor=2.0281, paced=True),
            id="paced",
        ),
        # why: at 266 Mbit/s the floor is 5,931.58 us, more than the 4 ms the median took
        pytest.param(
            decode(4.0),
            266.0,
            Rated(carried_mbit_s=394.45, floor_ms=5.93158, over_floor=0.67436, paced=False),
            id="under-the-floor",
        ),
        # why: 1.5 times the 1.97225 ms floor is 2.958375 ms, so 2.97 is 1.5059 times it and 2.95 is 1.4958
        pytest.param(
            decode(2.97),
            800.0,
            Rated(carried_mbit_s=531.246, floor_ms=1.97225, over_floor=1.50589, paced=True),
            id="just-past-one-and-a-half",
        ),
        pytest.param(
            decode(2.95),
            800.0,
            Rated(carried_mbit_s=534.847, floor_ms=1.97225, over_floor=1.49575, paced=False),
            id="just-short-of-one-and-a-half",
        ),
        # why: a 364 B plan frame leaves in one burst: 2,912 bits over 80 us is 36.4 Mbit/s, with no floor or call
        pytest.param(
            Spans(frames=100, bytes=364, p50_ms=0.08, p90_ms=0.08, p99_ms=0.08, max_ms=0.08),
            800.0,
            Rated(carried_mbit_s=36.4, floor_ms=None, over_floor=None, paced=None),
            id="a-frame-of-one-burst",
        ),
        # why: 11,001 B, one byte past a burst, is 88,008 bits: a 0.11001 ms floor at 800 Mbit/s, and 0.2 ms is 1.818
        # times it, at 440.04 Mbit/s
        pytest.param(
            Spans(frames=100, bytes=11_001, p50_ms=0.2, p90_ms=0.2, p99_ms=0.2, max_ms=0.2),
            800.0,
            Rated(carried_mbit_s=440.04, floor_ms=0.11001, over_floor=1.81802, paced=True),
            id="a-frame-past-one-burst",
        ),
        pytest.param(
            decode(4.0),
            None,
            Rated(carried_mbit_s=394.45, floor_ms=None, over_floor=None, paced=None),
            id="no-probed-rate",
        ),
        pytest.param(
            decode(0.0),
            800.0,
            Rated(carried_mbit_s=None, floor_ms=1.97225, over_floor=0.0, paced=False),
            id="a-median-of-0",
        ),
    ],
)
def test_a_median_span_is_paced_past_one_and_a_half_times_its_floor(spans, probed_mbit_s, expected):
    """A hop's median span is held against its frame's bytes at the hop's probed rate, and called paced only past 1.5
    times that floor: 4 ms for Flash's 197,225 B decode frame is paced at 800 Mbit/s and not at 266, 2.97 ms is just
    past the line and 2.95 just short, a frame of one burst (at most 11,000 B) gets no floor and no call while one a
    byte past it does, a hop with no probed rate has no floor and no call, and a median of 0 carries the frame at no
    rate. A reader that divided the other way, took the rate in bytes,
    moved the line, called a hop without a rate or called a frame its receiver read in microseconds would send the
    pacing fix to the wrong rings."""
    found = rated(spans, probed_mbit_s)

    assert dataclasses.astuple(found) == pytest.approx(dataclasses.astuple(expected), rel=1e-4)


@pytest.mark.unit
@pytest.mark.assertion("PROBE-6")
def test_the_table_holds_each_hop_against_its_own_direction_and_names_an_unread_hop():
    """The README's table puts each hop beside the probed rate of its own direction: b1 to b2 at 266 Mbit/s, whose
    reverse edge burst at 800, gives Flash's 4 ms decode frame a 5.93 ms floor, 0.67 times, not paced; the head's
    364 B plan frames on b3 to b1 say one burst in place of a floor and a call; and a hop into an unread record, or
    into one with no span line, gets one row saying which, with no frame count for the unread one. A table that
    looked the rate up the other way round would call this hop paced against the other direction's floor, one that
    called a one-burst frame would send the fix to a ring on microseconds, and one that skipped either empty hop
    would hide it."""
    plan = Spans(frames=100, bytes=364, p50_ms=0.08, p90_ms=0.08, p99_ms=0.08, max_ms=0.08)
    hops = [
        HopSpans(sender="b1", receiver="b2", decode=decode(4.0), prefill=None, unread=None, transport=None),
        HopSpans(
            sender="b2",
            receiver="b3",
            decode=None,
            prefill=None,
            unread="[Errno 2] No such file or directory",
            transport=None,
        ),
        HopSpans(sender="b3", receiver="b1", decode=plan, prefill=None, unread=None, transport=None),
        HopSpans(sender="b3", receiver="b4", decode=None, prefill=None, unread=None, transport=None),
    ]

    rows = table(hops, {("b1", "b2"): 266.0, ("b2", "b1"): 800.0, ("b3", "b1"): 800.0})

    assert rows[2:] == [
        "| b1 to b2 | decode | 100 | 197,225 | 4.00 / 4.00 / 4.00 / 4.00 | 394 | 266 | 5.93 | 0.67 | no |",
        (
            "| b2 to b3 | none | n/a | n/a | record unread: [Errno 2] No such file or directory | n/a | n/a | n/a "
            "| n/a | n/a |"
        ),
        "| b3 to b1 | decode | 100 | 364 | 0.08 / 0.08 / 0.08 / 0.08 | 36 | 800 | n/a | n/a | one burst |",
        "| b3 to b4 | none | 0 | n/a | no span lines | n/a | n/a | n/a | n/a | n/a |",
    ]


# why: the head's outbound link at its open, 40 ms with no estimate or pacing yet; the rest of its run is two lines on
OPENED: Final = Counters(
    at_ms=0,
    direction="outbound",
    remote="127.0.0.1:4433",
    selected=True,
    rtt_us=40_000,
    cwnd_bytes=120_000,
    bandwidth_estimate_bps=None,
    pacing_rate_bytes_per_s=None,
    send_quantum_bytes=None,
    congestion_events=0,
    sent_packets=10,
    sent_bytes=12_000,
    lost_packets=0,
    lost_bytes=0,
    sent_plpmtud_probes=1,
    lost_plpmtud_probes=0,
    black_holes_detected=0,
    current_mtu_bytes=1200,
    udp_tx_datagrams=10,
    udp_tx_bytes=12_400,
    udp_rx_datagrams=8,
    udp_rx_bytes=9000,
)
# why: beside the open, a path that doesn't carry the link's data and the head's inbound link, whose figures no hop of
# the head's takes, then two seconds of the outbound link's run
SENDER: list[Line] = [
    OPENED,
    replace(OPENED, selected=False, rtt_us=999_000),
    replace(OPENED, direction="inbound", rtt_us=1000),
    replace(
        OPENED,
        rtt_us=12_000,
        cwnd_bytes=400_000,
        bandwidth_estimate_bps=300_000_000,
        pacing_rate_bytes_per_s=50_000_000,
        congestion_events=1,
        sent_packets=5000,
        lost_packets=3,
        current_mtu_bytes=1452,
    ),
    replace(
        OPENED,
        rtt_us=14_000,
        cwnd_bytes=380_000,
        bandwidth_estimate_bps=500_000_000,
        pacing_rate_bytes_per_s=25_000_000,
        congestion_events=2,
        sent_packets=9000,
        lost_packets=7,
        lost_plpmtud_probes=2,
        current_mtu_bytes=1452,
    ),
]


@pytest.mark.unit
@pytest.mark.assertion("PROBE-6")
def test_each_hop_takes_its_transport_from_its_senders_outbound_link():
    """A hop's transport is its sender's outbound link on the path carrying its data: b1 to b2 has the head's three
    such lines, an RTT of 40 ms at the open, the largest, then 12 ms at the median by nearest rank and 14 at most over
    the two lines after it, a 380,000 B window, an estimate of 300 Mbit/s and a pacing rate of 200 Mbit/s (25,000,000
    B/s; the median of 400 and 200) at their medians, and the last line's 2 congestion events, 7 of 9,000 packets
    lost, 2 of them PLPMTUD probes, and its 1,452 B MTU; the hop out of b2, whose record couldn't be read, and the hop
    out of b3, whose record holds only an inbound line, have none. A reader that took the receiver's record, the
    inbound link or a path off the data's would put another link's RTT and loss beside a hop's spans; one that
    pooled the open's RTT with the run's would report the handshake as the run's largest; one that read the pacing
    rate as bits would put it 8 times too low; and one that took the first line's counts would hide the run's loss."""
    tail: list[Line] = [SENDER[2]]

    found = hop_spans(["b1", "b2", "b3"], [SENDER, "[Errno 2] No such file or directory", tail])

    assert [hop.transport for hop in found] == [
        HopTransport(
            lines=3,
            rtt_open_ms=40.0,
            rtt_p50_ms=12.0,
            rtt_max_ms=14.0,
            cwnd_p50_bytes=380_000,
            bandwidth_p50_mbit_s=300.0,
            pacing_p50_mbit_s=200.0,
            congestion_events=2,
            sent_packets=9000,
            lost_packets=7,
            lost_probes=2,
            black_holes=0,
            mtu_bytes=1452,
        ),
        None,
        None,
    ]


@pytest.mark.unit
@pytest.mark.assertion("PROBE-6")
def test_the_transport_table_gives_each_hop_its_senders_figures_and_names_a_hop_without_them():
    """The README's transport table gives a hop its lines, its RTT at the open, the median and the largest to the
    hundredth of a ms, its window, its estimate and pacing rate to the tenth of a Mbit/s, its congestion events, its
    lost packets with the PLPMTUD probes among them in brackets, its sent packets and its MTU, and n/a for a figure
    there was none of, as for a hop with only its open line; a hop out of a box whose record couldn't be read says so
    with the reason the hop into that box holds, and a hop whose sender's record holds no counters line says that. A
    table that called an unread record one without counters, or dropped either hop, would show a sender that never
    came home as one whose probe recorded nothing; one that rounded rates to whole Mbit/s would print a slow pacer as
    0."""
    unread = "[Errno 2] No such file or directory"
    measured = HopTransport(
        lines=300,
        rtt_open_ms=14.52,
        rtt_p50_ms=13.9,
        rtt_max_ms=31.25,
        cwnd_p50_bytes=1_234_567,
        bandwidth_p50_mbit_s=812.44,
        pacing_p50_mbit_s=4.31,
        congestion_events=4,
        sent_packets=150_000,
        lost_packets=12,
        lost_probes=3,
        black_holes=0,
        mtu_bytes=1452,
    )
    opened_only = HopTransport(
        lines=1,
        rtt_open_ms=2.5,
        rtt_p50_ms=None,
        rtt_max_ms=None,
        cwnd_p50_bytes=None,
        bandwidth_p50_mbit_s=None,
        pacing_p50_mbit_s=None,
        congestion_events=0,
        sent_packets=10,
        lost_packets=0,
        lost_probes=0,
        black_holes=0,
        mtu_bytes=1200,
    )
    hops = [
        HopSpans(sender="b1", receiver="b2", decode=None, prefill=None, unread=unread, transport=measured),
        HopSpans(sender="b2", receiver="b3", decode=None, prefill=None, unread=None, transport=None),
        HopSpans(sender="b3", receiver="b4", decode=None, prefill=None, unread=None, transport=None),
        HopSpans(sender="b4", receiver="b1", decode=None, prefill=None, unread=None, transport=opened_only),
    ]

    rows = transport_table(hops)

    assert rows[2:] == [
        "| b1 to b2 | 300 | 14.52 / 13.90 / 31.25 | 1,234,567 | 812.4 | 4.3 | 4 | 12 (3) / 150,000 | 0 | 1,452 |",
        f"| b2 to b3 | n/a | record unread: {unread} | n/a | n/a | n/a | n/a | n/a | n/a | n/a |",
        "| b3 to b4 | 0 | no counters lines | n/a | n/a | n/a | n/a | n/a | n/a | n/a |",
        "| b4 to b1 | 1 | 2.50 / n/a / n/a | n/a | n/a | n/a | 0 | 0 (0) / 10 | 0 | 1,200 |",
    ]
