//! The pacing modes and the burst limit's rules: the rules case by case on the events a controller sees, then each
//! mode inside noq's own connections on an in-memory path.

#![expect(
    non_snake_case,
    reason = "the assertion id leads each test name, joined to the rest by a double underscore"
)]
#![expect(
    clippy::arithmetic_side_effects,
    reason = "the case driver counts packets outside a #[test] function, where an overflow is the test's failure"
)]

mod link;

use std::time::Duration;

use proptest::prelude::*;

use super::{BurstController, Limit};
use crate::config::{Pacing, QUIC_PRODUCTION, QuicSettings, Sourced};
use crate::quic::controller;
use link::Link;

/// units: bytes; every packet of these cases
const PACKET: u64 = 1_200;
/// units: bytes; the controller's initial window, ten packets
const INITIAL_WINDOW: u64 = 12_000;
/// units: bytes; the largest decode frame, the highest ceiling a link takes, far above every case but the one that
/// meets its own
const CEILING: u64 = 1 << 21;

/// One event of a link, in the order its controller sees them.
#[derive(Debug, Clone, Copy)]
enum Event {
    /// This many packets leave, numbered on from the last.
    Send(u64),
    /// The packet of this number is declared lost.
    Lose(u64),
    /// The path marks congestion on the packet of this number.
    Mark(u64),
    /// Persistent congestion is declared.
    Collapse,
    /// The last of the link's bytes in flight is acknowledged or lost.
    Empty,
    /// This many flights of this many packets each leave and arrive whole, one after another.
    Flights(u64, u64),
}

use Event::{Collapse, Empty, Flights, Lose, Mark, Send};

/// The limit after `events`, from a controller's initial window under `ceiling`.
fn after(ceiling: u64, events: &[Event]) -> Limit {
    let mut limit = Limit::new(INITIAL_WINDOW, ceiling);
    let mut next = 0_u64;
    let mut send = |limit: &mut Limit, packets: u64| {
        for _ in 0..packets {
            limit.sent(PACKET, next);
            next += 1;
        }
    };
    for event in events {
        match *event {
            Send(packets) => send(&mut limit, packets),
            Flights(flights, packets) => {
                for _ in 0..flights {
                    send(&mut limit, packets);
                    limit.quiescent();
                }
            }
            Lose(packet) => limit.lost(PACKET, packet),
            Mark(packet) => limit.marked(packet),
            Collapse => limit.collapsed(),
            Empty => limit.quiescent(),
        }
    }
    limit
}

/// Four delivered flights, each past its limit, take the limit from 12,000 B to 192,000 B on packets 0 to 153;
/// `then` follows them.
fn grown(then: &[Event]) -> Vec<Event> {
    let flights = [
        Flights(1, 11),
        Flights(1, 21),
        Flights(1, 41),
        Flights(1, 81),
    ];
    [&flights, then].concat()
}

/// After `grown`, a flight of 161 packets, numbered 154 to 314, spends its 160 packets of credit and one more, and
/// loses its packets 280 to 287: 9,600 B of the burst's 193,200 B, behind the 126 packets, 151,200 B, the path
/// took first; `then` follows.
fn refused(then: &[Event]) -> Vec<Event> {
    let lost = [280, 281, 282, 283, 284, 285, 286, 287].map(Lose);
    grown(&[&[Send(161)], lost.as_slice(), &[Empty], then].concat())
}

/// A case: its name, the ceiling, the events, then the limit in bytes and whether the next packet leaves unpaced,
/// both worked out by hand.
struct Case(&'static str, u64, Vec<Event>, u64, bool);

/// The cases of a limit that only grows.
fn growth() -> Vec<Case> {
    let new = "a new link bursts its initial window";
    let within = "a flight within its limit leaves it";
    let doubled = "a delivered flight past its limit doubles it";
    let spent = "a flight that spent its limit is paced until the path is empty";
    let again = "each delivered flight past the limit doubles it again";
    let capped = "the limit stops at its ceiling";
    vec![
        Case(new, CEILING, vec![], 12_000, true),
        Case(within, CEILING, vec![Send(10), Empty], 12_000, true),
        Case(doubled, CEILING, vec![Send(11), Empty], 24_000, true),
        Case(spent, CEILING, vec![Send(11)], 12_000, false),
        Case(again, CEILING, grown(&[]), 192_000, true),
        Case(capped, 40_000, grown(&[]), 40_000, true),
    ]
}

/// The cases of loss that leaves the limit, and of a burst the path refused.
fn loss() -> Vec<Case> {
    let one = "one packet lost in a burst of eleven is the path's own loss, since a full queue drops a run";
    let under = "two packets lost in a burst of 161, 1.2%, are the path's own loss";
    let paced = "packets lost after the burst, while the controller paced, leave the limit";
    let two = "two packets lost in a burst of 41, 4.9%, cut the limit to 0.7 of the 33,600 B ahead of the first";
    let eight = "eight packets lost in a burst of 161 cut the limit to 0.7 of the 151,200 B ahead of the first";
    let regrown = "after a cut the limit grows by one initial window a flight";
    let held =
        "the limit holds two initial windows under what the path took of the burst it refused";
    let probed = "the 63rd delivered flight under the refused size tries one initial window more";
    let again = "the flight after a probe holds again, so the limit tries past the refused size every 63rd flight";
    let next = "the 126th flight tries one initial window more again";
    let narrowed = "a cut never passes a narrowed ceiling";
    let raised = "a loss never raises the limit, though the burst it judges carries the pacer's datagrams too";
    let tail_lost = [Send(20), Lose(18), Lose(19), Empty];
    let cut = vec![
        Flights(1, 11),
        Flights(1, 21),
        Send(41),
        Lose(60),
        Lose(61),
        Empty,
    ];
    let outside = vec![Send(11), Empty, Send(40), Lose(45), Lose(46), Empty];
    vec![
        Case(one, CEILING, vec![Send(11), Lose(3), Empty], 24_000, true),
        Case(
            under,
            CEILING,
            grown(&[Send(161), Lose(200), Lose(201), Empty]),
            384_000,
            true,
        ),
        Case(paced, CEILING, outside, 48_000, true),
        Case(two, CEILING, cut, 23_520, true),
        Case(eight, CEILING, refused(&[]), 105_840, true),
        Case(regrown, CEILING, refused(&[Flights(1, 90)]), 117_840, true),
        Case(
            held,
            CEILING,
            refused(&[Flights(1, 90), Flights(62, 100)]),
            117_840,
            true,
        ),
        Case(
            probed,
            CEILING,
            refused(&[Flights(1, 90), Flights(63, 100)]),
            129_840,
            true,
        ),
        Case(
            again,
            CEILING,
            refused(&[Flights(1, 90), Flights(63, 100), Flights(1, 120)]),
            129_840,
            true,
        ),
        Case(
            next,
            CEILING,
            refused(&[Flights(1, 90), Flights(63, 100), Flights(63, 120)]),
            141_840,
            true,
        ),
        Case(narrowed, INITIAL_WINDOW, tail_lost.to_vec(), 12_000, true),
        Case(raised, CEILING, tail_lost.to_vec(), 12_000, true),
    ]
}

/// The cases of a congestion mark, a burst lost whole and persistent congestion.
fn congestion() -> Vec<Case> {
    let marked = "a congestion mark on the burst cuts the limit to 0.7 of the burst";
    let last = "a mark that the acknowledgement emptying the flight reports, after noq judged the flight, cuts it too";
    let past =
        "a mark on the flight's paced packets past the burst cuts the limit to 0.7 of the burst";
    let whole = "a burst lost whole leaves the initial window";
    let collapsed = "persistent congestion returns the limit to the initial window and paces";
    let after_collapse =
        "after persistent congestion the limit grows by one initial window a flight";
    let every = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9].map(Lose);
    let collapse = [Send(11), Empty, Send(21), Empty, Collapse];
    let recovered = [&collapse[..], &[Empty, Flights(1, 11), Flights(1, 21)]].concat();
    vec![
        Case(
            marked,
            CEILING,
            vec![Send(11), Empty, Send(21), Mark(12), Empty],
            17_640,
            true,
        ),
        Case(
            last,
            CEILING,
            vec![Send(11), Empty, Send(21), Empty, Mark(31)],
            17_640,
            true,
        ),
        Case(
            past,
            CEILING,
            grown(&[Send(180), Mark(330), Empty]),
            142_800,
            true,
        ),
        Case(
            whole,
            CEILING,
            [&[Send(11)], every.as_slice(), &[Empty]].concat(),
            12_000,
            true,
        ),
        Case(collapsed, CEILING, collapse.to_vec(), 12_000, false),
        Case(after_collapse, CEILING, recovered, 36_000, true),
    ]
}

/// A link's burst limit follows what its path delivered: it doubles only after a flight past the limit arrives, a
/// burst's loss of several packets above 2% or a congestion mark cuts it to 0.7 of what the path took before the
/// first loss, it then grows by one initial window a flight and holds two windows under that size, trying one window
/// more every 63rd flight, one lost packet, loss under 2% and loss outside the burst leave it, it stays between the
/// initial window and its ceiling, and a flight that spent it is paced until the path is empty. A mark counts
/// against the burst whichever packet of the flight carried it, and also when it comes after the flight was judged,
/// as noq reports the marks of the acknowledgement that empties a flight. A burst counts the pacer's ten datagrams
/// after the credit, so a flight past its limit has a burst of the limit and up to 12,000 B more. A limit that grew
/// without a delivery, or kept its size through a burst's loss or mark, would send bursts the path drops, one that
/// grew every flight past its last probe would lose a burst every few dozen flights, and one that fell on random
/// loss would pace every frame again.
#[test]
fn burst_1__a_links_burst_limit_follows_what_its_path_delivered() {
    let wrong: Vec<String> = [growth(), loss(), congestion()]
        .into_iter()
        .flatten()
        .filter_map(|Case(name, ceiling, events, bytes, unpaced)| {
            let limit = after(ceiling, &events);
            let found = (limit.bytes, limit.rate().is_some());
            (found != (bytes, unpaced))
                .then(|| format!("{name}: {found:?}, not {:?}", (bytes, unpaced)))
        })
        .collect();
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// Flights from quiescence: each one's packets, the offsets in it of the packets it loses, whether the path marks
/// it, and whether persistent congestion follows it.
fn flights() -> impl Strategy<Value = Vec<(u64, Vec<u64>, bool, bool)>> {
    let flight = (1_u64..60).prop_flat_map(|packets| {
        (
            Just(packets),
            proptest::collection::vec(0..packets, 0..6),
            proptest::bool::weighted(0.1),
            proptest::bool::weighted(0.03),
        )
    });
    proptest::collection::vec(flight, 1..40)
}

/// The events of `flights`, each flight's packets numbered on from the last.
fn events_of(flights: &[(u64, Vec<u64>, bool, bool)]) -> Vec<Event> {
    let mut next = 0;
    let mut events = Vec::new();
    for (packets, losses, marked, collapse) in flights {
        events.push(Send(*packets));
        events.extend(losses.iter().map(|offset| Lose(next + offset)));
        if *marked {
            events.push(Mark(next));
        }
        events.push(if *collapse { Collapse } else { Empty });
        next += packets;
    }
    events
}

proptest! {
    /// Whatever a path does to a link's flights, the limit stays between its step, the initial window or a smaller
    /// ceiling, and its ceiling, and a flight never holds more credit than the limit. A cut taken from a burst that
    /// carried the pacer's datagrams past its credit let a narrowed link burst past its ceiling.
    #[test]
    fn burst_1__the_limit_stays_within_its_ceiling_whatever_the_path_does(
        ceiling in prop_oneof![Just(INITIAL_WINDOW), 1_200_u64..100_000],
        flights in flights(),
    ) {
        let limit = after(ceiling, &events_of(&flights));
        prop_assert!(limit.step <= limit.bytes && limit.bytes <= ceiling, "{limit:?}");
        prop_assert!(limit.credit <= limit.bytes, "{limit:?}");
    }
}

/// One way across the test path: a 40 ms round trip, under which BBR's pacer spreads a decode frame over about
/// 10 ms at its startup rate, while a burst arrives at once.
const ONE_WAY: Duration = Duration::from_millis(20);

/// The wait between frames, past the last frame's acknowledgements and noq's 25 ms acknowledgement delay, as a ring's
/// round leaves a link idle.
const ROUND: Duration = Duration::from_millis(150);

/// units: bytes; a V4 Pro decode frame at K = 5
const PRO_FRAME: u64 = 345_289;

/// units: bytes; a frame that leaves in one burst once the limit has doubled twice, so a single acknowledgement
/// covers its flight and empties it
const SMALL_FRAME: u64 = 40_000;

/// The production settings in pacing mode `pacing`.
fn pacing(pacing: Pacing) -> QuicSettings {
    QuicSettings {
        pacing: Sourced {
            value: pacing,
            source: "a test of the pacing modes",
        },
        ..QUIC_PRODUCTION
    }
}

/// The settings with the burst limit, at the highest ceiling.
fn with_burst_limit() -> QuicSettings {
    pacing(Pacing::Burst { ceiling: CEILING })
}

/// The settings that renew BBR's application-limited marker and pace every flight from its first packet.
fn renewed() -> QuicSettings {
    pacing(Pacing::AppLimited)
}

/// The dialler's burst limit, in bytes.
fn limit_of(link: &Link) -> u64 {
    let burst = link.controller().into_any().downcast::<BurstController>();
    burst.unwrap().limit.bytes
}

/// A link that has carried frames of a decode frame's size sends the next in one flight under the burst limit: its
/// last byte reaches the receiver with its first. Without the limit BBR's pacer spreads the same frame over
/// milliseconds, which the second case shows the test link measures. A wrapper whose rate no longer kept the pacer
/// from delaying a flight with credit, or which never learned the path's bursts, would leave the frame paced.
#[test]
#[cfg_attr(
    miri,
    ignore = "the link's TLS calls foreign functions in ring, which Miri can't call"
)]
fn burst_2__a_warm_link_sends_a_frame_in_one_flight() {
    let cases = [
        (
            "under the burst limit, one flight",
            with_burst_limit(),
            true,
        ),
        ("without it, paced over milliseconds", renewed(), false),
    ];
    for (name, settings, one_flight) in cases {
        let mut link = Link::open(controller(&settings), ONE_WAY);
        for _warm in 0..6 {
            link.send(PRO_FRAME);
            link.idle(ROUND);
        }
        let span = link.send(PRO_FRAME).span();
        if one_flight {
            assert_eq!(span, Duration::ZERO, "{name}");
        } else {
            assert!(span >= Duration::from_millis(5), "{name}: {span:?}");
        }
    }
}

/// noq reports the congestion marks (ECN CE) an acknowledgement carries after the call that finds the path empty, so
/// a mark on a flight's last acknowledgement reaches the controller after it judged the flight. That mark still cuts
/// the burst limit, where it was dropped and the limit kept its size, sending the same burst into the queue that
/// marked it. The frame leaves in one burst and one acknowledgement covers it, so that acknowledgement both empties
/// the flight and carries the marks.
#[test]
#[cfg_attr(
    miri,
    ignore = "the link's TLS calls foreign functions in ring, which Miri can't call"
)]
fn burst_3__a_congestion_mark_on_the_acknowledgement_that_empties_a_flight_cuts_the_limit() {
    let mut link = Link::open(controller(&with_burst_limit()), ONE_WAY);
    for _warm in 0..3 {
        link.send(SMALL_FRAME);
        link.idle(ROUND);
    }
    let before = limit_of(&link);
    link.marking = true;
    let span = link.send(SMALL_FRAME).span();
    link.marking = false;
    link.idle(ROUND);
    let after = limit_of(&link);
    assert_eq!(span, Duration::ZERO, "the marked frame left in one flight");
    assert!(
        after < before,
        "the limit went from {before} B to {after} B through a marked flight"
    );
}

/// The datagrams the path drops at the head of a frame's burst: four of a 40,000 B frame's thirty or so, more than one
/// packet and more than 2% of its bytes.
const DROPPED: u32 = 4;

/// A run of datagrams the path drops from a burst reaches the burst limit through noq's loss detection and cuts it.
/// BURST-1 calls the limit's loss rule directly, so only this case fails a controller that stopped passing noq's lost
/// packets on to the limit, which would keep its size and send the next burst into the queue that dropped this one.
#[test]
#[cfg_attr(
    miri,
    ignore = "the link's TLS calls foreign functions in ring, which Miri can't call"
)]
fn burst_5__a_run_of_datagrams_the_path_drops_from_a_burst_cuts_the_limit() {
    let mut link = Link::open(controller(&with_burst_limit()), ONE_WAY);
    for _warm in 0..3 {
        link.send(SMALL_FRAME);
        link.idle(ROUND);
    }
    let before = limit_of(&link);
    link.dropping = DROPPED;
    link.send(SMALL_FRAME);
    link.idle(ROUND);
    let after = limit_of(&link);
    assert!(
        after < before,
        "the limit went from {before} B to {after} B through a flight that lost {DROPPED} datagrams"
    );
}

/// A link's idle stops its virtual clock at the end of the wait. The frame's last acknowledgement arrives inside the
/// wait, and the link's next event, a keep-alive a second after the last packet an end received, is due long after
/// it. A driver that stopped only at the next event would run each wait on to that keep-alive and send its ping, so
/// BURST-2, BURST-3, BURST-5 and PACING-1 would send their frames about a second apart, not at the 150 ms and 50 ms
/// their evidence names.
#[test]
#[cfg_attr(
    miri,
    ignore = "the link's TLS calls foreign functions in ring, which Miri can't call"
)]
fn burst_4__an_idle_link_stops_its_clock_at_the_end_of_the_wait() {
    let mut link = Link::open(controller(&QUIC_PRODUCTION), ONE_WAY);
    link.send(SMALL_FRAME);
    let start = link.now();
    link.idle(ROUND);
    assert_eq!(link.now() - start, ROUND);
}

/// units: bytes; the small frames between a link's decode frames, as keep-alives and credit grants are
const PING: u64 = 1_024;

/// The wait after each small frame arrives before the next is sent.
const BETWEEN: Duration = Duration::from_millis(50);

/// A decode frame that takes this long after small frames was paced at their rate: BBR's startup rate sends one in
/// about 10 ms, so it arrives about 30 ms after its send on the test path.
const AT_THEIR_RATE: Duration = Duration::from_millis(500);

/// The production settings pace a link as noq-proto 1.4.0's BBR does, and each pacing mode changes only its own
/// behaviour. Eight decode frames warm a link, thirty small frames follow 50 ms apart, then one more decode frame
/// goes. Under production's settings it's paced at the small frames' rate, as in 1.4.0, where every other small
/// frame's acknowledgement counted as a sample of the path's rate (noq #852). With the application-limited marker
/// renewed it arrives at BBR's startup rate. A build that turned the renewal or the burst limit on by default, or
/// carried either into the released controller, would change every QUIC link's pacing with no run's numbers behind
/// it, and this test fails it.
#[test]
#[cfg_attr(
    miri,
    ignore = "the link's TLS calls foreign functions in ring, which Miri can't call"
)]
fn pacing_1__production_paces_a_link_as_noq_releases_it_and_the_switch_changes_only_its_own_mode() {
    let cases = [
        (
            "production, paced at the small frames' rate",
            QUIC_PRODUCTION,
            true,
        ),
        (
            "the marker renewed, at BBR's startup rate",
            renewed(),
            false,
        ),
    ];
    for (name, settings, at_their_rate) in cases {
        let mut link = Link::open(controller(&settings), ONE_WAY);
        for _warm in 0..8 {
            link.send(PRO_FRAME);
        }
        for _small in 0..30 {
            link.send(PING);
            link.idle(BETWEEN);
        }
        let took = link.send(PRO_FRAME).last;
        assert_eq!(took >= AT_THEIR_RATE, at_their_rate, "{name}: {took:?}");
    }
}
