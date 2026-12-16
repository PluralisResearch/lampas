//! The record's lines as the probe writes them: what makes a part clean, the receive time, every close and the
//! counters line.

use std::net::SocketAddr;
use std::path::Path;
use std::time::Duration;

use pluralis_transport::{CloseReason, IoCause, PathCounters, PathStats, TransportAddr};
use serde_json::json;
use tokio::time::Instant;

use super::{Count, Counters, Counts, Direction, Line, Receiving, Shape, agreed, rendered};
use crate::Role;

/// A probe's receive time runs from its first frame's first byte to the latest last byte: frames read at 100 to
/// 105 us, 106 to 110 us and then, read last from the other priority, 104 to 108 us give 10 us, and no frame gives
/// none. A fold that kept only the last frame's span (4 us), counted from the probe's start (110 us) or let a
/// frame read late move the end back (8 us) would misstate the inbound link's rate.
#[test]
fn probe_3__a_probes_receive_time_runs_from_its_first_byte_to_its_last() {
    let start = Instant::now();
    let at = |us: u64| start + Duration::from_micros(us);
    let mut receiving = Receiving::default();
    assert_eq!(receiving.micros(), None);
    for (first, last) in [(100, 105), (106, 110), (104, 108)] {
        receiving.took(at(first), at(last));
    }
    assert_eq!(receiving.micros(), Some(10));
}

/// The I/O cause after `cause` in a walk of every cause the transport names, from None before the first to None
/// after the last. The match has no wildcard, so a cause the transport adds fails to compile here until it has an
/// arm; the compiler doesn't check that an earlier arm returns it, so the walk reaches it only once one does.
const fn next_cause(cause: Option<IoCause>) -> Option<IoCause> {
    match cause {
        None => Some(IoCause::TimedOut),
        Some(IoCause::TimedOut) => Some(IoCause::Reset),
        Some(IoCause::Reset) => Some(IoCause::ClosedByPeer),
        Some(IoCause::ClosedByPeer) => Some(IoCause::BadRecord),
        Some(IoCause::BadRecord) => Some(IoCause::KeyRefused),
        Some(IoCause::KeyRefused) => Some(IoCause::Truncated),
        Some(IoCause::Truncated) => Some(IoCause::TransportError),
        Some(IoCause::TransportError) => Some(IoCause::LocallyClosed),
        Some(IoCause::LocallyClosed) => Some(IoCause::PathRefused),
        Some(IoCause::PathRefused) => Some(IoCause::PathLeft),
        Some(IoCause::PathLeft) => Some(IoCause::Other),
        Some(IoCause::Other) => None,
    }
}

/// The close after `close` in a walk of every kind of close, an I/O close once per cause, from None before the
/// first to None after the last. The match has no wildcard, so a kind the transport adds fails to compile here
/// until it has an arm; the compiler doesn't check that an earlier arm returns it, so the walk reaches it only once
/// one does.
fn next_close(close: Option<&CloseReason>) -> Option<CloseReason> {
    let io = |cause: Option<IoCause>| {
        cause.map(|cause| CloseReason::Io {
            cause,
            detail: String::new(),
        })
    };
    match close {
        None => Some(CloseReason::Local),
        Some(CloseReason::Local) => Some(CloseReason::Peer),
        Some(CloseReason::Peer) => Some(CloseReason::Protocol(String::new())),
        Some(CloseReason::Protocol(_)) => io(next_cause(None)),
        Some(CloseReason::Io { cause, .. }) => io(next_cause(Some(*cause))),
    }
}

/// The `closed` line the probe writes for `reason`, in a direction and with an orderly value it writes that kind
/// with: a local close is the outbound link's at a clean end, once its frames are written; a close by the peer is
/// the inbound link's after the end marker; a protocol or I/O close ends the inbound link before it.
fn closed_line(reason: &CloseReason) -> Line {
    let (direction, orderly) = match reason {
        CloseReason::Local => (Direction::Outbound, true),
        CloseReason::Peer => (Direction::Inbound, true),
        CloseReason::Protocol(_) | CloseReason::Io { .. } => (Direction::Inbound, false),
    };
    Line::Closed {
        direction,
        reason: reason.kind(),
        cause: reason.cause(),
        orderly,
    }
}

/// The `closed` lines the probe writes, one per kind of close the transport names and an I/O close once per
/// cause, each as the probe writes that kind, are the committed lines its reader decodes
/// (`cli/tests/placement/probe_records/closed.jsonl`, which PROBE-4's test reads). A kind or cause the
/// transport adds needs an arm in the walk before this compiles, and once the walk reaches it, it changes these
/// lines, so the golden fails here until it holds the new line, and then the reader's test fails until the reader
/// takes it; without the pair, a probe whose link closed in a new way leaves a record its reader calls unreadable.
#[test]
fn probe_3__every_close_the_probe_writes_is_a_line_of_the_golden_its_reader_decodes() {
    let closes = std::iter::successors(next_close(None), |close| next_close(Some(close)));
    let written: Vec<u8> = closes
        .flat_map(|reason| rendered(0, &closed_line(&reason)).unwrap())
        .collect();
    let golden = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../../cli/tests/placement/probe_records/closed.jsonl");

    assert_eq!(
        String::from_utf8(written).unwrap(),
        std::fs::read_to_string(&golden).unwrap(),
        "the probe's closed lines changed: write these lines to {} and add each new kind or cause to \
         probe_verdict.py's Closed",
        golden.display()
    );
}

fn counts(decode: u64, prefill: u64) -> Counts {
    Counts {
        decode: Count {
            frames: decode,
            bytes: 0,
        },
        prefill: Count {
            frames: prefill,
            bytes: 0,
        },
    }
}

const MIX: Shape = Shape {
    decode: true,
    prefill: true,
    plan: true,
};
const CLOSED_BY_LOAD: Shape = Shape {
    decode: true,
    prefill: true,
    plan: false,
};
const PREFILL_ONLY: Shape = Shape {
    decode: false,
    prefill: true,
    plan: false,
};

/// Each role's part is clean only when its frames agree with its rounds and the load's shape: a head that ran 10
/// rounds, sent 10 of each frame its rounds hold and got 10 plans back, or 10 rounds of the load's frames when the
/// closing hop carries them; a body that got 10 of each and sent as many; a tail that got 10 of each and answered
/// with 10 plans, or forwarded the load's frames; and a prefill-only load's parts counted on prefill alone. Each
/// count the check reads is short or long by one in a case of its own. A probe that called itself clean with a
/// round's frame missing on either side, a plan where the load's frames were due, or no round at all, would pass a
/// hop that lost frames, or a run that never ran.
#[test]
fn probe_3__a_part_is_clean_only_when_its_frames_agree_with_its_role() {
    let cases = [
        (Role::Head, MIX, 10, counts(10, 10), counts(10, 0), true),
        (Role::Head, MIX, 10, counts(10, 10), counts(9, 0), false),
        (Role::Head, MIX, 10, counts(9, 10), counts(10, 0), false),
        (Role::Head, MIX, 10, counts(10, 9), counts(10, 0), false),
        (Role::Head, MIX, 0, counts(0, 0), counts(0, 0), false),
        (
            Role::Head,
            CLOSED_BY_LOAD,
            10,
            counts(10, 10),
            counts(10, 10),
            true,
        ),
        (
            Role::Head,
            CLOSED_BY_LOAD,
            10,
            counts(10, 10),
            counts(10, 0),
            false,
        ),
        (Role::Body, MIX, 0, counts(10, 10), counts(10, 10), true),
        (Role::Body, MIX, 0, counts(10, 10), counts(10, 9), false),
        (Role::Body, MIX, 0, counts(10, 9), counts(10, 10), false),
        (Role::Body, MIX, 0, counts(9, 10), counts(10, 10), false),
        (Role::Body, MIX, 0, counts(0, 0), counts(0, 0), false),
        (Role::Tail, MIX, 0, counts(10, 0), counts(10, 10), true),
        (Role::Tail, MIX, 0, counts(10, 0), counts(10, 9), false),
        (Role::Tail, MIX, 0, counts(9, 0), counts(10, 10), false),
        (Role::Tail, MIX, 0, counts(10, 1), counts(10, 10), false),
        (Role::Tail, MIX, 0, counts(0, 0), counts(0, 0), false),
        (
            Role::Tail,
            CLOSED_BY_LOAD,
            0,
            counts(10, 10),
            counts(10, 10),
            true,
        ),
        (
            Role::Tail,
            CLOSED_BY_LOAD,
            0,
            counts(10, 0),
            counts(10, 10),
            false,
        ),
        (
            Role::Body,
            PREFILL_ONLY,
            0,
            counts(0, 10),
            counts(0, 10),
            true,
        ),
        (
            Role::Body,
            PREFILL_ONLY,
            0,
            counts(0, 10),
            counts(1, 10),
            false,
        ),
        (
            Role::Head,
            PREFILL_ONLY,
            10,
            counts(0, 10),
            counts(0, 10),
            true,
        ),
    ];
    for (role, shape, rounds, sent, received, clean) in cases {
        assert_eq!(
            agreed(role, shape, rounds, sent, received),
            clean,
            "{role:?} {shape:?} {rounds} {sent:?} {received:?}"
        );
    }
}

/// A counters line carries each of the path's figures under its own name: a path whose every figure differs (1 to
/// 18) gives each key its own, the remote rendered as an address. `Counters::of` copies 21 figures by hand, and on
/// loopback most counts are 0, so a figure read from its neighbour (lost packets from lost PLPMTUD probes, UDP
/// datagrams received from those sent) passes every probe ring and puts another counter in the README's column.
#[test]
fn probe_3__a_counters_line_carries_each_path_figure_under_its_own_name() {
    let mut stats = PathStats::default();
    stats.rtt = Duration::from_micros(1);
    stats.cwnd = 2;
    stats.bandwidth_estimate = Some(3);
    stats.congestion_events = 4;
    stats.sent_packets = 5;
    stats.sent_bytes = 6;
    stats.lost_packets = 7;
    stats.lost_bytes = 8;
    stats.sent_plpmtud_probes = 9;
    stats.lost_plpmtud_probes = 10;
    stats.black_holes_detected = 11;
    stats.current_mtu = 12;
    stats.udp_tx.datagrams = 13;
    stats.udp_tx.bytes = 14;
    stats.udp_rx.datagrams = 15;
    stats.udp_rx.bytes = 16;
    let path = PathCounters {
        remote: TransportAddr::Ip(SocketAddr::from(([127, 0, 0, 1], 4433))),
        selected: true,
        stats,
        pacing_rate: Some(17),
        send_quantum: Some(18),
    };

    let line =
        serde_json::to_value(Line::Counters(Counters::of(Direction::Outbound, &path))).unwrap();

    assert_eq!(
        line,
        json!({
            "line": "counters",
            "direction": "outbound",
            "remote": "127.0.0.1:4433",
            "selected": true,
            "rtt_us": 1,
            "cwnd_bytes": 2,
            "bandwidth_estimate_bps": 3,
            "pacing_rate_bytes_per_s": 17,
            "send_quantum_bytes": 18,
            "congestion_events": 4,
            "sent_packets": 5,
            "sent_bytes": 6,
            "lost_packets": 7,
            "lost_bytes": 8,
            "sent_plpmtud_probes": 9,
            "lost_plpmtud_probes": 10,
            "black_holes_detected": 11,
            "current_mtu_bytes": 12,
            "udp_tx_datagrams": 13,
            "udp_tx_bytes": 14,
            "udp_rx_datagrams": 15,
            "udp_rx_bytes": 16,
        })
    );
}
