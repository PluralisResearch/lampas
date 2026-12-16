//! The probe's record, `probe.jsonl` in its records folder: one JSON object a line, each with `line` naming its kind
//! and `at_ms`, the milliseconds since the probe started, just before it bound its endpoint, on its own monotonic
//! clock. The launcher reads it back strictly (`pluralis.cli.ring_probe`), so a field added here is added there.
//!
//! - `started`: the role, the ready address and the load: the round time in milliseconds, or null for rounds back to
//!   back; the decode, prefill and plan frames, each its header and payload bytes or null for none, a null plan
//!   meaning the closing hop carries the load's frames; and the run's seconds.
//! - `go`: the predecessor's and the successor's addresses, from the go file.
//! - `link`: a link that opened, `outbound` to the successor or `inbound` from the predecessor, with the peer, even
//!   when the other never did, the address the probe bound (`local`) and the neighbour's (`remote`): on QUIC from the
//!   link's start check (`LinkPath`), the one the link started on; on TLS, whose links keep no such record, the one
//!   the go file names, which the dialler reached and from whose IP, with whose key, the acceptor took the link.
//! - `counters`: the transport's counters for one open path of a QUIC link (`Outbound::counters`, `Inbound::counters`;
//!   a TLS link gives none, and the box's own sampler reads its connections' TCP state),
//!   one line a path, read for each link as it opens and written before any frame, so its RTT estimate is the
//!   handshake's and the hellos', then once a second while frames flow, each at the probe's next wait for a frame or,
//!   at the head, once its round trip is timed, so no write delays a frame's forwarding or sits inside a timed round
//!   trip; none comes while a wait for a frame runs or after the role ends. A line
//!   names the link's direction, the path's remote address and whether it carries the link's data (`selected`), then
//!   Iroh's figures: the RTT estimate in microseconds, the congestion window in bytes, the bandwidth estimate in bits
//!   per second, the pacing rate in bytes per second and the send quantum in bytes (each null when the controller
//!   gives none), and, cumulative since the path opened, the congestion events, the QUIC packets and bytes sent and
//!   lost (the lost packets count lost PLPMTUD probes too), the PLPMTUD probes sent and lost, the black holes
//!   detected, the current MTU in bytes and the UDP datagrams and bytes each way. A wait for a frame that passes a
//!   second delays the next line to its end.
//! - `unopened`: a link that never opened within the probe's bound, why (`refused`, `timed_out` or
//!   `endpoint_failed`) and the transport's words for it; on an inbound link, followed by the connections the endpoint
//!   refused while it waited, each a count, a source IP and a reason (on TLS `address_refused`, `unexpected_peer` or
//!   `handshake_failed`).
//! - `refused`: a QUIC link refused, `by` what refused it, with the peer's endpoint id: `id`, the probe's own check of
//!   a link from an endpoint that isn't the predecessor, or `start_check`, the transport's check of a link to or from
//!   its neighbour (`Error::LinkRefused`), whose `check` names the link's direction, the fault's code (`reason`), the
//!   address the probe bound, the address outside the set that the check saw (`remote`) and the set (`allowed`). A
//!   link refused by its start check never opens, and its line takes the place of `unopened`. A TLS endpoint refuses
//!   a stranger's connections before the probe sees a link, so a TLS record holds none.
//! - `span`: a frame on the inbound link counted as received, by priority and round, with its bytes and its receive
//!   span in microseconds, from when the transport had read its prefix to when it had read its last byte
//!   (`ReceivedFrame::first_byte_at` and `last_byte_at`): how long its bytes took to arrive, which its sender's pacing
//!   and the path's rate set. It is written at the probe's next wait for a frame, once the head has timed its round
//!   trip, or before the summary, so a relayed decode frame is forwarded before its line is written and its `at_ms`
//!   can trail the arrival by the forward.
//! - `broken`: a frame on the inbound link that the probe's peer didn't send as it arrived, by priority and reason
//!   (`length`, `prefix`, `out_of_order`, `after_end`, or `past_run` for a round past the most the head can run).
//! - `stalled`: a wait that passed its bound with the link still open, with how long it waited: for the next frame,
//!   a send's buffer, the outbound link's last frames written, or the inbound link's close after the end marker.
//! - `closed`: how a link closed, its reason and cause as the transport names them, and whether the close was the
//!   run's orderly end (`orderly`).
//! - `summary`: the last line, with the frames and bytes sent and received per priority, the microseconds from the
//!   first received frame's first byte to the last one's last byte (`receiving_us`, null with none received), so the
//!   bytes over it are the inbound link's rate, the frames received broken, the head's rounds and round trips, and
//!   whether the probe's part of the ring was clean, its frames counted as its role sends and receives them
//!   (`agreed`) among it. A go file that never came, or a fault that stopped the probe, leaves no summary and exits 2.

use std::io;
use std::path::{Path, PathBuf};

use pluralis_transport::path::render;
use pluralis_transport::{LinkFault, LinkPath, PathCounters, Priority};

use crate::Role;
use crate::frames::Size;
use serde::Serialize;
use tokio::fs::{File, OpenOptions};
use tokio::io::AsyncWriteExt;
use tokio::time::Instant;

/// The record's file name in the records folder.
pub(crate) const RECORD_FILE: &str = "probe.jsonl";

/// Which of a probe's two links a line is about.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum Direction {
    /// The link the probe opened to its successor.
    Outbound,
    /// The link the probe accepted from its predecessor.
    Inbound,
}

impl Direction {
    /// The direction as a record names it.
    pub(crate) const fn name(self) -> &'static str {
        match self {
            Self::Outbound => "outbound",
            Self::Inbound => "inbound",
        }
    }
}

/// Frames and their bytes, for one priority.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
pub(crate) struct Count {
    pub(crate) frames: u64,
    pub(crate) bytes: u64,
}

impl Count {
    /// One more frame of `length` bytes.
    pub(crate) fn add(&mut self, length: usize) {
        self.frames = self.frames.saturating_add(1);
        self.bytes = self
            .bytes
            .saturating_add(u64::try_from(length).unwrap_or(u64::MAX));
    }
}

/// Frames per priority.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
pub(crate) struct Counts {
    pub(crate) decode: Count,
    pub(crate) prefill: Count,
}

impl Counts {
    /// The count of `priority`.
    pub(crate) const fn of(&mut self, priority: Priority) -> &mut Count {
        match priority {
            Priority::Decode => &mut self.decode,
            Priority::Prefill => &mut self.prefill,
        }
    }
}

/// Which frames a round of the load holds on a hop from a stage to the next, and whether the closing hop carries a
/// plan frame in their place.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Shape {
    pub(crate) decode: bool,
    pub(crate) prefill: bool,
    pub(crate) plan: bool,
}

/// Whether a probe of `role` counted its frames as its role sends and receives them in a load of `shape`, after
/// `rounds` of the head's: the head sends each round's frames and gets each round back, as a plan frame or as the
/// round's frames; a body forwards the round's frames for each round it gets; and the tail answers each round with
/// one plan frame, or forwards the round's frames as a body does. A part with no round, or with a frame missing on one
/// priority, isn't clean.
pub(crate) fn agreed(
    role: Role,
    shape: Shape,
    rounds: u64,
    sent: Counts,
    received: Counts,
) -> bool {
    let each = |count: u64| {
        (
            if shape.decode { count } else { 0 },
            if shape.prefill { count } else { 0 },
        )
    };
    let gave = (sent.decode.frames, sent.prefill.frames);
    let got = (received.decode.frames, received.prefill.frames);
    let plan = |count: u64| (count, 0);
    match role {
        Role::Head => {
            let back = if shape.plan {
                plan(rounds)
            } else {
                each(rounds)
            };
            rounds > 0 && gave == each(rounds) && got == back
        }
        Role::Body | Role::Tail => {
            let came = if shape.decode { got.0 } else { got.1 };
            let answered = role == Role::Tail && shape.plan;
            let out = if answered { plan(came) } else { each(came) };
            came > 0 && got == each(came) && gave == out
        }
    }
}

/// A priority as a record names it.
pub(crate) const fn priority_name(priority: Priority) -> &'static str {
    match priority {
        Priority::Decode => "decode",
        Priority::Prefill => "prefill",
    }
}

/// The inbound link's receive time: from the first counted frame's first byte to the latest last byte of any, so the
/// bytes received over it are the link's rate whatever order the two priorities' frames were read in.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct Receiving(Option<(Instant, Instant)>);

impl Receiving {
    /// Take a counted frame whose bytes arrived from `first` to `last`.
    pub(crate) fn took(&mut self, first: Instant, last: Instant) {
        self.0 = Some(match self.0 {
            None => (first, last),
            Some((earliest, latest)) => (earliest.min(first), latest.max(last)),
        });
    }

    /// units: microseconds; None when no frame was taken.
    pub(crate) fn micros(self) -> Option<u64> {
        self.0.map(|(first, last)| {
            u64::try_from(last.saturating_duration_since(first).as_micros()).unwrap_or(u64::MAX)
        })
    }
}

/// The head's round trips in milliseconds, each from a round's start until every frame of it the head's inbound link
/// carries has come back: its plan frame, or the round's own frames when the closing hop carries them. Under bulk a
/// round's return may wait behind the others in the window.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub(crate) struct RoundTrips {
    pub(crate) p50: f64,
    pub(crate) p99: f64,
}

impl RoundTrips {
    /// The 50th and 99th percentiles of `trips` by nearest rank; None for a probe that timed none.
    pub(crate) fn of(trips: &mut [f64]) -> Option<Self> {
        trips.sort_by(f64::total_cmp);
        let rank = |percent: usize| {
            let at = trips
                .len()
                .saturating_mul(percent)
                .div_ceil(100)
                .saturating_sub(1);
            trips.get(at).copied()
        };
        Some(Self {
            p50: rank(50)?,
            p99: rank(99)?,
        })
    }
}

/// What refused a link, as its `refused` line says under `by`.
#[derive(Debug, Clone, Serialize)]
#[serde(tag = "by", rename_all = "snake_case")]
pub(crate) enum Refusal {
    /// The probe's own check: a link from an endpoint that isn't the predecessor, with that endpoint's id.
    Id { peer: String },
    /// The transport's start check, with the peer's endpoint id and the check's record.
    StartCheck { peer: String, check: StartCheck },
}

impl Refusal {
    /// The refusal of the link of `direction` whose start check found `fault` with the peer `peer`, as `path`
    /// records it.
    pub(crate) fn start_check(
        direction: Direction,
        fault: LinkFault,
        peer: String,
        path: &LinkPath,
    ) -> Self {
        Self::StartCheck {
            peer,
            check: StartCheck {
                direction,
                reason: fault.code(),
                local: path.local.to_string(),
                remote: render(&path.remote),
                allowed: path.allowed.to_string(),
            },
        }
    }
}

/// A start check's refusal of a link: the link's direction, the fault's code, the address the probe bound, the address
/// outside the set that the check saw, and the set, its IPs canonical and joined by commas, each as the transport
/// renders it.
#[derive(Debug, Clone, Serialize)]
pub(crate) struct StartCheck {
    direction: Direction,
    reason: &'static str,
    local: String,
    remote: String,
    allowed: String,
}

/// One open path's counters, as a `counters` line holds them.
#[derive(Debug, Clone, Serialize)]
pub(crate) struct Counters {
    direction: Direction,
    remote: String,
    selected: bool,
    rtt_us: u64,
    cwnd_bytes: u64,
    bandwidth_estimate_bps: Option<u64>,
    pacing_rate_bytes_per_s: Option<u64>,
    send_quantum_bytes: Option<u64>,
    congestion_events: u64,
    sent_packets: u64,
    sent_bytes: u64,
    lost_packets: u64,
    lost_bytes: u64,
    sent_plpmtud_probes: u64,
    lost_plpmtud_probes: u64,
    black_holes_detected: u64,
    current_mtu_bytes: u16,
    udp_tx_datagrams: u64,
    udp_tx_bytes: u64,
    udp_rx_datagrams: u64,
    udp_rx_bytes: u64,
}

impl Counters {
    /// The line of `path`, an open path of the link of `direction`.
    pub(crate) fn of(direction: Direction, path: &PathCounters) -> Self {
        let stats = &path.stats;
        Self {
            direction,
            remote: render(&path.remote),
            selected: path.selected,
            rtt_us: u64::try_from(stats.rtt.as_micros()).unwrap_or(u64::MAX),
            cwnd_bytes: stats.cwnd,
            bandwidth_estimate_bps: stats.bandwidth_estimate,
            pacing_rate_bytes_per_s: path.pacing_rate,
            send_quantum_bytes: path.send_quantum,
            congestion_events: stats.congestion_events,
            sent_packets: stats.sent_packets,
            sent_bytes: stats.sent_bytes,
            lost_packets: stats.lost_packets,
            lost_bytes: stats.lost_bytes,
            sent_plpmtud_probes: stats.sent_plpmtud_probes,
            lost_plpmtud_probes: stats.lost_plpmtud_probes,
            black_holes_detected: stats.black_holes_detected,
            current_mtu_bytes: stats.current_mtu,
            udp_tx_datagrams: stats.udp_tx.datagrams,
            udp_tx_bytes: stats.udp_tx.bytes,
            udp_rx_datagrams: stats.udp_rx.datagrams,
            udp_rx_bytes: stats.udp_rx.bytes,
        }
    }
}

/// One line of the record.
#[derive(Debug, Clone, Serialize)]
#[serde(tag = "line", rename_all = "snake_case")]
pub(crate) enum Line {
    Started {
        role: &'static str,
        address: String,
        round_ms: Option<u64>,
        decode: Option<Size>,
        prefill: Option<Size>,
        plan: Option<Size>,
        seconds: u64,
    },
    Go {
        predecessor: String,
        successor: String,
    },
    Link {
        direction: Direction,
        peer: String,
        local: String,
        remote: String,
    },
    Counters(Counters),
    Unopened {
        direction: Direction,
        peer: String,
        reason: &'static str,
        detail: String,
    },
    Refused(Refusal),
    Span {
        priority: &'static str,
        round: u64,
        bytes: usize,
        span_us: u64,
    },
    Broken {
        priority: &'static str,
        reason: &'static str,
    },
    Stalled {
        direction: Direction,
        waited_ms: u64,
    },
    Closed {
        direction: Direction,
        reason: &'static str,
        cause: &'static str,
        orderly: bool,
    },
    Summary {
        role: &'static str,
        rounds: u64,
        sent: Counts,
        received: Counts,
        receiving_us: Option<u64>,
        broken: u64,
        ended: bool,
        round_trip_ms: Option<RoundTrips>,
        clean: bool,
    },
}

/// A line as written, stamped with its time.
#[derive(Serialize)]
struct Stamped<'a> {
    at_ms: u64,
    #[serde(flatten)]
    line: &'a Line,
}

/// The open record, written a whole line at a time.
pub(crate) struct Record {
    file: File,
    path: PathBuf,
    started: Instant,
}

impl Record {
    /// Make the records folder if it is missing and create the record in it, refusing a record already there, so a
    /// probe never writes over another run's.
    pub(crate) async fn create(folder: &Path, started: Instant) -> io::Result<Self> {
        tokio::fs::create_dir_all(folder).await?;
        let path = folder.join(RECORD_FILE);
        let file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&path)
            .await?;
        Ok(Self {
            file,
            path,
            started,
        })
    }

    /// The record's path.
    pub(crate) fn path(&self) -> &Path {
        &self.path
    }

    /// Write `line` whole, stamped with the time since the probe started, and flush it, so a probe that is killed
    /// leaves every line before its last write.
    pub(crate) async fn write(&mut self, line: &Line) -> io::Result<()> {
        let at_ms = u64::try_from(self.started.elapsed().as_millis()).unwrap_or(u64::MAX);
        self.file.write_all(&rendered(at_ms, line)?).await?;
        self.file.flush().await
    }
}

/// `line` as the record holds it: one JSON object stamped with `at_ms`, then a newline.
fn rendered(at_ms: u64, line: &Line) -> io::Result<Vec<u8>> {
    let mut bytes = serde_json::to_vec(&Stamped { at_ms, line }).map_err(io::Error::other)?;
    bytes.push(b'\n');
    Ok(bytes)
}

#[cfg(test)]
#[expect(
    non_snake_case,
    reason = "the assertion id leads each test name, joined to the rest by a double underscore"
)]
mod tests;
