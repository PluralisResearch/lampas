//! The transport's settings, written once, each value beside the source that fixes it.
//!
//! [`PRODUCTION`] is what a stage runs; a test narrows a value with struct update syntax and keeps the rest. The shape
//! follows the pair benchmark's endpoint configuration (every number with its provenance), so a run can print what it
//! ran. A value joins the execution profile once a part reads it from the manifest.
//!
//! Every endpoint validates its settings when it binds, before it opens a socket or starts a task. A setting is
//! positive. It may narrow its production value and never widen it, since each production value is the bound its source
//! justifies. A value outside that range is refused by name, never clamped.

use std::fmt;
use std::time::Duration;

use pluralis_frame::PREFIX_LEN;

use crate::error::Error;
use crate::port::Priority;
use crate::wire::HELLO_LEN;

/// A value and the source that fixes it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Sourced<T> {
    /// The value.
    pub value: T,
    /// The document or measurement it comes from.
    pub source: &'static str,
}

const fn sourced<T>(value: T, source: &'static str) -> Sourced<T> {
    Sourced { value, source }
}

/// Bytes in one mebibyte.
const MIB: u64 = 1 << 20;

/// units: bytes; the largest decode frame a link accepts, which is also the most a QUIC burst may hold.
const DECODE_MAX_FRAME_BYTES: u64 = 2 * MIB;

/// units: bytes; the smallest ceiling of a QUIC burst limit, noq-proto's BBR initial window of ten 1,200 B
/// datagrams (RFC 9002 section 7.2). The limit starts there and never falls under it, and noq's pacer already sends
/// ten datagrams unpaced after an idle period, so a lower ceiling would set no limit at all.
const BURST_CEILING_FLOOR: u64 = 12_000;

/// The settings of one endpoint's links.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TransportConfig {
    /// Decode frames a receiver accepts ahead of consuming them. The value is both its credit
    /// window and the sender's pool size.
    pub decode_window: Sourced<u32>,
    /// Prefill frames a receiver accepts ahead of consuming them. The value is both its credit
    /// window and the sender's pool size.
    pub prefill_window: Sourced<u32>,
    /// The largest decode frame, prefix included, in bytes; a longer prefix is refused before any allocation.
    pub decode_max_frame_bytes: Sourced<u64>,
    /// The largest prefill frame, prefix included, in bytes; a longer prefix is refused before any allocation.
    pub prefill_max_frame_bytes: Sourced<u64>,
    /// The most prefill bytes the egress owner hands the transport while a decode frame could be waiting.
    pub prefill_queue_limit_bytes: Sourced<u32>,
    /// How long an accepting side waits for a link's two hellos before it drops the half-open link, and how long a TCP
    /// dialler's connect waits for the peer to answer; on TLS each bound covers the handshake too.
    pub hello_timeout: Sourced<Duration>,
    /// How long a sender that closes its link waits. It waits for its streams to take the frames it started, counted
    /// from the close, and, once it has ended its frame streams, for the receiver to end its credit streams.
    pub close_timeout: Sourced<Duration>,
    /// The in-process pipe size of the memory adapter, in bytes.
    pub memory_pipe_bytes: Sourced<usize>,
    /// Links an endpoint holds open but not yet accepted.
    pub accept_backlog: Sourced<u32>,
}

const DECODE_WINDOW: &str = "a ring serves at least as many concurrent sessions as it has stages plus its spares, \
    13 or 14 on an 11-stage DeepSeek V4 Pro ring, with one decode frame per session in flight on a hop; rounded up \
    to 16";
const PREFILL_WINDOW: &str =
    "double buffering: one prefill chunk consumed by the stage while the next arrives";
const DECODE_MAX: &str = "a decode frame holds K + 1 positions of 57,344 B on DeepSeek V4 Pro at bf16, 344,064 B at \
    K = 5, and MiMo's holds 491,520 B at K = 7; 2 MiB keeps a fourfold margin";
const PREFILL_MAX: &str = "a 128-position DeepSeek V4 Pro prefill chunk is 7.3 MB at bf16, and the scheduler's \
    control chunk is 32 positions; 16 MiB keeps a twofold margin over 128 positions";
const QUEUE_LIMIT: &str = "the bound on lower-priority bytes queued ahead of decode, 64 KiB, so a decode frame waits \
    at most 1.75 ms of serialisation at 300 Mbit/s";
const HELLO_TIMEOUT: &str = "the idle timeout of the QUIC settings, 3 s, so a half-open link is dropped, and a \
    connect that no peer answers is refused, as fast as a silent connection closes";
const CLOSE_TIMEOUT: &str = "the idle timeout of the QUIC settings, so a closing sender waits for a receiver that \
    takes nothing no longer than QUIC waits for a silent peer; it covers finishing the frames a close finds started, \
    one decode frame of 2 MiB and one prefill frame of 16 MiB, 1.51 s at 100 Mbit/s, and the receiver's reading what \
    the sender's kernel still holds after the close, at most Linux's default 4 MiB send buffer on each of the two TCP \
    connections, 0.67 s at 100 Mbit/s, each with a 150 ms round trip";
const PIPE: &str =
    "the queued-prefill bound, so the memory adapter buffers what the network adapters may queue";
const BACKLOG: &str =
    "a listen backlog of 64, the usual default; a ring hop accepts one link per neighbour";

/// The production settings.
pub const PRODUCTION: TransportConfig = TransportConfig {
    decode_window: sourced(16, DECODE_WINDOW),
    prefill_window: sourced(2, PREFILL_WINDOW),
    decode_max_frame_bytes: sourced(DECODE_MAX_FRAME_BYTES, DECODE_MAX),
    prefill_max_frame_bytes: sourced(16 * MIB, PREFILL_MAX),
    prefill_queue_limit_bytes: sourced(64 * 1024, QUEUE_LIMIT),
    hello_timeout: sourced(Duration::from_secs(3), HELLO_TIMEOUT),
    close_timeout: sourced(QUIC_PRODUCTION.idle_timeout.value, CLOSE_TIMEOUT),
    memory_pipe_bytes: sourced(64 * 1024, PIPE),
    accept_backlog: sourced(64, BACKLOG),
};

impl TransportConfig {
    /// Refuse, by name, the first setting outside its range. Each setting is positive and at most its production value,
    /// and a frame bound also holds the 14-byte prefix. A zero window or backlog would panic tokio's channel
    /// constructor, a zero slice would close every prefill write, a zero hello timeout would refuse every link, and a
    /// zero close timeout would cut every frame a close finds started. A value above its production one has no source,
    /// and a wider window lets a peer hold more memory than the pools were sized for.
    ///
    /// # Errors
    ///
    /// [`Error::Setting`] naming the setting and its range.
    pub fn validate(&self) -> Result<(), Error> {
        // invariant: the prefix length is 14, so the conversion is exact and the fallback never taken
        let prefix = u64::try_from(PREFIX_LEN).unwrap_or(u64::MAX);
        let limit = &PRODUCTION;
        within(
            "decode_window",
            self.decode_window.value,
            1,
            limit.decode_window.value,
        )?;
        within(
            "prefill_window",
            self.prefill_window.value,
            1,
            limit.prefill_window.value,
        )?;
        within(
            "decode_max_frame_bytes",
            self.decode_max_frame_bytes.value,
            prefix,
            limit.decode_max_frame_bytes.value,
        )?;
        within(
            "prefill_max_frame_bytes",
            self.prefill_max_frame_bytes.value,
            prefix,
            limit.prefill_max_frame_bytes.value,
        )?;
        within(
            "prefill_queue_limit_bytes",
            self.prefill_queue_limit_bytes.value,
            1,
            limit.prefill_queue_limit_bytes.value,
        )?;
        within(
            "hello_timeout",
            self.hello_timeout.value,
            SHORTEST,
            limit.hello_timeout.value,
        )?;
        within(
            "close_timeout",
            self.close_timeout.value,
            SHORTEST,
            limit.close_timeout.value,
        )?;
        within(
            "memory_pipe_bytes",
            self.memory_pipe_bytes.value,
            1,
            limit.memory_pipe_bytes.value,
        )?;
        within(
            "accept_backlog",
            self.accept_backlog.value,
            1,
            limit.accept_backlog.value,
        )
    }
}

/// The shortest hello or close timeout; zero would end every wait at once.
const SHORTEST: Duration = Duration::from_nanos(1);

/// The shortest QUIC keepalive is one millisecond, the unit noq-proto 1.4.0 sends the idle timeout
/// in (`IdleTimeout::try_from` takes `Duration::as_millis`).
const QUIC_SHORTEST: Duration = Duration::from_millis(1);

/// The shortest QUIC idle timeout leaves room for the shortest keepalive within a third of it.
/// Below 1 ms the idle timeout would go out as zero, which QUIC reads as no idle timeout at all, so
/// a peer that offers none too would hold a dead link open.
const QUIC_IDLE_SHORTEST: Duration = QUIC_SHORTEST.saturating_mul(PROBES_PER_IDLE_TIMEOUT);

/// The idle timeout as the two ends agree on it counts whole milliseconds, which is what noq-proto 1.4.0 sends.
fn on_the_wire(timeout: Duration) -> Duration {
    // invariant: the timeout passed its range check, at most 3 s for a link and 5 s for a probe's step, so its
    // milliseconds fit a u64 and the fallback is never taken
    Duration::from_millis(u64::try_from(timeout.as_millis()).unwrap_or(u64::MAX))
}

/// Refuse `value` outside `low..=high`, naming the setting.
pub(crate) fn within<T: Copy + PartialOrd + fmt::Debug>(
    setting: &'static str,
    value: T,
    low: T,
    high: T,
) -> Result<(), Error> {
    if value < low || value > high {
        return Err(Error::Setting {
            setting,
            value: format!("{value:?}"),
            range: format!("{low:?} to {high:?}"),
        });
    }
    Ok(())
}

/// Refuse a value for a setting recorded as absent. The adapter does not apply it, so a value would
/// be silently ignored.
fn absent<T: fmt::Debug>(setting: &'static str, value: Option<T>) -> Result<(), Error> {
    match value {
        None => Ok(()),
        Some(value) => Err(Error::Setting {
            setting,
            value: format!("{value:?}"),
            range: "none, since the adapter does not apply it".to_owned(),
        }),
    }
}

/// The congestion controller of the QUIC adapter.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Congestion {
    /// BBR version 3, as noq-proto implements it.
    Bbr3,
}

/// How the QUIC adapter's pacer spaces a link's flights.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Pacing {
    /// noq-proto 1.4.0's BBR version 3 as released: the pacer spaces every flight from its first packet.
    Stock,
    /// BBR version 3 with its application-limited marker set again by the acknowledgement that clears it while the
    /// sender still has nothing queued (noq issue #852), so an idle link's small packets can't lower its rate estimate.
    AppLimited,
    /// [`Pacing::AppLimited`] under a burst limit: a flight from quiescence sends up to the limit before the pacer
    /// spaces it, the limit learned from the bursts the path delivers.
    Burst {
        /// units: bytes; the most a burst may hold
        ceiling: u64,
    },
}

/// The QUIC adapter's endpoint settings, for Iroh 1.4.0 over noq 1.4.0.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QuicSettings {
    /// The application protocol both ends name in the TLS handshake.
    pub alpn: Sourced<&'static [u8]>,
    /// Bytes a receiver lets one stream have in flight.
    pub stream_receive_window: Sourced<u64>,
    /// Bytes a sender may hold unacknowledged across the connection.
    pub send_window: Sourced<u64>,
    /// The congestion controller.
    pub congestion: Sourced<Congestion>,
    /// How long the connection may receive nothing before it sends a probe, which also holds NAT mappings open.
    pub keep_alive: Sourced<Duration>,
    /// How long the connection may receive nothing before it is closed.
    pub idle_timeout: Sourced<Duration>,
    /// Packets later before a packet counts as lost; none keeps the library's.
    pub packet_threshold: Sourced<Option<u32>>,
    /// How the pacer spaces a link's flights.
    pub pacing: Sourced<Pacing>,
    /// How long a link waits on a relay path's event before it closes the connection, the relay failover deadline; none
    /// means no such deadline. The path watchdog that closes a link which leaves its manifest's addresses waits for
    /// nothing and takes no setting.
    pub watchdog: Sourced<Option<Duration>>,
    /// The decode stream's priority, above the prefill stream's.
    pub decode_priority: Sourced<i32>,
    /// The prefill stream's priority.
    pub prefill_priority: Sourced<i32>,
    /// Whether relays may carry the connection; a stage dials the manifest's direct addresses only.
    pub relays: Sourced<bool>,
    /// Whether noq may hand the socket several datagrams in one `sendmsg`, a UDP GSO (generic segmentation offload)
    /// send; when off, every `sendmsg` carries one datagram. Receiving is unchanged: noq-udp turns `UDP_GRO` on.
    pub segmentation_offload: Sourced<bool>,
    /// Whether the endpoint asks the local router for a public port mapping (Universal Plug and Play, NAT-PMP or
    /// PCP), which offers peers the mapped address as one more candidate.
    pub portmapper: Sourced<bool>,
}

const ALPN: &str = "the link protocol's own name and version, which a peer of another protocol refuses in the handshake";
const STREAM_WINDOW: &str = "8 MiB, the bandwidth-delay product of 300 Mbit/s at 200 ms and the tuned arm of the \
    pair benchmark; on a measured ring the shipped 1.25 MB window held frames back on a long leg";
const SEND_WINDOW: &str = "twice the stream window, so prefill's unacknowledged bytes, up to one stream window, \
    leave a stream window for decode's writes; the receiver's stream window is what bounds those bytes, so this holds \
    when both ends run the same settings, as every node of a ring does";
const CONGESTION: &str = "BBR, the tuned arm: on the measured eleven-site ring, Iroh's lap at K = 3 took 155 ms under \
    BBR against 203 ms under CUBIC";
const KEEP_ALIVE: &str = "1 s, so a silent peer is noticed in seconds; \
    it applies to the whole connection, while Iroh's own path timers keep their 5 s heartbeat";
const IDLE: &str = "3 s, three keep-alive intervals, so a silent peer is dropped in seconds against noq's \
    30 s default; it applies to the whole connection, and Iroh's own path timers keep their 15 s path idle timeout";
const THRESHOLD: &str = "the library's default of 3 packets (RFC 9002 section 6.1.1)";
const PACING: &str = "stock, noq-proto 1.4.0's BBRv3 as released: rings across boxes run TCP inside TLS, \
    and the application-limited renewal and the burst limit stay off until a ring's numbers show either one \
    faster with no loss added";
const WATCHDOG: &str = "none: with relays disabled a link has no relay path to fail over to, and \
    the 3 s idle timeout closes it when it falls silent; the path watchdog, which closes a link that opens or selects \
    a path outside its manifest's addresses, waits for nothing, so this deadline arrives with the relays";
const PRIORITIES: &str = "decode above prefill on one connection, so noq sends decode bytes first: prefill never \
    blocks decode";
const RELAYS: &str = "off: a stage dials the manifest's direct addresses, and n0's public relays are not \
    used";
const SEGMENTATION_OFFLOAD: &str = "off: a three-network Flash ring lost its head-to-body link at ring start because \
    the body never received the multi-datagram sends of the head, a KVM guest whose virtio NIC negotiated UDP \
    segmentation offload, while the head's single datagrams arrived. A box run on the same two machines placed the \
    loss on the head's sends, whose segments crossed every router out to the seventh hop yet were discarded by the \
    body's host, whatever its receive offload, and drew no answer from Google's STUN server, which answered the body's \
    own batches; with offload off at the head alone the pair kept every frame. Once a lost batch leaves the congestion \
    window full while frame bytes wait, noq sends only its loss probes, two at a time in one batch, so the peer hears \
    nothing and closes the link at its idle timeout. On a path that drops only those sends, offload off keeps every \
    frame (IROH-9). A 262,650 B frame then takes 185 sendmsg calls instead of 19 and about 220 us more of the sender's \
    CPU, and a 198,185 B Flash decode frame 130 us more, measured on loopback; the copies per hop stay the same";
const PORTMAPPER: &str = "off: a mapped port is one more address a peer can reach, and NAT traversal moves a link to \
    any address that answers, while a test ring's hop is proven for the one address pair its route trace covers; it \
    stays off until a network class needs a mapping";

/// The production QUIC settings.
pub const QUIC_PRODUCTION: QuicSettings = QuicSettings {
    alpn: sourced(b"pluralis/frame/1", ALPN),
    stream_receive_window: sourced(8 * MIB, STREAM_WINDOW),
    send_window: sourced(16 * MIB, SEND_WINDOW),
    congestion: sourced(Congestion::Bbr3, CONGESTION),
    keep_alive: sourced(Duration::from_secs(1), KEEP_ALIVE),
    idle_timeout: sourced(Duration::from_secs(3), IDLE),
    packet_threshold: sourced(None, THRESHOLD),
    pacing: sourced(Pacing::Stock, PACING),
    watchdog: sourced(None, WATCHDOG),
    decode_priority: sourced(1, PRIORITIES),
    prefill_priority: sourced(0, PRIORITIES),
    relays: sourced(false, RELAYS),
    segmentation_offload: sourced(false, SEGMENTATION_OFFLOAD),
    portmapper: sourced(false, PORTMAPPER),
};

/// The QUIC connection receive window, in bytes, of a link that waits for `accept` covers its two hellos and nothing
/// more. The accepting side reads nothing past the hellos and grants no credit until `accept` takes the link, which
/// then widens the window to the production one, two stream windows of 8 MiB. Anyone can complete an Iroh handshake, so
/// the window is the budget of a stranger's connections. At most, that is the accept backlog's 64 handshakes, its 64
/// waiting links and the one the acceptor holds, 129 connections of 48 bytes each, about 6 KiB of stream data, beside
/// each connection's own QUIC state. A link started at once, at the production window, let each park 16 MiB in noq's
/// buffers and 64 MiB in its frame pools.
pub const PENDING_RECEIVE_WINDOW: usize = HELLO_LEN * Priority::ALL.len();

/// The fewest packets later before a packet counts as lost that RFC 9002 section 6.1.1 allows (it recommends 3, the
/// smallest value TCP's fast retransmit uses), so reordering alone does not trigger a retransmission.
const PACKET_THRESHOLD_FLOOR: u32 = 3;

/// The send window holds at least one stream window per stream of a link. Prefill's unacknowledged bytes take up to one
/// stream window, and decode's writes need room beside them. noq's stream priorities order the two only once both fit.
const SEND_WINDOW_STREAMS: usize = Priority::ALL.len();

/// One idle timeout holds at least as many keep-alive intervals as the ratio of Iroh's own path timers, a 15 s path
/// idle timeout over a 5 s heartbeat. A silent peer gets a probe after one interval, and loss recovery has the rest of
/// the idle timeout to resend a lost probe before the link closes.
pub(crate) const PROBES_PER_IDLE_TIMEOUT: u32 = 3;

impl QuicSettings {
    /// Refuse, by name, the first QUIC setting outside its range. A window is positive and at most its production
    /// value. The send window holds at least two stream windows, since prefill holds up to one stream window
    /// unacknowledged and a smaller send window would let it block decode's writes. The idle timeout is at least 3 ms
    /// and at most its production value, which leaves room for a keepalive of 1 ms, the unit it goes out in, within a
    /// third of it. The keepalive is at least 1 ms and at most a third of the idle timeout as the two ends agree on it,
    /// in whole milliseconds, so loss recovery has two more intervals to resend a lost probe. A packet threshold is at
    /// least 3, and decode stays above prefill. Segmentation offload stays off, its production value, since a path that
    /// loses multi-datagram sends closes a link that makes them. The portmapper stays off, its production value, since
    /// a mapped port is an address no route trace proved. Pacing takes any of its modes, since they're the switch a run
    /// turns on, and a burst ceiling is at least the initial window and at most the largest decode frame. A setting
    /// recorded as absent (the watchdog, relays) keeps its absence, since the adapter does not apply it.
    /// The window and keepalive bounds assume the peer runs the same settings, as every node of a ring does. Its stream
    /// window bounds prefill's unacknowledged bytes, and the shorter of the two idle timeouts applies.
    ///
    /// # Errors
    ///
    /// [`Error::Setting`] naming the setting and its range.
    pub fn validate(&self) -> Result<(), Error> {
        let limit = &QUIC_PRODUCTION;
        within(
            "stream_receive_window",
            self.stream_receive_window.value,
            1,
            limit.stream_receive_window.value,
        )?;
        // invariant: a link has two streams, so the count fits a u64 and the fallback is never taken
        let streams = u64::try_from(SEND_WINDOW_STREAMS).unwrap_or(u64::MAX);
        within(
            "send_window",
            self.send_window.value,
            self.stream_receive_window.value.saturating_mul(streams),
            limit.send_window.value,
        )?;
        within(
            "idle_timeout",
            self.idle_timeout.value,
            QUIC_IDLE_SHORTEST,
            limit.idle_timeout.value,
        )?;
        // invariant: the divisor is a positive constant, so the fallback is never taken
        let keep_alive_ceiling = on_the_wire(self.idle_timeout.value)
            .checked_div(PROBES_PER_IDLE_TIMEOUT)
            .unwrap_or(Duration::ZERO);
        within(
            "keep_alive",
            self.keep_alive.value,
            QUIC_SHORTEST,
            keep_alive_ceiling,
        )?;
        if let Some(threshold) = self.packet_threshold.value {
            within(
                "packet_threshold",
                threshold,
                PACKET_THRESHOLD_FLOOR,
                u32::MAX,
            )?;
        }
        if self.decode_priority.value <= self.prefill_priority.value {
            return Err(Error::Setting {
                setting: "decode_priority",
                value: format!("{:?}", self.decode_priority.value),
                range: format!(
                    "above the prefill priority, {:?}",
                    self.prefill_priority.value
                ),
            });
        }
        within(
            "segmentation_offload",
            self.segmentation_offload.value,
            false,
            limit.segmentation_offload.value,
        )?;
        within(
            "portmapper",
            self.portmapper.value,
            false,
            limit.portmapper.value,
        )?;
        if let Pacing::Burst { ceiling } = self.pacing.value {
            within(
                "pacing",
                ceiling,
                BURST_CEILING_FLOOR,
                DECODE_MAX_FRAME_BYTES,
            )?;
        }
        absent("watchdog", self.watchdog.value)?;
        absent("relays", self.relays.value.then_some(true))
    }
}

/// The TLS adapter's settings, beside the link settings every adapter shares; its handshake and its hellos share the
/// hello timeout.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TlsSettings {
    /// The application protocol both ends name in the handshake.
    pub alpn: Sourced<&'static [u8]>,
    /// The bytes rustls holds for one connection, plaintext and sealed each, before a write waits for the socket.
    pub buffer_limit: Sourced<usize>,
    /// How long a connection may hold data its peer has not acknowledged, or hear nothing from it, before it closes.
    pub user_timeout: Sourced<Duration>,
    /// The pads that keep a link's decode window open while its decode connection idles.
    pub keep_warm: crate::keep_warm::KeepWarm,
}

const TLS_ALPN: &str = "the link protocol's name and version, as the QUIC adapter names it, since both carry the \
    same hello and frames; a peer of another protocol refuses in the handshake";
const BUFFER_LIMIT: &str = "64 KiB, rustls's default, set on every connection: tokio-rustls hands rustls at most this \
    much plaintext before it writes the sealed records to the socket, so the kernel sends one piece while the next is \
    sealed and only a frame's first and last pieces add to its span, about 32 us a hop for a 345,289 B DeepSeek V4 \
    Pro decode frame; with no limit a frame is sealed whole first, about 201 us a hop and 1.16% of Pro's round";
const USER_TIMEOUT: &str = "330 s, the engine's send wait (`SEND_WAIT_S`, its 300 s result deadline plus a tenth), \
    which it must equal, so the engine ends a stalled ring before TCP ends a link: a hop collapsing under loss still \
    acknowledges, but one in loss recovery past the timeout aborts at its next retransmission. RFC 9293 section 3.8.3 \
    puts TCP's give-up time at 100 s or more, and RFC 5482 section 3.1 keeps a floor against transient conditions";

/// The production TLS settings.
pub const TLS_PRODUCTION: TlsSettings = TlsSettings {
    alpn: sourced(QUIC_PRODUCTION.alpn.value, TLS_ALPN),
    buffer_limit: sourced(64 * 1024, BUFFER_LIMIT),
    user_timeout: sourced(Duration::from_secs(330), USER_TIMEOUT),
    keep_warm: crate::keep_warm::KEEP_WARM_PRODUCTION,
};

/// The shortest TLS user timeout is one millisecond, the unit Linux takes `TCP_USER_TIMEOUT` in; zero would mean the
/// kernel's own retransmission limit, about 15 minutes.
const USER_TIMEOUT_SHORTEST: Duration = Duration::from_millis(1);

impl TlsSettings {
    /// Refuse, by name, the first TLS setting outside its range. The buffer limit is at least one byte and at most
    /// 64 KiB: rustls takes no plaintext under a limit of zero, so every write would wait forever, and a wider limit
    /// seals more of a frame before its first byte leaves. A limit of none, under which rustls seals a frame whole
    /// before it sends, has no value here. The user timeout is at least 1 ms and at most 330 s, since zero turns it off.
    ///
    /// # Errors
    ///
    /// [`Error::Setting`] naming the setting and its range.
    pub fn validate(&self) -> Result<(), Error> {
        let limit = &TLS_PRODUCTION;
        within(
            "buffer_limit",
            self.buffer_limit.value,
            1,
            limit.buffer_limit.value,
        )?;
        within(
            "user_timeout",
            self.user_timeout.value,
            USER_TIMEOUT_SHORTEST,
            limit.user_timeout.value,
        )?;
        self.keep_warm.validate()
    }
}

/// The network probe's endpoint settings, apart from a stage's [`QuicSettings`]: each probe connection carries one
/// measurement and closes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ProbeSettings {
    /// The protocol a prober and a responder name; a responder writes back the address the connection arrived from.
    pub alpn: Sourced<&'static [u8]>,
    /// The protocol of a dial-back, which a prober accepts only while it waits for one.
    pub dial_back_alpn: Sourced<&'static [u8]>,
    /// How long each step waits for its answer, which is also the probe connections' idle timeout.
    pub step: Sourced<Duration>,
    /// How long a prober waits for the dial-back it asked for.
    pub dial_back_wait: Sourced<Duration>,
    /// The probe connections' keepalive.
    pub keep_alive: Sourced<Duration>,
    /// Answers a responder holds open at once; a connection past them is refused before its handshake.
    pub answers_in_flight: Sourced<usize>,
}

const PROBE_ALPN: &str = "the probe's own protocol name, so no stage's endpoint answers a probe and no responder \
    takes a frame link";
const DIAL_BACK_ALPN: &str =
    "a protocol of its own, so a prober never takes a responder's answer for a dial-back";
const PROBE_STEP: &str = "5 s, which covers a QUIC Initial's resends at about 1 s and 3 s, as placement's TCP probe \
    covers a SYN's (placement/probe.py, CONNECT_TIMEOUT_S)";
const DIAL_BACK_WAIT: &str = "15 s: placement reads the request over ssh, starts the dial-back on another machine \
    over ssh, and that dial-back has its own 5 s step";
const PROBE_KEEP_ALIVE: &str = "1 s, the stage's keepalive, a third of the step";
const ANSWERS: &str =
    "64, the stage acceptor's backlog: a placement probes at most a ring's candidates at once";

/// The production probe settings.
pub const PROBE_PRODUCTION: ProbeSettings = ProbeSettings {
    alpn: sourced(b"pluralis/probe/1", PROBE_ALPN),
    dial_back_alpn: sourced(b"pluralis/probe-dial-back/1", DIAL_BACK_ALPN),
    step: sourced(Duration::from_secs(5), PROBE_STEP),
    dial_back_wait: sourced(Duration::from_secs(15), DIAL_BACK_WAIT),
    keep_alive: sourced(Duration::from_secs(1), PROBE_KEEP_ALIVE),
    answers_in_flight: sourced(64, ANSWERS),
};

impl ProbeSettings {
    /// Refuse, by name, the first probe setting outside its range. Each may only narrow its production value: the
    /// step is at least 3 ms and at most 5 s, the dial-back wait at least one step and at most 15 s, the keepalive at
    /// least 1 ms and at most a third of the step, and a responder holds at least one answer and at most 64.
    ///
    /// # Errors
    ///
    /// [`Error::Setting`] naming the setting and its range.
    pub fn validate(&self) -> Result<(), Error> {
        let limit = &PROBE_PRODUCTION;
        within(
            "step",
            self.step.value,
            QUIC_IDLE_SHORTEST,
            limit.step.value,
        )?;
        within(
            "dial_back_wait",
            self.dial_back_wait.value,
            self.step.value,
            limit.dial_back_wait.value,
        )?;
        // invariant: the divisor is a positive constant, so the fallback is never taken
        let keep_alive_ceiling = on_the_wire(self.step.value)
            .checked_div(PROBES_PER_IDLE_TIMEOUT)
            .unwrap_or(Duration::ZERO);
        within(
            "keep_alive",
            self.keep_alive.value,
            QUIC_SHORTEST,
            keep_alive_ceiling,
        )?;
        within(
            "answers_in_flight",
            self.answers_in_flight.value,
            1,
            limit.answers_in_flight.value,
        )
    }
}
