//! The decode keep-warm pads a TLS link's decode connection while it idles, so TCP keeps the window a decode frame
//! needs through a prefill.
//!
//! Linux restarts an idle connection's window. Once nothing is in flight and the last data left more than an RTO ago,
//! each whole RTO of the idle halves it, to no fewer than 10 segments, and window validation (RFC 2861) moves a window
//! the sender doesn't fill toward what it used (`tcp_cwnd_restart` and `tcp_cwnd_validate`, `net/ipv4/tcp_output.c`).
//! A decode connection idles through each prefill, so without pads the first decode round after one pays slow start
//! again, 3 to 4 extra round trips a hop for V4 Pro. The egress owner writes a pad
//! ([`crate::wire::encode_pad`]) each time the decode connection has idled the keep-warm idle, while the link has sent
//! a frame of either priority within the keep-warm window. Once a prefill slice has left since the decode
//! connection's last send, a pad is as long as the largest decode frame the link has sent, so validation keeps the
//! window a frame wide; otherwise it's the 14-byte prefix alone, which resets the idle clock. No pad leaves before the
//! link's first decode frame, which has no window to keep and no length to size one from. The receiver drops a pad
//! before it takes a buffer or a credit (`ingress.rs`), as QUIC's PING and PADDING frames count against no
//! flow-control limit (RFC 9000 sections 19.1 and 19.2). A pad is written whole from a static block of zeros, so it
//! allocates nothing and its bytes are copied only into the stream, as a frame's are; a decode frame that becomes
//! ready meanwhile waits for its rest.

use std::time::Duration;

use pluralis_frame::PREFIX_LEN;
use tokio::io::AsyncWriteExt;
use tokio::time::Instant;

use crate::config::{Sourced, within};
use crate::error::Error;
use crate::link::{Writer, usize_from};
use crate::wire::encode_pad;

/// The decode keep-warm's settings, part of [`crate::TlsSettings`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KeepWarm {
    /// Whether a link pads its decode connection at all; off in production until a ring's numbers set it, so a run
    /// turns it on.
    pub decode_keep_warm: Sourced<bool>,
    /// How long the decode connection idles before a pad leaves on it.
    pub keep_warm_idle: Sourced<Duration>,
    /// How long after the link's last frame, of either priority, pads go on falling due.
    pub keep_warm_window: Sourced<Duration>,
}

const DECODE_KEEP_WARM: &str = "off: Flash's ring measures the first decode round after a prefill with it off and \
    on, and that measurement sets it before the final benchmarks (Erfan, 21 Nov, option (b)); without it that round \
    restarts each hop's window, 3 to 4 extra round trips a hop and 190 to 253 ms a request for DeepSeek V4 Pro \
    (modelled); memory, TCP and QUIC links never pad";
const KEEP_WARM_IDLE: &str = "185 ms, Linux's 200 ms floor on the RTO (TCP_RTO_MIN, include/net/tcp.h) less 15: every \
    hop's RTO is at least its smoothed round trip plus 200 ms, so a pad leaves before any restart without reading \
    TCP_INFO, and V4 Pro's decode, which idles 169 to 175 ms between frames, sends none";
const KEEP_WARM_WINDOW: &str = "2 s, more than ten of V4 Pro's rounds, so a slow round never stops the pads, and a \
    link with nothing to send goes quiet within seconds";

/// The production keep-warm settings.
pub const KEEP_WARM_PRODUCTION: KeepWarm = KeepWarm {
    decode_keep_warm: Sourced {
        value: false,
        source: DECODE_KEEP_WARM,
    },
    keep_warm_idle: Sourced {
        value: Duration::from_millis(185),
        source: KEEP_WARM_IDLE,
    },
    keep_warm_window: Sourced {
        value: Duration::from_secs(2),
        source: KEEP_WARM_WINDOW,
    },
};

/// The shortest keep-warm idle is one millisecond, the unit of tokio's timer.
const IDLE_SHORTEST: Duration = Duration::from_millis(1);

impl KeepWarm {
    /// Refuse, by name, the first keep-warm setting outside its range. The switch takes either value, since it's the
    /// switch a run turns on. The idle is at least 1 ms and at most 185 ms, since a longer one could let Linux's 200 ms
    /// floor on the RTO restart the window before the pad leaves. The window is at least the idle, since no pad could
    /// fall due within a shorter one, and at most 2 s.
    ///
    /// # Errors
    ///
    /// [`Error::Setting`] naming the setting and its range.
    pub fn validate(&self) -> Result<(), Error> {
        let limit = &KEEP_WARM_PRODUCTION;
        within(
            "keep_warm_idle",
            self.keep_warm_idle.value,
            IDLE_SHORTEST,
            limit.keep_warm_idle.value,
        )?;
        within(
            "keep_warm_window",
            self.keep_warm_window.value,
            self.keep_warm_idle.value,
            limit.keep_warm_window.value,
        )
    }
}

/// A block of zeros each pad's body is written from.
static ZEROS: [u8; 64 * 1024] = [0; 64 * 1024];

/// The egress owner's record of what its link has sent, which sets when the next pad falls due and how long it is.
pub(crate) struct Pads {
    /// The keep-warm's settings with its switch on; none on a link that doesn't pad, whose record notes nothing and
    /// never falls due.
    keep_warm: Option<KeepWarm>,
    /// When the decode connection last took a frame or a pad whole; none before its first frame.
    decode_sent: Option<Instant>,
    /// When the link last handed a stream a frame's bytes, of either priority.
    frame_sent: Option<Instant>,
    /// The largest decode frame the link has sent, prefix included, in bytes.
    largest: usize,
    /// Whether a prefill slice has left since the decode connection's last send.
    prefill_flowed: bool,
}

impl Pads {
    /// The record of a link whose sender pads under `keep_warm` when its switch is on, and of a link that doesn't pad
    /// when it's off or there is none.
    pub(crate) fn new(keep_warm: Option<KeepWarm>) -> Self {
        Self {
            keep_warm: keep_warm.filter(|keep_warm| keep_warm.decode_keep_warm.value),
            decode_sent: None,
            frame_sent: None,
            largest: 0,
            prefill_flowed: false,
        }
    }

    /// Note a decode frame of `length` bytes written whole now.
    pub(crate) fn decode_frame(&mut self, length: usize) {
        if self.keep_warm.is_none() {
            return;
        }
        let now = Instant::now();
        self.largest = self.largest.max(length);
        self.decode_sent = Some(now);
        self.frame_sent = Some(now);
        self.prefill_flowed = false;
    }

    /// Note a prefill slice handed to its stream now.
    pub(crate) fn prefill_slice(&mut self) {
        if self.keep_warm.is_none() {
            return;
        }
        self.frame_sent = Some(Instant::now());
        self.prefill_flowed = true;
    }

    /// When the next pad falls due, read at `now`: the idle after the decode connection's last send, as long as both
    /// that time and `now` are within the window after the link's last frame. A due time in the past means at once, as
    /// when a prefill frame reopens the window of a link that had gone quiet. None before the first decode frame and
    /// once the pads have stopped, an owner that wakes past the window included.
    pub(crate) fn due(&self, now: Instant) -> Option<Instant> {
        let keep_warm = self.keep_warm?;
        let due = self
            .decode_sent?
            .checked_add(keep_warm.keep_warm_idle.value)?;
        let stop = self
            .frame_sent?
            .checked_add(keep_warm.keep_warm_window.value)?;
        (due <= stop && now <= stop).then_some(due)
    }

    /// The length of the next pad, the bytes after its prefix: the largest decode frame's less the prefix once prefill
    /// has flowed since the decode connection's last send, and none otherwise.
    pub(crate) fn next_length(&self) -> u32 {
        let length = if self.prefill_flowed {
            self.largest.saturating_sub(PREFIX_LEN)
        } else {
            0
        };
        // invariant: the largest decode frame passed the decode bound, at most 2 MiB, so its length fits a u32 and the
        // fallback is never taken
        u32::try_from(length).unwrap_or(0)
    }

    /// Note a pad written whole now, so the next idle counts from its end.
    pub(crate) fn pad_written(&mut self) {
        self.decode_sent = Some(Instant::now());
        self.prefill_flowed = false;
    }
}

/// Write a pad whose prefix says `length` bytes follow, then those bytes from [`ZEROS`], and flush it.
pub(crate) async fn write_pad(writer: &mut Writer, length: u32) -> std::io::Result<()> {
    writer.write_all(&encode_pad(length)).await?;
    let mut left = usize_from(length);
    while left > 0 {
        let piece = left.min(ZEROS.len());
        // invariant: the piece is at most the block's length, so the fallback is never taken
        writer.write_all(ZEROS.get(..piece).unwrap_or(&[])).await?;
        left = left.saturating_sub(piece);
    }
    writer.flush().await
}
