//! A burst limit over a link's congestion controller, so a frame leaves in one flight once its path has carried a
//! flight that size.
//!
//! A stage sends one frame and then waits for the ring's round, so its link is application-limited: the sender runs
//! out of data before the path fills. BBR paces every packet from its bandwidth estimate, and an application-limited
//! flow can't show a rate above one frame per round trip, so the pacer spreads each frame over about one round trip
//! whatever the path's rate. RFC 9002 section 7.7 lets a sender that knows its path absorbs a burst send one above
//! the initial window. [`BurstController`] learns that knowledge from deliveries and leaves the rest to the
//! controller it wraps:
//!
//! - **Quiescence.** While the path holds none of the link's bytes, the next flight may send up to the burst limit
//!   before the pacer spaces anything. The limit starts at the controller's initial window, the burst RFC 9002
//!   allows any sender.
//! - **Growth.** A flight that sent more than its limit, and whose burst arrived, doubles the limit, as slow start
//!   doubles a window, and the limit never passes the ceiling. The burst is the flight's packets on its credit, which
//!   leave back to back only when the frame is written whole: credit spent in pieces counts as one burst too, so a
//!   growth shows the path took the flight, not one train of its size. A burst can pass its limit by eleven
//!   datagrams, the packet that spends the last credit and the pacer's own ten.
//! - **Loss.** A burst that loses more than one packet and more than 2% of its bytes (BBR's own loss threshold), or
//!   whose flight the path marks with ECN, was too large for some queue on the path: the limit falls to 0.7 of the
//!   bytes the path took before its first loss, and never rises. From there it grows by one initial window a
//!   flight, up to two windows under what the path took, where it holds, and it tries one window more only every
//!   63rd flight. Loss under the threshold is taken as the path's random loss and leaves the limit alone. Persistent
//!   congestion returns it to the initial window.
//! - **Everything else is the wrapped controller's.** Its window bounds the bytes in flight, a burst included, and
//!   its rate paces whatever a flight sends past the limit and every flight that starts before the last one is
//!   acknowledged, so a transfer longer than the limit is paced past its first burst.
//!
//! noq reports congestion marks by acknowledgement, not by packet: each call names the largest packet the
//! acknowledgement newly covers, which is often one the pacer sent after the burst, and the marks of the
//! acknowledgement that empties the path come after the call that finds it empty. So a mark counts against the
//! flight from the burst's first packet on, and one that arrives after its flight was judged judges it again.
//!
//! The limit doesn't decay while a link idles: the path is the one that carried the last burst, and a path that
//! stopped absorbing it cuts the limit on the first loss.
//!
//! The shape follows two precedents. QUICHE's pacing sender grants 10 unpaced packets after quiescence, and msquic's
//! CUBIC hands a sender back from idle its whole free window; here the grant is learned between the two. Left out:
//! a rate floor from a probed bandwidth, which needs a measurement the link doesn't have and ignores loss.

use std::any::Any;
use std::sync::Arc;
use std::time::{Duration, Instant};

use noq_proto::RttEstimator;
use noq_proto::congestion::{Controller, ControllerFactory, ControllerMetrics};

/// units: per second; the rate reported to noq's pacer while a flight has burst credit is the credit's bytes this
/// many times a second, since noq has no way to switch pacing off for a controller that reports a rate. The
/// pacer's bucket holds 2 ms of the reported rate, between 10 and 256 datagrams, so it holds 8 times the credit up
/// to 256 datagrams and never delays a packet the credit covers: a credit under 256 datagrams leaves from the bucket
/// alone, and a larger one refills the bucket at 256 datagrams every 250 us, faster than a sender drains it. The
/// bucket shrinks with the credit, so when the credit ends the pacer holds at most its usual ten datagrams, which
/// leave with the burst.
const CREDIT_RATE: u64 = 4_000;

/// Flights the limit holds under a size the path refused before it tries one initial window past it; BBR waits up
/// to 63 round trips between its own bandwidth probes (draft-ietf-ccwg-bbr, the Reno coexistence bound).
const HOLD: u32 = 63;

/// A burst is too large when more than one byte in this many is lost: 2%, BBR's loss threshold
/// (draft-ietf-ccwg-bbr, `BBR.LossThresh`), under which loss is taken as the path's own.
const LOSS_TOLERANCE: u64 = 50;

/// The share the limit falls to of what the path took of a punished burst, 0.7, BBR's and CUBIC's multiplicative
/// decrease.
const DECREASE: (u64, u64) = (7, 10);

/// Builds a [`BurstController`] over each controller `inner` builds.
pub(crate) struct BurstFactory {
    inner: Arc<dyn ControllerFactory + Send + Sync>,
    /// units: bytes; the most any burst may hold
    ceiling: u64,
}

impl BurstFactory {
    /// A factory whose controllers burst at most `ceiling` bytes, over the controllers of `inner`.
    pub(crate) fn new(inner: Arc<dyn ControllerFactory + Send + Sync>, ceiling: u64) -> Self {
        Self { inner, ceiling }
    }
}

impl ControllerFactory for BurstFactory {
    fn build(self: Arc<Self>, now: Instant, current_mtu: u16) -> Box<dyn Controller> {
        let inner = Arc::clone(&self.inner).build(now, current_mtu);
        let limit = Limit::new(inner.initial_window(), self.ceiling);
        Box::new(BurstController { inner, limit })
    }
}

/// A congestion controller that forwards every call to the one it wraps and reports no pacing while a flight has
/// burst credit.
#[derive(Debug)]
pub(crate) struct BurstController {
    inner: Box<dyn Controller>,
    limit: Limit,
}

impl BurstController {
    /// The wrapped controller's metrics: the rate and the quantum a flight is paced by once its burst is spent.
    pub(crate) fn paced_metrics(&self) -> ControllerMetrics {
        self.inner.metrics()
    }
}

impl Controller for BurstController {
    fn on_sent(&mut self, now: Instant, bytes: u64, largest_pn: u64) {
        self.inner.on_sent(now, bytes, largest_pn);
    }

    fn on_packet_sent(&mut self, now: Instant, bytes: u16, pn: u64) {
        self.limit.sent(u64::from(bytes), pn);
        self.inner.on_packet_sent(now, bytes, pn);
    }

    fn on_cwnd_limited(&mut self) {
        self.inner.on_cwnd_limited();
    }

    fn on_ack(
        &mut self,
        now: Instant,
        sent: Instant,
        bytes: u64,
        pn: u64,
        app_limited: bool,
        rtt: &RttEstimator,
    ) {
        self.inner.on_ack(now, sent, bytes, pn, app_limited, rtt);
    }

    fn on_end_acks(
        &mut self,
        now: Instant,
        in_flight: u64,
        app_limited: bool,
        largest_packet_num_acked: Option<u64>,
    ) {
        self.inner
            .on_end_acks(now, in_flight, app_limited, largest_packet_num_acked);
        if in_flight == 0 {
            self.limit.quiescent();
        }
    }

    fn on_congestion_event(
        &mut self,
        now: Instant,
        sent: Instant,
        is_persistent_congestion: bool,
        is_ecn: bool,
        lost_bytes: u64,
        largest_lost_pn: u64,
    ) {
        self.inner.on_congestion_event(
            now,
            sent,
            is_persistent_congestion,
            is_ecn,
            lost_bytes,
            largest_lost_pn,
        );
        if is_ecn {
            self.limit.marked(largest_lost_pn);
        }
        if is_persistent_congestion {
            self.limit.collapsed();
        }
    }

    fn on_packet_lost(&mut self, lost_bytes: u16, pn: u64, now: Instant) {
        self.limit.lost(u64::from(lost_bytes), pn);
        self.inner.on_packet_lost(lost_bytes, pn, now);
    }

    fn on_spurious_congestion_event(&mut self) {
        self.inner.on_spurious_congestion_event();
    }

    fn on_mtu_update(&mut self, new_mtu: u16) {
        self.inner.on_mtu_update(new_mtu);
    }

    fn on_ack_frequency_update(
        &mut self,
        ack_eliciting_threshold: u64,
        requested_max_ack_delay: Duration,
    ) {
        self.inner
            .on_ack_frequency_update(ack_eliciting_threshold, requested_max_ack_delay);
    }

    fn window(&self) -> u64 {
        self.inner.window()
    }

    fn metrics(&self) -> ControllerMetrics {
        let mut metrics = self.inner.metrics();
        if let Some(rate) = self.limit.rate() {
            metrics.pacing_rate = Some(rate);
            // why: a send quantum bounds one batch of datagrams by the pacing rate, which a burst doesn't have
            metrics.send_quantum = None;
        }
        metrics
    }

    fn clone_box(&self) -> Box<dyn Controller> {
        Box::new(Self {
            inner: self.inner.clone_box(),
            limit: self.limit.clone(),
        })
    }

    fn initial_window(&self) -> u64 {
        self.inner.initial_window()
    }

    fn into_any(self: Box<Self>) -> Box<dyn Any> {
        self
    }
}

/// The packets one flight sent unpaced: those on its credit, and the pacer's own ten datagrams after them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Burst {
    /// The first packet number of the burst.
    first: u64,
    /// The last packet number of the burst.
    last: u64,
    /// units: bytes of the burst
    sent: u64,
    /// units: bytes of the burst declared lost
    lost: u64,
    /// The packets of the burst declared lost.
    drops: u64,
    /// The lowest packet number of the burst declared lost.
    first_lost: Option<u64>,
    /// Whether the path marked congestion (ECN) on a packet of the flight.
    marked: bool,
    /// Whether the flight sent a packet after its credit ran out, so it had more to send than the limit.
    exceeded: bool,
}

impl Burst {
    /// Whether the path showed the burst was too large for it. One lost packet never does: a queue that a burst
    /// overflows drops a run of packets, and one packet is 10% of an initial window's burst.
    fn punished(&self) -> bool {
        self.marked || (self.drops > 1 && self.lost.saturating_mul(LOSS_TOLERANCE) > self.sent)
    }

    /// units: bytes; what the path took of the burst before it refused any: the bytes ahead of the first lost packet,
    /// at the burst's mean packet size, or the whole burst when the path only marked it. A queue that overflows
    /// drops from the packet that finds it full, so this is the burst that would have fitted.
    fn fitted(&self) -> u64 {
        let Some(first_lost) = self.first_lost else {
            return self.sent;
        };
        let packets = self.last.saturating_sub(self.first).saturating_add(1);
        let ahead = first_lost.saturating_sub(self.first);
        // invariant: a burst holds at least one packet, so the divisor is positive and the fallback never taken
        self.sent
            .saturating_mul(ahead)
            .checked_div(packets)
            .unwrap_or(0)
    }
}

/// One path's burst limit and the credit of its current flight.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Limit {
    /// units: bytes; the limit, the most a flight from quiescence sends unpaced
    bytes: u64,
    /// units: bytes; under it a delivered burst doubles the limit, at or above it the limit grows by one `step`
    threshold: u64,
    /// units: bytes; the limit's floor and its additive step, the controller's initial window
    step: u64,
    /// units: bytes; the limit never passes it
    ceiling: u64,
    /// units: bytes of the limit the current flight may still send unpaced
    credit: u64,
    /// units: bytes still counted with the burst once its credit is spent, one `step`: the pacer's bucket holds up to
    /// ten datagrams then, and they leave with the burst
    tail: u64,
    /// units: bytes the path took of the last burst it refused; the limit holds two `step`s under it
    barrier: u64,
    /// Delivered flights past the limit since it reached the barrier or last tried past it.
    held: u32,
    /// What the current flight sent unpaced; none until its first packet.
    burst: Option<Burst>,
    /// The last flight's burst as it was judged, with the rules' state before, until the next flight sends.
    judged: Option<Judged>,
}

/// A burst at its judgement and the limit's rules before it, so a congestion mark noq reports after the path emptied
/// can judge the burst again.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Judged {
    burst: Burst,
    bytes: u64,
    threshold: u64,
    barrier: u64,
    held: u32,
}

impl Limit {
    fn new(initial_window: u64, ceiling: u64) -> Self {
        let step = initial_window.min(ceiling);
        Self {
            bytes: step,
            threshold: u64::MAX,
            step,
            ceiling,
            credit: step,
            tail: step,
            barrier: u64::MAX,
            held: 0,
            burst: None,
            judged: None,
        }
    }

    /// units: bytes per second; the rate that keeps the pacer from delaying the flight's next packet, while the
    /// flight has credit.
    fn rate(&self) -> Option<u64> {
        (self.credit > 0).then(|| self.credit.saturating_mul(CREDIT_RATE))
    }

    /// A packet of `bytes` left: it spends credit, or it shows the flight had more to send than its limit.
    fn sent(&mut self, bytes: u64, packet: u64) {
        self.judged = None;
        if self.credit == 0 {
            if let Some(burst) = &mut self.burst {
                burst.exceeded = true;
                if self.tail > 0 {
                    self.tail = self.tail.saturating_sub(bytes);
                    burst.last = packet;
                    burst.sent = burst.sent.saturating_add(bytes);
                }
            }
            return;
        }
        self.credit = self.credit.saturating_sub(bytes);
        let burst = self.burst.get_or_insert(Burst {
            first: packet,
            last: packet,
            sent: 0,
            lost: 0,
            drops: 0,
            first_lost: None,
            marked: false,
            exceeded: false,
        });
        burst.last = packet;
        burst.sent = burst.sent.saturating_add(bytes);
    }

    /// A packet of `bytes` was declared lost.
    fn lost(&mut self, bytes: u64, packet: u64) {
        if let Some(burst) = &mut self.burst
            && (burst.first..=burst.last).contains(&packet)
        {
            burst.lost = burst.lost.saturating_add(bytes);
            burst.drops = burst.drops.saturating_add(1);
            burst.first_lost = Some(burst.first_lost.map_or(packet, |first| first.min(packet)));
        }
    }

    /// The path marked congestion on the flight, by an acknowledgement whose largest newly covered packet is
    /// `packet`: the flight's burst counts as marked, judged again if its flight has ended.
    fn marked(&mut self, packet: u64) {
        if let Some(burst) = &mut self.burst {
            burst.marked |= packet >= burst.first;
        } else if let Some(judged) = self
            .judged
            .take_if(|judged| packet >= judged.burst.first && !judged.burst.marked)
        {
            self.bytes = judged.bytes;
            self.threshold = judged.threshold;
            self.barrier = judged.barrier;
            self.held = judged.held;
            self.burst = Some(Burst {
                marked: true,
                ..judged.burst
            });
            self.quiescent();
        }
    }

    /// Persistent congestion: the path delivered nothing for several probe timeouts, so what it absorbed before
    /// says nothing about it now.
    fn collapsed(&mut self) {
        self.bytes = self.step;
        self.threshold = self.step;
        self.barrier = u64::MAX;
        self.held = 0;
        self.credit = 0;
        self.burst = None;
        self.judged = None;
    }

    /// The path holds none of the link's bytes: judge the flight's burst, then give the next flight its credit.
    fn quiescent(&mut self) {
        if let Some(burst) = self.burst.take() {
            self.judged = Some(Judged {
                burst,
                bytes: self.bytes,
                threshold: self.threshold,
                barrier: self.barrier,
                held: self.held,
            });
            if burst.punished() {
                let fitted = burst.fitted();
                let (share, of) = DECREASE;
                // invariant: `of` is a non-zero constant, so the division is defined and the fallback never taken
                let decreased = fitted.saturating_mul(share).checked_div(of).unwrap_or(0);
                // why: a burst carries the pacer's datagrams after its credit too, so 0.7 of it can pass the limit
                // it flew under, and a cut that raised the limit would also pass a ceiling under the initial window
                self.bytes = decreased.min(self.bytes).max(self.step);
                self.threshold = self.bytes;
                self.barrier = fitted;
                self.held = 0;
            } else if burst.exceeded {
                self.grow();
            }
        }
        self.credit = self.bytes;
        self.tail = self.step;
    }

    /// A flight past the limit arrived: double the limit under the threshold, add one step at or above it, and hold
    /// two steps under what the path took of the burst it last refused: one for the pacer's datagrams behind the
    /// credit, which are up to a fifth larger than the initial window's, and one of margin. Every `HOLD`th flight
    /// held there tries one step more, and the barrier stays, so the next tries come as rarely.
    fn grow(&mut self) {
        let grown = if self.bytes < self.threshold {
            self.bytes.saturating_mul(2).min(self.threshold)
        } else {
            self.bytes.saturating_add(self.step)
        };
        if grown.saturating_add(self.step.saturating_mul(2)) > self.barrier {
            self.held = self.held.saturating_add(1);
            if self.held < HOLD {
                return;
            }
            self.held = 0;
        }
        self.bytes = grown.min(self.ceiling);
    }
}

#[cfg(test)]
mod tests;
