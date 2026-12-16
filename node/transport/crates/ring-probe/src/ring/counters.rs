//! How a probe records its links' transport counters (`records`, `counters`): each link's read as it opens and
//! written before any frame, then both links' once a second while frames flow, each read between frames, so no read
//! or write delays a frame's forwarding or sits inside a timed round trip.

use std::task::{Context, Waker};
use std::time::Duration;

use pluralis_transport::{Inbound, Outbound, PathCounters};
use tokio::time::{Interval, MissedTickBehavior, interval};

use super::Probe;
use crate::Fault;
use crate::records::{Counters, Direction, Line};

/// units: seconds; how often a probe records its links' transport counters while its role runs: often enough to place
/// a counter's change within a second of the frame spans beside it, about 300 lines a link over a five-minute part.
/// Unverified: a read costs a few microseconds (noq's state lock taken a few times a path, its controller copied).
const EVERY: Duration = Duration::from_secs(1);

/// The counters' ticks, each a second apart; the probe resets them as its links open, so the first comes a second
/// after their open lines. A wait for a frame that passes a tick delays that tick's line to the wait's end, and any
/// further ticks the wait passed are skipped, the next falling on the second's grid (tokio's `MissedTickBehavior::Skip`).
pub(super) fn ticks() -> Interval {
    let mut ticks = interval(EVERY);
    ticks.set_missed_tick_behavior(MissedTickBehavior::Skip);
    ticks
}

impl Probe {
    /// Write a `counters` line for each path the link of `direction` read; none for a link whose connection is gone.
    pub(super) async fn write_counters(
        &mut self,
        direction: Direction,
        read: Option<Vec<PathCounters>>,
    ) -> Result<(), Fault> {
        for path in read.into_iter().flatten() {
            self.write(&Line::Counters(Counters::of(direction, &path)))
                .await?;
        }
        Ok(())
    }

    /// Write both links' counters when a tick is due, without waiting for one: called between frames, so a tick comes
    /// at the first call past it.
    pub(super) async fn counted(
        &mut self,
        outbound: &Outbound,
        inbound: &Inbound,
    ) -> Result<(), Fault> {
        if !self.due() {
            return Ok(());
        }
        self.write_counters(Direction::Outbound, outbound.counters())
            .await?;
        self.write_counters(Direction::Inbound, inbound.counters())
            .await
    }

    /// Whether a tick of the counters is due, taking it if so; a poll that never waits, so the context it builds isn't
    /// held across the writes that follow.
    fn due(&mut self) -> bool {
        let mut context = Context::from_waker(Waker::noop());
        self.ticks.poll_tick(&mut context).is_ready()
    }
}
