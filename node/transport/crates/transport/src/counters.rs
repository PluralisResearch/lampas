//! A QUIC link's transport counters, read when asked: for each open path of the link's connection, Iroh's statistics
//! for the path and its congestion controller's pacing. Iroh 1.4's stable API holds both: `Connection::paths` lists
//! the open paths, `Path::stats` gives a path's `PathStats`, and `Connection::congestion_state` a copy of its
//! controller, whose `metrics` hold the pacing rate and the send quantum.
//!
//! A read takes the connection's state lock a few times a path and copies its controller, so a caller reads it off
//! the frame path, about once a second. Unverified: that costs a few microseconds a read. The link holds its connection weakly for this, as its
//! watchdog does, so a read never keeps a closed link's connection open, and a read after the connection is gone
//! finds nothing.

use iroh::endpoint::WeakConnectionHandle;
use noq_proto::congestion::{Controller, ControllerMetrics};

use crate::burst::BurstController;
/// The types of `PathCounters`' fields, so a caller names them without depending on Iroh.
pub use iroh::{TransportAddr, endpoint::PathStats};

/// One open path of a link's connection, read at one instant.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PathCounters {
    /// The path's remote address.
    pub remote: TransportAddr,
    /// Whether the connection sends its application data on this path.
    pub selected: bool,
    /// Iroh's statistics for the path, its counts cumulative since the path opened: the RTT estimate, the congestion
    /// window, the bandwidth estimate, the congestion events, the packets and bytes sent and lost, the PLPMTUD probes
    /// sent and lost, the black holes detected, the current MTU and the UDP datagrams and bytes each way.
    pub stats: PathStats,
    /// units: bytes per second; the rate the controller's pacer releases packets at, under a burst limit the rate once
    /// a flight has spent it; none for a controller that doesn't pace (CUBIC, `NewReno`), or a path whose controller is
    /// gone.
    pub pacing_rate: Option<u64>,
    /// units: bytes; the most the pacer releases in one burst; none where `pacing_rate` is none.
    pub send_quantum: Option<u64>,
}

/// The metrics a controller paces by. A controller under a burst limit reports no pacing while a flight has burst
/// credit, so the read takes the rate and the quantum of the controller it wraps.
fn paced(controller: Box<dyn Controller>) -> ControllerMetrics {
    let reported = controller.metrics();
    controller
        .into_any()
        .downcast::<BurstController>()
        .map_or(reported, |burst| burst.paced_metrics())
}

/// Where a checked QUIC link reads its counters: its connection, held weakly.
#[derive(Debug, Clone)]
pub(crate) struct Reader(WeakConnectionHandle);

impl Reader {
    pub(crate) fn of(connection: &WeakConnectionHandle) -> Self {
        Self(connection.clone())
    }

    /// Each open path's counters, in path id order; none once the connection is gone.
    pub(crate) fn read(&self) -> Option<Vec<PathCounters>> {
        let live = self.0.upgrade()?;
        let mut paths: Vec<_> = live
            .paths()
            .iter()
            .map(|path| {
                let metrics = live.congestion_state(path.id()).map(paced);
                let (pacing_rate, send_quantum) = metrics.map_or((None, None), |metrics| {
                    (metrics.pacing_rate, metrics.send_quantum)
                });
                let counters = PathCounters {
                    remote: path.remote_addr().clone(),
                    selected: path.is_selected(),
                    stats: path.stats(),
                    pacing_rate,
                    send_quantum,
                };
                (path.id(), counters)
            })
            .collect();
        paths.sort_unstable_by_key(|(id, _counters)| *id);
        Some(paths.into_iter().map(|(_id, counters)| counters).collect())
    }
}
