//! How a probe closes its two links once its role's frames are over: in order after the end marker, or, when its role
//! failed, so that each link that failed keeps its own cause.

use std::time::Duration;

use pluralis_transport::{CloseReason, Error as LinkError, Inbound, Outbound};
use tokio::time::{Instant, timeout};

use super::Probe;
use crate::Fault;
use crate::links::{after, closed_reason, own_close};
use crate::records::Direction;

/// units: seconds; how long a probe waits, once the end marker came, for its inbound link's orderly close.
const END_WAIT: Duration = Duration::from_secs(30);

impl Probe {
    /// Wait until every frame on the outbound link is written, then close it: orderly when the role's frames finished
    /// and the link was still open; otherwise the close that came first is recorded. A probe where the failure started,
    /// by its role or by a link that never opened, and not by a neighbour's close, waits for the link's own close first
    /// (`OWN_CLOSE_MARGIN`), so a successor that died is named by its link's cause even when the failure reached this
    /// probe from the other side.
    pub(super) async fn close_outbound(
        &mut self,
        outbound: &Outbound,
        finished: bool,
    ) -> Result<(), Fault> {
        if !self.out_closed {
            let (drained, earlier) = if finished {
                let drained = timeout(self.stall, self.tickets.drain()).await;
                (drained, closed_reason(&outbound.events()))
            } else if self.passed_on == Some(true) {
                (Ok(Ok(())), closed_reason(&outbound.events()))
            } else {
                let earlier = own_close(outbound.events(), self.own_close).await;
                (Ok(Ok(())), earlier)
            };
            match (earlier, drained) {
                (Some(reason), _) | (None, Ok(Err(LinkError::Closed(reason)))) => {
                    self.closed(Direction::Outbound, &reason, false).await?;
                }
                (None, Ok(Err(defect))) => return Err(Fault::Link(defect)),
                (None, Err(_elapsed)) => {
                    self.stalled(Direction::Outbound, self.stall).await?;
                    self.closed(Direction::Outbound, &CloseReason::Local, false)
                        .await?;
                }
                (None, Ok(Ok(()))) => {
                    self.closed(Direction::Outbound, &CloseReason::Local, finished)
                        .await?;
                }
            }
        }
        outbound.close().await;
        Ok(())
    }

    /// After the end marker, wait up to `END_WAIT` for the predecessor's orderly close. On any other ending, a probe
    /// where the failure started first waits for the link's own close, as `close_outbound` does; then the inbound link
    /// is closed here, which its sender reads as a failed peer.
    pub(super) async fn close_inbound(&mut self, inbound: &Inbound) -> Result<(), Fault> {
        if self.ended() {
            let until = after(Instant::now(), END_WAIT);
            while !self.in_closed {
                if self.arrival(inbound, until, None).await?.is_none() {
                    break;
                }
            }
        } else if !self.in_closed {
            let earlier = if self.passed_on == Some(true) {
                closed_reason(&inbound.events())
            } else {
                own_close(inbound.events(), self.own_close).await
            };
            if let Some(reason) = earlier {
                self.closed(Direction::Inbound, &reason, false).await?;
            }
        }
        if !self.in_closed {
            self.closed(Direction::Inbound, &CloseReason::Local, false)
                .await?;
        }
        inbound.close().await;
        Ok(())
    }
}
