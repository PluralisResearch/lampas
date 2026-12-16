//! What a probe needs from the transport around its frames: a link opened to its successor once it accepts, a link
//! accepted only from its predecessor, why a link never opened, the tickets of frames not yet written, and a link's
//! close reason.

use std::collections::VecDeque;
use std::time::Duration;

use pluralis_transport::{
    CloseReason, Error as LinkError, Inbound, LinkState, Outbound, PRODUCTION, SendTicket,
};
use tokio::sync::watch;
use tokio::time::{Instant, timeout, timeout_at};

use crate::adapters::Endpoint;
use crate::records::{Direction, Line, Refusal};

/// The tickets of frames submitted on the outbound link, held until written, at most one per send buffer.
#[derive(Default)]
pub(crate) struct Tickets {
    held: VecDeque<SendTicket>,
}

impl Tickets {
    /// The link's send buffers, both priorities': at most this many frames are ever unwritten on it.
    fn bound() -> usize {
        let buffers = PRODUCTION
            .decode_window
            .value
            .saturating_add(PRODUCTION.prefill_window.value);
        // invariant: two small production windows, so the conversion is exact and the fallback is never taken
        usize::try_from(buffers).unwrap_or(usize::MAX)
    }

    /// Hold `ticket`, waiting for the oldest to be written once more are held than the link has send buffers.
    pub(crate) async fn hold(&mut self, ticket: SendTicket) -> Result<(), LinkError> {
        self.held.push_back(ticket);
        while self.held.len() > Self::bound() {
            if let Some(mut oldest) = self.held.pop_front() {
                oldest.written().await?;
            }
        }
        Ok(())
    }

    /// Wait until every held frame is written.
    pub(crate) async fn drain(&mut self) -> Result<(), LinkError> {
        while let Some(mut ticket) = self.held.pop_front() {
            ticket.written().await?;
        }
        Ok(())
    }
}

/// Why a link never opened, as the line that records it says.
pub(crate) enum Unopened {
    /// The transport's start check refused it: its `refused` line by `start_check`.
    Refused(Refusal),
    /// Any other failure: why, as its `unopened` line names it, and the transport's words for it.
    Failed(&'static str, String),
}

impl Unopened {
    /// Why the call that failed with `failed` left the link of `direction` unopened: the start check's refusal
    /// (`Error::LinkRefused`) as itself, and any other error as `reason` with the error's words.
    pub(crate) fn of(direction: Direction, reason: &'static str, failed: LinkError) -> Self {
        if let LinkError::LinkRefused { fault, peer, path } = failed {
            Self::Refused(Refusal::start_check(
                direction,
                fault,
                peer.to_string(),
                &path,
            ))
        } else {
            Self::Failed(reason, failed.to_string())
        }
    }

    /// The same, with `refusals` after a failure's words, each its count, source and reason, so a link that never
    /// opened says which connections the endpoint refused while it waited; a start check's refusal names its own.
    fn with(self, refusals: &[pluralis_transport::Refusal]) -> Self {
        match self {
            Self::Failed(reason, detail) if !refusals.is_empty() => {
                let refused: Vec<String> = refusals
                    .iter()
                    .map(|refusal| {
                        let source = refusal
                            .source
                            .map_or_else(|| "other sources".to_owned(), |ip| ip.to_string());
                        format!(
                            "{} from {source} ({})",
                            refusal.count,
                            refusal.reason.name()
                        )
                    })
                    .collect();
                Self::Failed(
                    reason,
                    format!("{detail}; the endpoint refused {}", refused.join(", ")),
                )
            }
            unchanged @ (Self::Failed(..) | Self::Refused(_)) => unchanged,
        }
    }

    /// The line that records the link to `peer` as unopened.
    pub(crate) fn line(self, direction: Direction, peer: String) -> Line {
        match self {
            Self::Refused(refusal) => Line::Refused(refusal),
            Self::Failed(reason, detail) => Line::Unopened {
                direction,
                peer,
                reason,
                detail,
            },
        }
    }
}

/// Open the link to `successor` by `deadline`, dialling again at once after a dial the successor never answered
/// (`Endpoint::unanswered`) while a whole further dial, the transport's hello timeout, still fits: an endpoint that
/// answers no dial before its probe has read its own go file, which the launcher may write after this probe's, leaves
/// an earlier dial unanswered. Any other failure is final, as it is to a stage, which dials its successor once. Each
/// repeated dial took the hello timeout, so a link wait holds at most its length over that many. The link, or why none
/// opened: the last failure, or a wait that ran out.
pub(crate) async fn opened<E: Endpoint>(
    endpoint: &E,
    successor: &E::Address,
    deadline: Instant,
) -> Result<Outbound, Unopened> {
    loop {
        let dialled = Instant::now();
        let failed = match timeout_at(deadline, endpoint.open(successor)).await {
            Ok(Ok(outbound)) => return Ok(outbound),
            Ok(Err(failed)) => failed,
            Err(elapsed) => return Err(Unopened::Failed("timed_out", elapsed.to_string())),
        };
        let fits = after(Instant::now(), PRODUCTION.hello_timeout.value) < deadline;
        if !(fits && E::unanswered(&failed, dialled.elapsed())) {
            return Err(Unopened::of(Direction::Outbound, "refused", failed));
        }
    }
}

/// Accept links until one comes from `predecessor`, the name its link gives the peer the endpoint expects at its go
/// file's address, closing every other; that link, or why none came by `deadline`: the start check's refusal of the
/// predecessor's link, or a wait that ran out or an endpoint that failed, with the connections the endpoint refused
/// before any link, which say where a predecessor's own connections came from and what they proved. Then the names of
/// the strangers closed on the way.
pub(crate) async fn accepted<E: Endpoint>(
    endpoint: &E,
    predecessor: &str,
    deadline: Instant,
) -> (Result<Inbound, Unopened>, Vec<String>) {
    let mut strangers = Vec::new();
    loop {
        match timeout_at(deadline, endpoint.accept()).await {
            Ok(Ok(inbound)) if inbound.peer() == predecessor => return (Ok(inbound), strangers),
            // why: dropping a stranger's link closes it, so the stranger reads a closed link and never a seat
            Ok(Ok(stranger)) => strangers.push(stranger.peer().to_owned()),
            // why: the endpoint checks only the peers it expects, so a refusal is the predecessor's link, which never
            // comes again, as a stage stops on it
            Ok(Err(failed)) => {
                let why = Unopened::of(Direction::Inbound, "endpoint_failed", failed);
                return (Err(why.with(&endpoint.refusals())), strangers);
            }
            Err(elapsed) => {
                let why = Unopened::Failed("timed_out", elapsed.to_string());
                return (Err(why.with(&endpoint.refusals())), strangers);
            }
        }
    }
}

/// The close reason of the link whose state `events` follows, once it closes of itself within `bound`, as a link to a
/// dead peer does at the QUIC idle timeout; None while it is still open then.
pub(crate) async fn own_close(
    mut events: watch::Receiver<LinkState>,
    bound: Duration,
) -> Option<CloseReason> {
    let closed = events.wait_for(|state| matches!(state, LinkState::Closed(_)));
    // why: a wait that ran out, or whose link is gone, leaves the state as it last was, which is read below
    drop(timeout(bound, closed).await);
    reason(&events.borrow())
}

/// The outbound link's close reason once it closes; pending while it stays open.
pub(crate) async fn closing(outbound: &Outbound) -> CloseReason {
    let mut events = outbound.events();
    loop {
        if let Some(reason) = reason(&events.borrow_and_update()) {
            return reason;
        }
        if events.changed().await.is_err() {
            // why: no state comes once the link's sender is gone, so only the wait it races ends this one
            return std::future::pending().await;
        }
    }
}

/// The close reason of the link whose state `events` follows, once it has closed.
pub(crate) fn closed_reason(events: &watch::Receiver<LinkState>) -> Option<CloseReason> {
    reason(&events.borrow())
}

/// The close reason a link's state holds; None while it is open.
fn reason(state: &LinkState) -> Option<CloseReason> {
    match state {
        LinkState::Open => None,
        LinkState::Closed(reason) => Some(reason.clone()),
    }
}

/// `span` after `from`; `from` itself for a span past the clock's range, which no bound here comes near, since the
/// options' spans are bounded at parse (`LONGEST_ROUND_MS`, `LONGEST_RUN_S`).
pub(crate) fn after(from: Instant, span: Duration) -> Instant {
    from.checked_add(span).unwrap_or(from)
}
