//! A QUIC link stays on the address pair its hop's route trace proved. Each link checks, when it starts, the paths it
//! can see against the addresses of its peer's manifest entry, at both ends, and a watchdog on its path events then
//! closes it once it opens or selects a path outside them. Three paths pass unseen: one that opened and closed inside
//! a lag of the event channel, one that opened and closed at the dialler before it subscribed, and one Iroh never
//! registers because its actor missed noq's event for it, which at the dialler carries frames only once path 0 has
//! died. A path outside the set can also carry frames before the watchdog's close.
//!
//! Addresses are compared by IP and never by port, since a NAT rewrites source ports, and both sides of a comparison
//! are canonical, so an IPv4-mapped IPv6 address compares as its IPv4 address, as Iroh's sockets treat it. Iroh 1.4.0
//! carries a link on any pair that validates: its NAT traversal probes every candidate a peer offers, a redial sends
//! its first packet to every address it knows for the peer, and its path selector moves a link to a path at least 5 ms
//! faster. The stable API switches none of them off, so the check reads where the link went instead. The shape is an
//! application watchdog on Iroh's path events plus connection close, with WebRTC's narrowing of
//! the candidates a host offers to its default route's interface (RFC 8828, mode 2).
//!
//! The watchdog holds the event stream, which doesn't keep the connection open, and a weak handle on the connection,
//! never a clone, and it races every wait against the link's close. So a close for any reason ends it, and an orderly
//! close joins it inside the close's bound. Nothing here emits an event: the stage records each check and each move
//! from the link's [`LinkPath`].

use std::fmt;
use std::net::{IpAddr, SocketAddr};
use std::pin::Pin;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, OnceLock};
use std::task::{Context, Poll, Waker};

use iroh::TransportAddr;
use iroh::endpoint::{Connection, PathEvent, PathEventStream, VarInt, WeakConnectionHandle};
use tokio::sync::watch;
use tokio_stream::{Stream, StreamExt};

use crate::error::{CloseReason, Error, IoCause};
use crate::link::until_closed;
use crate::port::LinkState;
use crate::quic::QuicAddress;

/// The application error code and reason a link's start check closes its connection with when the link has had a path
/// outside its peer's manifest entry. The peer reads the code as [`IoCause::PathRefused`].
pub(crate) const PATH_REFUSED: (VarInt, &[u8]) = (
    VarInt::from_u32(2),
    b"the link's path is outside its manifest's addresses",
);

/// The application error code and reason a link's watchdog closes its connection with when the link opens or selects a
/// path outside its peer's manifest entry. The peer reads the code as [`IoCause::PathLeft`].
pub(crate) const PATH_LEFT: (VarInt, &[u8]) = (
    VarInt::from_u32(3),
    b"the link moved outside its manifest's addresses",
);

/// The IP addresses a link may carry packets on: those of the manifest entry it dials or expects. Never empty, each
/// address canonical and listed once.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PathSet {
    ips: Vec<IpAddr>,
}

impl PathSet {
    /// The set of a peer's manifest entry, from its direct addresses' IPs.
    ///
    /// # Errors
    ///
    /// [`Error::Connect`] for an entry with no address, as `QuicAddress`'s parse refuses one.
    pub fn of(peer: &QuicAddress) -> Result<Self, Error> {
        let mut ips: Vec<IpAddr> = peer
            .addresses
            .iter()
            .map(|address| address.ip().to_canonical())
            .collect();
        ips.sort_unstable();
        ips.dedup();
        if ips.is_empty() {
            return Err(Error::Connect(format!(
                "the entry for {} names no address, so no path can be checked against it",
                peer.id
            )));
        }
        Ok(Self { ips })
    }

    /// Whether `ip` is one of the set's addresses.
    #[must_use]
    pub fn admits(&self, ip: IpAddr) -> bool {
        self.ips.contains(&ip.to_canonical())
    }

    /// Whether a path's remote address is one the set admits: an IP path by its IP, and no other kind (a relay, a
    /// custom transport) until a network class adds one.
    #[must_use]
    pub fn admits_path(&self, remote: &TransportAddr) -> bool {
        if let TransportAddr::Ip(socket) = remote {
            self.admits(socket.ip())
        } else {
            false
        }
    }

    /// The set's addresses, canonical and in ascending order.
    #[must_use]
    pub fn ips(&self) -> &[IpAddr] {
        &self.ips
    }
}

impl fmt::Display for PathSet {
    /// The set's IPs in canonical text, joined by commas, as a stage's records name them.
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let ips: Vec<String> = self.ips.iter().map(ToString::to_string).collect();
        formatter.write_str(&ips.join(","))
    }
}

/// A path's address in the one form the records use: an IP path as `ip:port` with its IP canonical, and any other
/// path as Iroh writes it, a relay path as its URL.
#[must_use]
pub fn render(address: &TransportAddr) -> String {
    if let TransportAddr::Ip(socket) = address {
        SocketAddr::new(socket.ip().to_canonical(), socket.port()).to_string()
    } else {
        address.to_string()
    }
}

/// A checked link's start record and its watchdog's finding.
#[derive(Debug)]
pub struct LinkPath {
    /// The address the endpoint is bound to.
    pub local: SocketAddr,
    /// The address the link started on: at the acceptor its arrival address, at the dialler path 0's remote, or the
    /// lowest-numbered open path's when path 0 closed before the check. In a refusal's record, the address outside the
    /// set that the check saw.
    pub remote: TransportAddr,
    /// The addresses the link may carry packets on.
    pub allowed: PathSet,
    /// The remote of the path the watchdog closed the link on; unset while the link stays on its set.
    left: OnceLock<TransportAddr>,
    /// Admitted `Opened` events the watchdog read after the start check; a lower bound after a lag.
    opened: AtomicU32,
    /// Admitted `Selected` events the watchdog read after the start check; a lower bound after a lag.
    selected: AtomicU32,
}

impl LinkPath {
    fn new(local: SocketAddr, remote: TransportAddr, allowed: PathSet) -> Self {
        Self {
            local,
            remote,
            allowed,
            left: OnceLock::new(),
            opened: AtomicU32::new(0),
            selected: AtomicU32::new(0),
        }
    }

    /// The remote of the path outside the set that the watchdog closed the link on, if it did.
    #[must_use]
    pub fn left(&self) -> Option<&TransportAddr> {
        self.left.get()
    }

    /// Admitted path openings the watchdog read after the start check.
    #[must_use]
    pub fn opened(&self) -> u32 {
        self.opened.load(Ordering::Relaxed)
    }

    /// Admitted path selections the watchdog read after the start check.
    #[must_use]
    pub fn selected(&self) -> u32 {
        self.selected.load(Ordering::Relaxed)
    }
}

impl Clone for LinkPath {
    /// A copy of the record as it reads now.
    fn clone(&self) -> Self {
        let copy = Self::new(self.local, self.remote.clone(), self.allowed.clone());
        if let Some(left) = self.left() {
            copy.left.get_or_init(|| left.clone());
        }
        copy.opened.store(self.opened(), Ordering::Relaxed);
        copy.selected.store(self.selected(), Ordering::Relaxed);
        copy
    }
}

impl PartialEq for LinkPath {
    fn eq(&self, other: &Self) -> bool {
        (self.local, &self.remote, &self.allowed, self.left())
            == (other.local, &other.remote, &other.allowed, other.left())
            && (self.opened(), self.selected()) == (other.opened(), other.selected())
    }
}

impl Eq for LinkPath {}

/// Why a link was refused when it started. A later network class adds its own refusals here, each a reason of the
/// stage's `transport.path.checked`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LinkFault {
    /// The link had a path whose remote IP its peer's manifest entry doesn't name.
    PathOutsideManifest,
}

impl LinkFault {
    /// The fault in snake case, as a record names it.
    #[must_use]
    pub const fn code(self) -> &'static str {
        match self {
            Self::PathOutsideManifest => "path_outside_manifest",
        }
    }
}

/// The next event already waiting on `events`, without waiting for one; `None` when none waits or the stream ended.
fn waiting(events: &mut PathEventStream) -> Option<PathEvent> {
    let mut context = Context::from_waker(Waker::noop());
    match Pin::new(events).poll_next(&mut context) {
        Poll::Ready(event) => event,
        Poll::Pending => None,
    }
}

/// Check the paths a link can show since `events` subscribed, which must come before this call, against `allowed`.
/// They're `arrival`, the acceptor's handshake address, the remote of every `Opened` or `Selected` event waiting on
/// `events`, and every path the connection holds now; a path that opened and closed inside a lag of `events` is in
/// none of them, since Iroh's path list leaves out closed paths. Nothing here awaits, so a caller's timeout can't cut
/// it between taking a link and returning it.
///
/// # Errors
///
/// [`Error::LinkRefused`] with [`LinkFault::PathOutsideManifest`] when one of them is outside the set, after closing
/// the connection with [`PATH_REFUSED`]; [`Error::Connect`] when the connection holds no path, since Iroh closes a
/// connection whose last path is abandoned.
pub(crate) fn check_start(
    connection: &Connection,
    events: &mut PathEventStream,
    arrival: Option<&TransportAddr>,
    allowed: PathSet,
    local: SocketAddr,
) -> Result<LinkPath, Error> {
    let mut seen: Vec<TransportAddr> = arrival.into_iter().cloned().collect();
    while let Some(event) = waiting(events) {
        if let Some(remote) = remote_of(event) {
            seen.push(remote);
        }
    }
    let mut open: Vec<_> = connection
        .paths()
        .iter()
        .map(|path| (path.id(), path.remote_addr().clone()))
        .collect();
    open.sort_unstable_by_key(|(id, _remote)| *id);
    let outside = seen
        .iter()
        .chain(open.iter().map(|(_id, remote)| remote))
        .find(|remote| !allowed.admits_path(remote))
        .cloned();
    if let Some(outside) = outside {
        let (code, reason) = PATH_REFUSED;
        connection.close(code, reason);
        return Err(Error::LinkRefused {
            fault: LinkFault::PathOutsideManifest,
            peer: connection.remote_id(),
            path: Box::new(LinkPath::new(local, outside, allowed)),
        });
    }
    let Some((_lowest, first)) = open.into_iter().next() else {
        return Err(Error::Connect(
            "the connection holds no open path, so its link can't start".to_owned(),
        ));
    };
    Ok(LinkPath::new(
        local,
        arrival.cloned().unwrap_or(first),
        allowed,
    ))
}

/// The remote address an `Opened` or `Selected` event names; none for any other event, a closed path, a lag or a kind
/// this build doesn't know, since the path list the check reads next covers what those changed.
fn remote_of(event: PathEvent) -> Option<TransportAddr> {
    if let PathEvent::Opened { remote_addr, .. } | PathEvent::Selected { remote_addr, .. } = event {
        Some(remote_addr)
    } else {
        None
    }
}

/// A checked link's watchdog inputs: the event stream its start check subscribed to, a weak handle on its connection
/// and its record.
pub(crate) struct WatchdogInputs {
    pub(crate) events: PathEventStream,
    pub(crate) connection: WeakConnectionHandle,
    pub(crate) record: Arc<LinkPath>,
}

impl WatchdogInputs {
    pub(crate) fn new(connection: &Connection, events: PathEventStream, record: LinkPath) -> Self {
        Self {
            events,
            connection: connection.weak_handle(),
            record: Arc::new(record),
        }
    }
}

/// The side of a link a watchdog can close.
pub(crate) trait Watched: Send + Sync + 'static {
    /// The link's state.
    fn link_state(&self) -> watch::Receiver<LinkState>;
    /// Record the cause the link's first-reason close takes in place of [`IoCause::LocallyClosed`], which on an open
    /// link only a close the transport makes on purpose causes.
    fn hold(&self, cause: IoCause);
    /// Close the link with the first reason.
    fn close_link(&self, reason: CloseReason);
}

/// Watch a checked link's path events until the link closes, and close it once it opens or selects a path outside its
/// set. Unverified: a lag, or an event of a kind this build doesn't know, reads the path list again and closes the
/// link on a path outside the set, since the channel holds 8 events and doesn't replay; no test makes the channel lag.
pub(crate) async fn watchdog<S: Watched>(side: Arc<S>, inputs: WatchdogInputs) {
    let WatchdogInputs {
        mut events,
        connection,
        record,
    } = inputs;
    let mut state = side.link_state();
    loop {
        let event = tokio::select! {
            _closed = until_closed(&mut state) => return,
            event = events.next() => event,
        };
        let outside = match event {
            None => return,
            Some(PathEvent::Opened { remote_addr, .. }) => {
                outside_or_count(&record, remote_addr, &record.opened)
            }
            Some(PathEvent::Selected { remote_addr, .. }) => {
                outside_or_count(&record, remote_addr, &record.selected)
            }
            Some(PathEvent::Closed { .. }) => None,
            // why: a lag, or an event of a kind this build doesn't know, may hide a change; the path list says where
            // the link is now
            Some(_lagged) => {
                let Some(live) = connection.upgrade() else {
                    return;
                };
                live.paths()
                    .iter()
                    .map(|path| path.remote_addr().clone())
                    .find(|remote| !record.allowed.admits_path(remote))
            }
        };
        if let Some(remote) = outside {
            close_path_left(&*side, &connection, &record, remote);
            return;
        }
    }
}

/// `remote` when the set doesn't admit it, or none after counting it in `count`.
fn outside_or_count(
    record: &LinkPath,
    remote: TransportAddr,
    count: &AtomicU32,
) -> Option<TransportAddr> {
    if record.allowed.admits_path(&remote) {
        count.fetch_add(1, Ordering::Relaxed);
        None
    } else {
        Some(remote)
    }
}

/// Close a link that took a path outside its set. The cause is held on the link first, then the connection closes
/// with [`PATH_LEFT`], then the link. Closing the connection first matters: the link's close wakes its egress owner,
/// which ends both streams, and a peer that read both ends first would close as `peer`; once noq has closed a
/// connection it sends nothing more, so the peer reads `PATH_LEFT`. A link task whose stream fails between the two
/// calls sees [`IoCause::LocallyClosed`], and the link's close takes the held cause in its place. A handle that no
/// longer upgrades means the connection is already gone, and the link's own cause stands.
fn close_path_left<S: Watched>(
    side: &S,
    connection: &WeakConnectionHandle,
    record: &LinkPath,
    remote: TransportAddr,
) {
    let Some(live) = connection.upgrade() else {
        return;
    };
    let detail = format!(
        "the link moved to {}, outside its manifest's addresses {}",
        render(&remote),
        record.allowed
    );
    record.left.get_or_init(|| remote);
    side.hold(IoCause::PathLeft);
    let (code, reason) = PATH_LEFT;
    live.close(code, reason);
    side.close_link(CloseReason::Io {
        cause: IoCause::PathLeft,
        detail,
    });
}
