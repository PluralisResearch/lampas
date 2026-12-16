//! The transport port is how a stage opens a link to its successor and accepts one from its
//! predecessor.
//!
//! Its verbs live on three types. `open` and `accept` are here; `acquire_buffer`, `send`,
//! `cancel`, `credit` and `events` are on [`crate::Outbound`]; `receive` and `events` are on
//! [`crate::Inbound`]. A link carries frames one way, from the side that opened it to the side that
//! accepted it, in two priorities of one traffic class, decode and prefill, each on its own ordered
//! byte stream (a QUIC stream, a TCP connection plain or inside TLS, an in-process pipe). The port
//! never names a stream or a path, and the adapters below it are memory (tests), TCP (the
//! benchmark), TCP inside TLS (a ring's links) and Iroh QUIC.

use std::future::Future;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::error::Error;
use crate::inbound::Inbound;
use crate::outbound::Outbound;

/// The two priorities of the activation traffic class. Decode frames never wait behind prefill frames.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Priority {
    /// A decode round's verification frame is small and sits on the critical path of every token.
    Decode,
    /// A prefill chunk is large, and it may yield to decode at every slice.
    Prefill,
}

impl Priority {
    /// Both priorities, decode first.
    pub const ALL: [Self; 2] = [Self::Decode, Self::Prefill];

    /// The priority's code in the link hello.
    #[must_use]
    pub const fn code(self) -> u8 {
        match self {
            Self::Decode => 1,
            Self::Prefill => 2,
        }
    }

    /// The priority a hello code names, if any.
    #[must_use]
    pub const fn from_code(code: u8) -> Option<Self> {
        match code {
            1 => Some(Self::Decode),
            2 => Some(Self::Prefill),
            _ => None,
        }
    }
}

/// One instance of a link, chosen by the side that opened it from a counter that increases from 1
/// across the whole process, and carried in the hello. Every buffer, frame and ticket carries the
/// incarnation of its link, and another link refuses it. It is unique within one process only.
/// Every process's counter starts at 1, so it never pairs streams across processes; [`LinkId`]
/// does.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Incarnation(pub u64);

/// A link's identity across processes is a random 64-bit value that the dialling side draws for
/// each link it opens and writes into both hellos, so the accepting side pairs a link's two streams
/// by it. Two diallers on one host, whose incarnations both start at 1, share a link id only by a
/// chance of 2^-64 per pair of links.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct LinkId(pub u64);

impl LinkId {
    /// A fresh link id from the operating system's random source.
    ///
    /// # Errors
    ///
    /// [`Error::Connect`] when the random source fails.
    pub(crate) fn random() -> Result<Self, Error> {
        getrandom::u64()
            .map(Self)
            .map_err(|error| Error::Connect(format!("drawing a random link id: {error}")))
    }
}

/// The next incarnation of this process.
static NEXT_INCARNATION: AtomicU64 = AtomicU64::new(1);

impl Incarnation {
    /// A new incarnation for a link this process opens.
    // why: one counter for the process, not one per endpoint, so two links of one process never share an
    // incarnation and a buffer can never pass as another link's
    pub(crate) fn next() -> Self {
        Self(NEXT_INCARNATION.fetch_add(1, Ordering::Relaxed))
    }
}

/// Whether a link is open, and why it closed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LinkState {
    /// Frames may pass.
    Open,
    /// The link closed, for this reason. It admits no frame, and on the sending side its queued frames have already
    /// ended with [`Error::Closed`]; every other wait on it (a read of frames, an acquire, a receive) ends with
    /// [`Error::Closed`] as soon as its task sees the close, and returns its buffer. On the sending side
    /// [`crate::Outbound::close`] first finishes the frames being written and reads the credit streams to their ends,
    /// within the bounds it states; after any other close the frame being written ends with the close at once.
    Closed(crate::error::CloseReason),
}

/// Whether an endpoint accepts links, and why it stopped.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EndpointState {
    /// Links are accepted.
    Accepting,
    /// The listener failed with the named error, which is not one incoming connection's (descriptor exhaustion,
    /// another resource the whole listener needs, or a task of the acceptor that panicked, a defect in the endpoint),
    /// and the endpoint accepts no more links.
    ListenerFailed(String),
}

/// An endpoint of one adapter opens links to peers and accepts links from them.
#[diagnostic::on_unimplemented(
    message = "`{Self}` is not a transport adapter; implement `TransportPort` for it"
)]
pub trait TransportPort {
    /// How this adapter names a peer.
    type Address: Clone + Send + Sync;

    /// This endpoint's own address, which a peer passes to `open`.
    fn local_address(&self) -> Self::Address;

    /// Open a link to `peer`, under a new incarnation, and return its sending side.
    ///
    /// # Errors
    ///
    /// [`Error::Connect`] when the peer cannot be reached or refuses the link.
    fn open(&self, peer: &Self::Address) -> impl Future<Output = Result<Outbound, Error>> + Send;

    /// Wait for the next link a peer opens to this endpoint and return its receiving side. Cancel safe: an accept
    /// dropped before it returns takes no link from the endpoint, so every link reaches a later accept and a caller may
    /// poll under a bound, as the bridge bounds every accept and a stage polls for its predecessor's link.
    ///
    /// # Errors
    ///
    /// [`Error::Listener`] when the listener failed, [`Error::Connect`] when the endpoint stops accepting otherwise.
    fn accept(&self) -> impl Future<Output = Result<Inbound, Error>> + Send;
}
