//! The link machine every adapter shares has one ordered byte stream per priority, and the checks
//! both sides make.
//!
//! An adapter only opens two streams per link and hands them to [`crate::Outbound`] or
//! [`crate::Inbound`]. The hello, the frames, the credits, the egress owner and the buffer lifetime
//! are written once, so the three adapters behave alike by construction. The streams are boxed
//! trait objects. One non-generic link type is what the Python bridge can hold, whichever adapter
//! opened it.

use std::sync::Arc;

use pluralis_frame::{PREFIX_LEN, read_prefix};
use tokio::io::{AsyncRead, AsyncWrite};
use tokio::sync::watch;
use tokio::task::JoinSet;

use crate::buffers::Pool;
use crate::config::TransportConfig;
use crate::error::{CloseReason, Error};
use crate::port::{LinkState, Priority};

/// The read half of one priority's stream.
pub type Reader = Box<dyn AsyncRead + Send + Unpin>;
/// The write half of one priority's stream.
pub type Writer = Box<dyn AsyncWrite + Send + Unpin>;

/// One priority's ordered byte stream runs in both directions, with frames one way and credit
/// grants the other.
pub struct Stream {
    /// The read half.
    pub reader: Reader,
    /// The write half.
    pub writer: Writer,
}

/// Resolve with the reason once the link is closed. A task races every wait on its streams against this, so a close
/// for any reason ends the wait, whatever the peer does.
pub(crate) async fn until_closed(state: &mut watch::Receiver<LinkState>) -> CloseReason {
    // why: `wait_for` returns a read guard on the state; it is dropped inside this statement, so no caller holds it
    // while it reads the state again, which deadlocks once a writer waits
    let closed = state
        .wait_for(|state| matches!(state, LinkState::Closed(_)))
        .await
        .map(|state| match &*state {
            LinkState::Closed(reason) => reason.clone(),
            LinkState::Open => CloseReason::Local,
        });
    // invariant: the state's sender lives in the link's shared state, which every waiting task holds, so the wait
    // never ends with the sender gone and the fallback is never taken
    closed.unwrap_or(CloseReason::Local)
}

/// Wait for every task of one side of a link to end, as each does once the link is closed. Every
/// wait of a task races the close, and an adapter bounds how long a stream's end waits for the
/// peer. Joining rather than aborting lets the egress owner end both streams before their
/// connection goes. A task that panicked broke an invariant, so its panic continues here.
pub(crate) async fn join(tasks: &mut JoinSet<()>) {
    while let Some(joined) = tasks.join_next().await {
        if let Err(error) = joined
            && error.is_panic()
        {
            std::panic::resume_unwind(error.into_panic());
        }
    }
}

/// The longest frame of `priority`, prefix included, in bytes.
const fn frame_bound(config: &TransportConfig, priority: Priority) -> u64 {
    match priority {
        Priority::Decode => config.decode_max_frame_bytes.value,
        Priority::Prefill => config.prefill_max_frame_bytes.value,
    }
}

/// A pool for one priority of a link side, with one buffer per frame of the priority's window, each as long as the
/// priority's longest frame, all allocated now.
pub(crate) fn pool(config: &TransportConfig, priority: Priority) -> Arc<Pool> {
    let window = match priority {
        Priority::Decode => config.decode_window.value,
        Priority::Prefill => config.prefill_window.value,
    };
    // invariant: a validated bound is at most the 16 MiB of the production prefill bound, so the conversion is exact
    // and the fallback never taken
    let bound = usize::try_from(frame_bound(config, priority)).unwrap_or(usize::MAX);
    Pool::new(usize_from(window), bound)
}

/// Refuse a frame longer than its priority allows.
pub(crate) fn check_length(
    config: &TransportConfig,
    priority: Priority,
    length: usize,
) -> Result<(), Error> {
    let limit = frame_bound(config, priority);
    let length = u64::try_from(length).unwrap_or(u64::MAX);
    if length > limit {
        return Err(Error::FrameTooLarge {
            priority,
            length,
            limit,
        });
    }
    Ok(())
}

/// Refuse bytes that are not exactly one frame v1 message by its prefix. A sender that wrote
/// anything else would desynchronise the stream for every later frame.
pub(crate) fn whole_frame(bytes: &[u8]) -> Result<(), Error> {
    let prefix = read_prefix(bytes)
        .map_err(|error| Error::NotReady(format!("the buffer's prefix is refused: {error}")))?;
    let declared = u64::from(prefix.header_length)
        .saturating_add(u64::from(prefix.payload_length))
        .saturating_add(u64::try_from(PREFIX_LEN).unwrap_or(u64::MAX));
    let length = u64::try_from(bytes.len()).unwrap_or(u64::MAX);
    if declared != length {
        return Err(Error::NotReady(format!(
            "the prefix declares a {declared}-byte frame in a {length}-byte buffer"
        )));
    }
    Ok(())
}

/// A u32 count as a usize.
pub(crate) fn usize_from(count: u32) -> usize {
    // invariant: every target deny.toml lists is 64-bit, so the conversion is exact and the fallback never taken
    usize::try_from(count).unwrap_or(usize::MAX)
}
