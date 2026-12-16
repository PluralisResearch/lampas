//! A frame the receiver read whole into a buffer of its link's pool (`crate::buffers`), and the credit it gives back:
//! dropping a [`ReceivedFrame`] returns its buffer to the pool and then counts the frame as consumed, which the link's
//! credit writer turns into a grant to the sender.

use std::fmt;
use std::sync::Arc;

use tokio::sync::watch;
use tokio::time::Instant;

use crate::buffers::Lent;
use crate::port::{Incarnation, Priority};

/// The receiver's count of consumed frames for one priority, which its credit writer turns into a cumulative grant.
pub(crate) type Consumed = watch::Sender<u64>;

/// Counts one consumed frame when dropped.
struct CreditToken(Arc<Consumed>);

impl Drop for CreditToken {
    fn drop(&mut self) {
        self.0.send_modify(|count| *count = count.saturating_add(1));
    }
}

/// A received frame is the whole frame v1 message, prefix first, in a buffer of its link's pool.
/// Dropping it consumes it. The buffer returns to the pool, and then one credit goes back to the
/// sender.
pub struct ReceivedFrame {
    // invariant: `lent` is declared before `credit` and Rust drops fields in declaration order, so the buffer is back
    // in the pool before the credit token counts the frame as consumed and the grant leaves
    lent: Lent,
    #[expect(
        dead_code,
        reason = "held for its drop, which counts the frame as consumed"
    )]
    credit: CreditToken,
    priority: Priority,
    incarnation: Incarnation,
    first_byte_at: Instant,
    last_byte_at: Instant,
}

impl ReceivedFrame {
    pub(crate) fn new(
        lent: Lent,
        consumed: Arc<Consumed>,
        priority: Priority,
        incarnation: Incarnation,
        first_byte_at: Instant,
        last_byte_at: Instant,
    ) -> Self {
        Self {
            lent,
            credit: CreditToken(consumed),
            priority,
            incarnation,
            first_byte_at,
            last_byte_at,
        }
    }

    /// The frame's bytes are the 14-byte prefix, the header and the payload, as the sender wrote
    /// them.
    #[must_use]
    pub fn bytes(&self) -> &[u8] {
        self.lent.bytes()
    }

    /// The address of the first byte, which starts one of its link's [`BufferRegion`](crate::buffers::BufferRegion)s.
    #[must_use]
    pub fn address(&self) -> usize {
        self.lent.address()
    }

    /// The priority it arrived on.
    #[must_use]
    pub const fn priority(&self) -> Priority {
        self.priority
    }

    /// The incarnation of the link it arrived on.
    #[must_use]
    pub const fn incarnation(&self) -> Incarnation {
        self.incarnation
    }

    /// When the receiver had read the frame's 14-byte prefix, which arrives with its first bytes: the start of its
    /// receive span. The reader waits on its stream between frames, so this is the first bytes' arrival, not when the
    /// reader asked for them.
    #[must_use]
    pub const fn first_byte_at(&self) -> Instant {
        self.first_byte_at
    }

    /// When the receiver had read the frame's last byte: the end of its receive span, before the frame waits for its
    /// consumer. The span from [`Self::first_byte_at`] is how long the frame's bytes took to arrive, its sender's
    /// pacing and the path's rate among the causes.
    #[must_use]
    pub const fn last_byte_at(&self) -> Instant {
        self.last_byte_at
    }
}

impl fmt::Debug for ReceivedFrame {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ReceivedFrame")
            .field("length", &self.bytes().len())
            .field("priority", &self.priority)
            .field("incarnation", &self.incarnation)
            .finish_non_exhaustive()
    }
}
