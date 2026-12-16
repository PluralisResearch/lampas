//! The sending side of a link lends send buffers, queues frames for the egress owner, and tracks
//! the credit the receiver granted.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

use tokio::sync::{Notify, oneshot, watch};
use tokio::task::JoinSet;

use crate::buffers::{BufferRegion, Lent, Pool, SendBuffer};
use crate::config::TransportConfig;
use crate::counters::{PathCounters, Reader};
use crate::egress;
use crate::error::{CloseReason, Error, IoCause};
use crate::keep_warm::{KeepWarm, Pads};
use crate::link::{Stream, check_length, join, pool, whole_frame};
use crate::path::{LinkPath, WatchdogInputs, Watched, watchdog};
use crate::port::{Incarnation, LinkId, LinkState, Priority};
use crate::queue::{Next, Queues};
use crate::wire::Hello;

/// The credit state of one priority on the sending side, for a scheduler deciding what to queue. The link's tasks move
/// it while it is read, so it may be stale when used, but it never shows more frames sent than its limit allows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Credit {
    /// The receiver's latest cumulative frame limit.
    pub limit: u64,
    /// Frames started on the wire so far.
    pub sent: u64,
    /// Frames submitted and waiting for credit or for the egress owner.
    pub queued: usize,
    /// Send buffers out of the pool, counted as acquired, queued or being written.
    pub buffers_out: usize,
}

impl Credit {
    /// Frames the sender may still start before the receiver grants more.
    #[must_use]
    pub const fn available(&self) -> u64 {
        self.limit.saturating_sub(self.sent)
    }
}

/// What names a submitted frame to [`Outbound::cancel`] is a copy of the ticket's identity, so one
/// task can cancel a frame while another waits on its ticket.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TicketId {
    serial: u64,
    priority: Priority,
    incarnation: Incarnation,
}

impl TicketId {
    /// The priority of the frame.
    #[must_use]
    pub const fn priority(&self) -> Priority {
        self.priority
    }

    /// The incarnation of the link that took the frame.
    #[must_use]
    pub const fn incarnation(&self) -> Incarnation {
        self.incarnation
    }
}

/// The handle `send` returns lets the caller wait until the bytes are written and the buffer is
/// back in the pool.
#[derive(Debug)]
pub struct SendTicket {
    id: TicketId,
    done: oneshot::Receiver<Result<(), Error>>,
    outcome: Option<Result<(), Error>>,
}

impl SendTicket {
    /// The frame's identity, for [`Outbound::cancel`].
    #[must_use]
    pub const fn id(&self) -> TicketId {
        self.id
    }

    /// Wait until every byte of the frame was handed to the stream and its buffer is reusable. The wait may be
    /// dropped and resumed (a timeout around it loses nothing), and it gives the same outcome every time.
    ///
    /// # Errors
    ///
    /// [`Error::Cancelled`] when it was cancelled first, [`Error::Closed`] when the link closed first.
    pub async fn written(&mut self) -> Result<(), Error> {
        if let Some(outcome) = &self.outcome {
            return outcome.clone();
        }
        let outcome = (&mut self.done)
            .await
            .unwrap_or(Err(Error::Closed(CloseReason::Local)));
        self.outcome = Some(outcome.clone());
        outcome
    }
}

/// A frame submitted to the egress owner.
pub(crate) struct Submitted {
    pub(crate) ticket: u64,
    pub(crate) buffer: SendBuffer,
    pub(crate) done: oneshot::Sender<Result<(), Error>>,
}

impl Submitted {
    /// Report the frame's end. The buffer returns to its pool first, so a resolved ticket always means a reusable
    /// buffer.
    pub(crate) fn finish(self, outcome: Result<(), Error>) {
        let Self { buffer, done, .. } = self;
        drop(buffer);
        // why: the caller may have dropped its ticket, so nobody reads the outcome; the buffer is back either way
        done.send(outcome).unwrap_or_else(drop);
    }
}

/// One priority of the sending side has its own buffers and credit. Its queued frames are in
/// `OutboundShared::queues`.
pub(crate) struct OutboundLane {
    pub(crate) pool: Arc<Pool>,
    pub(crate) limit: watch::Sender<u64>,
    pub(crate) sent: AtomicU64,
}

impl OutboundLane {
    fn new(config: &TransportConfig, priority: Priority) -> Self {
        Self {
            pool: pool(config, priority),
            limit: watch::Sender::new(0),
            sent: AtomicU64::new(0),
        }
    }
}

/// What the sending side's tasks share.
pub(crate) struct OutboundShared {
    pub(crate) incarnation: Incarnation,
    pub(crate) config: TransportConfig,
    pub(crate) decode: OutboundLane,
    pub(crate) prefill: OutboundLane,
    /// The submitted frames and the closure, under one lock, so a frame is admitted only while the link is open.
    queues: Queues<Submitted>,
    pub(crate) wake: Notify,
    pub(crate) state: watch::Sender<LinkState>,
    /// Set once the egress owner has ended both frame streams, so a credit reader that reads its stream to the end
    /// after a close starts its bound from there.
    pub(crate) frame_streams_ended: watch::Sender<bool>,
    next_ticket: AtomicU64,
    /// The cause a close the transport made on purpose holds, which the link's close takes in place of
    /// [`IoCause::LocallyClosed`].
    held: OnceLock<IoCause>,
}

impl OutboundShared {
    pub(crate) const fn lane(&self, priority: Priority) -> &OutboundLane {
        match priority {
            Priority::Decode => &self.decode,
            Priority::Prefill => &self.prefill,
        }
    }

    /// Close the link once, with the first reason. Admission stops, every queued frame ends with
    /// the reason, and then the state changes, so a caller who sees the link closed finds no queued
    /// frame left.
    pub(crate) fn close(&self, reason: CloseReason) {
        let reason = reason.holding(self.held.get().copied());
        let Some(drained) = self.queues.close(reason.clone()) else {
            return;
        };
        for item in drained {
            item.finish(Err(Error::Closed(reason.clone())));
        }
        self.state.send_replace(LinkState::Closed(reason));
        self.wake.notify_one();
    }

    /// The front frame of a priority when it has credit; it counts as sent from here on and can no longer be
    /// cancelled.
    pub(crate) fn take_ready(&self, priority: Priority) -> Next<Submitted> {
        let lane = self.lane(priority);
        // invariant: the limit is read, and its guard dropped, before the queues are locked. A
        // watch borrow held under the queue lock deadlocks against a credit reader waiting to write
        // the limit and a caller reading the credit state. A limit read early is at most stale,
        // never too high, since limits only grow.
        let limit = *lane.limit.borrow();
        self.queues.next(priority, || {
            let sent = lane.sent.load(Ordering::Acquire);
            let granted = sent < limit;
            if granted {
                lane.sent.store(sent.saturating_add(1), Ordering::Release);
            }
            granted
        })
    }
}

impl Watched for OutboundShared {
    fn link_state(&self) -> watch::Receiver<LinkState> {
        self.state.subscribe()
    }

    fn hold(&self, cause: IoCause) {
        self.held.get_or_init(|| cause);
    }

    fn close_link(&self, reason: CloseReason) {
        self.close(reason);
    }
}

/// The sending side of a link. Close it with [`Outbound::close`]. Dropping it unclosed marks the
/// link closed and aborts its tasks, so a frame being written is cut and the credit streams are
/// dropped unread.
pub struct Outbound {
    shared: Arc<OutboundShared>,
    tasks: tokio::sync::Mutex<JoinSet<()>>,
    path: Option<Arc<LinkPath>>,
    /// A checked link's connection, read for its counters.
    counters: Option<Reader>,
}

impl Outbound {
    /// Draw the link's random id, write each stream's hello, then start the egress owner, which pads the decode stream
    /// under `keep_warm` when its switch is on, the two credit readers and, for a checked link, its watchdog.
    pub(crate) async fn establish(
        config: TransportConfig,
        incarnation: Incarnation,
        mut decode: Stream,
        mut prefill: Stream,
        watchdog_inputs: Option<WatchdogInputs>,
        keep_warm: Option<KeepWarm>,
    ) -> Result<Self, Error> {
        let link = LinkId::random()?;
        for (priority, stream) in [
            (Priority::Decode, &mut decode),
            (Priority::Prefill, &mut prefill),
        ] {
            Hello {
                priority,
                incarnation,
                link,
            }
            .write(&mut stream.writer)
            .await
            .map_err(|error| Error::Connect(format!("writing the {priority:?} hello: {error}")))?;
        }
        let shared = Arc::new(OutboundShared {
            incarnation,
            config,
            decode: OutboundLane::new(&config, Priority::Decode),
            prefill: OutboundLane::new(&config, Priority::Prefill),
            queues: Queues::new(),
            wake: Notify::new(),
            state: watch::Sender::new(LinkState::Open),
            frame_streams_ended: watch::Sender::new(false),
            next_ticket: AtomicU64::new(1),
            held: OnceLock::new(),
        });
        let mut tasks = JoinSet::new();
        tasks.spawn(egress::credits(
            Arc::clone(&shared),
            Priority::Decode,
            decode.reader,
        ));
        tasks.spawn(egress::credits(
            Arc::clone(&shared),
            Priority::Prefill,
            prefill.reader,
        ));
        tasks.spawn(egress::owner(
            Arc::clone(&shared),
            decode.writer,
            prefill.writer,
            Pads::new(keep_warm),
        ));
        let (path, counters) = watchdog_inputs
            .map(|inputs| {
                let record = Arc::clone(&inputs.record);
                let reader = Reader::of(&inputs.connection);
                tasks.spawn(watchdog(Arc::clone(&shared), inputs));
                (record, reader)
            })
            .unzip();
        Ok(Self {
            shared,
            tasks: tokio::sync::Mutex::new(tasks),
            path,
            counters,
        })
    }

    /// The record of the link's start check and its watchdog's finding; none for a link no check ran on, a memory or
    /// TCP link.
    #[must_use]
    pub fn path(&self) -> Option<&LinkPath> {
        self.path.as_deref()
    }

    /// The transport's counters for each open path of the link's connection, read now; none for a link no check ran
    /// on or a memory or TCP link. A read takes the connection's state lock a few times a path (`counters`), so it
    /// belongs off the frame path, about once a second. Unverified: the paths come in path id order, and a read once
    /// the connection is gone gives none.
    #[must_use]
    pub fn counters(&self) -> Option<Vec<PathCounters>> {
        self.counters.as_ref().and_then(Reader::read)
    }

    /// The link's incarnation.
    #[must_use]
    pub fn incarnation(&self) -> Incarnation {
        self.shared.incarnation
    }

    /// Wait for a free buffer of `priority` and size it to `length` zeroed bytes, for one whole frame.
    ///
    /// # Errors
    ///
    /// [`Error::FrameTooLarge`] above the priority's bound, [`Error::Closed`] when the link closes first.
    pub async fn acquire_buffer(
        &self,
        priority: Priority,
        length: usize,
    ) -> Result<SendBuffer, Error> {
        let mut lent = self.lend(priority, length).await?;
        lent.reset(length);
        Ok(SendBuffer::new(lent, priority, self.shared.incarnation))
    }

    /// Wait for a free buffer of `priority` and size it to `length` bytes as an earlier frame of this link left them,
    /// for a caller that writes every byte of the frame, such as the engine's GPU path, whose header and device-to-host
    /// copy cover the frame (COPY-3). A byte such a caller skipped would carry an earlier frame's.
    ///
    /// # Errors
    ///
    /// [`Error::FrameTooLarge`] above the priority's bound, [`Error::Closed`] when the link closes first.
    pub async fn acquire_unzeroed_buffer(
        &self,
        priority: Priority,
        length: usize,
    ) -> Result<SendBuffer, Error> {
        let mut lent = self.lend(priority, length).await?;
        lent.expose(length);
        Ok(SendBuffer::new(lent, priority, self.shared.incarnation))
    }

    /// A free buffer of `priority` for a frame of `length` bytes, once one is back in the pool.
    async fn lend(&self, priority: Priority, length: usize) -> Result<Lent, Error> {
        check_length(&self.shared.config, priority, length)?;
        let mut state = self.shared.state.subscribe();
        self.shared.lane(priority).pool.take(&mut state).await
    }

    /// Submit a filled buffer. Decode frames go first; a frame waits for credit at the egress owner, where it can
    /// still be cancelled.
    ///
    /// # Errors
    ///
    /// [`Error::StaleIncarnation`] for another link's buffer, [`Error::NotReady`] when the bytes are not one whole
    /// frame v1 message, [`Error::Closed`] on a closed link; a refused buffer is back in its pool when this returns.
    pub fn send(&self, buffer: SendBuffer) -> Result<SendTicket, Error> {
        if buffer.incarnation() != self.shared.incarnation {
            return Err(Error::StaleIncarnation {
                link: self.shared.incarnation,
                found: buffer.incarnation(),
            });
        }
        whole_frame(buffer.bytes())?;
        let id = TicketId {
            serial: self.shared.next_ticket.fetch_add(1, Ordering::Relaxed),
            priority: buffer.priority(),
            incarnation: self.shared.incarnation,
        };
        let (done, waiter) = oneshot::channel();
        let submitted = Submitted {
            ticket: id.serial,
            buffer,
            done,
        };
        if let Err((refused, reason)) = self.shared.queues.admit(id.priority, submitted) {
            drop(refused);
            return Err(Error::Closed(reason));
        }
        self.shared.wake.notify_one();
        Ok(SendTicket {
            id,
            done: waiter,
            outcome: None,
        })
    }

    /// Withdraw a submitted frame that has not started on the wire. Its buffer returns to the pool,
    /// it consumes no credit and the receiver never sees it, and a wait on its ticket ends with
    /// [`Error::Cancelled`]. Returns whether it was withdrawn. A frame already started is not. It
    /// takes the ticket's id rather than the ticket, so it never waits for a task that is waiting
    /// on the ticket.
    ///
    /// # Errors
    ///
    /// [`Error::StaleIncarnation`] for another link's ticket.
    pub fn cancel(&self, ticket: TicketId) -> Result<bool, Error> {
        if ticket.incarnation != self.shared.incarnation {
            return Err(Error::StaleIncarnation {
                link: self.shared.incarnation,
                found: ticket.incarnation,
            });
        }
        let removed = self
            .shared
            .queues
            .remove(ticket.priority, |item| item.ticket == ticket.serial);
        Ok(removed.is_some_and(|item| {
            item.finish(Err(Error::Cancelled));
            true
        }))
    }

    /// The credit state of one priority.
    #[must_use]
    pub fn credit(&self, priority: Priority) -> Credit {
        let lane = self.shared.lane(priority);
        // invariant: one lock at a time, each guard dropped at the end of its statement (see `take_ready`), and `sent`
        // read before the limit. The egress owner counts a frame only below a limit it read first, and its Release
        // store of `sent` publishes that read to this Acquire load, so the limit read next is at least that one, as
        // limits only grow. Read the other way, a grant and a start between the two reads show more frames sent than
        // the limit allows.
        let sent = lane.sent.load(Ordering::Acquire);
        let limit = *lane.limit.borrow();
        let queued = self.shared.queues.len(priority);
        let buffers_out = lane.pool.outstanding();
        Credit {
            limit,
            sent,
            queued,
            buffers_out,
        }
    }

    /// The link's state, which changes once, from open to closed.
    #[must_use]
    pub fn events(&self) -> watch::Receiver<LinkState> {
        self.shared.state.subscribe()
    }

    /// Where every send buffer of the link lies, decode's then prefill's, for an engine that page-locks them. The
    /// buffers were allocated when the link was established and stay in place until this side is dropped and every
    /// buffer is back.
    #[must_use]
    pub fn buffer_regions(&self) -> Vec<BufferRegion> {
        Priority::ALL
            .iter()
            .flat_map(|&priority| self.shared.lane(priority).pool.regions().iter().copied())
            .collect()
    }

    /// Close the link and wait for its tasks to end. Queued frames end with [`Error::Closed`]. Frames already started
    /// on the wire are finished, decode first, by one deadline, the close timeout after the close, so their tickets
    /// report them written and the peer gets them whole; a frame not handed to its stream whole by then is cut and
    /// ends with [`CloseReason::Local`]. A QUIC stream takes bytes up to the peer's flow-control window whether or not
    /// the peer reads them, so there the wait falls mostly on the end of the streams. The tasks then end both frame
    /// streams and read the peer's credit streams to their ends, for at most the close timeout again, so the peer
    /// reads the close as [`CloseReason::Peer`] and no frame is lost to a reset. On TCP this returns within twice the
    /// close timeout, 6 s at the production settings, and on TLS within three times, 9 s, since the ends of both frame
    /// streams there also wait together for their sockets to take `close_notify`, for at most the close timeout.
    /// Unverified: a started frame whose stream fails first ends with that failure; the memory adapter returns within
    /// the same 6 s; on QUIC the ends of both frame streams also wait together for the peer's acknowledgement, for at
    /// most the idle timeout, so a close returns within 9 s.
    pub async fn close(&self) {
        self.shared.close(CloseReason::Local);
        join(&mut *self.tasks.lock().await).await;
    }
}

impl Drop for Outbound {
    fn drop(&mut self) {
        self.shared.close(CloseReason::Local);
    }
}

#[cfg(all(test, not(transport_loom)))]
#[expect(
    non_snake_case,
    reason = "the assertion id leads each test name, joined to the rest by a double underscore"
)]
mod tests {
    use std::io;

    use iroh::endpoint::{ConnectionError, WriteError};

    use super::Outbound;
    use crate::config::PRODUCTION;
    use crate::error::{CloseReason, IoCause};
    use crate::link::Stream;
    use crate::path::Watched;
    use crate::port::{Incarnation, LinkState};

    /// The sending side takes a held cause in place of `locally_closed` as the receiving side does: a dialler whose
    /// watchdog closed the link names `path_left` even when its egress owner's write failed first.
    #[tokio::test]
    async fn close_1__a_sending_side_names_its_held_cause() {
        let pipe = || {
            let (near, far) = tokio::io::duplex(1_024);
            let (reader, writer) = tokio::io::split(near);
            let stream = Stream {
                reader: Box::new(reader),
                writer: Box::new(writer),
            };
            (stream, far)
        };
        let ((decode, _decode_far), (prefill, _prefill_far)) = (pipe(), pipe());
        let outbound = Outbound::establish(PRODUCTION, Incarnation(1), decode, prefill, None, None)
            .await
            .unwrap();
        outbound.shared.hold(IoCause::PathLeft);
        let lost = io::Error::from(WriteError::ConnectionLost(ConnectionError::LocallyClosed));
        outbound
            .shared
            .close(CloseReason::io("writing a frame", &lost));
        let state = outbound.events().borrow().clone();
        assert!(
            matches!(
                &state,
                LinkState::Closed(CloseReason::Io {
                    cause: IoCause::PathLeft,
                    ..
                })
            ),
            "{state:?}"
        );
    }
}

#[cfg(all(test, not(transport_loom)))]
#[expect(
    non_snake_case,
    reason = "the assertion id leads each test name, joined to the rest by a double underscore"
)]
mod frame_end;
