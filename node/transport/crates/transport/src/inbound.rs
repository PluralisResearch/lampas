//! The receiving side of a link receives frames into its pools and grants credit as they are
//! consumed.

use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{Arc, OnceLock};

use tokio::sync::{mpsc, watch};
use tokio::task::JoinSet;

use crate::buffers::{BufferRegion, Pool};
use crate::config::TransportConfig;
use crate::counters::{PathCounters, Reader};
use crate::error::{CloseReason, Error, IoCause};
use crate::ingress;
use crate::link::{Stream, join, pool, until_closed, usize_from};
use crate::path::{LinkPath, WatchdogInputs, Watched, watchdog};
use crate::port::{Incarnation, LinkState, Priority};
use crate::received::ReceivedFrame;
use crate::wire::Hello;

/// One priority of the receiving side.
pub(crate) struct InboundLane {
    pub(crate) pool: Arc<Pool>,
    pub(crate) consumed: Arc<watch::Sender<u64>>,
}

/// What the receiving side's tasks share.
pub(crate) struct InboundShared {
    pub(crate) incarnation: Incarnation,
    pub(crate) config: TransportConfig,
    pub(crate) decode: InboundLane,
    pub(crate) prefill: InboundLane,
    pub(crate) state: watch::Sender<LinkState>,
    ended: AtomicU8,
    /// The cause a close the transport made on purpose holds, which the link's close takes in place of
    /// [`IoCause::LocallyClosed`].
    held: OnceLock<IoCause>,
}

impl InboundShared {
    pub(crate) const fn lane(&self, priority: Priority) -> &InboundLane {
        match priority {
            Priority::Decode => &self.decode,
            Priority::Prefill => &self.prefill,
        }
    }

    /// Close the link once, with the first reason.
    pub(crate) fn close(&self, reason: CloseReason) {
        let reason = reason.holding(self.held.get().copied());
        self.state.send_if_modified(|state| match state {
            LinkState::Open => {
                *state = LinkState::Closed(reason);
                true
            }
            LinkState::Closed(_) => false,
        });
    }

    /// One priority's stream ended cleanly between frames; the link closes, as the peer closing it, once both have.
    // why: a peer that closes after its last frame ends both streams, and an empty stream reaches its end first;
    // closing the link then would drop the frames the other stream still carries
    pub(crate) fn ended(&self, priority: Priority) {
        let bit = match priority {
            Priority::Decode => 1,
            Priority::Prefill => 2,
        };
        if self.ended.fetch_or(bit, Ordering::AcqRel) | bit == 3 {
            self.close(CloseReason::Peer);
        }
    }

    pub(crate) fn window(&self, priority: Priority) -> u64 {
        u64::from(match priority {
            Priority::Decode => self.config.decode_window.value,
            Priority::Prefill => self.config.prefill_window.value,
        })
    }
}

impl Watched for InboundShared {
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

/// The receiving side of a link.
pub struct Inbound {
    peer: String,
    shared: Arc<InboundShared>,
    decode: tokio::sync::Mutex<mpsc::Receiver<ReceivedFrame>>,
    prefill: tokio::sync::Mutex<mpsc::Receiver<ReceivedFrame>>,
    tasks: tokio::sync::Mutex<JoinSet<()>>,
    path: Option<Arc<LinkPath>>,
    /// A checked link's connection, read for its counters.
    counters: Option<Reader>,
}

/// Read both hellos under the hello timeout and check that they name one link's two priorities. The
/// check covers the link's incarnation and its two streams, decode first.
pub(crate) async fn read_hellos(
    config: TransportConfig,
    first: Stream,
    second: Stream,
) -> Result<(Incarnation, Stream, Stream), Error> {
    let (mut first, mut second) = (first, second);
    let read_both = async {
        let one = Hello::read(&mut first.reader).await?;
        let two = Hello::read(&mut second.reader).await?;
        Ok::<_, CloseReason>((one, two))
    };
    let (one, two) = tokio::time::timeout(config.hello_timeout.value, read_both)
        .await
        .map_err(|_elapsed| Error::Connect("no hello within the hello timeout".to_owned()))?
        .map_err(|reason| Error::Connect(format!("{reason:?}")))?;
    if one.link != two.link || one.incarnation != two.incarnation || one.priority == two.priority {
        return Err(Error::Connect(format!(
            "the two hellos name {one:?} and {two:?}, not one link's two priorities"
        )));
    }
    Ok(if one.priority == Priority::Decode {
        (one.incarnation, first, second)
    } else {
        (one.incarnation, second, first)
    })
}

impl Inbound {
    /// Start the receiving tasks on two streams whose hellos were read, decode then prefill, and, for a checked link,
    /// its watchdog.
    pub(crate) fn establish(
        config: TransportConfig,
        peer: String,
        incarnation: Incarnation,
        (decode, prefill): (Stream, Stream),
        watchdog_inputs: Option<WatchdogInputs>,
    ) -> Self {
        let lane = |priority: Priority| InboundLane {
            pool: pool(&config, priority),
            consumed: Arc::new(watch::Sender::new(0)),
        };
        let shared = Arc::new(InboundShared {
            incarnation,
            config,
            decode: lane(Priority::Decode),
            prefill: lane(Priority::Prefill),
            state: watch::Sender::new(LinkState::Open),
            ended: AtomicU8::new(0),
            held: OnceLock::new(),
        });
        let (decode_sender, decode_frames) = mpsc::channel(usize_from(config.decode_window.value));
        let (prefill_sender, prefill_frames) =
            mpsc::channel(usize_from(config.prefill_window.value));
        let mut tasks = JoinSet::new();
        for (priority, stream, frames) in [
            (Priority::Decode, decode, decode_sender),
            (Priority::Prefill, prefill, prefill_sender),
        ] {
            tasks.spawn(ingress::frames(
                Arc::clone(&shared),
                priority,
                stream.reader,
                frames,
            ));
            tasks.spawn(ingress::grants(
                Arc::clone(&shared),
                priority,
                stream.writer,
            ));
        }
        let (path, counters) = watchdog_inputs
            .map(|inputs| {
                let record = Arc::clone(&inputs.record);
                let reader = Reader::of(&inputs.connection);
                tasks.spawn(watchdog(Arc::clone(&shared), inputs));
                (record, reader)
            })
            .unzip();
        Self {
            peer,
            shared,
            decode: tokio::sync::Mutex::new(decode_frames),
            prefill: tokio::sync::Mutex::new(prefill_frames),
            tasks: tokio::sync::Mutex::new(tasks),
            path,
            counters,
        }
    }

    /// The record of the link's start check and its watchdog's finding; none for a link no check ran on: a memory or
    /// TCP link, or a QUIC link from an id nobody expects.
    #[must_use]
    pub fn path(&self) -> Option<&LinkPath> {
        self.path.as_deref()
    }

    /// The transport's counters for each open path of the link's connection, read now; none for a link no check ran
    /// on, a memory or TCP link or a QUIC link from an id nobody expects. A read takes the connection's state lock a
    /// few times a path (`counters`), so it belongs off the frame path, about once a second. Unverified: the paths
    /// come in path id order, and a read once the connection is gone gives none.
    #[must_use]
    pub fn counters(&self) -> Option<Vec<PathCounters>> {
        self.counters.as_ref().and_then(Reader::read)
    }

    /// Who opened the link, as the adapter knows it. For QUIC this is the dialling endpoint's id,
    /// which the TLS handshake authenticated, so a stage can refuse a link from a node its manifest
    /// does not name. For TCP it is the remote socket address, which nothing authenticates. For
    /// memory it is the dialling endpoint's name.
    #[must_use]
    pub fn peer(&self) -> &str {
        &self.peer
    }

    /// The link's incarnation.
    #[must_use]
    pub fn incarnation(&self) -> Incarnation {
        self.shared.incarnation
    }

    /// The next frame, decode before prefill when both wait. Frames already received are delivered after the link
    /// closes; then this returns [`Error::Closed`].
    ///
    /// # Errors
    ///
    /// [`Error::Closed`] once the link is closed and no received frame is left.
    pub async fn receive(&self) -> Result<ReceivedFrame, Error> {
        // invariant: decode is locked before prefill everywhere, so two concurrent receives cannot deadlock
        let mut decode = self.decode.lock().await;
        let mut prefill = self.prefill.lock().await;
        let mut state = self.shared.state.subscribe();
        tokio::select! {
            biased;
            Some(frame) = decode.recv() => Ok(frame),
            Some(frame) = prefill.recv() => Ok(frame),
            _closed = until_closed(&mut state) => self.leftover(&mut decode, &mut prefill),
            else => self.leftover(&mut decode, &mut prefill),
        }
    }

    /// A frame received before the link closed, or the reason it closed.
    fn leftover(
        &self,
        decode: &mut mpsc::Receiver<ReceivedFrame>,
        prefill: &mut mpsc::Receiver<ReceivedFrame>,
    ) -> Result<ReceivedFrame, Error> {
        if let Ok(frame) = decode.try_recv() {
            return Ok(frame);
        }
        if let Ok(frame) = prefill.try_recv() {
            return Ok(frame);
        }
        Err(Error::Closed(match &*self.shared.state.borrow() {
            LinkState::Closed(reason) => reason.clone(),
            LinkState::Open => CloseReason::Local,
        }))
    }

    /// Receive buffers of `priority` out of the pool are the frames the caller still holds, plus
    /// one being filled.
    #[must_use]
    pub fn buffers_out(&self, priority: Priority) -> usize {
        self.shared.lane(priority).pool.outstanding()
    }

    /// Where every receive buffer of the link lies, decode's then prefill's, for an engine that page-locks them. The
    /// buffers were allocated when the link was established and stay in place until this side is dropped and every
    /// frame is released.
    #[must_use]
    pub fn buffer_regions(&self) -> Vec<BufferRegion> {
        Priority::ALL
            .iter()
            .flat_map(|&priority| self.shared.lane(priority).pool.regions().iter().copied())
            .collect()
    }

    /// The link's state, which changes once, from open to closed.
    #[must_use]
    pub fn events(&self) -> watch::Receiver<LinkState> {
        self.shared.state.subscribe()
    }

    /// Close the link. The tasks end the streams and stop, and the sender's link closes with
    /// [`CloseReason::Peer`]. This returns once the tasks have stopped. Frames the caller holds
    /// stay valid until dropped.
    pub async fn close(&self) {
        self.shared.close(CloseReason::Local);
        join(&mut *self.tasks.lock().await).await;
    }
}

impl Drop for Inbound {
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

    use iroh::endpoint::{ConnectionError, ReadError};
    use tokio::io::DuplexStream;

    use super::Inbound;
    use crate::config::PRODUCTION;
    use crate::error::{CloseReason, IoCause};
    use crate::link::Stream;
    use crate::path::Watched;
    use crate::port::{Incarnation, LinkState};

    /// One end of an in-process pipe as a link stream, and the other end, which the case keeps open.
    fn pipe() -> (Stream, DuplexStream) {
        let (near, far) = tokio::io::duplex(1_024);
        let (reader, writer) = tokio::io::split(near);
        let stream = Stream {
            reader: Box::new(reader),
            writer: Box::new(writer),
        };
        (stream, far)
    }

    /// A watchdog holds its cause before it closes the connection, so a link task whose stream fails in between with
    /// this side's own close names the watchdog's cause; a link whose cause nobody held keeps `locally_closed`. A close
    /// that ignored the held cause recorded a watchdog's close as a local one, and no line named the move.
    #[tokio::test]
    async fn close_1__a_held_cause_names_a_close_that_a_locally_closed_stream_reached_first() {
        for (held, expected) in [
            (Some(IoCause::PathLeft), IoCause::PathLeft),
            (None, IoCause::LocallyClosed),
        ] {
            let ((decode, _decode_far), (prefill, _prefill_far)) = (pipe(), pipe());
            let inbound = Inbound::establish(
                PRODUCTION,
                "the peer".to_owned(),
                Incarnation(1),
                (decode, prefill),
                None,
            );
            if let Some(cause) = held {
                inbound.shared.hold(cause);
            }
            let lost = io::Error::from(ReadError::ConnectionLost(ConnectionError::LocallyClosed));
            inbound
                .shared
                .close(CloseReason::io("reading a frame", &lost));
            let state = inbound.events().borrow().clone();
            assert!(
                matches!(&state, LinkState::Closed(CloseReason::Io { cause, .. }) if *cause == expected),
                "held {held:?}: {state:?}"
            );
        }
    }
}
