//! One probe's part of the ring, over its adapter (`adapters`). It binds, writes its ready line, waits for its go file,
//! then opens its link to its successor and accepts its predecessor's, refusing a link from any other endpoint, as a
//! stage refuses one by id or key. Like a stage, it expects its predecessor at the address its go file names: on QUIC
//! the transport's start check refuses, at either end of a hop, a link that has had a path to another IP, and the probe
//! records the refusal in place of the link (`Error::LinkRefused`); on TLS the endpoint refuses, before any handshake,
//! a connection from another IP, and pins each handshake to the key the go file names, so a link that never opened
//! names the refusals its endpoint counted. A link that opened records the addresses its adapter names for it.
//! Each round, on the head's clock, the head sends its successor the round's frames, a decode frame, a prefill frame
//! or both; a body that receives a round's lead frame, its decode frame or else its prefill frame, forwards the
//! round's frames, so a round's two frames share every hop's flight; the tail answers each round with one plan frame
//! to the head, or forwards the round's frames to it when the closing hop carries the load's frames. The head starts
//! round n + 1 a round time after round n began, or once round n is back if that is later, as a ring serving one
//! session does; under bulk it starts rounds back to back with at most `window` in flight. After the run's seconds,
//! with every round back, the head sends the end marker on the lead frame's priority, each probe passes it on and
//! then closes its outbound link once every frame on it is written, so each link's receiver reads an orderly close
//! after the marker; any other close, a link that never opens, a frame that comes broken or out of order, or a wait
//! that passes its bound makes the probe's part unclean, and closing its links passes the failure round the ring.
//! While its role runs a probe watches both its links, so a link lost on either side is recorded by its own cause.
//! It records each link's transport counters as the link opens and then once a second (`counters`).

use std::time::Duration;

use std::fmt::Display;

use pluralis_transport::{CloseReason, Error as LinkError, Inbound, Outbound, Priority};
use tokio::time::{Instant, Interval, timeout, timeout_at};

use crate::adapters::Endpoint;
use crate::frames::{self, END, Size};
use crate::go;
use crate::links::{Tickets, Unopened, accepted, after, closing, opened};
use crate::records::{
    Counts, Direction, Line, Receiving, Record, Refusal, RoundTrips, agreed, priority_name,
};
use crate::{Fault, Options, Pace, Role, Stop};

mod close;
mod counters;
mod rounds;

use rounds::window;

/// units: seconds; how long both links have to open. Every probe is bound before any go file is written, so an
/// accept waits at most for its predecessor to read its own go file and dial.
const LINK_WAIT: Duration = Duration::from_secs(30);
/// units: seconds; how much longer than one round a probe waits for its next frame, or for a send's buffer, before it
/// calls its link stalled. It is above the QUIC idle timeout of 3 s, so on QUIC a silent path closes the link first,
/// named by its cause. A TLS link's user timeout of 330 s is longer, so there a silent path is recorded as a stall,
/// while a peer whose process ended closes its connections at once, named by their cause.
const STALL_MARGIN: Duration = Duration::from_secs(10);
/// units: seconds past one keep-alive interval of its adapter that a probe where a failure started waits for its
/// other link to close of itself, before it closes that link and so passes the failure on. A dead box's two neighbours
/// see their links to it close up to a keep-alive interval apart, so the failure passed on reaches the later one after
/// its own link's cause. A link that never opened starts a failure too: a start check's refusal closes the dialler's
/// link at once, so that close reaches the dialler before the failure the refusing probe passes on comes round the
/// ring. A probe the failure reached from a neighbour passes it on at once.
const OWN_CLOSE_MARGIN: Duration = Duration::from_secs(2);

/// How a probe's part over the adapter `E` ended once it ran: whether it was clean.
pub(crate) async fn run<E: Endpoint>(options: &Options) -> Result<bool, Stop> {
    let started = Instant::now();
    let endpoint = E::bind(options.bind).await.map_err(Stop::Bind)?;
    let record = Record::create(&options.records, started)
        .await
        .map_err(|error| Stop::Record(options.records.clone(), error))?;
    let address = endpoint.local_address().to_string();
    crate::ready(&address).map_err(Stop::Ready)?;
    let mut probe = Probe::new(options, record, E::KEEP_ALIVE);
    probe.serve(&endpoint, address).await.map_err(Stop::Fault)
}

/// What came off the inbound link.
enum Arrival {
    /// A whole frame in its stream's order, of its priority and round.
    Frame(Priority, u64),
    /// A frame the probe didn't send, or out of its stream's order; counted as broken.
    Broken,
}

/// Where the end marker is for this probe.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Marker {
    /// Not yet seen.
    Ahead,
    /// Sent by the head, which waits for it to come back.
    Sent,
    /// Received: the rounds are over.
    Came,
}

/// One probe, from its go file to its summary.
struct Probe {
    role: Role,
    options: Options,
    record: Record,
    stall: Duration,
    own_close: Duration,
    most_rounds: u64,
    /// The rounds the head keeps in flight (`window`).
    window: usize,
    tickets: Tickets,
    sent: Counts,
    received: Counts,
    next: [u64; 2],
    broken: u64,
    rounds: u64,
    trips: Vec<f64>,
    receiving: Receiving,
    marker: Marker,
    out_closed: bool,
    in_closed: bool,
    faults: u64,
    passed_on: Option<bool>,
    /// The last frame's span line, written when the probe next waits for a frame, when the head has timed its round
    /// trip, or when it writes its summary, so the record's write never delays a frame's forwarding or sits inside a
    /// timed round trip. Each frame received replaces it after that write, so at most one is held.
    span: Option<Line>,
    /// When the links' counters are next due: a second on from their open, then every second (`counters::ticks`).
    ticks: Interval,
}

impl Probe {
    /// The probe of `options` writing `record`, over an adapter whose keep-alives come `keep_alive` apart.
    fn new(options: &Options, record: Record, keep_alive: Duration) -> Self {
        let (stall, most_rounds) = match options.pace {
            Pace::Rounds(round) => {
                // why: the head starts each round at least a round after the last, so no frame of a later round
                // comes from it
                let most = options
                    .seconds
                    .as_millis()
                    .div_ceil(round.as_millis().max(1));
                let most = u64::try_from(most).unwrap_or(u64::MAX);
                (round.saturating_add(STALL_MARGIN), most)
            }
            // why: rounds back to back have no bound but the link's rate, so any round below the marker's may come
            Pace::Bulk => (STALL_MARGIN, END),
        };
        Self {
            role: options.role,
            options: options.clone(),
            record,
            stall,
            own_close: keep_alive.saturating_add(OWN_CLOSE_MARGIN),
            most_rounds,
            window: window(options),
            tickets: Tickets::default(),
            sent: Counts::default(),
            received: Counts::default(),
            next: [0, 0],
            broken: 0,
            rounds: 0,
            trips: Vec::new(),
            receiving: Receiving::default(),
            marker: Marker::Ahead,
            out_closed: false,
            in_closed: false,
            faults: 0,
            passed_on: None,
            span: None,
            ticks: counters::ticks(),
        }
    }

    async fn write(&mut self, line: &Line) -> Result<(), Fault> {
        self.record
            .write(line)
            .await
            .map_err(|error| Fault::Record(self.record.path().to_owned(), error))
    }

    /// The probe's whole part: its go file, its links, its role's frames, its closes and its summary; whether it was
    /// clean.
    async fn serve<E: Endpoint>(&mut self, endpoint: &E, address: String) -> Result<bool, Fault> {
        let options = &self.options;
        let round_ms = match options.pace {
            Pace::Rounds(round) => Some(u64::try_from(round.as_millis()).unwrap_or(u64::MAX)),
            Pace::Bulk => None,
        };
        let started = Line::Started {
            role: self.role.name(),
            address,
            round_ms,
            decode: options.round.frame(Priority::Decode),
            prefill: options.round.frame(Priority::Prefill),
            plan: options.plan,
            seconds: options.seconds.as_secs(),
        };
        self.write(&started).await?;
        let (predecessor, successor) = go::addresses::<E::Address>(&self.options.records).await?;
        let go = Line::Go {
            predecessor: predecessor.to_string(),
            successor: successor.to_string(),
        };
        self.write(&go).await?;
        self.links_and_frames(endpoint, predecessor, successor)
            .await?;
        self.summary().await
    }

    /// Open both links over `endpoint`, run the role's frames over them and close them.
    async fn links_and_frames<E: Endpoint>(
        &mut self,
        endpoint: &E,
        predecessor: E::Address,
        successor: E::Address,
    ) -> Result<(), Fault> {
        let deadline = after(Instant::now(), LINK_WAIT);
        // why: `accept` checks a link against the entry its peer is expected at, and a TLS endpoint accepts nothing
        // before its first entry, so the entry is set before either link is waited for
        endpoint.expect(&predecessor).map_err(Fault::Link)?;
        let predecessor_name = E::named(&predecessor);
        // why: each link's counters are read as it opens, so its open line holds the estimate of its handshake and
        // hellos, not one a second link's later open let the keep-alives move
        let (opened, (accepted, strangers)) = tokio::join!(
            async {
                let opened = opened(endpoint, &successor, deadline).await;
                opened.map(|link| (link.counters(), link))
            },
            async {
                let (accepted, strangers) = accepted(endpoint, &predecessor_name, deadline).await;
                (accepted.map(|link| (link.counters(), link)), strangers)
            },
        );
        for peer in strangers {
            self.write(&Line::Refused(Refusal::Id { peer })).await?;
        }
        let outbound = match opened {
            Ok(opened) => Some(opened),
            Err(why) => self.unopened(Direction::Outbound, &successor, why).await?,
        };
        let inbound = match accepted {
            Ok(accepted) => Some(accepted),
            Err(why) => self.unopened(Direction::Inbound, &predecessor, why).await?,
        };
        let ((outbound_read, outbound), (inbound_read, inbound)) =
            (outbound.unzip(), inbound.unzip());
        for (direction, peer, opened) in [
            (
                Direction::Outbound,
                &successor,
                outbound
                    .as_ref()
                    .map(|link| (link.path(), outbound_read.flatten())),
            ),
            (
                Direction::Inbound,
                &predecessor,
                inbound
                    .as_ref()
                    .map(|link| (link.path(), inbound_read.flatten())),
            ),
        ] {
            let Some((checked, read)) = opened else {
                continue;
            };
            // invariant: a QUIC link to or from an expected id always ran its start check, and a TLS link has none
            let (local, remote) = endpoint
                .link_addresses(checked, peer)
                .ok_or(Fault::Unchecked(direction))?;
            let line = Line::Link {
                direction,
                peer: peer.to_string(),
                local,
                remote,
            };
            self.write(&line).await?;
            self.write_counters(direction, read).await?;
        }
        self.ticks.reset();
        let (outbound, inbound) = match (outbound, inbound) {
            (Some(outbound), Some(inbound)) => (outbound, inbound),
            (outbound, inbound) => {
                // why: a link that opened alone is closed as a failed role's links are, so its peer fails too and
                // the record names the link's own close when one came; the failure started here, at the link that
                // never opened, so the close waits for the link's own first (`OWN_CLOSE_MARGIN`)
                if let Some(outbound) = outbound {
                    self.close_outbound(&outbound, false).await?;
                }
                if let Some(inbound) = inbound {
                    self.close_inbound(&inbound).await?;
                }
                return Ok(());
            }
        };
        let finished = match self.role {
            Role::Head => self.lead(&outbound, &inbound).await?,
            Role::Body | Role::Tail => self.relay(&outbound, &inbound).await?,
        };
        self.close_outbound(&outbound, finished).await?;
        self.close_inbound(&inbound).await
    }

    /// Record why the link of `direction` to or from `peer` never opened, a fault started here.
    async fn unopened<T>(
        &mut self,
        direction: Direction,
        peer: &(impl Display + Sync),
        why: Unopened,
    ) -> Result<Option<T>, Fault> {
        self.fault(false);
        self.write(&why.line(direction, peer.to_string())).await?;
        Ok(None)
    }

    /// Send one frame of `round`; whether it was submitted, since a link that closed or stalled is recorded and ends
    /// the role's frames.
    async fn send(
        &mut self,
        outbound: &Outbound,
        priority: Priority,
        size: Size,
        round: u64,
    ) -> Result<bool, Fault> {
        let length = size.length();
        let submitted = async {
            let mut buffer = outbound.acquire_buffer(priority, length).await?;
            frames::write(buffer.bytes_mut(), size, round);
            let ticket = outbound.send(buffer)?;
            self.tickets.hold(ticket).await
        };
        match timeout(self.stall, submitted).await {
            Ok(Ok(())) => {
                // why: the end marker is counted by neither end, so a hop's sent and received frames compare whole
                if round != END {
                    self.sent.of(priority).add(length);
                }
                Ok(true)
            }
            Ok(Err(LinkError::Closed(reason))) => {
                self.closed(Direction::Outbound, &reason, false).await?;
                Ok(false)
            }
            Ok(Err(defect)) => Err(Fault::Link(defect)),
            Err(_elapsed) => {
                self.stalled(Direction::Outbound, self.stall).await?;
                Ok(false)
            }
        }
    }

    /// The next frame off the inbound link by `until`, checked against its stream's order and the head's rounds;
    /// None once the link closed, the wait passed `until`, or `watched`, the outbound link while the role runs, closed
    /// first, each of which is recorded.
    async fn arrival(
        &mut self,
        inbound: &Inbound,
        until: Instant,
        watched: Option<&Outbound>,
    ) -> Result<Option<Arrival>, Fault> {
        self.spanned().await?;
        let waited = Instant::now();
        let received = timeout_at(until, inbound.receive());
        let received = match watched {
            None => Ok(received.await),
            Some(outbound) => tokio::select! {
                biased;
                received = received => Ok(received),
                reason = closing(outbound) => Err(reason),
            },
        };
        let frame = match received {
            Ok(Ok(Ok(frame))) => frame,
            Ok(Ok(Err(LinkError::Closed(reason)))) => {
                let orderly = self.ended() && reason == CloseReason::Peer;
                self.closed(Direction::Inbound, &reason, orderly).await?;
                return Ok(None);
            }
            Ok(Ok(Err(defect))) => return Err(Fault::Link(defect)),
            Ok(Err(_elapsed)) => {
                self.stalled(Direction::Inbound, waited.elapsed()).await?;
                return Ok(None);
            }
            Err(reason) => {
                self.closed(Direction::Outbound, &reason, false).await?;
                return Ok(None);
            }
        };
        let priority = frame.priority();
        let length = frame.bytes().len();
        let (first_byte, last_byte) = (frame.first_byte_at(), frame.last_byte_at());
        let span = last_byte.saturating_duration_since(first_byte);
        let read = frames::round_of(frame.bytes(), self.expected(priority));
        // why: the frame's credit goes back before anything is forwarded, as a stage releases a frame it has read
        drop(frame);
        let stream = usize::from(priority == Priority::Prefill);
        let next = self.next.get(stream).copied().unwrap_or(0);
        // why: the end marker travels on the returning priority, which outruns the other on one connection, so a
        // round's other frame may still come after the marker, while none on the marker's own priority may
        let returning = self.returning();
        let stream_ended = self.ended() && priority == returning;
        // why: the head's own marker comes back only once it has sent it
        let due = match self.role {
            Role::Head => Marker::Sent,
            Role::Body | Role::Tail => Marker::Ahead,
        };
        let reason = match read {
            Ok(END) if priority == returning && self.marker == due => {
                self.marker = Marker::Came;
                return Ok(Some(Arrival::Frame(priority, END)));
            }
            Ok(round) if round == next && round < self.most_rounds && !stream_ended => {
                self.received.of(priority).add(length);
                self.receiving.took(first_byte, last_byte);
                self.span = Some(Line::Span {
                    priority: priority_name(priority),
                    round,
                    bytes: length,
                    span_us: u64::try_from(span.as_micros()).unwrap_or(u64::MAX),
                });
                if let Some(slot) = self.next.get_mut(stream) {
                    *slot = round.saturating_add(1);
                }
                return Ok(Some(Arrival::Frame(priority, round)));
            }
            Ok(_) if stream_ended => "after_end",
            Ok(round) if round == next => "past_run",
            Ok(_) => "out_of_order",
            Err(broken) => broken.name(),
        };
        self.broken = self.broken.saturating_add(1);
        self.fault(false);
        let line = Line::Broken {
            priority: priority_name(priority),
            reason,
        };
        self.write(&line).await?;
        Ok(Some(Arrival::Broken))
    }

    /// The frame of `priority` on the inbound link, None for a priority that carries none there: the head gets plan
    /// frames on decode and nothing on prefill when the closing hop carries plan frames, and every other inbound link
    /// the round's frames.
    const fn expected(&self, priority: Priority) -> Option<Size> {
        match (self.role, self.options.plan, priority) {
            (Role::Head, Some(plan), Priority::Decode) => Some(plan),
            (Role::Head, Some(_), Priority::Prefill) => None,
            (Role::Head, None, _) | (Role::Body | Role::Tail, _, _) => {
                self.options.round.frame(priority)
            }
        }
    }

    /// The priority a round comes back on and the end marker comes on, on the inbound link: decode at a head whose
    /// closing hop carries plan frames, the round's lead frame's priority everywhere else.
    const fn returning(&self) -> Priority {
        match (self.role, self.options.plan) {
            (Role::Head, Some(_)) => Priority::Decode,
            (Role::Head, None) | (Role::Body | Role::Tail, _) => self.options.round.lead().0,
        }
    }

    async fn closed(
        &mut self,
        direction: Direction,
        reason: &CloseReason,
        orderly: bool,
    ) -> Result<(), Fault> {
        match direction {
            Direction::Outbound => self.out_closed = true,
            Direction::Inbound => self.in_closed = true,
        }
        if !orderly {
            self.fault(*reason == CloseReason::Peer);
        }
        let line = Line::Closed {
            direction,
            reason: reason.kind(),
            cause: reason.cause(),
            orderly,
        };
        self.write(&line).await
    }

    /// Whether the end marker came: the rounds are over.
    fn ended(&self) -> bool {
        self.marker == Marker::Came
    }

    /// Count a fault; the first says whether the failure was passed on, by a neighbour's close, or started here.
    fn fault(&mut self, passed_on: bool) {
        self.faults = self.faults.saturating_add(1);
        if self.passed_on.is_none() {
            self.passed_on = Some(passed_on);
        }
    }

    /// Record that a wait on the link of `direction` passed its bound after `waited`.
    async fn stalled(&mut self, direction: Direction, waited: Duration) -> Result<(), Fault> {
        self.fault(false);
        let waited_ms = u64::try_from(waited.as_millis()).unwrap_or(u64::MAX);
        self.write(&Line::Stalled {
            direction,
            waited_ms,
        })
        .await
    }

    /// Write the last frame's span line, if one is held.
    async fn spanned(&mut self) -> Result<(), Fault> {
        match self.span.take() {
            Some(line) => self.write(&line).await,
            None => Ok(()),
        }
    }

    /// Write the summary; whether the probe's part was clean: no fault, the end marker passed, both links closed and
    /// the frames counted as its role sends and receives them (`records::agreed`).
    async fn summary(&mut self) -> Result<bool, Fault> {
        self.spanned().await?;
        let counted = agreed(
            self.role,
            self.options.shape(),
            self.rounds,
            self.sent,
            self.received,
        );
        let receiving_us = self.receiving.micros();
        let clean =
            self.faults == 0 && self.ended() && self.out_closed && self.in_closed && counted;
        let line = Line::Summary {
            role: self.role.name(),
            rounds: self.rounds,
            sent: self.sent,
            received: self.received,
            receiving_us,
            broken: self.broken,
            ended: self.ended(),
            round_trip_ms: RoundTrips::of(&mut self.trips),
            clean,
        };
        self.write(&line).await?;
        Ok(clean)
    }
}
