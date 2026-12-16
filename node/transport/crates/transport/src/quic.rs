//! The Iroh QUIC adapter runs Iroh 1.4.0 over noq 1.4.0; a ring's links run the TLS adapter until QUIC's burst-pacing
//! fix has its own numbers. A link is one QUIC connection with two bidirectional streams, decode at a higher stream
//! priority than prefill, so noq's scheduler sends decode bytes first.
//!
//! The endpoint is built from [`QUIC_PRODUCTION`](crate::config::QUIC_PRODUCTION), which lists
//! every setting with its source. Relays and address lookup are off, so a peer is dialled at the
//! direct addresses its manifest entry names. The endpoint holds one socket, on the address it is
//! bound to, with Iroh's default sockets cleared and the portmapper off. Bound to one interface
//! address, it offers its peers that address as its only NAT traversal candidate; bound to the
//! unspecified address, its one socket still offers every interface address of its family. The
//! opening side dials, opens the two streams and
//! writes their hellos. The accepting side runs one acceptor task that takes each incoming
//! connection, accepts its two streams and reads their hellos under the hello timeout, with each
//! connection on its own task, so a slow handshake delays no other. A link then waits for `accept`
//! with nothing read past its hellos, no credit granted and its connection's receive window at
//! [`PENDING_RECEIVE_WINDOW`], the hellos' 48 bytes. `accept` widens the window to the production
//! one and starts the link. A link that completes while the accept queue already holds the
//! backlog's links is refused with a named close, code 1 and "the accept queue is full", so the
//! acceptor never waits on `accept`. A connection that fails its handshake is dropped. A handshake
//! task that panics, a defect, stops the acceptor with [`EndpointState::ListenerFailed`] naming it
//! on `events`, and `accept` then returns [`Error::Listener`]. Each stream half holds a handle on
//! its connection, so the connection lives exactly as long as the link's streams. Ending a stream
//! waits, for at most the idle timeout, until the peer has acknowledged its end. noq closes a
//! connection the moment its last handle drops, and a close that overtook the end of a stream would
//! read at the peer as a lost connection rather than as a close. The shape follows the pair
//! benchmark's Iroh arm (the endpoint from one settings source, a class stream per priority),
//! without its key files and path sampling.

use std::collections::HashMap;
use std::fmt;
use std::net::SocketAddr;
use std::ops::ControlFlow;
use std::str::FromStr;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use iroh::endpoint::{
    Builder, ConnectOptions, Connection, IdleTimeout, PathEventStream, PortmapperConfig,
    QuicTransportConfig, VarInt, presets,
};
use iroh::{Endpoint, EndpointAddr, EndpointId, TransportAddr};
use noq_proto::congestion::ControllerFactory;
use tokio::sync::mpsc::error::TrySendError;
use tokio::sync::{mpsc, watch};
use tokio::task::{JoinError, JoinSet};

use crate::burst::BurstFactory;
use crate::config::{Congestion, PENDING_RECEIVE_WINDOW, Pacing, QuicSettings, TransportConfig};
use crate::error::Error;
use crate::inbound::{Inbound, read_hellos};
use crate::link::{Stream, usize_from};
use crate::outbound::Outbound;
use crate::path::{PathSet, WatchdogInputs, check_start};
use crate::port::{EndpointState, Incarnation, Priority, TransportPort};

mod remote;
mod stream;
pub use remote::RemotePath;
use stream::{open_stream, stream};

/// A QUIC peer, identified by its endpoint id (its public key) and the direct socket addresses it listens on.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QuicAddress {
    /// The endpoint id.
    pub id: EndpointId,
    /// The direct socket addresses.
    pub addresses: Vec<SocketAddr>,
}

impl fmt::Display for QuicAddress {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let addresses: Vec<String> = self.addresses.iter().map(ToString::to_string).collect();
        write!(formatter, "{}@{}", self.id, addresses.join(","))
    }
}

impl FromStr for QuicAddress {
    type Err = Error;

    /// `<endpoint id in hex>@<ip:port>[,<ip:port>...]`, the form `Display` writes.
    fn from_str(text: &str) -> Result<Self, Error> {
        let refuse = |detail: String| {
            Error::Connect(format!(
                "{text:?} is not an endpoint id and addresses: {detail}"
            ))
        };
        let (id, addresses) = text
            .split_once('@')
            .ok_or_else(|| refuse("no '@' between the id and the addresses".to_owned()))?;
        let id = id.parse().map_err(|error| refuse(format!("{error}")))?;
        let addresses = addresses
            .split(',')
            .map(|address| address.parse().map_err(|error| refuse(format!("{error}"))))
            .collect::<Result<_, _>>()?;
        Ok(Self { id, addresses })
    }
}

/// The application error code and reason that a QUIC endpoint closes a link's connection with when
/// its accept queue already holds the backlog's links. The dialler reads a named close rather than
/// a lost connection.
const QUEUE_FULL: (VarInt, &[u8]) = (VarInt::from_u32(1), b"the accept queue is full");

/// A link whose two streams and hellos came waits for `accept`. Nothing past its hellos is read, no
/// credit is granted, and its connection's receive window stays at [`PENDING_RECEIVE_WINDOW`] until
/// `accept` takes it. It keeps the address its connection came from and the path events since its
/// handshake completed, so `accept`'s start check sees that address, the remote of every `Opened` or
/// `Selected` event among them, which covers a path that closed while the link waited, and every path
/// the connection holds then; a path that opened and closed inside a lag of the events is in none.
struct Pending {
    remote: EndpointId,
    arrival: TransportAddr,
    events: PathEventStream,
    incarnation: Incarnation,
    decode: Stream,
    prefill: Stream,
    connection: Connection,
}

impl Pending {
    /// Refuse the link by closing its connection with [`QUEUE_FULL`], which the dialler reads by
    /// name.
    fn refuse(self) {
        let (code, reason) = QUEUE_FULL;
        self.connection.close(code, reason);
    }
}

/// An endpoint of the QUIC adapter.
pub struct QuicEndpoint {
    endpoint: Endpoint,
    /// The one address the endpoint is bound to.
    bound: SocketAddr,
    /// The peers whose links `accept` checks, by endpoint id, each with the addresses its manifest entry names. The
    /// lock never waits across an await, so `accept` takes a link and checks it without awaiting.
    expected: Mutex<HashMap<EndpointId, PathSet>>,
    config: TransportConfig,
    settings: QuicSettings,
    /// The transport configuration of a connection this endpoint dials, which gives the peer no stream of its own.
    dialling: QuicTransportConfig,
    /// The connection receive window of a link once `accept` has taken it is two stream windows.
    receive_window: VarInt,
    links: tokio::sync::Mutex<mpsc::Receiver<Pending>>,
    state: watch::Receiver<EndpointState>,
    _acceptor: JoinSet<()>,
}

impl QuicEndpoint {
    /// Bind a QUIC endpoint on `address` with a fresh identity; port 0 takes a free port.
    ///
    /// # Errors
    ///
    /// [`Error::Setting`] for a setting outside its range, or for an unspecified `address` (`0.0.0.0` or `[::]`,
    /// an IPv4-mapped one included) named as the setting `address`, before anything binds; [`Error::Connect`] when a
    /// setting is out of the library's range or the socket cannot be bound.
    pub async fn bind(
        address: SocketAddr,
        config: TransportConfig,
        settings: QuicSettings,
    ) -> Result<Self, Error> {
        config.validate()?;
        settings.validate()?;
        // why: a socket on the unspecified address offers its peers every interface address of its family as NAT
        // traversal candidates, so a link could leave the one address pair its hop's route trace proved
        if address.ip().to_canonical().is_unspecified() {
            return Err(Error::Setting {
                setting: "address",
                value: address.to_string(),
                range: "an interface's own address, never the unspecified 0.0.0.0 or [::]"
                    .to_owned(),
            });
        }
        // invariant: a link has two priorities, so the conversion is exact and the fallback never taken
        let link_streams = u32::try_from(Priority::ALL.len()).unwrap_or(u32::MAX);
        let receive_window = connection_window(&settings)?;
        // invariant: the pending window is the two 24-byte hellos, so the conversion is exact and the fallback never
        // taken
        let pending = VarInt::from_u32(u32::try_from(PENDING_RECEIVE_WINDOW).unwrap_or(u32::MAX));
        let dialling = transport_config(&settings, 0, receive_window)?;
        // why: Builder::empty() starts with an IPv4 and an IPv6 socket on the unspecified address, and bind_addr drops
        // only the default of its own family, so the defaults are cleared first and the endpoint holds one socket
        let builder = Builder::empty()
            .preset(presets::Minimal)
            .clear_ip_transports()
            .bind_addr(address)
            .map_err(|error| Error::Connect(format!("the bind address {address}: {error}")))?
            // why: validate refuses the portmapper setting on, so the endpoint maps no port and offers its peers no
            // mapped address
            .portmapper_config(PortmapperConfig::Disabled)
            .alpns(vec![settings.alpn.value.to_vec()])
            .transport_config(transport_config(&settings, link_streams, pending)?);
        let endpoint = builder.bind().await.map_err(|error| {
            Error::Connect(format!("binding a QUIC endpoint on {address}: {error}"))
        })?;
        let [bound] = endpoint.bound_sockets()[..] else {
            return Err(Error::Connect(format!(
                "the QUIC endpoint on {address} holds {:?}, not the one socket it was bound to",
                endpoint.bound_sockets()
            )));
        };
        let (sender, links) = mpsc::channel(usize_from(config.accept_backlog.value));
        let (state, events) = watch::channel(EndpointState::Accepting);
        let mut acceptor = JoinSet::new();
        acceptor.spawn(accept_connections(
            endpoint.clone(),
            config,
            settings.idle_timeout.value,
            sender,
            state,
        ));
        Ok(Self {
            endpoint,
            bound,
            expected: Mutex::new(HashMap::new()),
            config,
            settings,
            dialling,
            receive_window,
            links: tokio::sync::Mutex::new(links),
            state: events,
            _acceptor: acceptor,
        })
    }

    /// The endpoint's state, which changes at most once, from accepting to closed with the failure of its acceptor.
    #[must_use]
    pub fn events(&self) -> watch::Receiver<EndpointState> {
        self.state.clone()
    }

    /// Expect links from `peer`: `accept` checks each link from its endpoint id against the addresses its entry names,
    /// and refuses one that has had a path to another IP. A second call for the same id replaces its addresses. A link
    /// from an id nobody expects passes unchecked, for the caller to refuse by id.
    ///
    /// # Errors
    ///
    /// [`Error::Connect`] for an entry with no address.
    pub fn expect(&self, peer: &QuicAddress) -> Result<(), Error> {
        let allowed = PathSet::of(peer)?;
        // why: the lock covers one insert, which doesn't panic, so a poisoned lock holds a whole table
        self.expected
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .insert(peer.id, allowed);
        Ok(())
    }

    /// The addresses `accept` checks a link from `peer` against, if anyone expects it.
    fn allowed(&self, peer: EndpointId) -> Option<PathSet> {
        // why: the lock covers one lookup and its clone, which don't panic, so a poisoned lock holds a whole table
        self.expected
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get(&peer)
            .cloned()
    }
}

impl TransportPort for QuicEndpoint {
    type Address = QuicAddress;

    fn local_address(&self) -> QuicAddress {
        QuicAddress {
            id: self.endpoint.id(),
            addresses: self.endpoint.bound_sockets(),
        }
    }

    /// Dial `peer`, check the paths the connection can show once it returns against the addresses `peer` names, and
    /// only then open the two streams and write their hellos, so no byte leaves before the check. The paths are the
    /// remote of every `Opened` or `Selected` event waiting once the check subscribes and every path the connection
    /// holds then; a path that opened and closed before the subscription, or inside a lag of the events, is in none.
    async fn open(&self, peer: &QuicAddress) -> Result<Outbound, Error> {
        let allowed = PathSet::of(peer)?;
        let target = peer
            .addresses
            .iter()
            .fold(EndpointAddr::new(peer.id), |target, address| {
                target.with_ip_addr(*address)
            });
        let options = ConnectOptions::new().with_transport_config(self.dialling.clone());
        let connection = self
            .endpoint
            .connect_with_opts(target, self.settings.alpn.value, options)
            .await
            .map_err(|error| Error::Connect(format!("connecting to {peer}: {error}")))?
            .await
            .map_err(|error| Error::Connect(format!("connecting to {peer}: {error}")))?;
        // invariant: the subscription comes before the start check reads the path list, the order Iroh's path watcher
        // needs so that no change between the two is missed
        let mut events = connection.path_events();
        let record = check_start(&connection, &mut events, None, allowed, self.bound)?;
        let watchdog_inputs = WatchdogInputs::new(&connection, events, record);
        let decode = open_stream(&connection, Priority::Decode, &self.settings).await?;
        let prefill = open_stream(&connection, Priority::Prefill, &self.settings).await?;
        Outbound::establish(
            self.config,
            Incarnation::next(),
            decode,
            prefill,
            Some(watchdog_inputs),
            None,
        )
        .await
    }

    /// Take the next link whose hellos came. A link from an expected id is checked first, against the addresses its
    /// entry names, and refused when it has had a path to another IP; a link from an id nobody expects passes
    /// unchecked. Nothing awaits between taking the link off the queue and returning it, so a timeout around this call
    /// cuts only the wait for the queue and loses no link.
    async fn accept(&self) -> Result<Inbound, Error> {
        let next = self.links.lock().await.recv().await;
        let Some(mut pending) = next else {
            return Err(match &*self.state.borrow() {
                EndpointState::ListenerFailed(detail) => Error::Listener(detail.clone()),
                EndpointState::Accepting => {
                    Error::Connect("the QUIC endpoint stopped accepting".to_owned())
                }
            });
        };
        let watchdog_inputs = match self.allowed(pending.remote) {
            Some(allowed) => {
                let record = check_start(
                    &pending.connection,
                    &mut pending.events,
                    Some(&pending.arrival),
                    allowed,
                    self.bound,
                )?;
                Some(WatchdogInputs::new(
                    &pending.connection,
                    pending.events,
                    record,
                ))
            }
            None => None,
        };
        pending.connection.set_receive_window(self.receive_window);
        Ok(Inbound::establish(
            self.config,
            pending.remote.to_string(),
            pending.incarnation,
            (pending.decode, pending.prefill),
            watchdog_inputs,
        ))
    }
}

/// A setting the library refuses, by name.
fn setting_refused(field: &str, detail: &str) -> Error {
    Error::Connect(format!("the QUIC setting {field}: {detail}"))
}

/// The connection receive window of a started link is exactly its two stream windows.
fn connection_window(settings: &QuicSettings) -> Result<VarInt, Error> {
    // invariant: a link has two priorities, so the conversion is exact and the fallback never taken
    let streams = u32::try_from(Priority::ALL.len()).unwrap_or(u32::MAX);
    settings
        .stream_receive_window
        .value
        .checked_mul(u64::from(streams))
        .and_then(|bytes| VarInt::from_u64(bytes).ok())
        .ok_or_else(|| {
            setting_refused(
                "stream_receive_window",
                "twice the window is above a QUIC integer",
            )
        })
}

/// The library's transport configuration comes from the settings. It allows `peer_streams`
/// bidirectional streams for the peer to open, the link's two on an accepted connection and none on
/// a dialled one, since the dialler opens both. A connection's receive window is `receive_window`.
/// On an accepted connection it is the pending window until `accept` takes its link, and on a
/// dialled one it is two stream windows.
///
/// A peer gets an allowance for those streams and nothing else. It gets no other bidirectional
/// stream, no unidirectional stream and no datagrams. Data on a stream the adapter never accepts
/// still sits in noq's receive buffers, so without these limits a peer could hold host memory
/// outside the frame pools (noq's defaults allow 100 unidirectional streams and an unbounded
/// connection window).
///
/// Segmentation offload follows the settings, off in production, so a sender hands the socket one datagram per
/// `sendmsg` and a path that loses multi-datagram sends still carries the link.
fn transport_config(
    settings: &QuicSettings,
    peer_streams: u32,
    receive_window: VarInt,
) -> Result<QuicTransportConfig, Error> {
    let window = VarInt::from_u64(settings.stream_receive_window.value)
        .map_err(|error| setting_refused("stream_receive_window", &error.to_string()))?;
    let idle = IdleTimeout::try_from(settings.idle_timeout.value)
        .map_err(|error| setting_refused("idle_timeout", &error.to_string()))?;
    let controller = controller(settings);
    let mut builder = QuicTransportConfig::builder()
        .stream_receive_window(window)
        .receive_window(receive_window)
        .send_window(settings.send_window.value)
        .congestion_controller_factory(controller)
        .keep_alive_interval(settings.keep_alive.value)
        .max_idle_timeout(Some(idle))
        .max_concurrent_bidi_streams(VarInt::from_u32(peer_streams))
        .max_concurrent_uni_streams(VarInt::from_u32(0))
        .datagram_receive_buffer_size(None)
        .enable_segmentation_offload(settings.segmentation_offload.value);
    if let Some(threshold) = settings.packet_threshold.value {
        builder = builder.packet_threshold(threshold);
    }
    Ok(builder.build())
}

/// The congestion controller of the settings: BBR version 3 as noq-proto releases it, with its application-limited
/// marker renewed when the pacing mode asks, and under a burst limit when the mode gives one, so a frame the path
/// has carried before leaves in one flight.
pub(crate) fn controller(settings: &QuicSettings) -> Arc<dyn ControllerFactory + Send + Sync> {
    let mut bbr = match settings.congestion.value {
        Congestion::Bbr3 => noq_proto::congestion::Bbr3Config::default(),
    };
    bbr.renew_app_limited(settings.pacing.value != Pacing::Stock);
    match settings.pacing.value {
        Pacing::Burst { ceiling } => Arc::new(BurstFactory::new(Arc::new(bbr), ceiling)),
        Pacing::Stock | Pacing::AppLimited => Arc::new(bbr),
    }
}

/// The acceptor takes each incoming connection and hands each link whose hellos came to `accept`.
async fn accept_connections(
    endpoint: Endpoint,
    config: TransportConfig,
    ending_bound: Duration,
    links: mpsc::Sender<Pending>,
    state: watch::Sender<EndpointState>,
) {
    let backlog = usize_from(config.accept_backlog.value);
    let mut handshakes: JoinSet<Result<Pending, Error>> = JoinSet::new();
    loop {
        tokio::select! {
            incoming = endpoint.accept() => {
                let Some(incoming) = incoming else { return };
                if handshakes.len() < backlog {
                    handshakes.spawn(handshake(incoming, config, ending_bound));
                }
            }
            Some(done) = handshakes.join_next() => {
                if settle(done, &links, &state, Pending::refuse).is_break() {
                    return;
                }
            }
        }
    }
}

/// Settle one finished handshake task without waiting. The acceptor hands a link `T` whose hellos
/// came to `accept`, or calls `refuse` on it when the accept queue already holds the backlog's
/// links, and drops a connection that failed its handshake. A task that itself failed (it panicked,
/// a defect in this endpoint) stops the endpoint, with the failure named on its state watch, so
/// `accept` returns [`Error::Listener`] naming it. The acceptor never waits on `accept`, so it
/// collects a failed task while the queue is full too. Breaks when the acceptor stops.
fn settle<T>(
    done: Result<Result<T, Error>, JoinError>,
    links: &mpsc::Sender<T>,
    state: &watch::Sender<EndpointState>,
    refuse: impl FnOnce(T),
) -> ControlFlow<()> {
    match done {
        Ok(Ok(link)) => match links.try_send(link) {
            Ok(()) => ControlFlow::Continue(()),
            // why: the queue already holds the backlog's links; the link is refused by name, as TCP refuses a pair
            // past the backlog, instead of the acceptor waiting on `accept`
            Err(TrySendError::Full(link)) => {
                refuse(link);
                ControlFlow::Continue(())
            }
            Err(TrySendError::Closed(_)) => ControlFlow::Break(()),
        },
        // why: a connection that fails its handshake or never opens its streams is dropped; the next one is not
        // delayed by it, and the dialling side learns the failure from its own connect
        Ok(Err(_refused)) => ControlFlow::Continue(()),
        Err(failed) => {
            // boundary: a handshake task that panicked is a defect; the endpoint stops accepting, crash-only, and
            // names the failure, and returning drops every handshake still running
            state.send_replace(EndpointState::ListenerFailed(format!(
                "a handshake task failed: {failed}"
            )));
            ControlFlow::Break(())
        }
    }
}

/// Accept one connection's two streams and read their hellos, each under the hello timeout. The
/// address the connection came from is kept, and its path events are subscribed to once its
/// handshake completes, before anything else is read, for `accept`'s start check.
async fn handshake(
    incoming: iroh::endpoint::Incoming,
    config: TransportConfig,
    ending_bound: Duration,
) -> Result<Pending, Error> {
    let arrival = TransportAddr::from(incoming.remote_addr());
    let streams = async {
        let connection = incoming
            .await
            .map_err(|error| Error::Connect(format!("accepting a QUIC connection: {error}")))?;
        let events = connection.path_events();
        let accept = |name: &'static str| {
            let connection = connection.clone();
            async move {
                let (send, receive) = connection.accept_bi().await.map_err(|error| {
                    Error::Connect(format!("accepting the {name} stream: {error}"))
                })?;
                Ok::<_, Error>(stream(&connection, send, receive, ending_bound))
            }
        };
        let first = accept("first").await?;
        let second = accept("second").await?;
        Ok::<_, Error>((connection, events, first, second))
    };
    let (connection, events, first, second) =
        tokio::time::timeout(config.hello_timeout.value, streams)
            .await
            .map_err(|_elapsed| {
                Error::Connect("no streams within the hello timeout".to_owned())
            })??;
    let (incarnation, decode, prefill) = read_hellos(config, first, second).await?;
    Ok(Pending {
        remote: connection.remote_id(),
        arrival,
        events,
        incarnation,
        decode,
        prefill,
        connection,
    })
}

#[cfg(test)]
#[expect(
    non_snake_case,
    reason = "the assertion id leads each test name, joined to the rest by a double underscore"
)]
mod tests {
    use std::ops::ControlFlow;

    use tokio::sync::{mpsc, watch};
    use tokio::task::JoinSet;

    use super::{Pending, settle};
    use crate::error::Error;
    use crate::port::EndpointState;

    #[tokio::test]
    async fn iroh_5__a_handshake_task_that_panics_stops_the_endpoint_and_names_its_failure() {
        let (links, _waiting) = mpsc::channel::<Pending>(1);
        let (state, events) = watch::channel(EndpointState::Accepting);
        let refused = settle(Ok(Err(Error::Timeout)), &links, &state, Pending::refuse);
        assert_eq!(
            (refused, events.borrow().clone()),
            (ControlFlow::Continue(()), EndpointState::Accepting)
        );
        let mut handshakes: JoinSet<Result<Pending, Error>> = JoinSet::new();
        handshakes.spawn(async { panic!("a defect in the handshake") });
        let panicked = handshakes.join_next().await.unwrap();
        let settled = settle(panicked, &links, &state, Pending::refuse);
        let named = events.borrow().clone();
        assert_eq!(settled, ControlFlow::Break(()));
        assert!(
            matches!(&named, EndpointState::ListenerFailed(detail) if detail.contains("a defect in the handshake")),
            "{named:?}"
        );
    }

    /// In the sequence the reviewers raised, the accept queue is full and nobody takes from it,
    /// another link completes, and then a running handshake task panics. The completed link is
    /// refused at once and the acceptor goes on, so it still collects the panicked task and names
    /// it on the state watch. An acceptor that waited for room never collected the panic, and the
    /// state stayed `Accepting`.
    #[tokio::test]
    async fn iroh_6__a_full_accept_queue_still_lets_the_acceptor_name_a_panicked_handshake() {
        let (links, _waiting) = mpsc::channel(1);
        let (state, events) = watch::channel(EndpointState::Accepting);
        links.try_send("the waiting link").unwrap();
        let mut refused = Vec::new();
        let delivered = settle(Ok(Ok("the next link")), &links, &state, |link| {
            refused.push(link);
        });
        assert_eq!(
            (delivered, refused),
            (ControlFlow::Continue(()), vec!["the next link"])
        );
        let mut handshakes: JoinSet<Result<&str, Error>> = JoinSet::new();
        handshakes.spawn(async { panic!("a defect in the handshake") });
        let panicked = handshakes.join_next().await.unwrap();
        let settled = settle(panicked, &links, &state, drop);
        let named = events.borrow().clone();
        assert_eq!(settled, ControlFlow::Break(()));
        assert!(
            matches!(&named, EndpointState::ListenerFailed(detail) if detail.contains("a defect in the handshake")),
            "{named:?}"
        );
    }
}
