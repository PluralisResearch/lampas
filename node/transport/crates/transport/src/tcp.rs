//! The TCP adapter runs a link as two TCP connections, one per priority. Plain TCP carries no
//! identity, so it is the benchmark's transport; [`crate::tls`] runs the same connections in TLS.
//!
//! Each connection takes an upgrade step between its connect or accept and its hello: none on
//! plain TCP, a handshake on TLS, whose acceptor may also refuse an address before the handshake
//! and drop the listener once its expected links pair. The opening side connects twice, upgrades
//! each connection and writes its hello. The acceptor task upgrades each new connection and reads
//! its hello under one hello timeout, pairs the decode and prefill connections whose hellos name
//! one random link id from one peer (on plain TCP, one IP; the incarnation never pairs, since every
//! process counts it from 1), and hands each pair to `accept`. A pair that completes while the
//! accept queue holds the backlog's links is refused, as a kernel refuses past its listen backlog,
//! so the acceptor never waits on `accept`. A connection whose hello doesn't come in the hello
//! timeout is dropped, and so is a half-pair whose partner doesn't, timed from its first arrival,
//! so a late partner never revives it; neither delays another link, and the half-pairs held are
//! bounded by the backlog, the oldest dropped first. An accept error of one incoming connection
//! (refused, reset or aborted before it was taken) drops it; any other, descriptor exhaustion
//! among them, closes the endpoint with [`EndpointState::ListenerFailed`] and `accept` returns
//! [`Error::Listener`], where retrying would spin. Every connection sets `TCP_NODELAY`, and on Linux
//! the prefill connection sets `TCP_NOTSENT_LOWAT` to the queued-prefill bound; decode has its own
//! connection, so only prefill's bytes in flight at the shared bottleneck can delay a decode frame.
//! Every connection closes when its peer falls silent, as fast as QUIC closes one, through
//! keep-alive probes after one QUIC keep-alive interval of quiet and, on Linux, a user timeout of
//! the QUIC idle timeout, which also closes a link whose peer holds its receive window at zero that
//! long, read as an I/O fault. A dialler's connect and upgrade share the hello timeout.
//! Unverified: the keep-alive probes, and both bounds on an accepted connection; a loopback peer's
//! kernel answers every probe, and an acceptor writes too few grant bytes to meet a zero window.
//! The shape is the pair benchmark's TCP arm without its striping: options set before the connect.

use std::collections::HashMap;
use std::future::Future;
use std::hash::Hash;
use std::net::{IpAddr, SocketAddr};
use std::sync::Arc;
use std::time::Duration;

use tokio::io::AsyncRead;
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::mpsc::error::TrySendError;
use tokio::sync::{mpsc, watch};
use tokio::task::JoinSet;
use tokio::time::{Instant, timeout};

use crate::config::{PROBES_PER_IDLE_TIMEOUT, QUIC_PRODUCTION, TransportConfig};
use crate::error::Error;
use crate::inbound::Inbound;
use crate::link::{Stream, usize_from};
use crate::outbound::Outbound;
use crate::port::{EndpointState, Incarnation, LinkId, Priority, TransportPort};
use crate::wire::Hello;

/// How an adapter over TCP names a link's other end, as its dialler is given it and as an upgrade proves it.
pub(crate) trait PeerAddress: Send + Sync + 'static {
    /// What a link's two connections share, beside their link id, for the acceptor to pair them.
    type Pairing: Copy + Eq + Hash + Send + 'static;

    /// The socket address a dialler connects to.
    fn socket(&self) -> SocketAddr;

    /// What this end's connections pair by.
    fn pairing(&self) -> Self::Pairing;
}

impl PeerAddress for SocketAddr {
    /// The IP alone, since a dialler's two connections leave from two ports.
    type Pairing = IpAddr;

    fn socket(&self) -> SocketAddr {
        *self
    }

    fn pairing(&self) -> IpAddr {
        self.ip()
    }
}

/// The step between a TCP connection's connect or accept, its options set, and its hello; the hello and the frames
/// cross the connection it returns. The acceptor runs each in its own task under the hello timeout, which the hello's
/// read shares, so a stalled upgrade delays no other link and holds one backlog place until that timeout passes.
pub(crate) trait Upgrade: Send + Sync + 'static {
    /// How this adapter names a link's other end.
    type Address: PeerAddress;
    /// The connection the hello and the frames cross once upgraded.
    type Connection: AsyncRead + Send + Unpin + 'static;

    /// Upgrade a connection dialled to `peer`, under the hello timeout the connect started.
    fn dial(
        &self,
        connection: TcpStream,
        peer: &Self::Address,
    ) -> impl Future<Output = Result<Self::Connection, Error>> + Send;

    /// Upgrade a connection accepted from `from`, with the peer it proved; nothing drops it.
    fn accept(
        &self,
        connection: TcpStream,
        from: SocketAddr,
    ) -> impl Future<Output = Option<(Self::Address, Self::Connection)>> + Send;

    /// Split an upgraded connection into a link stream's two halves.
    fn split(connection: Self::Connection) -> Stream;

    /// Connect to `to`; plain TCP lets the kernel choose the source address.
    fn connect(&self, to: SocketAddr) -> impl Future<Output = std::io::Result<TcpStream>> + Send {
        TcpStream::connect(to)
    }

    /// Whether to upgrade a connection from `from` at all, asked before it takes a backlog place.
    fn admits(&self, _from: SocketAddr) -> bool {
        true
    }

    /// Note `peer`'s link, about to go to `accept`; true when it is the last one expected, which drops the listener.
    fn paired(&self, _peer: &Self::Address) -> bool {
        false
    }
}

/// Plain TCP upgrades nothing, and a peer is its socket address.
struct Plain;

impl Upgrade for Plain {
    type Address = SocketAddr;
    type Connection = TcpStream;

    fn dial(
        &self,
        connection: TcpStream,
        _peer: &SocketAddr,
    ) -> impl Future<Output = Result<TcpStream, Error>> + Send {
        std::future::ready(Ok(connection))
    }

    fn accept(
        &self,
        connection: TcpStream,
        from: SocketAddr,
    ) -> impl Future<Output = Option<(SocketAddr, TcpStream)>> + Send {
        std::future::ready(Some((from, connection)))
    }

    fn split(connection: TcpStream) -> Stream {
        let (reader, writer) = connection.into_split();
        Stream {
            reader: Box::new(reader),
            writer: Box::new(writer),
        }
    }
}

/// A complete link: its incarnation, its decode connection's peer, its connections, decode first.
pub(crate) type Pair<A> = (Incarnation, A, Stream, Stream);

/// A connection `C` whose hello was read, with its sender `P` as the upgrade proved it, its hello and its arrival.
struct Arrived<P, C> {
    peer: P,
    hello: Hello,
    connection: C,
    at: Instant,
}

/// A connection `C` whose hello came and whose partner has not waits until its deadline, the hello
/// timeout after it arrived. It is then dropped, which closes it.
struct Half<P, C> {
    priority: Priority,
    incarnation: Incarnation,
    peer: P,
    connection: C,
    deadline: Instant,
}

/// An endpoint of the TCP adapter.
pub struct TcpEndpoint {
    address: SocketAddr,
    config: TransportConfig,
    links: tokio::sync::Mutex<mpsc::Receiver<Pair<SocketAddr>>>,
    state: watch::Receiver<EndpointState>,
    _acceptor: JoinSet<()>,
}

impl TcpEndpoint {
    /// Listen on `address`; port 0 takes a free port, which `local_address` then names.
    ///
    /// # Errors
    ///
    /// [`Error::Setting`] for a setting outside its range, before anything binds; [`Error::Connect`] when the address
    /// cannot be bound.
    pub async fn bind(address: SocketAddr, config: TransportConfig) -> Result<Self, Error> {
        config.validate()?;
        let listener = TcpListener::bind(address)
            .await
            .map_err(|error| Error::Connect(format!("binding {address}: {error}")))?;
        let address = listener
            .local_addr()
            .map_err(|error| Error::Connect(format!("reading the bound address: {error}")))?;
        let (sender, links) = mpsc::channel(usize_from(config.accept_backlog.value));
        let (state, events) = watch::channel(EndpointState::Accepting);
        let mut acceptor = JoinSet::new();
        acceptor.spawn(accept_connections(listener, Plain, config, sender, state));
        Ok(Self {
            address,
            config,
            links: tokio::sync::Mutex::new(links),
            state: events,
            _acceptor: acceptor,
        })
    }

    /// The endpoint's state, which changes at most once, from accepting to closed with the listener's failure.
    #[must_use]
    pub fn events(&self) -> watch::Receiver<EndpointState> {
        self.state.clone()
    }
}

impl TransportPort for TcpEndpoint {
    type Address = SocketAddr;

    fn local_address(&self) -> SocketAddr {
        self.address
    }

    async fn open(&self, peer: &SocketAddr) -> Result<Outbound, Error> {
        let incarnation = Incarnation::next();
        let decode = dial(&Plain, peer, Priority::Decode, &self.config).await?;
        let prefill = dial(&Plain, peer, Priority::Prefill, &self.config).await?;
        Outbound::establish(self.config, incarnation, decode, prefill, None, None).await
    }

    async fn accept(&self) -> Result<Inbound, Error> {
        let next = self.links.lock().await.recv().await;
        let Some((incarnation, peer, decode, prefill)) = next else {
            return Err(match &*self.state.borrow() {
                EndpointState::ListenerFailed(detail) => Error::Listener(detail.clone()),
                EndpointState::Accepting => {
                    Error::Connect("the TCP endpoint stopped accepting".to_owned())
                }
            });
        };
        Ok(Inbound::establish(
            self.config,
            peer.to_string(),
            incarnation,
            (decode, prefill),
            None,
        ))
    }
}

/// Connect one priority's connection to `peer`, set its options and upgrade it, the three within the hello timeout,
/// so a peer that never answers the handshake is refused then rather than after the kernel's handshake retries.
pub(crate) async fn dial<U: Upgrade>(
    upgrade: &U,
    peer: &U::Address,
    priority: Priority,
    config: &TransportConfig,
) -> Result<Stream, Error> {
    let address = peer.socket();
    let refused = |detail: String| {
        Error::Connect(format!(
            "connecting the {priority:?} connection to {address}: {detail}"
        ))
    };
    let upgraded = async {
        let connection = upgrade
            .connect(address)
            .await
            .map_err(|error| refused(error.to_string()))?;
        configure(&connection, priority, config)?;
        upgrade.dial(connection, peer).await
    };
    let connection = timeout(config.hello_timeout.value, upgraded)
        .await
        .map_err(|_elapsed| refused("no answer within the hello timeout".to_owned()))??;
    Ok(U::split(connection))
}

/// `TCP_NODELAY` and the silence bound on every connection; on Linux, `TCP_NOTSENT_LOWAT` at the queued-prefill bound
/// on the prefill one.
fn configure(
    connection: &TcpStream,
    priority: Priority,
    config: &TransportConfig,
) -> Result<(), Error> {
    connection
        .set_nodelay(true)
        .map_err(|error| Error::Connect(format!("setting TCP_NODELAY: {error}")))?;
    detect_silence(connection)?;
    if priority == Priority::Prefill {
        bound_unsent(connection, config)?;
    }
    Ok(())
}

/// Close a connection whose peer falls silent about as fast as QUIC closes one: keep-alive probes after one QUIC
/// keep-alive interval of quiet, one interval apart, as many as fit in the QUIC idle timeout, and on Linux a user
/// timeout of that idle timeout, for data the peer leaves unacknowledged or a receive window it holds at zero. Without
/// them a dead peer holds a link about 15 minutes with data outstanding, Linux's retransmission limit, and forever idle.
fn detect_silence(connection: &TcpStream) -> Result<(), Error> {
    // why: the kernel takes the keep-alive in whole seconds and refuses zero, so the QUIC keep-alive copied here must
    // be at least 1 s; a shorter one stops the build instead of every connection
    const _: () = assert!(
        QUIC_PRODUCTION.keep_alive.value.as_secs() >= 1,
        "the TCP keep-alive needs a QUIC keep-alive of at least 1 s"
    );
    let socket = socket2::SockRef::from(connection);
    let quiet = QUIC_PRODUCTION.keep_alive.value;
    let probes = socket2::TcpKeepalive::new()
        .with_time(quiet)
        .with_interval(quiet)
        .with_retries(PROBES_PER_IDLE_TIMEOUT);
    socket
        .set_tcp_keepalive(&probes)
        .map_err(|error| Error::Connect(format!("setting the TCP keep-alive: {error}")))?;
    bound_silence(&socket)
}

#[cfg(any(target_os = "linux", target_os = "android"))]
fn bound_silence(socket: &socket2::SockRef<'_>) -> Result<(), Error> {
    socket
        .set_tcp_user_timeout(Some(QUIC_PRODUCTION.idle_timeout.value))
        .map_err(|error| Error::Connect(format!("setting TCP_USER_TIMEOUT: {error}")))
}

#[cfg(not(any(target_os = "linux", target_os = "android")))]
#[expect(clippy::unnecessary_wraps, reason = "its Linux form can fail")]
const fn bound_silence(_socket: &socket2::SockRef<'_>) -> Result<(), Error> {
    // why: socket2 exposes TCP_USER_TIMEOUT on Linux and Android only; elsewhere the keep-alive probes close a silent
    // idle connection, and one with data outstanding waits for the kernel's retransmission limit
    Ok(())
}

#[cfg(any(target_os = "linux", target_os = "android"))]
fn bound_unsent(connection: &TcpStream, config: &TransportConfig) -> Result<(), Error> {
    socket2::SockRef::from(connection)
        .set_tcp_notsent_lowat(config.prefill_queue_limit_bytes.value)
        .map_err(|error| Error::Connect(format!("setting TCP_NOTSENT_LOWAT: {error}")))
}

#[cfg(not(any(target_os = "linux", target_os = "android")))]
#[expect(clippy::unnecessary_wraps, reason = "its Linux form can fail")]
const fn bound_unsent(_connection: &TcpStream, _config: &TransportConfig) -> Result<(), Error> {
    // why: socket2 exposes TCP_NOTSENT_LOWAT on Linux and Android only, so elsewhere the kernel's unsent prefill
    // bytes are bounded by its send buffer alone
    Ok(())
}

/// The acceptor upgrades each connection and reads its hello, pairs a link's two connections, and hands complete
/// pairs to `accept`.
pub(crate) async fn accept_connections<U: Upgrade>(
    listener: TcpListener,
    upgrade: U,
    config: TransportConfig,
    links: mpsc::Sender<Pair<U::Address>>,
    state: watch::Sender<EndpointState>,
) {
    let upgrade = Arc::new(upgrade);
    let backlog = usize_from(config.accept_backlog.value);
    let mut hellos: JoinSet<Option<Arrived<U::Address, U::Connection>>> = JoinSet::new();
    let mut half_open: HalfOpen<U::Address, U::Connection> = HashMap::new();
    loop {
        let next_deadline = half_open.values().map(|half| half.deadline).min();
        tokio::select! {
            accepted = listener.accept() => {
                let (connection, peer) = match accepted {
                    Ok(accepted) => accepted,
                    Err(error) if one_connections(&error) => continue,
                    Err(error) => {
                        // boundary: the listener failed as a whole; the endpoint closes with the reason, and
                        // returning drops the listener and every connection still waiting
                        state.send_replace(EndpointState::ListenerFailed(error.to_string()));
                        return;
                    }
                };
                if !upgrade.admits(peer)
                    || hellos.len() >= backlog
                    || connection.set_nodelay(true).is_err()
                    || detect_silence(&connection).is_err()
                {
                    continue;
                }
                hellos.spawn(read_hello(Arc::clone(&upgrade), connection, peer, config, Instant::now()));
            }
            Some(read) = hellos.join_next() => {
                let Ok(Some(arrived)) = read else { continue };
                let paired = pair(&mut half_open, arrived, backlog, config.hello_timeout.value, Instant::now());
                let Some((incarnation, peer, decode, prefill)) = paired else { continue };
                match links.try_reserve() {
                    Ok(place) => {
                        // why: noted before `accept` sees it, and the last link is queued once the listener and the
                        // connections still waiting are gone, so `accept` waits on its queue alone
                        let last = upgrade.paired(&peer);
                        let link = (incarnation, peer, U::split(decode), U::split(prefill));
                        if last {
                            drop((listener, hellos, half_open));
                            place.send(link);
                            return;
                        }
                        place.send(link);
                    }
                    // why: the full queue holds the backlog's links; the pair is refused, as past a kernel's listen
                    // backlog, closing its connections, so the acceptor never waits on `accept` and keeps running
                    Err(TrySendError::Full(())) => {}
                    Err(TrySendError::Closed(())) => return,
                }
            }
            () = until(next_deadline) => {
                let now = Instant::now();
                half_open.retain(|_, half| half.deadline > now);
            }
        }
    }
}

/// Whether an accept error is one incoming connection's, which the acceptor drops and keeps listening, not the whole
/// listener's: the kinds hyper's accept loop takes as one connection's (refused, aborted, reset), an interrupted call,
/// and the errors of a pending connection that Linux's `accept(2)` reports (network down, network or host unreachable).
fn one_connections(error: &std::io::Error) -> bool {
    matches!(
        error.kind(),
        std::io::ErrorKind::ConnectionRefused
            | std::io::ErrorKind::ConnectionAborted
            | std::io::ErrorKind::ConnectionReset
            | std::io::ErrorKind::Interrupted
            | std::io::ErrorKind::NetworkDown
            | std::io::ErrorKind::NetworkUnreachable
            | std::io::ErrorKind::HostUnreachable
    )
}

/// The half-pairs waiting for partners, keyed by their peer's pairing and their link id.
type HalfOpen<P, C> = HashMap<(<P as PeerAddress>::Pairing, LinkId), Half<P, C>>;

/// Pair a connection with the half-pair that names its link, from the same peer (on plain TCP the same IP), incarnation
/// and the other priority, before either half's deadline, a hello timeout after it arrived, so a pair's bound runs from
/// its first arrival; otherwise it becomes a half-pair and waits for its own deadline. A half-pair it can't complete (a
/// second hello of one priority, or a pair past a deadline) is dropped, closing it, and so are a connection that came a
/// hello timeout ago and, with the backlog full, the oldest half-pair. A pair is the link's incarnation, its decode
/// connection's peer, and its decode and prefill connections; `now` is the time of the pairing.
fn pair<P: PeerAddress, C>(
    half_open: &mut HalfOpen<P, C>,
    arrived: Arrived<P, C>,
    backlog: usize,
    hello_timeout: Duration,
    now: Instant,
) -> Option<(Incarnation, P, C, C)> {
    let Arrived {
        peer,
        hello,
        connection,
        at,
    } = arrived;
    // invariant: the hello timeout is at most 3 s, so the deadline never overflows and the fallback is never taken
    let deadline = at.checked_add(hello_timeout).unwrap_or(at);
    let key = (peer.pairing(), hello.link);
    if let Some(other) = half_open.remove(&key)
        && other.priority != hello.priority
        && other.incarnation == hello.incarnation
        && other.deadline.min(deadline) > now
    {
        let (decode_peer, decode, prefill) = if hello.priority == Priority::Decode {
            (peer, connection, other.connection)
        } else {
            (other.peer, other.connection, connection)
        };
        return Some((hello.incarnation, decode_peer, decode, prefill));
    }
    if deadline <= now {
        return None;
    }
    if half_open.len() >= backlog
        && let Some(oldest) = half_open
            .iter()
            .min_by_key(|(_, half)| half.deadline)
            .map(|(key, _)| *key)
    {
        half_open.remove(&oldest);
    }
    half_open.insert(
        key,
        Half {
            priority: hello.priority,
            incarnation: hello.incarnation,
            peer,
            connection,
            deadline,
        },
    );
    None
}

/// Resolve at `deadline`, or never when there is none.
async fn until(deadline: Option<Instant>) {
    match deadline {
        Some(deadline) => tokio::time::sleep_until(deadline).await,
        None => std::future::pending().await,
    }
}

/// Upgrade an accepted connection and read its hello, both within the hello timeout, or nothing.
async fn read_hello<U: Upgrade>(
    upgrade: Arc<U>,
    connection: TcpStream,
    from: SocketAddr,
    config: TransportConfig,
    at: Instant,
) -> Option<Arrived<U::Address, U::Connection>> {
    let arrival = async {
        let (peer, mut connection) = upgrade.accept(connection, from).await?;
        let hello = Hello::read(&mut connection).await.ok()?;
        Some(Arrived {
            peer,
            hello,
            connection,
            at,
        })
    };
    timeout(config.hello_timeout.value, arrival).await.ok()?
}

#[cfg(test)]
#[expect(
    non_snake_case,
    reason = "the assertion id leads each test name, joined to the rest by a double underscore"
)]
mod tests {
    use std::collections::HashMap;
    use std::io::{Error, ErrorKind};
    use std::net::SocketAddr;
    use std::time::Duration;

    use tokio::time::Instant;

    use super::{Arrived, one_connections, pair};
    use crate::port::{Incarnation, LinkId, Priority};
    use crate::wire::Hello;

    #[test]
    fn tcp_5__an_accept_error_closes_the_endpoint_only_when_it_is_the_whole_listeners() {
        let connections = [
            ErrorKind::ConnectionRefused,
            ErrorKind::ConnectionAborted,
            ErrorKind::ConnectionReset,
            ErrorKind::Interrupted,
            ErrorKind::NetworkDown,
            ErrorKind::NetworkUnreachable,
            ErrorKind::HostUnreachable,
        ];
        for kind in connections {
            assert!(
                one_connections(&Error::from(kind)),
                "{kind:?} closed the endpoint"
            );
        }
        // units: errno 24 is EMFILE and 23 is ENFILE, on Linux and macOS alike
        for errno in [24, 23] {
            let error = Error::from_raw_os_error(errno);
            assert!(
                !one_connections(&error),
                "{error} was taken for one connection's"
            );
        }
    }

    /// Consider hellos that complete out of order. A arrives at 0 ms and B, its partner, at 100 ms.
    /// B's hello is joined at once and A's only at 350 ms, past A's deadline of 300 ms and before
    /// B's of 400 ms, as when the acceptor joins late. The pair's bound runs from its first
    /// arrival, so A is not paired, and both halves close. A pairing that checked only the stored
    /// half's deadline paired them.
    #[test]
    fn tcp_7__a_half_joined_after_its_own_deadline_is_not_paired() {
        let base = Instant::now();
        let at = |milliseconds| {
            base.checked_add(Duration::from_millis(milliseconds))
                .unwrap()
        };
        let hello = |priority| Hello {
            priority,
            incarnation: Incarnation(1),
            link: LinkId(5),
        };
        let peer: SocketAddr = "192.0.2.1:4000".parse().unwrap();
        let timeout = Duration::from_millis(300);
        let mut half_open = HashMap::new();
        let younger = Arrived {
            peer,
            hello: hello(Priority::Prefill),
            connection: "b",
            at: at(100),
        };
        assert!(pair(&mut half_open, younger, 64, timeout, at(100)).is_none());
        let older = Arrived {
            peer,
            hello: hello(Priority::Decode),
            connection: "a",
            at: at(0),
        };
        let paired = pair(&mut half_open, older, 64, timeout, at(350));
        assert_eq!(paired, None, "a half past its own deadline was paired");
        assert!(
            half_open.is_empty(),
            "a half of the expired pair stayed open"
        );
    }
}
