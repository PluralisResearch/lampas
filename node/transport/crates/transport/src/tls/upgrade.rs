//! The TLS adapter's step on the TCP adapter's connections: the dialler's source address, the acceptor's address
//! check, the handshake on either side, the socket settings TLS changes, the read half's end without `close_notify`,
//! and the write half's end, which waits at most the close timeout for its socket to take `close_notify`.
//!
//! The gate holds what the acceptor checks against: the expected peers' keys by IP, which keys have paired a link,
//! and the refusals by reason and source. The address check runs before a connection takes one of the acceptor's
//! handshake places, so a stranger's connection costs an accept and a close. A handshake refused by the verifier
//! counts as `unexpected_peer`, any other failure as `handshake_failed`, and either closes after this side's alert
//! with the dialler's bytes read, so the dialler reads the alert rather than a reset.

use std::collections::{HashMap, HashSet};
use std::future::Future;
use std::io;
use std::net::{IpAddr, SocketAddr};
use std::pin::Pin;
use std::sync::{Arc, Mutex, PoisonError};
use std::task::{Context, Poll, ready};
use std::time::Duration;

use rustls::pki_types::ServerName;
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt, ReadBuf, WriteHalf};
use tokio::net::{TcpSocket, TcpStream};
use tokio::time::Sleep;
use tokio_rustls::{TlsAcceptor, TlsConnector, TlsStream};

use super::TlsAddress;
use super::identity::{Identity, PublicKey, Refused, spki_key};
use crate::config::TlsSettings;
use crate::error::{Error, Refusal, RefusalReason, Truncated};
use crate::link::Stream;
use crate::tcp::Upgrade;

/// The TLS step of one endpoint's connections; clones share the identity and the gate.
#[derive(Clone)]
pub(crate) struct Tls {
    pub(crate) identity: Arc<Identity>,
    pub(crate) settings: TlsSettings,
    /// The endpoint's bound IP, which every dial leaves from, so the acceptor's address check sees the traced address.
    pub(crate) source: IpAddr,
    pub(crate) gate: Arc<Gate>,
    /// How long a connection's end waits for its socket to take `close_notify`: the close timeout.
    pub(crate) ending_bound: Duration,
}

impl Tls {
    /// `stream` with this endpoint's bound on its end.
    fn upgraded(&self, stream: TlsStream<TcpStream>) -> Upgraded {
        Upgraded {
            stream,
            ending_bound: self.ending_bound,
        }
    }
}

impl Upgrade for Tls {
    type Address = TlsAddress;
    type Connection = Upgraded;

    fn connect(&self, to: SocketAddr) -> impl Future<Output = io::Result<TcpStream>> + Send {
        let source = SocketAddr::new(self.source, 0);
        async move {
            let socket = if to.is_ipv4() {
                TcpSocket::new_v4()?
            } else {
                TcpSocket::new_v6()?
            };
            socket.bind(source)?;
            socket.connect(to).await
        }
    }

    async fn dial(&self, connection: TcpStream, peer: &TlsAddress) -> Result<Upgraded, Error> {
        tune(&connection, &self.settings)?;
        let refused = Refused::default();
        let config = self.identity.client(peer.key, &refused, &self.settings)?;
        let limit = self.settings.buffer_limit.value;
        let handshake = TlsConnector::from(Arc::new(config)).connect_with(
            ServerName::IpAddress(peer.address.ip().into()),
            connection,
            |session| session.set_buffer_limit(Some(limit)),
        );
        let stream = match handshake.await {
            Ok(stream) => stream,
            Err(error) => {
                return Err(match refused.take() {
                    Some(presented) => Error::WrongKey {
                        address: peer.address,
                        presented: presented.key(),
                        expected: peer.key,
                    },
                    None => Error::Connect(format!("the TLS handshake with {peer}: {error}")),
                });
            }
        };
        if stream.get_ref().1.alpn_protocol() != Some(self.settings.alpn.value) {
            return Err(Error::Connect(format!(
                "the TLS handshake with {peer} agreed on no link protocol"
            )));
        }
        Ok(self.upgraded(TlsStream::Client(stream)))
    }

    async fn accept(
        &self,
        connection: TcpStream,
        from: SocketAddr,
    ) -> Option<(TlsAddress, Upgraded)> {
        tune(&connection, &self.settings).ok()?;
        let refused = Refused::default();
        let acceptable = self.gate.keys_at(from.ip());
        let config = self
            .identity
            .server(&acceptable, &refused, &self.settings)
            .ok()?;
        let limit = self.settings.buffer_limit.value;
        let handshake = TlsAcceptor::from(Arc::new(config))
            .accept_with(connection, |session| session.set_buffer_limit(Some(limit)))
            .into_fallible();
        let stream = match handshake.await {
            Ok(stream) => stream,
            Err((_error, connection)) => {
                let reason = refused
                    .take()
                    .map_or(RefusalReason::HandshakeFailed, |_presented| {
                        RefusalReason::UnexpectedPeer
                    });
                self.gate.refuse(reason, from.ip());
                linger(connection).await;
                return None;
            }
        };
        let session = stream.get_ref().1;
        let key = session
            .peer_certificates()
            .and_then(<[_]>::first)
            .and_then(|presented| spki_key(presented.as_ref()));
        match key {
            Some(key) if session.alpn_protocol() == Some(self.settings.alpn.value) => Some((
                TlsAddress { key, address: from },
                self.upgraded(TlsStream::Server(stream)),
            )),
            Some(_) | None => {
                self.gate.refuse(RefusalReason::HandshakeFailed, from.ip());
                None
            }
        }
    }

    fn split(connection: Upgraded) -> Stream {
        let (reader, writer) = tokio::io::split(connection.stream);
        Stream {
            reader: Box::new(Truncation(reader)),
            writer: Box::new(Ending {
                writer,
                bound: connection.ending_bound,
                deadline: None,
            }),
        }
    }

    fn admits(&self, from: SocketAddr) -> bool {
        self.gate.admits(from.ip())
    }

    fn paired(&self, peer: &TlsAddress) -> bool {
        self.gate.paired(peer.key)
    }
}

/// Close a connection whose handshake failed without a reset: end this side's writes after the alert rustls wrote,
/// then read until the dialler closes, within the hello timeout that bounds the whole upgrade. Closing with the
/// dialler's bytes unread would send a reset, which can reach the dialler before the alert it learns its refusal from.
async fn linger(mut connection: TcpStream) {
    // why: a failed shutdown or read means the dialler has gone, which is what the wait is for
    connection.shutdown().await.unwrap_or_else(drop);
    let mut discarded = [0_u8; 1024];
    while matches!(connection.read(&mut discarded).await, Ok(count) if count > 0) {}
}

/// The user timeout and the congestion controller of a TLS connection, set before its handshake: the user timeout
/// replaces the TCP adapter's, and every hop runs CUBIC, read back, whatever the host's default.
#[cfg(target_os = "linux")]
fn tune(connection: &TcpStream, settings: &TlsSettings) -> Result<(), Error> {
    let socket = socket2::SockRef::from(connection);
    socket
        .set_tcp_user_timeout(Some(settings.user_timeout.value))
        .map_err(|error| Error::Connect(format!("setting TCP_USER_TIMEOUT: {error}")))?;
    pin_cubic(&socket)
}

/// Run CUBIC on `socket` and read it back. An unprivileged socket may set only the host's default controller or one
/// `net.ipv4.tcp_allowed_congestion_control` lists, so a host that lists neither is refused by name.
#[cfg(target_os = "linux")]
pub(crate) fn pin_cubic(socket: &socket2::SockRef<'_>) -> Result<(), Error> {
    const CUBIC: &[u8] = b"cubic";
    socket.set_tcp_congestion(CUBIC).map_err(|error| {
        Error::Connect(format!(
            "this host doesn't let a connection run CUBIC ({error}); add cubic to \
             net.ipv4.tcp_allowed_congestion_control"
        ))
    })?;
    let running = socket
        .tcp_congestion()
        .map_err(|error| Error::Connect(format!("reading TCP_CONGESTION: {error}")))?;
    // why: the kernel pads the name it returns with zero bytes to the buffer it was given
    let name: Vec<u8> = running.into_iter().take_while(|byte| *byte != 0).collect();
    if name != CUBIC {
        return Err(Error::Connect(format!(
            "the connection runs {}, not CUBIC",
            String::from_utf8_lossy(&name)
        )));
    }
    Ok(())
}

#[cfg(not(target_os = "linux"))]
#[expect(clippy::unnecessary_wraps, reason = "its Linux form can fail")]
const fn tune(_connection: &TcpStream, _settings: &TlsSettings) -> Result<(), Error> {
    // why: socket2 sets TCP_USER_TIMEOUT and TCP_CONGESTION on Linux; elsewhere, a developer's machine, the TCP
    // adapter's keep-alive and the host's controller stay
    Ok(())
}

/// A TLS stream's read half, which names an end without `close_notify` [`Truncated`] rather than rustls's unexpected
/// end, so the link machine reads it as a lost link and never as the peer's clean close at a frame boundary.
struct Truncation<R>(R);

impl<R: AsyncRead + Unpin> AsyncRead for Truncation<R> {
    fn poll_read(
        self: Pin<&mut Self>,
        context: &mut Context<'_>,
        buffer: &mut ReadBuf<'_>,
    ) -> Poll<io::Result<()>> {
        Pin::new(&mut self.get_mut().0)
            .poll_read(context, buffer)
            .map_err(|error| {
                if error.kind() == io::ErrorKind::UnexpectedEof {
                    io::Error::new(io::ErrorKind::ConnectionAborted, Truncated)
                } else {
                    error
                }
            })
    }
}

/// A connection past its handshake, which the hello crosses before it splits, with the bound on its end.
pub(crate) struct Upgraded {
    stream: TlsStream<TcpStream>,
    ending_bound: Duration,
}

impl AsyncRead for Upgraded {
    fn poll_read(
        self: Pin<&mut Self>,
        context: &mut Context<'_>,
        buffer: &mut ReadBuf<'_>,
    ) -> Poll<io::Result<()>> {
        Pin::new(&mut self.get_mut().stream).poll_read(context, buffer)
    }
}

/// A TLS stream's write half whose end gives up once its bound has passed. Ending a TLS stream writes `close_notify`
/// behind every record rustls still holds, and a socket whose receiver stopped reading never takes them, so an
/// unbounded end held its link's close until the user timeout, or for good where none is set. Past the bound the end
/// fails as timed out, and a receiver that reads on later finds no `close_notify` and reads its link as lost.
struct Ending {
    writer: WriteHalf<TlsStream<TcpStream>>,
    bound: Duration,
    /// When the end gives up, set the first time it waits.
    deadline: Option<Pin<Box<Sleep>>>,
}

impl AsyncWrite for Ending {
    fn poll_write(
        self: Pin<&mut Self>,
        context: &mut Context<'_>,
        bytes: &[u8],
    ) -> Poll<io::Result<usize>> {
        Pin::new(&mut self.get_mut().writer).poll_write(context, bytes)
    }

    fn poll_flush(self: Pin<&mut Self>, context: &mut Context<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.get_mut().writer).poll_flush(context)
    }

    fn poll_shutdown(self: Pin<&mut Self>, context: &mut Context<'_>) -> Poll<io::Result<()>> {
        let this = self.get_mut();
        if let Poll::Ready(ended) = Pin::new(&mut this.writer).poll_shutdown(context) {
            return Poll::Ready(ended);
        }
        let bound = this.bound;
        let deadline = this
            .deadline
            .get_or_insert_with(|| Box::pin(tokio::time::sleep(bound)));
        ready!(deadline.as_mut().poll(context));
        Poll::Ready(Err(io::Error::new(
            io::ErrorKind::TimedOut,
            "the socket took no close_notify within the close timeout",
        )))
    }
}

/// What the acceptor checks a connection against, shared by the endpoint, which adds expected peers and reads the
/// refusals, and the acceptor task.
pub(crate) struct Gate {
    state: Mutex<GateState>,
    /// The sources the refusal record names one by one, the accept backlog.
    sources: usize,
}

#[derive(Default)]
struct GateState {
    /// The expected peers' keys, each with the IP its manifest entry names.
    expected: HashMap<PublicKey, IpAddr>,
    /// The expected keys whose link has been handed to `accept`.
    paired: HashSet<PublicKey>,
    /// Whether every expected key has paired, which ends the acceptor and drops the listener.
    closed: bool,
    refusals: Vec<Refusal>,
}

impl Gate {
    pub(crate) fn new(sources: usize) -> Self {
        Self {
            state: Mutex::new(GateState::default()),
            sources,
        }
    }

    fn state(&self) -> std::sync::MutexGuard<'_, GateState> {
        // why: every lock covers a few map and vector operations that don't panic, so a poisoned lock holds a whole
        // state
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Expect `peer`'s link; a second entry for one key replaces its IP.
    ///
    /// # Errors
    ///
    /// [`Error::Connect`] once every expected link has paired, since the listener is gone.
    pub(crate) fn expect(&self, peer: &TlsAddress) -> Result<(), Error> {
        let mut state = self.state();
        if state.closed {
            return Err(Error::Connect(
                "the TLS endpoint's listener closed once every expected link paired".to_owned(),
            ));
        }
        state
            .expected
            .insert(peer.key, peer.address.ip().to_canonical());
        Ok(())
    }

    /// Whether an expected peer's entry names `from`; a connection from any other IP is counted and dropped.
    fn admits(&self, from: IpAddr) -> bool {
        let from = from.to_canonical();
        let mut state = self.state();
        let admitted = state.expected.values().any(|ip| *ip == from);
        if !admitted {
            self.count(&mut state, RefusalReason::AddressRefused, from);
        }
        admitted
    }

    /// The keys the expected peers at `from` hold.
    fn keys_at(&self, from: IpAddr) -> Vec<PublicKey> {
        let from = from.to_canonical();
        let state = self.state();
        state
            .expected
            .iter()
            .filter(|(_, ip)| **ip == from)
            .map(|(key, _)| *key)
            .collect()
    }

    /// Note `key`'s link handed to `accept`; true once every expected key's has been.
    fn paired(&self, key: PublicKey) -> bool {
        let mut state = self.state();
        state.paired.insert(key);
        let GateState {
            expected, paired, ..
        } = &*state;
        let closed = expected.keys().all(|expected| paired.contains(expected));
        state.closed = closed;
        closed
    }

    fn refuse(&self, reason: RefusalReason, from: IpAddr) {
        self.count(&mut self.state(), reason, from.to_canonical());
    }

    /// Count one refusal in its reason's entry for its source when the record already names that source or names
    /// fewer sources than its bound, and otherwise in its reason's pooled entry, so the record holds at most three
    /// entries a source and one pooled entry a reason.
    fn count(&self, state: &mut GateState, reason: RefusalReason, from: IpAddr) {
        let named: HashSet<IpAddr> = state
            .refusals
            .iter()
            .filter_map(|refusal| refusal.source)
            .collect();
        let source = (named.contains(&from) || named.len() < self.sources).then_some(from);
        match state
            .refusals
            .iter_mut()
            .find(|refusal| refusal.reason == reason && refusal.source == source)
        {
            Some(refusal) => refusal.count = refusal.count.saturating_add(1),
            None => state.refusals.push(Refusal {
                reason,
                source,
                count: 1,
            }),
        }
    }

    /// Every refusal so far, cumulative.
    pub(crate) fn refusals(&self) -> Vec<Refusal> {
        self.state().refusals.clone()
    }
}

#[cfg(test)]
#[expect(
    non_snake_case,
    reason = "the assertion id leads each test name, joined to the rest by a double underscore"
)]
mod tests {
    use std::net::{IpAddr, Ipv4Addr};

    use super::Gate;
    use crate::error::{Refusal, RefusalReason};

    /// The refusal record names at most its bound of sources, counts each source's repeats in its own entry, and
    /// pools every later source in its reason's entry with no source; the address check counts a stranger and admits
    /// the expected IP. A record that grew with every source would let a scan of the port grow a stage's memory.
    #[test]
    fn tls_18__the_refusal_record_names_at_most_its_bound_of_sources_and_pools_the_rest() {
        let gate = Gate::new(2);
        let ip = |last| IpAddr::V4(Ipv4Addr::new(192, 0, 2, last));
        let expected = super::super::TlsAddress {
            key: [7; 32],
            address: "198.51.100.4:40003".parse().unwrap(),
        };
        gate.expect(&expected).unwrap();

        let admitted = gate.admits(expected.address.ip());
        for last in [1, 2, 1, 3, 4] {
            assert!(
                !gate.admits(ip(last)),
                "a stranger at 192.0.2.{last} was admitted"
            );
        }
        gate.refuse(RefusalReason::HandshakeFailed, ip(1));
        gate.refuse(RefusalReason::HandshakeFailed, ip(5));

        assert!(admitted);
        let refusal = |reason, source: Option<IpAddr>, count| Refusal {
            reason,
            source,
            count,
        };
        assert_eq!(
            gate.refusals(),
            [
                refusal(RefusalReason::AddressRefused, Some(ip(1)), 2),
                refusal(RefusalReason::AddressRefused, Some(ip(2)), 1),
                refusal(RefusalReason::AddressRefused, None, 2),
                refusal(RefusalReason::HandshakeFailed, Some(ip(1)), 1),
                refusal(RefusalReason::HandshakeFailed, None, 1),
            ]
        );
    }
}
