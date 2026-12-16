//! Two noq-proto endpoints on an in-memory path, driven in virtual time, so a test runs a congestion controller inside
//! noq's own connection: its packets, acknowledgement frames, loss detection and ECN counts reach the controller in
//! the order noq makes those calls. The path delays every datagram by one fixed one-way time in each direction and
//! can drop a run of the dialler's datagrams or mark congestion (ECN CE) on them; it never queues or reorders one,
//! and a host sends at no cost, so a flight the pacer doesn't space arrives at one instant.

#![expect(
    clippy::arithmetic_side_effects,
    reason = "virtual time and byte counts of a test link, where an overflow is the test's failure"
)]

use std::collections::BTreeMap;
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::num::NonZeroUsize;
use std::sync::Arc;
use std::time::{Duration, Instant};

use bytes::BytesMut;
use noq_proto::congestion::{Controller, ControllerFactory};
use noq_proto::crypto::rustls::{QuicClientConfig, QuicServerConfig};
use noq_proto::{
    ClientConfig, Connection, ConnectionHandle, DatagramEvent, Dir, EcnCodepoint, Endpoint,
    EndpointConfig, Event, FourTuple, IdleTimeout, PathId, ServerConfig, StreamEvent, StreamId,
    TransportConfig, VarInt,
};
use rustls::client::danger::{HandshakeSignatureValid, ServerCertVerified, ServerCertVerifier};
use rustls::crypto::{WebPkiSupportedAlgorithms, verify_tls13_signature_with_raw_key};
use rustls::pki_types::{
    CertificateDer, PrivateKeyDer, PrivatePkcs8KeyDer, ServerName, SubjectPublicKeyInfoDer,
    UnixTime,
};
use rustls::server::AlwaysResolvesServerRawPublicKeys;
use rustls::sign::CertifiedKey;
use rustls::{CertificateError, DigitallySignedStruct, PeerIncompatible, SignatureScheme};

/// The DER header of an Ed25519 private key in PKCS #8 (RFC 8410 section 7), before the key's 32-byte seed.
const ED25519_PKCS8: [u8; 16] = [
    0x30, 0x2e, 0x02, 0x01, 0x00, 0x30, 0x05, 0x06, 0x03, 0x2b, 0x65, 0x70, 0x04, 0x22, 0x04, 0x20,
];

/// The acceptor's key seed, fixed, so the test link's identity needs no randomness.
const SEED: [u8; 32] = [7; 32];

/// units: bytes; the transport's stream window, connection window and send window (`QUIC_PRODUCTION`), so flow
/// control never holds a frame back
const STREAM_WINDOW: u32 = 8 << 20;
const CONNECTION_WINDOW: u32 = 16 << 20;

/// units: virtual seconds a link may run without its awaited event before the test fails as stalled
const STALL: Duration = Duration::from_secs(60);

/// The bytes the dialler writes, 64 KiB at a time; the acceptor counts what arrives and never reads it.
static ZEROS: [u8; 1 << 16] = [0; 1 << 16];

/// When a frame's first and last bytes reached the acceptor, after its submission.
#[derive(Debug, Clone, Copy)]
pub(super) struct Arrival {
    pub(super) first: Duration,
    pub(super) last: Duration,
}

impl Arrival {
    /// The frame's receive span, first to last byte at the acceptor.
    pub(super) fn span(self) -> Duration {
        self.last.saturating_sub(self.first)
    }
}

/// One end of the link.
struct End {
    address: SocketAddr,
    endpoint: Endpoint,
    connection: Option<(ConnectionHandle, Connection)>,
}

/// A datagram on the path, toward one end.
struct Datagram {
    to_acceptor: bool,
    from: SocketAddr,
    ecn: Option<EcnCodepoint>,
    bytes: BytesMut,
}

/// The frame in flight, by its place on the stream and when its bytes arrived.
struct Frame {
    start: u64,
    end: u64,
    submitted: Instant,
    first: Option<Instant>,
    last: Option<Instant>,
}

/// A dialler and an acceptor joined by the path, with one bidirectional stream the dialler writes frames on.
pub(super) struct Link {
    now: Instant,
    one_way: Duration,
    dialler: End,
    acceptor: End,
    path: BTreeMap<(Instant, u64), Datagram>,
    sequence: u64,
    connected: bool,
    stream: Option<StreamId>,
    incoming: Option<StreamId>,
    /// units: bytes the dialler submitted, bytes its stream took, and bytes the acceptor read
    submitted: u64,
    written: u64,
    read: u64,
    frame: Option<Frame>,
    /// Whether the path marks congestion on the datagrams the dialler sends while it's set.
    pub(super) marking: bool,
    /// How many of the dialler's next datagrams the path drops, as a queue a burst overflows drops a run.
    pub(super) dropping: u32,
}

impl Link {
    /// A link whose two ends run the congestion controllers `controller` builds, `one_way` apart, once its handshake
    /// is done and its path is idle.
    pub(super) fn open(
        controller: Arc<dyn ControllerFactory + Send + Sync>,
        one_way: Duration,
    ) -> Self {
        let mut transport = TransportConfig::default();
        transport
            .stream_receive_window(VarInt::from_u32(STREAM_WINDOW))
            .receive_window(VarInt::from_u32(CONNECTION_WINDOW))
            .send_window(u64::from(CONNECTION_WINDOW))
            .keep_alive_interval(Some(Duration::from_secs(1)))
            .max_idle_timeout(Some(IdleTimeout::from(VarInt::from_u32(3_000))))
            .enable_segmentation_offload(false)
            .congestion_controller_factory(controller);
        let transport = Arc::new(transport);
        let (mut client, mut server) = crypto();
        client.transport_config(Arc::clone(&transport));
        server.transport_config(transport);
        let end = |host: u8, server: Option<Arc<ServerConfig>>| {
            let mut config = EndpointConfig::default();
            config.rng_seed(Some([host; 32]));
            End {
                address: SocketAddr::new(IpAddr::V4(Ipv4Addr::new(10, 0, 0, host)), 4433),
                endpoint: Endpoint::new(Arc::new(config), server, true),
                connection: None,
            }
        };
        #[expect(
            clippy::disallowed_methods,
            reason = "virtual time starts at any instant; the link reads the clock this once"
        )]
        let now = Instant::now();
        let mut link = Self {
            now,
            one_way,
            dialler: end(1, None),
            acceptor: end(2, Some(Arc::new(server))),
            path: BTreeMap::new(),
            sequence: 0,
            connected: false,
            stream: None,
            incoming: None,
            submitted: 0,
            written: 0,
            read: 0,
            frame: None,
            marking: false,
            dropping: 0,
        };
        let dialled = link
            .dialler
            .endpoint
            .connect(now, client, link.acceptor.address, "acceptor")
            .unwrap();
        link.dialler.connection = Some(dialled);
        link.run_until(now + STALL, |link| {
            link.connected && link.acceptor.connection.is_some()
        });
        link
    }

    /// Submit a frame of `bytes` now and run until its last byte reaches the acceptor.
    pub(super) fn send(&mut self, bytes: u64) -> Arrival {
        let start = self.submitted;
        self.submitted += bytes;
        self.frame = Some(Frame {
            start,
            end: self.submitted,
            submitted: self.now,
            first: None,
            last: None,
        });
        self.run_until(self.now + STALL, |link| {
            link.frame
                .as_ref()
                .is_some_and(|frame| frame.last.is_some())
        });
        let frame = self.frame.take().unwrap();
        Arrival {
            first: frame.first.unwrap() - frame.submitted,
            last: frame.last.unwrap() - frame.submitted,
        }
    }

    /// Run the link for `wait` with nothing more to send. The clock stops at the wait's end as at an event, so nothing
    /// due after it, such as a quiet link's keep-alive, runs inside the wait.
    pub(super) fn idle(&mut self, wait: Duration) {
        let until = self.now + wait;
        self.run_until(until, |link| link.now >= until);
    }

    /// The link's virtual clock.
    pub(super) fn now(&self) -> Instant {
        self.now
    }

    /// The dialler's congestion controller as it stands.
    pub(super) fn controller(&self) -> Box<dyn Controller> {
        let (_, connection) = self.dialler.connection.as_ref().unwrap();
        connection
            .congestion_state(PathId::ZERO)
            .unwrap()
            .clone_box()
    }

    /// Process what is due, then step to the next event, until `done` holds. The clock never passes `deadline`: it
    /// stops there as at an event, and a link still short of `done` there has stalled.
    fn run_until(&mut self, deadline: Instant, done: impl Fn(&Self) -> bool) {
        let wait = deadline - self.now;
        loop {
            self.deliver();
            self.drive_dialler();
            self.drive_acceptor();
            if done(self) {
                return;
            }
            let next = self.next_event().unwrap_or(deadline);
            assert!(self.now < deadline, "the link stalled for {wait:?}");
            self.now = next.max(self.now + Duration::from_nanos(1)).min(deadline);
        }
    }

    /// The next datagram arrival or connection timer.
    fn next_event(&self) -> Option<Instant> {
        let arrival = self.path.keys().next().map(|(at, _)| *at);
        let timers = [&self.dialler, &self.acceptor]
            .into_iter()
            .filter_map(|end| end.connection.as_ref().and_then(|(_, c)| c.poll_timeout()));
        arrival.into_iter().chain(timers).min()
    }

    /// Hand each end every datagram due by now.
    fn deliver(&mut self) {
        while let Some(entry) = self.path.first_entry() {
            if entry.key().0 > self.now {
                return;
            }
            let datagram = entry.remove();
            let to_acceptor = datagram.to_acceptor;
            let end = if to_acceptor {
                &mut self.acceptor
            } else {
                &mut self.dialler
            };
            let mut buf = Vec::new();
            let tuple = FourTuple::new(datagram.from, Some(end.address.ip()));
            let event =
                end.endpoint
                    .handle(self.now, tuple, datagram.ecn, datagram.bytes, &mut buf);
            match event {
                Some(DatagramEvent::ConnectionEvent(_, event)) => {
                    if let Some((_, connection)) = end.connection.as_mut() {
                        connection.handle_event(event);
                    }
                }
                Some(DatagramEvent::NewConnection(incoming)) => {
                    let accepted = end.endpoint.accept(incoming, self.now, &mut buf, None);
                    end.connection = Some(accepted.unwrap());
                }
                Some(DatagramEvent::Response(transmit)) => {
                    let ecn = transmit.ecn;
                    self.put(!to_acceptor, ecn, &buf[..transmit.size]);
                }
                None => {}
            }
        }
    }

    /// The dialler's timers, events, writes and transmits.
    fn drive_dialler(&mut self) {
        let now = self.now;
        let (_, connection) = self.dialler.connection.as_mut().unwrap();
        if connection.poll_timeout().is_some_and(|at| at <= now) {
            connection.handle_timeout(now);
        }
        while let Some(event) = connection.poll() {
            if matches!(event, Event::Connected) {
                self.connected = true;
            }
        }
        if self.written < self.submitted {
            let stream = *self
                .stream
                .get_or_insert_with(|| connection.streams().open(Dir::Bi).unwrap());
            while self.written < self.submitted {
                let want = usize::try_from(self.submitted - self.written)
                    .unwrap()
                    .min(ZEROS.len());
                match connection.send_stream(stream).write(&ZEROS[..want]) {
                    Ok(0) | Err(noq_proto::WriteError::Blocked) => break,
                    Ok(taken) => self.written += u64::try_from(taken).unwrap(),
                    Err(error) => panic!("the dialler's stream refused a write: {error}"),
                }
            }
        }
        let handle = self.dialler.connection.as_ref().unwrap().0;
        Self::endpoint_events(&mut self.dialler, handle);
        self.transmit(false);
    }

    /// The acceptor's timers, events, reads and transmits.
    fn drive_acceptor(&mut self) {
        let now = self.now;
        let Some((handle, connection)) = self.acceptor.connection.as_mut() else {
            return;
        };
        let handle = *handle;
        if connection.poll_timeout().is_some_and(|at| at <= now) {
            connection.handle_timeout(now);
        }
        while let Some(event) = connection.poll() {
            if matches!(event, Event::Stream(StreamEvent::Opened { dir: Dir::Bi })) {
                while let Some(id) = connection.streams().accept(Dir::Bi) {
                    self.incoming.get_or_insert(id);
                }
            }
        }
        if let Some(id) = self.incoming {
            let mut stream = connection.recv_stream(id);
            let mut chunks = stream.read(true).unwrap();
            while let Ok(Some(chunk)) = chunks.next(usize::MAX) {
                self.read += u64::try_from(chunk.bytes.len()).unwrap();
            }
            let _transmit = chunks.finalize();
        }
        if let Some(frame) = self.frame.as_mut() {
            if frame.first.is_none() && self.read > frame.start {
                frame.first = Some(now);
            }
            if frame.last.is_none() && self.read >= frame.end {
                frame.last = Some(now);
            }
        }
        Self::endpoint_events(&mut self.acceptor, handle);
        self.transmit(true);
    }

    /// Pass the connection's events to its endpoint and the endpoint's answers back.
    fn endpoint_events(end: &mut End, handle: ConnectionHandle) {
        let Some((_, connection)) = end.connection.as_mut() else {
            return;
        };
        while let Some(event) = connection.poll_endpoint_events() {
            if let Some(answer) = end.endpoint.handle_event(handle, event) {
                connection.handle_event(answer);
            }
        }
    }

    /// Put every datagram the end's connection has to send now on the path.
    fn transmit(&mut self, acceptor: bool) {
        let now = self.now;
        let end = if acceptor {
            &mut self.acceptor
        } else {
            &mut self.dialler
        };
        let Some((_, connection)) = end.connection.as_mut() else {
            return;
        };
        let mut sent = Vec::new();
        let mut buf = Vec::new();
        while let Some(transmit) = connection.poll_transmit(now, NonZeroUsize::MIN, &mut buf) {
            sent.push((transmit.ecn, buf[..transmit.size].to_vec()));
            buf.clear();
        }
        for (ecn, bytes) in sent {
            if !acceptor && self.dropping > 0 {
                self.dropping -= 1;
                continue;
            }
            let ecn = if !acceptor && self.marking {
                Some(EcnCodepoint::Ce)
            } else {
                ecn
            };
            self.put(!acceptor, ecn, &bytes);
        }
    }

    /// Put one datagram on the path, arriving one one-way time from now.
    fn put(&mut self, to_acceptor: bool, ecn: Option<EcnCodepoint>, bytes: &[u8]) {
        let from = if to_acceptor {
            self.dialler.address
        } else {
            self.acceptor.address
        };
        self.sequence += 1;
        self.path.insert(
            (self.now + self.one_way, self.sequence),
            Datagram {
                to_acceptor,
                from,
                ecn,
                bytes: BytesMut::from(bytes),
            },
        );
    }
}

/// The two ends' crypto: TLS 1.3 with the acceptor's raw Ed25519 key (RFC 7250), which the dialler pins, as a ring's
/// links pin each other's keys.
fn crypto() -> (ClientConfig, ServerConfig) {
    let provider = Arc::new(rustls::crypto::ring::default_provider());
    let der = [ED25519_PKCS8.as_slice(), SEED.as_slice()].concat();
    let key = provider
        .key_provider
        .load_private_key(PrivateKeyDer::Pkcs8(PrivatePkcs8KeyDer::from(der)))
        .unwrap();
    let spki = key.public_key().unwrap().as_ref().to_vec();
    let certified = CertifiedKey::new(vec![CertificateDer::from(spki.clone())], key);
    let server = rustls::ServerConfig::builder_with_provider(Arc::clone(&provider))
        .with_protocol_versions(&[&rustls::version::TLS13])
        .unwrap()
        .with_no_client_auth()
        .with_cert_resolver(Arc::new(AlwaysResolvesServerRawPublicKeys::new(Arc::new(
            certified,
        ))));
    let pinned = PinnedKey {
        spki,
        algorithms: provider.signature_verification_algorithms,
    };
    let client = rustls::ClientConfig::builder_with_provider(provider)
        .with_protocol_versions(&[&rustls::version::TLS13])
        .unwrap()
        .dangerous()
        .with_custom_certificate_verifier(Arc::new(pinned))
        .with_no_client_auth();
    (
        ClientConfig::new(Arc::new(QuicClientConfig::try_from(client).unwrap())),
        ServerConfig::with_crypto(Arc::new(QuicServerConfig::try_from(server).unwrap())),
    )
}

/// The dialler's check of the acceptor: its raw key is the one pinned, and its handshake signature verifies with it.
#[derive(Debug)]
struct PinnedKey {
    spki: Vec<u8>,
    algorithms: WebPkiSupportedAlgorithms,
}

impl ServerCertVerifier for PinnedKey {
    fn verify_server_cert(
        &self,
        end_entity: &CertificateDer<'_>,
        _intermediates: &[CertificateDer<'_>],
        _server_name: &ServerName<'_>,
        _ocsp_response: &[u8],
        _now: UnixTime,
    ) -> Result<ServerCertVerified, rustls::Error> {
        if end_entity.as_ref() == self.spki.as_slice() {
            Ok(ServerCertVerified::assertion())
        } else {
            Err(rustls::Error::InvalidCertificate(
                CertificateError::UnknownIssuer,
            ))
        }
    }

    fn verify_tls12_signature(
        &self,
        _message: &[u8],
        _cert: &CertificateDer<'_>,
        _dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, rustls::Error> {
        Err(rustls::Error::PeerIncompatible(
            PeerIncompatible::Tls12NotOffered,
        ))
    }

    fn verify_tls13_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, rustls::Error> {
        let spki = SubjectPublicKeyInfoDer::from(cert.as_ref());
        verify_tls13_signature_with_raw_key(message, &spki, dss, &self.algorithms)
    }

    fn supported_verify_schemes(&self) -> Vec<SignatureScheme> {
        self.algorithms.supported_schemes()
    }

    fn requires_raw_public_keys(&self) -> bool {
        true
    }
}
