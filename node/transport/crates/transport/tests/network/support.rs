//! The network suite's cases share the adapters, a linked pair of endpoints, frames and the bounds
//! on waits.

use std::future::Future;
use std::time::Duration;

use pluralis_frame::{PREFIX_LEN, write_prefix};
use pluralis_transport::config::Sourced;
use pluralis_transport::memory::{MemoryEndpoint, MemoryNetwork};
use pluralis_transport::quic::QuicEndpoint;
use pluralis_transport::tcp::TcpEndpoint;
use pluralis_transport::tls::{TlsEndpoint, hex};
use pluralis_transport::{
    Inbound, Outbound, PRODUCTION, Priority, QUIC_PRODUCTION, SendTicket, TLS_PRODUCTION,
    TransportConfig, TransportPort,
};

/// The adapter a case runs on.
#[derive(Debug, Clone, Copy)]
pub(crate) enum Adapter {
    Memory,
    Tcp,
    Tls,
    Quic,
}

/// A link's two sides, the peer name the accepting side must report, and the endpoints that must outlive it.
pub(crate) struct Link {
    pub(crate) outbound: Outbound,
    pub(crate) inbound: Inbound,
    pub(crate) dialler: String,
    pub(crate) _endpoints: Box<dyn std::any::Any + Send>,
}

/// The bound on every wait in this suite is far above any local transfer and far below nextest's
/// slow timeout.
pub(crate) const PATIENCE: Duration = Duration::from_secs(10);
/// Every socket endpoint binds a free port on the loopback interface.
pub(crate) const LOCALHOST: std::net::SocketAddr =
    std::net::SocketAddr::new(std::net::IpAddr::V4(std::net::Ipv4Addr::LOCALHOST), 0);
/// How long a case watches for something that must not happen.
pub(crate) const QUIET: Duration = Duration::from_millis(200);

pub(crate) async fn within<T>(future: impl Future<Output = T>) -> T {
    tokio::time::timeout(PATIENCE, future)
        .await
        .expect("the wait passed the suite's bound")
}

/// Open a link from one endpoint to another of `adapter`, both with `config`.
pub(crate) async fn link(adapter: Adapter, config: TransportConfig) -> Link {
    match adapter {
        Adapter::Memory => {
            let network = MemoryNetwork::new();
            let sender = MemoryEndpoint::bind(&network, "sender", config).unwrap();
            let receiver = MemoryEndpoint::bind(&network, "receiver", config).unwrap();
            let address = receiver.local_address();
            let (outbound, inbound) =
                within(async { tokio::join!(sender.open(&address), receiver.accept()) }).await;
            Link {
                outbound: outbound.unwrap(),
                inbound: inbound.unwrap(),
                dialler: "sender".to_owned(),
                _endpoints: Box::new((sender, receiver)),
            }
        }
        Adapter::Quic => {
            let sender = QuicEndpoint::bind(LOCALHOST, config, QUIC_PRODUCTION)
                .await
                .unwrap();
            let receiver = QuicEndpoint::bind(LOCALHOST, config, QUIC_PRODUCTION)
                .await
                .unwrap();
            let address = receiver.local_address();
            let (outbound, inbound) =
                within(async { tokio::join!(sender.open(&address), receiver.accept()) }).await;
            Link {
                outbound: outbound.unwrap(),
                inbound: inbound.unwrap(),
                dialler: sender.local_address().id.to_string(),
                _endpoints: Box::new((sender, receiver)),
            }
        }
        Adapter::Tcp => {
            let sender = TcpEndpoint::bind(LOCALHOST, config).await.unwrap();
            let receiver = TcpEndpoint::bind(LOCALHOST, config).await.unwrap();
            let address = receiver.local_address();
            let (outbound, inbound) =
                within(async { tokio::join!(sender.open(&address), receiver.accept()) }).await;
            Link {
                outbound: outbound.unwrap(),
                inbound: inbound.unwrap(),
                dialler: "127.0.0.1:".to_owned(),
                _endpoints: Box::new((sender, receiver)),
            }
        }
        Adapter::Tls => {
            let (sender, receiver) = tls_pair(config).await;
            let address = receiver.local_address();
            let (outbound, inbound) =
                within(async { tokio::join!(sender.open(&address), receiver.accept()) }).await;
            Link {
                outbound: outbound.unwrap(),
                inbound: inbound.unwrap(),
                dialler: hex(&sender.local_address().key),
                _endpoints: Box::new((sender, receiver)),
            }
        }
    }
}

/// Two TLS endpoints on the loopback address, the second expecting the first.
pub(crate) async fn tls_pair(config: TransportConfig) -> (TlsEndpoint, TlsEndpoint) {
    let sender = TlsEndpoint::bind(LOCALHOST, config, TLS_PRODUCTION)
        .await
        .unwrap();
    let receiver = TlsEndpoint::bind(LOCALHOST, config, TLS_PRODUCTION)
        .await
        .unwrap();
    receiver.expect(&sender.local_address()).unwrap();
    (sender, receiver)
}

/// A whole frame v1 message, read by its prefix, has a 32-byte header and `payload` bytes, and
/// every byte after the prefix is `fill`.
pub(crate) fn frame(payload: u32, fill: u8) -> Vec<u8> {
    let header = 32_u32;
    let mut bytes = write_prefix(header, payload).to_vec();
    bytes.resize(
        PREFIX_LEN + usize::try_from(header + payload).unwrap(),
        fill,
    );
    bytes
}

pub(crate) async fn send(outbound: &Outbound, priority: Priority, bytes: &[u8]) -> SendTicket {
    let mut buffer = within(outbound.acquire_buffer(priority, bytes.len()))
        .await
        .unwrap();
    buffer.bytes_mut().copy_from_slice(bytes);
    outbound.send(buffer).unwrap()
}

pub(crate) fn small_windows(decode: u32, prefill: u32) -> TransportConfig {
    TransportConfig {
        decode_window: pluralis_transport::config::Sourced {
            value: decode,
            source: "the case",
        },
        prefill_window: pluralis_transport::config::Sourced {
            value: prefill,
            source: "the case",
        },
        ..PRODUCTION
    }
}

pub(crate) const fn case<T>(value: T) -> Sourced<T> {
    Sourced {
        value,
        source: "the case",
    }
}

macro_rules! on_every_adapter {
    ($case:ident => $($name:ident: $adapter:expr),+ $(,)?) => {
        $(
            #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
            async fn $name() {
                $case($adapter).await;
            }
        )+
    };
}

pub(crate) use on_every_adapter;

/// A UDP forwarder between a dialler and a receiver that delays each direction by its delay. It faces the dialler from
/// one socket and the receiver from another, both on one IP, so the receiver sees the dialler's packets come from the
/// forwarder's IP, and a link through it has a round trip of twice the delay, which keeps Iroh's NAT traversal probing
/// for a direct path.
pub(crate) struct Forwarder {
    /// The address the dialler sends to.
    pub(crate) front: std::net::SocketAddr,
    /// The address the receiver's packets come from.
    pub(crate) back: std::net::SocketAddr,
    _relays: tokio::task::JoinSet<()>,
}

impl Forwarder {
    /// Forward between a dialler and `receiver` through two sockets on `ip`, each direction `delay` late.
    pub(crate) async fn start(
        ip: std::net::IpAddr,
        receiver: std::net::SocketAddr,
        delay: Duration,
    ) -> Self {
        Self::between(ip, ip, receiver, delay).await
    }

    /// Forward between a dialler, which it faces on `front`, and `receiver`, which it faces on `back`, each direction
    /// `delay` late. With the two on different IP families, and each endpoint on one socket of its own family, no
    /// direct path can open, so the link stays on the forwarder.
    pub(crate) async fn between(
        front: std::net::IpAddr,
        back: std::net::IpAddr,
        receiver: std::net::SocketAddr,
        delay: Duration,
    ) -> Self {
        let bind = |ip| async move {
            std::sync::Arc::new(
                tokio::net::UdpSocket::bind(std::net::SocketAddr::new(ip, 0))
                    .await
                    .unwrap(),
            )
        };
        let (front, back) = (bind(front).await, bind(back).await);
        let (dialler, learnt) = tokio::sync::watch::channel(None);
        let mut relays = tokio::task::JoinSet::new();
        let (front_address, back_address) =
            (front.local_addr().unwrap(), back.local_addr().unwrap());
        relays.spawn(relay(
            std::sync::Arc::clone(&front),
            std::sync::Arc::clone(&back),
            delay,
            Destination::Fixed(receiver),
            Some(dialler),
        ));
        relays.spawn(relay(back, front, delay, Destination::Learnt(learnt), None));
        Self {
            front: front_address,
            back: back_address,
            _relays: relays,
        }
    }
}

/// Where a relay sends what it receives.
enum Destination {
    Fixed(std::net::SocketAddr),
    /// The dialler's address, once its first packet came.
    Learnt(tokio::sync::watch::Receiver<Option<std::net::SocketAddr>>),
}

/// Receive on `from` and send each datagram on `to`, `delay` after it came, in the order it came; `sender`, when
/// given, learns the address the datagrams come from.
async fn relay(
    from: std::sync::Arc<tokio::net::UdpSocket>,
    to: std::sync::Arc<tokio::net::UdpSocket>,
    delay: Duration,
    destination: Destination,
    sender: Option<tokio::sync::watch::Sender<Option<std::net::SocketAddr>>>,
) {
    let (late, mut due) = tokio::sync::mpsc::unbounded_channel::<(tokio::time::Instant, Vec<u8>)>();
    let mut sending = tokio::task::JoinSet::new();
    sending.spawn(async move {
        while let Some((at, datagram)) = due.recv().await {
            tokio::time::sleep_until(at).await;
            let target = match &destination {
                Destination::Fixed(address) => Some(*address),
                Destination::Learnt(learnt) => *learnt.borrow(),
            };
            if let Some(target) = target {
                to.send_to(&datagram, target).await.unwrap();
            }
        }
    });
    let mut buffer = vec![0_u8; 65_536];
    while let Ok((length, source)) = from.recv_from(&mut buffer).await {
        if let Some(sender) = &sender {
            sender.send_replace(Some(source));
        }
        if late
            .send((
                tokio::time::Instant::now() + delay,
                buffer.get(..length).unwrap().to_vec(),
            ))
            .is_err()
        {
            return;
        }
    }
}
