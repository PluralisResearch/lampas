//! The TLS adapter runs a ring's link as the TCP adapter's two connections, decode and prefill, each inside mutual
//! TLS 1.3 with each end pinned to the Ed25519 key its peer's manifest entry names, so no frame reaches a stage from
//! another key or leaves for one.
//!
//! An endpoint draws its key when it binds and holds it in memory alone; its address is `<key in hex>@<ip:port>`. The
//! dialler pins its peer's key in its handshake, so a peer with another key fails it with [`Error::WrongKey`] before
//! any hello or frame byte leaves. The acceptor accepts nothing until the first `expect`; a connection that comes
//! earlier waits in the kernel's listen queue. It then closes, before any handshake, every connection from an IP no
//! expected entry names, requires the client's key and pins it to the keys expected at that IP, and drops its listener
//! once every expected peer's link has paired, so a later connection meets the kernel's reset. Each refusal is
//! counted by reason and source, which [`TlsEndpoint::refusals`] returns. A key the acceptor refuses reaches the
//! dialler as `access_denied` after its own handshake has ended, since a TLS 1.3 client is done once it sends its
//! Finished, so the dialler's link closes as [`IoCause::KeyRefused`](crate::IoCause::KeyRefused). A connection's
//! handshake and its hello share the hello timeout, as a dialler's two handshakes and two hellos do, and the acceptor
//! pairs a link's two connections by key, IP and link id. A connection that ends without `close_notify` reads as a lost link ([`IoCause::Truncated`](
//! crate::IoCause::Truncated)), never as the peer's clean close.
//!
//! Every connection sets `TCP_NODELAY`, the TCP adapter's keep-alive probes and, on Linux, `TCP_USER_TIMEOUT` at the
//! settings' 330 s, the engine's send wait, past its 300 s stall bound, so a wide hop in loss recovery or a short
//! outage doesn't end a ring that has no spare, and it runs CUBIC whatever the host's default. tokio-rustls hands rustls at most the settings' buffer
//! limit before it writes the sealed records, so a frame's sealing runs alongside its send: two more copies and two
//! cipher passes a hop than plain TCP, and about 32 us of the span of V4 Pro's 345,289 B decode frame on a 1 Gbit/s
//! hop (modelled); over loopback, where no line hides the cipher, the `frame_overhead` bench reads 78 us over TCP. A
//! dialled link pads its decode connection while it idles, so TCP keeps a decode frame's window through a prefill
//! ([`crate::keep_warm`]).
//!
//! The scheme is Iroh's raw-key TLS without Iroh (iroh 1.4.0, `tls.rs` and `tls/verifier.rs`) and libp2p's TLS
//! handshake: no certificate authority, and each end's identity its public key (RFC 7250). The address check before
//! the handshake follows go-libp2p's connection gater. It leaves out key rotation, resumption, tickets and 0-RTT.

mod identity;
mod upgrade;

use std::fmt;
use std::net::{IpAddr, SocketAddr};
use std::str::FromStr;
use std::sync::Arc;

use tokio::net::TcpListener;
use tokio::sync::{mpsc, watch};
use tokio::task::JoinSet;

use self::identity::Identity;
pub use self::identity::PublicKey;
use self::upgrade::{Gate, Tls};
use crate::config::{TlsSettings, TransportConfig};
use crate::error::{Error, Refusal};
use crate::inbound::Inbound;
use crate::keep_warm::KeepWarm;
use crate::link::usize_from;
use crate::outbound::Outbound;
use crate::port::{EndpointState, Incarnation, Priority, TransportPort};
use crate::tcp::{Pair, PeerAddress, accept_connections, dial};

/// A TLS peer: the Ed25519 key it proves in its handshakes and the socket address it listens on.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TlsAddress {
    /// The public key.
    pub key: PublicKey,
    /// The address its endpoint is bound to, or, on an accepted link, the one its connection came from.
    pub address: SocketAddr,
}

impl fmt::Display for TlsAddress {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}@{}", Hex(&self.key), self.address)
    }
}

/// A key written as 64 lowercase hex digits.
struct Hex<'key>(&'key PublicKey);

impl fmt::Display for Hex<'_> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0
            .iter()
            .try_for_each(|byte| write!(formatter, "{byte:02x}"))
    }
}

impl FromStr for TlsAddress {
    type Err = Error;

    /// `<64 lowercase hex digits>@<ip:port>`, the form `Display` writes.
    fn from_str(text: &str) -> Result<Self, Error> {
        let refuse = |detail: &str| {
            Error::Connect(format!(
                "{text:?} is not a public key and address: {detail}"
            ))
        };
        let (key, address) = text
            .split_once('@')
            .ok_or_else(|| refuse("no '@' between the key and the address"))?;
        let key = unhex(key).ok_or_else(|| refuse("the key isn't 64 lowercase hex digits"))?;
        let address = address
            .parse()
            .map_err(|error: std::net::AddrParseError| refuse(&error.to_string()))?;
        Ok(Self { key, address })
    }
}

impl PeerAddress for TlsAddress {
    /// The key and the IP, since a dialler's two connections leave from two ports.
    type Pairing = (PublicKey, IpAddr);

    fn socket(&self) -> SocketAddr {
        self.address
    }

    fn pairing(&self) -> (PublicKey, IpAddr) {
        (self.key, self.address.ip().to_canonical())
    }
}

/// A key as 64 lowercase hex digits.
#[must_use]
pub fn hex(key: &PublicKey) -> String {
    Hex(key).to_string()
}

/// The key 64 lowercase hex digits spell, if they spell one.
fn unhex(text: &str) -> Option<PublicKey> {
    let digit = |byte: u8| match byte {
        b'0'..=b'9' => byte.checked_sub(b'0'),
        b'a'..=b'f' => byte
            .checked_sub(b'a')
            .and_then(|value| value.checked_add(10)),
        _ => None,
    };
    let (pairs, rest) = text.as_bytes().as_chunks::<2>();
    if !rest.is_empty() {
        return None;
    }
    let bytes = pairs
        .iter()
        .map(|&[high, low]| digit(high)?.checked_mul(16)?.checked_add(digit(low)?))
        .collect::<Option<Vec<u8>>>()?;
    PublicKey::try_from(bytes).ok()
}

/// An endpoint of the TLS adapter.
pub struct TlsEndpoint {
    address: SocketAddr,
    config: TransportConfig,
    upgrade: Tls,
    links: tokio::sync::Mutex<mpsc::Receiver<Pair<TlsAddress>>>,
    state: watch::Receiver<EndpointState>,
    /// Set by the first `expect`; the acceptor accepts nothing before it.
    open: watch::Sender<bool>,
    /// The acceptor task, which owns the listener and returns once every expected link has paired.
    _acceptor: JoinSet<()>,
}

impl TlsEndpoint {
    /// Bind on `address`, an interface's own, with a fresh key; port 0 takes a free port. Nothing is accepted before
    /// the first [`TlsEndpoint::expect`].
    ///
    /// # Errors
    ///
    /// [`Error::Setting`] for a setting outside its range, or for an unspecified `address` named as the setting
    /// `address`, before anything binds; [`Error::Connect`] when the key can't be drawn, the address can't be bound,
    /// or, on Linux, the host refuses CUBIC.
    pub async fn bind(
        address: SocketAddr,
        config: TransportConfig,
        settings: TlsSettings,
    ) -> Result<Self, Error> {
        config.validate()?;
        settings.validate()?;
        // why: a dial leaves from the bound address, which the peer's address check compares with its manifest, so
        // an endpoint on the unspecified address would dial from whichever address the kernel picks
        if address.ip().to_canonical().is_unspecified() {
            return Err(Error::Setting {
                setting: "address",
                value: address.to_string(),
                range: "an interface's own address, never the unspecified 0.0.0.0 or [::]"
                    .to_owned(),
            });
        }
        let identity = Identity::generate()?;
        let listener = TcpListener::bind(address)
            .await
            .map_err(|error| Error::Connect(format!("binding {address}: {error}")))?;
        // why: a connection inherits its listener's congestion controller, so every accepted one starts on CUBIC, and
        // a host that refuses it is refused here, before any peer dials
        #[cfg(target_os = "linux")]
        upgrade::pin_cubic(&socket2::SockRef::from(&listener))?;
        let address = listener
            .local_addr()
            .map_err(|error| Error::Connect(format!("reading the bound address: {error}")))?;
        let backlog = usize_from(config.accept_backlog.value);
        let upgrade = Tls {
            identity: Arc::new(identity),
            settings,
            source: address.ip(),
            gate: Arc::new(Gate::new(backlog)),
            ending_bound: config.close_timeout.value,
        };
        let (sender, links) = mpsc::channel(backlog);
        let (state, events) = watch::channel(EndpointState::Accepting);
        let (open, mut opened) = watch::channel(false);
        let accepting = upgrade.clone();
        let mut acceptor = JoinSet::new();
        acceptor.spawn(async move {
            // why: a closed watch means the endpoint is gone, and the listener with it
            if opened.wait_for(|open| *open).await.is_ok() {
                accept_connections(listener, accepting, config, sender, state).await;
            }
        });
        Ok(Self {
            address,
            config,
            upgrade,
            links: tokio::sync::Mutex::new(links),
            state: events,
            open,
            _acceptor: acceptor,
        })
    }

    /// Expect a link from `peer`: its connections must come from its IP and prove its key. The first call starts the
    /// acceptor; a second for one key replaces its IP.
    ///
    /// # Errors
    ///
    /// [`Error::Connect`] once every expected link has paired, since the listener is gone.
    pub fn expect(&self, peer: &TlsAddress) -> Result<(), Error> {
        self.upgrade.gate.expect(peer)?;
        self.open.send_replace(true);
        Ok(())
    }

    /// The refusals since the endpoint bound, by reason and source IP, each cumulative; sources past the accept
    /// backlog's number count in their reason's pooled entry.
    #[must_use]
    pub fn refusals(&self) -> Vec<Refusal> {
        self.upgrade.gate.refusals()
    }

    /// The endpoint's state, which changes at most once, from accepting to closed with the listener's failure.
    #[must_use]
    pub fn events(&self) -> watch::Receiver<EndpointState> {
        self.state.clone()
    }

    /// The keep-warm the endpoint bound with, which every link it dials pads by.
    #[must_use]
    pub const fn keep_warm(&self) -> KeepWarm {
        self.upgrade.settings.keep_warm
    }
}

impl TransportPort for TlsEndpoint {
    type Address = TlsAddress;

    fn local_address(&self) -> TlsAddress {
        TlsAddress {
            key: self.upgrade.identity.public(),
            address: self.address,
        }
    }

    /// Dial `peer` twice from the bound address, pinning each handshake to its key, and write the hellos, the four
    /// within one hello timeout: the acceptor reads the decode connection's hello within that timeout of its accept,
    /// and that hello leaves only once the prefill connection's handshake has ended.
    async fn open(&self, peer: &TlsAddress) -> Result<Outbound, Error> {
        let incarnation = Incarnation::next();
        let opening = async {
            let decode = dial(&self.upgrade, peer, Priority::Decode, &self.config).await?;
            let prefill = dial(&self.upgrade, peer, Priority::Prefill, &self.config).await?;
            let keep_warm = Some(self.upgrade.settings.keep_warm);
            Outbound::establish(self.config, incarnation, decode, prefill, None, keep_warm).await
        };
        tokio::time::timeout(self.config.hello_timeout.value, opening)
            .await
            .map_err(|_elapsed| {
                Error::Connect(format!(
                    "opening the link to {}: no answer within the hello timeout",
                    peer.address
                ))
            })?
    }

    /// Take the next link whose hellos came; its peer is the key its handshakes proved, in hex. The acceptor queues the
    /// last expected link only once its listener is gone, so a connection after that link meets the kernel's reset.
    async fn accept(&self) -> Result<Inbound, Error> {
        let next = self.links.lock().await.recv().await;
        let Some((incarnation, peer, decode, prefill)) = next else {
            return Err(match &*self.state.borrow() {
                EndpointState::ListenerFailed(detail) => Error::Listener(detail.clone()),
                EndpointState::Accepting => Error::Connect(
                    "the TLS endpoint's listener closed once every expected link paired".to_owned(),
                ),
            });
        };
        Ok(Inbound::establish(
            self.config,
            hex(&peer.key),
            incarnation,
            (decode, prefill),
            None,
        ))
    }
}

#[cfg(test)]
#[expect(
    non_snake_case,
    reason = "the assertion id leads each test name, joined to the rest by a double underscore"
)]
mod tests {
    use super::TlsAddress;

    /// A TLS address reads back from the text it writes, 64 lowercase hex digits, `@` and a socket address, and the
    /// text a manifest might carry wrongly is refused: uppercase or short hex, no `@`, a host name, no port. A parser
    /// that took a short key would pin the handshake to a key no stage holds, and one that took uppercase would let
    /// two spellings of one key differ in a record.
    #[test]
    fn tls_17__an_address_reads_back_from_its_text_and_malformed_text_is_refused() {
        let key = core::array::from_fn(|index| u8::try_from(index).unwrap().wrapping_mul(7));
        let address = TlsAddress {
            key,
            address: "[2001:db8::1]:40003".parse().unwrap(),
        };
        let text = address.to_string();
        let hex = "00070e151c232a31383f464d545b626970777e858c939aa1a8afb6bdc4cbd2d9";

        assert_eq!(text, format!("{hex}@[2001:db8::1]:40003"));
        assert_eq!(text.parse::<TlsAddress>(), Ok(address));
        for bad in [
            format!("{}@10.0.0.1:40003", hex.to_uppercase()),
            format!("{}@10.0.0.1:40003", &hex[2..]),
            format!("{hex}0a@10.0.0.1:40003"),
            format!("{hex}10.0.0.1:40003"),
            format!("{hex}@stage.example:40003"),
            format!("{hex}@10.0.0.1"),
        ] {
            assert!(
                bad.parse::<TlsAddress>().is_err(),
                "{bad:?} was read as an address"
            );
        }
    }
}
