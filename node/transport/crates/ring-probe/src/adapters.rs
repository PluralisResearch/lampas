//! The adapters a probe times a ring's hops over, the ring's own transport: QUIC, or TCP inside TLS. This is the one
//! place an adapter's name from `--adapter` becomes an endpoint, and each adapter declares here what the probe needs
//! from it beyond the transport port's verbs: its endpoint bound at the production settings, the neighbour it expects,
//! the name its accepted link gives the peer, what a `link` line names, the refusals it counted, which failed dial
//! its successor never answered, and the keep-alive interval by which a dead peer's two links close apart. The rest
//! of the probe is the same code over either.

use std::fmt::Display;
use std::net::SocketAddr;
use std::str::FromStr;
use std::time::Duration;

use pluralis_transport::path::render;
use pluralis_transport::quic::{QuicAddress, QuicEndpoint};
use pluralis_transport::tls::{TlsAddress, TlsEndpoint, hex};
use pluralis_transport::{
    Error as LinkError, LinkPath, PRODUCTION, QUIC_PRODUCTION, Refusal, TLS_PRODUCTION,
    TransportPort,
};

use crate::{Options, Stop, ring};

/// The adapter a probe runs over, as `--adapter` names it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Adapter {
    /// Iroh QUIC: one connection a link, each neighbour expected by its endpoint id at the addresses its go file names.
    Quic,
    /// TCP inside mutual TLS 1.3: two connections a link, each end pinned to the key its neighbour's address names.
    Tls,
}

impl Adapter {
    /// The adapter `name` names, if any.
    pub(crate) fn named(name: &str) -> Option<Self> {
        match name {
            "quic" => Some(Self::Quic),
            "tls" => Some(Self::Tls),
            _ => None,
        }
    }

    /// Run the probe's part over this adapter: whether it was clean.
    pub(crate) async fn run(self, options: &Options) -> Result<bool, Stop> {
        match self {
            Self::Quic => ring::run::<QuicEndpoint>(options).await,
            Self::Tls => ring::run::<TlsEndpoint>(options).await,
        }
    }
}

/// What a probe needs from an adapter's endpoint beyond opening and accepting links. Its address is what a ready line
/// prints and a go file holds, `<identity>@<socket address>`.
pub(crate) trait Endpoint:
    TransportPort<Address: Display + FromStr<Err = LinkError>> + Sized + Send + Sync
{
    /// The interval of the keep-alives that find a dead peer, so a dead box's two neighbours see their links to it
    /// close up to this far apart.
    const KEEP_ALIVE: Duration;

    /// Bind on `address` at the production settings.
    fn bind(address: SocketAddr) -> impl Future<Output = Result<Self, LinkError>> + Send;

    /// Expect the link from `peer`, checked against the identity and the addresses `peer` names.
    fn expect(&self, peer: &Self::Address) -> Result<(), LinkError>;

    /// The name an accepted link from `peer` gives its peer (`Inbound::peer`).
    fn named(peer: &Self::Address) -> String;

    /// The addresses a `link` line names for a link to or from `peer`, the probe's own and its neighbour's, given the
    /// link's start-check record `path`; None for a link that should have one and has none.
    fn link_addresses(
        &self,
        path: Option<&LinkPath>,
        peer: &Self::Address,
    ) -> Option<(String, String)>;

    /// The connections the endpoint refused before any link, by reason and source, each count cumulative; none on an
    /// adapter that refuses only inside a link's start check.
    fn refusals(&self) -> Vec<Refusal> {
        Vec::new()
    }

    /// Whether a dial that failed with `failure` after `took` is one its successor never answered, since the
    /// successor's endpoint answers no dial before its probe has read its go file, so the probe dials again; never on
    /// an adapter whose endpoint answers every dial from its bind, as QUIC's does, and never for a failure that is
    /// the successor's answer or the dialler's own.
    fn unanswered(_failure: &LinkError, _took: Duration) -> bool {
        false
    }
}

impl Endpoint for QuicEndpoint {
    const KEEP_ALIVE: Duration = QUIC_PRODUCTION.keep_alive.value;

    fn bind(address: SocketAddr) -> impl Future<Output = Result<Self, LinkError>> + Send {
        Self::bind(address, PRODUCTION, QUIC_PRODUCTION)
    }

    fn expect(&self, peer: &QuicAddress) -> Result<(), LinkError> {
        Self::expect(self, peer)
    }

    fn named(peer: &QuicAddress) -> String {
        peer.id.to_string()
    }

    /// The start check's addresses: the socket the probe bound and the one the link started on, at the acceptor the
    /// address the link came from whatever port the go file names. Every QUIC link to or from an expected id runs one.
    fn link_addresses(
        &self,
        path: Option<&LinkPath>,
        _peer: &QuicAddress,
    ) -> Option<(String, String)> {
        path.map(|path| (path.local.to_string(), render(&path.remote)))
    }
}

impl Endpoint for TlsEndpoint {
    // why: the TLS adapter's connections take the TCP adapter's keep-alive probes, which copy QUIC's interval
    const KEEP_ALIVE: Duration = QUIC_PRODUCTION.keep_alive.value;

    fn bind(address: SocketAddr) -> impl Future<Output = Result<Self, LinkError>> + Send {
        Self::bind(address, PRODUCTION, TLS_PRODUCTION)
    }

    fn expect(&self, peer: &TlsAddress) -> Result<(), LinkError> {
        Self::expect(self, peer)
    }

    fn named(peer: &TlsAddress) -> String {
        hex(&peer.key)
    }

    /// The socket the probe bound and its neighbour's as the go file names it. A TLS link keeps no start-check record:
    /// its acceptor took the link by its IP and key before any handshake, so the port the dialler left from is the
    /// kernel's and not recorded, and the dialler reached the socket its go file names.
    fn link_addresses(
        &self,
        _path: Option<&LinkPath>,
        peer: &TlsAddress,
    ) -> Option<(String, String)> {
        Some((
            self.local_address().address.to_string(),
            peer.address.to_string(),
        ))
    }

    fn refusals(&self) -> Vec<Refusal> {
        Self::refusals(self)
    }

    /// A dial that ran the whole hello timeout, the bound of every TLS open: the successor's acceptor takes no
    /// connection before its first expect, so an earlier dial waits in the kernel's listen queue until the timeout
    /// ends it. A failure sooner is an answer, a close by IP or another key among them, or the dialler's own.
    fn unanswered(failure: &LinkError, took: Duration) -> bool {
        matches!(failure, LinkError::Connect(_)) && took >= PRODUCTION.hello_timeout.value
    }
}
