//! The network probe measures how a box's network treats UDP from what its peers see, and classifies the box from
//! the measurements alone, never from its provider, since a
//! provider's name says nothing about a given box's NAT, firewall or tunnel.
//!
//! Three roles run over plain Iroh connections with stable calls. A responder answers each prober it admits with the
//! address the connection arrived from (`Incoming::remote_addr()`), closing any other id right after its handshake.
//! A prober binds one socket, the stage's, with the portmapper off, and answers the other candidates on it as a
//! responder while it probes, so a box needs no port beyond its stage's. It asks two responders at two IPs at once
//! (libp2p identify's observed address, and the mapping test of RFC 5780 and Tailscale's netcheck), and when one of
//! the two answered and the other stayed silent, it asks a spare in the silent one's place.
//! When the box has an address to advertise, the prober asks for a dial-back to it and waits: a listed address, the
//! one its provider names for the stage's port, or a global address on its own interface that the first responder saw
//! (AutoNAT v2's rule, never an address the box doesn't hold). A dial-back comes from a machine the box never sent to,
//! on a fresh endpoint, and carries the prober's nonce, so a stranger's connection can't pass for one. The caller
//! orders every step over SSH; nothing on the network can order a probe or a dial-back.
//!
//! The egress interface and the first hops come from the caller, which finds them with the kernel's full routing
//! answer (placement's `route.py`), so this module reads only the interface's kind from `/sys`. It leaves out Iroh's
//! `net_report`, which needs two relays and an unstable API, and RFC 5780's filtering tests, since placement asks one
//! filtering question, whether a stranger can dial the advertised address.

mod address;
mod classify;
mod interface;
mod prober;
mod responder;

use std::fmt;
use std::net::SocketAddr;
use std::str::FromStr;

use iroh::endpoint::{Builder, IdleTimeout, PortmapperConfig, QuicTransportConfig, presets};
use iroh::{Endpoint, EndpointId, SecretKey};

pub use self::address::is_global_unicast;
pub use self::classify::{Measurements, classify};
pub use self::interface::interface_kind;
pub use self::prober::{DialBackWanted, ProbeConfig, ProbeEvent, Serving, dial_back, hex, run};
pub use self::responder::{bind_responder, serve};
use crate::config::ProbeSettings;

/// The responders a probe asks at once; with the one spare asked in a silent one's place, a report holds at most three
/// observations.
const MAX_RESPONDERS: usize = 2;
/// The traced hops a report holds, the contract's bound.
const MAX_FIRST_HOPS: u64 = pluralis_contracts::limits::MAX_FIRST_HOPS;

fn too_few(given: usize, needed: usize) -> String {
    if needed == 1 {
        format!("a box with a listed address needs one responder, and the probe got {given}")
    } else {
        format!(
            "a box with no listed address needs two responders at two IPs, and the probe got {given}"
        )
    }
}

/// Why a probe step could not run, before or instead of a measurement.
#[derive(Debug, thiserror::Error)]
pub enum ProbeError {
    /// A setting is outside its range.
    #[error("{0}")]
    Setting(#[from] crate::Error),
    /// The endpoint could not be bound.
    #[error("binding the probe on {address}: {detail}")]
    Bind {
        /// The address asked for.
        address: SocketAddr,
        /// The library's reason.
        detail: String,
    },
    /// A dial-back target that isn't a global unicast address, so it might not be the box's.
    #[error(
        "{0} isn't a global unicast address, so a dial-back could reach a machine other than the box"
    )]
    NotGlobal(SocketAddr),
    /// Too few responders to classify the box: a box with a listed address needs one, any other two at two IPs.
    #[error("{}", too_few(*given, *needed))]
    TooFewResponders {
        /// The responders given.
        given: usize,
        /// The responders the box needs.
        needed: usize,
    },
    /// A bind that isn't one address of the box, so the probe wouldn't measure the stage's own socket.
    #[error(
        "{0} is the unspecified address, not one address of the box, so the probe wouldn't measure the stage's socket"
    )]
    Unspecified(SocketAddr),
    /// An address with port 0, which nothing can dial.
    #[error("{0} has port 0, which nothing can dial")]
    PortZero(SocketAddr),
    /// An IPv6 address with a zone index, which a report's address can't hold.
    #[error("{0} carries a zone index, which a report's address can't hold")]
    Zoned(SocketAddr),
    /// More traced hops than a report holds.
    #[error("the probe takes at most {MAX_FIRST_HOPS} first hops, and it got {0}")]
    TooManyHops(usize),
    /// More responders than the probe asks at once.
    #[error("the probe asks at most {MAX_RESPONDERS} responders at once, and one spare")]
    TooManyResponders,
    /// An address of the other family than the bound socket's.
    #[error("{0} is not of the bound socket's address family")]
    Family(String),
    /// An interface name the kernel can't hold, or no such interface.
    #[error("the interface {name:?} {detail}")]
    Interface {
        /// The name given.
        name: String,
        /// What is wrong with it.
        detail: String,
    },
    /// Measurements that no classifier row can read, which a probe never produces.
    #[error("the measurements can't be classified: {0}")]
    Unclassifiable(&'static str),
    /// A dial-back nonce not in the form a prober draws, 32 lowercase hex digits.
    #[error(
        "the nonce isn't 32 lowercase hex digits, the form a prober's dial_back_wanted line gives"
    )]
    BadNonce,
    /// The system's random source failed.
    #[error("the nonce couldn't be drawn: {0}")]
    Random(String),
}

/// A responder: its endpoint id and the address it listens on, written `<id>@<ip:port>`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Target {
    /// The responder's endpoint id.
    pub id: EndpointId,
    /// Its address.
    pub address: SocketAddr,
}

impl FromStr for Target {
    type Err = String;

    fn from_str(text: &str) -> Result<Self, String> {
        let (id, address) = text
            .split_once('@')
            .ok_or_else(|| format!("{text:?} is not <endpoint id>@<ip:port>"))?;
        Ok(Self {
            id: id.parse().map_err(|error| format!("{id:?}: {error}"))?,
            address: address
                .parse()
                .map_err(|error| format!("{address:?}: {error}"))?,
        })
    }
}

impl fmt::Display for Target {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}@{}", self.id, self.address)
    }
}

fn transport(settings: &ProbeSettings) -> Result<QuicTransportConfig, ProbeError> {
    let idle =
        IdleTimeout::try_from(settings.step.value).map_err(|error| crate::Error::Setting {
            setting: "step",
            value: format!("{:?}", settings.step.value),
            range: error.to_string(),
        })?;
    Ok(QuicTransportConfig::builder()
        .keep_alive_interval(settings.keep_alive.value)
        .max_idle_timeout(Some(idle))
        .build())
}

/// Bind a probe endpoint on `address` alone, and return it with the one socket it holds.
async fn bind(
    address: SocketAddr,
    key: SecretKey,
    alpns: Vec<Vec<u8>>,
    admitted: responder::Admitted,
    settings: &ProbeSettings,
) -> Result<(Endpoint, SocketAddr), ProbeError> {
    settings.validate()?;
    let refuse = |detail: String| ProbeError::Bind { address, detail };
    // why: Builder::empty() starts with an IPv4 and an IPv6 socket on the unspecified address, and bind_addr drops
    // only the default of its own family, so the defaults are cleared first and the probe holds one socket, the
    // stage's, as a stage's own endpoint does
    let endpoint = Builder::empty()
        .preset(presets::Minimal)
        .clear_ip_transports()
        .bind_addr(address)
        .map_err(|error| refuse(error.to_string()))?
        // why: the portmapper stays off in every class, so the probe opens no port on the box's router and
        // measures the mapping the stage's unmapped socket gets
        .portmapper_config(PortmapperConfig::Disabled)
        .secret_key(key)
        .alpns(alpns)
        .transport_config(transport(settings)?)
        .hooks(admitted)
        .bind()
        .await
        .map_err(|error| refuse(error.to_string()))?;
    let sockets = endpoint.bound_sockets();
    if let [bound] = sockets.as_slice() {
        return Ok((endpoint, *bound));
    }
    endpoint.close().await;
    Err(refuse(format!(
        "the endpoint holds {} sockets, not the stage's one",
        sockets.len()
    )))
}
