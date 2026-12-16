//! The probe report is what the transport's probe measured of one box's network in one address
//! family, and the class it drew from that.
//!
//! The probe writes one report per family the box has, and placement decodes it with the Python package under a size
//! limit. It holds the probe endpoint's id, the socket the probe bound, the provider's listed address, the egress
//! interface and its kind, the first traced hops toward responder A, what each responder saw and which silent
//! responder a spare was asked in place of, the dial-back's result and the class. Addresses are [`SocketAddr`] and
//! [`IpAddr`], so serde parses them and the canonical re-encoding refuses any spelling other than their `Display`
//! form. The decoder checks shape, families and that each spare stands in for a silent responder asked at once;
//! whether the class follows from the measurements is the transport's `classify`.

use std::net::{IpAddr, SocketAddr};

use serde::{Deserialize, Serialize};

use crate::Error;
use crate::canonical::{Validate, decode_canonical, to_canonical};
use crate::checks::{Fault, chars, counter, length, lower_hex, range};
use crate::limits::{MAX_FIRST_HOPS, MAX_OBSERVATIONS, MAX_PROBE_REPORT_BYTES};

/// The probe report version this decoder reads.
pub const PROBE_REPORT_VERSION: u64 = 1;

/// The address family a report measured; every address in it is of this family.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Family {
    /// IPv4.
    Ipv4,
    /// IPv6.
    Ipv6,
}

/// What the egress interface is, as `/sys/class/net/<interface>/` names it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InterfaceKind {
    /// A `wireguard` device, a tunnel.
    Wireguard,
    /// A `tun` device, a tunnel.
    Tun,
    /// A `tap` device, a tunnel.
    Tap,
    /// A `ppp` device, as a PPP over Ethernet line has.
    Ppp,
    /// A Wi-Fi device.
    Wlan,
    /// Any other device.
    Other,
}

/// The interface that holds the address a UDP socket connected toward responder A gets, and its
/// kind.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EgressInterface {
    /// The interface's name, 1 to 15 printable ASCII characters without a slash or a space.
    pub name: String,
    /// The interface's kind.
    pub kind: InterfaceKind,
}

/// One responder the probe asked, and the source address it saw the probe's socket at.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Observation {
    /// The responder asked.
    pub responder: SocketAddr,
    /// The address the responder saw, `None` when it didn't answer within the step.
    pub observed: Option<SocketAddr>,
    /// The responder this one was asked in place of, an earlier responder asked at once that didn't
    /// answer; `None` for a responder asked at once.
    pub spare_for: Option<SocketAddr>,
}

/// Which address the dial-back aimed at.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DialBackKind {
    /// The address and port the provider lists for the stage's port.
    Listed,
    /// A global address on the box's own interface that responder A saw.
    Interface,
}

/// The dial-back to an address the box would advertise.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DialBack {
    /// The address dialled.
    pub target: SocketAddr,
    /// Which address that is.
    pub kind: DialBackKind,
    /// The source the dial-back arrived from at the box, `None` when none arrived within the step.
    pub source: Option<SocketAddr>,
}

/// Why a box has no qualifying path in a family.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "reason", rename_all = "snake_case", deny_unknown_fields)]
pub enum Refusal {
    /// The egress interface is a tunnel.
    Vpn {
        /// The egress interface's name.
        interface: String,
        /// Its kind.
        kind: InterfaceKind,
    },
    /// No responder answered, two or more tried.
    UdpBlocked,
    /// The box's only responder didn't answer, which either end can cause.
    OnlyResponderSilent {
        /// The responder.
        responder: SocketAddr,
    },
    /// One of two responders didn't answer.
    SilentResponder {
        /// The responder that didn't answer.
        responder: SocketAddr,
    },
    /// The dial-back didn't reach the box's listed address.
    AdvertisedUnreachable {
        /// The listed address.
        advertised: SocketAddr,
    },
    /// An address in 100.64.0.0/10 on the way out.
    CarrierNat {
        /// The address that matched.
        at: IpAddr,
        /// The traced hop it was at, 1 to 30, or `None` when the matched address is the box's own.
        hop: Option<u64>,
    },
}

/// The class the probe drew.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Class {
    /// A stranger's dial-back reached the address the box advertises.
    Reachable {
        /// The address neighbours dial.
        advertised: SocketAddr,
    },
    /// Both responders saw one public address and port.
    EndpointIndependentNat {
        /// That address.
        observed: SocketAddr,
    },
    /// The responders saw two ports or two IPs.
    SymmetricNat {
        /// The first responder's view.
        observed: SocketAddr,
    },
    /// No path a ring can use in this family.
    NoQualifyingPath {
        /// Why.
        refusal: Refusal,
    },
}

/// One box's probe in one address family.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProbeReport {
    /// The report's version; 1 today.
    pub version: u64,
    /// The family measured.
    pub family: Family,
    /// The probe endpoint's id, 64 lowercase hex characters.
    pub endpoint_id: String,
    /// The one socket the probe bound, the stage's.
    pub bound: SocketAddr,
    /// The address and port the provider lists for the stage's port.
    pub listed: Option<SocketAddr>,
    /// The interface the stage's traffic leaves through.
    pub egress_interface: EgressInterface,
    /// The first traced hops toward responder A; entry k is TTL k + 1, `None` where nothing
    /// answered.
    pub first_hops: Vec<Option<IpAddr>>,
    /// What each responder saw, in the order the probe asked.
    pub observations: Vec<Observation>,
    /// The dial-back, when the box has an address to advertise.
    pub dial_back: Option<DialBack>,
    /// The class drawn from the rest.
    pub class: Class,
}

impl Validate for ProbeReport {
    fn validate(&self) -> Result<(), Fault> {
        counter("version", self.version)?;
        chars(
            "endpoint_id",
            &self.endpoint_id,
            (64, 64),
            lower_hex,
            lower_hex,
        )?;
        interface_name("egress_interface.name", &self.egress_interface.name)?;
        length("first_hops", self.first_hops.len(), 0, MAX_FIRST_HOPS)?;
        length("observations", self.observations.len(), 1, MAX_OBSERVATIONS)?;
        if let Class::NoQualifyingPath { refusal } = &self.class {
            match refusal {
                Refusal::Vpn { interface, .. } => {
                    interface_name("class.refusal.interface", interface)?;
                }
                Refusal::CarrierNat { hop: Some(hop), .. } => {
                    range("class.refusal.hop", *hop, 1, MAX_FIRST_HOPS)?;
                }
                Refusal::CarrierNat { hop: None, .. }
                | Refusal::UdpBlocked
                | Refusal::OnlyResponderSilent { .. }
                | Refusal::SilentResponder { .. }
                | Refusal::AdvertisedUnreachable { .. } => {}
            }
        }
        self.addresses()
            .into_iter()
            .try_for_each(|(path, address)| socket_shape(&path, address))?;
        spares(&self.observations)
    }
}

/// Refuse a spare that stands in for anything but a silent responder asked at once. A spare's
/// `spare_for` must name the responder of an earlier observation with no `spare_for` and no
/// `observed`. Without the rule, one responder's silence and its spare's answer read the same as two
/// responders asked at once with one silent, which the classifier refuses.
fn spares(observations: &[Observation]) -> Result<(), Fault> {
    // why: the observations' length is checked first, so this holds at most MAX_OBSERVATIONS
    let mut silent = Vec::new();
    for (index, observation) in observations.iter().enumerate() {
        if let Some(stood_in_for) = observation.spare_for {
            if !silent.contains(&stood_in_for) {
                return Err(format!(
                    "observations[{index}].spare_for: {stood_in_for} is not an earlier \
                     responder asked at once that didn't answer"
                ));
            }
        } else if observation.observed.is_none() {
            silent.push(observation.responder);
        }
    }
    Ok(())
}

/// An address of the report, by path: a socket address or a bare IP.
#[derive(Clone, Copy)]
enum Address {
    Socket(SocketAddr),
    Ip(IpAddr),
}

impl Address {
    const fn ip(self) -> IpAddr {
        match self {
            Self::Socket(socket) => socket.ip(),
            Self::Ip(ip) => ip,
        }
    }
}

impl ProbeReport {
    /// Every address the report holds, by path.
    fn addresses(&self) -> Vec<(String, Address)> {
        let mut addresses = vec![("bound".to_owned(), Address::Socket(self.bound))];
        if let Some(listed) = self.listed {
            addresses.push(("listed".to_owned(), Address::Socket(listed)));
        }
        for (index, hop) in self.first_hops.iter().enumerate() {
            if let Some(hop) = hop {
                addresses.push((format!("first_hops[{index}]"), Address::Ip(*hop)));
            }
        }
        for (index, observation) in self.observations.iter().enumerate() {
            let responder = Address::Socket(observation.responder);
            addresses.push((format!("observations[{index}].responder"), responder));
            if let Some(observed) = observation.observed {
                let observed = Address::Socket(observed);
                addresses.push((format!("observations[{index}].observed"), observed));
            }
            if let Some(spare_for) = observation.spare_for {
                let spare_for = Address::Socket(spare_for);
                addresses.push((format!("observations[{index}].spare_for"), spare_for));
            }
        }
        if let Some(dial_back) = &self.dial_back {
            addresses.push((
                "dial_back.target".to_owned(),
                Address::Socket(dial_back.target),
            ));
            if let Some(source) = dial_back.source {
                addresses.push(("dial_back.source".to_owned(), Address::Socket(source)));
            }
        }
        if let Some((path, address)) = self.class.address() {
            addresses.push((path.to_owned(), address));
        }
        addresses
    }
}

impl Class {
    /// The class's own address, by path, if it holds one.
    const fn address(&self) -> Option<(&'static str, Address)> {
        match self {
            Self::Reachable { advertised } => {
                Some(("class.advertised", Address::Socket(*advertised)))
            }
            Self::EndpointIndependentNat { observed } | Self::SymmetricNat { observed } => {
                Some(("class.observed", Address::Socket(*observed)))
            }
            Self::NoQualifyingPath { refusal } => match refusal {
                Refusal::OnlyResponderSilent { responder }
                | Refusal::SilentResponder { responder } => {
                    Some(("class.refusal.responder", Address::Socket(*responder)))
                }
                Refusal::AdvertisedUnreachable { advertised } => {
                    Some(("class.refusal.advertised", Address::Socket(*advertised)))
                }
                Refusal::CarrierNat { at, .. } => Some(("class.refusal.at", Address::Ip(*at))),
                Refusal::Vpn { .. } | Refusal::UdpBlocked => None,
            },
        }
    }
}

/// Refuse a socket address with port 0 or an IPv6 zone index. Its `Display` form writes the zone
/// as `%<id>`, which the schema's characters refuse, so the Python package refuses it too.
fn socket_shape(path: &str, address: Address) -> Result<(), Fault> {
    match address {
        Address::Socket(socket) => {
            range(path, u64::from(socket.port()), 1, 65_535)?;
            if let SocketAddr::V6(v6) = socket
                && v6.scope_id() != 0
            {
                return Err(format!("{path}: {socket} has a zone index"));
            }
            Ok(())
        }
        Address::Ip(_) => Ok(()),
    }
}

/// `^[!-.0-~]{1,15}$`: Linux's `IFNAMSIZ` less its NUL, printable ASCII without `/` or a space.
fn interface_name(field: &str, value: &str) -> Result<(), Fault> {
    chars(field, value, (1, 15), interface_char, interface_char)
}

const fn interface_char(character: char) -> bool {
    matches!(character, '!'..='~') && character != '/'
}

/// The report's canonical bytes, as the `probe` command writes them.
///
/// # Errors
///
/// `ProbeReportInvalid` when the value cannot be serialised, which the contract types never cause.
pub fn encode_probe_report(report: &ProbeReport) -> Result<Vec<u8>, Error> {
    to_canonical(report).map_err(|error| Error::ProbeReportInvalid(error.to_string()))
}

/// Decode a probe report, refusing by name in the Python package's order. The errors are
/// `ProbeReportInvalid`, `UnsupportedVersion`, then `AddressFamilyMismatch`.
///
/// # Errors
///
/// The first refusal, with a detail naming the field.
pub fn decode_probe_report(data: &[u8]) -> Result<ProbeReport, Error> {
    let report: ProbeReport =
        decode_canonical(data, Error::ProbeReportInvalid, MAX_PROBE_REPORT_BYTES)?;
    if report.version != PROBE_REPORT_VERSION {
        let version = report.version;
        return Err(Error::UnsupportedVersion(format!(
            "probe report version {version}; this decoder reads {PROBE_REPORT_VERSION}"
        )));
    }
    let ipv4 = report.family == Family::Ipv4;
    for (path, address) in report.addresses() {
        let ip = address.ip();
        if ip.is_ipv4() != ipv4 {
            let family = if ipv4 { "ipv4" } else { "ipv6" };
            return Err(Error::AddressFamilyMismatch(format!(
                "{path}: {ip} is not an {family} address, the report's family"
            )));
        }
    }
    Ok(report)
}
