//! The classifier: a box's class from its measurements alone, the first row of its table that matches.

use std::net::{IpAddr, SocketAddr};

use pluralis_contracts::probe_report::{
    Class, DialBack, DialBackKind, EgressInterface, Family, InterfaceKind, Observation,
    PROBE_REPORT_VERSION, ProbeReport, Refusal,
};

use super::ProbeError;
use super::address::{is_global_unicast, is_shared};

/// What one probe run measures: every field of its report but the version and the class.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Measurements {
    /// The family of the bound socket, and of every address below.
    pub family: Family,
    /// The probe endpoint's id.
    pub endpoint_id: String,
    /// The one socket the probe bound, the stage's.
    pub bound: SocketAddr,
    /// The address its provider lists for the stage's port, if any.
    pub listed: Option<SocketAddr>,
    /// The interface the traffic leaves through, and its kind.
    pub egress_interface: EgressInterface,
    /// The first traced hops toward the first responder, one per TTL, none where nothing answered.
    pub first_hops: Vec<Option<IpAddr>>,
    /// Each responder asked, in order, with the address it saw.
    pub observations: Vec<Observation>,
    /// The dial-back asked for, and where it arrived from.
    pub dial_back: Option<DialBack>,
}

impl Measurements {
    /// The report of these measurements and their class.
    #[must_use]
    pub fn report(self, class: Class) -> ProbeReport {
        ProbeReport {
            version: PROBE_REPORT_VERSION,
            family: self.family,
            endpoint_id: self.endpoint_id,
            bound: self.bound,
            listed: self.listed,
            egress_interface: self.egress_interface,
            first_hops: self.first_hops,
            observations: self.observations,
            dial_back: self.dial_back,
            class,
        }
    }
}

/// The class that follows from `measured`, from the first row of the classifier that matches: a VPN by
/// the egress interface's kind; UDP blocked, the only responder silent, or a silent responder (one asked at once whose
/// spare, where one was asked in its place, stayed silent too); a listed address that the dial-back reached or not;
/// an interface address it reached; IPv4 behind a carrier NAT, by the shared range 100.64.0.0/10 at the box's own
/// address or at a hop before the first public one, only where the observed IP isn't the box's own; then
/// endpoint-independent when every answer saw one address and port, symmetric otherwise.
///
/// # Errors
///
/// [`ProbeError::Unclassifiable`] for a listed address with no dial-back to it, and for a box with nothing to
/// advertise and one answer, neither of which [`run`](super::run) produces.
pub fn classify(measured: &Measurements) -> Result<Class, ProbeError> {
    let refused = |refusal| Ok(Class::NoQualifyingPath { refusal });
    if let Some(refusal) = refused_before_dial_back(measured) {
        return refused(refusal);
    }
    let answered: Vec<SocketAddr> = measured
        .observations
        .iter()
        .filter_map(|observation| observation.observed)
        .collect();
    if let Some(listed) = measured.listed {
        let Some(dial_back) = measured.dial_back.as_ref().filter(|dial_back| {
            dial_back.kind == DialBackKind::Listed && dial_back.target == listed
        }) else {
            return Err(ProbeError::Unclassifiable(
                "a listed address with no dial-back to it",
            ));
        };
        return match dial_back.source {
            Some(_) => Ok(Class::Reachable { advertised: listed }),
            None => refused(Refusal::AdvertisedUnreachable { advertised: listed }),
        };
    }
    if let Some(dial_back) = &measured.dial_back
        && dial_back.kind == DialBackKind::Interface
        && dial_back.source.is_some()
    {
        return Ok(Class::Reachable {
            advertised: dial_back.target,
        });
    }
    let [first, second, ..] = answered.as_slice() else {
        return Err(ProbeError::Unclassifiable(
            "one answer and no address to advertise",
        ));
    };
    if let Some((at, hop)) = carrier_nat(measured, *first) {
        return refused(Refusal::CarrierNat { at, hop });
    }
    Ok(
        if *second == *first && answered.iter().all(|address| address == first) {
            Class::EndpointIndependentNat { observed: *first }
        } else {
            Class::SymmetricNat { observed: *first }
        },
    )
}

/// The refusal a row above the dial-back's rows gives, if any: a VPN by the egress interface's kind, or the answers'
/// rows. A box refused here can't be reachable, so the probe asks for no dial-back.
#[must_use]
pub(super) fn refused_before_dial_back(measured: &Measurements) -> Option<Refusal> {
    let interface = &measured.egress_interface;
    if matches!(
        interface.kind,
        InterfaceKind::Wireguard | InterfaceKind::Tun | InterfaceKind::Tap
    ) {
        return Some(Refusal::Vpn {
            interface: interface.name.clone(),
            kind: interface.kind,
        });
    }
    let observations = &measured.observations;
    if observations
        .iter()
        .all(|observation| observation.observed.is_none())
    {
        return Some(match observations.as_slice() {
            [only] => Refusal::OnlyResponderSilent {
                responder: only.responder,
            },
            _ => Refusal::UdpBlocked,
        });
    }
    // why: a responder asked at once counts as answered when it answered or the spare asked in its place did
    observations
        .iter()
        .filter(|observation| observation.spare_for.is_none() && observation.observed.is_none())
        .find(|silent| {
            !observations
                .iter()
                .any(|spare| spare.spare_for == Some(silent.responder) && spare.observed.is_some())
        })
        .map(|silent| Refusal::SilentResponder {
            responder: silent.responder,
        })
}

/// The shared address carrier NATs use, at the box's own address or at a traced hop before the first public one, with
/// that hop's TTL; only in IPv4 and only where the observed IP isn't the box's own, so a box that holds its public
/// address is never refused for an ISP router numbered from the range at a later hop.
fn carrier_nat(measured: &Measurements, observed: SocketAddr) -> Option<(IpAddr, Option<u64>)> {
    let (IpAddr::V4(bound), IpAddr::V4(seen)) = (measured.bound.ip(), observed.ip()) else {
        return None;
    };
    if seen == bound {
        return None;
    }
    if is_shared(bound) {
        return Some((IpAddr::V4(bound), None));
    }
    for (ttl, hop) in (1_u64..).zip(&measured.first_hops) {
        let Some(IpAddr::V4(hop)) = hop else {
            continue;
        };
        if is_global_unicast(IpAddr::V4(*hop)) {
            return None;
        }
        if is_shared(*hop) {
            return Some((IpAddr::V4(*hop), Some(ttl)));
        }
    }
    None
}

#[cfg(test)]
#[expect(
    non_snake_case,
    reason = "the assertion id leads each test name, joined to the rest by a double underscore"
)]
mod tests;
