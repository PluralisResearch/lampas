//! The classifier's table: one case per row of the classifier, per stated miss and per pair of rows that both match.

use std::net::{IpAddr, SocketAddr};

use pluralis_contracts::probe_report::{
    Class, DialBack, DialBackKind, EgressInterface, Family, InterfaceKind, Observation, Refusal,
};

use super::{Measurements, classify};
use crate::probe::ProbeError;

fn at(text: &str) -> SocketAddr {
    text.parse().unwrap()
}

fn ip(text: &str) -> IpAddr {
    text.parse().unwrap()
}

/// A box at `bound` on an interface of `kind`, which asked the responders at 11.0.0.10 and 11.0.0.11 at once (at
/// `2a00::10` and `2a00::11` for an IPv6 box) and got `observed`, with nothing listed, no hops and no dial-back. Each
/// observation past the second is a spare asked in place of the first of those two that stayed silent.
fn measured(bound: &str, kind: InterfaceKind, observed: &[Option<&str>]) -> Measurements {
    let bound = at(bound);
    let (family, responders) = if bound.is_ipv4() {
        (
            Family::Ipv4,
            [
                "11.0.0.10:4433",
                "11.0.0.11:4433",
                "11.0.0.12:4433",
                "11.0.0.13:4433",
            ],
        )
    } else {
        (
            Family::Ipv6,
            [
                "[2a00::10]:4433",
                "[2a00::11]:4433",
                "[2a00::12]:4433",
                "[2a00::13]:4433",
            ],
        )
    };
    let silent = observed
        .iter()
        .take(2)
        .position(Option::is_none)
        .map(|index| at(responders[index]));
    Measurements {
        family,
        endpoint_id: "0".repeat(64),
        bound,
        listed: None,
        egress_interface: EgressInterface {
            name: "eth0".to_owned(),
            kind,
        },
        first_hops: Vec::new(),
        observations: responders
            .iter()
            .zip(observed)
            .enumerate()
            .map(|(index, (responder, observed))| Observation {
                responder: at(responder),
                observed: observed.map(at),
                spare_for: if index < 2 { None } else { silent },
            })
            .collect(),
        dial_back: None,
    }
}

fn with_hops(mut measured: Measurements, hops: &[Option<&str>]) -> Measurements {
    measured.first_hops = hops.iter().map(|hop| hop.map(ip)).collect();
    measured
}

fn with_dial_back(
    mut measured: Measurements,
    listed: bool,
    target: &str,
    source: Option<&str>,
) -> Measurements {
    if listed {
        measured.listed = Some(at(target));
    }
    measured.dial_back = Some(DialBack {
        target: at(target),
        kind: if listed {
            DialBackKind::Listed
        } else {
            DialBackKind::Interface
        },
        source: source.map(at),
    });
    measured
}

fn refused(refusal: Refusal) -> Class {
    Class::NoQualifyingPath { refusal }
}

const NAT: &str = "192.168.1.2:7000";
const ROUTER: &str = "11.0.0.2:7000";

/// Each row of the classifier, and each stated miss of the carrier-NAT test, gives its class: a wrong class
/// from correct measurements, or a row reached for the wrong input, fails its named case.
#[test]
#[expect(
    clippy::too_many_lines,
    reason = "one case per row of the classifier and per stated miss, read as one table"
)]
fn netclass_1__each_classifier_row_gives_its_class() {
    use InterfaceKind::{Other, Ppp, Tap, Tun, Wireguard, Wlan};
    let both = [Some(ROUTER), Some(ROUTER)];
    let cases: Vec<(&str, Measurements, Class)> = vec![
        (
            "wireguard egress",
            measured(NAT, Wireguard, &both),
            refused(Refusal::Vpn {
                interface: "eth0".to_owned(),
                kind: Wireguard,
            }),
        ),
        (
            "tun egress",
            measured(NAT, Tun, &both),
            refused(Refusal::Vpn {
                interface: "eth0".to_owned(),
                kind: Tun,
            }),
        ),
        (
            "tap egress",
            measured(NAT, Tap, &both),
            refused(Refusal::Vpn {
                interface: "eth0".to_owned(),
                kind: Tap,
            }),
        ),
        (
            "ppp egress decides nothing",
            measured(NAT, Ppp, &both),
            Class::EndpointIndependentNat {
                observed: at(ROUTER),
            },
        ),
        (
            "wi-fi egress decides nothing",
            measured(NAT, Wlan, &both),
            Class::EndpointIndependentNat {
                observed: at(ROUTER),
            },
        ),
        (
            "no answer from two",
            measured(NAT, Other, &[None, None]),
            refused(Refusal::UdpBlocked),
        ),
        (
            "no answer from the only one",
            measured(NAT, Other, &[None]),
            refused(Refusal::OnlyResponderSilent {
                responder: at("11.0.0.10:4433"),
            }),
        ),
        (
            "one of two silent",
            measured(NAT, Other, &[Some(ROUTER), None]),
            refused(Refusal::SilentResponder {
                responder: at("11.0.0.11:4433"),
            }),
        ),
        (
            "its spare silent too, the line naming the one asked at once",
            measured(NAT, Other, &[Some(ROUTER), None, None]),
            refused(Refusal::SilentResponder {
                responder: at("11.0.0.11:4433"),
            }),
        ),
        (
            "a spare answers for the silent one",
            measured(NAT, Other, &[Some(ROUTER), None, Some(ROUTER)]),
            Class::EndpointIndependentNat {
                observed: at(ROUTER),
            },
        ),
        (
            "listed, reached",
            with_dial_back(
                measured("172.17.0.2:7000", Other, &[Some("11.0.0.3:41000")]),
                true,
                "11.0.0.3:41000",
                Some("11.0.0.12:5000"),
            ),
            Class::Reachable {
                advertised: at("11.0.0.3:41000"),
            },
        ),
        (
            "listed, not reached",
            with_dial_back(
                measured("172.17.0.2:7000", Other, &[Some("11.0.0.3:41000")]),
                true,
                "11.0.0.3:41000",
                None,
            ),
            refused(Refusal::AdvertisedUnreachable {
                advertised: at("11.0.0.3:41000"),
            }),
        ),
        (
            "interface address, reached",
            with_dial_back(
                measured(
                    "11.0.0.20:7000",
                    Other,
                    &[Some("11.0.0.20:7000"), Some("11.0.0.20:7000")],
                ),
                false,
                "11.0.0.20:7000",
                Some("11.0.0.12:5000"),
            ),
            Class::Reachable {
                advertised: at("11.0.0.20:7000"),
            },
        ),
        (
            "interface address behind a firewall",
            with_dial_back(
                measured(
                    "11.0.0.20:7000",
                    Other,
                    &[Some("11.0.0.20:7000"), Some("11.0.0.20:7000")],
                ),
                false,
                "11.0.0.20:7000",
                None,
            ),
            Class::EndpointIndependentNat {
                observed: at("11.0.0.20:7000"),
            },
        ),
        (
            "carrier NAT at the box's own address",
            measured("100.64.3.4:7000", Other, &both),
            refused(Refusal::CarrierNat {
                at: ip("100.64.3.4"),
                hop: None,
            }),
        ),
        (
            "carrier NAT at the third hop",
            with_hops(
                measured(NAT, Other, &both),
                &[
                    Some("192.168.1.1"),
                    Some("10.0.0.1"),
                    Some("100.64.0.1"),
                    Some("11.0.0.1"),
                ],
            ),
            refused(Refusal::CarrierNat {
                at: ip("100.64.0.1"),
                hop: Some(3),
            }),
        ),
        (
            "carrier NAT from private space classes by its mapping",
            with_hops(
                measured(NAT, Other, &both),
                &[Some("192.168.1.1"), Some("10.0.0.1"), Some("11.0.0.1")],
            ),
            Class::EndpointIndependentNat {
                observed: at(ROUTER),
            },
        ),
        (
            "its own public address, ISP router in the range at hop 2",
            with_hops(
                measured(
                    "11.0.0.20:7000",
                    Other,
                    &[Some("11.0.0.20:7000"), Some("11.0.0.20:7000")],
                ),
                &[Some("11.0.0.1"), Some("100.64.0.1")],
            ),
            Class::EndpointIndependentNat {
                observed: at("11.0.0.20:7000"),
            },
        ),
        (
            "a home router behind ISP routers in the range, the stated miss",
            with_hops(
                measured(NAT, Other, &both),
                &[
                    Some("192.168.1.1"),
                    None,
                    Some("100.64.0.1"),
                    Some("11.0.0.1"),
                ],
            ),
            refused(Refusal::CarrierNat {
                at: ip("100.64.0.1"),
                hop: Some(3),
            }),
        ),
        (
            "a hop past the first public one decides nothing",
            with_hops(
                measured(NAT, Other, &both),
                &[Some("192.168.1.1"), Some("11.0.0.1"), Some("100.64.0.1")],
            ),
            Class::EndpointIndependentNat {
                observed: at(ROUTER),
            },
        ),
        (
            "one port at both",
            measured(NAT, Other, &both),
            Class::EndpointIndependentNat {
                observed: at(ROUTER),
            },
        ),
        (
            "two ports",
            measured(NAT, Other, &[Some(ROUTER), Some("11.0.0.2:7001")]),
            Class::SymmetricNat {
                observed: at(ROUTER),
            },
        ),
        (
            "two IPs",
            measured(NAT, Other, &[Some(ROUTER), Some("11.0.0.4:7000")]),
            Class::SymmetricNat {
                observed: at(ROUTER),
            },
        ),
        (
            "IPv6, a global interface address behind a firewall",
            with_dial_back(
                measured(
                    "[2a00::20]:7000",
                    Other,
                    &[Some("[2a00::20]:7000"), Some("[2a00::20]:7000")],
                ),
                false,
                "[2a00::20]:7000",
                None,
            ),
            Class::EndpointIndependentNat {
                observed: at("[2a00::20]:7000"),
            },
        ),
        (
            "IPv6, a translated prefix and private hops decide no carrier NAT",
            with_hops(
                measured(
                    "[fd00::2]:7000",
                    Other,
                    &[Some("[2a00::2]:7000"), Some("[2a00::2]:7000")],
                ),
                &[Some("fd00::1"), Some("fe80::1")],
            ),
            Class::EndpointIndependentNat {
                observed: at("[2a00::2]:7000"),
            },
        ),
    ];
    for (name, measurements, expected) in cases {
        assert_eq!(classify(&measurements).unwrap(), expected, "{name}");
    }
}

/// Where two adjacent rows of the classifier both match, the upper one decides: moving a row below the next one
/// fails its named case.
#[test]
fn netclass_1__the_first_matching_row_decides() {
    use InterfaceKind::{Other, Tun, Wireguard};
    let listed_reached = |observed: &[Option<&str>], bound: &str| {
        with_dial_back(
            measured(bound, Other, observed),
            true,
            "11.0.0.3:41000",
            Some("11.0.0.12:5000"),
        )
    };
    let cases: Vec<(&str, Measurements, Class)> = vec![
        (
            "a VPN above UDP blocked",
            measured(NAT, Wireguard, &[None, None]),
            refused(Refusal::Vpn {
                interface: "eth0".to_owned(),
                kind: Wireguard,
            }),
        ),
        (
            "a VPN above a listed address reached",
            Measurements {
                egress_interface: EgressInterface {
                    name: "eth0".to_owned(),
                    kind: Tun,
                },
                ..listed_reached(&[Some("11.0.0.3:41000")], "172.17.0.2:7000")
            },
            refused(Refusal::Vpn {
                interface: "eth0".to_owned(),
                kind: Tun,
            }),
        ),
        (
            "the only responder silent above a listed address reached",
            listed_reached(&[None], "172.17.0.2:7000"),
            refused(Refusal::OnlyResponderSilent {
                responder: at("11.0.0.10:4433"),
            }),
        ),
        (
            "a silent responder above a listed address reached",
            listed_reached(&[Some("11.0.0.3:41000"), None], "172.17.0.2:7000"),
            refused(Refusal::SilentResponder {
                responder: at("11.0.0.11:4433"),
            }),
        ),
        (
            "a listed address reached above a carrier NAT",
            listed_reached(&[Some("11.0.0.3:41000")], "100.64.3.4:7000"),
            Class::Reachable {
                advertised: at("11.0.0.3:41000"),
            },
        ),
        (
            "a listed address unreached above a carrier NAT",
            with_dial_back(
                measured("100.64.3.4:7000", Other, &[Some("11.0.0.3:41000")]),
                true,
                "11.0.0.3:41000",
                None,
            ),
            refused(Refusal::AdvertisedUnreachable {
                advertised: at("11.0.0.3:41000"),
            }),
        ),
        (
            "a carrier NAT above an endpoint-independent mapping",
            measured("100.64.3.4:7000", Other, &[Some(ROUTER), Some(ROUTER)]),
            refused(Refusal::CarrierNat {
                at: ip("100.64.3.4"),
                hop: None,
            }),
        ),
        (
            "a carrier NAT above a symmetric mapping",
            measured(
                "100.64.3.4:7000",
                Other,
                &[Some(ROUTER), Some("11.0.0.2:7001")],
            ),
            refused(Refusal::CarrierNat {
                at: ip("100.64.3.4"),
                hop: None,
            }),
        ),
    ];
    for (name, measurements, expected) in cases {
        assert_eq!(classify(&measurements).unwrap(), expected, "{name}");
    }
}

/// Measurements no probe produces are refused rather than given a class: a listed address with no dial-back,
/// and a box with nothing to advertise and one answer.
#[test]
fn netclass_1__measurements_no_row_reads_are_refused() {
    let listed = Measurements {
        listed: Some(at("11.0.0.3:41000")),
        ..measured(
            "172.17.0.2:7000",
            InterfaceKind::Other,
            &[Some("11.0.0.3:41000")],
        )
    };
    assert!(matches!(
        classify(&listed),
        Err(ProbeError::Unclassifiable(_))
    ));
    let alone = measured(NAT, InterfaceKind::Other, &[Some(ROUTER)]);
    assert!(matches!(
        classify(&alone),
        Err(ProbeError::Unclassifiable(_))
    ));
}
