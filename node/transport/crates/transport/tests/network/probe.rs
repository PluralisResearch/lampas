//! The network probe over real sockets on localhost: what a responder answers, whom it answers, the socket a prober
//! binds and serves on, the spare it asks and the dial-back it counts. The NAT cases need namespaces and run in the
//! netns suite.

use std::net::SocketAddr;
use std::time::Duration;

use iroh::endpoint::{ConnectError, ConnectionError, VarInt};
use iroh::{Endpoint, EndpointAddr, SecretKey};
use pluralis_contracts::probe_report::{
    Class, EgressInterface, InterfaceKind, Observation, ProbeReport, Refusal,
};
use pluralis_transport::config::{PROBE_PRODUCTION, ProbeSettings, Sourced};
use pluralis_transport::probe::{self, ProbeConfig, ProbeError, ProbeEvent, Target};
use tokio::sync::mpsc;
use tokio::task::JoinSet;

use crate::support::{LOCALHOST, within};

/// A config the probe refuses, its name and the refusal it must give.
type RefusalCase = (&'static str, ProbeConfig, fn(&ProbeError) -> bool);

/// Probe settings with a short step, so a silent responder costs the suite 300 ms rather than 5 s.
fn quick() -> ProbeSettings {
    ProbeSettings {
        step: Sourced {
            value: Duration::from_millis(300),
            source: "the suite's bound",
        },
        dial_back_wait: Sourced {
            value: Duration::from_millis(300),
            source: "the suite's bound",
        },
        keep_alive: Sourced {
            value: Duration::from_millis(100),
            source: "the suite's bound",
        },
        ..PROBE_PRODUCTION
    }
}

/// A free UDP port on the loopback interface, released for the probe to bind, and so silent once released.
fn free_port() -> SocketAddr {
    let socket = std::net::UdpSocket::bind(LOCALHOST).unwrap();
    socket.local_addr().unwrap()
}

fn config(bind: SocketAddr, key: SecretKey, responders: Vec<Target>) -> ProbeConfig {
    ProbeConfig {
        bind,
        key,
        responders,
        spare: None,
        listed: None,
        egress_interface: EgressInterface {
            name: "lo".to_owned(),
            kind: InterfaceKind::Other,
        },
        first_hops: Vec::new(),
        admitted: Vec::new(),
        serve_for: Duration::ZERO,
        settings: quick(),
    }
}

/// `count` responders on loopback that admit `admitted`, each serving until the returned set is dropped.
async fn responders(count: usize, admitted: &[iroh::EndpointId]) -> (Vec<Target>, Vec<Endpoint>) {
    let mut targets = Vec::new();
    let mut endpoints = Vec::new();
    for _ in 0..count {
        let (endpoint, bound) =
            probe::bind_responder(LOCALHOST, SecretKey::generate(), admitted, &quick())
                .await
                .unwrap();
        assert_eq!(
            bound.ip(),
            LOCALHOST.ip(),
            "a responder bound another address"
        );
        targets.push(Target {
            id: endpoint.id(),
            address: bound,
        });
        endpoints.push(endpoint);
    }
    (targets, endpoints)
}

fn serve_all(endpoints: &[Endpoint]) -> JoinSet<()> {
    let mut serving = JoinSet::new();
    for endpoint in endpoints {
        let endpoint = endpoint.clone();
        serving.spawn(async move { probe::serve(&endpoint, &quick()).await });
    }
    serving
}

/// A responder that never answers: an id at a port nothing listens on.
fn silent() -> Target {
    Target {
        id: SecretKey::generate().public(),
        address: free_port(),
    }
}

async fn run(config: &ProbeConfig) -> ProbeReport {
    let (report, serving) = within(Box::pin(probe::run(config, |_| {}))).await.unwrap();
    serving.finish().await;
    report
}

fn observed(report: &ProbeReport) -> Vec<Option<SocketAddr>> {
    report
        .observations
        .iter()
        .map(|observation| observation.observed)
        .collect()
}

/// The application close code a probe endpoint at `target` gives a connection from `peer` on `alpn` that sends
/// `payload`, if any, on a stream of its own; none when the connection ended any other way.
async fn closed_with(
    peer: &Endpoint,
    target: EndpointAddr,
    alpn: &[u8],
    payload: Option<&[u8]>,
) -> Option<VarInt> {
    let ended = match peer.connect(target, alpn).await {
        Ok(connection) => {
            if let Some(bytes) = payload {
                let mut send = connection.open_uni().await.unwrap();
                // why: the prober may close as soon as it has read enough, and its close code is what the test reads
                let _written = send.write_all(bytes).await;
                let _finished = send.finish();
            }
            connection.closed().await
        }
        Err(error) => {
            let ConnectError::Connection { source, .. } = error else {
                return None;
            };
            source
        }
    };
    if let ConnectionError::ApplicationClosed(close) = ended {
        Some(close.error_code)
    } else {
        None
    }
}

async fn plain_peer() -> Endpoint {
    iroh::endpoint::Builder::empty()
        .preset(iroh::endpoint::presets::Minimal)
        .bind_addr(LOCALHOST)
        .unwrap()
        .bind()
        .await
        .unwrap()
}

/// An admitted prober gets back, from each responder, exactly the socket it bound, so on loopback it classes as one
/// mapping at both; a prober the responders don't admit gets no answer from either and classes as UDP blocked, and a
/// stranger's connection is closed with code 7 once its handshake proves its id. Each endpoint holds the one socket
/// it was asked for. A responder that answered a stranger, an answer that isn't the prober's own socket, a prober that
/// bound another socket than its stage's, or a stranger closed with another code fails it.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn netclass_4__responders_answer_admitted_probers_with_the_socket_they_bound() {
    let admitted = SecretKey::generate();
    let (targets, endpoints) = responders(2, &[admitted.public()]).await;
    let mut serving = serve_all(&endpoints);

    let bound = free_port();
    let report = run(&config(bound, admitted, targets.clone())).await;
    assert_eq!(report.bound, bound);
    assert_eq!(observed(&report), vec![Some(bound), Some(bound)]);
    assert_eq!(
        report.class,
        Class::EndpointIndependentNat { observed: bound }
    );
    assert_eq!(
        report.dial_back, None,
        "a loopback address is never dialled back"
    );

    let stranger = run(&config(free_port(), SecretKey::generate(), targets.clone())).await;
    assert_eq!(observed(&stranger), vec![None, None]);
    assert_eq!(
        stranger.class,
        Class::NoQualifyingPath {
            refusal: Refusal::UdpBlocked
        }
    );
    let peer = plain_peer().await;
    let first = &targets[0];
    let target = EndpointAddr::new(first.id).with_ip_addr(first.address);
    let code = within(closed_with(&peer, target, quick().alpn.value, None)).await;
    assert_eq!(code, Some(VarInt::from_u32(7)), "a stranger's close code");
    peer.close().await;
    for endpoint in endpoints {
        endpoint.close().await;
    }
    serving.abort_all();
}

/// A probe refuses, before it binds or sends, what would aim a dial-back at an address the box might not hold, or
/// measure anything but the stage's socket, or leave its class unreadable: a dial-back to a loopback or private
/// target or with a nonce not of a prober's form; a listed address that isn't global, has port 0 or carries a zone
/// index; too few responders for a box with and without a listed address; an unspecified bind; more first hops than a
/// report holds; and a responder of the other family.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[expect(
    clippy::too_many_lines,
    reason = "one case per refusal the clause names, read as one table"
)]
async fn netclass_3__a_probe_refuses_what_could_aim_off_the_box_before_it_sends() {
    let settings = quick();
    let id = SecretKey::generate().public();
    let nonce = "0".repeat(32);
    for target in ["127.0.0.1:7000", "192.168.1.2:7000"] {
        let refused = probe::dial_back(target.parse().unwrap(), id, &nonce, &settings).await;
        assert!(matches!(refused, Err(ProbeError::NotGlobal(_))), "{target}");
    }
    for bad in ["00".to_owned(), "A".repeat(32), "0".repeat(33)] {
        let refused = probe::dial_back("11.0.0.3:7000".parse().unwrap(), id, &bad, &settings).await;
        assert!(matches!(refused, Err(ProbeError::BadNonce)), "{bad}");
    }
    let responder = Target {
        id,
        address: "127.0.0.1:4433".parse().unwrap(),
    };
    let fresh = |responders: Vec<Target>| config(free_port(), SecretKey::generate(), responders);
    let refusals: Vec<RefusalCase> = vec![
        (
            "a private listed address",
            ProbeConfig {
                listed: Some("10.0.0.5:41000".parse().unwrap()),
                ..fresh(vec![responder.clone()])
            },
            |error| matches!(error, ProbeError::NotGlobal(_)),
        ),
        (
            "a listed address at port 0",
            ProbeConfig {
                listed: Some("11.0.0.3:0".parse().unwrap()),
                ..fresh(vec![responder.clone()])
            },
            |error| matches!(error, ProbeError::PortZero(_)),
        ),
        (
            "a listed address with a zone index",
            ProbeConfig {
                bind: "[::1]:7000".parse().unwrap(),
                listed: Some("[2a00::3%2]:41000".parse().unwrap()),
                ..fresh(vec![Target {
                    id,
                    address: "[::1]:4433".parse().unwrap(),
                }])
            },
            |error| matches!(error, ProbeError::Zoned(_)),
        ),
        (
            "one responder and nothing listed",
            fresh(vec![responder.clone()]),
            |error| {
                matches!(
                    error,
                    ProbeError::TooFewResponders {
                        given: 1,
                        needed: 2
                    }
                )
            },
        ),
        (
            "no responder for a listed box",
            ProbeConfig {
                listed: Some("11.0.0.3:41000".parse().unwrap()),
                ..fresh(Vec::new())
            },
            |error| {
                matches!(
                    error,
                    ProbeError::TooFewResponders {
                        given: 0,
                        needed: 1
                    }
                )
            },
        ),
        (
            "an unspecified bind",
            ProbeConfig {
                bind: "0.0.0.0:7000".parse().unwrap(),
                ..fresh(vec![responder.clone(), responder.clone()])
            },
            |error| matches!(error, ProbeError::Unspecified(_)),
        ),
        (
            "31 first hops",
            ProbeConfig {
                first_hops: vec![None; 31],
                ..fresh(vec![responder.clone(), responder.clone()])
            },
            |error| matches!(error, ProbeError::TooManyHops(31)),
        ),
        (
            "a responder of the other family",
            fresh(vec![
                responder.clone(),
                Target {
                    id,
                    address: "[::1]:4433".parse().unwrap(),
                },
            ]),
            |error| matches!(error, ProbeError::Family(_)),
        ),
    ];
    for (name, config, expected) in refusals {
        let error = probe::run(&config, |_| {}).await.unwrap_err();
        assert!(expected(&error), "{name}: {error}");
    }
}

/// When one of two responders answers and the other stays silent, the probe asks the spare in the silent one's
/// place and records it as standing in for that one; a spare that answers lets the box class by its mapping, and
/// without a spare the box is refused naming the silent responder. An only responder's silence asks no spare. A spare
/// asked when both answered, or for an only responder, or not recorded against the silent one, fails it.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn netclass_9__a_spare_stands_in_only_for_one_silent_responder_of_two() {
    let prober = SecretKey::generate();
    let (targets, endpoints) = responders(2, &[prober.public()]).await;
    let mut serving = serve_all(&endpoints);
    let quiet = silent();
    let bound = free_port();

    let mut spared = config(
        bound,
        prober.clone(),
        vec![targets[0].clone(), quiet.clone()],
    );
    spared.spare = Some(targets[1].clone());
    let report = run(&spared).await;
    assert_eq!(
        report.observations,
        vec![
            Observation {
                responder: targets[0].address,
                observed: Some(bound),
                spare_for: None,
            },
            Observation {
                responder: quiet.address,
                observed: None,
                spare_for: None,
            },
            Observation {
                responder: targets[1].address,
                observed: Some(bound),
                spare_for: Some(quiet.address),
            },
        ]
    );
    assert_eq!(
        report.class,
        Class::EndpointIndependentNat { observed: bound }
    );

    let unspared = config(
        free_port(),
        prober.clone(),
        vec![targets[0].clone(), quiet.clone()],
    );
    let report = run(&unspared).await;
    assert_eq!(
        report.class,
        Class::NoQualifyingPath {
            refusal: Refusal::SilentResponder {
                responder: quiet.address
            }
        }
    );

    let mut both = config(free_port(), prober.clone(), targets.clone());
    both.spare = Some(silent());
    assert_eq!(
        run(&both).await.observations.len(),
        2,
        "a spare asked when both answered"
    );

    let mut only = config(free_port(), prober, vec![quiet.clone()]);
    only.listed = Some("11.0.0.3:41000".parse().unwrap());
    only.spare = Some(targets[0].clone());
    let report = run(&only).await;
    assert_eq!(
        observed(&report),
        vec![None],
        "a spare asked for an only responder"
    );
    assert_eq!(
        report.class,
        Class::NoQualifyingPath {
            refusal: Refusal::OnlyResponderSilent {
                responder: quiet.address
            }
        }
    );
    assert_eq!(
        report.dial_back, None,
        "a dial-back asked for a refused box"
    );
    for endpoint in endpoints {
        endpoint.close().await;
    }
    serving.abort_all();
}

/// A dial-back counts only when it carries the nonce the prober printed: the prober closes it with code 9 and records
/// its source, so a listed box classes reachable. A dial-back with a wrong nonce, or with the nonce and more, is
/// closed with code 8 and counts for nothing. A prober that counted a wrong nonce, closed a counted one with any
/// other code, or recorded no source fails it.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn netclass_6__a_dial_back_counts_only_with_the_probers_nonce() {
    let prober = SecretKey::generate();
    let (targets, endpoints) = responders(1, &[prober.public()]).await;
    let mut serving = serve_all(&endpoints);
    let listed: SocketAddr = "11.0.0.3:41000".parse().unwrap();
    let mut listed_box = config(free_port(), prober, targets);
    listed_box.listed = Some(listed);
    listed_box.settings.dial_back_wait.value = Duration::from_secs(5);

    let (events, mut heard) = mpsc::unbounded_channel();
    let mut probing = JoinSet::new();
    probing.spawn(async move {
        let ran = probe::run(&listed_box, |event| events.send(event).unwrap()).await;
        let (report, serving) = ran.unwrap();
        serving.finish().await;
        report
    });
    let Some(ProbeEvent::Ready { bound, .. }) = within(heard.recv()).await else {
        panic!("no ready event first");
    };
    let Some(ProbeEvent::DialBackWanted(wanted)) = within(heard.recv()).await else {
        panic!("no dial-back wanted");
    };
    assert_eq!(wanted.target, listed);
    let peer = plain_peer().await;
    let prober_at = EndpointAddr::new(wanted.id).with_ip_addr(bound);
    let alpn = quick().dial_back_alpn.value;
    let nonce = wanted.nonce.as_bytes();
    let wrong = "f".repeat(nonce.len());
    let longer = [nonce, b"0"].concat();
    for (name, payload, code) in [
        ("a wrong nonce", wrong.as_bytes(), 8),
        ("the nonce and more", longer.as_slice(), 8),
        ("the nonce", nonce, 9),
    ] {
        let closed = within(closed_with(&peer, prober_at.clone(), alpn, Some(payload))).await;
        assert_eq!(closed, Some(VarInt::from_u32(code)), "{name}");
    }
    let report = within(probing.join_next()).await.unwrap().unwrap();
    let dial_back = report.dial_back.unwrap();
    let source = peer.bound_sockets().into_iter().find(SocketAddr::is_ipv4);
    assert_eq!(dial_back.source, source);
    assert_eq!(report.class, Class::Reachable { advertised: listed });
    peer.close().await;
    for endpoint in endpoints {
        endpoint.close().await;
    }
    serving.abort_all();
}

/// A prober answers the candidates it admits on its own socket, so another candidate probing it after its report gets
/// its answer until `serve_for` from the bind ends. A prober that stopped answering once its report was made, or that
/// answered from another socket than its stage's, fails it.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn netclass_7__a_prober_answers_the_other_candidates_on_its_own_socket() {
    let first = SecretKey::generate();
    let second = SecretKey::generate();
    let (targets, endpoints) = responders(2, &[first.public(), second.public()]).await;
    let mut serving = serve_all(&endpoints);

    let mut answering = config(free_port(), first, targets.clone());
    answering.admitted = vec![second.public()];
    answering.serve_for = Duration::from_secs(3);
    let mut ready = None;
    let (report, first_serving) = within(Box::pin(probe::run(&answering, |event| {
        if let ProbeEvent::Ready { id, bound } = event {
            ready = Some(Target { id, address: bound });
        }
    })))
    .await
    .unwrap();
    let first_target = ready.unwrap();
    assert_eq!(first_target.address, report.bound);

    let bound = free_port();
    let later = run(&config(
        bound,
        second,
        vec![targets[0].clone(), first_target],
    ))
    .await;
    assert_eq!(observed(&later), vec![Some(bound), Some(bound)]);
    first_serving.finish().await;
    for endpoint in endpoints {
        endpoint.close().await;
    }
    serving.abort_all();
}

/// A probe setting may only narrow its production value: a step under 3 ms or past 5 s, a dial-back wait shorter
/// than a step or past 15 s, a keepalive of zero or past a third of the step, and no answers or more than 64 in flight
/// are refused by name before anything binds, and the production settings and a narrowed step pass.
#[test]
fn netclass_5__a_probe_setting_only_narrows_its_production_value() {
    type Change = fn(&mut ProbeSettings);
    let with = |change: Change| {
        let mut settings = PROBE_PRODUCTION;
        change(&mut settings);
        settings.validate()
    };
    let refused: [(&str, Change); 9] = [
        ("step", |s| s.step.value = Duration::ZERO),
        ("step", |s| s.step.value = Duration::from_millis(2)),
        ("step", |s| s.step.value = Duration::from_secs(6)),
        ("dial_back_wait", |s| {
            s.dial_back_wait.value = Duration::from_secs(4);
        }),
        ("dial_back_wait", |s| {
            s.dial_back_wait.value = Duration::from_secs(16);
        }),
        ("keep_alive", |s| s.keep_alive.value = Duration::ZERO),
        ("keep_alive", |s| {
            s.keep_alive.value = Duration::from_millis(1_700);
        }),
        ("answers_in_flight", |s| s.answers_in_flight.value = 0),
        ("answers_in_flight", |s| s.answers_in_flight.value = 65),
    ];
    for (setting, change) in refused {
        assert!(
            matches!(with(change), Err(pluralis_transport::Error::Setting { setting: named, .. }) if named == setting),
            "{setting}"
        );
    }
    assert!(PROBE_PRODUCTION.validate().is_ok());
    assert!(quick().validate().is_ok());
}
