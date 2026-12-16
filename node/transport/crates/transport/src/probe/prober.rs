//! The prober, which measures from the stage's socket while it answers the other candidates on it, and the dial-back,
//! which a third machine sends to it.

use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr};
use std::time::Duration;

use iroh::endpoint::{ConnectOptions, ConnectionError, VarInt};
use iroh::{Endpoint, EndpointAddr, EndpointId, SecretKey};
use pluralis_contracts::probe_report::{
    DialBack, DialBackKind, EgressInterface, Family, Observation, ProbeReport,
};
use tokio::sync::{mpsc, watch};
use tokio::task::JoinSet;
use tokio::time::{Instant, sleep, timeout};

use super::classify::refused_before_dial_back;
use super::responder::{self, Admitted, Awaited, SEEN};
use super::{
    MAX_FIRST_HOPS, MAX_RESPONDERS, Measurements, ProbeError, Target, bind, classify,
    is_global_unicast, transport,
};
use crate::config::ProbeSettings;

/// The longest answer a responder writes, an IPv6 socket address with its brackets and port.
const MAX_ANSWER_BYTES: usize = 47;
/// A nonce's random bytes; 128 bits, so no stranger guesses one inside a dial-back's wait.
const NONCE_BYTES: usize = 16;

/// What one probe run is given.
#[derive(Debug, Clone)]
pub struct ProbeConfig {
    /// The stage's socket, which the probe binds: one address of the box, never the unspecified one.
    pub bind: SocketAddr,
    /// The key the stage will use.
    pub key: SecretKey,
    /// The responders asked at once, at most two at two IPs.
    pub responders: Vec<Target>,
    /// The responder asked in place of the silent one, when one of two answered and the other didn't.
    pub spare: Option<Target>,
    /// The address its provider lists for the stage's port, if any.
    pub listed: Option<SocketAddr>,
    /// The interface the traffic leaves through, as the caller found it, and its kind.
    pub egress_interface: EgressInterface,
    /// The first traced hops toward the first responder.
    pub first_hops: Vec<Option<IpAddr>>,
    /// The other candidates' ids, which the probe answers as a responder on its socket.
    pub admitted: Vec<EndpointId>,
    /// How long from its bind the probe's socket answers the admitted ids, so a candidate that probes later still
    /// gets its answer.
    pub serve_for: Duration,
    /// The probe's settings.
    pub settings: ProbeSettings,
}

/// A dial-back the prober waits for: its target, the prober's id, which the dialler expects, and the nonce it must
/// carry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DialBackWanted {
    /// The address to dial back.
    pub target: SocketAddr,
    /// The prober's id.
    pub id: EndpointId,
    /// The nonce, in lowercase hex.
    pub nonce: String,
}

/// What a probe run tells its caller while it runs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ProbeEvent {
    /// The probe's socket is bound and answers the admitted ids.
    Ready {
        /// The probe endpoint's id.
        id: EndpointId,
        /// The one socket it bound.
        bound: SocketAddr,
    },
    /// The probe waits for this dial-back, which the caller orders.
    DialBackWanted(DialBackWanted),
}

/// The probe's socket once its report is made, still answering the admitted ids.
#[derive(Debug)]
pub struct Serving {
    endpoint: Endpoint,
    accepting: JoinSet<()>,
    bound_at: Instant,
    serve_for: Duration,
}

impl Serving {
    /// Answer the admitted ids until `serve_for` from the bind has passed, then close the socket.
    pub async fn finish(self) {
        sleep(self.serve_for.saturating_sub(self.bound_at.elapsed())).await;
        self.close().await;
    }

    async fn close(mut self) {
        self.endpoint.close().await;
        // boundary: the accept loop ends once its endpoint closes; one that panicked, a defect, has nothing left to do
        while self.accepting.join_next().await.is_some() {}
    }
}

/// Measure the box's network from `config.bind` and classify it, answering the admitted ids on the same socket.
/// `on` hears when the socket is ready and, when the probe waits for a dial-back, which one to order; the probe then
/// waits `dial_back_wait` for it. No dial-back is asked for when a row above the dial-back's rows already decides.
///
/// # Errors
///
/// [`ProbeError`] for a config it refuses before binding, or a socket it can't bind. A responder that doesn't answer
/// is a measurement, not an error.
pub async fn run(
    config: &ProbeConfig,
    mut on: impl FnMut(ProbeEvent),
) -> Result<(ProbeReport, Serving), ProbeError> {
    let family = check(config)?;
    let settings = &config.settings;
    let (endpoint, bound) = bind(
        config.bind,
        config.key.clone(),
        vec![
            settings.alpn.value.to_vec(),
            settings.dial_back_alpn.value.to_vec(),
        ],
        Admitted::new(&config.admitted, settings),
        settings,
    )
    .await?;
    let bound_at = Instant::now();
    let (awaiting, awaited) = watch::channel(None);
    let mut accepting = JoinSet::new();
    accepting.spawn(responder::accept(endpoint.clone(), *settings, awaited));
    let serving = Serving {
        accepting,
        endpoint,
        bound_at,
        serve_for: config.serve_for,
    };
    on(ProbeEvent::Ready {
        id: serving.endpoint.id(),
        bound,
    });
    let measured = measure(config, family, bound, &serving.endpoint, &awaiting, &mut on).await;
    match measured {
        Ok(report) => Ok((report, serving)),
        Err(error) => {
            serving.close().await;
            Err(error)
        }
    }
}

async fn measure(
    config: &ProbeConfig,
    family: Family,
    bound: SocketAddr,
    endpoint: &Endpoint,
    awaiting: &watch::Sender<Option<Awaited>>,
    on: &mut impl FnMut(ProbeEvent),
) -> Result<ProbeReport, ProbeError> {
    let mut measured = Measurements {
        family,
        endpoint_id: endpoint.id().to_string(),
        bound,
        listed: config.listed,
        egress_interface: config.egress_interface.clone(),
        first_hops: config.first_hops.clone(),
        observations: observe(endpoint, config).await,
        dial_back: None,
    };
    let target = dial_back_target(config.listed, bound, &measured.observations);
    if let Some((target, kind)) = target
        && refused_before_dial_back(&measured).is_none()
    {
        let wanted = DialBackWanted {
            target,
            id: endpoint.id(),
            nonce: nonce()?,
        };
        let source = await_dial_back(awaiting, wanted, on, &config.settings).await;
        measured.dial_back = Some(DialBack {
            target,
            kind,
            source,
        });
    }
    let class = classify(&measured)?;
    Ok(measured.report(class))
}

/// Refuse a config the classifier couldn't read or that measures something other than the stage's socket, and return
/// the bound socket's family.
fn check(config: &ProbeConfig) -> Result<Family, ProbeError> {
    config.settings.validate()?;
    let v4 = config.bind.is_ipv4();
    let family = if v4 { Family::Ipv4 } else { Family::Ipv6 };
    if config.bind.ip().is_unspecified() {
        return Err(ProbeError::Unspecified(config.bind));
    }
    if config.responders.len() > MAX_RESPONDERS {
        return Err(ProbeError::TooManyResponders);
    }
    let needed = if config.listed.is_some() { 1 } else { 2 };
    if config.responders.len() < needed {
        return Err(ProbeError::TooFewResponders {
            given: config.responders.len(),
            needed,
        });
    }
    if u64::try_from(config.first_hops.len()).map_or(true, |hops| hops > MAX_FIRST_HOPS) {
        return Err(ProbeError::TooManyHops(config.first_hops.len()));
    }
    let addresses = config
        .responders
        .iter()
        .chain(&config.spare)
        .map(|target| target.address)
        .chain(config.listed);
    for address in addresses.chain([config.bind]) {
        if address.is_ipv4() != v4 {
            return Err(ProbeError::Family(address.to_string()));
        }
        if address.port() == 0 {
            return Err(ProbeError::PortZero(address));
        }
        if let SocketAddr::V6(scoped) = address
            && scoped.scope_id() != 0
        {
            return Err(ProbeError::Zoned(address));
        }
    }
    if let Some(hop) = config
        .first_hops
        .iter()
        .flatten()
        .find(|hop| hop.is_ipv4() != v4)
    {
        return Err(ProbeError::Family(hop.to_string()));
    }
    if let Some(listed) = config.listed
        && !is_global_unicast(listed.ip())
    {
        return Err(ProbeError::NotGlobal(listed));
    }
    Ok(family)
}

/// The dial-back target: the listed address where there is one, else the bound address when it's global and the
/// first answer saw its IP, so the probe never asks for a dial-back to an address the box doesn't hold.
fn dial_back_target(
    listed: Option<SocketAddr>,
    bound: SocketAddr,
    observations: &[Observation],
) -> Option<(SocketAddr, DialBackKind)> {
    if let Some(listed) = listed {
        return Some((listed, DialBackKind::Listed));
    }
    let first = observations
        .iter()
        .find_map(|observation| observation.observed)?;
    (is_global_unicast(bound.ip()) && first.ip() == bound.ip())
        .then_some((bound, DialBackKind::Interface))
}

/// Ask the responders at once, then, when one of two answered and the other stayed silent, the spare in the silent
/// one's place. A spare is never asked for an only responder, whose silence can be either end's, nor when every
/// responder was silent, which is UDP blocked.
async fn observe(endpoint: &Endpoint, config: &ProbeConfig) -> Vec<Observation> {
    let settings = config.settings;
    let mut observations: Vec<Observation> = config
        .responders
        .iter()
        .map(|responder| Observation {
            responder: responder.address,
            observed: None,
            spare_for: None,
        })
        .collect();
    let mut asks = JoinSet::new();
    for (order, responder) in config.responders.iter().cloned().enumerate() {
        let endpoint = endpoint.clone();
        asks.spawn(async move { (order, ask(&endpoint, &responder, None, &settings).await) });
    }
    while let Some(joined) = asks.join_next().await {
        // boundary: an ask is its own task; one that panicked, a defect, leaves its responder unanswered
        if let Ok((order, observation)) = joined
            && let Some(slot) = observations.get_mut(order)
        {
            *slot = observation;
        }
    }
    let silent = match observations.as_slice() {
        [first, second] if first.observed.is_some() != second.observed.is_some() => Some(
            if first.observed.is_none() {
                first
            } else {
                second
            }
            .responder,
        ),
        _ => None,
    };
    if let (Some(silent), Some(spare)) = (silent, &config.spare) {
        observations.push(ask(endpoint, spare, Some(silent), &settings).await);
    }
    observations
}

/// The address one responder saw, or none when it didn't answer within the step or answered with an address of the
/// other family, which no socket of this one's family can have been seen at.
async fn ask(
    endpoint: &Endpoint,
    responder: &Target,
    spare_for: Option<SocketAddr>,
    settings: &ProbeSettings,
) -> Observation {
    let answer = timeout(settings.step.value, async {
        let address = EndpointAddr::new(responder.id).with_ip_addr(responder.address);
        let options = ConnectOptions::new().with_transport_config(transport(settings).ok()?);
        let connection = endpoint
            .connect_with_opts(address, settings.alpn.value, options)
            .await
            .ok()?
            .await
            .ok()?;
        let mut receive = connection.accept_uni().await.ok()?;
        let bytes = receive.read_to_end(MAX_ANSWER_BYTES).await.ok()?;
        connection.close(VarInt::from_u32(0), b"answered");
        String::from_utf8(bytes).ok()?.parse::<SocketAddr>().ok()
    })
    .await;
    Observation {
        responder: responder.address,
        // boundary: a responder that is silent, refuses this prober or answers with no address is no answer
        observed: answer
            .ok()
            .flatten()
            .filter(|seen| seen.is_ipv4() == responder.address.is_ipv4()),
        spare_for,
    }
}

/// Wait for the dial-back `wanted` names, telling `on` to order it only once the accept loop awaits it, so a dial-back
/// can't arrive before the probe counts it; its source, none when none came within the wait.
async fn await_dial_back(
    awaiting: &watch::Sender<Option<Awaited>>,
    wanted: DialBackWanted,
    on: &mut impl FnMut(ProbeEvent),
    settings: &ProbeSettings,
) -> Option<SocketAddr> {
    let (seen, mut first) = mpsc::channel(1);
    awaiting.send_replace(Some(Awaited {
        nonce: wanted.nonce.clone(),
        seen,
    }));
    on(ProbeEvent::DialBackWanted(wanted));
    let arrived = timeout(settings.dial_back_wait.value, first.recv()).await;
    awaiting.send_replace(None);
    // boundary: no dial-back within the wait is the measurement that the address didn't answer
    arrived.ok().flatten()
}

fn nonce() -> Result<String, ProbeError> {
    let mut bytes = [0_u8; NONCE_BYTES];
    getrandom::fill(&mut bytes).map_err(|error| ProbeError::Random(error.to_string()))?;
    Ok(hex(&bytes))
}

/// `bytes` in lowercase hex, two digits a byte, as a node key file and a nonce are written.
#[must_use]
pub fn hex(bytes: &[u8]) -> String {
    bytes
        .iter()
        .flat_map(|byte| [byte >> 4, byte & 0x0f])
        .filter_map(|nibble| char::from_digit(u32::from(nibble), 16))
        .collect()
}

/// Whether `nonce` has a nonce's form: 32 lowercase hex digits.
fn is_nonce(nonce: &str) -> bool {
    nonce.len() == NONCE_BYTES * 2
        && nonce
            .bytes()
            .all(|digit| digit.is_ascii_digit() || (b'a'..=b'f').contains(&digit))
}

/// Dial `target` back from a fresh endpoint, expecting `expected`, and carry `nonce`; true only when the prober
/// closed the connection with its seen code, which it gives a dial-back it counted. The target must be a global
/// unicast address, so a dial-back never leaves for a machine other than the box.
///
/// # Errors
///
/// [`ProbeError::NotGlobal`] or [`ProbeError::BadNonce`] before anything is sent, [`ProbeError::Setting`] or
/// [`ProbeError::Bind`].
pub async fn dial_back(
    target: SocketAddr,
    expected: EndpointId,
    nonce: &str,
    settings: &ProbeSettings,
) -> Result<bool, ProbeError> {
    if !is_global_unicast(target.ip()) {
        return Err(ProbeError::NotGlobal(target));
    }
    if !is_nonce(nonce) {
        return Err(ProbeError::BadNonce);
    }
    let unspecified = if target.is_ipv4() {
        IpAddr::V4(Ipv4Addr::UNSPECIFIED)
    } else {
        IpAddr::V6(Ipv6Addr::UNSPECIFIED)
    };
    let (endpoint, _bound) = bind(
        SocketAddr::new(unspecified, 0),
        SecretKey::generate(),
        Vec::new(),
        Admitted::new(&[], settings),
        settings,
    )
    .await?;
    let options = ConnectOptions::new().with_transport_config(transport(settings)?);
    let reached = timeout(settings.step.value, async {
        let address = EndpointAddr::new(expected).with_ip_addr(target);
        let connection = endpoint
            .connect_with_opts(address, settings.dial_back_alpn.value, options)
            .await
            .ok()?
            .await
            .ok()?;
        let mut send = connection.open_uni().await.ok()?;
        send.write_all(nonce.as_bytes()).await.ok()?;
        send.finish().ok()?;
        let (code, _) = SEEN;
        Some(matches!(
            connection.closed().await,
            ConnectionError::ApplicationClosed(close) if close.error_code == code
        ))
    })
    .await;
    endpoint.close().await;
    // boundary: a target that never answered within the step is the measurement that it isn't reachable
    Ok(matches!(reached, Ok(Some(true))))
}
