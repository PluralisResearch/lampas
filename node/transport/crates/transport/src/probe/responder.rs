//! A probe endpoint's accepting side: it answers each prober it admits with the address the prober's connection
//! arrived from, and on a prober's own endpoint it also takes the dial-back the prober waits for, so a reachable box
//! answers the other candidates and probes itself on its one stage port at once.

use std::collections::HashSet;
use std::net::SocketAddr;
use std::time::Duration;

use iroh::endpoint::{
    AfterHandshakeOutcome, Connection, ConnectionError, EndpointHooks, Incoming, IncomingAddr,
    Side, VarInt,
};
use iroh::{Endpoint, EndpointId, SecretKey};
use tokio::sync::{mpsc, watch};
use tokio::task::JoinSet;
use tokio::time::timeout;

use super::{ProbeError, bind};
use crate::config::ProbeSettings;

/// The close a probe endpoint's hook gives an id it doesn't admit, the code a stage's hook gives a stranger.
pub(super) const UNEXPECTED_PEER: (VarInt, &[u8]) = (VarInt::from_u32(7), b"not a listed peer");
/// The close a prober gives a dial-back that carried its nonce, which the dialler reads as reached. Not 0, the code
/// every connection closes with when its last handle drops, so a dialler never reads a dropped connection as seen.
pub(super) const SEEN: (VarInt, &[u8]) = (VarInt::from_u32(9), b"dial-back seen");
/// The close a prober gives a connection on the dial-back protocol that didn't carry the awaited nonce in time.
const WRONG_NONCE: (VarInt, &[u8]) = (VarInt::from_u32(8), b"not this probe's dial-back");

/// A probe endpoint's hook: an incoming connection on the probe protocol is closed with code 7 right after its
/// handshake proves the id, unless the id is admitted, so a stranger costs one handshake and gets no answer. Its
/// handshake still holds one of the answers in flight while it runs. An incoming dial-back passes, since its dialler is a fresh endpoint no list can name, and it counts only
/// with the prober's nonce. The prober's own connections out pass too: Iroh runs the hook on both sides.
#[derive(Debug)]
pub(super) struct Admitted {
    ids: HashSet<EndpointId>,
    probe_alpn: &'static [u8],
}

impl Admitted {
    pub(super) fn new(ids: &[EndpointId], settings: &ProbeSettings) -> Self {
        Self {
            ids: ids.iter().copied().collect(),
            probe_alpn: settings.alpn.value,
        }
    }
}

impl EndpointHooks for Admitted {
    fn after_handshake<'a>(
        &'a self,
        connection: &'a Connection,
    ) -> impl Future<Output = AfterHandshakeOutcome> + Send + 'a {
        let screened = connection.side() == Side::Server && connection.alpn() == self.probe_alpn;
        let outcome = if !screened || self.ids.contains(&connection.remote_id()) {
            AfterHandshakeOutcome::accept()
        } else {
            let (code, reason) = UNEXPECTED_PEER;
            AfterHandshakeOutcome::Reject {
                error_code: code,
                reason: reason.to_vec(),
            }
        };
        std::future::ready(outcome)
    }
}

/// Bind a responder on `address` alone that answers the ids in `admitted` only, and return it with the one socket it
/// holds, whose port is the bound one where `address` asked for port 0.
///
/// # Errors
///
/// [`ProbeError::Setting`] or [`ProbeError::Bind`].
pub async fn bind_responder(
    address: SocketAddr,
    key: SecretKey,
    admitted: &[EndpointId],
    settings: &ProbeSettings,
) -> Result<(Endpoint, SocketAddr), ProbeError> {
    bind(
        address,
        key,
        vec![settings.alpn.value.to_vec()],
        Admitted::new(admitted, settings),
        settings,
    )
    .await
}

/// Answer every admitted prober with the address its connection arrived from, until the endpoint closes. At most
/// `answers_in_flight` connections are handled at once, and one past them is refused before its handshake.
pub async fn serve(endpoint: &Endpoint, settings: &ProbeSettings) {
    let (_never, nothing_awaited) = watch::channel(None);
    accept(endpoint.clone(), *settings, nothing_awaited).await;
}

/// The dial-back a prober waits for: the nonce it must carry, and where its arrival source goes.
#[derive(Debug, Clone)]
pub(super) struct Awaited {
    pub(super) nonce: String,
    pub(super) seen: mpsc::Sender<SocketAddr>,
}

/// The accept loop of a probe endpoint, until it closes: each connection on the probe protocol gets its answer, and
/// each on the dial-back protocol is checked against the dial-back awaited when it arrived. At most
/// `answers_in_flight` connections are handled at once, and one past them is refused before its handshake.
pub(super) async fn accept(
    endpoint: Endpoint,
    settings: ProbeSettings,
    awaited: watch::Receiver<Option<Awaited>>,
) {
    let mut handled = JoinSet::new();
    while let Some(incoming) = endpoint.accept().await {
        while handled.try_join_next().is_some() {}
        if handled.len() >= settings.answers_in_flight.value {
            incoming.refuse();
            continue;
        }
        let current = awaited.borrow().clone();
        handled.spawn(handle(incoming, settings, current));
    }
}

/// One incoming connection: its arrival address, its handshake within the step, then its answer or its dial-back
/// check by the protocol it negotiated.
async fn handle(incoming: Incoming, settings: ProbeSettings, awaited: Option<Awaited>) {
    let step = settings.step.value;
    // why: a relay path's or a custom transport's arrival is no observed address, so it gets no answer
    let IncomingAddr::Ip(source) = incoming.remote_addr() else {
        incoming.refuse();
        return;
    };
    let Ok(accepting) = incoming.accept() else {
        return;
    };
    // boundary: a prober that leaves, or a stranger the hook closed, ends its own handling
    let Ok(Ok(connection)) = timeout(step, accepting).await else {
        return;
    };
    if connection.alpn() == settings.alpn.value {
        answer(&connection, source, step).await;
    } else {
        check_dial_back(&connection, source, awaited, step).await;
    }
}

/// The arrival address as text on a stream of its own, then a wait of one step for the prober's close.
async fn answer(connection: &Connection, seen: SocketAddr, step: Duration) {
    let text = seen.to_string();
    let written = timeout(step, async {
        let mut send = connection.open_uni().await.ok()?;
        send.write_all(text.as_bytes()).await.ok()?;
        send.finish().ok()
    })
    .await;
    if matches!(written, Ok(Some(()))) {
        // why: the prober closes once it has read the answer; the wait keeps the stream's bytes from being cut off
        let _closed: Result<ConnectionError, _> = timeout(step, connection.closed()).await;
    }
}

/// Count a dial-back when it carries the awaited nonce within the step, sending its arrival source on, and close any
/// other connection on the dial-back protocol with its own code, so its dialler never reads it as seen.
async fn check_dial_back(
    connection: &Connection,
    source: SocketAddr,
    awaited: Option<Awaited>,
    step: Duration,
) {
    let Some(awaited) = awaited else {
        let (code, reason) = WRONG_NONCE;
        connection.close(code, reason);
        return;
    };
    let carried = timeout(step, async {
        let mut receive = connection.accept_uni().await.ok()?;
        receive.read_to_end(awaited.nonce.len()).await.ok()
    })
    .await;
    // boundary: a dialler that leaves, stalls past the step or sends more than a nonce carries no nonce
    let counted = matches!(&carried, Ok(Some(bytes)) if equal_in_constant_time(bytes, awaited.nonce.as_bytes()));
    if counted {
        let (code, reason) = SEEN;
        connection.close(code, reason);
        // why: the wait ends at the first dial-back; a second one's send has no receiver left, which changes nothing
        let _sent = awaited.seen.send(source).await;
    } else {
        let (code, reason) = WRONG_NONCE;
        connection.close(code, reason);
    }
}

fn equal_in_constant_time(left: &[u8], right: &[u8]) -> bool {
    left.len() == right.len()
        && left
            .iter()
            .zip(right)
            .fold(0_u8, |difference, (a, b)| difference | (a ^ b))
            == 0
}
