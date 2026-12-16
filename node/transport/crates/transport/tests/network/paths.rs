//! A QUIC link stays on the address pair its peer's manifest entry names. Each end checks, when the link starts, every
//! path it has had, and a watchdog closes a link that opens or selects a path outside the set. The cases that need a
//! second loopback address bind `127.0.0.2`, which Linux configures and macOS doesn't, so they run on Linux alone.

use std::future::Future;
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::task::{Context, Poll, Waker};
use std::time::Duration;

use iroh::TransportAddr;
use pluralis_transport::quic::{QuicAddress, QuicEndpoint};
use pluralis_transport::{
    CloseReason, Error, IoCause, LinkFault, LinkState, PRODUCTION, Priority, QUIC_PRODUCTION,
    TransportPort,
};
use tokio::sync::watch;
use tokio::task::JoinSet;

use crate::support::{Forwarder, LOCALHOST, PATIENCE, frame, send, within};

/// A second loopback address, which no endpoint in these cases binds.
const OTHER: IpAddr = IpAddr::V4(Ipv4Addr::new(127, 0, 0, 2));
/// How long the forwarder delays each direction, so the forwarded path's round trip, 200 ms, keeps Iroh's NAT traversal
/// probing for a direct one (it stops once a path's is at or under 10 ms).
const DELAY: Duration = Duration::from_millis(100);
/// How long a watchdog may take to close a link once a direct path can open, about 200 ms after the dial.
#[cfg(any(target_os = "linux", target_os = "android"))]
const WATCHDOG_BOUND: Duration = Duration::from_secs(5);

async fn endpoint() -> QuicEndpoint {
    QuicEndpoint::bind(LOCALHOST, PRODUCTION, QUIC_PRODUCTION)
        .await
        .unwrap()
}

/// The one address `peer` is bound to.
fn bound(peer: &QuicEndpoint) -> SocketAddr {
    *peer.local_address().addresses.first().unwrap()
}

/// `peer`'s endpoint id at `address`, as a manifest entry would name it.
fn entry(peer: &QuicEndpoint, address: SocketAddr) -> QuicAddress {
    QuicAddress {
        id: peer.local_address().id,
        addresses: vec![address],
    }
}

/// `peer`'s endpoint id at `ip`, at the port it is bound to.
fn entry_at(peer: &QuicEndpoint, ip: IpAddr) -> QuicAddress {
    let port = bound(peer).port();
    entry(peer, SocketAddr::new(ip, port))
}

/// Why the link closed, once it has, within the suite's bound.
async fn closed(mut events: watch::Receiver<LinkState>) -> CloseReason {
    let state = within(events.wait_for(|state| matches!(state, LinkState::Closed(_))))
        .await
        .unwrap()
        .clone();
    match state {
        LinkState::Closed(reason) => reason,
        LinkState::Open => unreachable!("the wait returns a closed state"),
    }
}

/// The cause of an I/O close, or the whole reason for any other.
fn cause(reason: &CloseReason) -> Result<IoCause, CloseReason> {
    match reason {
        CloseReason::Io { cause, .. } => Ok(*cause),
        CloseReason::Local | CloseReason::Peer | CloseReason::Protocol(_) => Err(reason.clone()),
    }
}

/// An acceptor takes no link from an IP its predecessor's entry doesn't name, whether the link came before or after
/// `expect`. The receiver expects the dialler's id at `127.0.0.2` while the dialler binds and dials from `127.0.0.1`:
/// `accept` refuses with `PathOutsideManifest` and a record that names the address it saw and the set, and the
/// dialler's link closes as `path_refused`, so both ends say why. An acceptor that checked nothing took the link, and
/// one that checked only at handshake time missed a link queued before `expect`.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn path_1__an_acceptor_refuses_a_link_from_an_ip_its_entry_does_not_name() {
    for expected_first in [true, false] {
        let receiver = endpoint().await;
        let dialler = endpoint().await;
        let named = entry_at(&dialler, OTHER);
        if expected_first {
            receiver.expect(&named).unwrap();
        }
        let outbound = within(dialler.open(&receiver.local_address()))
            .await
            .unwrap();
        if !expected_first {
            tokio::time::sleep(crate::support::QUIET).await;
            receiver.expect(&named).unwrap();
        }
        let refused = within(receiver.accept()).await;
        let seen = bound(&dialler);
        assert!(
            matches!(
                &refused,
                Err(Error::LinkRefused { fault: LinkFault::PathOutsideManifest, peer, path })
                    if *peer == named.id && path.remote == TransportAddr::Ip(seen) && path.allowed.ips() == [OTHER]
            ),
            "expected first: {expected_first}: {:?}",
            refused.map(|_inbound| "an accepted link")
        );
        assert_eq!(
            cause(&closed(outbound.events()).await),
            Ok(IoCause::PathRefused),
            "expected first: {expected_first}"
        );
    }
}

/// `accept` loses no link to a timeout around it, so the engine's 0.1 s poll, whose timeout drops the call, can't drop
/// one. 50 links arrive, 25 from a dialler expected at its own IP and 25 from one expected at `127.0.0.2`, while every
/// call to `accept` is polled once and dropped at its first `Pending`, the harshest cut a timeout can make. Each link is
/// returned or refused exactly once. A check that awaited between taking a link off the queue and returning it lost the
/// link at that await.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn path_1__a_cut_call_to_accept_loses_no_link_it_took() {
    const EACH: usize = 25;
    let receiver = endpoint().await;
    let admitted = std::sync::Arc::new(endpoint().await);
    let refused = std::sync::Arc::new(endpoint().await);
    receiver
        .expect(&entry_at(&admitted, LOCALHOST.ip()))
        .unwrap();
    receiver.expect(&entry_at(&refused, OTHER)).unwrap();
    let target = receiver.local_address();
    let mut dials = JoinSet::new();
    for dialler in std::iter::repeat_n(&admitted, EACH).chain(std::iter::repeat_n(&refused, EACH)) {
        let (dialler, target) = (std::sync::Arc::clone(dialler), target.clone());
        dials.spawn(async move { dialler.open(&target).await.unwrap() });
    }
    let (mut returned, mut refusals) = (Vec::new(), 0_usize);
    let mut context = Context::from_waker(Waker::noop());
    within(async {
        while returned.len() + refusals < 2 * EACH {
            let mut accepting = std::pin::pin!(receiver.accept());
            match accepting.as_mut().poll(&mut context) {
                Poll::Pending => tokio::time::sleep(Duration::from_millis(1)).await,
                Poll::Ready(Ok(inbound)) => returned.push(inbound),
                Poll::Ready(Err(Error::LinkRefused { .. })) => refusals += 1,
                Poll::Ready(Err(other)) => panic!("accept failed: {other}"),
            }
        }
    })
    .await;
    let from_admitted = admitted.local_address().id.to_string();
    assert_eq!(
        (returned.len(), refusals),
        (EACH, EACH),
        "returned and refused"
    );
    assert!(
        returned
            .iter()
            .all(|inbound| inbound.peer() == from_admitted)
    );
    within(dials.join_all()).await;
}

/// Open a link from a dialler on `127.0.0.1` to a receiver on `127.0.0.1` through a forwarder on `forwarder_ip`, with
/// the receiver waiting in `accept` before the dial and expecting the dialler at the forwarder's address, which is
/// where its packets come from. Both ends admit the start.
async fn forwarded(
    forwarder_ip: IpAddr,
) -> (
    QuicEndpoint,
    QuicEndpoint,
    Forwarder,
    pluralis_transport::Outbound,
    pluralis_transport::Inbound,
) {
    let receiver = endpoint().await;
    let dialler = endpoint().await;
    let forwarder = Forwarder::start(forwarder_ip, bound(&receiver), DELAY).await;
    receiver.expect(&entry(&dialler, forwarder.back)).unwrap();
    let target = entry(&receiver, forwarder.front);
    let (inbound, outbound) =
        within(async { tokio::join!(receiver.accept(), dialler.open(&target)) }).await;
    (
        receiver,
        dialler,
        forwarder,
        outbound.unwrap(),
        inbound.unwrap(),
    )
}

/// A link stays on no path outside its set. It starts through a forwarder on `127.0.0.2`, which both ends admit, and
/// Iroh's NAT traversal then opens the direct path between the two `127.0.0.1` sockets, which neither end's set holds.
/// A watchdog closes the link within 5 s, at least one end's record names the direct address it moved to, and both
/// ends close as `path_left`. Without the watchdog the link moved to the direct path and stayed there.
#[cfg(any(target_os = "linux", target_os = "android"))]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn path_3__a_link_that_moves_off_its_set_is_closed_at_both_ends() {
    let (_receiver, _dialler, forwarder, outbound, inbound) = forwarded(OTHER).await;
    let started = (
        outbound.path().unwrap().remote.clone(),
        inbound.path().unwrap().remote.clone(),
    );
    assert_eq!(
        started,
        (
            TransportAddr::Ip(forwarder.front),
            TransportAddr::Ip(forwarder.back)
        )
    );
    let both = async { tokio::join!(closed(outbound.events()), closed(inbound.events())) };
    let (dialler_close, receiver_close) = tokio::time::timeout(WATCHDOG_BOUND, both)
        .await
        .expect("no watchdog closed the link within its bound");
    assert_eq!(
        (cause(&dialler_close), cause(&receiver_close)),
        (Ok(IoCause::PathLeft), Ok(IoCause::PathLeft))
    );
    let direct = |left: Option<&TransportAddr>| matches!(left, Some(TransportAddr::Ip(address)) if address.ip() == LOCALHOST.ip());
    assert!(
        direct(outbound.path().unwrap().left()) || direct(inbound.path().unwrap().left()),
        "neither end recorded the direct address: {:?} {:?}",
        outbound.path(),
        inbound.path()
    );
}

/// A move inside the set leaves the link up. With the forwarder on `127.0.0.1`, the direct path that NAT traversal
/// opens is inside both sets: the case waits until the dialler has selected it, so a run in which it never opens
/// fails rather than passing, and then finds the link open, a frame sent before the move and one after it whole at
/// the receiver, no address recorded as left at either end, each end's start address unchanged, and the dialler's
/// record counting the admitted opening and selection; then each end's close returns within the suite's bound. A
/// watchdog that closed on every later opening closed this link, and one that outlived its link, holding the connection
/// open, held the close, which joins every task of the link.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn path_3__a_move_inside_the_set_keeps_the_link() {
    let (receiver, dialler, forwarder, outbound, inbound) = forwarded(LOCALHOST.ip()).await;
    let before = frame(4_096, 0x51);
    within(send(&outbound, Priority::Decode, &before).await.written())
        .await
        .unwrap();
    let direct = bound(&receiver).to_string();
    let receiver_id = receiver.local_address().id;
    within(async {
        loop {
            let moved = outbound.path().unwrap().selected() >= 1;
            let used = dialler
                .remote_paths(receiver_id)
                .await
                .iter()
                .any(|known| known.active && known.address == direct);
            if moved && used {
                return;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    })
    .await;
    let after = frame(4_096, 0x52);
    within(send(&outbound, Priority::Decode, &after).await.written())
        .await
        .unwrap();
    for sent in [&before, &after] {
        let arrived = within(inbound.receive()).await.unwrap();
        assert_eq!(arrived.bytes(), sent.as_slice());
    }
    let (out_path, in_path) = (outbound.path().unwrap(), inbound.path().unwrap());
    assert_eq!(*outbound.events().borrow(), LinkState::Open);
    assert_eq!((out_path.left(), in_path.left()), (None, None));
    assert_eq!(
        (&out_path.remote, &in_path.remote),
        (
            &TransportAddr::Ip(forwarder.front),
            &TransportAddr::Ip(forwarder.back)
        )
    );
    assert!(
        out_path.opened() >= 1 && out_path.selected() >= 1,
        "{out_path:?}"
    );
    let closing = async {
        outbound.close().await;
        inbound.close().await;
    };
    tokio::time::timeout(PATIENCE, closing)
        .await
        .expect("a close waits on every task of its link, and a watchdog outlived its link");
}

/// A redial within Iroh's 60 s memory of a closed path's address can start there, and the dialler's start check
/// refuses it before any byte leaves. The first link through a forwarder on `127.0.0.2` moves to the direct path and
/// its watchdog closes it; the redial's first packet goes to the forwarder and to the direct address Iroh still knows,
/// the direct one answers first, and `open` fails with `PathOutsideManifest`. A dialler that checked nothing kept a
/// link on a pair no trace proved.
#[cfg(any(target_os = "linux", target_os = "android"))]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn path_2__a_dialler_refuses_a_link_whose_handshake_landed_off_its_dial_set() {
    let (receiver, dialler, forwarder, outbound, inbound) = forwarded(OTHER).await;
    let first = tokio::time::timeout(WATCHDOG_BOUND, closed(outbound.events()))
        .await
        .expect("no watchdog closed the first link within its bound");
    assert_eq!(cause(&first), Ok(IoCause::PathLeft));
    drop((outbound, inbound));
    let redial = within(dialler.open(&entry(&receiver, forwarder.front))).await;
    assert!(
        matches!(
            &redial,
            Err(Error::LinkRefused { fault: LinkFault::PathOutsideManifest, path, .. })
                if matches!(path.remote, TransportAddr::Ip(address) if address.ip() == LOCALHOST.ip())
        ),
        "{:?}",
        redial.map(|_outbound| "a redial kept")
    );
}
