//! The TLS adapter against peers it must refuse, each case beside a control the same endpoint takes: a dialler
//! pinned to another key, a client with no key, an unexpected key from the expected address, an address no entry
//! names, a connection after the link, TLS 1.2, a plaintext hello, a second dial's handshake, a stalled one, and two
//! handshakes that together outlast the hello timeout.

use std::net::{IpAddr, Ipv4Addr};
use std::time::Duration;

use pluralis_transport::tls::{TlsAddress, TlsEndpoint};
use pluralis_transport::wire::Hello;
use pluralis_transport::{
    CloseReason, Error, Incarnation, IoCause, LinkId, LinkState, PRODUCTION, Priority,
    RefusalReason, TLS_PRODUCTION, TransportConfig, TransportPort,
};
use rustls::AlertDescription;
use rustls::client::ClientConnection;
use rustls::pki_types::ServerName;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

use crate::support::{LOCALHOST, PATIENCE, QUIET, case, frame, send, tls_pair, within};
use crate::tls_peer::{ClientKey, RawKey, RawServer, client, dial, refused, verdict};

const LOOPBACK: IpAddr = IpAddr::V4(Ipv4Addr::LOCALHOST);

async fn bind() -> TlsEndpoint {
    TlsEndpoint::bind(LOCALHOST, PRODUCTION, TLS_PRODUCTION)
        .await
        .unwrap()
}

/// A link from `sender` to `receiver` opens, and a decode frame crosses it byte for byte: the control each refusal
/// runs beside.
async fn a_frame_crosses(sender: &TlsEndpoint, receiver: &TlsEndpoint) {
    let address = receiver.local_address();
    let (outbound, inbound) =
        within(async { tokio::join!(sender.open(&address), receiver.accept()) }).await;
    let (outbound, inbound) = (outbound.unwrap(), inbound.unwrap());
    let bytes = frame(4096, 0x5a);
    within(send(&outbound, Priority::Decode, &bytes).await.written())
        .await
        .unwrap();
    assert_eq!(within(inbound.receive()).await.unwrap().bytes(), bytes);
}

/// A dialler pinned to a key the listener doesn't hold fails its handshake with `WrongKey`, naming the key it was
/// shown and the one it expected, and the listener reads no hello and no frame; the same dialler pinned to the
/// listener's key then links. A dialler that only checked the address would send its frames to whichever stage
/// answered there.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn tls_1__a_dialler_pinned_to_another_key_refuses_the_link_before_any_byte() {
    let (sender, receiver) = tls_pair(PRODUCTION).await;
    let other = RawKey::new();
    let pinned = TlsAddress {
        key: other.public,
        address: receiver.local_address().address,
    };

    let opened = within(sender.open(&pinned)).await;

    let (presented, expected) = match opened {
        Err(Error::WrongKey {
            presented,
            expected,
            ..
        }) => (presented, expected),
        Err(other) => panic!("a dialler pinned to another key failed as {other:?}"),
        Ok(_) => panic!("a dialler pinned to another key opened a link"),
    };
    assert_eq!(
        (presented, expected),
        (Some(receiver.local_address().key), other.public)
    );
    assert!(
        tokio::time::timeout(QUIET, receiver.accept())
            .await
            .is_err(),
        "the listener took a link from a refused handshake"
    );
    a_frame_crosses(&sender, &receiver).await;
}

/// A client that offers raw keys and presents none is refused with `certificate_required` and counted as
/// `handshake_failed`, and no link forms; the same client with the expected key is taken. A server that went on
/// without a client key would serve any node that reached its port.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn tls_2__a_client_that_presents_no_key_is_refused() {
    let receiver = bind().await;
    let key = RawKey::new();
    receiver.expect(&key.on_localhost()).unwrap();
    let to = receiver.local_address().address;

    let keyless =
        verdict(dial(client(&[&rustls::version::TLS13], &ClientKey::Empty), to).await).await;
    let keyed = verdict(
        dial(
            client(&[&rustls::version::TLS13], &ClientKey::Key(&key)),
            to,
        )
        .await,
    )
    .await;

    assert_eq!(
        keyless,
        Some(rustls::Error::AlertReceived(
            AlertDescription::CertificateRequired
        ))
    );
    assert_eq!(keyed, None, "the expected key was refused");
    refused(&receiver, RefusalReason::HandshakeFailed, LOOPBACK, 1).await;
    assert!(
        tokio::time::timeout(QUIET, receiver.accept())
            .await
            .is_err()
    );
}

/// An endpoint with its own key dials a stage from the predecessor's address before the predecessor does. The
/// stage's verifier refuses its key as `unexpected_peer`, the stranger's link closes as `key_refused`, the stage
/// takes no link from it, and the predecessor's frame then crosses. An acceptor that pinned the address alone would
/// hand the stranger the predecessor's place in the ring (PEER-2's TLS case, at the transport).
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn tls_3__an_unexpected_key_from_the_expected_address_is_refused_in_the_handshake() {
    let (sender, receiver) = tls_pair(PRODUCTION).await;
    let stranger = bind().await;

    let outbound = within(stranger.open(&receiver.local_address()))
        .await
        .expect("a TLS 1.3 client finishes before the server judges its key");
    let mut events = outbound.events();
    let closed = within(events.wait_for(|state| matches!(state, LinkState::Closed(_))))
        .await
        .unwrap()
        .clone();

    assert!(
        matches!(
            closed,
            LinkState::Closed(CloseReason::Io {
                cause: IoCause::KeyRefused,
                ..
            })
        ),
        "the stranger's link closed as {closed:?}"
    );
    refused(&receiver, RefusalReason::UnexpectedPeer, LOOPBACK, 1).await;
    assert!(
        tokio::time::timeout(QUIET, receiver.accept())
            .await
            .is_err()
    );
    a_frame_crosses(&sender, &receiver).await;
}

/// Connections from addresses no expected entry names: one waiting in the kernel's queue from before the expect,
/// which the acceptor takes nothing from until the expect, and one after it; each is closed before any handshake and
/// counted as `address_refused` from its own address, and the predecessor at its own address then links. An address
/// check that never ran would let any host spend the acceptor's handshake places. Linux alone configures 127.0.0.2
/// and 127.0.0.3 on its loopback.
#[cfg(target_os = "linux")]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn tls_4__connections_from_an_address_no_entry_names_are_closed_before_a_handshake() {
    let on = |last: u8| {
        let ip = IpAddr::V4(Ipv4Addr::new(127, 0, 0, last));
        TlsEndpoint::bind(std::net::SocketAddr::new(ip, 0), PRODUCTION, TLS_PRODUCTION)
    };
    let receiver = on(1).await.unwrap();
    let sender = on(2).await.unwrap();
    let stranger = on(3).await.unwrap();
    let stranger_ip = stranger.local_address().address.ip();

    let to = receiver.local_address();
    let (early, ()) = within(async {
        tokio::join!(stranger.open(&to), async {
            tokio::time::sleep(QUIET).await;
            assert!(
                receiver.refusals().is_empty(),
                "the acceptor ran before the expect"
            );
            receiver.expect(&sender.local_address()).unwrap();
        })
    })
    .await;
    let late = within(stranger.open(&to)).await;

    let (early, late) = (early.map(|_link| "a link"), late.map(|_link| "a link"));
    let (Err(Error::Connect(_)), Err(Error::Connect(_))) = (&early, &late) else {
        panic!("a stranger's connection gave {early:?} and {late:?}");
    };
    refused(&receiver, RefusalReason::AddressRefused, stranger_ip, 2).await;
    assert!(
        receiver
            .refusals()
            .iter()
            .all(|refusal| refusal.reason == RefusalReason::AddressRefused),
        "a stranger's connection reached a handshake: {:?}",
        receiver.refusals()
    );
    a_frame_crosses(&sender, &receiver).await;
}

/// Once every expected link has paired the listener is gone: a connection from the predecessor's address is refused
/// by the kernel, no handshake runs and none is counted, and a further expect is refused by name. A listener left
/// open would keep running handshakes on the threads that seal and open every frame.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn tls_5__a_connection_after_the_link_meets_a_closed_port() {
    let (sender, receiver) = tls_pair(PRODUCTION).await;
    a_frame_crosses(&sender, &receiver).await;

    let connected = TcpStream::connect(receiver.local_address().address).await;

    assert_eq!(
        connected.map(drop).map_err(|error| error.kind()),
        Err(std::io::ErrorKind::ConnectionRefused)
    );
    assert_eq!(receiver.refusals(), []);
    let Err(Error::Connect(detail)) = receiver.expect(&RawKey::new().on_localhost()) else {
        panic!("an expect after the listener closed was taken");
    };
    assert!(detail.contains("paired"), "{detail:?}");
}

/// A client that offers TLS 1.2 alone is refused and counted as `handshake_failed`, and no link forms; the same
/// client offering TLS 1.3 with the expected key is taken. A server that negotiated down would serve a handshake
/// whose transcript isn't bound to both sides' keys.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn tls_6__a_client_offering_tls_1_2_alone_is_refused() {
    let receiver = bind().await;
    let key = RawKey::new();
    receiver.expect(&key.on_localhost()).unwrap();
    let to = receiver.local_address().address;

    let old = verdict(
        dial(
            client(&[&rustls::version::TLS12], &ClientKey::Key(&key)),
            to,
        )
        .await,
    )
    .await;
    let current = verdict(
        dial(
            client(&[&rustls::version::TLS13], &ClientKey::Key(&key)),
            to,
        )
        .await,
    )
    .await;

    assert!(old.is_some(), "a TLS 1.2 client was taken");
    assert_eq!(current, None, "the TLS 1.3 control was refused");
    refused(&receiver, RefusalReason::HandshakeFailed, LOOPBACK, 1).await;
    assert!(
        tokio::time::timeout(QUIET, receiver.accept())
            .await
            .is_err()
    );
}

/// A raw TCP client that sends a plain link hello, as the TCP adapter's dialler does, is refused and counted as
/// `handshake_failed`, and no link forms, while a TLS dialler then links. An acceptor that read a hello outside TLS
/// would take a link no handshake authenticated.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn tls_7__a_plaintext_hello_is_refused() {
    let (sender, receiver) = tls_pair(PRODUCTION).await;
    let mut plain = TcpStream::connect(receiver.local_address().address)
        .await
        .unwrap();
    let hello = Hello {
        priority: Priority::Decode,
        incarnation: Incarnation(1),
        link: LinkId(7),
    };

    plain.write_all(&hello.encode()).await.unwrap();

    refused(&receiver, RefusalReason::HandshakeFailed, LOOPBACK, 1).await;
    assert!(
        tokio::time::timeout(QUIET, receiver.accept())
            .await
            .is_err()
    );
    a_frame_crosses(&sender, &receiver).await;
}

/// A client that keeps its sessions dials twice: the server sends no ticket after the first handshake, and the
/// second runs a full handshake. A server with tickets or 0-RTT left on would let a recorded first flight replay.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn tls_8__a_second_dial_runs_a_full_handshake_and_no_ticket_is_sent() {
    let receiver = bind().await;
    let key = RawKey::new();
    receiver.expect(&key.on_localhost()).unwrap();
    let to = receiver.local_address().address;
    let config = client(&[&rustls::version::TLS13], &ClientKey::Key(&key));

    let mut first = dial(config.clone(), to).await.unwrap();
    let quiet = tokio::time::timeout(QUIET, first.read(&mut [0_u8; 1])).await;
    let second = dial(config, to).await.unwrap();

    assert!(quiet.is_err(), "the server wrote after its handshake");
    assert_eq!(first.get_ref().1.tls13_tickets_received(), 0);
    assert_eq!(
        second.get_ref().1.handshake_kind(),
        Some(rustls::HandshakeKind::Full)
    );
}

/// A client from the predecessor's address sends its `ClientHello` and stops. The predecessor's link opens while it
/// stalls, and the stalled connection is closed at the hello deadline, not before and not long after. A stall that
/// held the acceptor would keep the ring from forming; the second expected key keeps the acceptor, and so the
/// stalled connection, alive past the predecessor's link.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn tls_9__a_stalled_handshake_delays_no_link_and_closes_at_the_hello_deadline() {
    let (sender, receiver) = tls_pair(PRODUCTION).await;
    receiver.expect(&RawKey::new().on_localhost()).unwrap();
    let mut hello = Vec::new();
    let mut connection = ClientConnection::new(
        std::sync::Arc::new(client(&[&rustls::version::TLS13], &ClientKey::Empty)),
        ServerName::IpAddress(LOOPBACK.into()),
    )
    .unwrap();
    connection.write_tls(&mut hello).unwrap();
    let started = tokio::time::Instant::now();
    let mut stalled = TcpStream::connect(receiver.local_address().address)
        .await
        .unwrap();
    stalled.write_all(&hello).await.unwrap();

    a_frame_crosses(&sender, &receiver).await;
    let linked = started.elapsed();
    let mut discarded = vec![0_u8; 16_384];
    while tokio::time::timeout(PATIENCE, stalled.read(&mut discarded))
        .await
        .expect("the stalled connection outlived the suite's bound")
        .is_ok_and(|count| count > 0)
    {}
    let closed = started.elapsed();

    let deadline = PRODUCTION.hello_timeout.value;
    assert!(
        linked < deadline,
        "the link took {linked:?}, behind the stall"
    );
    assert!(
        closed >= deadline && closed < deadline + Duration::from_secs(1),
        "the stalled connection closed after {closed:?}, not at the {deadline:?} hello deadline"
    );
}

/// A dialler's two handshakes and its hellos share one hello timeout: a receiver that takes each handshake 0.6 s after
/// its connection arrives, inside a 1 s hello timeout each and past it together, fails the open at the timeout, which
/// the error names. A dialler that gave each connection a timeout of its own opened that link after 1.2 s, its decode
/// hello later than the acceptor reads it, since the acceptor's wait began at the decode connection's accept.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn tls_20__a_dialler_opens_its_link_within_one_hello_timeout_or_fails() {
    let hello_timeout = Duration::from_secs(1);
    let config = TransportConfig {
        hello_timeout: case(hello_timeout),
        ..PRODUCTION
    };
    let server = RawServer::bind().await;
    let sender = TlsEndpoint::bind(LOCALHOST, config, TLS_PRODUCTION)
        .await
        .unwrap();
    let address = server.address();
    let opening = tokio::time::Instant::now();
    let ((opened, after), _handshakes) = within(async {
        tokio::join!(
            async { (sender.open(&address).await, opening.elapsed()) },
            server.handshake_each_after(Duration::from_millis(600)),
        )
    })
    .await;

    assert!(
        matches!(&opened, Err(Error::Connect(detail)) if detail.contains("hello timeout")),
        "the open ended {:?} after {after:?}",
        opened.as_ref().err()
    );
    assert!(
        after >= hello_timeout && after < hello_timeout + QUIET,
        "the open failed {after:?} after it began"
    );
}
