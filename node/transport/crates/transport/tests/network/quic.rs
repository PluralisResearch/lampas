//! The QUIC adapter against a real Iroh peer. The cases cover the address an endpoint offers, the streams and
//! datagrams a peer is allowed in either role, a peer that stops reading its credit streams, and one that falls silent
//! inside a frame.

use std::time::Duration;

use iroh::endpoint::{ConnectionError, VarInt};
use pluralis_transport::config::Pacing;
use pluralis_transport::quic::{QuicAddress, QuicEndpoint};
use pluralis_transport::wire::{HELLO_LEN, Hello, encode_credit};
use pluralis_transport::{
    CloseReason, Error, IoCause, PRODUCTION, Priority, QUIC_PRODUCTION, TransportPort,
};
use pluralis_transport::{EndpointState, Incarnation, LinkId, QuicSettings, TransportConfig};
use tokio::task::JoinSet;

use crate::support::{Forwarder, LOCALHOST, QUIET, case, frame, send, within};

/// units: bytes; a V4 Pro decode frame at K = 5, 345,289 B, less the 14-byte prefix and the 32-byte header
const DECODE_PAYLOAD: u32 = 345_243;

/// A frame sent after small frames leaves at the rate of the frames before them, never at the small frames' rate.
/// The dialler sits on `::1` and the receiver on `127.0.0.1`, joined by a forwarder that delays each direction 20 ms,
/// so the link has a 40 ms round trip and no direct path to move to, and it renews BBR's application-limited marker
/// with no burst limit (`Pacing::AppLimited`), so BBR's own pacing sets each frame's time. Eight 345,289 B decode
/// frames warm the link, thirty 1 KiB frames follow, each sent 50 ms after the last arrived, and the next 345,289 B
/// frame reaches the receiver within 500 ms of its send, where BBR's startup rate takes about 30 ms. In noq-proto
/// 1.4.0 every other small frame counted as a sample of the path's rate (noq #852), since an acknowledgement that
/// cleared BBR's application-limited marker didn't set it again. A few of them ended startup and replaced the
/// estimate with a small frame's rate, about 0.3 Mbit/s, and the frame was paced at it: 1.9 to 5.3 s on the
/// benchmark's 33.5 ms paths.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn iroh_11__a_frame_after_small_frames_is_not_paced_at_their_rate() {
    const DELAY: Duration = Duration::from_millis(20);
    const BETWEEN: Duration = Duration::from_millis(50);
    const AT_THE_FRAMES_RATE: Duration = Duration::from_millis(500);
    let settings = QuicSettings {
        pacing: case(Pacing::AppLimited),
        ..QUIC_PRODUCTION
    };
    let ipv6_loopback = std::net::SocketAddr::from((std::net::Ipv6Addr::LOCALHOST, 0));
    let receiver = QuicEndpoint::bind(LOCALHOST, PRODUCTION, settings)
        .await
        .unwrap();
    let dialler = QuicEndpoint::bind(ipv6_loopback, PRODUCTION, settings)
        .await
        .unwrap();
    let forwarder = Forwarder::between(
        ipv6_loopback.ip(),
        LOCALHOST.ip(),
        receiver.local_address().addresses[0],
        DELAY,
    )
    .await;
    receiver
        .expect(&QuicAddress {
            id: dialler.local_address().id,
            addresses: vec![forwarder.back],
        })
        .unwrap();
    let through_forwarder = QuicAddress {
        id: receiver.local_address().id,
        addresses: vec![forwarder.front],
    };
    let (inbound, outbound) =
        within(async { tokio::join!(receiver.accept(), dialler.open(&through_forwarder)) }).await;
    let (inbound, outbound) = (inbound.unwrap(), outbound.unwrap());
    let (large, small) = (frame(DECODE_PAYLOAD, 0x4b), frame(1_024, 0x4c));
    for _warm in 0..8 {
        let _written = send(&outbound, Priority::Decode, &large).await;
        let arrived = within(inbound.receive()).await.unwrap();
        assert!(
            arrived.bytes() == large.as_slice(),
            "a warm frame arrived with other bytes"
        );
    }
    for _small in 0..30 {
        let _written = send(&outbound, Priority::Decode, &small).await;
        let arrived = within(inbound.receive()).await.unwrap();
        assert!(
            arrived.bytes() == small.as_slice(),
            "a small frame arrived with other bytes"
        );
        tokio::time::sleep(BETWEEN).await;
    }
    let started = tokio::time::Instant::now();
    let _written = send(&outbound, Priority::Decode, &large).await;
    let arrived = within(inbound.receive()).await.unwrap();
    let took = started.elapsed();
    assert!(
        arrived.bytes() == large.as_slice(),
        "the frame after the small ones arrived with other bytes"
    );
    assert!(
        took < AT_THE_FRAMES_RATE,
        "the frame after the small ones took {took:?}, so it was paced at their rate; BBR's startup rate takes \
         about 30 ms on this 40 ms round trip"
    );
}

/// A QUIC endpoint bound to one interface address offers its peers exactly that address. Iroh's builder starts with
/// an IPv4 and an IPv6 socket on the unspecified address and binding one address drops only the default of its own
/// family, so an endpoint bound on `127.0.0.1` kept a `[::]` socket, which offers every IPv6 address of the machine
/// to NAT traversal and lets a link leave the address pair its route trace proved. The case first binds a `[::]`
/// socket of its own, so a host without IPv6, where Iroh's IPv6 default could not bind either, fails the case rather
/// than passing it.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn iroh_10__an_endpoint_offers_only_the_address_it_is_bound_to() {
    let _ipv6 = tokio::net::UdpSocket::bind("[::]:0")
        .await
        .expect("this host binds no IPv6 socket, so the case cannot tell one socket from two");
    let endpoint = QuicEndpoint::bind(LOCALHOST, PRODUCTION, QUIC_PRODUCTION)
        .await
        .unwrap();
    let addresses = endpoint.local_address().addresses;
    assert!(
        matches!(addresses.as_slice(), [only] if only.ip() == LOCALHOST.ip() && only.port() != 0),
        "{addresses:?}"
    );
}

/// A real Iroh peer that completes a link's two streams gets no allowance for a third bidirectional stream, for a
/// unidirectional one or for datagrams, so it cannot park data in the receiver's QUIC buffers outside the frame pools
/// and their credits; the link's own frames still flow. noq's defaults allow 100 unidirectional streams, each with the
/// 8 MiB stream window, and a datagram buffer.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn iroh_2__a_peer_gets_no_allowance_beyond_the_two_link_streams() {
    let receiver = QuicEndpoint::bind(LOCALHOST, PRODUCTION, QUIC_PRODUCTION)
        .await
        .unwrap();
    let address = receiver.local_address();
    let peer = iroh::endpoint::Builder::empty()
        .preset(iroh::endpoint::presets::Minimal)
        .bind_addr(LOCALHOST)
        .unwrap()
        .bind()
        .await
        .unwrap();
    let target = iroh::EndpointAddr::new(address.id).with_ip_addr(address.addresses[0]);
    let connection = within(peer.connect(target, QUIC_PRODUCTION.alpn.value))
        .await
        .unwrap();
    let (mut decode, _decode_credits) = within(connection.open_bi()).await.unwrap();
    let (mut prefill, _prefill_credits) = within(connection.open_bi()).await.unwrap();
    for (stream, priority) in [
        (&mut decode, Priority::Decode),
        (&mut prefill, Priority::Prefill),
    ] {
        let hello = Hello {
            priority,
            incarnation: Incarnation(7),
            link: LinkId(7),
        };
        stream.write_all(&hello.encode()).await.unwrap();
    }
    let inbound = within(receiver.accept()).await.unwrap();
    assert!(
        tokio::time::timeout(QUIET, connection.open_bi())
            .await
            .is_err(),
        "the peer was allowed a third bidirectional stream"
    );
    assert!(
        tokio::time::timeout(QUIET, connection.open_uni())
            .await
            .is_err(),
        "the peer was allowed a unidirectional stream"
    );
    assert_eq!(connection.max_datagram_size(), None);
    decode.write_all(&frame(64, 0x42)).await.unwrap();
    assert_eq!(
        within(inbound.receive()).await.unwrap().bytes(),
        frame(64, 0x42).as_slice()
    );
}

/// A closing peer stops reading its credit streams as it ends its frame streams, so a grant the
/// receiver writes after that stop fails. The stop ends only the grants. A frame sent after the
/// failed grants is still delivered, and the link closes as the peer's once both frame streams have
/// ended. A receiver that closed the link on the failed grant read the peer's close as an I/O
/// fault, or as the peer's at once, and stopped reading the frames the peer still sent.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn lifetime_10__a_stopped_credit_stream_ends_only_its_grants() {
    let receiver = QuicEndpoint::bind(LOCALHOST, PRODUCTION, QUIC_PRODUCTION)
        .await
        .unwrap();
    let address = receiver.local_address();
    let peer = iroh::endpoint::Builder::empty()
        .preset(iroh::endpoint::presets::Minimal)
        .bind_addr(LOCALHOST)
        .unwrap()
        .bind()
        .await
        .unwrap();
    let target = iroh::EndpointAddr::new(address.id).with_ip_addr(address.addresses[0]);
    let connection = within(peer.connect(target, QUIC_PRODUCTION.alpn.value))
        .await
        .unwrap();
    let (mut decode, mut decode_credits) = within(connection.open_bi()).await.unwrap();
    let (mut prefill, mut prefill_credits) = within(connection.open_bi()).await.unwrap();
    for (stream, priority) in [
        (&mut decode, Priority::Decode),
        (&mut prefill, Priority::Prefill),
    ] {
        let hello = Hello {
            priority,
            incarnation: Incarnation(10),
            link: LinkId(10),
        };
        stream.write_all(&hello.encode()).await.unwrap();
    }
    for credits in [&mut decode_credits, &mut prefill_credits] {
        credits.stop(iroh::endpoint::VarInt::from_u32(0)).unwrap();
    }
    // why: the receiver's connection takes the stops before the link is accepted, so its first grants meet them
    tokio::time::sleep(QUIET).await;
    let inbound = within(receiver.accept()).await.unwrap();
    tokio::time::sleep(QUIET).await;
    decode.write_all(&frame(64, 0x41)).await.unwrap();
    let arrived = within(inbound.receive()).await.unwrap();
    assert_eq!(arrived.bytes(), frame(64, 0x41).as_slice());
    decode.finish().unwrap();
    prefill.finish().unwrap();
    let ended = within(inbound.receive()).await;
    assert!(
        matches!(ended, Err(Error::Closed(CloseReason::Peer))),
        "{ended:?}"
    );
}

/// A sender that closes its link reads its credit streams to their ends. A real Iroh receiver that
/// ends its credit streams 200 ms after reading both frame streams to their ends finds the
/// connection still open and neither credit stream stopped. A sender that dropped its credit
/// streams at the close stopped them, so the receiver's grants after the close failed. It also
/// closed its connection once its frame streams were acknowledged, so the frames still in flight
/// reached the receiver only through noq's undocumented delivery of data received before a close.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn iroh_7__a_closing_sender_reads_its_credit_streams_to_their_ends() {
    let sender = QuicEndpoint::bind(LOCALHOST, PRODUCTION, QUIC_PRODUCTION)
        .await
        .unwrap();
    let peer = iroh::endpoint::Builder::empty()
        .preset(iroh::endpoint::presets::Minimal)
        .alpns(vec![QUIC_PRODUCTION.alpn.value.to_vec()])
        .bind_addr(LOCALHOST)
        .unwrap()
        .bind()
        .await
        .unwrap();
    let address = QuicAddress {
        id: peer.id(),
        addresses: peer.bound_sockets(),
    };
    let accepted = async {
        peer.accept()
            .await
            .unwrap()
            .accept()
            .unwrap()
            .await
            .unwrap()
    };
    let (outbound, connection) =
        within(async { tokio::join!(sender.open(&address), accepted) }).await;
    let outbound = outbound.unwrap();
    let mut streams = Vec::new();
    for _ in Priority::ALL {
        let (grants, mut frames) = within(connection.accept_bi()).await.unwrap();
        let mut hello = [0_u8; HELLO_LEN];
        within(frames.read_exact(&mut hello)).await.unwrap();
        streams.push((Hello::decode(hello).unwrap().priority, grants, frames));
    }
    streams.sort_by_key(|(priority, ..)| *priority != Priority::Decode);
    let mut streams = streams.into_iter();
    let (_, mut decode_grants, mut decode_frames) = streams.next().unwrap();
    let (_, mut prefill_grants, mut prefill_frames) = streams.next().unwrap();
    let stopped = [decode_grants.stopped(), prefill_grants.stopped()];
    decode_grants.write_all(&encode_credit(1)).await.unwrap();
    let sent = frame(64, 0x47);
    within(send(&outbound, Priority::Decode, &sent).await.written())
        .await
        .unwrap();
    let receiving = async {
        let received = [
            decode_frames.read_to_end(usize::MAX).await.unwrap(),
            prefill_frames.read_to_end(usize::MAX).await.unwrap(),
        ];
        // why: a sender that waits for the credit streams' ends keeps its connection open however late they come, and
        // one that does not closes it as soon as its frame streams are acknowledged
        tokio::time::sleep(QUIET).await;
        let closed = connection.close_reason();
        // why: a receiver ends its credit streams once both frame streams have ended, as the transport's does
        decode_grants.finish().unwrap();
        prefill_grants.finish().unwrap();
        (received, closed)
    };
    let ((), (received, closed)) =
        within(async { tokio::join!(outbound.close(), receiving) }).await;
    assert_eq!(received, [sent, Vec::new()]);
    assert!(
        closed.is_none(),
        "the sender closed its connection before its credit streams ended: {closed:?}"
    );
    for (priority, stop) in Priority::ALL.into_iter().zip(stopped) {
        let outcome = within(stop).await;
        assert!(
            !matches!(outcome, Ok(Some(_))),
            "the sender stopped its {priority:?} credit stream: {outcome:?}"
        );
    }
}

/// A real Iroh peer that a link dials gets no allowance toward the dialler for a bidirectional stream, for a
/// unidirectional one or for datagrams, so it cannot park data in the dialler's QUIC buffers outside the frame pools;
/// the link's own frames still flow. One transport configuration for both roles gave the dialled peer the accepting
/// side's allowance of two bidirectional streams.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn iroh_3__a_dialled_peer_gets_no_stream_allowance_toward_the_dialler() {
    let sender = QuicEndpoint::bind(LOCALHOST, PRODUCTION, QUIC_PRODUCTION)
        .await
        .unwrap();
    let peer = iroh::endpoint::Builder::empty()
        .preset(iroh::endpoint::presets::Minimal)
        .alpns(vec![QUIC_PRODUCTION.alpn.value.to_vec()])
        .bind_addr(LOCALHOST)
        .unwrap()
        .bind()
        .await
        .unwrap();
    let address = QuicAddress {
        id: peer.id(),
        addresses: peer.bound_sockets(),
    };
    let accepted = async {
        peer.accept()
            .await
            .unwrap()
            .accept()
            .unwrap()
            .await
            .unwrap()
    };
    let (outbound, connection) =
        within(async { tokio::join!(sender.open(&address), accepted) }).await;
    let outbound = outbound.unwrap();
    let (mut grants, mut frames) = within(connection.accept_bi()).await.unwrap();
    let mut hello = [0_u8; HELLO_LEN];
    within(frames.read_exact(&mut hello)).await.unwrap();
    assert_eq!(Hello::decode(hello).unwrap().priority, Priority::Decode);
    assert!(
        tokio::time::timeout(QUIET, connection.open_bi())
            .await
            .is_err(),
        "the dialled peer was allowed a bidirectional stream"
    );
    assert!(
        tokio::time::timeout(QUIET, connection.open_uni())
            .await
            .is_err(),
        "the dialled peer was allowed a unidirectional stream"
    );
    assert_eq!(connection.max_datagram_size(), None);
    grants.write_all(&encode_credit(1)).await.unwrap();
    let mut ticket = send(&outbound, Priority::Decode, &frame(64, 0x43)).await;
    within(ticket.written()).await.unwrap();
    let mut arrived = vec![0_u8; frame(64, 0x43).len()];
    within(frames.read_exact(&mut arrived)).await.unwrap();
    assert_eq!(arrived, frame(64, 0x43));
}

/// A real Iroh peer whose link waits for `accept` can send no more than its two hellos. A 64 KiB
/// frame written on its decode stream before `accept` takes the link stays blocked in QUIC flow
/// control, and once `accept` takes the link, the same write completes and the frame arrives whole.
/// Anyone can complete an Iroh handshake, and a link started before `accept` took it granted its
/// credit and let its peer park the production window, 16 MiB, in noq's buffers and its frame
/// pools, for each of up to 129 waiting connections.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn iroh_4__a_link_waiting_for_accept_takes_no_more_than_its_hellos() {
    let receiver = QuicEndpoint::bind(LOCALHOST, PRODUCTION, QUIC_PRODUCTION)
        .await
        .unwrap();
    let address = receiver.local_address();
    let peer = iroh::endpoint::Builder::empty()
        .preset(iroh::endpoint::presets::Minimal)
        .bind_addr(LOCALHOST)
        .unwrap()
        .bind()
        .await
        .unwrap();
    let target = iroh::EndpointAddr::new(address.id).with_ip_addr(address.addresses[0]);
    let connection = within(peer.connect(target, QUIC_PRODUCTION.alpn.value))
        .await
        .unwrap();
    let (mut decode, _decode_credits) = within(connection.open_bi()).await.unwrap();
    let (mut prefill, _prefill_credits) = within(connection.open_bi()).await.unwrap();
    for (stream, priority) in [
        (&mut decode, Priority::Decode),
        (&mut prefill, Priority::Prefill),
    ] {
        let hello = Hello {
            priority,
            incarnation: Incarnation(9),
            link: LinkId(9),
        };
        within(stream.write_all(&hello.encode())).await.unwrap();
    }
    let large = frame(65_536, 0x44);
    let mut writing = std::pin::pin!(decode.write_all(&large));
    assert!(
        tokio::time::timeout(QUIET, &mut writing).await.is_err(),
        "a link nobody accepted took a 64 KiB frame"
    );
    let inbound = within(receiver.accept()).await.unwrap();
    within(writing).await.unwrap();
    assert_eq!(
        within(inbound.receive()).await.unwrap().bytes(),
        large.as_slice()
    );
}

/// A link that completes while the accept queue already holds the backlog's links is refused with a
/// named close, so the acceptor never waits on `accept`. With a backlog of 1 and one link waiting,
/// a raw Iroh peer's link is closed with code 1 and the reason "the accept queue is full". The
/// endpoint still reads as accepting, and once the waiting link is taken, another link is accepted.
/// An acceptor that waited for room held the peer's link open, and collected no other handshake
/// meanwhile, a panicked one included.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn iroh_6__a_link_past_the_accept_backlog_is_refused_with_a_named_close() {
    let config = TransportConfig {
        accept_backlog: case(1),
        ..PRODUCTION
    };
    let receiver = QuicEndpoint::bind(LOCALHOST, config, QUIC_PRODUCTION)
        .await
        .unwrap();
    let address = receiver.local_address();
    let sender = QuicEndpoint::bind(LOCALHOST, PRODUCTION, QUIC_PRODUCTION)
        .await
        .unwrap();
    let _waiting = within(sender.open(&address)).await.unwrap();
    // why: the waiting link's hellos are read before the peer's link completes, so it is the one queued
    tokio::time::sleep(QUIET).await;
    let peer = iroh::endpoint::Builder::empty()
        .preset(iroh::endpoint::presets::Minimal)
        .bind_addr(LOCALHOST)
        .unwrap()
        .bind()
        .await
        .unwrap();
    let target = iroh::EndpointAddr::new(address.id).with_ip_addr(address.addresses[0]);
    let connection = within(peer.connect(target, QUIC_PRODUCTION.alpn.value))
        .await
        .unwrap();
    let (mut decode, _decode_credits) = within(connection.open_bi()).await.unwrap();
    let (mut prefill, _prefill_credits) = within(connection.open_bi()).await.unwrap();
    for (stream, priority) in [
        (&mut decode, Priority::Decode),
        (&mut prefill, Priority::Prefill),
    ] {
        let hello = Hello {
            priority,
            incarnation: Incarnation(11),
            link: LinkId(11),
        };
        within(stream.write_all(&hello.encode())).await.unwrap();
    }
    let closed = within(connection.closed()).await;
    assert!(
        matches!(&closed, ConnectionError::ApplicationClosed(close)
            if close.error_code == VarInt::from_u32(1) && close.reason.as_ref() == b"the accept queue is full"),
        "the refused link was not closed by name: {closed:?}"
    );
    assert_eq!(*receiver.events().borrow(), EndpointState::Accepting);
    within(receiver.accept()).await.unwrap();
    let (next, accepted) =
        within(async { tokio::join!(sender.open(&address), receiver.accept()) }).await;
    assert_eq!(next.unwrap().incarnation(), accepted.unwrap().incarnation());
}

/// A link whose reader falls a whole stream window behind keeps its connection, and the frame arrives whole once the
/// reader catches up. A raw Iroh peer fills the prefill stream's window, 8 MiB at the production settings and about
/// 5,800 packets, with one frame while the link's reader is held back and the endpoint's drivers take every packet;
/// the receiver acknowledges the frame and its end, and the reader then receives it. noq-proto 1.4.0 closed the
/// connection with "too many gaps in stream buffer" once 2,048 packets of one stream sat unread, though none was lost,
/// so a prefill frame lost its link whenever the receiving stage's runtime fell that far behind its socket.
#[test]
fn iroh_8__a_reader_thousands_of_packets_behind_keeps_its_link() {
    // why: the link's reader runs on a runtime of its own that nothing drives until the peer's frame is acknowledged,
    // so it is held back for certain while the endpoint's drivers on the other runtime take every packet
    let network = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap();
    let held = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let (receiver, _peer, connection, streams) = network.block_on(async {
        let receiver = QuicEndpoint::bind(LOCALHOST, PRODUCTION, QUIC_PRODUCTION)
            .await
            .unwrap();
        let address = receiver.local_address();
        let peer = iroh::endpoint::Builder::empty()
            .preset(iroh::endpoint::presets::Minimal)
            .bind_addr(LOCALHOST)
            .unwrap()
            .bind()
            .await
            .unwrap();
        let target = iroh::EndpointAddr::new(address.id).with_ip_addr(address.addresses[0]);
        let connection = within(peer.connect(target, QUIC_PRODUCTION.alpn.value))
            .await
            .unwrap();
        let mut streams = Vec::new();
        for priority in Priority::ALL {
            let (mut frames, credits) = within(connection.open_bi()).await.unwrap();
            let hello = Hello {
                priority,
                incarnation: Incarnation(12),
                link: LinkId(12),
            };
            within(frames.write_all(&hello.encode())).await.unwrap();
            streams.push((frames, credits));
        }
        (receiver, peer, connection, streams)
    });
    let inbound = held.block_on(within(receiver.accept())).unwrap();
    let mut streams = streams.into_iter();
    let _decode = streams.next().unwrap();
    let (mut prefill, _prefill_credits) = streams.next().unwrap();
    // units: bytes; the prefill stream's window less the hello it already carries, so the peer finishes the frame with
    // nothing read, and the frame's prefix and header are what a frame without payload holds
    let window = usize::try_from(QUIC_PRODUCTION.stream_receive_window.value).unwrap() - HELLO_LEN;
    let overhead = frame(0, 0x48).len();
    let lagged = frame(u32::try_from(window - overhead).unwrap(), 0x48);
    let acknowledged = network.block_on(async {
        within(prefill.write_all(&lagged)).await.unwrap();
        prefill.finish().unwrap();
        within(prefill.stopped()).await
    });
    let closed = connection.close_reason();
    let arrived = held.block_on(within(inbound.receive()));
    assert!(
        matches!(acknowledged, Ok(None)),
        "the receiver did not acknowledge the frame: {acknowledged:?}, {closed:?}"
    );
    assert_eq!(arrived.unwrap().bytes(), lagged.as_slice());
}

/// A peer that falls silent inside a frame on each stream, each frame's prefix and part of its body arrived and nothing
/// after, as one whose path drops the rest of a burst, has its link closed by the receiver's idle timeout, and the
/// close names its cause, timed out. The peer, a raw Iroh endpoint, runs on a runtime driven only until both of the
/// receiver's readers hold a frame's buffer, so from then on it sends no packet, keep-alive or close, and there is no
/// path to route around, as Iroh routes around a silent UDP shim. A reader that took any failure inside a frame body for
/// a protocol fault named such a close `protocol`, with no cause.
#[test]
fn close_1__a_link_whose_peer_falls_silent_inside_a_frame_closes_as_timed_out() {
    let network = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap();
    let silent = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let receiver = network
        .block_on(QuicEndpoint::bind(LOCALHOST, PRODUCTION, QUIC_PRODUCTION))
        .unwrap();
    let address = receiver.local_address();
    // why: the accepted link's tasks start on the runtime that calls `accept`, which must be the receiver's, while the
    // peer's runtime is driven until the accept returns, so the peer's hellos leave
    let mut accepting = JoinSet::new();
    accepting.spawn_on(
        async move {
            let inbound = receiver.accept().await;
            (receiver, inbound)
        },
        network.handle(),
    );
    let partial = frame(64, 0x49);
    let (_peer, _connection, _streams, _receiver, inbound) = silent.block_on(async {
        let peer = iroh::endpoint::Builder::empty()
            .preset(iroh::endpoint::presets::Minimal)
            .bind_addr(LOCALHOST)
            .unwrap()
            .bind()
            .await
            .unwrap();
        let target = iroh::EndpointAddr::new(address.id).with_ip_addr(address.addresses[0]);
        let connection = within(peer.connect(target, QUIC_PRODUCTION.alpn.value))
            .await
            .unwrap();
        let mut streams = Vec::new();
        for priority in Priority::ALL {
            let (mut frames, credits) = within(connection.open_bi()).await.unwrap();
            let hello = Hello {
                priority,
                incarnation: Incarnation(13),
                link: LinkId(13),
            };
            within(frames.write_all(&hello.encode())).await.unwrap();
            streams.push((frames, credits));
        }
        let (receiver, inbound) = within(accepting.join_next()).await.unwrap().unwrap();
        let inbound = inbound.unwrap();
        for (frames, _credits) in &mut streams {
            within(frames.write_all(&partial[..partial.len() / 2]))
                .await
                .unwrap();
        }
        // why: a reader takes a frame's buffer once its prefix is in, so with both buffers out each reader waits inside
        // a frame body, and the close comes through that read whichever reader sees it first
        within(async {
            while Priority::ALL
                .into_iter()
                .any(|priority| inbound.buffers_out(priority) == 0)
            {
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
        })
        .await;
        (peer, connection, streams, receiver, inbound)
    });
    let ended = network.block_on(within(inbound.receive()));
    assert!(
        matches!(
            &ended,
            Err(Error::Closed(CloseReason::Io {
                cause: IoCause::TimedOut,
                ..
            }))
        ),
        "{ended:?}"
    );
}

/// A path that loses every multi-datagram UDP send, the loss that closed a Flash ring's link at its start, emulated
/// here. Linux only: there a GSO send over loopback reaches a `UDP_GRO` socket whole, with its segment size, so a
/// relay can tell a batch from a single datagram.
#[cfg(any(target_os = "linux", target_os = "android"))]
mod batch_loss {
    use std::convert::Infallible;
    use std::io::{self, IoSliceMut};
    use std::net::SocketAddr;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use noq_udp::{RecvMeta, UdpSocketState};
    use pluralis_transport::quic::{QuicAddress, QuicEndpoint};
    use pluralis_transport::{PRODUCTION, Priority, QUIC_PRODUCTION, TransportPort};
    use tokio::io::Interest;
    use tokio::net::UdpSocket;

    use crate::support::{LOCALHOST, PATIENCE, frame, send};

    /// units: bytes; the most one receive returns, since a GSO send leaves the socket as one IP packet of at most
    /// 64 KiB
    const LARGEST_DELIVERY: usize = 1 << 16;

    /// units: bytes; a 262,650 B prefill frame, the size the failing ring's head forwarded, less the 14-byte prefix
    /// and the 32-byte header
    const PREFILL_PAYLOAD: u32 = 262_604;

    /// What the relay did with one direction's deliveries.
    #[derive(Debug, Default)]
    struct Counts {
        /// Single datagrams passed on.
        forwarded: AtomicUsize,
        /// Their bytes.
        forwarded_bytes: AtomicUsize,
        /// Deliveries of more than one datagram, lost.
        dropped: AtomicUsize,
        /// Their bytes.
        dropped_bytes: AtomicUsize,
    }

    /// The relay's counts, one per direction.
    #[derive(Debug, Default)]
    struct Directions {
        /// The dialler's deliveries, towards the target.
        from_dialler: Counts,
        /// The target's deliveries, towards the dialler.
        from_target: Counts,
    }

    /// A relay socket on the loopback interface. noq-udp turns `UDP_GRO` on, so a receive reports a delivery's
    /// segment size as `RecvMeta::stride`, and a delivery longer than its stride holds several datagrams.
    struct GroSocket {
        socket: UdpSocket,
        state: UdpSocketState,
    }

    impl GroSocket {
        async fn bind() -> io::Result<Self> {
            let socket = UdpSocket::bind(LOCALHOST).await?;
            let state = UdpSocketState::new((&socket).into())?;
            Ok(Self { socket, state })
        }

        async fn receive(&self, buffer: &mut [u8]) -> io::Result<RecvMeta> {
            loop {
                self.socket.readable().await?;
                let mut meta = [RecvMeta::default()];
                let received = self.socket.try_io(Interest::READABLE, || {
                    let mut slices = [IoSliceMut::new(&mut *buffer)];
                    self.state
                        .recv((&self.socket).into(), &mut slices, &mut meta)
                });
                match received {
                    Ok(_count) => {
                        let [meta] = meta;
                        return Ok(meta);
                    }
                    // why: readiness can be spurious; the next readable() waits for a datagram
                    Err(error) if error.kind() == io::ErrorKind::WouldBlock => {}
                    Err(error) => return Err(error),
                }
            }
        }
    }

    /// Sends a delivery of one datagram on to `to` from `socket`, and loses a delivery of several.
    async fn pass_on(
        socket: &UdpSocket,
        delivery: &[u8],
        meta: &RecvMeta,
        to: SocketAddr,
        counts: &Counts,
    ) -> io::Result<()> {
        if meta.len > meta.stride {
            counts.dropped.fetch_add(1, Ordering::Relaxed);
            counts.dropped_bytes.fetch_add(meta.len, Ordering::Relaxed);
        } else {
            socket
                .send_to(delivery.get(..meta.len).unwrap(), to)
                .await?;
            counts.forwarded.fetch_add(1, Ordering::Relaxed);
            counts
                .forwarded_bytes
                .fetch_add(meta.len, Ordering::Relaxed);
        }
        Ok(())
    }

    /// Relay between a dialler, which sends to `dialler_side`, and `target`, which `target_side` sends to. Only single
    /// datagrams cross it, in either direction, and a delivery of several is lost. Returns only on a socket error.
    async fn relay(
        dialler_side: &GroSocket,
        target_side: &GroSocket,
        target: SocketAddr,
        counts: &Directions,
    ) -> io::Result<Infallible> {
        let mut from_dialler = vec![0_u8; LARGEST_DELIVERY];
        let mut from_target = vec![0_u8; LARGEST_DELIVERY];
        let mut dialler = None;
        loop {
            tokio::select! {
                meta = dialler_side.receive(&mut from_dialler) => {
                    let meta = meta?;
                    dialler = Some(meta.addr);
                    pass_on(&target_side.socket, &from_dialler, &meta, target, &counts.from_dialler)
                        .await?;
                }
                meta = target_side.receive(&mut from_target) => {
                    let meta = meta?;
                    // why: the target only answers, so it never sends before the dialler's first delivery names it
                    let Some(dialler) = dialler else { continue };
                    pass_on(&dialler_side.socket, &from_target, &meta, dialler, &counts.from_target)
                        .await?;
                }
            }
        }
    }

    /// A link whose path loses every multi-datagram send, in either direction, still delivers its frames. The
    /// sender dials the receiver's id at a relay's address, and two 262,650 B prefill frames arrive whole within the
    /// suite's 10 s bound. Neither end hands its socket a batch, so the relay loses nothing. The relay must also have
    /// forwarded at least the frames' bytes, since Iroh's NAT traversal opens a direct path around it, and a link
    /// that moved to that path would pass without ever crossing the lossy one. With segmentation offload on, noq
    /// handed the socket up to 10 datagrams per send; the first was lost, every later send was a batch too, and the
    /// receiver heard nothing and closed the link at its 3 s idle timeout with no frame. The kernel must support
    /// `UDP_GRO` and GSO, or no send is a batch and the test would pass with offload on.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn iroh_9__a_path_that_loses_multi_datagram_sends_keeps_the_link() {
        let receiver = QuicEndpoint::bind(LOCALHOST, PRODUCTION, QUIC_PRODUCTION)
            .await
            .unwrap();
        let address = receiver.local_address();
        let (dialler_side, target_side) = (
            GroSocket::bind().await.unwrap(),
            GroSocket::bind().await.unwrap(),
        );
        assert!(
            dialler_side.state.gro_segments().get() > 1
                && dialler_side.state.max_gso_segments().get() > 1,
            "this kernel lacks UDP_GRO or UDP GSO, so IROH-9 would pass with segmentation offload on"
        );
        let through_relay = QuicAddress {
            id: address.id,
            addresses: vec![dialler_side.socket.local_addr().unwrap()],
        };
        let sender = QuicEndpoint::bind(LOCALHOST, PRODUCTION, QUIC_PRODUCTION)
            .await
            .unwrap();
        let counts = Directions::default();
        let frames = [frame(PREFILL_PAYLOAD, 0x49), frame(PREFILL_PAYLOAD, 0x4a)];
        let exchange = async {
            let (outbound, inbound) = tokio::join!(sender.open(&through_relay), receiver.accept());
            let (outbound, inbound) = (outbound?, inbound?);
            let mut arrived = Vec::new();
            for sent in &frames {
                let _written = send(&outbound, Priority::Prefill, sent).await;
                arrived.push(inbound.receive().await?.bytes().to_vec());
            }
            Ok::<_, pluralis_transport::Error>(arrived)
        };
        let arrived = tokio::select! {
            stopped = relay(&dialler_side, &target_side, address.addresses[0], &counts) => {
                panic!("the relay stopped: {stopped:?}")
            }
            arrived = tokio::time::timeout(PATIENCE, exchange) => arrived,
        };
        let arrived = match arrived {
            Ok(Ok(arrived)) => arrived,
            Ok(Err(error)) => panic!("the link failed: {error:?}; the relay {counts:?}"),
            Err(elapsed) => {
                panic!("{elapsed}: no two frames in {PATIENCE:?}; the relay {counts:?}")
            }
        };
        assert!(arrived == frames, "a frame arrived with other bytes");
        let lost = (
            counts.from_dialler.dropped.load(Ordering::Relaxed),
            counts.from_target.dropped.load(Ordering::Relaxed),
        );
        assert!(
            lost == (0, 0),
            "an end handed its socket several datagrams at once, and the relay lost them: {counts:?}"
        );
        let sent: usize = frames.iter().map(Vec::len).sum();
        let forwarded = counts.from_dialler.forwarded_bytes.load(Ordering::Relaxed);
        assert!(
            forwarded >= sent,
            "the relay forwarded {forwarded} B of the frames' {sent} B, so the link went around it: {counts:?}"
        );
    }
}
