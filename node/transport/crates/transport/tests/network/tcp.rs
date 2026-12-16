//! The TCP adapter against raw peers. The cases cover refused prefixes and credit, a silent
//! connection, a clean end, a blocked write, how the acceptor pairs a link's two connections, and
//! a frame's receive span, which the frame reader every adapter shares stamps.

use std::time::Duration;

use pluralis_frame::{PREFIX_LEN, write_prefix};
use pluralis_transport::tcp::TcpEndpoint;
use pluralis_transport::wire::{HELLO_LEN, Hello, encode_credit};
use pluralis_transport::{
    CloseReason, Error, LinkState, PRODUCTION, Priority, TransportConfig, TransportPort,
};
use pluralis_transport::{Incarnation, LinkId};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpSocket, TcpStream};

use crate::support::{LOCALHOST, QUIET, case, frame, send, within};

/// One connection of a raw link to `address`, which writes its own hello, as a hostile or broken peer would.
async fn raw_half(
    address: std::net::SocketAddr,
    priority: Priority,
    incarnation: u64,
    link: u64,
) -> TcpStream {
    let mut connection = TcpStream::connect(address).await.unwrap();
    let hello = Hello {
        priority,
        incarnation: Incarnation(incarnation),
        link: LinkId(link),
    };
    connection.write_all(&hello.encode()).await.unwrap();
    connection
}

/// Open a raw link to `address` whose two connections write their own hellos.
async fn raw_link(
    address: std::net::SocketAddr,
    incarnation: u64,
    link: u64,
) -> (TcpStream, TcpStream) {
    let decode = raw_half(address, Priority::Decode, incarnation, link).await;
    let prefill = raw_half(address, Priority::Prefill, incarnation, link).await;
    (decode, prefill)
}

/// A peer that sends a prefix over its priority's bound, or one the contracts refuse, has its link closed with a
/// protocol reason before the receiver allocates the body, and both readers return their buffers.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn wire_3__a_peer_sending_a_refused_prefix_has_its_link_closed_by_name() {
    let oversized = write_prefix(32, 4 << 20).to_vec();
    let mut foreign = write_prefix(32, 64).to_vec();
    foreign[0] = b'X';
    for (prefix, named) in [(oversized, "exceeds the bound"), (foreign, "bad_magic")] {
        let receiver = TcpEndpoint::bind(LOCALHOST, PRODUCTION).await.unwrap();
        let address = receiver.local_address();
        let (inbound, (mut decode, _prefill)) = within(async {
            tokio::join!(receiver.accept(), raw_link(address, u64::MAX - 1, 0x31))
        })
        .await;
        let inbound = inbound.unwrap();
        decode.write_all(&prefix).await.unwrap();
        let refused = within(inbound.receive()).await;
        let Err(Error::Closed(CloseReason::Protocol(detail))) = refused else {
            panic!("the prefix {prefix:?} was not refused: {refused:?}");
        };
        assert!(detail.contains(named), "{detail:?} does not name {named:?}");
        within(async {
            while inbound.buffers_out(Priority::Decode) + inbound.buffers_out(Priority::Prefill) > 0
            {
                tokio::task::yield_now().await;
            }
        })
        .await;
    }
}

/// A peer that announces a frame and ends its stream partway through the body has its link closed
/// with a protocol reason naming the early end, and the engine receives no frame. The receive
/// buffer, read into without zeroing, is never handed over with fewer bytes than its prefix
/// promised, and it returns to its pool.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn wire_5__a_frame_that_ends_early_reaches_the_engine_as_nothing() {
    let receiver = TcpEndpoint::bind(LOCALHOST, PRODUCTION).await.unwrap();
    let address = receiver.local_address();
    let (inbound, (mut decode, _prefill)) =
        within(async { tokio::join!(receiver.accept(), raw_link(address, u64::MAX - 1, 0x51)) })
            .await;
    let inbound = inbound.unwrap();
    decode.write_all(&write_prefix(32, 64)).await.unwrap();
    decode.write_all(&[0xA5; 40]).await.unwrap();
    decode.shutdown().await.unwrap();
    let outcome = within(inbound.receive()).await;
    let Err(Error::Closed(CloseReason::Protocol(detail))) = outcome else {
        panic!("a frame that ended 56 bytes short reached the engine: {outcome:?}");
    };
    assert!(
        detail.contains("ended early"),
        "{detail:?} does not name the early end"
    );
    within(async {
        while inbound.buffers_out(Priority::Decode) + inbound.buffers_out(Priority::Prefill) > 0 {
            tokio::task::yield_now().await;
        }
    })
    .await;
}

/// A frame read into a reused buffer larger than itself takes no byte past its end. After a 64 KiB
/// frame returns its buffer to the pool, two small frames written back to back each arrive with
/// exactly their own bytes. A read that filled the buffer's spare capacity took the second frame
/// into the first.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn wire_5__a_small_frame_in_a_reused_large_buffer_takes_no_byte_of_the_next() {
    let receiver = TcpEndpoint::bind(LOCALHOST, PRODUCTION).await.unwrap();
    let address = receiver.local_address();
    let (inbound, (mut decode, _prefill)) =
        within(async { tokio::join!(receiver.accept(), raw_link(address, u64::MAX - 1, 0x52)) })
            .await;
    let inbound = inbound.unwrap();
    decode.write_all(&frame(65_536, 0x11)).await.unwrap();
    drop(within(inbound.receive()).await.unwrap());
    let (first, second) = (frame(32, 0xAA), frame(32, 0xBB));
    let back_to_back = [first.as_slice(), second.as_slice()].concat();
    decode.write_all(&back_to_back).await.unwrap();
    assert_eq!(
        within(inbound.receive()).await.unwrap().bytes(),
        first.as_slice()
    );
    assert_eq!(
        within(inbound.receive()).await.unwrap().bytes(),
        second.as_slice()
    );
}

/// A receiver whose credit limit moves backwards has the link closed by the sender with a protocol reason.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn wire_3__a_credit_grant_that_moves_back_closes_the_link_by_name() {
    let listener = TcpListener::bind(LOCALHOST).await.unwrap();
    let address = listener.local_addr().unwrap();
    let sender = TcpEndpoint::bind(LOCALHOST, PRODUCTION).await.unwrap();
    let peer = async {
        let (mut first, _) = listener.accept().await.unwrap();
        let (second, _) = listener.accept().await.unwrap();
        let mut hello = [0_u8; HELLO_LEN];
        first.read_exact(&mut hello).await.unwrap();
        first.write_all(&encode_credit(5)).await.unwrap();
        first.write_all(&encode_credit(3)).await.unwrap();
        (first, second)
    };
    let (outbound, _peer) = within(async { tokio::join!(sender.open(&address), peer) }).await;
    let outbound = outbound.unwrap();
    let mut events = outbound.events();
    let state = within(events.wait_for(|state| matches!(state, LinkState::Closed(_))))
        .await
        .unwrap()
        .clone();
    let LinkState::Closed(CloseReason::Protocol(detail)) = state else {
        panic!("the link closed for another reason: {state:?}");
    };
    assert!(detail.contains("moved back from 5 to 3"), "{detail:?}");
}

/// A connection that never sends its hello does not delay the next link's acceptance.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn tcp_1__a_silent_connection_does_not_delay_the_next_link() {
    let sender = TcpEndpoint::bind(LOCALHOST, PRODUCTION).await.unwrap();
    let receiver = TcpEndpoint::bind(LOCALHOST, PRODUCTION).await.unwrap();
    let address = receiver.local_address();
    let _silent = TcpStream::connect(address).await.unwrap();
    let (outbound, inbound) = tokio::time::timeout(Duration::from_secs(1), async {
        tokio::join!(sender.open(&address), receiver.accept())
    })
    .await
    .expect("the silent connection held up the link for a second");
    assert_eq!(
        outbound.unwrap().incarnation(),
        inbound.unwrap().incarnation()
    );
}

/// A peer that ends its prefill stream first and then sends its last decode frames and ends that
/// stream loses none of them. A stream that ends cleanly ends only itself, and the link closes as
/// the peer's once both have ended.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn lifetime_7__a_clean_end_of_one_stream_drops_no_frame_of_the_other() {
    let receiver = TcpEndpoint::bind(LOCALHOST, PRODUCTION).await.unwrap();
    let address = receiver.local_address();
    let (inbound, (mut decode, mut prefill)) =
        within(async { tokio::join!(receiver.accept(), raw_link(address, u64::MAX - 2, 0x32)) })
            .await;
    let inbound = inbound.unwrap();
    prefill.shutdown().await.unwrap();
    tokio::time::sleep(QUIET).await;
    for fill in [0x31, 0x32] {
        decode.write_all(&frame(64, fill)).await.unwrap();
    }
    decode.shutdown().await.unwrap();
    for fill in [0x31, 0x32] {
        let arrived = within(inbound.receive()).await.unwrap();
        assert_eq!(arrived.bytes(), frame(64, fill).as_slice());
    }
    let ended = within(inbound.receive()).await;
    assert!(
        matches!(ended, Err(Error::Closed(CloseReason::Peer))),
        "{ended:?}"
    );
}

/// A raw receiver for a link that `TcpEndpoint::open` dials accepts both connections, reads their
/// hellos, and hands back the decode and prefill connections, so a case can play a hostile peer on
/// either.
async fn raw_receiver(listener: TcpListener) -> (TcpStream, TcpStream) {
    let mut connections = Vec::new();
    for _ in Priority::ALL {
        let (mut connection, _) = listener.accept().await.unwrap();
        let mut hello = [0_u8; HELLO_LEN];
        connection.read_exact(&mut hello).await.unwrap();
        connections.push((Hello::decode(hello).unwrap().priority, connection));
    }
    connections.sort_by_key(|(priority, _)| *priority != Priority::Decode);
    let mut connections = connections.into_iter().map(|(_, connection)| connection);
    (connections.next().unwrap(), connections.next().unwrap())
}

/// A receiver that grants decode credit, then stops reading decode until the sender's write blocks,
/// then sends a prefill credit grant that moves back. The protocol fault closes the link, and the
/// frame blocked mid-write ends with the close and its buffer returns, with no further activity
/// from the peer, and `close` returns because the decode credit reader, which the peer never
/// answers, stopped on the close too. A writer that did not race the close kept the ticket and the
/// buffer until the peer read again.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn lifetime_8__a_protocol_fault_ends_a_frame_blocked_mid_write_on_the_other_stream() {
    let listener = TcpListener::bind(LOCALHOST).await.unwrap();
    let address = listener.local_addr().unwrap();
    let sender = TcpEndpoint::bind(LOCALHOST, PRODUCTION).await.unwrap();
    let (outbound, (mut decode, mut prefill)) =
        within(async { tokio::join!(sender.open(&address), raw_receiver(listener)) }).await;
    let outbound = outbound.unwrap();
    decode.write_all(&encode_credit(1_000)).await.unwrap();
    prefill.write_all(&encode_credit(5)).await.unwrap();
    // units: the largest decode frame, 2 MiB, less the 14-byte prefix and the 32-byte header
    let large = frame(2_097_106, 0x6B);
    let mut blocked = None;
    for _ in 0..64 {
        let mut ticket = send(&outbound, Priority::Decode, &large).await;
        if tokio::time::timeout(QUIET, ticket.written()).await.is_err() {
            blocked = Some(ticket);
            break;
        }
    }
    let mut blocked =
        blocked.expect("the decode writer never blocked on a peer that stopped reading");
    prefill.write_all(&encode_credit(3)).await.unwrap();
    let ended = within(blocked.written()).await;
    let Err(Error::Closed(CloseReason::Protocol(detail))) = ended else {
        panic!("the blocked frame did not end with the protocol close: {ended:?}");
    };
    assert!(detail.contains("moved back from 5 to 3"), "{detail:?}");
    assert_eq!(outbound.credit(Priority::Decode).buffers_out, 0);
    within(outbound.close()).await;
    drop((decode, prefill));
}

/// A sender that closes its link while bytes of frames it wrote still wait in its socket, and then
/// gets a grant from a receiver that consumed a frame, loses none of them. It reads its credit
/// streams to their ends before it drops them, so its socket is never reset. A sender that dropped
/// them unread reset the connection when the late grant came, and the reset discarded every byte
/// the receiver had not yet acknowledged.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn tcp_8__a_grant_after_the_senders_close_loses_no_written_frame() {
    let socket = TcpSocket::new_v4().unwrap();
    // units: 16 KiB, which the kernel may double; the four frames are 96 KiB, so most of their bytes wait in the
    // sender's socket until the receiver reads
    socket.set_recv_buffer_size(16 * 1024).unwrap();
    socket.bind(LOCALHOST).unwrap();
    let listener = socket.listen(16).unwrap();
    let address = listener.local_addr().unwrap();
    let sender = TcpEndpoint::bind(LOCALHOST, PRODUCTION).await.unwrap();
    let (outbound, (mut decode, mut prefill)) =
        within(async { tokio::join!(sender.open(&address), raw_receiver(listener)) }).await;
    let outbound = outbound.unwrap();
    decode.write_all(&encode_credit(16)).await.unwrap();
    let frames: Vec<Vec<u8>> = (0..4_u8)
        .map(|index| frame(24 * 1024, 0x80 + index))
        .collect();
    for bytes in &frames {
        within(send(&outbound, Priority::Decode, bytes).await.written())
            .await
            .unwrap();
    }
    let mut events = outbound.events();
    let receiving = async {
        within(events.wait_for(|state| matches!(state, LinkState::Closed(_))))
            .await
            .unwrap();
        // why: the sender's tasks act on the close before the grant of a frame consumed after it arrives
        tokio::time::sleep(QUIET).await;
        decode.write_all(&encode_credit(17)).await.unwrap();
        let mut received = Vec::new();
        let read = within(decode.read_to_end(&mut received)).await;
        // why: a receiver ends its credit streams once both frame streams have ended, as the transport's does
        decode.shutdown().await.unwrap();
        prefill.shutdown().await.unwrap();
        (read, received)
    };
    let ((), (read, received)) = within(async { tokio::join!(outbound.close(), receiving) }).await;
    assert!(read.is_ok(), "the decode connection ended with {read:?}");
    assert_eq!(received, frames.concat());
}

/// A sender that closes its link while the receiver takes nothing, with a decode frame blocked mid-write over a prefill
/// frame in progress, cuts both at one deadline, the close timeout after the close, and `close` returns the close
/// timeout after the frame streams ended, though the receiver never ends its credit streams. A close without these
/// bounds waited for such a receiver forever; one that cut at once lost frames a live receiver would have taken; one
/// that gave each started frame a close timeout of its own waited once more for every frame.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn lifetime_12__a_close_cuts_what_the_receiver_never_takes_at_one_deadline() {
    let close_timeout = Duration::from_millis(400);
    let config = TransportConfig {
        close_timeout: case(close_timeout),
        ..PRODUCTION
    };
    let listener = TcpListener::bind(LOCALHOST).await.unwrap();
    let address = listener.local_addr().unwrap();
    let sender = TcpEndpoint::bind(LOCALHOST, config).await.unwrap();
    let (outbound, (mut decode, mut prefill)) =
        within(async { tokio::join!(sender.open(&address), raw_receiver(listener)) }).await;
    let outbound = outbound.unwrap();
    decode.write_all(&encode_credit(1_000)).await.unwrap();
    prefill.write_all(&encode_credit(1)).await.unwrap();
    let mut in_progress = send(&outbound, Priority::Prefill, &frame(8 << 20, 0x5A)).await;
    within(async {
        while outbound.credit(Priority::Prefill).sent == 0 {
            tokio::task::yield_now().await;
        }
    })
    .await;
    // units: the largest decode frame, 2 MiB, less the 14-byte prefix and the 32-byte header
    let large = frame(2_097_106, 0x6C);
    let mut blocked = None;
    for _ in 0..64 {
        let mut ticket = send(&outbound, Priority::Decode, &large).await;
        if tokio::time::timeout(QUIET, ticket.written()).await.is_err() {
            blocked = Some(ticket);
            break;
        }
    }
    let mut blocked =
        blocked.expect("the decode writer never blocked on a receiver that reads nothing");
    let closing = tokio::time::Instant::now();
    let (closed, (decode_end, decode_cut), (prefill_end, prefill_cut)) = within(async {
        tokio::join!(
            async {
                outbound.close().await;
                closing.elapsed()
            },
            async { (blocked.written().await, closing.elapsed()) },
            async { (in_progress.written().await, closing.elapsed()) },
        )
    })
    .await;
    let cut = Err(Error::Closed(CloseReason::Local));
    assert_eq!((decode_end, prefill_end), (cut.clone(), cut));
    assert!(
        [decode_cut, prefill_cut]
            .iter()
            .all(|after| *after >= close_timeout && *after < close_timeout * 2)
            && decode_cut.abs_diff(prefill_cut) < QUIET,
        "the decode and prefill frames were cut {decode_cut:?} and {prefill_cut:?} after the close"
    );
    assert!(
        closed >= close_timeout * 2 && closed < close_timeout * 3,
        "close returned {closed:?} after it began"
    );
    drop((decode, prefill));
}

/// Two diallers on one host whose incarnations are equal, as two processes' counters both start at
/// 1, open their links interleaved. The order is A's decode, B's prefill, B's decode, A's prefill.
/// The acceptor pairs each link's two connections by the random link id in their hellos, so each
/// accepted link carries one dialler's frames on both priorities. Pairing by the source address and
/// the incarnation joined A's decode to B's prefill.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn tcp_2__two_diallers_sharing_an_address_and_an_incarnation_get_their_own_links() {
    let receiver = TcpEndpoint::bind(LOCALHOST, PRODUCTION).await.unwrap();
    let address = receiver.local_address();
    let mut halves = Vec::new();
    for (priority, link, fill) in [
        (Priority::Decode, 0xA, 0xA1),
        (Priority::Prefill, 0xB, 0xB2),
        (Priority::Decode, 0xB, 0xB1),
        (Priority::Prefill, 0xA, 0xA2),
    ] {
        let mut half = raw_half(address, priority, 1, link).await;
        half.write_all(&frame(64, fill)).await.unwrap();
        halves.push(half);
        // why: the acceptor reads each hello before the next connection arrives, so it meets them in this order
        tokio::time::sleep(QUIET).await;
    }
    for _ in 0..2 {
        let inbound = within(receiver.accept()).await.unwrap();
        let first = within(inbound.receive()).await.unwrap().bytes()[PREFIX_LEN + 32];
        let second = within(inbound.receive()).await.unwrap().bytes()[PREFIX_LEN + 32];
        assert_eq!(
            first & 0xF0,
            second & 0xF0,
            "one link carried frames {first:#x} and {second:#x} of two diallers"
        );
    }
    drop(halves);
}

/// A dialler that completes one hello and withholds its partner has that connection closed by the
/// endpoint once its hello timeout passes, and a partner that comes later is not paired with it. No
/// link is accepted, and the late connection is closed in its turn. A half-pair without a deadline
/// stayed open until a partner came, however late.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn tcp_3__a_half_pair_closes_after_the_hello_timeout_and_a_late_partner_cannot_revive_it() {
    let hello_timeout = Duration::from_millis(300);
    let config = TransportConfig {
        hello_timeout: case(hello_timeout),
        ..PRODUCTION
    };
    let receiver = TcpEndpoint::bind(LOCALHOST, config).await.unwrap();
    let address = receiver.local_address();
    let mut byte = [0_u8; 1];
    let mut early = raw_half(address, Priority::Decode, 1, 0xE).await;
    let ended = within(early.read(&mut byte)).await;
    assert!(
        matches!(ended, Ok(0)),
        "the early half was not closed: {ended:?}"
    );
    let mut late = raw_half(address, Priority::Prefill, 1, 0xE).await;
    assert!(
        tokio::time::timeout(hello_timeout * 2, receiver.accept())
            .await
            .is_err(),
        "the late partner revived the closed half-pair"
    );
    let ended = within(late.read(&mut byte)).await;
    assert!(
        matches!(ended, Ok(0)),
        "the late half was not closed: {ended:?}"
    );
}

/// An acceptor that waited for room in a full accept queue ran no expiry and took no connection
/// meanwhile. With a backlog of 2, two links nobody accepts fill the queue, an orphan half A waits,
/// then pair B completes. B, which has no room, is refused and its two connections close at once,
/// and A still closes at its hello timeout, not later. The two queued links are still accepted
/// whole. A delivery that waited held A open until someone accepted a link.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn tcp_6__a_full_accept_queue_refuses_a_completed_pair_and_still_expires_a_half_pair() {
    let hello_timeout = Duration::from_millis(1_500);
    let config = TransportConfig {
        hello_timeout: case(hello_timeout),
        accept_backlog: case(2),
        ..PRODUCTION
    };
    let receiver = TcpEndpoint::bind(LOCALHOST, config).await.unwrap();
    let address = receiver.local_address();
    let mut queued = Vec::new();
    for link in [0x61, 0x62] {
        for priority in Priority::ALL {
            queued.push(raw_half(address, priority, 1, link).await);
            // why: with a backlog of 2 the acceptor reads at most two hellos at once, so each is read before the next
            tokio::time::sleep(QUIET).await;
        }
    }
    let mut orphan = raw_half(address, Priority::Decode, 1, 0x63).await;
    let orphaned = tokio::time::Instant::now();
    tokio::time::sleep(QUIET).await;
    let mut refused = Vec::new();
    for priority in Priority::ALL {
        refused.push(raw_half(address, priority, 1, 0x64).await);
        tokio::time::sleep(QUIET).await;
    }
    let mut byte = [0_u8; 1];
    let ended = within(orphan.read(&mut byte)).await;
    let lived = orphaned.elapsed();
    assert!(
        matches!(ended, Ok(0)),
        "the orphan half was not closed: {ended:?}"
    );
    assert!(
        lived >= hello_timeout.checked_sub(QUIET).unwrap() && lived < hello_timeout * 2,
        "the orphan half closed after {lived:?}, not at its hello timeout of {hello_timeout:?}"
    );
    for connection in &mut refused {
        let ended = within(connection.read(&mut byte)).await;
        assert!(
            matches!(ended, Ok(0)),
            "the refused pair was not closed: {ended:?}"
        );
    }
    for _ in 0..2 {
        within(receiver.accept()).await.unwrap();
    }
    drop(queued);
}

/// A dialler whose peer never answers the TCP handshake gives up within the hello timeout, here 300
/// ms. A listener whose accept queue is full drops new handshakes, so a connect waits on the
/// kernel's handshake retries, about two minutes on Linux, and `open` waited with it.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn tcp_9__a_peer_that_never_answers_the_handshake_is_refused_within_the_hello_timeout() {
    let socket = TcpSocket::new_v4().unwrap();
    socket.bind(LOCALHOST).unwrap();
    let listener = socket.listen(1).unwrap();
    let address = listener.local_addr().unwrap();
    let mut queued = Vec::new();
    // why: each connect completes until the accept queue is full; the first that does not shows the queue is full
    while let Ok(connected) = tokio::time::timeout(QUIET, TcpStream::connect(address)).await {
        queued.push(connected.unwrap());
        assert!(queued.len() < 64, "the accept queue never filled");
    }
    let hello_timeout = Duration::from_millis(300);
    let config = TransportConfig {
        hello_timeout: case(hello_timeout),
        ..PRODUCTION
    };
    let sender = TcpEndpoint::bind(LOCALHOST, config).await.unwrap();
    let started = tokio::time::Instant::now();
    let refused = within(sender.open(&address))
        .await
        .map(|_outbound| "an open link");
    let waited = started.elapsed();
    assert!(
        matches!(&refused, Err(Error::Connect(detail)) if detail.contains("hello timeout")),
        "{refused:?}"
    );
    assert!(waited < hello_timeout * 3, "open gave up after {waited:?}");
    drop((listener, queued));
}

/// A link whose peer stops reading is closed once the peer's receive window has stayed at zero for
/// the QUIC idle timeout, 3 s, as the QUIC adapter closes a connection whose peer falls silent. The
/// frame blocked on the zero window ends with the close. Without a user timeout on the socket the
/// frame, and the link, waited forever.
#[cfg(any(target_os = "linux", target_os = "android"))]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn tcp_10__a_peer_that_stops_reading_is_closed_after_the_idle_timeout() {
    let listener = TcpListener::bind(LOCALHOST).await.unwrap();
    let address = listener.local_addr().unwrap();
    let sender = TcpEndpoint::bind(LOCALHOST, PRODUCTION).await.unwrap();
    let (outbound, (mut decode, prefill)) =
        within(async { tokio::join!(sender.open(&address), raw_receiver(listener)) }).await;
    let outbound = outbound.unwrap();
    decode.write_all(&encode_credit(1_000)).await.unwrap();
    // units: the largest decode frame, 2 MiB, less the 14-byte prefix and the 32-byte header
    let large = frame(2_097_106, 0x6C);
    let mut blocked = None;
    for _ in 0..64 {
        let mut ticket = send(&outbound, Priority::Decode, &large).await;
        if tokio::time::timeout(QUIET, ticket.written()).await.is_err() {
            blocked = Some(ticket);
            break;
        }
    }
    let mut blocked =
        blocked.expect("the decode writer never blocked on a peer that stopped reading");
    let stalled = tokio::time::Instant::now();
    let ended = within(blocked.written()).await;
    let waited = stalled.elapsed();
    assert!(
        matches!(&ended, Err(Error::Closed(CloseReason::Io { .. }))),
        "{ended:?}"
    );
    assert!(
        waited >= Duration::from_secs(2) && waited < Duration::from_secs(9),
        "the link closed after {waited:?}"
    );
    drop((decode, prefill));
}

/// A frame's receive span runs from its first bytes' arrival to its last byte's: a frame whose last 64 bytes come
/// 300 ms after the rest has a span near 300 ms, and neither the 600 ms its link sat idle before it nor the 600 ms
/// before its consumer takes it are in it. A span stamped once the body was read would be near 0, one stamped when
/// the reader began to wait would hold the idle time, and one stamped when the consumer took the frame would hold the
/// consumer's wait, so the probe ring's records would hide a sender's pacing floor or show one that isn't there.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn probe_5__a_frame_s_receive_span_runs_from_its_first_bytes_to_its_last() {
    let (idle, gap) = (Duration::from_millis(600), Duration::from_millis(300));
    let receiver = TcpEndpoint::bind(LOCALHOST, PRODUCTION).await.unwrap();
    let address = receiver.local_address();
    let (inbound, (mut decode, _prefill)) =
        within(async { tokio::join!(receiver.accept(), raw_link(address, u64::MAX - 1, 0x61)) })
            .await;
    let inbound = inbound.unwrap();
    let whole = frame(4096, 0x5A);
    let (first, last) = whole.split_at(whole.len() - 64);
    tokio::time::sleep(idle).await;
    let written = tokio::time::Instant::now();
    decode.write_all(first).await.unwrap();
    tokio::time::sleep(gap).await;
    decode.write_all(last).await.unwrap();
    tokio::time::sleep(idle).await;
    let arrived = within(inbound.receive()).await.unwrap();
    let span = arrived.last_byte_at() - arrived.first_byte_at();
    assert_eq!(arrived.bytes(), whole.as_slice());
    assert!(
        arrived.first_byte_at() >= written,
        "the span starts {:?} before the frame's first byte was written",
        written - arrived.first_byte_at()
    );
    assert!(
        span >= gap / 2 && span < gap + idle / 2,
        "a span of {span:?}"
    );
}
