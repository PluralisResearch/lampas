//! A TLS link's frames and ends: the models' frames byte for byte, a record changed on the path, a sender's socket
//! closed inside a frame and at a boundary, with and without `close_notify`, a receiver that stops reading its
//! prefill connection, a close while the receiver reads nothing, and pads between frames.

use std::net::SocketAddr;
use std::time::Duration;

use pluralis_frame::{PREFIX_LEN, write_prefix};
use pluralis_transport::tls::{TlsAddress, TlsEndpoint};
use pluralis_transport::wire::{CREDIT_LEN, encode_credit, encode_pad};
use pluralis_transport::{
    CloseReason, Error, IoCause, KEEP_WARM_PRODUCTION, KeepWarm, LinkState, PRODUCTION, Priority,
    TLS_PRODUCTION, TlsSettings, TransportConfig, TransportPort,
};
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::watch;
use tokio::task::JoinSet;

use crate::support::{
    LOCALHOST, PATIENCE, QUIET, case, frame, send, small_windows, tls_pair, within,
};
use crate::tls_peer::{RawKey, RawServer, raw_link};

/// The smallest whole frame: its prefix and a 32-byte header.
const SMALLEST: usize = PREFIX_LEN + 32;

/// The whole frames a ring's links carry on `priority`: the smallest frame; on decode the verify frames of V4 Flash
/// (197,225 B), V4 Pro (345,289 B) and `MiMo` (197,619 B), on prefill Flash's and Pro's prompt chunks of 32 positions
/// (787,614 and 1,836,419 B) and Pro's of 128 (7,342,117 B); and the priority's bound.
fn ring_frames(priority: Priority) -> Vec<usize> {
    let (frames, bound) = match priority {
        Priority::Decode => (
            [197_225, 345_289, 197_619],
            PRODUCTION.decode_max_frame_bytes,
        ),
        Priority::Prefill => (
            [787_614, 1_836_419, 7_342_117],
            PRODUCTION.prefill_max_frame_bytes,
        ),
    };
    let mut lengths = vec![SMALLEST];
    lengths.extend(frames);
    lengths.push(usize::try_from(bound.value).unwrap());
    lengths
}

/// A whole frame of `length` bytes whose bytes after its prefix are a stream its priority and its sequence number on
/// the link seed, so a receiver that regenerates the stream catches a changed, lost, reordered or repeated frame.
pub(crate) fn sequenced(priority: Priority, sequence: usize, length: usize) -> Vec<u8> {
    let payload = u32::try_from(length - SMALLEST).unwrap();
    let mut state = (u64::try_from(sequence).unwrap() << 1
        | u64::from(priority == Priority::Prefill))
    .wrapping_mul(0x9e37_79b9_7f4a_7c15)
        | 1;
    let mut bytes = write_prefix(32, payload).to_vec();
    bytes.extend((PREFIX_LEN..length).map(|_| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        u8::try_from(state >> 56).unwrap()
    }));
    bytes
}

/// Send every frame of `ring_frames`, both priorities at once, over a TLS link with `config`, and check each arrives
/// whole, in its order on its priority; the netns lane runs it over a lossy path too.
pub(crate) async fn every_frame_crosses_byte_for_byte(config: TransportConfig) {
    let (sender, receiver) = tls_pair(config).await;
    let address = receiver.local_address();
    let (outbound, inbound) =
        within(async { tokio::join!(sender.open(&address), receiver.accept()) }).await;
    let (outbound, inbound) = (outbound.unwrap(), inbound.unwrap());
    let sending = |priority: Priority| {
        let outbound = &outbound;
        let lengths = ring_frames(priority);
        async move {
            let mut tickets = Vec::new();
            for (sequence, &length) in lengths.iter().enumerate() {
                tickets
                    .push(send(outbound, priority, &sequenced(priority, sequence, length)).await);
            }
            for mut ticket in tickets {
                ticket.written().await.unwrap();
            }
        }
    };
    let receiving = async {
        let mut decode = ring_frames(Priority::Decode).into_iter().enumerate();
        let mut prefill = ring_frames(Priority::Prefill).into_iter().enumerate();
        for _ in 0..decode.len() + prefill.len() {
            let frame = inbound.receive().await.unwrap();
            let priority = frame.priority();
            let (sequence, length) = match priority {
                Priority::Decode => decode.next(),
                Priority::Prefill => prefill.next(),
            }
            .expect("a frame past its priority's last");
            assert!(
                frame.bytes() == sequenced(priority, sequence, length).as_slice(),
                "{priority:?} frame {sequence} of {length} B arrived changed, lost or out of order"
            );
        }
    };

    tokio::time::timeout(PATIENCE * 6, async {
        tokio::join!(
            sending(Priority::Decode),
            sending(Priority::Prefill),
            receiving
        )
    })
    .await
    .expect("the frames didn't cross within the bound");
}

/// The models' verify frames and prompt chunks and both priorities' bounds cross a TLS link on localhost byte for
/// byte and in order. A record layer that dropped, reordered or changed bytes would show here as the wrong stream.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn tls_10__every_frame_crosses_byte_for_byte_and_in_order() {
    every_frame_crosses_byte_for_byte(PRODUCTION).await;
}

/// A relay between a dialler and its listener that, once told, flips one bit in the body of the next application-data
/// record its first connection carries toward the listener: a record changed on the path after the handshake.
struct Tamper {
    address: SocketAddr,
    armed: watch::Sender<bool>,
    _relays: JoinSet<()>,
}

impl Tamper {
    async fn start(listener: SocketAddr) -> Self {
        let front = TcpListener::bind(LOCALHOST).await.unwrap();
        let address = front.local_addr().unwrap();
        let (armed, arming) = watch::channel(false);
        let mut relays = JoinSet::new();
        relays.spawn(async move {
            let mut pumps = JoinSet::new();
            for first in [true, false] {
                let (dialler, _) = front.accept().await.unwrap();
                let upstream = TcpStream::connect(listener).await.unwrap();
                let (from_dialler, to_dialler) = dialler.into_split();
                let (from_listener, to_listener) = upstream.into_split();
                let arming = first.then(|| arming.clone());
                pumps.spawn(pump(from_dialler, to_listener, arming));
                pumps.spawn(pump(from_listener, to_dialler, None));
            }
            pumps.join_all().await;
        });
        Self {
            address,
            armed,
            _relays: relays,
        }
    }
}

/// Copy `from` to `to`; with `arming`, flip the first body byte of the first application-data record (type 23) whose
/// header comes once `arming` reads true.
async fn pump(
    mut from: impl AsyncRead + Unpin,
    mut to: impl AsyncWrite + Unpin,
    arming: Option<watch::Receiver<bool>>,
) {
    let mut header = Vec::with_capacity(5);
    let mut left = 0_usize;
    let mut flip = false;
    let mut flipped = false;
    let mut chunk = vec![0_u8; 65_536];
    loop {
        let Ok(count) = from.read(&mut chunk).await else {
            return;
        };
        if count == 0 {
            return;
        }
        let read = chunk.get_mut(..count).unwrap();
        for byte in &mut *read {
            if left > 0 {
                if flip {
                    *byte ^= 0x01;
                    (flip, flipped) = (false, true);
                }
                left -= 1;
                continue;
            }
            header.push(*byte);
            if let &[kind, _, _, high, low] = header.as_slice() {
                left = usize::from(u16::from_be_bytes([high, low]));
                let armed = arming.as_ref().is_some_and(|arming| *arming.borrow());
                flip = armed && !flipped && kind == 23;
                header.clear();
            }
        }
        if to.write_all(read).await.is_err() {
            return;
        }
    }
}

/// A relay flips one bit of an application-data record after the handshake: the listener's link closes as lost
/// with `bad_record`, and the frame in that record is never delivered. A record layer that passed it on, or a close
/// that named no cause, would leave a corrupt activation or an undiagnosed end.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn tls_11__a_record_changed_on_the_path_closes_the_link_as_bad_record() {
    let (sender, receiver) = tls_pair(PRODUCTION).await;
    let tamper = Tamper::start(receiver.local_address().address).await;
    let through = TlsAddress {
        key: receiver.local_address().key,
        address: tamper.address,
    };
    let (outbound, inbound) =
        within(async { tokio::join!(sender.open(&through), receiver.accept()) }).await;
    let (outbound, inbound) = (outbound.unwrap(), inbound.unwrap());
    let control = frame(64, 0x11);
    within(send(&outbound, Priority::Decode, &control).await.written())
        .await
        .unwrap();
    assert_eq!(within(inbound.receive()).await.unwrap().bytes(), control);

    tamper.armed.send_replace(true);
    within(
        send(&outbound, Priority::Decode, &frame(4096, 0x22))
            .await
            .written(),
    )
    .await
    .unwrap();

    let delivered = within(inbound.receive()).await;
    assert!(
        matches!(
            delivered,
            Err(Error::Closed(CloseReason::Io {
                cause: IoCause::BadRecord,
                ..
            }))
        ),
        "a changed record gave {delivered:?}"
    );
}

/// The receiver's view of a raw link from `key` through TLS, its writer's two connections, with the receiver
/// expecting that key.
async fn raw_dialled(
    config: TransportConfig,
) -> (
    TlsEndpoint,
    pluralis_transport::Inbound,
    tokio_rustls::client::TlsStream<TcpStream>,
    tokio_rustls::client::TlsStream<TcpStream>,
) {
    let receiver = TlsEndpoint::bind(LOCALHOST, config, TLS_PRODUCTION)
        .await
        .unwrap();
    let key = RawKey::new();
    receiver.expect(&key.on_localhost()).unwrap();
    let (inbound, (decode, prefill)) = within(async {
        tokio::join!(
            receiver.accept(),
            raw_link(receiver.local_address().address, &key)
        )
    })
    .await;
    (receiver, inbound.unwrap(), decode, prefill)
}

/// How a raw sender ends its connections: with TLS's `close_notify`, or with the socket's end alone.
#[derive(Debug, Clone, Copy)]
enum End {
    CloseNotify,
    SocketOnly,
}

async fn end(stream: &mut tokio_rustls::client::TlsStream<TcpStream>, how: End) {
    match how {
        End::CloseNotify => stream.shutdown().await.unwrap(),
        End::SocketOnly => stream.get_mut().0.shutdown().await.unwrap(),
    }
}

/// A sender whose prefill connection closes with half of Pro's 1,836,419 B prompt chunk written delivers no frame: with
/// `close_notify` the receiver names the early end as a protocol fault, and without it the link is lost as
/// `truncated`. A receiver that handed over the bytes it had would run a stage on half an activation.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn tls_12__a_link_closed_inside_a_frame_delivers_no_part_of_it() {
    closing_inside_a_frame_delivers_no_part_of_it().await;
}

/// The case of `tls_12__a_link_closed_inside_a_frame_delivers_no_part_of_it`; the netns lane runs it over a lossy
/// path too.
pub(crate) async fn closing_inside_a_frame_delivers_no_part_of_it() {
    for how in [End::CloseNotify, End::SocketOnly] {
        let (_receiver, inbound, _decode, mut prefill) = raw_dialled(PRODUCTION).await;
        let chunk = sequenced(Priority::Prefill, 0, 1_836_419);

        let (half, _unsent) = chunk.split_at(chunk.len() / 2);
        prefill.write_all(half).await.unwrap();
        end(&mut prefill, how).await;

        let delivered = within(inbound.receive()).await;
        let named = match (how, &delivered) {
            (End::CloseNotify, Err(Error::Closed(CloseReason::Protocol(detail)))) => {
                detail.contains("ended")
            }
            (
                End::SocketOnly,
                Err(Error::Closed(CloseReason::Io {
                    cause: IoCause::Truncated,
                    ..
                })),
            ) => true,
            _ => false,
        };
        assert!(named, "{how:?}: half a chunk gave {delivered:?}");
    }
}

/// A sender ends both connections right after a whole frame on one. With `close_notify` the receiver takes the frame and
/// reads the end as the peer's close; with the socket's end alone it takes the frame and the link is lost as
/// `truncated`, never the peer's close, since an end without `close_notify` may have cut what came after.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn tls_13__an_end_without_close_notify_after_a_whole_frame_reads_as_lost() {
    for (how, truncated) in [(End::CloseNotify, false), (End::SocketOnly, true)] {
        let (_receiver, inbound, mut decode, mut prefill) = raw_dialled(PRODUCTION).await;
        let whole = frame(4096, 0x33);

        decode.write_all(&whole).await.unwrap();
        decode.flush().await.unwrap();
        assert_eq!(within(inbound.receive()).await.unwrap().bytes(), whole);
        end(&mut decode, how).await;
        end(&mut prefill, how).await;

        let mut events = inbound.events();
        let state = within(events.wait_for(|state| matches!(state, LinkState::Closed(_))))
            .await
            .unwrap()
            .clone();
        let lost = matches!(
            state,
            LinkState::Closed(CloseReason::Io {
                cause: IoCause::Truncated,
                ..
            })
        );
        let peer = state == LinkState::Closed(CloseReason::Peer);
        assert!(
            if truncated { lost } else { peer },
            "{how:?} after a whole frame closed the receiver as {state:?}"
        );
    }
}

/// A receiver ends its credit stream right after a whole grant. With `close_notify` the sender reads its peer's
/// close; with the socket's end alone the sender's link is lost as `truncated`. A sender that took the cut stream
/// for a clean close would report a lost successor as an orderly end.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn tls_13__a_credit_stream_ended_without_close_notify_reads_as_lost() {
    for (how, truncated) in [(End::CloseNotify, false), (End::SocketOnly, true)] {
        let server = RawServer::bind().await;
        let sender = TlsEndpoint::bind(LOCALHOST, PRODUCTION, TLS_PRODUCTION)
            .await
            .unwrap();
        let address = server.address();
        // why: the sender closes the link at the first credit stream's end and drops the other connection unread, so a
        // grant or an end written on prefill after the decode end can meet the kernel's reset; prefill stays open and
        // idle until the case ends
        let (outbound, (mut decode, _prefill)) =
            within(async { tokio::join!(sender.open(&address), server.accept_link()) }).await;
        let outbound = outbound.unwrap();

        decode.write_all(&encode_credit(4)).await.unwrap();
        decode.flush().await.unwrap();
        match how {
            End::CloseNotify => decode.shutdown().await.unwrap(),
            End::SocketOnly => decode.get_mut().0.shutdown().await.unwrap(),
        }

        let mut events = outbound.events();
        let state = within(events.wait_for(|state| matches!(state, LinkState::Closed(_))))
            .await
            .unwrap()
            .clone();
        let lost = matches!(
            state,
            LinkState::Closed(CloseReason::Io {
                cause: IoCause::Truncated,
                ..
            })
        );
        let peer = state == LinkState::Closed(CloseReason::Peer);
        assert!(
            if truncated { lost } else { peer },
            "{how:?} after a whole grant closed the sender as {state:?}"
        );
    }
}

/// A receiver grants credit on both connections and stops reading its prefill connection, so the sender's prefill
/// socket fills and a small prefill frame waits in TLS's flush; decode frames still cross, each in its bound. An
/// egress owner parked in that flush would starve decode behind a prefill transfer it can't finish.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn tls_14__decode_frames_cross_while_the_prefill_connection_is_not_read() {
    // why: the case reads the decode connection's bytes raw, so a pad after a slow step would read as a frame
    let no_pads = TlsSettings {
        keep_warm: KeepWarm {
            decode_keep_warm: case(false),
            ..KEEP_WARM_PRODUCTION
        },
        ..TLS_PRODUCTION
    };
    let server = RawServer::bind().await;
    let sender = TlsEndpoint::bind(LOCALHOST, PRODUCTION, no_pads)
        .await
        .unwrap();
    let address = server.address();
    let (outbound, (mut decode, mut prefill)) =
        within(async { tokio::join!(sender.open(&address), server.accept_link()) }).await;
    let outbound = outbound.unwrap();
    for (stream, limit) in [(&mut decode, 64), (&mut prefill, u64::MAX >> 1)] {
        stream.write_all(&encode_credit(limit)).await.unwrap();
        stream.flush().await.unwrap();
    }
    // invariant: at 1 KiB a frame, 1 GiB of prefill fills any loopback socket's buffers many times over
    let mut stalled = false;
    for _ in 0..1_048_576 {
        let Ok(buffer) =
            tokio::time::timeout(QUIET, outbound.acquire_buffer(Priority::Prefill, 1024)).await
        else {
            stalled = true;
            break;
        };
        let mut buffer = buffer.unwrap();
        buffer.bytes_mut().copy_from_slice(&frame(1024 - 46, 0x44));
        drop(outbound.send(buffer).unwrap());
    }
    assert!(stalled, "the prefill connection never filled");

    for sequence in 0..8 {
        let bytes = sequenced(Priority::Decode, sequence, 4096);
        drop(send(&outbound, Priority::Decode, &bytes).await);
        let mut read = vec![0_u8; bytes.len()];
        tokio::time::timeout(PATIENCE, decode.read_exact(&mut read))
            .await
            .expect("a decode frame waited behind the unread prefill connection")
            .unwrap();
        assert!(read == bytes, "decode frame {sequence} arrived changed");
    }
}

/// A sender that closes its link while the receiver reads nothing, with a decode frame blocked mid-write over a prefill
/// frame in progress, cuts both at the close timeout after the close, ends both connections within one close timeout
/// more, though neither full socket takes its `close_notify`, and `close` returns a close timeout after that, since
/// the receiver never ends its credit streams. A TLS end that waited for its socket held the close until the user
/// timeout, 330 s, or for good where none is set.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn tls_21__a_close_ends_the_connections_a_receiver_never_reads_within_its_bound() {
    let close_timeout = Duration::from_millis(400);
    let config = TransportConfig {
        close_timeout: case(close_timeout),
        ..PRODUCTION
    };
    let server = RawServer::bind().await;
    let sender = TlsEndpoint::bind(LOCALHOST, config, TLS_PRODUCTION)
        .await
        .unwrap();
    let address = server.address();
    let (outbound, (mut decode, mut prefill)) =
        within(async { tokio::join!(sender.open(&address), server.accept_link()) }).await;
    let outbound = outbound.unwrap();
    for (stream, limit) in [(&mut decode, 1_000), (&mut prefill, 1)] {
        stream.write_all(&encode_credit(limit)).await.unwrap();
        stream.flush().await.unwrap();
    }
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
    let (closed, decode_end, prefill_end) = within(async {
        tokio::join!(
            async {
                outbound.close().await;
                closing.elapsed()
            },
            blocked.written(),
            in_progress.written(),
        )
    })
    .await;

    let cut = Err(Error::Closed(CloseReason::Local));
    assert_eq!((decode_end, prefill_end), (cut.clone(), cut));
    assert!(
        closed >= close_timeout * 3 && closed < close_timeout * 4,
        "close returned {closed:?} after it began"
    );
    drop((decode, prefill));
}

/// Pads written between decode frames while the receiver holds its whole decode window: no pad arrives as a frame,
/// takes a buffer or a credit, or closes the link, and the frame after them arrives once one held frame is consumed.
/// A pad read as a frame would hand the engine a frame of zeros or overrun the window, and a pad that took a credit
/// would close the link on the sender's next frame.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn tls_16__pads_between_frames_take_no_buffer_and_no_credit() {
    let (_receiver, inbound, mut decode, _prefill) = raw_dialled(small_windows(2, 2)).await;
    let held = [frame(256, 0x51), frame(256, 0x52)];
    for bytes in &held {
        decode.write_all(bytes).await.unwrap();
    }
    let first = within(inbound.receive()).await.unwrap();
    let second = within(inbound.receive()).await.unwrap();

    for length in [0_u32, 14, 65_536] {
        decode.write_all(&encode_pad(length)).await.unwrap();
        decode
            .write_all(&vec![0_u8; usize::try_from(length).unwrap()])
            .await
            .unwrap();
    }
    decode.flush().await.unwrap();
    let during = tokio::time::timeout(QUIET, inbound.receive()).await;
    let state = inbound.events().borrow().clone();
    let buffers = inbound.buffers_out(Priority::Decode);
    drop(first);
    let mut grants = [0_u8; 2 * CREDIT_LEN];
    within(decode.read_exact(&mut grants)).await.unwrap();
    let third = frame(256, 0x53);
    decode.write_all(&third).await.unwrap();
    decode.flush().await.unwrap();

    assert!(during.is_err(), "a pad arrived as a frame: {during:?}");
    assert_eq!(state, LinkState::Open);
    assert_eq!(buffers, 2);
    assert_eq!(
        grants[CREDIT_LEN..],
        encode_credit(3),
        "the grant after one consumed frame"
    );
    assert_eq!(within(inbound.receive()).await.unwrap().bytes(), third);
    drop(second);
}
