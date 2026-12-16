//! The decode keep-warm as a raw TLS receiver reads a sender's decode connection: the 14-byte pads of a decode round
//! that runs past the idle, the frame-sized pad a prefill frame sends once the pads have stopped, and no pad at all
//! with the switch as production sets it, off. The netns lane's `tls_23` case checks what the pads are for, the window
//! TCP keeps.

use std::time::Duration;

use pluralis_frame::{PREFIX_LEN, read_prefix};
use pluralis_transport::tls::TlsEndpoint;
use pluralis_transport::wire::{encode_credit, pad_length};
use pluralis_transport::{
    KEEP_WARM_PRODUCTION, KeepWarm, Outbound, PRODUCTION, Priority, TLS_PRODUCTION, TlsSettings,
    TransportPort,
};
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;
use tokio::time::Instant;
use tokio_rustls::server::TlsStream;

use crate::support::{LOCALHOST, PATIENCE, QUIET, case, frame, send, within};
use crate::tls_peer::RawServer;

/// The pads' window in these cases, narrowed from 2 s: after a link's last frame, pads fall due at 185 ms and 370 ms,
/// and the third, at 555 ms, falls past it, so a round left idle gets two while the runner's timers fire within 130 ms
/// of their deadlines.
const WINDOW: Duration = Duration::from_millis(500);
/// The production idle a pad waits for.
const IDLE: Duration = KEEP_WARM_PRODUCTION.keep_warm_idle.value;
/// How long a case waits for the next pad of an idle decode connection: the idle, and the suite's quiet margin.
const NEXT_PAD: Duration = IDLE.saturating_add(QUIET);
/// The production keep-warm with its window narrowed, its switch left as production sets it, off.
const PRODUCTION_SWITCH: KeepWarm = KeepWarm {
    keep_warm_window: case(WINDOW),
    ..KEEP_WARM_PRODUCTION
};
/// The same with its switch turned on, as a run turns it on.
const ON: KeepWarm = KeepWarm {
    decode_keep_warm: case(true),
    ..PRODUCTION_SWITCH
};

/// What a raw receiver reads next on a decode connection.
#[derive(Debug, PartialEq, Eq)]
enum Next {
    /// A frame of this many bytes, its prefix included.
    Frame(usize),
    /// A pad carrying this many zero bytes after its prefix.
    Pad(u32),
    /// No byte within the wait.
    Quiet,
}

/// Read the next frame or pad on `stream` whole, or `Quiet` when no byte comes within `wait`, with the time it was
/// whole.
async fn next(stream: &mut (impl AsyncRead + Unpin), wait: Duration) -> (Next, Instant) {
    let mut prefix = [0_u8; PREFIX_LEN];
    let (first, rest) = prefix.split_at_mut(1);
    let Ok(read) = tokio::time::timeout(wait, stream.read_exact(first)).await else {
        return (Next::Quiet, Instant::now());
    };
    read.unwrap();
    within(stream.read_exact(rest)).await.unwrap();
    if let Some(body) = pad_length(&prefix).unwrap() {
        let mut body = vec![0xFF_u8; usize::try_from(body).unwrap()];
        within(stream.read_exact(&mut body)).await.unwrap();
        assert!(
            body.iter().all(|&byte| byte == 0),
            "a pad carried a non-zero byte"
        );
        return (
            Next::Pad(u32::try_from(body.len()).unwrap()),
            Instant::now(),
        );
    }
    let parsed = read_prefix(&prefix).unwrap();
    let mut body =
        vec![0_u8; usize::try_from(parsed.header_length + parsed.payload_length).unwrap()];
    within(stream.read_exact(&mut body)).await.unwrap();
    (Next::Frame(PREFIX_LEN + body.len()), Instant::now())
}

/// A TLS sender under `keep_warm`, linked to a raw receiver that has granted credit on both connections: the sender,
/// its link, and the receiver's decode and prefill connections.
async fn raw_received(
    keep_warm: KeepWarm,
) -> (
    TlsEndpoint,
    Outbound,
    TlsStream<TcpStream>,
    TlsStream<TcpStream>,
) {
    let settings = TlsSettings {
        keep_warm,
        ..TLS_PRODUCTION
    };
    let server = RawServer::bind().await;
    let sender = TlsEndpoint::bind(LOCALHOST, PRODUCTION, settings)
        .await
        .unwrap();
    let address = server.address();
    let (outbound, (mut decode, mut prefill)) =
        within(async { tokio::join!(sender.open(&address), server.accept_link()) }).await;
    for stream in [&mut decode, &mut prefill] {
        stream.write_all(&encode_credit(64)).await.unwrap();
        stream.flush().await.unwrap();
    }
    (sender, outbound.unwrap(), decode, prefill)
}

/// A sender with the production keep-warm, its window narrowed to 500 ms, sends a 4,096 B decode frame, then a 1,024 B
/// one, then nothing: a 14-byte pad follows at each 185 ms of idle while the window lasts, two of them, the first no
/// sooner than the idle after the last frame, then nothing. A prefill frame then finds the decode connection idle past
/// its trigger and sends at once, within half the idle, a pad as long as the largest decode frame, 4,096 B, not the
/// last. A frame-sized pad in decode alone sends a frame's bytes for nothing, a short one during prefill lets window
/// validation halve the window toward 10 segments, a pad before the idle or one that waits a fresh idle after the
/// prefill frame is off the timing the window needs, pads that never stop keep an idle link busy, and a production
/// switch turned off sends none.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn tls_22__an_idle_decode_connection_carries_the_pads_the_keep_warm_sets() {
    let (_sender, outbound, mut decode, mut prefill) = raw_received(ON).await;
    drop(send(&outbound, Priority::Decode, &frame(4_096 - 46, 0x31)).await);
    let last_frame = Instant::now();
    drop(send(&outbound, Priority::Decode, &frame(1_024 - 46, 0x32)).await);
    let frames = [
        next(&mut decode, PATIENCE).await.0,
        next(&mut decode, PATIENCE).await.0,
    ];
    let mut idle = Vec::new();
    for _ in 0..3 {
        idle.push(next(&mut decode, NEXT_PAD).await);
    }

    let reopened = Instant::now();
    drop(send(&outbound, Priority::Prefill, &frame(4_096 - 46, 0x33)).await);
    let (after_prefill, padded) = next(&mut decode, QUIET).await;
    let mut chunk = vec![0_u8; 4_096];
    within(prefill.read_exact(&mut chunk)).await.unwrap();

    assert_eq!(frames, [Next::Frame(4_096), Next::Frame(1_024)]);
    assert_eq!(
        idle.iter().map(|(next, _)| next).collect::<Vec<_>>(),
        [&Next::Pad(0), &Next::Pad(0), &Next::Quiet]
    );
    let first_pad = idle[0].1.duration_since(last_frame);
    assert!(
        first_pad >= IDLE,
        "the first pad came {first_pad:?} after the last frame left, before the {IDLE:?} idle"
    );
    assert_eq!(after_prefill, Next::Pad(4_096 - 14));
    let at_once = padded.duration_since(reopened);
    assert!(
        at_once < IDLE / 2,
        "the pad after the prefill frame came {at_once:?} after it, not at once"
    );
}

/// A sender with the production keep-warm, whose switch is off, sends no pad: none while its decode connection idles
/// past the trigger and none once a prefill frame follows. A pad sent with the switch off would pad every ring before a
/// ring's numbers turn it on, leave the arm that measures the window without pads measuring them, and put bytes on a
/// decode stream a test turned quiet.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn tls_22__a_sender_with_the_keep_warm_off_sends_no_pad() {
    let (_sender, outbound, mut decode, mut prefill) = raw_received(PRODUCTION_SWITCH).await;
    drop(send(&outbound, Priority::Decode, &frame(4_096 - 46, 0x31)).await);
    let (sent, _) = next(&mut decode, PATIENCE).await;
    let (idle, _) = next(&mut decode, NEXT_PAD).await;

    drop(send(&outbound, Priority::Prefill, &frame(4_096 - 46, 0x33)).await);
    let mut chunk = vec![0_u8; 4_096];
    within(prefill.read_exact(&mut chunk)).await.unwrap();
    let (after_prefill, _) = next(&mut decode, NEXT_PAD).await;

    assert_eq!(sent, Next::Frame(4_096));
    assert_eq!((idle, after_prefill), (Next::Quiet, Next::Quiet));
}
