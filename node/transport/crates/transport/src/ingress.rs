//! The receiving side's tasks are one frame reader and one credit writer per priority.
//!
//! The reader reads a frame's 14-byte prefix, then takes a free buffer for the frame, so it never
//! holds more frames than the window, whatever the sender does. A sender that ignores its credit
//! only fills its own stream, since nothing past one prefix is read until a frame is consumed.
//! Reading the prefix first also shows the stream's end while the consumer holds every buffer of
//! the window, so a peer's close is never hidden behind a held frame. The reader refuses, before
//! any allocation, a prefix the contracts refuse and a frame longer than its priority allows; each
//! refusal closes the link with the reason, and once the link closes, for any reason on either
//! priority, both readers stop and return their buffers. A stream that ends cleanly between frames
//! ends only its own reader, and the link closes as the peer's once both streams have ended, so no
//! frame still in flight on the other stream is dropped. The credit writer grants the window when
//! the link opens and the consumed count plus the window after each frame is consumed; one grant
//! can cover several consumed frames, since the limit is cumulative. The decode reader reads a pad
//! between frames, bounded as a decode frame is, and drops it before it takes a buffer, so a pad
//! takes no buffer and no credit, and arrives while the consumer holds the whole window.

use std::sync::Arc;

use pluralis_frame::{PREFIX_LEN, read_prefix};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::sync::{mpsc, watch};
use tokio::time::Instant;

use crate::buffers::Lent;
use crate::error::CloseReason;
use crate::inbound::InboundShared;
use crate::link::{Reader, Writer, check_length, until_closed, usize_from};
use crate::port::{LinkState, Priority};
use crate::received::ReceivedFrame;
use crate::wire::{encode_credit, pad_length};

/// A frame reader reads whole frames of one priority into pool buffers until the stream ends or the
/// link closes.
pub(crate) async fn frames(
    shared: Arc<InboundShared>,
    priority: Priority,
    mut reader: Reader,
    deliver: mpsc::Sender<ReceivedFrame>,
) {
    let lane = shared.lane(priority);
    let mut state = shared.state.subscribe();
    loop {
        let next = tokio::select! {
            biased;
            _closed = until_closed(&mut state) => return,
            next = read_frame(&shared, priority, &mut reader) => next,
        };
        let (lent, first_byte_at, last_byte_at) = match next {
            Ok(read) => read,
            Err(CloseReason::Peer) => {
                shared.ended(priority);
                return;
            }
            Err(reason) => {
                shared.close(reason);
                return;
            }
        };
        let frame = ReceivedFrame::new(
            lent,
            Arc::clone(&lane.consumed),
            priority,
            shared.incarnation,
            first_byte_at,
            last_byte_at,
        );
        if deliver.send(frame).await.is_err() {
            return;
        }
    }
}

/// Read one frame's prefix, take a free buffer for the frame, then read the rest of it into the buffer; the frame with
/// when its prefix and its last byte had been read. The reader waits on the stream before each prefix, so the first
/// instant is the frame's first bytes' arrival, and the span between the two is how long its bytes took to arrive.
async fn read_frame(
    shared: &InboundShared,
    priority: Priority,
    reader: &mut Reader,
) -> Result<(Lent, Instant, Instant), CloseReason> {
    let mut prefix = [0_u8; PREFIX_LEN];
    loop {
        match reader.read_exact(&mut prefix).await {
            Ok(_) => {}
            // why: a stream that ends between frames is the peer closing; one that ends inside the prefix is read the
            // same way, since no byte of a frame body was promised yet
            Err(error) if error.kind() == std::io::ErrorKind::UnexpectedEof => {
                return Err(CloseReason::Peer);
            }
            Err(error) => {
                return Err(CloseReason::io(
                    format_args!("reading a {priority:?} prefix"),
                    &error,
                ));
            }
        }
        if priority != Priority::Decode {
            break;
        }
        let Some(length) = pad_length(&prefix)? else {
            break;
        };
        drop_pad(shared, reader, length).await?;
    }
    let first_byte_at = Instant::now();
    let length = frame_length(shared, priority, &prefix)?;
    let mut state: watch::Receiver<LinkState> = shared.state.subscribe();
    let mut lent = shared
        .lane(priority)
        .pool
        .take(&mut state)
        .await
        .map_err(|_closed| CloseReason::Local)?;
    // why: the receive buffer isn't zeroed, which saves 1.4 to 1.5 us per V4 Pro decode frame and 28 to 30 us per
    // 7.3 MB prefill chunk; its length counts only the bytes this read writes, so safe code never reads a byte the read
    // didn't write, and the frame reaches the engine only once all `length` of them are in
    lent.read_frame(&prefix, length, reader)
        .await
        .map_err(|error| {
            // why: a stream that ends inside a frame, or a frame its buffer can't hold, is the peer's fault; any other
            // error is the stream's own failure, a lost connection among them
            if matches!(
                error.kind(),
                std::io::ErrorKind::UnexpectedEof | std::io::ErrorKind::InvalidInput
            ) {
                CloseReason::Protocol(format!(
                    "a {priority:?} frame of {length} bytes ended early: {error}"
                ))
            } else {
                CloseReason::io(format_args!("reading a {priority:?} frame body"), &error)
            }
        })?;
    Ok((lent, first_byte_at, Instant::now()))
}

/// Read a pad's `length` bytes and drop them, refusing a pad longer than a decode frame may be before reading any.
async fn drop_pad(
    shared: &InboundShared,
    reader: &mut Reader,
    length: u32,
) -> Result<(), CloseReason> {
    let whole = usize_from(length).saturating_add(PREFIX_LEN);
    check_length(&shared.config, Priority::Decode, whole)
        .map_err(|error| CloseReason::Protocol(format!("a pad is refused: {error}")))?;
    if length == 0 {
        return Ok(());
    }
    let body = u64::from(length);
    let dropped = tokio::io::copy(&mut (&mut *reader).take(body), &mut tokio::io::sink())
        .await
        .map_err(|error| CloseReason::io("reading a pad", &error))?;
    if dropped < body {
        return Err(CloseReason::Protocol(format!(
            "a pad of {length} bytes ended after {dropped}"
        )));
    }
    Ok(())
}

/// The whole frame's length from its prefix, or the reason to close the link.
fn frame_length(
    shared: &InboundShared,
    priority: Priority,
    prefix: &[u8; PREFIX_LEN],
) -> Result<usize, CloseReason> {
    let parsed = read_prefix(prefix).map_err(|error| {
        CloseReason::Protocol(format!("a {priority:?} prefix is refused: {error}"))
    })?;
    let length = u64::from(parsed.header_length)
        .saturating_add(u64::from(parsed.payload_length))
        .saturating_add(u64::try_from(PREFIX_LEN).unwrap_or(u64::MAX));
    let length = usize::try_from(length).unwrap_or(usize::MAX);
    check_length(&shared.config, priority, length)
        .map_err(|error| CloseReason::Protocol(error.to_string()))?;
    Ok(length)
}

/// A credit writer grants the window, then the consumed count plus the window after each consumed
/// frame. A grant that a sender which stopped reading has blocked races the link's close, like
/// every other wait on a stream. A sender that stops reading the credit stream, as a closing sender
/// does while it ends its frame streams, ends only the grants. The frame streams still carry its
/// last frames, and their ends name the close.
pub(crate) async fn grants(shared: Arc<InboundShared>, priority: Priority, mut writer: Writer) {
    let lane = shared.lane(priority);
    let window = shared.window(priority);
    let mut consumed = lane.consumed.subscribe();
    let mut state = shared.state.subscribe();
    loop {
        let limit = (*consumed.borrow_and_update()).saturating_add(window);
        let granted = tokio::select! {
            biased;
            _closed = until_closed(&mut state) => break,
            granted = grant(&mut writer, limit) => granted,
        };
        if let Err(error) = granted {
            if stopped_by_peer(&error) {
                return;
            }
            shared.close(CloseReason::io(
                format_args!("writing a {priority:?} credit grant"),
                &error,
            ));
            return;
        }
        tokio::select! {
            biased;
            _closed = until_closed(&mut state) => break,
            changed = consumed.changed() => {
                if changed.is_err() {
                    return;
                }
            }
        }
    }
    // why: the link is closed; ending the stream tells the sender, and a failed shutdown changes nothing
    writer.shutdown().await.unwrap_or_else(drop);
}

/// Write one credit grant and flush it.
async fn grant(writer: &mut Writer, limit: u64) -> std::io::Result<()> {
    writer.write_all(&encode_credit(limit)).await?;
    writer.flush().await
}

/// How a write that failed because the peer stopped reading the stream is reported depends on the
/// adapter. QUIC reports the peer's stop, TCP reports a reset from the peer's closed socket as a
/// reset connection, and the in-process pipe reports its dropped reader as a broken pipe.
fn stopped_by_peer(error: &std::io::Error) -> bool {
    matches!(
        error.kind(),
        std::io::ErrorKind::ConnectionReset | std::io::ErrorKind::BrokenPipe
    )
}
