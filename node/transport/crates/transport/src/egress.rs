//! The sending side's tasks are the egress owner, the one writer of both streams, and the two
//! credit readers.
//!
//! The egress owner writes a decode frame whole as soon as it has credit. It writes a prefill frame
//! in slices of at most `prefill_queue_limit_bytes`, each through one cancel-safe `write`, and
//! between slices it gives way to any decode frame with credit, so the bytes the transport itself
//! queues ahead of a decode frame are at most one slice (64 KiB in production). The bytes
//! the stream below accepted go beyond that bound. On TCP and TLS, decode has its own connection,
//! so no prefill byte in a kernel queue is ahead of a decode frame, and QUIC's stream priorities
//! send decode data first. The flush after a prefill frame's last slice gives way to a decode frame
//! too, since a TLS stream's flush waits while its socket is full. On a link with the keep-warm on, the owner also
//! writes each pad on the decode stream once it falls due ([`crate::keep_warm`]), before the next prefill slice.
//!
//! Every wait of these tasks on a stream races the link's close. A fault, a credit fault on one stream or the peer's
//! close, ends a write that a peer which stopped reading has blocked, so the frame being written ends with the close
//! and its buffer returns, and a credit reader stops at once instead of holding its stream open. A close through
//! [`crate::Outbound::close`] is graceful instead. The owner finishes the frames it started, decode first, before it
//! ends both frame streams, and cuts only what their streams have not accepted by one deadline, the close timeout after
//! the close. Each credit reader reads the receiver's credit stream to its end, discarding it, for at most the close
//! timeout after the frame streams ended, before the stream is dropped. The receiver ends its credit streams only once
//! it has read both frame streams to their ends, so their end tells the sender that every frame arrived; and on TCP a
//! socket closed with bytes unread, or one that a grant reaches after the close, resets the connection, and the reset
//! discards the frame bytes the receiver has not yet acknowledged.

use std::sync::Arc;
use std::time::Duration;

use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::sync::watch;
use tokio::time::Instant;

use crate::error::{CloseReason, Error, IoCause};
use crate::keep_warm::{Pads, write_pad};
use crate::link::{Reader, Writer, until_closed, usize_from};
use crate::outbound::{OutboundShared, Submitted};
use crate::port::{LinkState, Priority};
use crate::queue::Next;
use crate::wire::{CREDIT_LEN, decode_credit};

/// A prefill frame partly written.
struct InProgress {
    item: Submitted,
    offset: usize,
}

/// When a local close cuts the frames the egress owner is still writing, one deadline covers all of
/// them. It is the close timeout after the owner first saw the close.
struct Cut {
    close_timeout: Duration,
    at: Option<Instant>,
}

impl Cut {
    /// The deadline, fixed the first time it is asked for.
    fn deadline(&mut self) -> Instant {
        *self.at.get_or_insert_with(|| {
            let now = Instant::now();
            // invariant: the close timeout is at most its production value, 3 s, so the sum never overflows and the
            // fallback is never taken
            now.checked_add(self.close_timeout).unwrap_or(now)
        })
    }
}

/// The egress owner is the only task that writes to the link's two streams; `pads` is the keep-warm's record of what
/// the link sent, which never falls due on a link that doesn't pad.
pub(crate) async fn owner(
    shared: Arc<OutboundShared>,
    mut decode: Writer,
    mut prefill: Writer,
    mut pads: Pads,
) {
    let slice_limit = usize_from(shared.config.prefill_queue_limit_bytes.value);
    let mut state = shared.state.subscribe();
    let mut cut = Cut {
        close_timeout: shared.config.close_timeout.value,
        at: None,
    };
    let mut current: Option<InProgress> = None;
    let reason = loop {
        let wake = shared.wake.notified();
        tokio::pin!(wake);
        wake.as_mut().enable();
        let decoded = decode_step(&shared, &mut state, &mut cut, &mut decode, &mut pads).await;
        let due = match decoded {
            Decode::Wrote => continue,
            Decode::Closed(reason) => break reason,
            Decode::Idle { due } => due,
        };
        if current.is_none() {
            match shared.take_ready(Priority::Prefill) {
                Next::Ready(item) => current = Some(InProgress { item, offset: 0 }),
                Next::Closed(reason) => break reason,
                Next::Waiting => {}
            }
        }
        let Some(progress) = current.as_mut() else {
            tokio::select! {
                () = wake => {}
                () = until_due(due) => {}
            }
            continue;
        };
        let length = progress.item.buffer.bytes().len();
        let start = progress.offset;
        if start < length {
            let stop = start.saturating_add(slice_limit).min(length);
            let outcome = {
                let slice = progress.item.buffer.bytes().get(start..stop).unwrap_or(&[]);
                // why: a decode frame, a credit, a pad falling due or the close wakes the owner between slices, and
                // a dropped `write` wrote nothing, so the frame goes on from the same offset, either in the next slice
                // or after a close in the finish below.
                tokio::select! {
                    biased;
                    _closed = until_closed(&mut state) => None,
                    () = &mut wake => None,
                    () = until_due(due) => None,
                    written = prefill.write(slice) => Some(written),
                }
            };
            match outcome {
                None => {}
                Some(Ok(0)) => shared.close(CloseReason::Io {
                    cause: IoCause::Other,
                    detail: "the prefill stream accepted no bytes".to_owned(),
                }),
                Some(Ok(count)) => {
                    progress.offset = start.saturating_add(count);
                    pads.prefill_slice();
                }
                Some(Err(error)) => {
                    shared.close(CloseReason::io("writing a prefill frame", &error));
                }
            }
            if progress.offset < length {
                continue;
            }
        }
        // why: the stream has taken the frame's last slice, so the flush comes in the step that wrote it, before the
        // owner reads the close again: a flush that completes at once ends the frame written even after the peer's
        // close, since a peer that refuses the whole frame closes once it has read it, and a sender the OS took the
        // CPU from would see that close first. A flush that waits, as a TLS stream's does while its socket is full,
        // gives way to a decode frame or a pad and resumes in a later step; dropping it loses nothing, since the stream
        // keeps the bytes it took. The slice this step wrote may have reopened the pads' window, so the flush waits on
        // their due time read again, not the one read before the slice
        let flushed = tokio::select! {
            biased;
            flushed = prefill.flush() => Some(Ok(flushed)),
            reason = until_cut(&mut state, &mut cut) => Some(Err(reason)),
            () = &mut wake => None,
            () = until_due(pads.due(Instant::now())) => None,
        };
        if let Some(flushed) = flushed
            && let Some(done) = current.take()
        {
            end(&shared, done.item, flushed);
        }
    };
    if let Some(progress) = current.take() {
        let finished = if reason == CloseReason::Local {
            // invariant: the offset is at most the length, the length itself for a frame whose flush the close
            // interrupted, so the rest is empty or the unwritten bytes and the fallback, which would report written a
            // frame whose rest never went out, is never taken
            let rest = progress
                .item
                .buffer
                .bytes()
                .get(progress.offset..)
                .unwrap_or(&[]);
            tokio::select! {
                biased;
                reason = until_cut(&mut state, &mut cut) => Err(reason),
                finished = write_whole(&mut prefill, rest) => Ok(finished),
            }
        } else {
            Err(reason)
        };
        end(&shared, progress.item, finished);
    }
    // why: the link is closed; the peer learns it from the streams ending, and a failed shutdown changes nothing. The
    // two end together, so a close waits for the later of the peer's acknowledgements, not for both in turn
    let (decode_ended, prefill_ended) = tokio::join!(decode.shutdown(), prefill.shutdown());
    decode_ended.unwrap_or_else(drop);
    prefill_ended.unwrap_or_else(drop);
    shared.frame_streams_ended.send_replace(true);
}

/// Resolve with the reason once a write that the close interrupts is cut. It resolves at once after
/// a fault or the peer's close, as [`until_closed`] does, and after a local close only at the cut's
/// deadline. The frame being written goes on until its stream has accepted it whole or the deadline
/// has passed.
async fn until_cut(state: &mut watch::Receiver<LinkState>, cut: &mut Cut) -> CloseReason {
    let reason = until_closed(state).await;
    if reason == CloseReason::Local {
        tokio::time::sleep_until(cut.deadline()).await;
    }
    reason
}

/// What the egress owner's step on the decode stream did.
enum Decode {
    /// It took a decode frame or wrote a pad, so the owner looks at the decode stream again before prefill.
    Wrote,
    /// The link closed, with this reason, and no frame is left queued.
    Closed(CloseReason),
    /// Nothing was ready; the next pad falls due at `due`, or never when none.
    Idle { due: Option<Instant> },
}

/// Write the decode stream's next item: the front decode frame when it has credit, or else the pad that has fallen
/// due. Each is written whole, and a close cuts it as the close cuts a frame; a failed pad write closes the link as a
/// failed frame write does.
async fn decode_step(
    shared: &OutboundShared,
    state: &mut watch::Receiver<LinkState>,
    cut: &mut Cut,
    decode: &mut Writer,
    pads: &mut Pads,
) -> Decode {
    match shared.take_ready(Priority::Decode) {
        Next::Ready(item) => {
            let written = tokio::select! {
                biased;
                reason = until_cut(state, cut) => Err(reason),
                written = write_whole(decode, item.buffer.bytes()) => Ok(written),
            };
            if matches!(written, Ok(Ok(()))) {
                pads.decode_frame(item.buffer.bytes().len());
            }
            end(shared, item, written);
            return Decode::Wrote;
        }
        Next::Closed(reason) => return Decode::Closed(reason),
        Next::Waiting => {}
    }
    let now = Instant::now();
    let due = pads.due(now);
    if due.is_none_or(|due| due > now) {
        return Decode::Idle { due };
    }
    let written = tokio::select! {
        biased;
        reason = until_cut(state, cut) => return Decode::Closed(reason),
        written = write_pad(decode, pads.next_length()) => written,
    };
    match written {
        Ok(()) => pads.pad_written(),
        Err(error) => shared.close(CloseReason::io("writing a pad", &error)),
    }
    Decode::Wrote
}

/// Resolve once the pad `due` falls due, and never when none will.
async fn until_due(due: Option<Instant>) {
    match due {
        Some(due) => tokio::time::sleep_until(due).await,
        None => std::future::pending().await,
    }
}

/// Write one whole frame and flush it.
async fn write_whole(writer: &mut Writer, bytes: &[u8]) -> std::io::Result<()> {
    writer.write_all(bytes).await?;
    writer.flush().await
}

/// A frame ends when it is written, and its buffer then returns to the pool. A failed stream closes
/// the link. A close that came first ends the frame with the close's reason.
fn end(
    shared: &OutboundShared,
    item: Submitted,
    written: Result<std::io::Result<()>, CloseReason>,
) {
    match written {
        Ok(Ok(())) => item.finish(Ok(())),
        Ok(Err(error)) => {
            let reason = CloseReason::io("writing a frame", &error);
            shared.close(reason.clone());
            item.finish(Err(Error::Closed(reason)));
        }
        Err(reason) => item.finish(Err(Error::Closed(reason))),
    }
}

/// A credit reader reads the receiver's cumulative limits for one priority until the stream ends or
/// the link closes.
pub(crate) async fn credits(shared: Arc<OutboundShared>, priority: Priority, mut reader: Reader) {
    let lane = shared.lane(priority);
    let mut state = shared.state.subscribe();
    let mut grant = [0_u8; CREDIT_LEN];
    loop {
        // why: `read_exact` is not cancel-safe, so the close ends this reader's grants for good
        // rather than cancelling the read. After a local close the rest of the stream is read and
        // discarded, and after any other cause the stream is dropped.
        let read = tokio::select! {
            biased;
            reason = until_closed(&mut state) => {
                if reason == CloseReason::Local {
                    drain_credits(&shared, &mut reader).await;
                }
                return;
            }
            read = reader.read_exact(&mut grant) => read,
        };
        match read {
            Ok(_) => {
                let limit = decode_credit(grant);
                let previous = *lane.limit.borrow();
                if limit < previous {
                    shared.close(CloseReason::Protocol(format!(
                        "the {priority:?} credit limit moved back from {previous} to {limit}"
                    )));
                    return;
                }
                lane.limit.send_replace(limit);
                shared.wake.notify_one();
            }
            Err(error) if error.kind() == std::io::ErrorKind::UnexpectedEof => {
                shared.close(CloseReason::Peer);
                return;
            }
            Err(error) => {
                shared.close(CloseReason::io(
                    format_args!("reading {priority:?} credits"),
                    &error,
                ));
                return;
            }
        }
    }
}

/// After a local close, read a credit stream to its end, discarding what arrives, so the stream is never dropped with
/// bytes unread. The wait ends at the stream's end or a failed read, or, for a receiver that never ends its credit
/// stream, the close timeout after the egress owner has ended both frame streams.
async fn drain_credits(shared: &OutboundShared, reader: &mut Reader) {
    let mut ended = shared.frame_streams_ended.subscribe();
    let mut discarded = [0_u8; CREDIT_LEN];
    let mut to_end = std::pin::pin!(async {
        // why: a grant after the close changes nothing, and a failed read ends the stream as surely as its end does
        while matches!(reader.read(&mut discarded).await, Ok(count) if count > 0) {}
    });
    tokio::select! {
        () = &mut to_end => return,
        // invariant: the watch's sender lives in the link's shared state, which this task holds, so the wait never
        // ends with the sender gone
        _ended = ended.wait_for(|ended| *ended) => {}
    }
    // why: the bound only ends the wait for a receiver that never ends its credit stream, which is dropped next
    // whichever came first
    tokio::time::timeout(shared.config.close_timeout.value, to_end)
        .await
        .unwrap_or_else(drop);
}
