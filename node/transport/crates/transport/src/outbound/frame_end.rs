//! The egress owner's end of a prefill frame against the peer's close, which these cases reach through the link's
//! shared state; apart from `tests` so the module stays under the file-size limit.

use std::io;
use std::pin::Pin;
use std::sync::{Arc, OnceLock};
use std::task::{Context, Poll, ready};

use pluralis_frame::{PREFIX_LEN, write_prefix};
use tokio::io::{AsyncWrite, AsyncWriteExt, DuplexStream, WriteHalf};

use super::{Outbound, OutboundShared};
use crate::config::PRODUCTION;
use crate::error::CloseReason;
use crate::link::Stream;
use crate::port::{Incarnation, Priority};
use crate::wire::{HELLO_LEN, encode_credit};

/// A prefill stream's write half that closes the link as its peer's close does, inside the write that takes the
/// stream's last expected byte, so the close lands before the egress owner's next step.
struct ClosesOnLastByte {
    writer: WriteHalf<DuplexStream>,
    left: usize,
    link: Arc<OnceLock<Arc<OutboundShared>>>,
}

impl AsyncWrite for ClosesOnLastByte {
    fn poll_write(
        self: Pin<&mut Self>,
        context: &mut Context<'_>,
        bytes: &[u8],
    ) -> Poll<io::Result<usize>> {
        let this = self.get_mut();
        let written = ready!(Pin::new(&mut this.writer).poll_write(context, bytes))?;
        this.left = this.left.saturating_sub(written);
        if this.left == 0
            && let Some(shared) = this.link.get()
        {
            shared.close(CloseReason::Peer);
        }
        Poll::Ready(Ok(written))
    }

    fn poll_flush(self: Pin<&mut Self>, context: &mut Context<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.get_mut().writer).poll_flush(context)
    }

    fn poll_shutdown(self: Pin<&mut Self>, context: &mut Context<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.get_mut().writer).poll_shutdown(context)
    }
}

/// A prefill frame whose last byte its stream took ends written though the peer's close lands before the egress
/// owner's next step, as when a receiver reads the frame whole, refuses it and closes while the sender's thread is
/// descheduled. An owner that read the close before the flush reported a frame its receiver had read whole as never
/// written, which failed STAGE-WIRE's refused prefill frames now and then.
#[tokio::test]
async fn lifetime_13__a_prefill_frame_its_stream_took_whole_ends_written_though_the_peer_closes_next()
 {
    const FRAME: usize = PREFIX_LEN + 32 + 64;
    let (decode_near, _decode_far) = tokio::io::duplex(1_024);
    let (prefill_near, mut prefill_far) = tokio::io::duplex(1_024);
    let link = Arc::new(OnceLock::new());
    let (decode_reader, decode_writer) = tokio::io::split(decode_near);
    let (prefill_reader, prefill_writer) = tokio::io::split(prefill_near);
    let decode = Stream {
        reader: Box::new(decode_reader),
        writer: Box::new(decode_writer),
    };
    let prefill = Stream {
        reader: Box::new(prefill_reader),
        writer: Box::new(ClosesOnLastByte {
            writer: prefill_writer,
            left: const { HELLO_LEN + FRAME },
            link: Arc::clone(&link),
        }),
    };
    let outbound = Outbound::establish(PRODUCTION, Incarnation(1), decode, prefill, None, None)
        .await
        .unwrap();
    assert!(link.set(Arc::clone(&outbound.shared)).is_ok());
    prefill_far.write_all(&encode_credit(1)).await.unwrap();
    let mut buffer = outbound
        .acquire_buffer(Priority::Prefill, FRAME)
        .await
        .unwrap();
    buffer.bytes_mut()[..PREFIX_LEN].copy_from_slice(&write_prefix(32, 64));
    let mut ticket = outbound.send(buffer).unwrap();

    assert_eq!(ticket.written().await, Ok(()));
}
