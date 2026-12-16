//! A link stream over QUIC: opening one priority's stream on a connection, and the read and write halves that hold
//! the connection open. Ending a write half waits, for at most the idle timeout, until the peer has acknowledged its
//! end, since noq closes a connection the moment its last handle drops.

use std::future::Future;
use std::pin::Pin;
use std::task::{Context, Poll};
use std::time::Duration;

use iroh::endpoint::{Connection, RecvStream, SendStream};
use tokio::io::{AsyncRead, AsyncWrite, ReadBuf};

use crate::config::QuicSettings;
use crate::error::Error;
use crate::link::Stream;
use crate::port::Priority;

/// Open one priority's stream on a connection with its priority set.
pub(super) async fn open_stream(
    connection: &Connection,
    priority: Priority,
    settings: &QuicSettings,
) -> Result<Stream, Error> {
    let (send, receive) = connection
        .open_bi()
        .await
        .map_err(|error| Error::Connect(format!("opening the {priority:?} stream: {error}")))?;
    let level = match priority {
        Priority::Decode => settings.decode_priority.value,
        Priority::Prefill => settings.prefill_priority.value,
    };
    send.set_priority(level).map_err(|error| {
        Error::Connect(format!(
            "setting the {priority:?} stream's priority: {error}"
        ))
    })?;
    Ok(stream(
        connection,
        send,
        receive,
        settings.idle_timeout.value,
    ))
}

/// A link stream from a QUIC stream's halves; ending its write half waits at most `ending_bound` for the peer.
pub(super) fn stream(
    connection: &Connection,
    send: SendStream,
    receive: RecvStream,
    ending_bound: Duration,
) -> Stream {
    Stream {
        reader: Box::new(QuicReader {
            stream: receive,
            _connection: connection.clone(),
        }),
        writer: Box::new(QuicWriter {
            stream: send,
            ending_bound,
            ending: None,
            _connection: connection.clone(),
        }),
    }
}

/// A stream's read half, holding its connection open.
struct QuicReader {
    stream: RecvStream,
    _connection: Connection,
}

impl AsyncRead for QuicReader {
    fn poll_read(
        self: Pin<&mut Self>,
        context: &mut Context<'_>,
        buffer: &mut ReadBuf<'_>,
    ) -> Poll<std::io::Result<()>> {
        <RecvStream as AsyncRead>::poll_read(Pin::new(&mut self.get_mut().stream), context, buffer)
    }
}

/// The wait for a peer to acknowledge the end of a stream.
type Ending = Pin<Box<dyn Future<Output = ()> + Send>>;

/// A stream's write half, holding its connection open.
struct QuicWriter {
    stream: SendStream,
    /// How long ending the stream waits for the peer's acknowledgement is the idle timeout. After
    /// that, a peer that acknowledged nothing counts as a silent path.
    ending_bound: Duration,
    /// That wait, once `shutdown` has finished the stream.
    ending: Option<Ending>,
    _connection: Connection,
}

impl AsyncWrite for QuicWriter {
    fn poll_write(
        self: Pin<&mut Self>,
        context: &mut Context<'_>,
        bytes: &[u8],
    ) -> Poll<std::io::Result<usize>> {
        <SendStream as AsyncWrite>::poll_write(Pin::new(&mut self.get_mut().stream), context, bytes)
    }

    fn poll_flush(self: Pin<&mut Self>, context: &mut Context<'_>) -> Poll<std::io::Result<()>> {
        <SendStream as AsyncWrite>::poll_flush(Pin::new(&mut self.get_mut().stream), context)
    }

    /// Finish the stream, then wait until the peer has acknowledged every byte and the end, has stopped the stream,
    /// or the connection is gone, for at most the idle timeout.
    fn poll_shutdown(self: Pin<&mut Self>, context: &mut Context<'_>) -> Poll<std::io::Result<()>> {
        let this = self.get_mut();
        if this.ending.is_none() {
            this.stream.finish().map_err(std::io::Error::from)?;
            let acknowledged = this.stream.stopped();
            let bound = this.ending_bound;
            this.ending = Some(Box::pin(async move {
                // why: every outcome settles the end (acknowledged, stopped by the peer, the connection lost, or the
                // bound passed), and the stream is dropped next whichever it was
                let _settled = tokio::time::timeout(bound, acknowledged).await;
            }));
        }
        match this.ending.as_mut() {
            Some(ending) => ending.as_mut().poll(context).map(Ok),
            None => Poll::Ready(Ok(())),
        }
    }
}
