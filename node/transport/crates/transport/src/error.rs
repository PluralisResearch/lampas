//! Why a transport call failed, and why a link closed.
//!
//! A link that a failed stream closes names the failure's cause from a closed set. On QUIC it is read from the
//! connection's error that noq's stream errors carry inside the `io::Error`; on TLS from the rustls error inside it or
//! the TLS stream's own marker for an end without `close_notify`; on TCP and TLS from the kernel's error kind. The
//! error's text shows only the outer error ("connection lost"), so the cause comes from the error's type, never its
//! text.

use std::fmt;
use std::net::{IpAddr, SocketAddr};

use iroh::endpoint::{ConnectionError, ReadError, WriteError};
use rustls::AlertDescription;

use crate::path::{LinkFault, LinkPath, PATH_LEFT, PATH_REFUSED, render};
use crate::port::{Incarnation, Priority};

/// Why a link closed. The detail names what the peer sent or what failed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CloseReason {
    /// This side closed the link.
    Local,
    /// The peer ended its streams at a frame boundary.
    Peer,
    /// The peer broke the link protocol, with a malformed hello, a refused prefix, a credit limit
    /// that moved backwards, or more frames than it was granted.
    Protocol(String),
    /// A stream failed underneath the link.
    Io {
        /// Why the stream failed.
        cause: IoCause,
        /// What the link was doing on the stream, and the stream error's text.
        detail: String,
    },
}

impl CloseReason {
    /// The close's kind in snake case, as a record names it: `local`, `peer`, `protocol` or `io`.
    #[must_use]
    pub const fn kind(&self) -> &'static str {
        match self {
            Self::Local => "local",
            Self::Peer => "peer",
            Self::Protocol(_) => "protocol",
            Self::Io { .. } => "io",
        }
    }

    /// The close's cause in snake case, as a record names it: an I/O close's [`IoCause::name`], `none` for any other.
    #[must_use]
    pub const fn cause(&self) -> &'static str {
        match self {
            Self::Io { cause, .. } => cause.name(),
            Self::Local | Self::Peer | Self::Protocol(_) => "none",
        }
    }

    /// The reason with `held` in place of [`IoCause::LocallyClosed`]: on an open link only a close the transport made
    /// on purpose, such as a watchdog's, closes the connection locally, and the cause it held names why.
    pub(crate) fn holding(self, held: Option<IoCause>) -> Self {
        match (self, held) {
            (
                Self::Io {
                    cause: IoCause::LocallyClosed,
                    detail,
                },
                Some(cause),
            ) => Self::Io { cause, detail },
            (reason, _held) => reason,
        }
    }

    /// The close a failed stream gives its link: the cause `error` carries, and a detail naming what the link was
    /// `doing` on the stream.
    pub(crate) fn io(doing: impl fmt::Display, error: &std::io::Error) -> Self {
        Self::Io {
            cause: IoCause::of(error),
            detail: format!("{doing}: {error}"),
        }
    }
}

/// Why a stream failed underneath a link. A QUIC or TLS stream's error names it, and so does a TCP stream's reset or
/// timeout; an in-process stream's error is [`IoCause::Other`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IoCause {
    /// No packet came from the peer within the idle timeout, or on TCP and TLS within the user timeout or the
    /// keep-alive probes.
    TimedOut,
    /// The peer reset the connection, as a peer that lost the connection's state does (a stateless reset, or a TCP
    /// reset).
    Reset,
    /// The peer closed the connection, through its application or its QUIC stack, or ended a stream of it by
    /// resetting the stream or stopping its reads; on TLS, any alert but `access_denied`.
    ClosedByPeer,
    /// A TLS record failed its authentication tag, as a record changed on the path does.
    BadRecord,
    /// The peer's TLS stack refused this side's key with `access_denied`, since its manifest names another key for
    /// this side.
    KeyRefused,
    /// A TLS connection ended without `close_notify`, so its end may have cut what the peer sent.
    Truncated,
    /// This side's QUIC stack closed the connection on a transport error: a peer's breach of the QUIC protocol or a
    /// limit of this side's own.
    TransportError,
    /// This side closed the connection while the stream was in use.
    LocallyClosed,
    /// The peer refused the link when it started, since the link had a path outside the peer's manifest entry for
    /// this side.
    PathRefused,
    /// The link opened or selected a path outside its manifest entry's addresses, and a watchdog closed it, at this
    /// side or at the peer.
    PathLeft,
    /// Any other failure: a stream already closed, a QUIC version the two sides don't share, this side's connection
    /// ids used up, a stream that accepted no bytes, any other TLS error, or a TCP or in-process stream's error of
    /// another kind.
    Other,
}

impl IoCause {
    /// The cause in snake case, as a record names it, such as `timed_out`.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::TimedOut => "timed_out",
            Self::Reset => "reset",
            Self::ClosedByPeer => "closed_by_peer",
            Self::BadRecord => "bad_record",
            Self::KeyRefused => "key_refused",
            Self::Truncated => "truncated",
            Self::TransportError => "transport_error",
            Self::LocallyClosed => "locally_closed",
            Self::PathRefused => "path_refused",
            Self::PathLeft => "path_left",
            Self::Other => "other",
        }
    }

    /// The cause a stream error carries. noq converts its read and write errors into the `io::Error` with the error
    /// inside, and a lost connection's error names why it was lost. tokio-rustls carries rustls's error inside, and
    /// the TLS stream's read half carries [`Truncated`] for an end without `close_notify`. Any other error, the
    /// kernel's on a TCP or TLS stream among them, is named by its kind.
    #[must_use]
    pub(crate) fn of(error: &std::io::Error) -> Self {
        let Some(inner) = error.get_ref() else {
            return Self::of_kind(error.kind());
        };
        if let Some(tls) = inner.downcast_ref::<rustls::Error>() {
            return Self::of_tls(tls);
        }
        if inner.is::<Truncated>() {
            return Self::Truncated;
        }
        if let Some(read) = inner.downcast_ref::<ReadError>() {
            return match read {
                ReadError::ConnectionLost(lost) => Self::lost(lost),
                ReadError::Reset(_) => Self::ClosedByPeer,
                ReadError::ClosedStream | ReadError::ZeroRttRejected => Self::Other,
            };
        }
        if let Some(write) = inner.downcast_ref::<WriteError>() {
            return match write {
                WriteError::ConnectionLost(lost) => Self::lost(lost),
                WriteError::Stopped(_) => Self::ClosedByPeer,
                WriteError::ClosedStream | WriteError::ZeroRttRejected => Self::Other,
            };
        }
        Self::of_kind(error.kind())
    }

    /// The cause a kernel's error kind names: a reset, or a timeout of the user timeout or the keep-alive probes.
    fn of_kind(kind: std::io::ErrorKind) -> Self {
        if kind == std::io::ErrorKind::ConnectionReset {
            Self::Reset
        } else if kind == std::io::ErrorKind::TimedOut {
            Self::TimedOut
        } else {
            Self::Other
        }
    }

    /// The cause a rustls error names: a record that failed its tag (rustls answers `bad_record_mac`), the peer's
    /// `access_denied`, which its key verifier sends for a key its manifest doesn't name, and any other alert.
    #[expect(
        clippy::wildcard_enum_match_arm,
        reason = "rustls::Error is non-exhaustive, and its other variants (a malformed message, a peer that broke the \
                  protocol, a local limit) name no cause the link's record distinguishes"
    )]
    fn of_tls(error: &rustls::Error) -> Self {
        match error {
            rustls::Error::DecryptError => Self::BadRecord,
            rustls::Error::AlertReceived(alert) if *alert == AlertDescription::AccessDenied => {
                Self::KeyRefused
            }
            rustls::Error::AlertReceived(_) => Self::ClosedByPeer,
            _ => Self::Other,
        }
    }

    /// Why a connection was lost. A peer's application close names a path refusal or a watchdog's close by its code,
    /// and every other code is a plain close by the peer.
    fn lost(error: &ConnectionError) -> Self {
        match error {
            ConnectionError::TimedOut => Self::TimedOut,
            ConnectionError::Reset => Self::Reset,
            ConnectionError::ApplicationClosed(close) if close.error_code == PATH_REFUSED.0 => {
                Self::PathRefused
            }
            ConnectionError::ApplicationClosed(close) if close.error_code == PATH_LEFT.0 => {
                Self::PathLeft
            }
            ConnectionError::ConnectionClosed(_) | ConnectionError::ApplicationClosed(_) => {
                Self::ClosedByPeer
            }
            ConnectionError::TransportError(_) => Self::TransportError,
            ConnectionError::LocallyClosed => Self::LocallyClosed,
            ConnectionError::VersionMismatch | ConnectionError::CidsExhausted => Self::Other,
        }
    }
}

/// Why a transport call failed.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum Error {
    /// The link is closed; every wait on it ends with this.
    #[error("the link is closed: {0:?}")]
    Closed(CloseReason),
    /// A buffer, frame or ticket of one link incarnation was handed to another.
    #[error("incarnation {found:?} handed to the link of incarnation {link:?}")]
    StaleIncarnation {
        /// The incarnation of the link that was called.
        link: Incarnation,
        /// The incarnation the buffer or ticket belongs to.
        found: Incarnation,
    },
    /// A frame longer than its priority allows.
    #[error("a {priority:?} frame of {length} bytes exceeds the bound of {limit}")]
    FrameTooLarge {
        /// The frame's priority.
        priority: Priority,
        /// Its length in bytes.
        length: u64,
        /// The bound for that priority.
        limit: u64,
    },
    /// A buffer is sent before the bytes are filled in, or still exported to a reader.
    #[error("the buffer is not ready to send: {0}")]
    NotReady(String),
    /// The frame was cancelled before any byte of it was written.
    #[error("the frame was cancelled before it was written")]
    Cancelled,
    /// A wait passed its deadline.
    #[error("no answer within the deadline")]
    Timeout,
    /// A link could not be opened or accepted.
    #[error("the link could not be established: {0}")]
    Connect(String),
    /// The endpoint's listener failed with an error that is not one incoming connection's, descriptor exhaustion or
    /// a task of its acceptor that panicked among them, so the endpoint accepts no more links.
    #[error("the endpoint stopped accepting links: its listener failed: {0}")]
    Listener(String),
    /// A link was refused when it started, its connection closed with a named code, since the link had a path its
    /// peer's manifest entry doesn't allow.
    #[error(
        "the link with {peer} was refused ({}): it had a path to {}, outside its manifest's addresses {}",
        .fault.code(),
        render(&.path.remote),
        .path.allowed
    )]
    LinkRefused {
        /// Why it was refused.
        fault: LinkFault,
        /// The peer's endpoint id.
        peer: iroh::EndpointId,
        /// The check's record: the bound address, the address outside the set, and the set.
        path: Box<LinkPath>,
    },
    /// A setting is outside its range, so no endpoint was built.
    #[error("the setting {setting} is {value}, outside its range of {range}")]
    Setting {
        /// The setting, named as its field is.
        setting: &'static str,
        /// The value given.
        value: String,
        /// The values the setting accepts.
        range: String,
    },
    /// A dialled peer's TLS handshake presented another key than the one its manifest entry names, so the handshake
    /// failed before its signature was checked and no byte of the link left.
    #[error(
        "the peer at {address} presented {}, not the manifest's key {}",
        .presented.map_or_else(|| "no Ed25519 key".to_owned(), |key| format!("key {}", short_key(&key))),
        short_key(.expected)
    )]
    WrongKey {
        /// Where the peer was dialled.
        address: SocketAddr,
        /// The Ed25519 key it presented, if what it presented was one.
        presented: Option<[u8; 32]>,
        /// The key its manifest entry names.
        expected: [u8; 32],
    },
}

/// A key's first 12 hex digits, as a message names it.
#[must_use]
pub fn short_key(key: &[u8; 32]) -> String {
    let mut digits = crate::tls::hex(key);
    digits.truncate(12);
    digits
}

/// Why the TLS acceptor refused a connection before it became a link.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RefusalReason {
    /// It came from an IP that no expected peer's entry names, and closed before its handshake.
    AddressRefused,
    /// Its handshake presented a key that no expected peer at its IP holds, and the acceptor's verifier refused it with
    /// `access_denied`.
    UnexpectedPeer,
    /// Its handshake failed otherwise: no key, TLS 1.2 alone, plaintext, another protocol, or the dialler's own refusal.
    HandshakeFailed,
}

impl RefusalReason {
    /// The reason in snake case, as a record and the engine's `stage.frame.refused` event name it.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::AddressRefused => "address_refused",
            Self::UnexpectedPeer => "unexpected_peer",
            Self::HandshakeFailed => "handshake_failed",
        }
    }
}

/// The acceptor's cumulative count of one reason's refusals from one source IP. A source past the first the record
/// holds, the accept backlog's number, counts in its reason's pooled entry, whose source is none.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Refusal {
    /// Why the connections were refused.
    pub reason: RefusalReason,
    /// The IP they came from; none for the pooled entry.
    pub source: Option<IpAddr>,
    /// How many, since the endpoint bound.
    pub count: u64,
}

/// What a TLS stream's read half carries for a connection that ended without `close_notify`, which rustls reports as
/// an unexpected end and the link machine would read, at a frame boundary, as the peer's clean close.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("the connection ended without TLS's close_notify")]
pub(crate) struct Truncated;

#[cfg(test)]
#[expect(
    non_snake_case,
    reason = "the assertion id leads each test name, joined to the rest by a double underscore"
)]
mod tests {
    use std::io;

    use iroh::endpoint::{
        ApplicationClose, ConnectionError, ReadError, TransportError, TransportErrorCode, VarInt,
        WriteError,
    };

    use rustls::AlertDescription;

    use super::{IoCause, Truncated};

    /// Each stream error a QUIC link can fail with names its cause as the stream's error and the connection's error
    /// under it say, and an error that carries no noq error is `Other`. A peer's application close with code 2 is a
    /// path refusal, with code 3 a watchdog's close, and with any other code a plain close, so a refused or moved link
    /// is never read as a peer that just closed. A wrong arm, a dropped branch or a mapping that returns one cause for
    /// everything would label a lost link wrongly, which nothing else would notice.
    #[test]
    fn close_1__every_quic_stream_error_names_its_cause() {
        let lost = |error: ConnectionError| io::Error::from(ReadError::ConnectionLost(error));
        let closed_with = |code: u32| {
            ConnectionError::ApplicationClosed(ApplicationClose {
                error_code: VarInt::from_u32(code),
                reason: b"done".to_vec().into(),
            })
        };
        let protocol_fault = ConnectionError::TransportError(TransportError::new(
            TransportErrorCode::PROTOCOL_VIOLATION,
            "a frame out of order".to_owned(),
        ));
        let cases = [
            (
                "read, timed out",
                lost(ConnectionError::TimedOut),
                IoCause::TimedOut,
            ),
            (
                "read, stateless reset",
                lost(ConnectionError::Reset),
                IoCause::Reset,
            ),
            (
                "read, the peer's close",
                lost(closed_with(0)),
                IoCause::ClosedByPeer,
            ),
            (
                "read, the accept queue full",
                lost(closed_with(1)),
                IoCause::ClosedByPeer,
            ),
            (
                "read, the peer's path refusal",
                lost(closed_with(2)),
                IoCause::PathRefused,
            ),
            (
                "write, the peer's watchdog",
                io::Error::from(WriteError::ConnectionLost(closed_with(3))),
                IoCause::PathLeft,
            ),
            (
                "read, an unknown code",
                lost(closed_with(4)),
                IoCause::ClosedByPeer,
            ),
            (
                "read, a transport error",
                lost(protocol_fault),
                IoCause::TransportError,
            ),
            (
                "read, this side's close",
                lost(ConnectionError::LocallyClosed),
                IoCause::LocallyClosed,
            ),
            (
                "read, connection ids used up",
                lost(ConnectionError::CidsExhausted),
                IoCause::Other,
            ),
            (
                "read, the stream reset",
                io::Error::from(ReadError::Reset(VarInt::from_u32(0))),
                IoCause::ClosedByPeer,
            ),
            (
                "read, a closed stream",
                io::Error::from(ReadError::ClosedStream),
                IoCause::Other,
            ),
            (
                "write, timed out",
                io::Error::from(WriteError::ConnectionLost(ConnectionError::TimedOut)),
                IoCause::TimedOut,
            ),
            (
                "write, the stream stopped",
                io::Error::from(WriteError::Stopped(VarInt::from_u32(0))),
                IoCause::ClosedByPeer,
            ),
        ];
        for (case, error, cause) in cases {
            assert_eq!(IoCause::of(&error), cause, "{case}: {error}");
        }
    }

    /// Each error a TCP or TLS stream fails with names its cause: the kernel's reset and timeout by their kind, a
    /// record that failed its tag as `BadRecord`, the peer's `access_denied` as `KeyRefused` (its verifier's refusal of
    /// this side's key), any other alert as `ClosedByPeer`, the read half's marker for an end without `close_notify` as
    /// `Truncated`, and anything else as `Other`. A mapping that read every TCP error as `Other`, or an alert as a
    /// refused key, would send a run's diagnosis of its lost link the wrong way.
    #[test]
    fn close_2__every_tcp_and_tls_stream_error_names_its_cause() {
        let tls = |error: rustls::Error| io::Error::new(io::ErrorKind::InvalidData, error);
        let cases = [
            (
                "a TCP reset",
                io::Error::from(io::ErrorKind::ConnectionReset),
                IoCause::Reset,
            ),
            (
                "the user timeout",
                io::Error::from(io::ErrorKind::TimedOut),
                IoCause::TimedOut,
            ),
            (
                "a reset with a message",
                io::Error::new(io::ErrorKind::ConnectionReset, "reset by the kernel"),
                IoCause::Reset,
            ),
            (
                "a broken pipe",
                io::Error::from(io::ErrorKind::BrokenPipe),
                IoCause::Other,
            ),
            (
                "a record that failed its tag",
                tls(rustls::Error::DecryptError),
                IoCause::BadRecord,
            ),
            (
                "the peer refused this side's key",
                tls(rustls::Error::AlertReceived(AlertDescription::AccessDenied)),
                IoCause::KeyRefused,
            ),
            (
                "another alert",
                tls(rustls::Error::AlertReceived(
                    AlertDescription::HandshakeFailure,
                )),
                IoCause::ClosedByPeer,
            ),
            (
                "an end without close_notify",
                io::Error::new(io::ErrorKind::ConnectionAborted, Truncated),
                IoCause::Truncated,
            ),
            (
                "another TLS error",
                tls(rustls::Error::InvalidMessage(
                    rustls::InvalidMessage::InvalidContentType,
                )),
                IoCause::Other,
            ),
        ];
        for (case, error, cause) in cases {
            assert_eq!(IoCause::of(&error), cause, "{case}: {error}");
        }
    }
}
