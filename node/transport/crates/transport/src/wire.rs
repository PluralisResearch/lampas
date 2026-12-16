//! The link protocol's own bytes are the hello that opens each stream and the credit grant that
//! flows back.
//!
//! The hello is 24 bytes, little-endian like the frame prefix. Its fields are the magic `LMPL`, a
//! u16 version, the priority's code, a reserved zero byte, the u64 incarnation and the u64 link id.
//! A credit grant is one u64, the receiver's cumulative frame limit for that stream. The sender may
//! write frame `n` (counted from 0) only while `n` is below the latest limit. The limit has the
//! shape of QUIC's `MAX_STREAMS` (RFC 9000 section 4.6). It is cumulative, so a repeated or
//! coalesced grant is harmless, and it is monotone, so a grant that moves backwards is a protocol
//! error.
//!
//! A pad may sit between frames on a decode stream: a 14-byte prefix shaped like a frame's, with
//! the magic `LMPP`, a u16 version, a zero u32 where a frame names its header's length, and the
//! u32 count of the bytes that follow, which the receiver reads and drops. A pad takes no credit
//! and no buffer, as QUIC's PING and PADDING frames count against no flow-control limit (RFC 9000
//! sections 19.1 and 19.2). Every build that reads frames reads pads, so a sender may send one
//! without a new hello version.

use pluralis_frame::PREFIX_LEN;
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt};

use crate::error::CloseReason;
use crate::port::{Incarnation, LinkId, Priority};

/// A pad's first four bytes; a frame's are frame v1's magic, `LMPF`.
pub const PAD_MAGIC: [u8; 4] = *b"LMPP";
/// The pad layout this crate reads and writes.
pub const PAD_VERSION: u16 = 1;

/// A pad's prefix, which `length` bytes follow.
#[must_use]
pub fn encode_pad(length: u32) -> [u8; PREFIX_LEN] {
    let [m0, m1, m2, m3] = PAD_MAGIC;
    let [v0, v1] = PAD_VERSION.to_le_bytes();
    let [l0, l1, l2, l3] = length.to_le_bytes();
    [m0, m1, m2, m3, v0, v1, 0, 0, 0, 0, l0, l1, l2, l3]
}

/// The count of bytes a pad's prefix says follow it, or none when `prefix` doesn't start with the pad's magic.
///
/// # Errors
///
/// [`CloseReason::Protocol`] for a pad of another version or with a non-zero reserved field.
pub fn pad_length(prefix: &[u8; PREFIX_LEN]) -> Result<Option<u32>, CloseReason> {
    let [m0, m1, m2, m3, v0, v1, r0, r1, r2, r3, l0, l1, l2, l3] = *prefix;
    if [m0, m1, m2, m3] != PAD_MAGIC {
        return Ok(None);
    }
    let version = u16::from_le_bytes([v0, v1]);
    if version != PAD_VERSION {
        return Err(CloseReason::Protocol(format!(
            "a pad of version {version}; this crate reads {PAD_VERSION}"
        )));
    }
    if [r0, r1, r2, r3] != [0; 4] {
        return Err(CloseReason::Protocol(
            "a pad's reserved field isn't zero".to_owned(),
        ));
    }
    Ok(Some(u32::from_le_bytes([l0, l1, l2, l3])))
}

/// The first four bytes of every link stream.
pub const HELLO_MAGIC: [u8; 4] = *b"LMPL";
/// The link protocol version this crate reads and writes.
pub const HELLO_VERSION: u16 = 1;
/// The hello's length in bytes.
pub const HELLO_LEN: usize = 24;
/// A credit grant's length in bytes.
pub const CREDIT_LEN: usize = 8;

/// A hello says which priority the stream carries and which link it belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Hello {
    /// The priority of the frames on this stream.
    pub priority: Priority,
    /// The link instance both streams belong to, in the dialler's process.
    pub incarnation: Incarnation,
    /// The link's random identity, the same on both streams, which pairs them across processes.
    pub link: LinkId,
}

impl Hello {
    /// The hello's bytes.
    #[must_use]
    pub fn encode(self) -> [u8; HELLO_LEN] {
        let [m0, m1, m2, m3] = HELLO_MAGIC;
        let [v0, v1] = HELLO_VERSION.to_le_bytes();
        let [i0, i1, i2, i3, i4, i5, i6, i7] = self.incarnation.0.to_le_bytes();
        let [l0, l1, l2, l3, l4, l5, l6, l7] = self.link.0.to_le_bytes();
        [
            m0,
            m1,
            m2,
            m3,
            v0,
            v1,
            self.priority.code(),
            0,
            i0,
            i1,
            i2,
            i3,
            i4,
            i5,
            i6,
            i7,
            l0,
            l1,
            l2,
            l3,
            l4,
            l5,
            l6,
            l7,
        ]
    }

    /// Read a hello from the bytes a peer sent, refusing a foreign magic, another version, an unknown priority, a
    /// non-zero reserved byte and incarnation 0.
    ///
    /// # Errors
    ///
    /// [`CloseReason::Protocol`] naming the fault.
    pub fn decode(bytes: [u8; HELLO_LEN]) -> Result<Self, CloseReason> {
        let [
            m0,
            m1,
            m2,
            m3,
            v0,
            v1,
            code,
            reserved,
            i0,
            i1,
            i2,
            i3,
            i4,
            i5,
            i6,
            i7,
            l0,
            l1,
            l2,
            l3,
            l4,
            l5,
            l6,
            l7,
        ] = bytes;
        if [m0, m1, m2, m3] != HELLO_MAGIC {
            return Err(CloseReason::Protocol(format!(
                "a stream opened with {:?}, not the hello magic {HELLO_MAGIC:?}",
                [m0, m1, m2, m3]
            )));
        }
        let version = u16::from_le_bytes([v0, v1]);
        if version != HELLO_VERSION {
            return Err(CloseReason::Protocol(format!(
                "link protocol version {version}; this crate reads {HELLO_VERSION}"
            )));
        }
        let Some(priority) = Priority::from_code(code) else {
            return Err(CloseReason::Protocol(format!(
                "the hello names priority code {code}, which is neither decode (1) nor prefill (2)"
            )));
        };
        if reserved != 0 {
            return Err(CloseReason::Protocol(format!(
                "the hello's reserved byte is {reserved}, not 0"
            )));
        }
        let incarnation = u64::from_le_bytes([i0, i1, i2, i3, i4, i5, i6, i7]);
        // why: incarnations start at 1, so a zeroed hello can never pass as a real link instance
        if incarnation == 0 {
            return Err(CloseReason::Protocol(
                "the hello names incarnation 0".to_owned(),
            ));
        }
        Ok(Self {
            priority,
            incarnation: Incarnation(incarnation),
            link: LinkId(u64::from_le_bytes([l0, l1, l2, l3, l4, l5, l6, l7])),
        })
    }

    /// Write this hello to a stream and flush it.
    ///
    /// # Errors
    ///
    /// The stream's write error.
    pub async fn write<W: AsyncWrite + Unpin + Send>(self, stream: &mut W) -> std::io::Result<()> {
        stream.write_all(&self.encode()).await?;
        stream.flush().await
    }

    /// Read a hello from a stream.
    ///
    /// # Errors
    ///
    /// [`CloseReason::Io`] when the stream fails or ends inside the hello, [`CloseReason::Protocol`] for a malformed
    /// one.
    pub async fn read<R: AsyncRead + Unpin + Send>(stream: &mut R) -> Result<Self, CloseReason> {
        let mut bytes = [0_u8; HELLO_LEN];
        stream
            .read_exact(&mut bytes)
            .await
            .map_err(|error| CloseReason::io("reading the hello", &error))?;
        Self::decode(bytes)
    }
}

/// A credit grant's bytes are the cumulative frame limit.
#[must_use]
pub const fn encode_credit(limit: u64) -> [u8; CREDIT_LEN] {
    limit.to_le_bytes()
}

/// The cumulative frame limit a grant carries.
#[must_use]
pub const fn decode_credit(bytes: [u8; CREDIT_LEN]) -> u64 {
    u64::from_le_bytes(bytes)
}

#[cfg(test)]
#[expect(
    non_snake_case,
    reason = "the assertion id leads each test name, joined to the rest by a double underscore"
)]
mod tests {
    use super::{Hello, decode_credit, encode_credit, encode_pad, pad_length};
    use crate::error::CloseReason;
    use crate::port::{Incarnation, LinkId, Priority};

    #[test]
    fn wire_2__the_hello_and_the_grant_are_their_hand_written_bytes() {
        let hello = Hello {
            priority: Priority::Prefill,
            incarnation: Incarnation(0x0102_0304_0506_0708),
            link: LinkId(0x1112_1314_1516_1718),
        };
        let bytes = [
            b'L', b'M', b'P', b'L', 1, 0, 2, 0, 0x08, 0x07, 0x06, 0x05, 0x04, 0x03, 0x02, 0x01,
            0x18, 0x17, 0x16, 0x15, 0x14, 0x13, 0x12, 0x11,
        ];
        assert_eq!(hello.encode(), bytes);
        assert_eq!(Hello::decode(bytes), Ok(hello));
        assert_eq!(encode_credit(0x0102), [0x02, 0x01, 0, 0, 0, 0, 0, 0]);
        assert_eq!(decode_credit([0x02, 0x01, 0, 0, 0, 0, 0, 0]), 0x0102);
    }

    #[test]
    fn wire_1__a_malformed_hello_is_refused_by_name() {
        let good = Hello {
            priority: Priority::Decode,
            incarnation: Incarnation(1),
            link: LinkId(1),
        }
        .encode();
        let cases: [(usize, u8, &str); 5] = [
            (0, b'X', "magic"),
            (4, 2, "version"),
            (6, 9, "priority code 9"),
            (7, 1, "reserved"),
            (8, 0, "incarnation 0"),
        ];
        for (offset, byte, named) in cases {
            let mut bad = good;
            bad[offset] = byte;
            let Err(CloseReason::Protocol(detail)) = Hello::decode(bad) else {
                panic!("the hello with byte {offset} set to {byte} was accepted");
            };
            assert!(detail.contains(named), "{detail:?} does not name {named:?}");
        }
    }

    /// A pad's prefix is its hand-written bytes (magic `LMPP`, version 1, four zero bytes, the length in little
    /// endian), and its reader takes the length back, passes a frame's prefix by as no pad, and refuses another
    /// version or a set reserved byte by name. A writer and reader that agreed on a wrong layout would pass a round
    /// trip and break against the pad sender of another build.
    #[test]
    fn wire_6__a_pad_is_its_hand_written_bytes_and_a_bad_one_is_refused_by_name() {
        let pad = [
            b'L', b'M', b'P', b'P', 1, 0, 0, 0, 0, 0, 0x03, 0x02, 0x01, 0x00,
        ];
        let frame = pluralis_frame::write_prefix(32, 64);
        let mut version = pad;
        version[4] = 2;
        let mut reserved = pad;
        reserved[8] = 1;

        assert_eq!(encode_pad(0x0001_0203), pad);
        assert_eq!(pad_length(&pad), Ok(Some(0x0001_0203)));
        assert_eq!(pad_length(&frame), Ok(None));
        for (bad, named) in [(version, "version 2"), (reserved, "reserved")] {
            let Err(CloseReason::Protocol(detail)) = pad_length(&bad) else {
                panic!("the pad {bad:?} was accepted");
            };
            assert!(detail.contains(named), "{detail:?} does not name {named:?}");
        }
    }
}
