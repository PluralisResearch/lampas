//! The 14-byte prefix is the magic `LMPF`, a u16 version, a u32 header length and a u32 payload
//! length, little-endian.
//!
//! A reader learns where a frame ends from these 14 bytes alone and refuses a length above its bound before it
//! allocates or reads the body, so a lying peer cannot make a stage allocate. Little-endian, as safetensors writes
//! its header length and as every supported host stores the payload's tensors.

use pluralis_contracts::Error;
use pluralis_contracts::limits::{MAX_HEADER_BYTES, MAX_PAYLOAD_BYTES};

/// The frame's first four bytes.
pub const MAGIC: [u8; 4] = *b"LMPF";
/// The frame version this crate reads and writes.
pub const VERSION: u16 = 1;
/// The prefix's length in bytes.
pub const PREFIX_LEN: usize = 14;

/// The prefix's fields after the magic.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Prefix {
    /// The frame version.
    pub version: u16,
    /// The header's length in bytes.
    pub header_length: u32,
    /// The payload's length in bytes.
    pub payload_length: u32,
}

/// Read the prefix from the start of `data`, refusing by name a short buffer, a foreign magic, another version, and
/// a header or payload length above its bound. Only the first 14 bytes are read.
///
/// # Errors
///
/// `Truncated`, `BadMagic`, `UnsupportedVersion`, `HeaderTooLarge` or `PayloadTooLarge`, in that order.
pub fn read_prefix(data: &[u8]) -> Result<Prefix, Error> {
    let Some((head, _)) = data.split_first_chunk::<PREFIX_LEN>() else {
        let size = data.len();
        return Err(Error::Truncated(format!(
            "{size} bytes hold no {PREFIX_LEN}-byte prefix"
        )));
    };
    let [m0, m1, m2, m3, v0, v1, h0, h1, h2, h3, p0, p1, p2, p3] = *head;
    let magic = [m0, m1, m2, m3];
    if magic != MAGIC {
        return Err(Error::BadMagic(format!(
            "the frame starts with {magic:?}, not {MAGIC:?}"
        )));
    }
    // why: little-endian, as safetensors writes its header length and every supported host stores the payload
    let version = u16::from_le_bytes([v0, v1]);
    if version != VERSION {
        return Err(Error::UnsupportedVersion(format!(
            "frame version {version}; this decoder reads {VERSION}"
        )));
    }
    let header_length = u32::from_le_bytes([h0, h1, h2, h3]);
    if u64::from(header_length) > MAX_HEADER_BYTES {
        return Err(Error::HeaderTooLarge(format!(
            "a {header_length}-byte header exceeds the bound of {MAX_HEADER_BYTES}"
        )));
    }
    let payload_length = u32::from_le_bytes([p0, p1, p2, p3]);
    if u64::from(payload_length) > MAX_PAYLOAD_BYTES {
        return Err(Error::PayloadTooLarge(format!(
            "a {payload_length}-byte payload exceeds the bound of {MAX_PAYLOAD_BYTES}"
        )));
    }
    Ok(Prefix {
        version,
        header_length,
        payload_length,
    })
}

/// The prefix bytes for a frame of this version with the given lengths.
#[must_use]
pub fn write_prefix(header_length: u32, payload_length: u32) -> [u8; PREFIX_LEN] {
    let [v0, v1] = VERSION.to_le_bytes();
    let [h0, h1, h2, h3] = header_length.to_le_bytes();
    let [p0, p1, p2, p3] = payload_length.to_le_bytes();
    let [m0, m1, m2, m3] = MAGIC;
    [m0, m1, m2, m3, v0, v1, h0, h1, h2, h3, p0, p1, p2, p3]
}
