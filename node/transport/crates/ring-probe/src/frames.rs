//! The probe's frames are whole frame v1 messages of the lengths the load names: the engine's header and payload
//! lengths for the frame each stands in for, so the prefix the transport reads and the bytes it carries are a stage's.
//! The header's first 8 bytes are the round the frame belongs to, a little-endian u64, and the zeroed bytes after them
//! stand in for the rest of the header and the hidden rows; the transport reads only the prefix and compresses
//! nothing, so filler crosses the wire as real rows do. [`END`] marks the frame that ends a run.

use pluralis_frame::{PREFIX_LEN, read_prefix, write_prefix};
use pluralis_transport::Priority;
use serde::Serialize;

/// The round number of the frame that ends a run, which no round of a run reaches.
pub(crate) const END: u64 = u64::MAX;
/// units: bytes; the shortest header a probe frame has, its round number.
const ROUND_BYTES: usize = 8;

/// A frame's lengths after its prefix, in bytes: the header and the payload of the frame it stands in for, as a record
/// names them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub(crate) struct Size {
    #[serde(rename = "header_bytes")]
    header: u32,
    #[serde(rename = "payload_bytes")]
    payload: u32,
}

impl Size {
    /// The size `text` gives, `<header>+<payload>` in bytes: refused when the header can't hold the round number, or
    /// when the frame crate's prefix reader refuses either length, as the receiving transport would.
    pub(crate) fn parse(text: &str) -> Result<Self, String> {
        let (header, payload) = text
            .split_once('+')
            .ok_or_else(|| "not <header>+<payload> bytes".to_owned())?;
        let header: u32 = header
            .parse()
            .map_err(|error| format!("its header {error}"))?;
        let payload: u32 = payload
            .parse()
            .map_err(|error| format!("its payload {error}"))?;
        if usize::try_from(header).is_ok_and(|header| header < ROUND_BYTES) {
            return Err(format!(
                "its header is under the {ROUND_BYTES} bytes of a round number"
            ));
        }
        read_prefix(&write_prefix(header, payload)).map_err(|refused| refused.to_string())?;
        Ok(Self { header, payload })
    }

    /// units: bytes; the whole frame, its prefix included.
    pub(crate) fn length(self) -> usize {
        // invariant: two u32 lengths and the 14-byte prefix fit a usize on the 64-bit hosts the probe runs on, so
        // neither fallback is taken
        let header = usize::try_from(self.header).unwrap_or(usize::MAX);
        let payload = usize::try_from(self.payload).unwrap_or(usize::MAX);
        PREFIX_LEN.saturating_add(header).saturating_add(payload)
    }
}

/// The frames each round sends on a hop from a stage to the next: a decode frame, a prefill frame, or both.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Round {
    Decode(Size),
    Prefill(Size),
    Both { decode: Size, prefill: Size },
}

impl Round {
    /// The round of a `decode` and a `prefill` frame, each None for none; None when both are, a round that would send
    /// nothing.
    pub(crate) const fn of(decode: Option<Size>, prefill: Option<Size>) -> Option<Self> {
        match (decode, prefill) {
            (Some(decode), Some(prefill)) => Some(Self::Both { decode, prefill }),
            (Some(decode), None) => Some(Self::Decode(decode)),
            (None, Some(prefill)) => Some(Self::Prefill(prefill)),
            (None, None) => None,
        }
    }

    /// The round's frame on `priority`, None for a priority it leaves empty.
    pub(crate) const fn frame(self, priority: Priority) -> Option<Size> {
        match (self, priority) {
            (Self::Decode(size) | Self::Both { decode: size, .. }, Priority::Decode)
            | (Self::Prefill(size) | Self::Both { prefill: size, .. }, Priority::Prefill) => {
                Some(size)
            }
            (Self::Prefill(_), Priority::Decode) | (Self::Decode(_), Priority::Prefill) => None,
        }
    }

    /// The round's lead frame and its priority: the decode frame, or the prefill frame when it has none. A body
    /// forwards a round once its lead frame comes, and the end marker travels on its priority.
    pub(crate) const fn lead(self) -> (Priority, Size) {
        match self {
            Self::Decode(size) | Self::Both { decode: size, .. } => (Priority::Decode, size),
            Self::Prefill(size) => (Priority::Prefill, size),
        }
    }

    /// The round's frames with their priorities, decode first, as a stage writes a session's decode frame before
    /// another's prompt chunk.
    pub(crate) fn frames(self) -> impl Iterator<Item = (Priority, Size)> {
        [Priority::Decode, Priority::Prefill]
            .into_iter()
            .filter_map(move |priority| self.frame(priority).map(|size| (priority, size)))
    }
}

/// Why a received frame is not one the probe sent.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Broken {
    /// Its prefix is refused, or names other header and payload lengths than the load's frame of its length.
    Prefix,
    /// It is not as long as its priority's frames on this hop, or its priority carries none there.
    Length { expected: usize, found: usize },
}

impl Broken {
    /// The reason as a record names it.
    pub(crate) const fn name(&self) -> &'static str {
        match self {
            Self::Prefix => "prefix",
            Self::Length { .. } => "length",
        }
    }
}

/// Fill `bytes`, a zeroed buffer of `size`'s whole length, as the frame of `round`.
pub(crate) fn write(bytes: &mut [u8], size: Size, round: u64) {
    if let Some((prefix, rest)) = bytes.split_first_chunk_mut::<PREFIX_LEN>() {
        *prefix = write_prefix(size.header, size.payload);
        if let Some((number, _filler)) = rest.split_first_chunk_mut::<ROUND_BYTES>() {
            *number = round.to_le_bytes();
        }
    }
}

/// The round of a received frame, refused when it is not a frame of `expected`'s lengths, or when its priority
/// carries no frame on this hop (`expected` None), whose length reads as 0 bytes, which no frame is.
pub(crate) fn round_of(bytes: &[u8], expected: Option<Size>) -> Result<u64, Broken> {
    let length = expected.map_or(0, Size::length);
    let found = bytes.len();
    let Some(size) = expected.filter(|_| found == length) else {
        return Err(Broken::Length {
            expected: length,
            found,
        });
    };
    let prefix = read_prefix(bytes).map_err(|_refused| Broken::Prefix)?;
    if (prefix.header_length, prefix.payload_length) != (size.header, size.payload) {
        return Err(Broken::Prefix);
    }
    bytes
        .get(PREFIX_LEN..)
        .and_then(<[u8]>::first_chunk::<ROUND_BYTES>)
        .map(|number| u64::from_le_bytes(*number))
        .ok_or(Broken::Prefix)
}

#[cfg(test)]
#[expect(
    non_snake_case,
    reason = "the assertion id leads each test name, joined to the rest by a double underscore"
)]
mod tests {
    use super::{Broken, END, Size, round_of, write};

    /// A frame the probe writes reads back as its round at its size, the end marker included, and a frame of another
    /// length, of the same length split another way between header and payload, or on a priority that carries none
    /// is refused: a probe that misread any would count a lost or foreign frame as arrived. A size whose header can't
    /// hold the round number, that isn't two lengths, or whose header is past the frame crate's bound is refused
    /// before any frame is written.
    #[test]
    fn probe_3__a_frame_reads_back_as_its_round_and_any_other_is_refused() {
        let size = Size::parse("1211+344064").unwrap();
        assert_eq!(size.length(), 345_289);
        let mut frame = vec![0_u8; size.length()];
        write(&mut frame, size, 41);
        assert_eq!(round_of(&frame, Some(size)), Ok(41));
        write(&mut frame, size, END);
        assert_eq!(round_of(&frame, Some(size)), Ok(END));
        let longer = Size::parse("1211+344065").unwrap();
        assert_eq!(
            round_of(&frame, Some(longer)),
            Err(Broken::Length {
                expected: 345_290,
                found: 345_289
            })
        );
        let split_otherwise = Size::parse("1212+344063").unwrap();
        assert_eq!(round_of(&frame, Some(split_otherwise)), Err(Broken::Prefix));
        assert_eq!(
            round_of(&frame, None),
            Err(Broken::Length {
                expected: 0,
                found: 345_289
            })
        );
        let shortest = Size::parse("8+0").unwrap();
        let mut plan = vec![0_u8; shortest.length()];
        write(&mut plan, shortest, 7);
        assert_eq!(round_of(&plan, Some(shortest)), Ok(7));
        for refused in ["7+0", "1211", "1211+x", "1048577+0"] {
            assert!(Size::parse(refused).is_err(), "{refused}");
        }
    }
}
