//! The frame v1 codec defines the message one stage sends the next. It has a 14-byte prefix, a
//! canonical JSON header and the payload.
//!
//! [`read_prefix`] reads the first 14 bytes and refuses an oversized length before anything is allocated, which is
//! all the transport needs to cut a stream into frames. [`decode_frame`] decodes one whole frame the way the Python
//! package `pluralis.contracts` does, with the same refusal codes; the golden corpus under `contracts/goldens/` pins
//! both. The shape follows safetensors (a little-endian length, a JSON header naming each tensor's dtype, shape and
//! byte range, then the bytes), with an ordered tensor list instead of its name-keyed map and no free-form metadata.

pub mod header;
pub mod prefix;

use pluralis_contracts::Error;
use pluralis_contracts::canonical::{decode_canonical, to_canonical};
use pluralis_contracts::limits::MAX_HEADER_BYTES;
use pluralis_contracts::plan::check_plan;

pub use header::{Codec, Dtype, FrameHeader, TensorDescriptor, check_tensors};
pub use prefix::{MAGIC, PREFIX_LEN, Prefix, VERSION, read_prefix, write_prefix};

/// A decoded frame is its header and its payload, borrowed from the buffer it was decoded from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Frame<'a> {
    /// The frame's header.
    pub header: FrameHeader,
    /// The payload's bytes, a view of the decoded buffer. Each tensor's offset is a multiple of its element size
    /// relative to the payload's first byte; the payload itself follows a header of any length, so its address is
    /// in general not aligned, and a typed view of a tensor needs the payload at an aligned address first.
    pub payload: &'a [u8],
}

/// Decode one whole frame. This checks the prefix, exactly the declared lengths, the header, the
/// plan and the tensors.
///
/// # Errors
///
/// The refusals come in this order. First are the prefix's, `Truncated` or `TrailingBytes` when the
/// buffer is not exactly the declared length. Then come `HeaderInvalid`, the plan's refusals from
/// [`check_plan`] (the rows' `DuplicateSession`, `RowTokenCountMismatch` and `RowTapCountTooLarge`,
/// then `PlanEmpty`, then `ReleaseOperationInvalid`, then `DuplicateSession` for a release), and
/// finally `TensorLayoutInvalid` and `TensorSizeMismatch`.
pub fn decode_frame(data: &[u8]) -> Result<Frame<'_>, Error> {
    let prefix = read_prefix(data)?;
    let header_end = PREFIX_LEN.saturating_add(usize_from(prefix.header_length));
    let end = header_end.saturating_add(usize_from(prefix.payload_length));
    let size = data.len();
    if size < end {
        return Err(Error::Truncated(format!(
            "{size} bytes of a {end}-byte frame"
        )));
    }
    if size > end {
        let extra = size.saturating_sub(end);
        return Err(Error::TrailingBytes(format!(
            "{extra} bytes after a {end}-byte frame"
        )));
    }
    let (Some(header_bytes), Some(payload)) =
        (data.get(PREFIX_LEN..header_end), data.get(header_end..end))
    else {
        return Err(Error::Truncated(format!(
            "{size} bytes of a {end}-byte frame"
        )));
    };
    let header: FrameHeader =
        decode_canonical(header_bytes, Error::HeaderInvalid, MAX_HEADER_BYTES)?;
    check_plan(&header.plan)?;
    check_tensors(&header.tensors, u64::from(prefix.payload_length))?;
    Ok(Frame { header, payload })
}

/// The frame's bytes are the prefix, the header's canonical JSON, then the payload. The encoder
/// trusts its caller.
///
/// # Errors
///
/// `HeaderTooLarge` or `PayloadTooLarge` when a length does not fit its u32 field.
pub fn encode_frame(header: &FrameHeader, payload: &[u8]) -> Result<Vec<u8>, Error> {
    let header_bytes =
        to_canonical(header).map_err(|error| Error::HeaderInvalid(error.to_string()))?;
    let header_length = u32::try_from(header_bytes.len())
        .map_err(|error| Error::HeaderTooLarge(error.to_string()))?;
    let payload_length =
        u32::try_from(payload.len()).map_err(|error| Error::PayloadTooLarge(error.to_string()))?;
    let mut frame = Vec::with_capacity(
        PREFIX_LEN
            .saturating_add(header_bytes.len())
            .saturating_add(payload.len()),
    );
    frame.extend_from_slice(&write_prefix(header_length, payload_length));
    frame.extend_from_slice(&header_bytes);
    frame.extend_from_slice(payload);
    Ok(frame)
}

/// A u32 length as a usize.
fn usize_from(length: u32) -> usize {
    // invariant: every target deny.toml lists is 64-bit, so the conversion is exact and the fallback never taken
    usize::try_from(length).unwrap_or(usize::MAX)
}

#[cfg(test)]
#[expect(
    non_snake_case,
    reason = "the assertion id leads each test name, joined to the rest by a double underscore"
)]
mod tests {
    use pluralis_contracts::limits::{MAX_HEADER_BYTES, MAX_PAYLOAD_BYTES};

    use super::{Error, Prefix, read_prefix, write_prefix};

    #[test]
    fn frame_3__the_hand_written_prefix_reads_back_its_fields() {
        let bytes = [
            b'L', b'M', b'P', b'F', 1, 0, 0x2c, 0x01, 0, 0, 0x80, 0x01, 0, 0,
        ];
        let prefix = read_prefix(&bytes).unwrap();
        assert_eq!(
            prefix,
            Prefix {
                version: 1,
                header_length: 300,
                payload_length: 384
            }
        );
        assert_eq!(write_prefix(300, 384), bytes);
    }

    #[test]
    fn frame_3__an_oversized_length_is_refused_from_the_prefix_alone() {
        let too_large_header = write_prefix(u32::try_from(MAX_HEADER_BYTES + 1).unwrap(), 0);
        let too_large_payload = write_prefix(2, u32::try_from(MAX_PAYLOAD_BYTES + 1).unwrap());
        assert!(matches!(
            read_prefix(&too_large_header),
            Err(Error::HeaderTooLarge(_))
        ));
        assert!(matches!(
            read_prefix(&too_large_payload),
            Err(Error::PayloadTooLarge(_))
        ));
    }
}
