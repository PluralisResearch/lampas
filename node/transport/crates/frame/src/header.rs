//! The frame header holds the round's plan, one descriptor per tensor in the payload, and one stamp
//! per stage passed.
//!
//! The tensors are packed in descriptor order from offset 0, each offset a multiple of its element size, the last
//! ending at the payload's end; dtypes are named as safetensors names them. A `raw` tensor's byte length is its
//! shape's, and an `ans` tensor's is its stream's, which only its decoder checks against the shape.

use std::collections::HashSet;

use pluralis_contracts::canonical::Validate;
use pluralis_contracts::limits::{
    MAX_DIMENSION, MAX_PAYLOAD_BYTES, MAX_STAGES, MAX_TENSOR_RANK, MAX_TENSORS,
};
use pluralis_contracts::plan::Plan;
use pluralis_contracts::stamps::StageStamp;
use pluralis_contracts::{Error, Fault};
use serde::{Deserialize, Serialize};

/// A tensor's element type, named as safetensors names it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Dtype {
    /// bfloat16.
    #[serde(rename = "BF16")]
    Bf16,
    /// IEEE half precision.
    #[serde(rename = "F16")]
    F16,
    /// IEEE single precision.
    #[serde(rename = "F32")]
    F32,
    /// fp8 with 4 exponent and 3 mantissa bits.
    #[serde(rename = "F8_E4M3")]
    F8E4m3,
    /// fp8 with 5 exponent and 2 mantissa bits.
    #[serde(rename = "F8_E5M2")]
    F8E5m2,
    /// Signed 32-bit integer.
    #[serde(rename = "I32")]
    I32,
    /// Signed 64-bit integer.
    #[serde(rename = "I64")]
    I64,
    /// Unsigned byte.
    #[serde(rename = "U8")]
    U8,
}

impl Dtype {
    /// Bytes per element.
    #[must_use]
    pub const fn element_bytes(self) -> u64 {
        match self {
            Self::F8E4m3 | Self::F8E5m2 | Self::U8 => 1,
            Self::Bf16 | Self::F16 => 2,
            Self::F32 | Self::I32 => 4,
            Self::I64 => 8,
        }
    }
}

/// How a tensor's bytes are encoded on the wire.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Codec {
    /// The tensor's bytes as they are in memory.
    Raw,
    /// nvCOMP's ANS stream of the tensor's raw bytes, as long as the stream is.
    Ans,
}

/// One tensor of the payload.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TensorDescriptor {
    /// The tensor's name, unique within the frame.
    pub name: String,
    /// The element type.
    pub dtype: Dtype,
    /// The shape, at most eight dimensions.
    pub shape: Vec<u64>,
    /// How the bytes are encoded.
    pub codec: Codec,
    /// Where the tensor starts in the payload, in bytes.
    pub byte_offset: u64,
    /// How many bytes the tensor takes in the payload.
    pub byte_length: u64,
}

impl Validate for TensorDescriptor {
    fn validate(&self) -> Result<(), Fault> {
        let mut characters = self.name.chars();
        let first = characters
            .next()
            .is_some_and(|character| character.is_ascii_lowercase());
        let rest = characters.all(|character| {
            character.is_ascii_lowercase() || character.is_ascii_digit() || character == '_'
        });
        let count = self.name.chars().count();
        if !first || !rest || count > 64 {
            let name = &self.name;
            return Err(format!(
                "name: {name:?} does not match ^[a-z][a-z0-9_]{{0,63}}$"
            ));
        }
        let rank = u64::try_from(self.shape.len()).map_err(|error| format!("shape: {error}"))?;
        if rank > MAX_TENSOR_RANK {
            return Err(format!("shape: rank {rank} exceeds {MAX_TENSOR_RANK}"));
        }
        if let Some(dimension) = self
            .shape
            .iter()
            .find(|dimension| **dimension > MAX_DIMENSION)
        {
            return Err(format!(
                "shape: dimension {dimension} exceeds {MAX_DIMENSION}"
            ));
        }
        for (field, value) in [
            ("byte_offset", self.byte_offset),
            ("byte_length", self.byte_length),
        ] {
            if value > MAX_PAYLOAD_BYTES {
                return Err(format!("{field}: {value} exceeds {MAX_PAYLOAD_BYTES}"));
            }
        }
        Ok(())
    }
}

/// The header of frame v1.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FrameHeader {
    /// The round's plan, carried whole in every frame of the round.
    pub plan: Plan,
    /// The payload's tensors, packed in this order.
    pub tensors: Vec<TensorDescriptor>,
    /// One stamp per stage the frame has passed, head first.
    pub stage_stamps: Vec<StageStamp>,
}

impl Validate for FrameHeader {
    fn validate(&self) -> Result<(), Fault> {
        self.plan.validate()?;
        let tensors =
            u64::try_from(self.tensors.len()).map_err(|error| format!("tensors: {error}"))?;
        if tensors > MAX_TENSORS {
            return Err(format!("tensors: {tensors} exceed {MAX_TENSORS}"));
        }
        self.tensors.iter().try_for_each(Validate::validate)?;
        let stamps = u64::try_from(self.stage_stamps.len())
            .map_err(|error| format!("stage_stamps: {error}"))?;
        if stamps > MAX_STAGES {
            return Err(format!("stage_stamps: {stamps} exceed {MAX_STAGES}"));
        }
        self.stage_stamps.iter().try_for_each(Validate::validate)
    }
}

/// Refuse a tensor layout that repeats a name, leaves a gap or an overlap, misaligns an element, does not end at the
/// payload's end, or gives a raw tensor a byte length its shape contradicts; in the Python package's order. An `ans`
/// tensor's length is its stream's, which only its decoder can check against the shape.
///
/// # Errors
///
/// `TensorLayoutInvalid` or `TensorSizeMismatch`, for the first fault found.
pub fn check_tensors(tensors: &[TensorDescriptor], payload_length: u64) -> Result<(), Error> {
    let mut cursor: u64 = 0;
    let mut names = HashSet::new();
    for (index, tensor) in tensors.iter().enumerate() {
        let element_bytes = tensor.dtype.element_bytes();
        if names.contains(tensor.name.as_str()) {
            let name = &tensor.name;
            return Err(Error::TensorLayoutInvalid(format!(
                "tensors[{index}]: the name {name:?} repeats"
            )));
        }
        if tensor.byte_offset != cursor {
            let offset = tensor.byte_offset;
            return Err(Error::TensorLayoutInvalid(format!(
                "tensors[{index}]: starts at byte {offset}, the packed layout puts it at {cursor}"
            )));
        }
        if !tensor.byte_offset.is_multiple_of(element_bytes) {
            let offset = tensor.byte_offset;
            return Err(Error::TensorLayoutInvalid(format!(
                "tensors[{index}]: byte {offset} is not a multiple of the {element_bytes}-byte element"
            )));
        }
        // invariant: a raw tensor's byte length is its element count times its size; a zero dimension makes the
        // count zero however large the others are, as Python's product computes it, so the zero is found before any
        // multiplication; a product past u64 is a shape no payload bound admits, so it is a mismatch
        let expected = if tensor.shape.contains(&0) {
            Some(0)
        } else {
            tensor
                .shape
                .iter()
                .try_fold(element_bytes, |product, dimension| {
                    product.checked_mul(*dimension)
                })
        };
        if tensor.codec == Codec::Raw && expected != Some(tensor.byte_length) {
            let (shape, length) = (&tensor.shape, tensor.byte_length);
            return Err(Error::TensorSizeMismatch(format!(
                "tensors[{index}]: shape {shape:?} needs {expected:?} bytes, not {length}"
            )));
        }
        names.insert(tensor.name.as_str());
        cursor = cursor.saturating_add(tensor.byte_length);
    }
    if cursor != payload_length {
        return Err(Error::TensorLayoutInvalid(format!(
            "the tensors cover {cursor} bytes of a {payload_length}-byte payload"
        )));
    }
    Ok(())
}
