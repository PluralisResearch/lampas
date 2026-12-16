//! The execution profile holds the values every stage of a ring reads the same way. It is carried
//! inside the epoch manifest.
//!
//! Each field is a knob registered in `contracts/knobs.toml` with its range or pattern, its default
//! source and its decision. The sampling defaults are the model card's in thousandths, since a
//! signed document holds no floats. A ring's default is greedy decoding only on a test ring, so a
//! profile holds a temperature of 0 only with `test_ring_greedy`, the flag of a greedy test ring,
//! and the flag only with a temperature of 0; a request's own temperature 0 is the endpoint's. The
//! engine build names the build every stage of the ring runs. Two flags, `code_prefill_frames` and
//! `code_decode_frames`, make a frame of that operation carry its hidden rows coded by the
//! activation codec, lossy by design, so both are false except in the compression arm's epochs.
//! The profile has no prefill share cap,
//! since under strict decode-first scheduling it changes nothing. It has no ageing bound either,
//! because that is live scheduling policy rather than a value fixed for an epoch. No field chooses
//! the kernels: every stage runs batched kernels, held to the kernel check, so a manifest that
//! names the retired `batch_variant_kernels` is refused.

use serde::{Deserialize, Serialize};

use crate::canonical::Validate;
use crate::checks::{Fault, chars, range};
use crate::limits::{MAX_DRAFT_LENGTH, MAX_POSITIONS_PER_ROW};

/// The largest temperature, in thousandths, is 2.0, the most any serving API takes.
const MAX_TEMPERATURE_MILLI: u64 = 2000;
/// Top-p in thousandths. A value of 1.0 keeps the whole distribution.
const MAX_TOP_P_MILLI: u64 = 1000;

/// How the drafter proposes; the verifier keeps a draft with probability min(1, p/q) under either rule.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DraftingRule {
    /// Sample each draft from the drafter's distribution. This is the default.
    Sampled,
    /// Take the drafter's argmax, which is a point mass. This is the comparison arm.
    PointMass,
}

/// The model card's sampling recommendation, applied when a request sets none, in thousandths; on
/// a greedy test ring, temperature 0.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SamplingDefaults {
    /// Temperature in thousandths, 0 to 2,000; 0, greedy decoding, only with `test_ring_greedy`.
    pub temperature_milli: u64,
    /// Top-p in thousandths, 1 to 1,000.
    pub top_p_milli: u64,
    /// Top-p for agentic turns in thousandths, 1 to 1,000.
    pub agentic_top_p_milli: u64,
}

impl Validate for SamplingDefaults {
    fn validate(&self) -> Result<(), Fault> {
        range(
            "temperature_milli",
            self.temperature_milli,
            0,
            MAX_TEMPERATURE_MILLI,
        )?;
        range("top_p_milli", self.top_p_milli, 1, MAX_TOP_P_MILLI)?;
        range(
            "agentic_top_p_milli",
            self.agentic_top_p_milli,
            1,
            MAX_TOP_P_MILLI,
        )
    }
}

/// The ring-wide execution values; a change takes effect with the next epoch.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExecutionProfile {
    /// The sampling defaults from the model card.
    pub sampling: SamplingDefaults,
    /// Sampled drafts by default, point-mass drafts as the comparison arm.
    pub drafting_rule: DraftingRule,
    /// K, the drafts a decode round verifies, 0 to 32.
    pub draft_length: u64,
    /// Positions per prefill chunk, 1 to 1,024.
    pub prefill_chunk_positions: u64,
    /// The engine build every stage of the ring runs is 1 to 128 ASCII letters, digits, dots,
    /// underscores, plus signs or hyphens, with a letter or a digit first.
    pub engine_build: String,
    /// True only in a greedy test ring's manifest, whose temperature is then 0; false on every
    /// other ring, whose temperature is above 0.
    pub test_ring_greedy: bool,
    /// Whether a prefill frame's hidden rows travel coded by the activation codec; false by default.
    pub code_prefill_frames: bool,
    /// Whether a decode frame's hidden rows travel coded by the activation codec; false by default.
    pub code_decode_frames: bool,
}

impl Validate for ExecutionProfile {
    fn validate(&self) -> Result<(), Fault> {
        self.sampling.validate()?;
        range("draft_length", self.draft_length, 0, MAX_DRAFT_LENGTH)?;
        range(
            "prefill_chunk_positions",
            self.prefill_chunk_positions,
            1,
            MAX_POSITIONS_PER_ROW,
        )?;
        chars(
            "engine_build",
            &self.engine_build,
            (1, 128),
            build_first_char,
            build_char,
        )?;
        greedy_test_ring(self.test_ring_greedy, self.sampling.temperature_milli)
    }
}

/// Refuse a temperature of 0 without the greedy test ring's flag, and the flag with a temperature
/// above 0, naming the field at fault: a greedy default is a greedy test ring's alone, and the flag
/// means greedy decoding.
fn greedy_test_ring(flag: bool, temperature_milli: u64) -> Result<(), Fault> {
    if temperature_milli == 0 && !flag {
        return Err(
            "temperature_milli: 0 is greedy decoding, held only with test_ring_greedy".to_owned(),
        );
    }
    if flag && temperature_milli != 0 {
        return Err(format!(
            "test_ring_greedy: a greedy test ring's temperature_milli is 0, not {temperature_milli}"
        ));
    }
    Ok(())
}

/// The first character of an engine build is `[A-Za-z0-9]`.
const fn build_first_char(character: char) -> bool {
    character.is_ascii_alphanumeric()
}

/// The rest of an engine build is `[A-Za-z0-9._+-]`.
const fn build_char(character: char) -> bool {
    character.is_ascii_alphanumeric() || matches!(character, '.' | '_' | '+' | '-')
}
