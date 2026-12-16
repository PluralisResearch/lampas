//! The per-stage stamp records when a frame arrived at a stage, when the stage's worker began it
//! and when the stage sent its output, on that stage's clock.
//!
//! Each value is the low 32 bits of the stage's monotonic clock in microseconds, so a difference of
//! two values of one stamp is taken modulo 2^32. `started_us - arrival_us` is the frame's wait in
//! the run queue, `departure_us - started_us` is the compute and the send, and `departure_us -
//! arrival_us` is the stage's whole residence. Values from two stages are on two clocks and are
//! never compared.

use serde::{Deserialize, Serialize};

use crate::canonical::Validate;
use crate::checks::{Fault, range};
use crate::limits::CLOCK32_MAX;

/// One stage's arrival, start and departure, in microseconds on its own monotonic clock (low 32 bits).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StageStamp {
    /// When the frame reached the stage, in microseconds on the stage's clock, low 32 bits.
    pub arrival_us: u64,
    /// When the stage's worker began the frame's compute, in microseconds on the stage's clock, low 32 bits.
    pub started_us: u64,
    /// When the stage sent its output frame, in microseconds on the stage's clock, low 32 bits.
    pub departure_us: u64,
}

impl Validate for StageStamp {
    fn validate(&self) -> Result<(), Fault> {
        range("arrival_us", self.arrival_us, 0, CLOCK32_MAX)?;
        range("started_us", self.started_us, 0, CLOCK32_MAX)?;
        range("departure_us", self.departure_us, 0, CLOCK32_MAX)
    }
}

/// Check every stamp of a list.
pub(crate) fn validate_stamps(stamps: &[StageStamp]) -> Result<(), Fault> {
    stamps.iter().try_for_each(Validate::validate)
}
