//! The contracts in Rust are the epoch manifest with its execution profile, the plan, the stage
//! stamps, the round record and the probe report, with their canonical JSON and the shared refusal
//! codes.
//!
//! The Python package `pluralis.contracts` defines the same types; the golden corpus under `contracts/goldens/` pins
//! both. Every decoder accepts only the canonical encoding (RFC 8785) of a valid value and refuses anything else with
//! an [`Error`] whose [`Error::code`] is the string the Python package reports for the same bytes. The frame's prefix
//! and header live in `pluralis-frame`, which builds on this crate.

pub mod canonical;
mod checks;
pub mod error;
pub mod limits;
pub mod manifest;
pub mod plan;
pub mod probe_report;
pub mod profile;
pub mod round_record;
pub mod stamps;

pub use checks::Fault;
pub use error::Error;
