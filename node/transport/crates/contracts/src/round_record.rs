//! The round record is the coordinator's evidence for one round. It is the input of the round
//! breakdown and of acceptance.
//!
//! It holds the round's identity, the stamps of the frame that came back, the coordinator's issue
//! and completion times and its verify and draft durations, and per session the positions computed
//! and the drafts verified, accepted and committed. The identity is the ring epoch, the fencing
//! token and the plan id. A coordinator that restarts inside an epoch takes a higher fencing token
//! and numbers its plans from 1 again, so the three together stay unique where the epoch and the
//! plan id repeat. No record holds a token id or any request text.

use serde::{Deserialize, Serialize};

use crate::Error;
use crate::canonical::{Validate, decode_canonical, to_canonical};
use crate::checks::{Fault, counter, identifier, length, position, range};
use crate::limits::{
    CLOCK32_MAX, MAX_DOCUMENT_BYTES, MAX_DRAFT_LENGTH, MAX_POSITIONS_PER_ROW, MAX_ROWS, MAX_STAGES,
};
use crate::plan::{Operation, check_unique_sessions};
use crate::stamps::{StageStamp, validate_stamps};

/// The round record version this decoder reads.
pub const ROUND_RECORD_VERSION: u64 = 1;

/// One session's share of a round.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RoundRow {
    /// The session.
    pub session_id: String,
    /// The session's epoch.
    pub session_epoch: u64,
    /// The first position computed.
    pub start_position: u64,
    /// How many positions were computed.
    pub position_count: u64,
    /// Drafts verified, below the position count. The first position is the anchor.
    pub draft_count: u64,
    /// Drafts accepted, at most the drafts verified.
    pub accepted_count: u64,
    /// Tokens committed, at most the accepted drafts plus the residual or bonus token.
    pub committed_count: u64,
}

impl Validate for RoundRow {
    fn validate(&self) -> Result<(), Fault> {
        identifier("session_id", &self.session_id)?;
        counter("session_epoch", self.session_epoch)?;
        position("start_position", self.start_position)?;
        range(
            "position_count",
            self.position_count,
            1,
            MAX_POSITIONS_PER_ROW,
        )?;
        range("draft_count", self.draft_count, 0, MAX_DRAFT_LENGTH)?;
        range("accepted_count", self.accepted_count, 0, MAX_DRAFT_LENGTH)?;
        range(
            "committed_count",
            self.committed_count,
            0,
            MAX_DRAFT_LENGTH.saturating_add(1),
        )
    }
}

/// One round's evidence.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RoundRecord {
    /// The record's version; 1 today.
    pub version: u64,
    /// The ring epoch of the round's plan.
    pub ring_epoch: u64,
    /// The fencing token of the coordinator incarnation that issued the round's plan.
    pub fencing_token: u64,
    /// The round's plan id.
    pub plan_id: u64,
    /// Prefill or decode.
    pub operation: Operation,
    /// One row per session.
    pub rows: Vec<RoundRow>,
    /// The stamps of the frame that came back, one per stage in ring order from the head.
    pub stage_stamps: Vec<StageStamp>,
    /// When the coordinator issued the plan, microseconds on its clock, low 32 bits.
    pub issued_us: u64,
    /// When the round's result was ready, microseconds on the coordinator's clock, low 32 bits.
    pub completed_us: u64,
    /// The verifier's time this round, in microseconds.
    pub verify_us: u64,
    /// The drafter's time this round, in microseconds.
    pub draft_us: u64,
}

impl Validate for RoundRecord {
    fn validate(&self) -> Result<(), Fault> {
        counter("version", self.version)?;
        counter("ring_epoch", self.ring_epoch)?;
        counter("fencing_token", self.fencing_token)?;
        counter("plan_id", self.plan_id)?;
        length("rows", self.rows.len(), 1, MAX_ROWS)?;
        self.rows.iter().try_for_each(Validate::validate)?;
        length("stage_stamps", self.stage_stamps.len(), 1, MAX_STAGES)?;
        validate_stamps(&self.stage_stamps)?;
        range("issued_us", self.issued_us, 0, CLOCK32_MAX)?;
        range("completed_us", self.completed_us, 0, CLOCK32_MAX)?;
        range("verify_us", self.verify_us, 0, CLOCK32_MAX)?;
        range("draft_us", self.draft_us, 0, CLOCK32_MAX)
    }
}

/// The record's canonical bytes.
///
/// # Errors
///
/// `RoundRecordInvalid` when the value cannot be serialised, which the contract types never cause.
pub fn encode_round_record(record: &RoundRecord) -> Result<Vec<u8>, Error> {
    to_canonical(record).map_err(|error| Error::RoundRecordInvalid(error.to_string()))
}

/// Decode a round record, refusing by name in the Python package's order. The errors are
/// `RoundRecordInvalid`, `UnsupportedVersion`, `DuplicateSession`, then `RoundCountsInvalid`.
///
/// # Errors
///
/// The first refusal, with a detail naming the field.
pub fn decode_round_record(data: &[u8]) -> Result<RoundRecord, Error> {
    let record: RoundRecord =
        decode_canonical(data, Error::RoundRecordInvalid, MAX_DOCUMENT_BYTES)?;
    if record.version != ROUND_RECORD_VERSION {
        let version = record.version;
        return Err(Error::UnsupportedVersion(format!(
            "round record version {version}; this decoder reads {ROUND_RECORD_VERSION}"
        )));
    }
    check_unique_sessions(record.rows.iter().map(|row| row.session_id.as_str()))?;
    for (index, row) in record.rows.iter().enumerate() {
        let (drafts, accepted, committed) =
            (row.draft_count, row.accepted_count, row.committed_count);
        if drafts >= row.position_count {
            let positions = row.position_count;
            return Err(Error::RoundCountsInvalid(format!(
                "rows[{index}]: {drafts} drafts in {positions} positions; one is the anchor"
            )));
        }
        if accepted > drafts {
            return Err(Error::RoundCountsInvalid(format!(
                "rows[{index}]: {accepted} accepted of {drafts} drafts"
            )));
        }
        if committed > accepted.saturating_add(1) {
            return Err(Error::RoundCountsInvalid(format!(
                "rows[{index}]: {committed} committed from {accepted} accepted plus one"
            )));
        }
    }
    Ok(record)
}
