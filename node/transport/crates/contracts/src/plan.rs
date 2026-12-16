//! The plan is what the coordinator asks the ring to compute in one round. It is carried whole in
//! every frame of the round.
//!
//! The shape follows vLLM v1's `SchedulerOutput`. Each scheduled session comes with the first
//! position the frame computes, how many positions and the token ids. The plan also carries the
//! ring epoch, the coordinator's fencing token and the plan id that make the round's identity, and
//! the sessions whose state every stage frees, as vLLM's `finished_req_ids` lists them.
//! `start_position` is also the rewind. A stage overwrites its state from there, so a rejected
//! draft is written again in the next round and never restored. A row carries no committed
//! position. On a decode row it is the position after the anchor, and on a prefill row it is the
//! row's end, and no stage reads it.
//!
//! A plan may hold no row when it only releases; such a plan carries the operation `Decode`, so it travels at decode
//! priority and waits in a stage's decode queue, and a decoder refuses it under any other operation. A plan names at
//! least one session, and each session at most once, as a row or as a release.

use std::collections::HashSet;

use serde::{Deserialize, Serialize};

use crate::Error;
use crate::canonical::Validate;
use crate::checks::{Fault, counter, identifier, length, position, range};
use crate::limits::{MAX_POSITIONS_PER_ROW, MAX_ROWS, MAX_TOKEN_ID};

/// What the stages do with a frame's rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Operation {
    /// Compute a chunk of a prompt.
    Prefill,
    /// Compute the last committed token and the drafts after it, for the verifier.
    Decode,
}

/// A session at one placement is named by its id and its epoch, as a row names them.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SessionRef {
    /// The session, named by the coordinator.
    pub session_id: String,
    /// The session's epoch is the placement the reference is for.
    pub session_epoch: u64,
}

impl Validate for SessionRef {
    fn validate(&self) -> Result<(), Fault> {
        identifier("session_id", &self.session_id)?;
        counter("session_epoch", self.session_epoch)
    }
}

/// One session's positions in a round run from `start_position` to
/// `start_position + position_count - 1`; a frame carries drafter taps for the row's last
/// `tap_count` positions alone, the ones a draft reads.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PlanRow {
    /// The session, named by the coordinator.
    pub session_id: String,
    /// The session's epoch changes when the session moves to another placement.
    pub session_epoch: u64,
    /// The first position this frame computes; a stage overwrites its state from here.
    pub start_position: u64,
    /// How many positions this frame computes for the session.
    pub position_count: u64,
    /// How many of the row's last positions a frame carries drafter taps for.
    pub tap_count: u64,
    /// The token id at each position computed.
    pub token_ids: Vec<u64>,
}

impl Validate for PlanRow {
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
        range("tap_count", self.tap_count, 0, MAX_POSITIONS_PER_ROW)?;
        length("token_ids", self.token_ids.len(), 1, MAX_POSITIONS_PER_ROW)?;
        self.token_ids
            .iter()
            .try_for_each(|token| range("token_ids", *token, 0, MAX_TOKEN_ID))
    }
}

/// One round's work, identified by ring epoch, fencing token and plan id.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Plan {
    /// The ring's membership version this plan was made under.
    pub ring_epoch: u64,
    /// The coordinator incarnation's increasing token; a stage refuses a lower one than it has seen.
    pub fencing_token: u64,
    /// The round's number, increasing within one coordinator incarnation.
    pub plan_id: u64,
    /// Prefill or decode.
    pub operation: Operation,
    /// One row per session the plan runs, none when it only releases.
    pub rows: Vec<PlanRow>,
    /// The sessions whose state every stage frees before it runs the rows.
    pub released_sessions: Vec<SessionRef>,
}

impl Validate for Plan {
    fn validate(&self) -> Result<(), Fault> {
        counter("ring_epoch", self.ring_epoch)?;
        counter("fencing_token", self.fencing_token)?;
        counter("plan_id", self.plan_id)?;
        length("rows", self.rows.len(), 0, MAX_ROWS)?;
        self.rows.iter().try_for_each(Validate::validate)?;
        length(
            "released_sessions",
            self.released_sessions.len(),
            0,
            MAX_ROWS,
        )?;
        self.released_sessions
            .iter()
            .try_for_each(Validate::validate)
    }
}

/// Refuse a plan whose rows fail [`check_rows`], then one that runs no row and releases no session, then one that
/// only releases under an operation other than decode, then one that releases a session twice or both runs and
/// releases it, in this order, as the Python package checks it.
///
/// # Errors
///
/// The rows' refusals, then `PlanEmpty`, then `ReleaseOperationInvalid`, then `DuplicateSession`, for the first fault
/// found.
pub fn check_plan(plan: &Plan) -> Result<(), Error> {
    check_rows(&plan.rows)?;
    if plan.rows.is_empty() && plan.released_sessions.is_empty() {
        return Err(Error::PlanEmpty(
            "the plan runs no row and releases no session".to_owned(),
        ));
    }
    if plan.rows.is_empty() && plan.operation != Operation::Decode {
        return Err(Error::ReleaseOperationInvalid(
            "a plan that only releases must carry the operation decode".to_owned(),
        ));
    }
    let running: HashSet<&str> = plan
        .rows
        .iter()
        .map(|row| row.session_id.as_str())
        .collect();
    let mut released = HashSet::new();
    for (index, session) in plan.released_sessions.iter().enumerate() {
        let session_id = session.session_id.as_str();
        if running.contains(session_id) {
            return Err(Error::DuplicateSession(format!(
                "released_sessions[{index}]: session {session_id:?} is also run by a row"
            )));
        }
        if !released.insert(session_id) {
            return Err(Error::DuplicateSession(format!(
                "released_sessions[{index}]: session {session_id:?} is released twice"
            )));
        }
    }
    Ok(())
}

/// Refuse rows that name one session twice, carry a token count other than their position count,
/// or mark more positions' taps than they hold, in this order, as the Python package checks them.
///
/// # Errors
///
/// `DuplicateSession`, `RowTokenCountMismatch` or `RowTapCountTooLarge`, for the first fault found.
pub fn check_rows(rows: &[PlanRow]) -> Result<(), Error> {
    check_unique_sessions(rows.iter().map(|row| row.session_id.as_str()))?;
    for (index, row) in rows.iter().enumerate() {
        // invariant: a usize fits a u64 on every target deny.toml lists, so the fallback is never taken
        let tokens = u64::try_from(row.token_ids.len()).unwrap_or(u64::MAX);
        if tokens != row.position_count {
            let count = row.position_count;
            return Err(Error::RowTokenCountMismatch(format!(
                "rows[{index}]: {tokens} token ids for {count} positions"
            )));
        }
        if row.tap_count > row.position_count {
            let (taps, count) = (row.tap_count, row.position_count);
            return Err(Error::RowTapCountTooLarge(format!(
                "rows[{index}]: taps for {taps} positions of {count}"
            )));
        }
    }
    Ok(())
}

/// Refuse a second row for one session.
///
/// # Errors
///
/// `DuplicateSession`, naming the session.
pub fn check_unique_sessions<'a>(session_ids: impl Iterator<Item = &'a str>) -> Result<(), Error> {
    let mut seen = HashSet::new();
    for session_id in session_ids {
        if !seen.insert(session_id) {
            return Err(Error::DuplicateSession(format!(
                "session {session_id:?} appears in two rows"
            )));
        }
    }
    Ok(())
}
