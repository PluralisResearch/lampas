//! The refusals are one variant per way a contract's bytes can be malformed. Each carries the code
//! that the Python package `pluralis.contracts` reports for the same bytes.
//!
//! The golden corpus under `contracts/goldens/` names the expected code of every malformed case, and both languages
//! must return it. Every JSON-level fault (syntax, a missing, unknown or duplicate field, a wrong type, a value out of
//! range, bytes that are not the canonical encoding) is one variant per contract, because serde and msgspec meet those
//! faults in different orders; the detail says which one it was.

/// Why a contract's bytes were refused. The detail names the field, the length or the bound at fault.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum Error {
    /// Fewer bytes than the prefix or the declared lengths need.
    #[error("truncated: {0}")]
    Truncated(String),
    /// More bytes than the prefix declares.
    #[error("trailing_bytes: {0}")]
    TrailingBytes(String),
    /// The frame does not start with `LMPF`.
    #[error("bad_magic: {0}")]
    BadMagic(String),
    /// A frame, manifest, round record or probe report version this decoder does not read.
    #[error("unsupported_version: {0}")]
    UnsupportedVersion(String),
    /// A header length above its bound, refused from the prefix alone.
    #[error("header_too_large: {0}")]
    HeaderTooLarge(String),
    /// A payload length above its bound, refused from the prefix alone.
    #[error("payload_too_large: {0}")]
    PayloadTooLarge(String),
    /// A frame header that is not the canonical encoding of a valid header.
    #[error("header_invalid: {0}")]
    HeaderInvalid(String),
    /// A plan or a round record names one session twice. That is two rows, two releases, or a row
    /// and a release.
    #[error("duplicate_session: {0}")]
    DuplicateSession(String),
    /// A row's token ids do not number its positions.
    #[error("row_token_count_mismatch: {0}")]
    RowTokenCountMismatch(String),
    /// A row marks more positions' taps than it holds.
    #[error("row_tap_count_too_large: {0}")]
    RowTapCountTooLarge(String),
    /// A plan that runs no row and releases no session.
    #[error("plan_empty: {0}")]
    PlanEmpty(String),
    /// A plan that runs no row, only releases, under an operation other than decode.
    #[error("release_operation_invalid: {0}")]
    ReleaseOperationInvalid(String),
    /// The tensors repeat a name, leave a gap or an overlap, misalign an element, or miss the payload's end.
    #[error("tensor_layout_invalid: {0}")]
    TensorLayoutInvalid(String),
    /// A raw tensor's byte length contradicts its shape.
    #[error("tensor_size_mismatch: {0}")]
    TensorSizeMismatch(String),
    /// A manifest that is not the canonical encoding of a valid manifest.
    #[error("manifest_invalid: {0}")]
    ManifestInvalid(String),
    /// The stages' layer ranges do not cover the model's layers exactly once, in order.
    #[error("layer_ranges_invalid: {0}")]
    LayerRangesInvalid(String),
    /// One node holds two stages.
    #[error("duplicate_node: {0}")]
    DuplicateNode(String),
    /// The coordinator's stage is not a stage of the ring.
    #[error("coordinator_stage_invalid: {0}")]
    CoordinatorStageInvalid(String),
    /// A round record that is not the canonical encoding of a valid record.
    #[error("round_record_invalid: {0}")]
    RoundRecordInvalid(String),
    /// A row's draft, acceptance and commit counts contradict each other.
    #[error("round_counts_invalid: {0}")]
    RoundCountsInvalid(String),
    /// A probe report that is not the canonical encoding of a valid report.
    #[error("probe_report_invalid: {0}")]
    ProbeReportInvalid(String),
    /// A probe report holds an address of the other family.
    #[error("address_family_mismatch: {0}")]
    AddressFamilyMismatch(String),
}

impl Error {
    /// The stable code of this refusal, identical to the Python package's `ErrorCode` value.
    #[must_use]
    pub const fn code(&self) -> &'static str {
        match self {
            Self::Truncated(_) => "truncated",
            Self::TrailingBytes(_) => "trailing_bytes",
            Self::BadMagic(_) => "bad_magic",
            Self::UnsupportedVersion(_) => "unsupported_version",
            Self::HeaderTooLarge(_) => "header_too_large",
            Self::PayloadTooLarge(_) => "payload_too_large",
            Self::HeaderInvalid(_) => "header_invalid",
            Self::DuplicateSession(_) => "duplicate_session",
            Self::RowTokenCountMismatch(_) => "row_token_count_mismatch",
            Self::RowTapCountTooLarge(_) => "row_tap_count_too_large",
            Self::PlanEmpty(_) => "plan_empty",
            Self::ReleaseOperationInvalid(_) => "release_operation_invalid",
            Self::TensorLayoutInvalid(_) => "tensor_layout_invalid",
            Self::TensorSizeMismatch(_) => "tensor_size_mismatch",
            Self::ManifestInvalid(_) => "manifest_invalid",
            Self::LayerRangesInvalid(_) => "layer_ranges_invalid",
            Self::DuplicateNode(_) => "duplicate_node",
            Self::CoordinatorStageInvalid(_) => "coordinator_stage_invalid",
            Self::RoundRecordInvalid(_) => "round_record_invalid",
            Self::RoundCountsInvalid(_) => "round_counts_invalid",
            Self::ProbeReportInvalid(_) => "probe_report_invalid",
            Self::AddressFamilyMismatch(_) => "address_family_mismatch",
        }
    }
}
