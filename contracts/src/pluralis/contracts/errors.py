"""Each refusal is one stable code, shared with the Rust crates, for one way a contract's bytes can be malformed.

A decoder never guesses a default and never returns a partial value; it raises `ContractError` with one of these
codes and a detail that names the field or the length at fault. The codes are the error taxonomy on the wire. The
golden corpus (`contracts/goldens/corpus.json`) names the expected code of every malformed case, and the Rust crate
`pluralis-contracts` returns the same string for the same bytes. Every JSON-level fault (syntax, a missing, unknown
or duplicate field, a wrong type, a value out of range, bytes that are not the canonical encoding) is one code per
contract, because msgspec and serde meet those faults in different orders; the detail says which one it was.
"""

from enum import StrEnum


class ErrorCode(StrEnum):
    """Why a contract's bytes were refused. The value is the code both languages report."""

    TRUNCATED = "truncated"
    TRAILING_BYTES = "trailing_bytes"
    BAD_MAGIC = "bad_magic"
    UNSUPPORTED_VERSION = "unsupported_version"
    HEADER_TOO_LARGE = "header_too_large"
    PAYLOAD_TOO_LARGE = "payload_too_large"
    HEADER_INVALID = "header_invalid"
    DUPLICATE_SESSION = "duplicate_session"
    ROW_TOKEN_COUNT_MISMATCH = "row_token_count_mismatch"  # noqa: S105  # why: an error code, not a credential
    ROW_TAP_COUNT_TOO_LARGE = "row_tap_count_too_large"
    PLAN_EMPTY = "plan_empty"
    RELEASE_OPERATION_INVALID = "release_operation_invalid"
    TENSOR_LAYOUT_INVALID = "tensor_layout_invalid"
    TENSOR_SIZE_MISMATCH = "tensor_size_mismatch"
    MANIFEST_INVALID = "manifest_invalid"
    LAYER_RANGES_INVALID = "layer_ranges_invalid"
    DUPLICATE_NODE = "duplicate_node"
    COORDINATOR_STAGE_INVALID = "coordinator_stage_invalid"
    ROUND_RECORD_INVALID = "round_record_invalid"
    ROUND_COUNTS_INVALID = "round_counts_invalid"
    PROBE_REPORT_INVALID = "probe_report_invalid"
    ADDRESS_FAMILY_MISMATCH = "address_family_mismatch"


class ContractError(ValueError):
    """Bytes refused by a contract's decoder. `code` says why, and `detail` names the field, the length or the
    bound."""

    def __init__(self, code: ErrorCode, detail: str) -> None:
        self.code = code
        self.detail = detail
        super().__init__(f"{code.value}: {detail}")
