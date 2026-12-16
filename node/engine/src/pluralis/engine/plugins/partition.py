"""The refusal every model plugin gives for a ring it cannot serve, before any layer is built.

Each plugin checks a manifest against its own model (`ModelPlugin.check_partition`), and the process entry point
reports a refusal by its fault's code, so the faults of every plugin share one enum and one error type. Left out:
a fault no plugin raises yet.
"""

from enum import StrEnum


class PartitionFault(StrEnum):
    """Why a plugin cannot serve a ring."""

    UNKNOWN_MODEL = "unknown_model"
    LAYER_COUNT_MISMATCH = "layer_count_mismatch"
    COORDINATOR_NOT_TAIL = "coordinator_not_tail"
    TAPS_OFF_TAIL = "taps_off_tail"
    DRAFT_LENGTH_ABOVE_BLOCK = "draft_length_above_block"
    PREFILL_CHUNK_UNALIGNED = "prefill_chunk_unaligned"
    PREFILL_CHUNK_TOO_WIDE = "prefill_chunk_too_wide"
    PREFILL_CHUNK_ABOVE_RING = "prefill_chunk_above_ring"


class PartitionError(ValueError):
    """A ring a plugin cannot serve, refused by `fault` before any layer is built."""

    def __init__(self, fault: PartitionFault, detail: str) -> None:
        self.fault = fault
        super().__init__(f"{fault.value}: {detail}")
