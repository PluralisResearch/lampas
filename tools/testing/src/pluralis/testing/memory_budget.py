"""The cap a stage's run puts on a CUDA device's caching allocator, so the stage runs inside the byte budget it is
given, as on a card of exactly that memory, and the budget the whole run is held to (HEADROOM-4), under which a
checkpoint step's memory test runs each real stage (MEM-1 for V4 Flash 0731, QMEM-1 for Qwen3.8-27B).

A stage's budget is its bytes, its weights and its sessions' state as its plugin declares them
(`registry.stage_memory`), and the headroom its card's measured run recorded beyond them for the CUDA context, the
kernels' code, cuBLAS, the forward pass's workspace and the allocator's cached and fragmented blocks: that run's excess
and the drift margin (`pluralis.engine.plugins.memory`). The cap is sized from that budget, never from the card: on a
larger card the allocator keeps freed blocks in whatever the card has free, so a run there neither proves the stage
fits nor shows what it needs. `torch.cuda.set_per_process_memory_fraction` caps the caching allocator alone, so the
cap is the budget less the drift margin and less the bytes in use on the device outside the allocator, as a fraction
of the device's total, the one place the card's size enters. Under the cap the allocator hands its cached blocks back
when a new segment would pass it, and a run that needs more than the cap, fragmentation included, runs out of memory as
it would on a card of that budget. The drift margin stays outside the cap: the bytes outside the allocator grow as
kernels load after the cap is set, while the allocator's cache fills the cap, so the allocator's peak and those bytes
at the run's end are held to the whole budget. A measuring run names the excess it caps at instead of its card's row.
Precedent: vLLM's `gpu_memory_utilization` and SGLang's `mem_fraction_static`, the share of a device an engine's
weights, workspace and cache are held to, and vLLM's memory snapshot, which counts the bytes outside torch's allocator
as the device's used bytes less those torch reserved. Left out: their sizing of a cache from what the cap leaves,
since a stage's state is fixed by its sessions.
"""

from dataclasses import dataclass

from pluralis.engine.plugins.memory import DRIFT_MARGIN_BYTES, measured_headroom


@dataclass(frozen=True, slots=True, kw_only=True)
class AllocatorCap:
    """The bytes a device's caching allocator may reserve, their share of the device's total as the fraction
    `torch.cuda.set_per_process_memory_fraction` takes, and the bytes the whole run is held to, the allocator's peak
    and the bytes outside it at the run's end together."""

    allowed_bytes: int
    fraction: float
    budget_bytes: int


class HeadroomExceededError(ValueError):
    """The bytes in use outside the allocator are past the excess on their own, so no cap holds the stage's bytes."""

    def __init__(self, context_bytes: int, excess_bytes: int) -> None:
        super().__init__(
            f"{context_bytes:,} bytes in use outside the allocator are past the {excess_bytes:,} bytes the cap gives "
            "beyond the stage's own"
        )


def cap_excess_bytes(card: str, model: str, *, measuring: int | None) -> int:
    """The bytes beyond a stage's own its allocator is capped at: a measuring run's `measuring` bytes, on any card, or
    the excess the measured run of `model` on the card whose CUDA name is `card` took. A card and model no run
    measured, outside a measuring run, raise `UnmeasuredHeadroomError`, naming both."""
    return measuring if measuring is not None else measured_headroom(card, model).excess_bytes


def allocator_cap(*, budget_bytes: int, stage_bytes: int, context_bytes: int, total_bytes: int) -> AllocatorCap:
    """The cap under which a stage given `budget_bytes`, its bytes and its headroom, keeps its `stage_bytes` (its
    weights and its sessions' state), the `context_bytes` in use on the device outside the allocator (the CUDA context,
    the loaded kernels' code and cuBLAS's handles) and every other block the allocator holds inside the budget less the
    drift margin, on a device of `total_bytes`, and the budget the run is held to. A context past the excess the budget
    gives beyond the stage's bytes and the margin would leave the allocator less than the stage's own bytes, and raises
    `HeadroomExceededError`."""
    excess = budget_bytes - DRIFT_MARGIN_BYTES - stage_bytes
    if context_bytes > excess:
        raise HeadroomExceededError(context_bytes, excess)
    allowed = stage_bytes + excess - context_bytes
    return AllocatorCap(allowed_bytes=allowed, fraction=allowed / total_bytes, budget_bytes=budget_bytes)
