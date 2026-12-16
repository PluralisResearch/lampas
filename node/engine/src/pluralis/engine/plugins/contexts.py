"""The CUDA context last measured for each card and model, with the commit it was measured at: the device memory a
stage process holds outside torch's allocator for the driver's context, the loaded kernels' code and the libraries'
handles. It grows when a build loads more kernels, so a value counts only beside its commit: admission plans with the
last value and its commit, and a stage measures its own at start.

A card is the device's name as its CUDA driver reports it (`torch.cuda.get_device_name`), as in `plugins.memory`. A
row is the context at the end of MEM-1's last stage turn in a process that ran every stage of the model, the device's
used bytes less those torch reserved, so it holds every kernel the model's stages load: the most one stage process
holds. A card and model no run measured are refused by name. Precedent: vLLM's memory snapshot, which counts the bytes
outside torch's allocator as the device's used bytes less those torch reserved. Left out: a default for an unmeasured
card, since a guess there is a stage that doesn't fit.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final

from pluralis.engine.plugins.deepseek_v4.config import FLASH_0731_ID


@dataclass(frozen=True, slots=True, kw_only=True)
class MeasuredContext:
    """One card's CUDA context for one model's stages in bytes, and the commit it was measured at."""

    card: str
    model: str
    context_bytes: int
    gpu_commit: str


_MEASURED: Final = (
    MeasuredContext(
        card="NVIDIA RTX PRO 6000 Blackwell Server Edition",
        model=FLASH_0731_ID,
        context_bytes=1_094_909_952,
        gpu_commit="2e731129edfe3e9d2ba408450b55303b8b8ea22f",
    ),
)
CONTEXTS: Final[Mapping[tuple[str, str], MeasuredContext]] = MappingProxyType(
    {(row.card, row.model): row for row in _MEASURED}
)


class UnmeasuredContextError(LookupError):
    """No run measured the CUDA context of this card for this model."""

    def __init__(self, card: str, model: str) -> None:
        self.card, self.model = card, model
        measured = "; ".join(f"{row.model} on {row.card} at {row.gpu_commit[:8]}" for row in CONTEXTS.values())
        super().__init__(f"no run measured the CUDA context of {model} on {card}; the measured are: {measured}")


def measured_context(card: str, model: str) -> MeasuredContext:
    """The last context a run measured for `model` on the card whose CUDA name is `card`. A pair no run measured
    raises `UnmeasuredContextError`, naming both."""
    row = CONTEXTS.get((card, model))
    if row is None:
        raise UnmeasuredContextError(card, model)
    return row
