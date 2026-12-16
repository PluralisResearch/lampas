"""The E2E-1 gate's draws and the prompt classes whose median rate the rate floor judges, which the workload build
(`pluralis.testing.e2e_workload`) draws and the benchmark report reads.
"""

from dataclasses import dataclass
from typing import Final


@dataclass(frozen=True, slots=True, kw_only=True)
class Draw:
    """One population's draw: its source, the class its prompts take, how many go to the gate (or the diagnostics)
    and how many to the calibration set."""

    source: str
    label: str
    count: int
    calibration: int = 0


# why: the gate's diagnostic class, which no rate floor judges
DIAGNOSTIC_CLASS: Final = "canonical code"
GATE: Final = (
    Draw(source="arena-hard-v2", label="prose", count=50, calibration=25),
    Draw(source="math500", label="reasoning", count=50, calibration=25),
    Draw(source="livecodebench", label="novel code", count=50, calibration=25),
    Draw(source="swe-rebench", label="agentic turn", count=50, calibration=25),
    Draw(source="humaneval", label=DIAGNOSTIC_CLASS, count=20),
)
# why: the classes whose median rate the rate floor judges, in every set that draws them
GATE_CLASSES: Final = frozenset(draw.label for draw in GATE) - {DIAGNOSTIC_CLASS}
