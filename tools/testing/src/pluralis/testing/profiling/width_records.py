"""The records of the kernel width gate (`width_gate`), each a stage's run of `widths` written as JSON into the
gate's folder: the timing run's (`Timing`), the counting run's (`Experts`) and the profiled run's kernels (`Kernels`),
each naming the stage it measured (`Stage`), so the gate refuses records of two stages read as one. The profiled run's
own timing record (PROFILED, a `Timing` of frames Nsight Systems slowed) stays beside them and is never judged. Times
are in milliseconds where a name ends in `_ms` and nanoseconds in `_ns`, and a cell is one context C, the positions
cached before the frame, and one width W, the frame's positions of one session. The protocol's grid and sample are
here, so the gate's two steps and the measuring process read one source.
"""

from pathlib import Path
from typing import Final

import msgspec

TIMING: Final = "timing"
EXPERTS: Final = "experts"
KERNELS: Final = "kernels"
PROFILED: Final = "profiled"
# why: the first launch's benchmark protocol, "Kernel width gate", as phase5's V4 Flash preregistration measured: the
# cached positions and widths of every cell, the timed frames a cell for the times and the frames Nsight Systems times
CONTEXTS: Final = (256, 4096)
WIDTHS: Final = (1, 2, 4, 6, 8, 16, 32)
TIMED_FRAMES: Final = 20
PROFILED_FRAMES: Final = 5


class Box(msgspec.Struct, frozen=True, kw_only=True):
    """The machine a record was made on: the commit, the device's name and driver, the CPU's model, the cores the
    process may use and torch's version."""

    commit: str
    device: str
    driver: str | None
    cpu: str
    cores: int
    torch: str


class Binding(msgspec.Struct, frozen=True, kw_only=True):
    """One kernel the stage's plugin bound at load, with the configuration it runs (`ModelPlugin.bind_kernels`)."""

    operator: str
    kernel: str
    config: str


class TimedCell(msgspec.Struct, frozen=True, kw_only=True):
    """One context and width of the timing run: every timed frame's wall time in milliseconds, in order, and the SM
    clock in MHz before and after them, none on a device without nvidia-smi."""

    context: int
    width: int
    frame_ms: tuple[float, ...]
    sm_clock_mhz: tuple[int, int] | None


class Stage(msgspec.Struct, frozen=True, kw_only=True):
    """Which stage a record measured: the model, the stage's index in the model's cut into `stages` stages, and its
    layers, [start, end)."""

    model: str
    stages: int
    index: int
    layers: tuple[int, int]


class Timing(msgspec.Struct, frozen=True, kw_only=True):
    """The timing run's record: the stage, K, whether it ran on graphs, the machine, the kernels the plugin bound and
    every cell."""

    stage: Stage
    draft_length: int
    graphs: bool
    box: Box
    bindings: tuple[Binding, ...]
    cells: tuple[TimedCell, ...]


class CountedCell(msgspec.Struct, frozen=True, kw_only=True):
    """One context and width of the counting run, over one frame: the router's calls, the slots they routed (rows
    times picks) and each routed layer's distinct experts over the frame's calls, the layer told by its gate weight,
    summed over the layers."""

    context: int
    width: int
    calls: int
    slots: int
    distinct: int


class Experts(msgspec.Struct, frozen=True, kw_only=True):
    """The counting run's record: the stage, the commit it ran, the router it counted (`module.function`), none for a
    plugin whose layers route no experts, and every cell."""

    stage: Stage
    commit: str
    router: str | None
    cells: tuple[CountedCell, ...]


class FrameKernels(msgspec.Struct, frozen=True, kw_only=True):
    """One profiled frame: its context, width and index, and each kernel's GPU time in ns and launches, by name."""

    context: int
    width: int
    frame: int
    kernel_ns: dict[str, int]
    kernel_count: dict[str, int]


class Kernels(msgspec.Struct, frozen=True, kw_only=True):
    """The profiled run's record: the stage, the commit it ran, Nsight Systems' version, every frame, and the GPU
    activities launched outside every frame (warm-ups and prefill never reach a capture, so these are the cell's own
    set-up calls)."""

    stage: Stage
    commit: str
    tool: str
    frames: tuple[FrameKernels, ...]
    activities_outside: int


def stage_file(folder: Path, index: int, kind: str) -> Path:
    """Where a stage's record of one kind goes in a gate's folder."""
    return folder / f"stage-{index}-{kind}.json"
