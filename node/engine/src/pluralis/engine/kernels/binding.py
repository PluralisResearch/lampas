"""What a stage reports about each vendored kernel it loads, and the refusal of a kernel that would run otherwise.

A lever that reads as on and isn't costs a meaningless measurement, so a stage loads its vendored kernels before it
builds a layer, names each with the configuration it runs, and refuses to serve one that would run in another
configuration than the engine pins, under another arithmetic than the engine asks for, or from another module's code.
Left out: the graph families, and DeepSeek V4's tilelang kernels, which compile at their first call rather than at
load.
"""

from dataclasses import dataclass
from enum import StrEnum


class KernelFault(StrEnum):
    """Why a stage refuses its kernels at start."""

    KERNEL_MISMATCH = "kernel_mismatch"


class KernelMismatchError(RuntimeError):
    """A vendored kernel that would run other than as the engine pins it, refused before it computes anything."""

    fault = KernelFault.KERNEL_MISMATCH


@dataclass(frozen=True, slots=True, kw_only=True)
class KernelBinding:
    """One vendored kernel as loaded, with the operator of `pluralis.engine.kernels` it computes, its name as
    `<module>.<function>` in its vendored folder, and the configuration its autotuner holds, as `name=value` pairs. A
    kernel whose wrapper fixes its configuration in code, which VENDOR-1 holds by digest, has an empty one."""

    operator: str
    kernel: str
    config: str
