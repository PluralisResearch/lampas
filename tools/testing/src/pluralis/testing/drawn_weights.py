"""V4's seeded weights for the gpu lane's cases, each tensor drawn once a process.

`SeededWeights` draws a tensor from its seed on the CPU at every ask and quantises a projection there, seconds for one
of V4 Pro's larger projections, and a gpu case at V4 Flash's or V4 Pro's shapes asks for the same projections at
every width, at every load and again in its REPEAT-1 run. `DrawnOnce` keeps each tensor's first draw on the CPU and
gives a copy of it on its device at every ask: the bytes `SeededWeights` gives, in a tensor no other ask holds, with
nothing kept on the card between cases.
"""

import functools
from dataclasses import dataclass

import torch
from torch import Tensor

from pluralis.engine.plugins.deepseek_v4.config import V4Config
from pluralis.engine.plugins.deepseek_v4.weights import SeededWeights


@dataclass(frozen=True, slots=True, kw_only=True)
class DrawnOnce:
    """A V4 configuration's seeded weights on `device` (`weights.SeededWeights`, `wo_a` in fp8 under `fp8_wo_a`),
    each tensor drawn at the process's first ask for it and copied from that draw at every ask."""

    config: V4Config
    device: torch.device
    fp8_wo_a: bool = False

    def names(self) -> tuple[str, ...]:
        """Every tensor name of the model."""
        return _seeded(self.config, fp8_wo_a=self.fp8_wo_a).names()

    def tensor(self, name: str) -> Tensor:
        """The tensor called `name` on this source's device, a copy of its first draw; an unknown name is refused."""
        drawn = _drawn(self.config, name, fp8_wo_a=self.fp8_wo_a)
        # why: through its bytes, since torch fills each new tensor under deterministic algorithms and has no fill for
        # packed fp4
        return drawn.view(torch.uint8).to(self.device, copy=True).view(drawn.dtype)


@functools.cache
def _seeded(config: V4Config, *, fp8_wo_a: bool) -> SeededWeights:
    """The configuration's seeded weights on the CPU."""
    return SeededWeights(config, fp8_wo_a=fp8_wo_a)


@functools.cache
def _drawn(config: V4Config, name: str, *, fp8_wo_a: bool) -> Tensor:
    """Tensor `name`'s draw, once a process."""
    return _seeded(config, fp8_wo_a=fp8_wo_a).tensor(name)
