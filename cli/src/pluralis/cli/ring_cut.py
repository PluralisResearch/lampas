"""A test ring's cut. A `RingModel` names the model a ring serves and its partition, the tiny DeepSeek V4's by default
and the tiny Qwen3.5's, whose body is [3, 6) and tail [6, 8), for the Qwen plugin. A cross-box ring of any model at any
stage count takes its partition from `ring_model`: its stages named by their roles in ring order (`stage_roles`), the
head, the bodies and the tail, the same rule at every count, and its layers cut as the model's plugin records for that
count (`Model.ring_cuts`), as the ring lane cuts a tiny model, or else evenly (`even_cut`). A test ring serves the
prefill chunk its model's plugin names (`prefill_chunk`), and its manifest is written to MANIFEST_FILE
(`pluralis.testing.manifests`, which builds the ring lane's profile).
"""

import itertools
import math
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final

from pluralis.cli import models
from pluralis.cli.rental import PreconditionError

MANIFEST_FILE: Final = "manifest.json"
# units: positions. why: the ring lane's tiny rings run 16-position chunks, which its tests' hand counts take
# (GRAPH-8's 36, 56 and 60 graphs), and so does the lane's profile (`pluralis.testing.manifests.profile`)
LANE_PREFILL_CHUNK: Final = 16
# why: the roles of a ring's first and last stages; the tail runs the coordinator
HEAD, TAIL = "head", "tail"

type StageCut = tuple[str, int, int]


@dataclass(frozen=True, slots=True, kw_only=True)
class RingModel:
    """A model a ring serves: its model id, its layer count, and its stages in ring order, the head first and the tail
    last, each as its node id and its layer range."""

    model_id: str
    layers: int
    partition: tuple[StageCut, ...]


# why: the phase-3 plan's partition of the tiny V4 for the ring lane. The head holds the embedding and the three hash
# layers, the tail the three tap layers, the output head and the drafter, so no frame carries taps
DEEPSEEK_V4_TINY: Final = RingModel(
    model_id="deepseek-v4-tiny", layers=8, partition=(("head", 0, 3), ("body", 3, 5), ("tail", 5, 8))
)

# why: the phase-4 plan's row 17 describes the partition. The head holds only Gated DeltaNet layers, the body and the
# tail hold both layer kinds, and the MTP layer, which reads the last layer's output, sits on the tail
QWEN_TINY: Final = RingModel(
    model_id="qwen3.8-tiny", layers=8, partition=(("head", 0, 3), ("body", 3, 6), ("tail", 6, 8))
)

# why: the tiny models a cross-box ring serves on CPUs, each cut at its own count as the ring lane cuts it
_LANE_CUTS: Final[Mapping[str, Mapping[int, tuple[range, ...]]]] = MappingProxyType(
    {
        model.model_id: {len(model.partition): tuple(range(start, end) for _, start, end in model.partition)}
        for model in (DEEPSEEK_V4_TINY, QWEN_TINY)
    }
)


def stage_roles(count: int) -> tuple[str, ...]:
    """The node ids of a cross-box ring's `count` stages in ring order, each also its box's role: the head, then the
    bodies `body-1` to `body-<count - 2>`, then the tail."""
    return (HEAD, *(f"body-{index}" for index in range(1, count - 1)), TAIL)


def even_cut(layers: int, count: int) -> tuple[range, ...]:
    """`layers` layers over `count` stages in ring order, as even as whole layers allow: each stage holds
    `layers // count` of them and the first `layers % count` stages one more, so the tail, which also holds the output
    head, the drafter and the sampler, is never the longest. It cuts a model whose plugin records no cut for the
    count, the smoke model at three stages and at eleven among them, from its layer count alone; a count of no stage
    or above the layers is refused, since a stage holds at least one layer."""
    if not 0 < count <= layers:
        detail = f"{layers} layers make no ring of {count} stages, each holding at least one layer"
        raise ValueError(detail)
    size, extra = divmod(layers, count)
    sizes = [size + 1 if index < extra else size for index in range(count)]
    ends = itertools.accumulate(sizes)
    return tuple(range(end - held, end) for end, held in zip(ends, sizes, strict=True))


def cut_refusal(model_id: str, count: int) -> str | None:
    """Why no ring of `model_id` has `count` stages, None when one can: each stage holds at least one of the model's
    layers (`even_cut`), so a ring holds no more stages than the model has layers."""
    layers = models.model(model_id).layers
    if count <= layers:
        return None
    name = models.name_of(model_id)
    return f"{name}'s {layers} layers make no ring of {count} stages, each holding one; give at most {layers} stages"


def ring_model(model_id: str, count: int) -> RingModel:
    """The ring of `model_id` over `count` stages, each stage named by its role (`stage_roles`), over the layers its
    plugin's architecture gives, cut as its plugin records for that count (`Model.cut`), as the ring lane cuts a tiny
    model at its own count, or else evenly (`even_cut`); `PreconditionError` for more stages than the model has layers
    (`cut_refusal`), which every command refuses before anything rents."""
    if (refused := cut_refusal(model_id, count)) is not None:
        raise PreconditionError(refused)
    model = models.model(model_id)
    layers = model.layers
    recorded = model.cut(count) or _LANE_CUTS.get(model_id, {}).get(count)
    cut = recorded or even_cut(layers, count)
    stages = zip(stage_roles(count), cut, strict=True)
    return RingModel(
        model_id=model_id, layers=layers, partition=tuple((role, held.start, held.stop) for role, held in stages)
    )


def prefill_chunk(model_id: str) -> int:
    """The prefill chunk, in positions, a test ring of `model_id` serves: the one its plugin names for the model's test
    rings (`Model.prefill_chunk`, 32 on DeepSeek V4 and MiMo, 64 on Qwen3.8-27B), or else, for a model no box fetches
    (the ring lane's tiny models), the lane's (LANE_PREFILL_CHUNK), raised to a multiple of the chunk tile the model's
    plugin takes (`Model.prefill_chunk_tile`), as a Qwen3.5 plugin refuses any other; `PreconditionError` for a model
    boxes fetch from the store whose plugin names none, since the lane's chunk is no real model's."""
    model = models.model(model_id)
    if model.prefill_chunk is not None:
        return model.prefill_chunk
    if model.store_manifest is not None:
        reason = f"{model_id}'s plugin names no prefill chunk for its rings; name one beside the model's ring cuts"
        raise PreconditionError(reason)
    # why: the lane's tiny models serve the lane's 16, the chunk the lane's own tests run, which Qwen3.5's tile raises
    # to 64
    return math.ceil(LANE_PREFILL_CHUNK / model.prefill_chunk_tile) * model.prefill_chunk_tile
