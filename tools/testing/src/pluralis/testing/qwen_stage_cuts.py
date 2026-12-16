"""Qwen3.8-27B's three-stage cuts that its real-stage tests run, each stage with what it holds worked out by hand from
the checkpoint's index, shard headers and configuration at revision 1d4bf0f2 (QLOAD-1, QMEM-1).

Qwen3.8-27B's three-stage cut has four candidates: [0, 21) [21, 45) [45, 64), which the first RTX 4090 run measured,
and the three that fit eight simultaneously resident sessions on an RTX 4090, [0, 21) [21, 46) [46, 64), [0, 22)
[22, 46) [46, 64), the default for its margin, and [0, 22) [22, 47) [47, 64). A stage is written as its layers, the
shards its tensors sit in by the index, and its counts of Gated DeltaNet and attention layers by the configuration's
layer types, where every fourth layer from layer 3 is an attention layer. Its tensors, their bytes and one session's
state follow from the per-layer figures below, read off the shard headers. Shard 3 holds the embedding alone, layer 21
sits in shards 6 and 7, and layer 45 in shards 12 and 13. The loader's own selection never enters, so a stage held to
these figures fails when the loader takes a neighbour's layer, misses its own, or takes a tensor it should skip.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final

# why: Qwen3.8-27B's layer count, by hand from its config.json
LAYER_COUNT: Final = 64
# units: bytes in bf16, by hand from the shard headers. A Gated DeltaNet layer's 14 tensors, an attention layer's 11,
# the embedding (the output head is the same size), the final norm and the MTP layer's 15 tensors
LINEAR_LAYER_BYTES: Final = 766_546_368
ATTENTION_LAYER_BYTES: Final = 744_510_464
EMBEDDING_BYTES: Final = 2_542_796_800
FINAL_NORM_BYTES: Final = 10_240
MTP_BYTES: Final = 849_398_784
LINEAR_LAYER_TENSORS: Final = 14
ATTENTION_LAYER_TENSORS: Final = 11
# why: outside its layers the head holds the embedding, and the tail the final norm, the output head, the MTP layer's
# 15 tensors and the embedding
HEAD_TENSORS: Final = 1
HEAD_BYTES: Final = EMBEDDING_BYTES
TAIL_TENSORS: Final = 1 + 1 + 15 + 1
TAIL_BYTES: Final = FINAL_NORM_BYTES + EMBEDDING_BYTES + MTP_BYTES + EMBEDDING_BYTES
# units: bytes of one session's state at 8,192 positions and K = 3, by hand. A Gated DeltaNet layer keeps the kernel's
# null slot and K + 1 slots of 48 x 128 x 128 fp32 (5 x 3,145,728 B) and 3 + K window columns of 10,240 bf16 channels
# (122,880 B); an attention layer keeps a key and a value cache of 4 heads x 8,192 positions x 256 in bf16
# (2 x 16,777,216 B); the tail's MTP drafter keeps one more attention layer's
LINEAR_STATE_BYTES: Final = 5 * 3_145_728 + 122_880
ATTENTION_STATE_BYTES: Final = 2 * 16_777_216
DRAFTER_STATE_BYTES: Final = ATTENTION_STATE_BYTES


@dataclass(frozen=True, slots=True, kw_only=True)
class HandStage:
    """One stage of a cut by hand: its layers, the shards its tensors sit in, and its counts of Gated DeltaNet and
    attention layers. The head holds the embedding too, and the tail the final norm, the output head, the MTP layer and
    the embedding, which the MTP layer embeds through."""

    layers: range
    shards: tuple[int, ...]
    linear: int
    attention: int

    @property
    def head(self) -> bool:
        return self.layers.start == 0

    @property
    def tail(self) -> bool:
        return self.layers.stop == LAYER_COUNT

    @property
    def files(self) -> frozenset[str]:
        """The names of the shards the stage reads."""
        return frozenset(f"model-{shard:05d}-of-00018.safetensors" for shard in self.shards)

    @property
    def tensors(self) -> int:
        """The count of tensors the stage holds."""
        outside = (HEAD_TENSORS if self.head else 0) + (TAIL_TENSORS if self.tail else 0)
        return self.linear * LINEAR_LAYER_TENSORS + self.attention * ATTENTION_LAYER_TENSORS + outside

    @property
    def tensor_bytes(self) -> int:
        """The bytes of the tensors the stage holds."""
        outside = (HEAD_BYTES if self.head else 0) + (TAIL_BYTES if self.tail else 0)
        return self.linear * LINEAR_LAYER_BYTES + self.attention * ATTENTION_LAYER_BYTES + outside

    @property
    def state_bytes(self) -> int:
        """The bytes of one session's state in the stage's layers, the drafter's left out."""
        return self.linear * LINEAR_STATE_BYTES + self.attention * ATTENTION_STATE_BYTES

    @property
    def session_bytes(self) -> int:
        """The bytes one session takes on the stage, its layers' state and on the tail its drafter's cache."""
        return self.state_bytes + (DRAFTER_STATE_BYTES if self.tail else 0)

    @property
    def budget_bytes(self) -> int:
        """The bytes the memory model gives the stage for one session, its tensors and the session's bytes, beside its
        card's headroom."""
        return self.tensor_bytes + self.session_bytes


# why: each cut keyed by the first layer of its body and of its tail, as `--stage-cut` names it
CUTS: Final[Mapping[tuple[int, ...], tuple[HandStage, HandStage, HandStage]]] = MappingProxyType(
    {
        (21, 45): (
            HandStage(layers=range(0, 21), shards=(1, 2, 3, 4, 5, 6), linear=16, attention=5),
            HandStage(layers=range(21, 45), shards=(6, 7, 8, 9, 10, 11, 12), linear=18, attention=6),
            HandStage(layers=range(45, 64), shards=(3, 12, 13, 14, 15, 16, 17, 18), linear=14, attention=5),
        ),
        (21, 46): (
            HandStage(layers=range(0, 21), shards=(1, 2, 3, 4, 5, 6), linear=16, attention=5),
            HandStage(layers=range(21, 46), shards=(6, 7, 8, 9, 10, 11, 12, 13), linear=19, attention=6),
            HandStage(layers=range(46, 64), shards=(3, 13, 14, 15, 16, 17, 18), linear=13, attention=5),
        ),
        (22, 46): (
            HandStage(layers=range(0, 22), shards=(1, 2, 3, 4, 5, 6, 7), linear=17, attention=5),
            HandStage(layers=range(22, 46), shards=(7, 8, 9, 10, 11, 12, 13), linear=18, attention=6),
            HandStage(layers=range(46, 64), shards=(3, 13, 14, 15, 16, 17, 18), linear=13, attention=5),
        ),
        (22, 47): (
            HandStage(layers=range(0, 22), shards=(1, 2, 3, 4, 5, 6, 7), linear=17, attention=5),
            HandStage(layers=range(22, 47), shards=(7, 8, 9, 10, 11, 12, 13), linear=19, attention=6),
            HandStage(layers=range(47, 64), shards=(3, 13, 14, 15, 16, 17, 18), linear=12, attention=5),
        ),
    }
)
# why: the default, the cut with the most margin at eight sessions on an RTX 4090
DEFAULT_CUT: Final = (22, 46)
# why: a stage's place in a cut, the first part of its name in the real-stage tests' records
STAGE_NAMES: Final = ("the-head", "the-body", "the-tail")


def stage_name(index: int, layers: range) -> str:
    """The name of the stage at `index` of a cut, holding `layers`, in the real-stage tests' records and a measuring
    run's verdict, as `the-head-0-to-21`."""
    return f"{STAGE_NAMES[index]}-{layers.start}-to-{layers.stop - 1}"
