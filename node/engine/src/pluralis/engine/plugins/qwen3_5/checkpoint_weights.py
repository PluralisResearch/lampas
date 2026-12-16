"""A stage's Qwen3.5 weights from its configuration's pinned checkpoint, each tensor in bf16 in the shape the layer
code takes.

Precedent: the DeepSeek V4 plugin's `checkpoint_weights.py`, which reads every file the index names for one of a
stage's tensors. Qwen3.8-27B's checkpoint at revision 1d4bf0f2 stores every tensor in bf16 under the names the plugin's
seeded weights use (`weights.weight_specs`), so a tensor needs no conversion, only its dtype and shape held to its
spec. Its 18 shards don't follow the stages. One shard holds layers of two stages, as `model-00006` holds layers 16 to
21; one holds layers out of order, as `model-00005` holds 8, 9 and 15; the first holds the vision encoder's 333 tensors
beside layers 0 to 4; and the embedding has a shard of its own. So a stage reads each file the index names for one of
its tensors, takes its own and reads past the file's others (`checkpoint.load_tensors`, `skipped`). The head takes the
embedding, and the tail its layers, the final norm and the output head, with the drafter the MTP layer's tensors and
the embedding again, since the MTP embeds through the model's own embedding. Every name the index holds is the text
model's, the MTP's or the vision encoder's (`model.visual.`), so an index that names any other tensor is refused by
name before a shard is read.
Left out: the vision encoder, which the plugin never serves; transformers' renaming of other layouts' keys, which
Qwen3.8-27B's own names make a no-op; and tensor parallelism, since a stage runs on one GPU.
"""

import re
from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType
from typing import Final, Unpack

import torch
from torch import Tensor

from pluralis.engine.plugins import stored_forms
from pluralis.engine.plugins.checkpoint import (
    Checkpoint,
    CheckpointError,
    CheckpointFault,
    LoadReport,
    LoadSettings,
    load_tensors,
    name_list,
    read_weight_map,
)
from pluralis.engine.plugins.qwen3_5.config import Qwen35Config
from pluralis.engine.plugins.qwen3_5.weights import EMBEDDING, LAYERS, MTP, weight_specs
from pluralis.engine.plugins.stage_files import stage_files

# why: the checkpoint names the vision encoder's tensors from here; the plugin is text only, so no stage takes them
VISION: Final = "model.visual."
# why: a layer's tensors are named from `model.language_model.layers.<index>.` in the checkpoint
_LAYER: Final = re.compile(re.escape(LAYERS) + r"(\d+)\.")


class NotLoadedError(KeyError):
    """A tensor name the stage did not load from its checkpoint."""

    def __init__(self, name: str) -> None:
        self.name = name
        super().__init__(f"this stage loaded no tensor named {name!r} from its checkpoint")


class CheckpointWeights:
    """A stage's tensors from its checkpoint, on the stage's device, in bf16 in the shapes of the plugin's specs, with
    the report of the load that read them."""

    def __init__(self, tensors: Mapping[str, Tensor], report: LoadReport) -> None:
        self._tensors = tensors
        self._report = report

    @property
    def report(self) -> LoadReport:
        """What the load read and how long it took, and the weights digest of its files."""
        return self._report

    def names(self) -> tuple[str, ...]:
        """Every tensor name the stage loaded."""
        return tuple(self._tensors)

    def tensor(self, name: str) -> Tensor:
        """The tensor called `name`, the same tensor at every call, so the tail's drafter shares its stage's embedding
        and output head; a name the stage did not load is refused."""
        found = self._tensors.get(name)
        if found is None:
            raise NotLoadedError(name)
        return found


def stage_tensors(config: Qwen35Config, layers: range, *, drafter: bool) -> frozenset[str]:
    """The model's tensor names a stage holding `layers` takes: its layers', the embedding on the head (from layer 0),
    the final norm and the output head on the tail (to the last layer), the embedding in its place when the two are
    tied, and with the drafter the MTP layer's tensors and the embedding."""
    names = set[str]()
    tail = layers.stop == config.num_hidden_layers
    for name in weight_specs(config):
        layer = _LAYER.match(name)
        if layer is not None:
            held = int(layer.group(1)) in layers
        elif name.startswith(MTP):
            held = drafter
        elif name == EMBEDDING:
            held = layers.start == 0 or drafter or (tail and config.tie_word_embeddings)
        else:
            held = tail
        if held:
            names.add(name)
    return frozenset(names)


def load_stage_weights(
    config: Qwen35Config,
    checkpoint: Checkpoint,
    folder: Path,
    layers: range,
    *,
    drafter: bool,
    device: torch.device,
    **settings: Unpack[LoadSettings],
) -> CheckpointWeights:
    """The weights of the stage holding `layers`, and the MTP drafter's with `drafter`, from the checkpoint in
    `folder`. Each file the pinned index names for one of the stage's tensors is read once and held to its pin, the
    stage's tensors taken from it and its others read past. An index name that is not a tensor of the model and not
    the vision encoder's, and a tensor of the stage the index places in no file, are refused by name before any shard
    is read; a tensor stored in another dtype or shape than its spec is refused by name after the load. `settings` go
    to the loader (`checkpoint.load_tensors`)."""
    specs = weight_specs(config)
    names = stage_tensors(config, layers, drafter=drafter)
    weight_map = read_weight_map(folder, checkpoint)
    foreign = sorted(name for name in weight_map if name not in specs and not name.startswith(VISION))
    if foreign:
        detail = f"{checkpoint.index.name} names tensors the model does not have: {name_list(foreign)}"
        raise CheckpointError(CheckpointFault.TENSOR_UNEXPECTED, detail)
    files = stage_files(checkpoint, weight_map, names)
    held = frozenset(pinned.name for pinned in files)
    skipped = {name for name, file in weight_map.items() if file in held and name not in names}
    loaded = load_tensors(folder, files, names, device, skipped=skipped, **settings)
    tensors = {
        name: stored_forms.served(name, loaded.tensors[name], specs[name].dtype, specs[name].shape)
        for name in sorted(names)
    }
    return CheckpointWeights(MappingProxyType(tensors), loaded.report)
