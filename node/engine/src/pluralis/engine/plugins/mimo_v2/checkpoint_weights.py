"""A MiMo-V2 stage's weights from its pinned per-layer variant, each tensor in the served form its spec names
(`weights.stage_specs`), so the layer code takes them as it takes the seeded weights (`weights.WeightSource`).

Precedent: the Qwen3.5 plugin's `checkpoint_weights.py`, which reads each file the index names for one of a stage's
tensors and reads past the file's others (`checkpoint.load_tensors`, `skipped`). The variant writes a few files a layer
(`pluralis.testing.variants`), so a stage reads its own layers' files, the embedding's on the first and the last stage,
and `dflash-fusion` on each stage that holds a tapped layer, where `fc` sits beside DFlash's `hidden_norm`, which only
the last stage takes. A file may hold any tensor of the configuration's model that the stage doesn't take; one holding
a tensor that model doesn't have is refused by name before its data is read. Each tensor is held to the dtype and shape
its spec says the checkpoint stores, then served: the fused QKV with each chunk padded by zero rows to whole 128-row
blocks (`stored_forms.padded_chunks`), each routed expert's U8 bytes viewed as packed E2M1 values or E8M0 scales
(`stored_forms.served`), `fc` cut to the column blocks of the stage's tapped layers in tap order, and every other
tensor as stored. The routed experts of each mixture of experts load straight into its bank (`mimo_layer.ExpertBank`),
which the loader writes as the checkpoint's bytes arrive (`load_tensors`' `placed`), so each expert's projections are
views of the bank and the experts are held once, as the DeepSeek V4 plugin's banks are. A bank rewritten in place into
the fused kernel's layout holds another layout, so from then on its row-major form and its experts' projections are
refused, and a bank already handed out row-major is not rewritten (`fused_bank`).
Left out: freeing each stored tensor once it's served. So the load's peak sits above the served weights by the stored
fused QKVs, which the padding copies, and the whole stored `fc`, which the cut copies, about 1.9 GB on a nine-layer
MiMo-V2.6-Pro-RL stage that holds a tap.
"""

import re
from collections.abc import Collection, Mapping
from pathlib import Path
from types import MappingProxyType
from typing import Final, Unpack

import torch
from torch import Tensor

from pluralis.engine.kernels import fused_experts
from pluralis.engine.kernels.fused_experts import FusedBank
from pluralis.engine.kernels.mimo_layer import ExpertBank
from pluralis.engine.plugins import stored_forms
from pluralis.engine.plugins.checkpoint import Checkpoint, LoadReport, LoadSettings, load_tensors, read_weight_map
from pluralis.engine.plugins.mimo_v2.config import FP4_BLOCK, MiMoConfig
from pluralis.engine.plugins.mimo_v2.weights import (
    DOWN,
    E2M1_X2,
    E8M0,
    FC,
    FP4_SCALES,
    GATE_AND_UP,
    U8,
    WeightSpec,
    fc_blocks,
    stage_specs,
)
from pluralis.engine.plugins.stage_files import stage_files

# why: a routed expert's tensors are `<moe>experts.<index>.<kind>.<part>`, and its mixture of experts is `<moe>`
_ROUTED: Final = re.compile(r"(?P<moe>model\.layers\.\d+\.mlp\.)experts\.\d+\.")


class NotLoadedError(KeyError):
    """A tensor name the stage did not load from its checkpoint."""

    def __init__(self, name: str) -> None:
        self.name = name
        super().__init__(f"this stage loaded no tensor named {name!r} from its checkpoint")


class RepackedError(KeyError):
    """A row-major read of a bank, or of one of its experts' tensors, after the bank was rewritten in place into the
    fused kernel's layout: its bytes hold another layout now."""

    def __init__(self, name: str) -> None:
        super().__init__(f"{name!r} was rewritten into the fused kernel's layout, so its row-major form is gone")


class RowMajorHeldError(RuntimeError):
    """A rewrite of a bank whose row-major bytes the stage has already handed out, the bank or one of its experts'
    projections: a consumer built on them would read the rewritten bytes as row-major."""

    def __init__(self, prefix: str) -> None:
        super().__init__(f"{prefix}experts was read row-major before, so a consumer may hold its bytes; load it again")


class CheckpointWeights:
    """A stage's tensors from its checkpoint, on the stage's device, in their served forms, with the report of the
    load that read them and each mixture of experts' bank."""

    def __init__(self, tensors: Mapping[str, Tensor], report: LoadReport, banks: Mapping[str, ExpertBank]) -> None:
        self._tensors = tensors
        self._report = report
        self._banks = banks
        self._repacked: dict[str, FusedBank] = {}
        self._row_major = set[str]()

    @property
    def report(self) -> LoadReport:
        """What the load read and how long it took, and the weights digest of its files."""
        return self._report

    def names(self) -> tuple[str, ...]:
        """Every tensor name the stage loaded."""
        return tuple(self._tensors)

    def tensor(self, name: str) -> Tensor:
        """The tensor called `name`, the same tensor at every call; a name the stage did not load is refused."""
        found = self._tensors.get(name)
        if found is None:
            raise NotLoadedError(name)
        routed = _ROUTED.match(name)
        if routed is not None:
            if routed["moe"] in self._repacked:
                raise RepackedError(name)
            self._row_major.add(routed["moe"])
        return found

    def bank(self, prefix: str) -> ExpertBank:
        """The bank the routed experts at `prefix` loaded into, row-major, the same tensors at every call, whose bytes
        `tensor` gives each expert's projections as views; a prefix with no bank is refused, and so is a bank
        rewritten in place (`RepackedError`)."""
        if prefix in self._repacked:
            raise RepackedError(f"{prefix}experts")
        found = self._banks.get(prefix)
        if found is None:
            raise NotLoadedError(f"{prefix}experts")
        self._row_major.add(prefix)
        return found

    def fused_bank(self, prefix: str) -> FusedBank:
        """The bank at `prefix` rewritten in place into the fused kernel's layout (`fused_experts.megamoe_layout`) at
        the first call and the same bank at every later one. From the rewrite on, the row-major bank and its experts'
        projections are refused (`RepackedError`), and a bank already handed out row-major is not rewritten
        (`RowMajorHeldError`), since a consumer built on it would read the rewritten bytes without an error. A prefix
        with no bank is refused."""
        if prefix not in self._repacked:
            if prefix in self._row_major:
                raise RowMajorHeldError(prefix)
            found = self._banks.get(prefix)
            if found is None:
                raise NotLoadedError(f"{prefix}experts")
            self._repacked[prefix] = fused_experts.megamoe_layout(found.w13, found.w13_scale, found.w2, found.w2_scale)
        return self._repacked[prefix]


def load_stage_weights(
    config: MiMoConfig,
    checkpoint: Checkpoint,
    folder: Path,
    layers: range,
    *,
    device: torch.device,
    **settings: Unpack[LoadSettings],
) -> CheckpointWeights:
    """The weights of the stage holding `layers` from the checkpoint in `folder`. Each file the pinned index names for
    one of the stage's tensors is read once and held to its pin, the stage's tensors taken from it and the model's
    others read past. A stage tensor the index places in no file, a tensor a file holds that the configuration's model
    doesn't have, and a tensor stored in another dtype or shape than its spec's stored form are each refused by name.
    `settings` go to the loader (`checkpoint.load_tensors`)."""
    specs = stage_specs(config, layers)
    model = stage_specs(config, range(config.num_hidden_layers))
    files = stage_files(checkpoint, read_weight_map(folder, checkpoint), specs.keys())
    banks, placed = _banks(config, specs.keys(), device)
    skipped = model.keys() - specs.keys()
    loaded = load_tensors(folder, files, specs.keys(), device, skipped=skipped, placed=placed, **settings)
    tensors = {name: _served(config, layers, name, spec, loaded.tensors[name]) for name, spec in sorted(specs.items())}
    return CheckpointWeights(MappingProxyType(tensors), loaded.report, MappingProxyType(banks))


def _banks(
    config: MiMoConfig, names: Collection[str], device: torch.device
) -> tuple[dict[str, ExpertBank], dict[str, Tensor]]:
    """An empty bank for each mixture of experts among `names`, allocated as bytes on `device` since torch has no fill
    for packed fp4, and where each expert tensor's bytes go in it: gate then up in each expert's rows of `w13`, down in
    `w2`, the scales likewise."""
    hidden, inter, experts = config.hidden_size, config.moe_intermediate_size, config.n_routed_experts
    shapes = {"w13": (2 * inter, hidden), "w2": (hidden, inter)}
    banks: dict[str, ExpertBank] = {}
    placed: dict[str, Tensor] = {}
    for moe in sorted({found["moe"] for name in names if (found := _ROUTED.match(name))}):
        raw = {
            key: (
                torch.empty(experts, rows, cols // 2, dtype=U8, device=device),
                torch.empty(experts, rows, cols // FP4_BLOCK, dtype=U8, device=device),
            )
            for key, (rows, cols) in shapes.items()
        }
        for key, kinds in (("w13", GATE_AND_UP), ("w2", DOWN)):
            values, scales = raw[key]
            rows = shapes[key][0] // len(kinds)
            for expert in range(experts):
                for order, kind in enumerate(kinds):
                    part = slice(order * rows, (order + 1) * rows)
                    placed[f"{moe}experts.{expert}.{kind}.weight"] = values[expert, part].view(-1)
                    placed[f"{moe}experts.{expert}.{kind}.weight{FP4_SCALES}"] = scales[expert, part].view(-1)
        banks[moe] = ExpertBank(
            w13=raw["w13"][0].view(E2M1_X2),
            w13_scale=raw["w13"][1].view(E8M0),
            w2=raw["w2"][0].view(E2M1_X2),
            w2_scale=raw["w2"][1].view(E8M0),
        )
    return banks, placed


def _served(config: MiMoConfig, layers: range, name: str, spec: WeightSpec, stored: Tensor) -> Tensor:
    """The stored tensor `name` in the served form of `spec` on the stage holding `layers`."""
    if spec.stored_shape != spec.shape and name != FC:
        chunks, rows, padded = config.num_key_value_heads, config.qkv_chunk_rows(), config.padded_chunk_rows()
        return stored_forms.padded_chunks(name, stored, spec.stored_dtype, chunks, rows, padded)
    stored = stored_forms.checked(name, stored, spec.stored_dtype, spec.stored_shape)
    if name == FC:
        return fc_blocks(config, layers, stored)
    return stored_forms.served(name, stored, spec.dtype, spec.shape)
