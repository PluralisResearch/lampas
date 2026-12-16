"""The MiMo-V2 plugin's checkpoint path on the CPU, on a tiny checkpoint laid out as MiMo-V2.6-Pro-RL's per-layer
variant (MLOAD-1), and the plugin serving a stage of a pinned model and its tail's drafter from it (MLOAD-2).

The checkpoint holds the tiny MiMo-V2's seeded weights drawn from another seed than its configuration's, so a stage
that served the configuration's own seeded weights would hold other tensors. safetensors' own writer writes them in
their stored forms: the fused QKV's chunks without their padding rows, each routed expert's packed MXFP4 values and
E8M0 scales as U8 bytes, and DFlash's `fc` whole. The files follow the variant's groups
(`pluralis.testing.variants.MIMO_PER_LAYER`), one file a group: the embedding, a file per layer, the final norm with
the output head, a file per DFlash layer, DFlash's fusion (`fc` and `hidden_norm`) and its tail (its norm and the mask
embedding). The cut [0, 4), [4, 6), [6, 8) puts the taps 0 and 3 on the head, none on the body and 7 on the tail, so
the head takes two blocks of `fc`'s columns in tap order, the body reads no fusion file, and the tail takes the last
block.
"""

import hashlib
import json
import re
import shutil
from collections.abc import Callable, Mapping
from dataclasses import fields, replace
from functools import partial
from pathlib import Path
from typing import Final

import pytest
import torch
from safetensors.torch import save_file
from torch import Tensor

from pluralis.cli.ring_cut import RingModel
from pluralis.contracts.manifest import EpochManifest
from pluralis.engine.backends.cpu import CpuBackend
from pluralis.engine.kernels.mimo_layer import ExpertBank
from pluralis.engine.plugins.checkpoint import Checkpoint, CheckpointError, CheckpointFault, PinnedFile, weights_digest
from pluralis.engine.plugins.mimo_v2.checkpoint_weights import load_stage_weights
from pluralis.engine.plugins.mimo_v2.config import MIMO_V2_TINY_ID, MIMO_V26_PRO_RL_ID, RING_CUTS, TINY
from pluralis.engine.plugins.mimo_v2.drafter import DFlashDrafter
from pluralis.engine.plugins.mimo_v2.plugin import MiMoV2Plugin
from pluralis.engine.plugins.mimo_v2.state import PROMPT_CHUNK
from pluralis.engine.plugins.mimo_v2.weights import (
    DRAFTER,
    DRAFTER_NORM,
    EMBEDDING,
    FC,
    FINAL_NORM,
    HIDDEN_NORM,
    LAYERS,
    MASK_EMBEDDING,
    OUTPUT_HEAD,
    U8,
    SeededWeights,
    stage_specs,
)
from pluralis.engine.ports import DrafterPort
from pluralis.telemetry.catalog import DIGEST_HEX
from pluralis.telemetry.sink import EVENTS_FILE, open_sink
from pluralis.testing.manifests import RingStage, profile
from pluralis.testing.manifests import manifest as ring_manifest
from pluralis.testing.variants import MIMO_PER_LAYER

CPU: Final = torch.device("cpu")
INDEX: Final = "model.safetensors.index.json"
# why: the checkpoint's weights are drawn from another seed than the configuration's, so a stage that served the
# configuration's own seeded weights instead of the checkpoint's holds other tensors
SEEDED: Final = SeededWeights(replace(TINY, weight_seed=TINY.weight_seed + 1))
MODEL: Final = stage_specs(TINY, range(TINY.num_hidden_layers))
# why: by hand from the variant's groups, the files each stage of the cut reads: its layers', the embedding's on the
# first and the last stage, DFlash's fusion where it holds a tap, and the head's and DFlash's on the last
HEAD_READS: Final = frozenset({"embedding", "layer-000", "layer-001", "layer-002", "layer-003", "dflash-fusion"})
BODY_READS: Final = frozenset({"layer-004", "layer-005"})
TAIL_READS: Final = frozenset(
    {"embedding", "layer-006", "layer-007", "head", "dflash-layer-0", "dflash-layer-1", "dflash-fusion", "dflash-tail"}
)
QKV: Final = f"{LAYERS}0.self_attn.qkv_proj.weight"
NORM: Final = f"{LAYERS}0.input_layernorm.weight"
# why: a name in a layer's file that no MiMo-V2 layer has (its queries and keys take no norm)
FOREIGN: Final = f"{LAYERS}0.self_attn.q_norm.weight"
CUT: Final = (range(0, 4), range(4, 6), range(6, 8))
# why: a drafter's commit of a prompt chunk's taps and the tokens around it, then the block of 7 drafts after it, the
# tiny drafter's block of 8 less its anchor; the drafter reads no meaning into the taps, so seeded rows serve
TAPS: Final = torch.randn(PROMPT_CHUNK, TINY.hidden_size, generator=torch.Generator().manual_seed(4)).bfloat16()
TOKENS: Final = tuple(
    torch.randint(0, TINY.vocab_size, (PROMPT_CHUNK + 1,), generator=torch.Generator().manual_seed(4)).tolist()
)
DRAFTS: Final = TINY.drafter.block_size - 1


def ring(model_id: str, cut: tuple[range, ...]) -> EpochManifest:
    """A ring of `model_id` over `cut`, one stage per range, at K = 3 and 32-position chunks; no address is dialled."""
    stages = [
        RingStage(node_id=f"node-{index}", address="127.0.0.1:9", layer_start=held.start, layer_end=held.stop)
        for index, held in enumerate(cut)
    ]
    model = RingModel(model_id=model_id, layers=cut[-1].stop, partition=())
    return ring_manifest(stages, model=model, execution=profile(prefill_chunk_positions=PROMPT_CHUNK))


def file_of(name: str) -> str:
    """The file the one group of the variant whose pattern matches `name` puts it in, as the repackage names it."""
    (stem, found), *_ = [
        (group.stem, found) for group in MIMO_PER_LAYER.groups if (found := group.pattern.match(name)) is not None
    ]
    return stem.format(layer=int(found["layer"])) if "layer" in found.groupdict() else stem


def stored_form(name: str, served: Tensor) -> Tensor:
    """`served` as the variant stores it: the fused QKV without its chunks' padding rows, an expert's MXFP4 values and
    scales as their bytes, every other tensor as it is."""
    spec = MODEL[name]
    if spec.stored_dtype == U8:
        return served.view(U8)
    if spec.stored_shape != spec.shape:
        return served.unflatten(0, (TINY.num_key_value_heads, -1))[:, : TINY.qkv_chunk_rows()].flatten(0, 1)
    return served


def pinned(path: Path) -> PinnedFile:
    data = path.read_bytes()
    return PinnedFile(name=path.name, size_bytes=len(data), sha256=hashlib.sha256(data).hexdigest())


def write_checkpoint(
    folder: Path, *, stored: Mapping[str, Tensor] | None = None, unindexed: frozenset[str] = frozenset()
) -> Checkpoint:
    """The tiny MiMo-V2's seeded weights in their stored forms, written into `folder` one file a group of the variant,
    each tensor of `stored` written as given in its group's file, with an index of every tensor written but those in
    `unindexed`; every file pinned by its own bytes."""
    tensors = {name: stored_form(name, SEEDED.tensor(name)) for name in MODEL} | dict(stored or {})
    files: dict[str, dict[str, Tensor]] = {}
    for name, tensor in tensors.items():
        files.setdefault(f"{file_of(name)}.safetensors", {})[name] = tensor.contiguous()
    for file, held in files.items():
        save_file(held, folder / file)
    weight_map = {name: f"{file_of(name)}.safetensors" for name in tensors if name not in unindexed}
    (folder / INDEX).write_text(json.dumps({"metadata": {}, "weight_map": weight_map}) + "\n")
    return Checkpoint(
        repo="test/mimo-v2-tiny",
        revision="0" * 40,
        index=pinned(folder / INDEX),
        shards=tuple(pinned(folder / file) for file in sorted(files)),
        variant="per-layer",
    )


@pytest.fixture(scope="module")
def written(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Checkpoint]:
    """One checkpoint for the module's loads, each stage copying the files it reads."""
    folder = tmp_path_factory.mktemp("checkpoint")
    return folder, write_checkpoint(folder)


def same(served: Tensor, expected: Tensor) -> bool:
    """Whether `served` has the dtype, the shape and the bytes of `expected`; torch compares no fp4 or e8m0 tensors,
    so the bytes are compared as U8."""
    return (served.dtype, served.shape) == (expected.dtype, expected.shape) and torch.equal(
        served.contiguous().view(U8), expected.contiguous().view(U8)
    )


def same_bank(served: ExpertBank, expected: ExpertBank) -> bool:
    """Whether each of the bank's four tensors is `expected`'s, by `same`."""
    return all(same(getattr(served, part.name), getattr(expected, part.name)) for part in fields(ExpertBank))


@pytest.mark.assertion("MLOAD-1")
@pytest.mark.parametrize(
    ("layers", "reads", "outside", "cuts", "routed"),
    [
        pytest.param(
            range(0, 4),
            HEAD_READS,
            frozenset({EMBEDDING, FC}),
            {FC: slice(0, 512)},
            (1, 2, 3),
            id="the-head-with-two-taps",
        ),
        pytest.param(range(4, 6), BODY_READS, frozenset(), {}, (4, 5), id="the-body-with-no-tap"),
        pytest.param(
            range(6, 8),
            TAIL_READS,
            frozenset({EMBEDDING, FINAL_NORM, OUTPUT_HEAD, FC, HIDDEN_NORM, DRAFTER_NORM, MASK_EMBEDDING}),
            {FC: slice(512, 768)},
            (6, 7),
            id="the-tail",
        ),
    ],
)
def test_each_stage_loads_its_tensors_in_their_served_forms_from_only_its_files(
    written: tuple[Path, Checkpoint],
    tmp_path: Path,
    layers: range,
    reads: frozenset[str],
    outside: frozenset[str],
    cuts: Mapping[str, slice],
    routed: tuple[int, ...],
):
    """Each stage loads from a folder that holds the index and only the files it names for that stage: exactly the
    tensors its specs name, the ones outside the layers worked out by hand, each in the dtype and shape of the seeded
    tensor its file was written from and bit for bit that tensor, so the fused QKV comes back with its zero padding
    rows, an expert's bytes as E2M1 values and E8M0 scales, and `fc` as its taps' 256-column blocks in tap order; each
    routed layer's bank, which the experts' bytes were loaded into, is the bank stacked from the seeded experts, its
    gate rows before its up rows; its report names those files. A stage that took another tap's columns or its own in
    another order, padded a chunk at the wrong rows, served an expert's bytes as U8 or under the other's view, placed
    an expert's up rows before its gate rows or in another expert's slot, served the configuration's own seeded
    weights, or needed a file of no tensor of its own fails."""
    source, checkpoint = written
    kept = {f"{stem}.safetensors" for stem in reads}
    folder = shutil.copytree(source, tmp_path / "stage", ignore=lambda _, names: set(names) - {*kept, INDEX})
    loaded = load_stage_weights(TINY, checkpoint, folder, layers, device=CPU)
    names = frozenset(loaded.names())
    rest = {name for name in names if not name.startswith((LAYERS, f"{DRAFTER}layers."))}
    expected = {name: SEEDED.tensor(name) for name in names} | {
        name: SEEDED.tensor(name)[:, columns] for name, columns in cuts.items()
    }
    files = [checkpoint.shard(name) for name in sorted(kept)]
    assert (names, rest) == (frozenset(stage_specs(TINY, layers)), outside)
    banks = [f"{LAYERS}{layer}.mlp." for layer in routed]
    assert [name for name in sorted(names) if not same(loaded.tensor(name), expected[name])] == []
    assert [mlp for mlp in banks if not same_bank(loaded.bank(mlp), SEEDED.bank(mlp))] == []
    assert (loaded.report.file_count, loaded.report.weights_digest) == (len(files), weights_digest(files))


@pytest.mark.assertion("MLOAD-1")
@pytest.mark.parametrize(
    ("write", "name", "fault"),
    [
        pytest.param(
            partial(write_checkpoint, stored={QKV: SEEDED.tensor(QKV)}),
            QKV,
            CheckpointFault.TENSOR_FORMAT,
            id="the-fused-qkv-stored-padded",
        ),
        pytest.param(
            partial(write_checkpoint, stored={NORM: SEEDED.tensor(NORM).float()}),
            NORM,
            CheckpointFault.TENSOR_FORMAT,
            id="a-bf16-norm-stored-in-fp32",
        ),
        pytest.param(
            partial(write_checkpoint, stored={FOREIGN: torch.ones(TINY.head_dim, dtype=torch.bfloat16)}),
            FOREIGN,
            CheckpointFault.TENSOR_UNEXPECTED,
            id="a-tensor-no-mimo-model-has-in-a-layers-file",
        ),
        pytest.param(
            partial(write_checkpoint, unindexed=frozenset({NORM})),
            NORM,
            CheckpointFault.TENSOR_MISSING,
            id="a-stage-tensor-the-index-places-nowhere",
        ),
    ],
)
def test_a_checkpoint_other_than_the_stages_tensors_is_refused_by_name(
    tmp_path: Path, write: Callable[[Path], Checkpoint], name: str, fault: CheckpointFault
):
    """The head stage refuses, naming the tensor, a fused QKV stored already padded, which a second padding would
    misplace; a norm the spec stores in bf16 stored in fp32, which the conversion table would round to bf16 without a
    word; a tensor the configuration's model doesn't have in a file it reads, which reading past would hide; and one of
    its own tensors that the index places in no file, which a lenient load would leave out of the stage."""
    checkpoint = write(tmp_path)
    with pytest.raises(CheckpointError, match=re.escape(name)) as refused:
        load_stage_weights(TINY, checkpoint, tmp_path, range(0, 4), device=CPU)
    assert refused.value.fault is fault


@pytest.mark.assertion("MLOAD-2")
def test_a_stage_of_a_pinned_model_loads_from_the_plugins_folder_and_reports_the_load(
    written: tuple[Path, Checkpoint], tmp_path: Path
):
    """A plugin whose table pins the tiny model's checkpoint serves the head [0, 4) from the folder it was given,
    which holds the index and only the head's six files, and its record holds one engine.weights.loaded naming those
    six files and their weights digest. A plugin that drew the configuration's seeded weights for a pinned model would
    read no file and report nothing, and one that reported a load of other files would name another digest."""
    source, checkpoint = written
    kept = {f"{stem}.safetensors" for stem in HEAD_READS}
    folder = shutil.copytree(source, tmp_path / "head", ignore=lambda _, names: set(names) - {*kept, INDEX})
    record = tmp_path / "record" / EVENTS_FILE
    plugin = MiMoV2Plugin(folder, {MIMO_V2_TINY_ID: checkpoint}, sink=open_sink(record))
    plugin.load_stage(ring(MIMO_V2_TINY_ID, CUT), 0, CpuBackend())
    events = [json.loads(line) for line in record.read_text().splitlines()]
    files = [checkpoint.shard(name) for name in sorted(kept)]
    assert [(event["event_name"], event["file_count"], event["weights_digest"]) for event in events] == [
        ("engine.weights.loaded", 6, weights_digest(files)[:DIGEST_HEX])
    ]


def slot_logits(drafter: DrafterPort) -> Tensor:
    """Each slot's logits, [DRAFTS, vocab] in fp32, of the block anchored at position 32 after the commit of TAPS at
    positions 0 to 31."""
    state = drafter.new_state()
    drafter.commit(state, 0, TAPS, TOKENS[:PROMPT_CHUNK])
    logits: list[Tensor] = []

    def propose(_: int, slot: Tensor) -> Tensor:
        logits.append(slot)
        return slot.argmax()

    drafter.draft(state, PROMPT_CHUNK, TOKENS[PROMPT_CHUNK], DRAFTS, propose)
    return torch.stack(logits)


@pytest.mark.assertion("MLOAD-2")
def test_the_tails_drafter_takes_its_stages_load_and_drafts_from_the_checkpoints_weights(
    written: tuple[Path, Checkpoint], tmp_path: Path
):
    """The tail's DFlash drafter is built from the tensors its stage's load read, the embedding and the output head
    among them, so it loads with the tail's folder gone and the record holds the one load; and after a commit of 32
    positions' taps its block of 7 drafts has, slot for slot, the logits of a drafter built on the checkpoint's own
    weights, bit for bit, on the same CPU. A drafter that read its weights again would fail on the missing folder,
    and one built on the configuration's seeded weights, which a pinned model never serves, would draft from other
    logits."""
    source, checkpoint = written
    kept = {f"{stem}.safetensors" for stem in TAIL_READS}
    folder = shutil.copytree(source, tmp_path / "tail", ignore=lambda _, names: set(names) - {*kept, INDEX})
    record = tmp_path / "record" / EVENTS_FILE
    plugin = MiMoV2Plugin(folder, {MIMO_V2_TINY_ID: checkpoint}, sink=open_sink(record))
    backend = CpuBackend()
    plugin.load_stage(ring(MIMO_V2_TINY_ID, CUT), 2, backend)
    shutil.rmtree(folder)
    drafter = plugin.load_drafter(ring(MIMO_V2_TINY_ID, CUT), backend)
    assert [json.loads(line)["event_name"] for line in record.read_text().splitlines()] == ["engine.weights.loaded"]
    assert torch.equal(slot_logits(drafter), slot_logits(DFlashDrafter(TINY, SEEDED, backend)))


@pytest.mark.assertion("MLOAD-2")
def test_mimo_v2_6_pro_rl_is_refused_without_a_folder_before_any_tensor_is_built():
    """MiMo-V2.6-Pro-RL, whose weights come from its checkpoint by the plugin's own table, is refused by name when the
    plugin was given no folder, rather than serving seeded weights under the checkpoint's model id."""
    with pytest.raises(CheckpointError, match=rf"^{CheckpointFault.FOLDER_NOT_GIVEN.value}: "):
        MiMoV2Plugin().load_stage(ring(MIMO_V26_PRO_RL_ID, RING_CUTS[MIMO_V26_PRO_RL_ID][8]), 0, CpuBackend())
