"""The DeepSeek V4 plugin's checkpoint path on the CPU, against DeepSeek's own conversion and load (LOAD-5, LOAD-6,
LOAD-10), a checkpoint stage's start through the process entry point (LOAD-8, LOAD-9), and a stage's fetch of its
files from a stand-in store and Hub on localhost (STAGEFETCH-1; the fetch's faults are `test_stage_fetch.py`'s).

The checkpoint holds the quantised tiny model's seeded weights drawn from another seed than its configuration's, so a
stage or drafter that served the configuration's own seeded weights would compute other rows. It is written as V4 Flash
0731 stores its own: one file for the embedding, one per layer, one for the stream collapse, the final norm and the
output head, one per DSpark block, and an index that names each tensor's file. As in that checkpoint's headers at
revision 7872f01b, every fp32 parameter named `*.weight` is stored in bf16 (the norms, the output head, the
compressors' projections, the Markov head's second projection and the confidence head), the hash layers' expert ids in
int64, the routed experts' packed fp4 as int8 and `wo_a` in fp8 with its block scales. The oracle is DeepSeek's
`convert.py` over the same files and `load_model` of its output into DeepSeek's model, as DeepSeek's README and
`generate.py` do, and the reference driven on that model's parameters, in bf16 and in float64 with DeepSeek's fixed
fp32 steps kept (`ReferenceV4`'s `dtype`), gives the rows and the drafts the loaded stages and drafter must compute.
Since kernels run batched, no two of them are compared by bits: each row is within MARGIN-1 of the float64 run, its
largest error at most 4 times the bf16 run's own, both floored at 4 ulps of the output's dtype at the row's largest
value, and within KERNEL-1's gate of the bf16 run (`outside_margins`). The process tests start the body stage as an
operator does, `python -m pluralis.engine`, and read its event record. V4 Flash 0731's own start needs its 167 GB
checkpoint, so the stage that starts is the quantised tiny model's, from a copy of the installed engine tree whose
checkpoint table also pins the module's checkpoint, as BUILD-1 runs a copied tree; V4 Flash 0731 is refused through the
installed build.
"""

import hashlib
import itertools
import json
import re
import shutil
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, load_model, save_file
from torch import Tensor

from pluralis.cli.ring_cut import DEEPSEEK_V4_TINY, RingModel
from pluralis.contracts.manifest import EpochManifest, Stage, TcpAddress
from pluralis.engine import config
from pluralis.engine.backends.cpu import CpuBackend
from pluralis.engine.plugins.checkpoint import Checkpoint, CheckpointError, CheckpointFault, PinnedFile, weights_digest
from pluralis.engine.plugins.deepseek_v4.checkpoint_weights import CheckpointWeights, load_stage_weights
from pluralis.engine.plugins.deepseek_v4.checkpoints import INDEX_NAME
from pluralis.engine.plugins.deepseek_v4.config import FLASH_0731, FLASH_0731_ID, FP8_BLOCK, TINY_QUANTISED
from pluralis.engine.plugins.deepseek_v4.plugin import DeepSeekV4Plugin
from pluralis.engine.plugins.deepseek_v4.weights import (
    BF16,
    E2M1_X2,
    F32,
    SeededWeights,
    Spec,
    StoredPart,
    StoredSpec,
    fp8_weight,
    weight_specs,
)
from pluralis.engine.plugins.stored_forms import bf16_from_fp8
from pluralis.engine.ports import DrafterPort, StageModelPort
from pluralis.telemetry.catalog import DIGEST_HEX
from pluralis.telemetry.sink import EVENTS_FILE, open_sink
from pluralis.testing.manifests import RingStage, profile, write_manifest
from pluralis.testing.manifests import manifest as ring_manifest
from pluralis.testing.reference import first_difference, outside_margins
from pluralis.testing.reference.deepseek_v4 import ReferenceV4, convert_checkpoint, empty_model
from pluralis.testing.reference.deepseek_v4_stage import ReferenceStage, StageInputError, StageLoadError, VerifyFrame
from pluralis.testing.stage_process import LOCALHOST, StageProcess
from pluralis.testing.weights_stand_in import WORKERS, Sources, fetched, served
from pluralis.transport import Transport

MODEL_ID = "deepseek-v4-tiny-quantised"
CPU = torch.device("cpu")
# why: the block scales of an fp8 `wo_a`, which DeepSeek's model doesn't hold, since convert.py multiplies them in
WO_A_SCALE = ".attn.wo_a.scale"
EMBEDDING_FILE = "model-embed.safetensors"
HEAD_FILE = "model-head.safetensors"


def ring(model_id: str, layers: int, cuts: tuple[int, ...]) -> EpochManifest:
    """A ring of `model_id` whose stages start at `cuts`, the coordinator on the tail."""
    bounds = (*cuts, layers)
    stages = tuple(
        Stage(
            node_id=f"node-{index}", layer_start=start, layer_end=end, address=TcpAddress(host="127.0.0.1", port=7000)
        )
        for index, (start, end) in enumerate(itertools.pairwise(bounds))
    )
    return EpochManifest(
        version=1,
        ring_id="ring-1",
        ring_epoch=1,
        model_id=model_id,
        model_layer_count=layers,
        stages=stages,
        coordinator_stage=len(stages) - 1,
        profile=profile(),
    )


# why: two stages of the tiny model, the head with the embedding and layers 0 to 3, the tail with layers 4 to 7, the
# output head and DSpark, whose taps are layers 5 to 7
RING = ring(MODEL_ID, TINY_QUANTISED.n_layers, (0, 4))
FLASH_RING = ring(FLASH_0731_ID, FLASH_0731.n_layers, (0, 14, 28))
# why: the parameters the plugin keeps in the checkpoint's bf16 where DeepSeek's model holds them in fp32, the
# attention's and the indexer's compressors' projections, not the attention's own `wkv`
COMPRESSOR_PROJECTION = re.compile(r"\.compressor\.(wkv|wgate)\.weight$")
WKV, WGATE = "wkv.weight", "wgate.weight"
NO_PIN = Checkpoint(
    repo=f"test/{MODEL_ID}",
    revision="0" * 40,
    index=PinnedFile(name=INDEX_NAME, size_bytes=0, sha256="0" * 64),
    shards=(),
)
# why: by hand from the layout below, the files each stage reads, the tail's with the embedding DSpark shares
HEAD_READS = frozenset({EMBEDDING_FILE, *(f"model-layers-{layer}.safetensors" for layer in range(4))})
TAIL_READS = frozenset(
    {
        EMBEDDING_FILE,
        HEAD_FILE,
        *(f"model-layers-{layer}.safetensors" for layer in range(4, 8)),
        *(f"model-mtp-{block}.safetensors" for block in range(TINY_QUANTISED.n_mtp_layers)),
    }
)
# why: the checkpoint's weights are drawn from another seed than the configuration's, so a stage or drafter that served
# the configuration's own seeded weights instead of the checkpoint's computes other rows
CHECKPOINT_CONFIG = replace(TINY_QUANTISED, weight_seed=TINY_QUANTISED.weight_seed + 1)
# why: one decode row of three positions, so DSpark's block anchored at position 2, the first the reference drafts,
# follows two committed taps
TOKENS = (5, 300, 77)
ANCHOR = len(TOKENS) - 1


def stored_form(name: str, spec: Spec, weights: SeededWeights) -> dict[str, Tensor]:
    """The tensors the checkpoint stores for the model's tensor `name`, in the formats of V4 Flash 0731's files."""
    tensor = weights.tensor(name)
    if isinstance(spec, StoredSpec) and spec.part is StoredPart.FP8_AS_BF16:
        values, scales = fp8_weight(tensor)
        return {name: values.contiguous(), name.removesuffix(".weight") + ".scale": scales.contiguous()}
    if tensor.dtype == F32 and name.endswith(".weight"):
        return {name: tensor.to(BF16)}
    if tensor.dtype == torch.int32:
        return {name: tensor.to(torch.int64)}
    if tensor.dtype == E2M1_X2:
        return {name: tensor.view(torch.int8)}
    return {name: tensor}


def shard_of(name: str) -> str:
    """The file V4 Flash's layout puts a tensor in: the embedding's, its layer's or DSpark block's, or the head's."""
    if name == "embed.weight":
        return EMBEDDING_FILE
    found = re.match(r"(layers|mtp)\.(\d+)\.", name)
    return HEAD_FILE if found is None else f"model-{found[1]}-{found[2]}.safetensors"


def pinned(path: Path) -> PinnedFile:
    data = path.read_bytes()
    return PinnedFile(name=path.name, size_bytes=len(data), sha256=hashlib.sha256(data).hexdigest())


def write_checkpoint(folder: Path, leave_out: str = "", replaced: Mapping[str, Tensor] | None = None) -> Checkpoint:
    """The quantised tiny model's weights, drawn from CHECKPOINT_CONFIG's seed, written into `folder` in V4 Flash's
    formats and layout, each tensor in `replaced` stored as given instead, with an index that places every tensor but
    `leave_out`, all pinned by their own bytes."""
    weights = SeededWeights(CHECKPOINT_CONFIG)
    files: dict[str, dict[str, Tensor]] = {}
    for name, spec in weight_specs(TINY_QUANTISED).items():
        files.setdefault(shard_of(name), {}).update(stored_form(name, spec, weights))
    for name, tensor in (replaced or {}).items():
        files[shard_of(name)][name] = tensor
    for file, tensors in files.items():
        save_file(tensors, folder / file)
    weight_map = {name: file for file, tensors in files.items() for name in tensors if name != leave_out}
    (folder / INDEX_NAME).write_text(json.dumps({"metadata": {}, "weight_map": weight_map}, indent=2) + "\n")
    return Checkpoint(
        repo=f"test/{MODEL_ID}",
        revision="0" * 40,
        index=pinned(folder / INDEX_NAME),
        shards=tuple(pinned(folder / file) for file in sorted(files)),
    )


@pytest.fixture(scope="module")
def written(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Checkpoint]:
    """One checkpoint for the module's tests; a test that removes files copies the folder first."""
    folder = tmp_path_factory.mktemp("checkpoint")
    return folder, write_checkpoint(folder)


def widened(name: str, ours: Tensor) -> Tensor:
    """The plugin's tensor `name` in the dtype DeepSeek's model holds it in: a compressor's projection, which the
    plugin keeps in the checkpoint's bf16, widened to the fp32 DeepSeek's loader widens it to, and any other as is."""
    return ours.float() if COMPRESSOR_PROJECTION.search(name) else ours


def deepseeks_joined(theirs: Mapping[str, Tensor], prefix: str) -> Tensor:
    """DeepSeek's two projections of the compressor at `prefix` as the stage's joined tensor holds them, `wkv`'s rows
    then `wgate`'s."""
    return torch.cat([theirs[f"{prefix}{WKV}"], theirs[f"{prefix}{WGATE}"]]).detach()


def same_bits(ours: Tensor, theirs: Tensor) -> bool:
    return (
        ours.dtype == theirs.dtype
        and ours.shape == theirs.shape
        and torch.equal(ours.reshape(-1).view(torch.uint8), theirs.reshape(-1).view(torch.uint8))
    )


class ConvertedWeights:
    """The parameters of DeepSeek's model after DeepSeek's own convert.py and load_model read a checkpoint, by name, so
    the reference computes on them and never on the plugin's load."""

    def __init__(self, model: torch.nn.Module) -> None:
        self._tensors = {name: parameter.detach() for name, parameter in model.named_parameters()}

    def names(self) -> tuple[str, ...]:
        return tuple(self._tensors)

    def tensor(self, name: str) -> Tensor:
        return self._tensors[name]


@pytest.fixture(scope="module")
def converted(
    written: tuple[Path, Checkpoint], tmp_path_factory: pytest.TempPathFactory
) -> tuple[ReferenceV4, ReferenceV4]:
    """DeepSeek's reference on what DeepSeek's own convert.py and load_model make of the module's checkpoint, in bf16,
    the reference implementation, and in float64, the oracle of its declared algorithm; each runs a sequence once for
    every test."""
    folder, _ = written
    model = empty_model(TINY_QUANTISED)
    load_model(model, convert_checkpoint(folder, tmp_path_factory.mktemp("converted"), TINY_QUANTISED), strict=False)
    weights = ConvertedWeights(model)
    return ReferenceV4(TINY_QUANTISED, weights), ReferenceV4(TINY_QUANTISED, weights, dtype=torch.float64)


def holding(source: Path, kept: frozenset[str], folder: Path) -> Path:
    """`folder`, a copy of the checkpoint in `source` with only the files `kept` and the index."""
    shutil.copytree(
        source, folder, ignore=lambda _, names: [name for name in names if name not in {*kept, INDEX_NAME}]
    )
    return folder


def decode_row(head: StageModelPort, tail: StageModelPort) -> tuple[Tensor, Tensor]:
    """The tail's logits, [3, vocab] in fp32, and its taps for one decode row of TOKENS from position 0, run through
    the head and then the tail, each on a fresh state."""
    draft_length = RING.profile.draft_length
    hidden = head.run(head.new_state(draft_length), 0, TOKENS, None).hidden
    output = tail.run(tail.new_state(draft_length), 0, TOKENS, hidden)
    assert output.logits is not None
    assert output.taps is not None
    return output.logits, output.taps


def drafted_logits(drafter: DrafterPort, taps: Tensor) -> Tensor:
    """The Markov-biased logits each slot of DSpark's block anchored at ANCHOR hands `propose`, [block, vocab] in fp32,
    once the taps of the positions before the anchor are committed; each draft is its slot's argmax, as the reference
    drafts at temperature 0."""
    state = drafter.new_state()
    drafter.commit(state, 0, taps[:ANCHOR], TOKENS[:ANCHOR])
    seen: list[Tensor] = []

    def propose(slot: int, logits: Tensor) -> Tensor:
        del slot
        seen.append(logits.clone())
        return logits.argmax()

    drafter.draft(state, ANCHOR, TOKENS[ANCHOR], TINY_QUANTISED.dspark_block_size, propose)
    return torch.stack(seen)


def dequantised_wo_a(weights: CheckpointWeights) -> dict[str, Tensor]:
    """A stage's parameters by name, each `wo_a` it keeps in fp8 turned into bf16 by convert.py's rule
    (`stored_forms.bf16_from_fp8`, exact) and its block scales left out, as DeepSeek's model holds it."""
    scales = {name for name in weights.names() if name.endswith(WO_A_SCALE)}
    parameters = {name: weights.tensor(name) for name in weights.names() if name not in scales}
    for name in scales:
        weight = name.removesuffix(".scale") + ".weight"
        parameters[weight] = bf16_from_fp8(parameters[weight], weights.tensor(name), FP8_BLOCK)
    return parameters


@pytest.mark.assertion("LOAD-5")
@pytest.mark.parametrize("fp8_wo_a", [False, True], ids=["wo-a-bf16", "wo-a-fp8"])
def test_a_stage_from_a_checkpoint_holds_what_deepseeks_own_conversion_and_load_give(written, tmp_path, fp8_wo_a):
    """A stage holding every layer and DSpark has, from the checkpoint, exactly the parameters DeepSeek's model has
    after DeepSeek's convert.py and load_model read the same files: the same names, dtypes, shapes and bits, and no
    parameter of DeepSeek's left unloaded, but for the compressors' projections, which the stage keeps in the
    checkpoint's bf16 and DeepSeek's model widens to fp32; each compressor's joined tensor, which its one product
    reads, is DeepSeek's `wkv` rows then its `wgate` rows; and a stage that keeps `wo_a` in fp8, as a CUDA stage under
    `config.FP8_WO_A` does, holds each as values and block scales that give DeepSeek's bf16 `wo_a` once dequantised. A
    `wo_a` dequantised on the wrong blocks or kept with another layer's scales, an expert's bytes read as another
    dtype, a norm left in bf16 or upcast wrong, an expert id cast wrong, or a tensor of the wrong file or none each
    shows as a parameter that differs or is missing; a compressor's halves placed the other way round, or a projection
    placed outside its joined tensor, which leaves that tensor's bytes unwritten, shows as a joined tensor that
    differs, though each projection's own view holds DeepSeek's bits."""
    folder, checkpoint = written
    ours = load_stage_weights(
        TINY_QUANTISED, checkpoint, folder, range(8), drafter=True, device=CPU, fp8_wo_a=fp8_wo_a
    )
    model = empty_model(TINY_QUANTISED)
    missing, unexpected = load_model(model, convert_checkpoint(folder, tmp_path, TINY_QUANTISED), strict=False)
    theirs, served = dict(model.named_parameters()), dequantised_wo_a(ours)
    assert (sorted(missing), sorted(unexpected)) == ([], [])
    assert sorted(served) == sorted(theirs)
    assert [name for name in sorted(theirs) if not same_bits(widened(name, served[name]), theirs[name])] == []
    compressors = sorted(name.removesuffix(WKV) for name in theirs if name.endswith(f".compressor.{WKV}"))
    assert compressors
    assert [
        prefix
        for prefix in compressors
        if not same_bits(ours.joined((f"{prefix}{WKV}", f"{prefix}{WGATE}")).float(), deepseeks_joined(theirs, prefix))
    ] == []


@pytest.mark.assertion("LOAD-5")
@pytest.mark.parametrize(
    ("names", "offset"),
    [
        # units: bytes, wq_a's 128 rows (q_lora_rank) of 256 fp8 values (dim)
        (("layers.3.attn.wq_a.weight", "layers.3.attn.wkv.weight"), 128 * 256),
        # units: bytes, w1's one row of scales (moe_inter_dim 128 / 128) of two e8m0 values (dim 256 / 128)
        (("mtp.0.ffn.shared_experts.w1.scale", "mtp.0.ffn.shared_experts.w3.scale"), 1 * 2),
        # units: bytes, the compressor's wkv, 128 rows (head_dim at ratio 8) of 256 bf16 values (dim), two bytes each;
        # the same layer's attention `wkv` is the second member of the first row's pair
        (("layers.3.attn.compressor.wkv.weight", "layers.3.attn.compressor.wgate.weight"), 128 * 256 * 2),
    ],
    ids=["a-layers-latent-weights", "dsparks-shared-expert-scales", "a-compressors-projections"],
)
def test_a_stage_from_a_checkpoint_holds_each_pair_it_reads_as_one_weight_once(written, names, offset):
    """Each projection of a pair a layer or DSpark block reads as one weight, a pair run as one GEMM or a compressor's
    `wkv` and `wgate`, is a view of its rows in the pair's one tensor, the first projection's rows first, so a stage
    holds the pair once. A load that wrote a member into a buffer of its own, or the joined tensor as a second copy,
    holds twice the pair's bytes on the card and lets the product read bytes the member's name no longer gives."""
    folder, checkpoint = written
    ours = load_stage_weights(TINY_QUANTISED, checkpoint, folder, range(8), drafter=True, device=CPU, fp8_wo_a=False)
    joined = ours.joined(names)
    assert [ours.tensor(name).data_ptr() - joined.data_ptr() for name in names] == [0, offset]


@pytest.mark.assertion("LOAD-6")
@pytest.mark.assertion("LOAD-10")
def test_each_stage_reads_only_its_files_and_computes_deepseeks_rows_on_them(
    written: tuple[Path, Checkpoint], converted: tuple[ReferenceV4, ReferenceV4], tmp_path: Path
):
    """The head and the tail each load from a folder that holds the index and only the files it names for that stage.
    The head's are the embedding's and its layers', and the tail's its layers', the head's, DSpark's and the
    embedding's, which DSpark shares. One decode row through the two then gives logits within MARGIN-1 of DeepSeek's
    model in float64 on the checkpoint after its own convert.py and load_model, and within KERNEL-1's gate of it in
    bf16. A stage that read the whole checkpoint, or another stage's layer, would need a file that is gone, and a stage
    that loaded its files but served other weights, the configuration's seeded ones among them, or dequantised an fp8
    weight with another block's scale, would give logits past the margins."""
    source, checkpoint = written
    backend = CpuBackend()
    pins = {MODEL_ID: checkpoint}
    head_plugin = DeepSeekV4Plugin(checkpoint_folder=holding(source, HEAD_READS, tmp_path / "head"), checkpoints=pins)
    tail_plugin = DeepSeekV4Plugin(checkpoint_folder=holding(source, TAIL_READS, tmp_path / "tail"), checkpoints=pins)
    logits, _ = decode_row(head_plugin.load_stage(RING, 0, backend), tail_plugin.load_stage(RING, 1, backend))
    reference, oracle = converted
    assert outside_margins(logits, reference.rows(TOKENS), oracle.rows(TOKENS)) is None


@pytest.mark.assertion("LOAD-6")
def test_the_tail_cannot_load_its_drafter_without_the_embeddings_file(written, tmp_path: Path):
    """DSpark embeds its block with the target's embedding, so the tail reads the embedding's file though it holds no
    layer 0, and a tail without that file is refused naming it rather than drafting from no embedding."""
    source, checkpoint = written
    folder = holding(source, TAIL_READS, tmp_path / "checkpoint")
    (folder / EMBEDDING_FILE).unlink()
    plugin = DeepSeekV4Plugin(checkpoint_folder=folder, checkpoints={MODEL_ID: checkpoint})
    with pytest.raises(CheckpointError, match=f"^{CheckpointFault.FILE_MISSING.value}: {EMBEDDING_FILE} "):
        plugin.load_stage(RING, 1, CpuBackend())


@pytest.mark.assertion("LOAD-6")
@pytest.mark.assertion("LOAD-9")
@pytest.mark.assertion("LOAD-10")
def test_the_tails_drafter_takes_its_stages_weights_without_reading_the_checkpoint_again(
    written: tuple[Path, Checkpoint], converted: tuple[ReferenceV4, ReferenceV4], tmp_path: Path
):
    """The tail's drafter is built from the tensors its stage's load read, the embedding and the output head among
    them, so it loads with the checkpoint's folder gone, the record holds the one load, the tail's taps are within the
    error margins of DeepSeek's on the converted checkpoint, and the block the drafter drafts from those taps has
    logits within MARGIN-1 of DeepSeek's forward_spec in float64 from the same taps and within KERNEL-1's gate of it in
    bf16. A drafter that read its weights again would hold a second copy of the head's fp32 projection, 2.1 GB on V4
    Flash, and read its files twice; a report made per weight request would count the load twice; and a tail or a
    drafter built on other weights than the load's would hand on taps or draft from logits past the margins."""
    source, checkpoint = written
    folder = tmp_path / "checkpoint"
    shutil.copytree(source, folder)
    record = tmp_path / "record" / EVENTS_FILE
    plugin = DeepSeekV4Plugin(checkpoint_folder=folder, checkpoints={MODEL_ID: checkpoint}, sink=open_sink(record))
    backend = CpuBackend()
    tail = plugin.load_stage(RING, 1, backend)
    shutil.rmtree(folder)
    drafter = plugin.load_drafter(RING, backend)
    head = DeepSeekV4Plugin(checkpoint_folder=source, checkpoints={MODEL_ID: checkpoint}).load_stage(RING, 0, backend)
    _, taps = decode_row(head, tail)
    reference, oracle = converted
    expected, truth = (each.drafts_from(TOKENS, taps)[ANCHOR] for each in converted)
    assert [json.loads(line)["event_name"] for line in record.read_text().splitlines()] == ["engine.weights.loaded"]
    assert outside_margins(taps, reference.taps(TOKENS), oracle.taps(TOKENS)) is None
    assert outside_margins(drafted_logits(drafter, taps), expected, truth) is None


# why: 40 tokens, as MODEL-1's prompt, which cross the tiny model's ratio-4 and ratio-8 compression boundaries and its
# 16-position window's wrap
STAGE_TOKENS = tuple(
    torch.randint(0, TINY_QUANTISED.vocab_size, (40,), generator=torch.Generator().manual_seed(4)).tolist()
)


def layer_files(layers: range) -> set[str]:
    """The files the module's layout gives these layers, one a layer."""
    return {f"model-layers-{layer}.safetensors" for layer in layers}


def cut(folder: Path, layers: range, scratch: Path) -> ReferenceStage:
    """DeepSeek's reference cut at `layers`, loaded from the checkpoint in `folder`."""
    stage = ReferenceStage(TINY_QUANTISED, layers)
    stage.load(folder, scratch)
    return stage


@pytest.mark.assertion("ORACLE-3")
def test_the_reference_cut_at_a_head_a_body_and_a_tail_gives_the_whole_references_rows(
    written: tuple[Path, Checkpoint], converted: tuple[ReferenceV4, ReferenceV4], tmp_path: Path
):
    """DeepSeek's reference cut at a head [0, 3), a body [3, 5) and a tail [5, 8), each loaded through DeepSeek's
    convert.py from a folder of its own files alone, gives at every position of a 40-token sequence logits within
    MARGIN-1 of the whole reference in float64 on the converted checkpoint and within KERNEL-1's gate of it in bf16,
    each cut fed the streams of the one before. A cut that left a parameter unloaded or loaded a tensor into another
    layer, fed a position another position's streams, or collapsed the streams anywhere but the tail would give logits
    past the margins, and one that needed another stage's file would not load. The gpu lane holds a real checkpoint's
    stages to this cut."""
    source, _ = written
    head = cut(
        holding(source, frozenset({EMBEDDING_FILE, *layer_files(range(3))}), tmp_path / "head"),
        range(3),
        tmp_path / "s0",
    )
    body = cut(holding(source, frozenset(layer_files(range(3, 5))), tmp_path / "body"), range(3, 5), tmp_path / "s1")
    tail_files = frozenset({HEAD_FILE, *layer_files(range(5, 8))})
    tail = cut(holding(source, tail_files, tmp_path / "tail"), range(5, 8), tmp_path / "s2")

    logits = tail.rows(STAGE_TOKENS, body.rows(STAGE_TOKENS, head.rows(STAGE_TOKENS)))

    reference, oracle = converted
    expected, truth = reference.rows(STAGE_TOKENS), oracle.rows(STAGE_TOKENS)
    assert outside_margins(logits, expected, truth) is None


# why: verify frames as (start, width, kept) of every width from 2 to 6 on one state, each starting where the one
# before stopped keeping, whose rejected drafts cross the ratio-8 entry at 8 and the window's wrap at 16
REWOUND = (
    (0, 4, 4),
    (4, 3, 1),
    (5, 5, 0),
    (5, 2, 2),
    (7, 6, 2),
    (9, 4, 4),
    (13, 6, 1),
    (14, 3, 0),
    (14, 5, 5),
    (19, 2, 1),
)
# why: a rejected draft runs on another token of the vocabulary
REJECTED_SHIFT = 97


def verify_frame(start: int, width: int, kept: int) -> VerifyFrame:
    """The frame from `start` of `width` tokens of STAGE_TOKENS, the ones past its first `kept` changed to rejected
    drafts."""
    tokens = tuple(
        STAGE_TOKENS[p] if p < start + kept else (STAGE_TOKENS[p] + REJECTED_SHIFT) % TINY_QUANTISED.vocab_size
        for p in range(start, start + width)
    )
    return VerifyFrame(start=start, tokens=tokens, kept=kept)


@pytest.mark.assertion("ORACLE-3")
def test_the_reference_cut_gives_each_rewound_frame_the_rows_of_its_kept_prefix_and_its_tokens(
    written: tuple[Path, Checkpoint], tmp_path: Path
):
    """A head cut [0, 3) fed verify frames of every width from 2 to 6 on one state, rejected drafts included and
    rewound across the ratio-8 entry and the window's wrap, gives each frame's rows bit for bit as a fresh cut fed the
    kept sequence before the frame and then the frame's own tokens, one token at a time. A rewind that left a rejected
    draft in a cache or in a compressor's open window, or put back a cache it should have kept, would give the frames
    after it other rows, and the gpu lane's MODEL-1 compares every frame's rows against these."""
    source, _ = written
    frames = [verify_frame(*frame) for frame in REWOUND]

    rewound = cut(source, range(3), tmp_path / "rewound").frames(frames)
    fresh = [
        cut(source, range(3), tmp_path / f"fresh-{index}").rows(STAGE_TOKENS[: frame.start] + frame.tokens)
        for index, frame in enumerate(frames)
    ]

    for frame, rows, alone in zip(frames, rewound, fresh, strict=True):
        assert first_difference(rows, alone[frame.start :]) is None


@pytest.mark.assertion("ORACLE-3")
def test_a_cut_gives_a_later_sequence_the_rows_a_fresh_cut_gives(written: tuple[Path, Checkpoint], tmp_path: Path):
    """A head cut [0, 3) that has computed one 40-token sequence gives a second, other sequence's rows bit for bit as
    a fresh cut does, so a real stage loads once for many sequences. A cut that ran the second sequence on the
    first's caches or open compressor windows would give other rows."""
    second = STAGE_TOKENS[::-1]
    reused = cut(written[0], range(3), tmp_path / "reused")
    reused.rows(STAGE_TOKENS)

    rows = reused.rows(second)

    assert first_difference(rows, cut(written[0], range(3), tmp_path / "fresh").rows(second)) is None


@pytest.mark.assertion("ORACLE-3")
def test_a_body_cut_refuses_rows_without_the_streams_before_it(written: tuple[Path, Checkpoint], tmp_path: Path):
    """A body asked for rows without the streams of the stage before it is refused by name, since it has no token
    to embed."""
    stage = cut(written[0], range(3, 5), tmp_path / "scratch")

    with pytest.raises(StageInputError, match="needs the streams"):
        stage.rows(STAGE_TOKENS)


# why: a parameter of layer 1, in the head cut [0, 3), and a tensor no layer of DeepSeek's model holds
CUT_PARAMETER = "layers.1.ffn_norm.weight"
STRAY = "layers.1.stray.weight"


def unplaced(folder: Path) -> None:
    """The checkpoint with an index that places no file for CUT_PARAMETER."""
    write_checkpoint(folder, leave_out=CUT_PARAMETER)


def dropped(folder: Path) -> None:
    """The checkpoint whose layer 1 file no longer holds CUT_PARAMETER, which its index still places there."""
    write_checkpoint(folder)
    tensors = load_file(folder / shard_of(CUT_PARAMETER))
    del tensors[CUT_PARAMETER]
    save_file(tensors, folder / shard_of(CUT_PARAMETER))


def stray(folder: Path) -> None:
    """The checkpoint whose layer 1 file also holds STRAY."""
    write_checkpoint(folder, replaced={STRAY: torch.zeros(4)})


def listed_map(folder: Path) -> None:
    """The checkpoint whose index holds its weight_map's file names as a list."""
    write_checkpoint(folder)
    (folder / INDEX_NAME).write_text(json.dumps({"weight_map": [shard_of(CUT_PARAMETER)]}), encoding="utf-8")


def numbered_file(folder: Path) -> None:
    """The checkpoint whose index places CUT_PARAMETER in file 3, a number, not a file's name."""
    write_checkpoint(folder)
    index = json.loads((folder / INDEX_NAME).read_text(encoding="utf-8"))
    index["weight_map"][CUT_PARAMETER] = 3
    (folder / INDEX_NAME).write_text(json.dumps(index), encoding="utf-8")


@pytest.mark.assertion("ORACLE-3")
@pytest.mark.parametrize(
    ("make", "refusal"),
    [
        pytest.param(
            unplaced, f"places no file for 1 of its parameters, first '{CUT_PARAMETER}'", id="no-file-placed"
        ),
        pytest.param(
            dropped, f"no converted file gives 1 of its parameters, first '{CUT_PARAMETER}'", id="not-in-its-file"
        ),
        pytest.param(stray, f"holds 1 tensors the stage lacks, first '{STRAY}'", id="a-tensor-the-cut-lacks"),
        pytest.param(listed_map, "holds no weight_map of tensor names to file names", id="a-weight-map-as-a-list"),
        pytest.param(numbered_file, "holds no weight_map of tensor names to file names", id="a-file-as-a-number"),
    ],
)
def test_a_checkpoint_that_does_not_give_the_cut_exactly_its_parameters_is_refused_by_name(make, refusal, tmp_path):
    """A head cut [0, 3) whose checkpoint's index places no file for one of its parameters, whose file no longer holds
    a parameter the index places there, or whose file holds a tensor the cut lacks, is refused naming the tensor. A
    cut that computed with a parameter it never loaded would compute with whatever memory held, and one that took a
    stray tensor would load a checkpoint of another layout, so the gpu lane would grade a stage against garbage."""
    folder = tmp_path / "checkpoint"
    folder.mkdir()
    make(folder)
    stage = ReferenceStage(TINY_QUANTISED, range(3))

    with pytest.raises(StageLoadError, match=re.escape(refusal)):
        stage.load(folder, tmp_path / "scratch")


@pytest.mark.assertion("LOAD-6")
def test_a_tensor_the_index_places_in_no_file_is_refused_before_any_shard_is_read(tmp_path: Path):
    """An index that lacks a tensor the stage takes is refused naming the tensor, before any shard is read; a stage
    that read on would only find the gap after reading its files, or serve without the tensor."""
    checkpoint = write_checkpoint(tmp_path, leave_out="layers.2.attn.wo_a.scale")
    plugin = DeepSeekV4Plugin(checkpoint_folder=tmp_path, checkpoints={MODEL_ID: checkpoint})
    with pytest.raises(CheckpointError, match=f"^{CheckpointFault.TENSOR_MISSING.value}: .*layers.2.attn.wo_a.scale"):
        plugin.load_stage(RING, 0, CpuBackend())


@pytest.mark.assertion("LOAD-6")
@pytest.mark.parametrize(
    ("plugin", "manifest"),
    [
        pytest.param(DeepSeekV4Plugin(), FLASH_RING, id="v4-flash-0731-by-the-plugins-own-table"),
        pytest.param(DeepSeekV4Plugin(checkpoints={MODEL_ID: NO_PIN}), RING, id="a-tiny-model-given-a-checkpoint"),
    ],
)
def test_a_configuration_with_a_checkpoint_is_refused_without_a_folder(
    plugin: DeepSeekV4Plugin, manifest: EpochManifest
):
    """A model whose weights come from a checkpoint, V4 Flash 0731 by the plugin's own table among them, is refused
    by name when the plugin was given no folder, before any tensor is built, rather than serving seeded weights under
    the checkpoint's model id."""
    with pytest.raises(CheckpointError, match=f"^{CheckpointFault.FOLDER_NOT_GIVEN.value}: "):
        plugin.load_stage(manifest, 0, CpuBackend())


@pytest.mark.assertion("LOAD-7")
@pytest.mark.parametrize(
    ("name", "stored"),
    [
        pytest.param("layers.0.attn_norm.weight", torch.ones(256, dtype=torch.float16), id="a-norm-in-fp16"),
        pytest.param("layers.0.attn_norm.weight", torch.ones(255, dtype=BF16), id="a-norm-one-short"),
        pytest.param("layers.0.attn.wo_a.weight", torch.zeros(128, 256, dtype=BF16), id="wo-a-in-bf16"),
        pytest.param(
            "layers.0.attn.wo_a.scale",
            torch.ones(1, 1, dtype=torch.float32).to(torch.float8_e8m0fnu),
            id="wo-a-scale-shape",
        ),
    ],
)
def test_a_tensor_stored_in_a_form_its_parameter_cannot_take_is_refused_by_name(tmp_path: Path, name, stored):
    """A tensor whose stored shape is not its parameter's, or whose dtype is neither its parameter's nor one DeepSeek's
    load casts from exactly, is refused naming it, and so is a `wo_a` stored in another form than fp8 with its block
    scales. A load that took it would cast it on the fly, keep the wrong dtype or read a block's scale from another."""
    checkpoint = write_checkpoint(tmp_path, replaced={name: stored})
    with pytest.raises(CheckpointError, match=f"^{CheckpointFault.TENSOR_FORMAT.value}: {name} is stored as"):
        load_stage_weights(TINY_QUANTISED, checkpoint, tmp_path, range(4), drafter=False, device=CPU, fp8_wo_a=False)


# why: V4 Flash 0731 cut as its first ring serves it, the tail holding DSpark's tap layers 40 to 42
FLASH = RingModel(
    model_id=FLASH_0731_ID, layers=FLASH_0731.n_layers, partition=(("head", 0, 14), ("body", 14, 28), ("tail", 28, 43))
)
# why: the ring lane's partition of the tiny model, here at the quantised configuration whose checkpoint this module
# writes
TINY_RING = RingModel(model_id=MODEL_ID, layers=TINY_QUANTISED.n_layers, partition=DEEPSEEK_V4_TINY.partition)
# why: by hand from the layout above, the files the body [3, 5) of TINY_RING reads
BODY_READS = ("model-layers-3.safetensors", "model-layers-4.safetensors")
# units: seconds a link of the test waits for the stage's side of it
PATIENCE_S = 10.0
# units: milliseconds. why: the body's 3.5 MB load takes a few, and its time in nanoseconds would be far past this
LOAD_BOUND_MS = 10_000


def pinned_engine_tree(root: Path, checkpoint: Checkpoint) -> Path:
    """A copy of the installed `pluralis.engine` tree under `root` whose checkpoint table also pins `checkpoint` for
    the quantised tiny model, so a stage process that imports it reads that model's weights from a folder; the folder
    that goes first on the process's PYTHONPATH. The copy names its own engine build."""
    package = root / "pluralis" / "engine"
    shutil.copytree(Path(config.__file__).parent, package, ignore=shutil.ignore_patterns("__pycache__"))
    table = package / "plugins" / "deepseek_v4" / "checkpoints.py"
    pin = f"\nCHECKPOINTS = MappingProxyType({{**CHECKPOINTS, {MODEL_ID!r}: {checkpoint!r}}})\n"
    table.write_text(table.read_text(encoding="utf-8") + pin, encoding="utf-8")
    return root


@pytest.fixture(scope="module")
def pinned_tree(written: tuple[Path, Checkpoint], tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The installed engine tree with the module's checkpoint pinned for the quantised tiny model."""
    _, checkpoint = written
    return pinned_engine_tree(tmp_path_factory.mktemp("engine"), checkpoint)


@dataclass(frozen=True, slots=True, kw_only=True)
class Body:
    """A body stage process and the test's two endpoints, which play its head and its tail."""

    stage: StageProcess
    head: Transport
    tail: Transport


@contextmanager
def body_stage(
    tmp_path: Path, model: RingModel, *, folder: Path | None = None, tree: Path | None = None
) -> Iterator[Body]:
    """The body stage of a ring of `model`, started as an operator starts it from the engine tree `tree` (the
    installed one when None) with `folder` as its checkpoint folder, and handed the ring's manifest, which names that
    tree's build; the process is closed when the block ends."""
    (head_id, head_start, head_end), (body_id, body_start, body_end), (tail_id, tail_start, tail_end) = model.partition
    head, tail = Transport("tcp", LOCALHOST), Transport("tcp", LOCALHOST)
    build = config.ENGINE_BUILD.value if tree is None else config.engine_build(tree / "pluralis" / "engine")
    with StageProcess.start(body_id, "tcp", tmp_path / body_id, import_path=tree, checkpoint_folder=folder) as stage:
        stages = [
            RingStage(node_id=head_id, address=head.address, layer_start=head_start, layer_end=head_end),
            RingStage(node_id=body_id, address=stage.address, layer_start=body_start, layer_end=body_end),
            RingStage(node_id=tail_id, address=tail.address, layer_start=tail_start, layer_end=tail_end),
        ]
        ring = ring_manifest(stages, model=model, execution=profile(engine_build=build))
        stage.deliver(write_manifest(ring, tmp_path / "manifest.json"))
        yield Body(stage=stage, head=head, tail=tail)


def refusal(body: Body) -> tuple[int, list[tuple[object, object]]]:
    """The exit status of a stage that stops by itself, and each event of its record as its name and its reason."""
    status = body.stage.wait()
    return status, [(event["event_name"], event.get("reason")) for event in body.stage.events()]


def no_folder(tmp_path: Path) -> None:
    """No checkpoint folder at all."""
    del tmp_path


def empty_folder(tmp_path: Path) -> Path:
    """A checkpoint folder that holds none of the checkpoint's files."""
    folder = tmp_path / "empty"
    folder.mkdir()
    return folder


@pytest.mark.assertion("LOAD-8")
@pytest.mark.parametrize(
    ("folder", "reason"),
    [
        pytest.param(no_folder, "checkpoint_folder_not_given", id="without-a-folder"),
        pytest.param(empty_folder, "checkpoint_file_missing", id="with-a-folder-without-its-files"),
    ],
)
def test_a_v4_flash_stage_started_without_its_checkpoint_refuses_by_name(
    tmp_path: Path, folder: Callable[[Path], Path | None], reason: str
):
    """A V4 Flash 0731 stage started with no checkpoint folder, or with one that holds none of the checkpoint's files,
    writes exactly one event, engine.process.failed naming the fault, and exits with status 1; the second fault shows
    that the folder reached the plugin. A failure named by its exception's type, CheckpointError, would leave the
    operator to guess whether the folder, a file or a pin was wrong."""
    with body_stage(tmp_path, FLASH, folder=folder(tmp_path)) as body:
        outcome = refusal(body)
    assert outcome == (1, [("engine.process.failed", reason)])


def break_header(path: Path) -> None:
    """Overwrite the opening brace of a safetensors file's header, after its 8-byte length prefix, so the header is no
    longer a JSON object and the file keeps its size."""
    data = bytearray(path.read_bytes())
    data[8] = ord("[")
    path.write_bytes(data)


@pytest.mark.assertion("LOAD-8")
def test_a_stage_whose_shard_header_is_broken_refuses_by_the_headers_fault(
    written: tuple[Path, Checkpoint], pinned_tree: Path, tmp_path: Path
):
    """A stage of a build that pins its checkpoint, one of whose shards holds a header that is not a JSON object at its
    pinned size, writes exactly one event, engine.process.failed with reason checkpoint_header_invalid, and exits with
    status 1. A header refusal named by its type, FormatError, would not say which of the format's rules failed."""
    source, _ = written
    folder = tmp_path / "checkpoint"
    shutil.copytree(source, folder)
    break_header(folder / BODY_READS[0])
    with body_stage(tmp_path, TINY_RING, folder=folder, tree=pinned_tree) as body:
        outcome = refusal(body)
    assert outcome == (1, [("engine.process.failed", "checkpoint_header_invalid")])


@pytest.mark.assertion("LOAD-9")
def test_a_checkpoint_stage_started_with_its_folder_loads_from_it_and_reports_the_load(
    written: tuple[Path, Checkpoint], pinned_tree: Path, tmp_path: Path
):
    """A stage of a build that pins its checkpoint, started with --checkpoint-folder, reads its two files from that
    folder and writes engine.weights.loaded before engine.process.started, naming the files' count, their bytes and
    the weights digest of exactly those files, its load time in milliseconds; it then opens its links and exits with
    status 0 once they close. A root that dropped the folder would refuse the start, one that kept the sink from the
    plugin would leave the load out of the record, and a load of another stage's files would report other files."""
    source, checkpoint = written
    reads = [checkpoint.shard(name) for name in BODY_READS]
    with body_stage(tmp_path, TINY_RING, folder=source, tree=pinned_tree) as body:
        to_stage = body.head.open(body.stage.address, PATIENCE_S)
        from_stage = body.tail.accept(PATIENCE_S)
        to_stage.close(PATIENCE_S)
        from_stage.close(PATIENCE_S)
        status = body.stage.wait()
    events = body.stage.events()
    assert (status, [event["event_name"] for event in events[:2]]) == (
        0,
        ["engine.weights.loaded", "engine.process.started"],
    )
    assert {field: events[0][field] for field in ("file_count", "byte_count", "weights_digest")} == {
        "file_count": len(BODY_READS),
        "byte_count": sum(pinned.size_bytes for pinned in reads),
        "weights_digest": weights_digest(reads)[:DIGEST_HEX],
    }
    assert events[0]["load_ms"] in range(LOAD_BOUND_MS + 1)


def pinned_files(folder: Path) -> dict[str, PinnedFile]:
    """Each plain file in `folder`, pinned by its own bytes, by name."""
    return {path.name: pinned(path) for path in folder.iterdir() if path.is_file()}


@pytest.fixture
def sources(written: tuple[Path, Checkpoint]) -> Iterator[Sources]:
    """The module's checkpoint behind a stand-in store and Hub."""
    folder, checkpoint = written
    with served(folder, checkpoint) as serving_now:
        yield serving_now


@pytest.mark.assertion("STAGEFETCH-1")
@pytest.mark.parametrize(
    ("stage", "layers", "reads"), [(0, range(4), HEAD_READS), (1, range(4, 8), TAIL_READS)], ids=["head", "tail"]
)
def test_a_stage_fetch_places_exactly_the_files_its_load_reads_and_the_stage_loads_from_them(
    written: tuple[Path, Checkpoint], sources: Sources, tmp_path: Path, stage, layers, reads
):
    """Into the folder a stopped fetch left (its part file, an embedding file of the pinned size with one byte
    changed, and an operator's own `.notes.part`), a stage's fetch from the store beside its pinned manifest places the
    index and exactly the files the stage's load reads, each with its pinned bytes and every range from the store,
    removes only the stopped fetch's part, and the stage loads from that folder. A fetch that picked by the manifest's
    layer lists alone would leave out the embedding's, the head's or DSpark's file, and the load would refuse naming
    it; one that took another stage's layers would place a file the table doesn't list; one that kept a file by its
    size would keep the changed embedding; one that went to the Hub with the store well would count Hub ranges; one
    that dialled for each range, a TLS handshake and a slow start every 64 MiB, would show more connections than its
    workers and the manifest's one; and one that kept the stopped fetch's part, or took the operator's, would leave a
    reservation behind or remove a file not its own."""
    source, checkpoint = written
    folder = tmp_path / "fetched"
    folder.mkdir()
    (folder / ".model-embed.safetensors.0a1b2c3d.part").write_bytes(b"a stopped fetch's reservation")
    (folder / ".notes.part").write_bytes(b"an operator's own file")
    embedding = (source / EMBEDDING_FILE).read_bytes()
    (folder / EMBEDDING_FILE).write_bytes(bytes([embedding[0] ^ 0xFF]) + embedding[1:])
    missed, events = fetched(sources, checkpoint, "deepseek-v4-tiny-quantised", layers, tmp_path, deadline_s=20.0)
    weights = {name: checkpoint.shard(name) for name in reads} | {INDEX_NAME: checkpoint.index}
    hub_ranges = {event["file_name"]: event["hub_range_count"] for event in events}
    assert (missed, sorted(path.name for path in folder.iterdir())) == (
        [],
        sorted({*weights, ".notes.part", ".partial"}),
    )
    assert (pinned_files(folder), hub_ranges) == (
        weights | {".notes.part": pinned(folder / ".notes.part")},
        dict.fromkeys(weights, 0),
    )
    assert len(sources.server.asked) > WORKERS + 1 >= len(sources.server.peers)
    plugin = DeepSeekV4Plugin(checkpoint_folder=tmp_path / "fetched", checkpoints={MODEL_ID: checkpoint})
    plugin.load_stage(RING, stage, CpuBackend())
