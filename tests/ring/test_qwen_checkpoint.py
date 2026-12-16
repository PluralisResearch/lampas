"""The Qwen3.5 plugin's checkpoint path on the CPU, on a checkpoint laid out as Qwen3.8-27B's (QLOAD-1, QLOAD-2), and a
checkpoint stage's start through the process entry point (QLOAD-3), and a stage's fetch of its files from a stand-in
store and Hub on localhost (STAGEFETCH-7; the fetch's faults are `test_stage_fetch.py`'s).

The checkpoint holds the tiny Qwen3.5's seeded weights drawn from another seed than its configuration's, so a stage or
drafter that served the configuration's own seeded weights would compute other rows. It is laid out as Qwen3.8-27B's
is at revision 1d4bf0f2, in six shards whose layers don't follow the ring lane's cut [0, 3), [3, 6), [6, 8). The first
holds layers 0 and 1 and the vision encoder's tensors, as Qwen3.8-27B's first shard holds layers 0 to 4 and its 333.
The second holds the embedding alone. Layer 2 is split, its token mixer in the third shard beside layer 3 and its
norms and MLP in the fourth beside layer 4, so the head's last layer shares two shards with the body's first two, out
of layer order, as Qwen3.8-27B's layer 15 is split between shards 4 and 5. The fifth holds layers 5 and 6 and the
final norm, the body's last layer beside the tail's first, and the sixth holds layer 7, the output head and the MTP
layer. Every tensor is bf16, and the index gives the total size as a float, as Qwen3.8-27B's do. The oracle is
transformers' model (`pluralis.testing.reference.qwen3_5`) on the same files read by safetensors' own reader and the
index parsed by `json`, so a tensor the plugin's loader took from the wrong place computes other rows. The process
tests start the body stage as an operator does, `python -m pluralis.engine`, and read its event record. Qwen3.8-27B's
own start needs its 55.6 GB checkpoint, so the stage that starts with a folder is the tiny model's, from a copy of the
installed engine tree whose checkpoint table also pins this module's checkpoint, as BUILD-1 runs a copied tree;
Qwen3.8-27B is refused through the installed build.
"""

import hashlib
import json
import shutil
import struct
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from typing import Final

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch import Tensor

from pluralis.cli.ring_cut import QWEN_TINY, RingModel
from pluralis.contracts.manifest import EpochManifest, Stage, TcpAddress
from pluralis.engine import config
from pluralis.engine.backends.cpu import CpuBackend
from pluralis.engine.plugins.checkpoint import (
    Checkpoint,
    CheckpointError,
    CheckpointFault,
    PinnedFile,
    read_weight_map,
    weights_digest,
)
from pluralis.engine.plugins.qwen3_5.checkpoint_weights import load_stage_weights, stage_tensors
from pluralis.engine.plugins.qwen3_5.checkpoints import INDEX_NAME
from pluralis.engine.plugins.qwen3_5.checkpoints import QWEN38_27B as QWEN38_27B_CHECKPOINT
from pluralis.engine.plugins.qwen3_5.config import QWEN38_27B, QWEN38_27B_ID, TINY
from pluralis.engine.plugins.qwen3_5.plugin import Qwen35Plugin
from pluralis.engine.plugins.qwen3_5.weights import EMBEDDING, FINAL_NORM, OUTPUT_HEAD, SeededWeights, weight_specs
from pluralis.engine.ports import DrafterPort, StageModelPort, StageOutput
from pluralis.telemetry.catalog import DIGEST_HEX
from pluralis.telemetry.sink import EVENTS_FILE, open_sink
from pluralis.testing.manifests import RingStage, profile, write_manifest
from pluralis.testing.manifests import manifest as ring_manifest
from pluralis.testing.qwen_stage_cuts import CUTS, HandStage
from pluralis.testing.reference import first_difference, outside_margins
from pluralis.testing.reference.qwen3_5 import ReferenceQwen35
from pluralis.testing.reference.qwen3_5_stage import ReferenceQwen35Stage, StageRun, StageWithoutAttentionError
from pluralis.testing.stage_process import LOCALHOST, StageProcess
from pluralis.testing.weights_stand_in import fetched
from pluralis.testing.weights_stand_in import served as served_checkpoint
from pluralis.transport import Transport

MODEL_ID: Final = "qwen3.8-tiny"
CPU: Final = torch.device("cpu")
K: Final = 3
CHUNK: Final = 64
LAYERS: Final = "model.language_model.layers."
VISION: Final = "model.visual."
SHARDS: Final = tuple(f"model-{index:05d}-of-00006.safetensors" for index in range(1, 7))
# why: small stand-ins for the vision encoder's tensors under Qwen3.8-27B's names, which no stage takes
VISION_TENSORS: Final = {
    f"{VISION}patch_embed.proj.weight": torch.full((8, 3, 2, 2), 0.25, dtype=torch.bfloat16),
    f"{VISION}blocks.0.attn.qkv.weight": torch.full((24, 8), -0.5, dtype=torch.bfloat16),
    f"{VISION}blocks.0.norm1.weight": torch.ones(8, dtype=torch.bfloat16),
    f"{VISION}merger.linear_fc1.weight": torch.full((16, 8), 0.125, dtype=torch.bfloat16),
}
# why: the checkpoint's weights are drawn from another seed than the configuration's, so a stage or drafter that served
# the configuration's own seeded weights instead of the checkpoint's computes other rows
CHECKPOINT_CONFIG: Final = replace(TINY, weight_seed=TINY.weight_seed + 1)
# why: by hand from the layout above, the files each stage of the ring lane's cut reads; the tail reads the
# embedding's shard for its MTP drafter
HEAD_READS: Final = frozenset(SHARDS[:4])
BODY_READS: Final = frozenset(SHARDS[2:5])
TAIL_READS: Final = frozenset({SHARDS[1], SHARDS[4], SHARDS[5]})
STAGES: Final = ((0, 3), (3, 6), (6, TINY.num_hidden_layers))
# why: a prompt of a full chunk and two positions of a second, then six decode positions, so the decode rows read the
# recurrent state and the window the prompt left
PROMPT_CHUNKS: Final = (CHUNK, 2)
DECODED: Final = sum(PROMPT_CHUNKS) + 6
SEQUENCE: Final = tuple(
    torch.randint(0, TINY.vocab_size, (DECODED,), generator=torch.Generator().manual_seed(9)).tolist()
)
# why: the MTP drafter's block anchored at the last decoded position, after the tail committed every tap before it
ANCHOR: Final = DECODED - 1


def shard_of(name: str) -> str:
    """The shard the layout above puts a tensor in."""
    if name.startswith(VISION):
        return SHARDS[0]
    if name == EMBEDDING:
        return SHARDS[1]
    if name == FINAL_NORM:
        return SHARDS[4]
    if not name.startswith(LAYERS):
        return SHARDS[5]
    layer = int(name.removeprefix(LAYERS).split(".")[0])
    if layer == 2:
        return SHARDS[2] if ".linear_attn." in name else SHARDS[3]
    return SHARDS[{0: 0, 1: 0, 3: 2, 4: 3, 5: 4, 6: 4, 7: 5}[layer]]


def pinned(path: Path) -> PinnedFile:
    data = path.read_bytes()
    return PinnedFile(name=path.name, size_bytes=len(data), sha256=hashlib.sha256(data).hexdigest())


def write_checkpoint(
    folder: Path,
    *,
    stored: Mapping[str, Tensor] | None = None,
    unindexed: frozenset[str] = frozenset(),
    indexed_only: Mapping[str, str] | None = None,
) -> Checkpoint:
    """The tiny Qwen3.5's weights from CHECKPOINT_CONFIG's seed and the vision encoder's stand-ins, written into
    `folder` in the layout above by safetensors' own writer, each tensor of `stored` written as given in its place,
    with an index that places every tensor but `unindexed` and also each name of `indexed_only` in its file, the total
    size a float; every file pinned by its own bytes."""
    weights = SeededWeights(CHECKPOINT_CONFIG)
    tensors = {name: weights.tensor(name) for name in weight_specs(TINY)} | VISION_TENSORS | dict(stored or {})
    files: dict[str, dict[str, Tensor]] = {shard: {} for shard in SHARDS}
    for name, tensor in tensors.items():
        files[shard_of(name)][name] = tensor.contiguous()
    for shard, held in files.items():
        save_file(held, folder / shard)
    weight_map = {name: shard_of(name) for name in tensors if name not in unindexed} | dict(indexed_only or {})
    total = float(sum(tensor.numel() * tensor.element_size() for tensor in tensors.values()))
    (folder / INDEX_NAME).write_text(json.dumps({"metadata": {"total_size": total}, "weight_map": weight_map}) + "\n")
    return Checkpoint(
        repo=f"test/{MODEL_ID}",
        revision="0" * 40,
        index=pinned(folder / INDEX_NAME),
        shards=tuple(pinned(folder / shard) for shard in SHARDS),
    )


@pytest.fixture(scope="module")
def written(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Checkpoint]:
    """One checkpoint for the module's tests; a test that changes or removes files copies the folder first."""
    folder = tmp_path_factory.mktemp("checkpoint")
    return folder, write_checkpoint(folder)


def holding(source: Path, kept: frozenset[str], folder: Path) -> Path:
    """`folder`, a copy of the checkpoint in `source` with only the files `kept` and the index."""
    shutil.copytree(
        source, folder, ignore=lambda _, names: [name for name in names if name not in {*kept, INDEX_NAME}]
    )
    return folder


class FileWeights:
    """The text model's and the MTP layer's tensors of a checkpoint folder as safetensors' own reader gives them, from
    the file the index, parsed by `json`, names for each, the vision encoder's left out; the oracle's way into the
    checkpoint, apart from the plugin's loader."""

    def __init__(self, folder: Path) -> None:
        weight_map: dict[str, str] = json.loads((folder / INDEX_NAME).read_text())["weight_map"]
        self._tensors: dict[str, Tensor] = {}
        for shard in sorted(set(weight_map.values())):
            with safe_open(folder / shard, framework="pt") as reader:
                for name in reader.keys():  # noqa: SIM118  # why: safe_open's reader is no mapping, keys() lists it
                    if not name.startswith(VISION):
                        self._tensors[name] = reader.get_tensor(name)

    def names(self) -> tuple[str, ...]:
        return tuple(self._tensors)

    def tensor(self, name: str) -> Tensor:
        return self._tensors[name]


def ring(*ranges: tuple[int, int], model_id: str = MODEL_ID, layers: int = TINY.num_hidden_layers) -> EpochManifest:
    """A ring of one stage per layer range, the coordinator on the tail, prompt chunks of 64 positions; no address is
    ever dialled."""
    stages = tuple(
        Stage(node_id=f"node-{index}", layer_start=start, layer_end=end, address=TcpAddress(host="127.0.0.1", port=1))
        for index, (start, end) in enumerate(ranges)
    )
    return EpochManifest(
        version=1,
        ring_id="ring-1",
        ring_epoch=1,
        model_id=model_id,
        model_layer_count=layers,
        stages=stages,
        coordinator_stage=len(stages) - 1,
        profile=profile(prefill_chunk_positions=CHUNK),
    )


RING: Final = ring(*STAGES)


def file_tensor(folder: Path, name: str) -> Tensor:
    """The tensor `name` as safetensors' own reader gives it from the file the index names for it."""
    shard = json.loads((folder / INDEX_NAME).read_text())["weight_map"][name]
    with safe_open(folder / shard, framework="pt") as reader:
        return reader.get_tensor(name)


@pytest.mark.assertion("QLOAD-1")
@pytest.mark.parametrize(
    ("layers", "drafter", "reads", "count", "outside"),
    [
        pytest.param(range(0, 3), False, HEAD_READS, 43, frozenset({EMBEDDING}), id="the-head"),
        pytest.param(range(3, 6), False, BODY_READS, 39, frozenset[str](), id="the-body"),
        pytest.param(
            range(6, 8), True, TAIL_READS, 43, frozenset({EMBEDDING, FINAL_NORM, OUTPUT_HEAD}), id="the-tail"
        ),
    ],
)
def test_each_stage_loads_exactly_its_tensors_from_only_the_shards_its_index_names(
    written: tuple[Path, Checkpoint],
    tmp_path: Path,
    layers: range,
    drafter: bool,
    reads: frozenset[str],
    count: int,
    outside: frozenset[str],
):
    """Each stage loads from a folder that holds the index and only the shards it names for that stage: exactly its
    own layers' tensors, the head's embedding, and on the tail the final norm, the output head, the MTP layer's 15
    tensors and the embedding again, each bit for bit as safetensors reads it, its report naming those files. By hand
    from the tiny configuration a Gated DeltaNet layer has 14 tensors and an attention layer 11, so the head holds 3 x
    14 + 1, the body 11 + 2 x 14 and the tail 14 + 11 + 2 + 15 + 1. A stage that took a neighbour's layer from a shard
    it shares, the vision encoder's tensors, or the configuration's seeded weights, or that needed a shard of no tensor
    of its own, fails."""
    source, checkpoint = written
    folder = holding(source, reads, tmp_path / "stage")
    loaded = load_stage_weights(TINY, checkpoint, folder, layers, drafter=drafter, device=CPU)
    names = frozenset(loaded.names())
    held_layers = {int(name.removeprefix(LAYERS).split(".")[0]) for name in names if name.startswith(LAYERS)}
    rest = {name for name in names if not name.startswith(LAYERS) and not name.startswith("mtp.")}
    files = [checkpoint.shard(name) for name in sorted(reads)]
    assert (len(names), held_layers, rest) == (count, set(layers), outside)
    assert [name for name in sorted(names) if first_difference(loaded.tensor(name), file_tensor(source, name))] == []
    assert (loaded.report.file_count, loaded.report.byte_count, loaded.report.weights_digest) == (
        len(files),
        sum(file.size_bytes for file in files),
        weights_digest(files),
    )


@pytest.mark.assertion("QLOAD-1")
@pytest.mark.parametrize(
    ("write", "layers", "fault", "named"),
    [
        pytest.param(
            partial(write_checkpoint, indexed_only={f"{LAYERS}8.input_layernorm.weight": SHARDS[5]}),
            range(0, 3),
            CheckpointFault.TENSOR_UNEXPECTED,
            f"names tensors the model does not have: {LAYERS}8.input_layernorm.weight",
            id="an-index-name-the-model-lacks",
        ),
        pytest.param(
            partial(write_checkpoint, unindexed=frozenset({f"{LAYERS}1.linear_attn.A_log"})),
            range(0, 3),
            CheckpointFault.TENSOR_MISSING,
            f"places no file for {LAYERS}1.linear_attn.A_log",
            id="a-stage-tensor-the-index-places-nowhere",
        ),
        pytest.param(
            partial(
                write_checkpoint,
                stored={f"{LAYERS}2.mlp.extra.weight": torch.zeros(4, dtype=torch.bfloat16)},
                unindexed=frozenset({f"{LAYERS}2.mlp.extra.weight"}),
            ),
            range(0, 3),
            CheckpointFault.TENSOR_UNEXPECTED,
            f"neither takes nor skips {LAYERS}2.mlp.extra.weight in {SHARDS[3]}",
            id="a-tensor-in-a-shard-the-index-does-not-name",
        ),
        pytest.param(
            partial(
                write_checkpoint, stored={f"{LAYERS}0.input_layernorm.weight": torch.ones(256, dtype=torch.float16)}
            ),
            range(0, 3),
            CheckpointFault.TENSOR_FORMAT,
            f"{LAYERS}0.input_layernorm.weight is stored as torch.float16",
            id="a-norm-in-fp16",
        ),
        pytest.param(
            partial(
                write_checkpoint,
                stored={f"{LAYERS}4.mlp.down_proj.weight": torch.zeros(256, 511, dtype=torch.bfloat16)},
            ),
            range(3, 6),
            CheckpointFault.TENSOR_FORMAT,
            f"{LAYERS}4.mlp.down_proj.weight is stored as torch.bfloat16 of shape \\[256, 511\\]",
            id="a-projection-one-column-short",
        ),
    ],
)
def test_a_checkpoint_other_than_the_stages_tensors_is_refused_by_name(
    tmp_path: Path, write: Callable[[Path], Checkpoint], layers: range, fault: CheckpointFault, named: str
):
    """An index that names a tensor the model doesn't have, or places one of the stage's tensors in no file, a shard
    that holds a tensor the index doesn't name, and a tensor stored in another dtype or shape than the layer code takes
    are each refused naming the tensor. Without the checks a stage would serve without a weight, take bytes no index
    vouched for into its layers, or compute with a tensor of the wrong size; a skip set taken from the shards rather
    than the index would let any tensor through unnamed."""
    checkpoint = write(tmp_path)
    with pytest.raises(CheckpointError, match=f"^{fault.value}: .*{named}"):
        load_stage_weights(TINY, checkpoint, tmp_path, layers, drafter=False, device=CPU)


@pytest.mark.assertion("QLOAD-1")
def test_a_tensor_stored_in_fp32_loads_as_its_bf16_cast(tmp_path: Path):
    """A head whose checkpoint stores layer 0's `A_log` and gated norm weight in fp32, as Qwen3.5-4B's does, loads them
    as bf16 equal to the seeded bf16 values they were widened from. A load that refused fp32 could not start that
    model, and one that kept fp32 would compute the gated norm in another dtype than transformers' load gives."""
    names = (f"{LAYERS}0.linear_attn.A_log", f"{LAYERS}0.linear_attn.norm.weight")
    seeded = SeededWeights(CHECKPOINT_CONFIG)
    checkpoint = write_checkpoint(tmp_path, stored={name: seeded.tensor(name).float() for name in names})

    loaded = load_stage_weights(TINY, checkpoint, tmp_path, range(0, 3), drafter=False, device=CPU)

    assert [(loaded.tensor(name).dtype, torch.equal(loaded.tensor(name), seeded.tensor(name))) for name in names] == [
        (torch.bfloat16, True)
    ] * 2


def flip_tensor_byte(path: Path, name: str) -> None:
    """Flip the lowest bit of the first byte of the tensor `name`, found through the file's own header as the format
    lays it out: an 8-byte little-endian length, the header, then the data region the offsets count from."""
    data = bytearray(path.read_bytes())
    (length,) = struct.unpack("<Q", data[:8])
    begin, _ = json.loads(data[8 : 8 + length])[name]["data_offsets"]
    data[8 + length + begin] ^= 0x01
    path.write_bytes(bytes(data))


@pytest.mark.assertion("QLOAD-1")
@pytest.mark.parametrize(
    ("shard", "name"),
    [
        pytest.param(SHARDS[0], f"{VISION}blocks.0.attn.qkv.weight", id="in-the-vision-encoder"),
        pytest.param(SHARDS[2], f"{LAYERS}3.self_attn.q_proj.weight", id="in-the-bodys-layer-beside-the-heads"),
    ],
)
def test_a_byte_changed_in_a_tensor_the_head_reads_past_refuses_its_shard_by_the_digest(
    written: tuple[Path, Checkpoint], tmp_path: Path, shard: str, name: str
):
    """The head reads past the vision encoder's tensors in the first shard and layer 3's in the third, and still
    hashes them, so one bit flipped in either after the shard was pinned refuses that shard by its digest though no
    tensor the head takes changed. A load that sought past the tensors it skips would serve a shard whose bytes no
    digest covered."""
    source, checkpoint = written
    folder = holding(source, HEAD_READS, tmp_path / "stage")
    flip_tensor_byte(folder / shard, name)
    with pytest.raises(CheckpointError, match=f"^{CheckpointFault.DIGEST_MISMATCH.value}: {shard} "):
        load_stage_weights(TINY, checkpoint, folder, range(0, 3), drafter=False, device=CPU)


@dataclass(frozen=True)
class Served:
    """A sequence through three stages each loaded from its own folder: the tail's logits [n, vocab] in fp32 and its
    taps [n, hidden] in bf16."""

    logits: Tensor
    taps: Tensor


def served(stages: list[StageModelPort]) -> Served:
    """SEQUENCE through the chained stages, the prompt in its chunks through `prefill` and each later position alone
    through `run`."""
    states = [stage.new_state(K) for stage in stages]
    logits: list[Tensor] = []
    taps: list[Tensor] = []
    start = 0
    calls = [*((count, True) for count in PROMPT_CHUNKS), *((1, False) for _ in range(DECODED - sum(PROMPT_CHUNKS)))]
    for count, prefill in calls:
        output = StageOutput(hidden=None, logits=None, taps=None)
        for stage, state in zip(stages, states, strict=True):
            output = (stage.prefill if prefill else stage.run)(
                state, start, SEQUENCE[start : start + count], output.hidden
            )
        assert output.logits is not None
        assert output.taps is not None
        logits.append(output.logits)
        taps.append(output.taps)
        start += count
    return Served(logits=torch.cat(logits), taps=torch.cat(taps))


def drafted_logits(drafter: DrafterPort, taps: Tensor) -> Tensor:
    """The logits each slot of the block anchored at ANCHOR hands `propose`, [K, vocab] in fp32, after every tap before
    the anchor is committed with its token; each draft is its slot's argmax, as the reference drafts."""
    state = drafter.new_state()
    drafter.commit(state, 0, taps[:ANCHOR], SEQUENCE[:ANCHOR])
    seen: list[Tensor] = []

    def propose(slot: int, logits: Tensor) -> Tensor:
        del slot
        seen.append(logits.clone())
        return logits.argmax()

    drafter.draft(state, ANCHOR, SEQUENCE[ANCHOR], K, propose)
    return torch.stack(seen)


@pytest.fixture(scope="module")
def reference(written: tuple[Path, Checkpoint]) -> ReferenceQwen35:
    """transformers' model on the module's checkpoint as safetensors reads it; each schedule runs once."""
    source, _ = written
    return ReferenceQwen35(TINY, FileWeights(source))


@pytest.fixture(scope="module")
def oracle(written: tuple[Path, Checkpoint]) -> ReferenceQwen35:
    """transformers' model on the same files in float64, the oracle of its declared algorithm; each schedule runs
    once."""
    source, _ = written
    return ReferenceQwen35(TINY, FileWeights(source), dtype=torch.float64)


@pytest.mark.assertion("QLOAD-2")
def test_three_stages_loaded_from_the_checkpoint_compute_transformers_rows_on_its_files(
    written: tuple[Path, Checkpoint], reference: ReferenceQwen35, oracle: ReferenceQwen35, tmp_path: Path
):
    """The head, the body and the tail, each loaded from a folder of only its own shards, give every position of a
    prompt in chunks of 64 and 2 and of six decode positions logits and taps within the error margins of transformers'
    model on the same files. A stage that loaded its shards but served the configuration's seeded weights moves rows
    past MARGIN-1, 1.66 against 4.5e-3, and a tap taken before the final norm moves the taps past it. A tensor taken
    from a neighbour's layer in a shared shard, or a split layer joined from the wrong halves, is the load test's to
    refuse, by the tensor's bytes."""
    source, checkpoint = written
    backend = CpuBackend()
    pins = {MODEL_ID: checkpoint}
    stages = [
        Qwen35Plugin(holding(source, reads, tmp_path / f"stage-{index}"), pins).load_stage(RING, index, backend)
        for index, reads in enumerate((HEAD_READS, BODY_READS, TAIL_READS))
    ]
    rows = served(stages)
    expected = reference.run(SEQUENCE, prompt_chunks=PROMPT_CHUNKS)
    truth = oracle.run(SEQUENCE, prompt_chunks=PROMPT_CHUNKS)
    assert (
        outside_margins(rows.logits, expected.logits, truth.logits),
        outside_margins(rows.taps, expected.taps, truth.taps),
    ) == (None, None)


@pytest.mark.assertion("QLOAD-2")
def test_the_tails_drafter_takes_its_stages_load_and_drafts_the_reference_mtps_logits(
    written: tuple[Path, Checkpoint], reference: ReferenceQwen35, oracle: ReferenceQwen35, tmp_path: Path
):
    """The tail's MTP drafter is built from the tensors its stage's load read, the embedding and the output head among
    them, so it loads with the tail's folder gone, the record holds the one load, and the block it drafts from the
    tail's taps has logits within the error margins of the reference MTP's from the same taps on the same files. A
    drafter that read its weights again would hold a second 2.54 GB output head on Qwen3.8-27B, a report per weight
    request would count the load twice, and a drafter built on the configuration's seeded weights moves its logits past
    MARGIN-1, 1.82 against 4.3e-3."""
    source, checkpoint = written
    backend = CpuBackend()
    pins = {MODEL_ID: checkpoint}
    folder = holding(source, TAIL_READS, tmp_path / "tail")
    record = tmp_path / "record" / EVENTS_FILE
    plugin = Qwen35Plugin(folder, pins, sink=open_sink(record))
    tail = plugin.load_stage(RING, 2, backend)
    shutil.rmtree(folder)
    drafter = plugin.load_drafter(RING, backend)
    others = [Qwen35Plugin(source, pins).load_stage(RING, index, backend) for index in (0, 1)]
    taps = served([*others, tail]).taps
    expected = reference.drafts_from(SEQUENCE, taps, anchors=(ANCHOR,), draft_length=K)
    truth = oracle.drafts_from(SEQUENCE, taps, anchors=(ANCHOR,), draft_length=K)
    assert [json.loads(line)["event_name"] for line in record.read_text().splitlines()] == ["engine.weights.loaded"]
    assert outside_margins(drafted_logits(drafter, taps), expected[ANCHOR], truth[ANCHOR]) is None


class StageWeights:
    """A checkpoint's tensors narrowed to `names`, the ones a stage's oracle holds."""

    def __init__(self, weights: FileWeights, names: frozenset[str]) -> None:
        self._weights = weights
        self._names = names

    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._names))

    def tensor(self, name: str) -> Tensor:
        return self._weights.tensor(name)


def oracle_names(weights: FileWeights, layers: range) -> frozenset[str]:
    """By hand from the model's layout, the tensors a stage oracle of `layers` holds: its layers', the embedding on
    the head and on the tail, and on the tail the final norm, the output head and the MTP layer's."""
    tail = layers.stop == TINY.num_hidden_layers
    held = set[str]()
    for name in weights.names():
        if name.startswith(LAYERS):
            if int(name.removeprefix(LAYERS).split(".")[0]) in layers:
                held.add(name)
        elif (name == EMBEDDING and layers.start == 0) or tail:
            held.add(name)
    return frozenset(held)


@pytest.mark.assertion("QORACLE-1")
def test_the_stage_oracles_chained_give_rows_within_the_error_margins_of_the_whole_reference(
    written: tuple[Path, Checkpoint], reference: ReferenceQwen35, oracle: ReferenceQwen35
):
    """transformers' model cut at [0, 4) and [4, 8), each holding only its stage's tensors, the tail fed the rows the
    head's oracle gave, gives the whole model's rows after layer 3, and on the tail its logits, taps and the block the
    MTP drafts at the last position, within the error margins of the whole model's bf16 and float64 runs. The cut puts
    an attention layer in each stage, as each stage of Qwen3.8-27B's cut holds some. A stage oracle that kept the final
    norm before the tail moves all 72 rows past MARGIN-1, 2.53 against 1.27e-2, and would grade a real stage against
    other rows. Unverified: an oracle that numbered its layers from 0 against the checkpoint's names, counted a later
    stage's positions from 0, or took its rows from the normed last hidden state."""
    source, _ = written
    weights = FileWeights(source)
    whole = reference.run(SEQUENCE, prompt_chunks=PROMPT_CHUNKS, cuts=(4,))
    truth = oracle.run(SEQUENCE, prompt_chunks=PROMPT_CHUNKS, cuts=(4,))
    hidden: Tensor | None = None
    runs: list[StageRun] = []
    for start, stop in ((0, 4), (4, TINY.num_hidden_layers)):
        layers = range(start, stop)
        stage = ReferenceQwen35Stage(TINY, StageWeights(weights, oracle_names(weights, layers)), layers)
        runs.append(stage.run(SEQUENCE, hidden=hidden, prompt_chunks=PROMPT_CHUNKS, anchors=(ANCHOR,), draft_length=K))
        hidden = runs[-1].rows
    head, tail = runs
    assert tail.logits is not None
    assert tail.taps is not None
    drafts = reference.drafts_from(SEQUENCE, tail.taps, anchors=(ANCHOR,), draft_length=K)
    true_drafts = oracle.drafts_from(SEQUENCE, tail.taps, anchors=(ANCHOR,), draft_length=K)
    assert [
        outside_margins(head.rows, whole.rows_at[4], truth.rows_at[4]),
        outside_margins(tail.logits, whole.logits, truth.logits),
        outside_margins(tail.taps, whole.taps, truth.taps),
        outside_margins(tail.drafts[ANCHOR], drafts[ANCHOR], true_drafts[ANCHOR]),
    ] == [None] * 4


@pytest.mark.assertion("QORACLE-1")
def test_a_captured_delta_rule_call_keeps_the_state_it_started_from(written: tuple[Path, Checkpoint]):
    """The operands a stage oracle keeps of a delta rule's call are its own copy, so the state the call started from
    stays that state while transformers writes the layer's later states into its cache in place, on the CPU as on a
    GPU: the head's second prompt chunk starts from one state whether the run then decodes six positions or stops at
    the prompt. A kept state that was the cache tensor itself became the last state its layer wrote, so the kernel gate
    replayed the call from another state than it started from."""
    source, _ = written
    weights = FileWeights(source)
    oracle = ReferenceQwen35Stage(TINY, StageWeights(weights, oracle_names(weights, range(4))), range(4))
    prompt = sum(PROMPT_CHUNKS)
    runs = [
        oracle.run(tokens, hidden=None, prompt_chunks=PROMPT_CHUNKS, capture=True)
        for tokens in (SEQUENCE, SEQUENCE[:prompt])
    ]
    decoded, stopped = (run.rule_calls[f"chunk-{PROMPT_CHUNKS[1]}-after-a-state"].initial for run in runs)
    assert decoded is not None
    assert stopped is not None
    assert torch.equal(decoded, stopped)


@pytest.mark.assertion("QORACLE-1")
def test_a_stage_oracle_of_gated_deltanet_layers_alone_is_refused_by_name(written: tuple[Path, Checkpoint]):
    """A stage oracle of layers 0 to 2, which are all Gated DeltaNet layers, is refused naming its layers before
    anything is built, since transformers' model counts a call's positions from an attention layer's cache; an oracle
    that ran it would fail inside transformers on the first call, naming no layer."""
    source, _ = written
    weights = FileWeights(source)
    with pytest.raises(StageWithoutAttentionError, match=r"^the stage of layers 0 to 2 holds no attention layer$"):
        ReferenceQwen35Stage(TINY, StageWeights(weights, oracle_names(weights, range(3))), range(3))


VENDOR: Final = Path(__file__).resolve().parents[2] / "tools" / "testing" / "vendor" / "qwen3_5"
# why: each stage of the four cuts `CUTS` names for Qwen3.8-27B once, by its layers
REAL_STAGES: Final = sorted(
    {stage for cut in CUTS.values() for stage in cut}, key=lambda stage: (stage.layers.start, stage.layers.stop)
)


@pytest.mark.assertion("QLOAD-1")
@pytest.mark.parametrize(
    "stage", REAL_STAGES, ids=[f"{stage.layers.start}-to-{stage.layers.stop - 1}" for stage in REAL_STAGES]
)
def test_qwen3_8_27b_own_index_sends_each_stage_to_the_shards_its_headers_give(stage: HandStage):
    """Qwen3.8-27B's own index at 1d4bf0f2, vendored and read through the plugin's pinned table, its float total size
    and all, names only tensors of the model and of the vision encoder, and places the tensors of each stage of the
    four cuts, 241 to 332 by hand, in exactly the shards worked out by hand from the checkpoint's headers
    (`pluralis.testing.qwen_stage_cuts`). A pin of the index that is not its bytes, a stage that took a neighbour's
    layer or missed its own, and a tail that left out the embedding its MTP layer reads, each send the stage to other
    shards or refuse it."""
    weight_map = read_weight_map(VENDOR, QWEN38_27B_CHECKPOINT)
    names = stage_tensors(QWEN38_27B, stage.layers, drafter=stage.tail)
    specs = weight_specs(QWEN38_27B)
    foreign = {name for name in weight_map if name not in specs and not name.startswith(VISION)}
    assert (foreign, len(names), {weight_map[name] for name in names}) == (set(), stage.tensors, stage.files)


@pytest.mark.assertion("QLOAD-1")
def test_qwen3_8_27b_is_refused_without_a_folder_before_any_tensor_is_built():
    """Qwen3.8-27B, whose weights come from its checkpoint by the plugin's own table, is refused by name when the
    plugin was given no folder, rather than serving seeded weights under the checkpoint's model id."""
    manifest = ring((0, 21), (21, 45), (45, 64), model_id=QWEN38_27B_ID, layers=QWEN38_27B.num_hidden_layers)
    with pytest.raises(CheckpointError, match=f"^{CheckpointFault.FOLDER_NOT_GIVEN.value}: "):
        Qwen35Plugin().load_stage(manifest, 0, CpuBackend())


# why: Qwen3.8-27B cut as the phase-4 plan's three bf16 stages, the cut the research notes' memory model takes
QWEN38: Final = RingModel(
    model_id=QWEN38_27B_ID,
    layers=QWEN38_27B.num_hidden_layers,
    partition=(("head", 0, 21), ("body", 21, 45), ("tail", 45, 64)),
)
# units: seconds a link of the test waits for the stage's side of it
PATIENCE_S: Final = 10.0
# units: milliseconds. why: the body's load of three small shards takes a few, and its time in nanoseconds would be far
# past this
LOAD_BOUND_MS: Final = 10_000


def pinned_engine_tree(root: Path, checkpoint: Checkpoint) -> Path:
    """A copy of the installed `pluralis.engine` tree under `root` whose checkpoint table also pins `checkpoint` for
    the tiny Qwen3.5, so a stage process that imports it reads that model's weights from a folder; the folder that goes
    first on the process's PYTHONPATH. The copy names its own engine build."""
    package = root / "pluralis" / "engine"
    shutil.copytree(Path(config.__file__).parent, package, ignore=shutil.ignore_patterns("__pycache__"))
    table = package / "plugins" / "qwen3_5" / "checkpoints.py"
    pin = f"\nCHECKPOINTS = MappingProxyType({{**CHECKPOINTS, {MODEL_ID!r}: {checkpoint!r}}})\n"
    table.write_text(table.read_text(encoding="utf-8") + pin, encoding="utf-8")
    return root


@pytest.fixture(scope="module")
def pinned_tree(written: tuple[Path, Checkpoint], tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The installed engine tree with the module's checkpoint pinned for the tiny Qwen3.5."""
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
    tree's build and prompt chunks of 64 positions; the process is closed when the block ends."""
    (head_id, head_start, head_end), (body_id, body_start, body_end), (tail_id, tail_start, tail_end) = model.partition
    head, tail = Transport("tcp", LOCALHOST), Transport("tcp", LOCALHOST)
    build = config.ENGINE_BUILD.value if tree is None else config.engine_build(tree / "pluralis" / "engine")
    with StageProcess.start(body_id, "tcp", tmp_path / body_id, import_path=tree, checkpoint_folder=folder) as stage:
        stages = [
            RingStage(node_id=head_id, address=head.address, layer_start=head_start, layer_end=head_end),
            RingStage(node_id=body_id, address=stage.address, layer_start=body_start, layer_end=body_end),
            RingStage(node_id=tail_id, address=tail.address, layer_start=tail_start, layer_end=tail_end),
        ]
        execution = profile(engine_build=build, prefill_chunk_positions=CHUNK)
        stage.deliver(write_manifest(ring_manifest(stages, model=model, execution=execution), tmp_path / "ring.json"))
        yield Body(stage=stage, head=head, tail=tail)


def no_folder(tmp_path: Path) -> None:
    """No checkpoint folder at all."""
    del tmp_path


def empty_folder(tmp_path: Path) -> Path:
    """A checkpoint folder that holds none of the checkpoint's files."""
    folder = tmp_path / "empty"
    folder.mkdir()
    return folder


@pytest.mark.assertion("QLOAD-3")
@pytest.mark.parametrize(
    ("folder", "reason"),
    [
        pytest.param(no_folder, "checkpoint_folder_not_given", id="without-a-folder"),
        pytest.param(empty_folder, "checkpoint_file_missing", id="with-a-folder-without-its-files"),
    ],
)
def test_a_qwen3_8_27b_stage_started_without_its_checkpoint_refuses_by_name(
    tmp_path: Path, folder: Callable[[Path], Path | None], reason: str
):
    """A Qwen3.8-27B stage started with no checkpoint folder, or with one that holds none of the checkpoint's files,
    writes exactly one event, engine.process.failed naming the fault, and exits with status 1; the second fault shows
    that the composition root handed the folder to the Qwen3.5 plugin. A root that kept the folder from that plugin
    would refuse both as the first."""
    with body_stage(tmp_path, QWEN38, folder=folder(tmp_path)) as body:
        status = body.stage.wait()
        events = [(event["event_name"], event.get("reason")) for event in body.stage.events()]
    assert (status, events) == (1, [("engine.process.failed", reason)])


@pytest.mark.assertion("QLOAD-3")
def test_a_qwen_checkpoint_stage_started_with_its_folder_loads_from_it_and_reports_the_load(
    written: tuple[Path, Checkpoint], pinned_tree: Path, tmp_path: Path
):
    """A body stage of a build that pins its checkpoint, started with --checkpoint-folder, reads the three shards its
    layers 3 to 5 sit in from that folder and writes engine.weights.loaded before engine.process.started, naming the
    files' count, their bytes and the weights digest of exactly those files and its load time in milliseconds; it then
    opens its links and exits with status 0 once they close. A root that kept the sink from the Qwen3.5 plugin would
    leave the load out of the record, and a load of another stage's shards would report other files."""
    source, checkpoint = written
    reads = [checkpoint.shard(name) for name in sorted(BODY_READS)]
    with body_stage(tmp_path, QWEN_TINY, folder=source, tree=pinned_tree) as body:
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
        "file_count": len(reads),
        "byte_count": sum(pinned.size_bytes for pinned in reads),
        "weights_digest": weights_digest(reads)[:DIGEST_HEX],
    }
    assert events[0]["load_ms"] in range(LOAD_BOUND_MS + 1)


@pytest.mark.assertion("STAGEFETCH-7")
@pytest.mark.parametrize(
    ("layers", "drafter", "reads"),
    [
        pytest.param(range(0, 3), False, HEAD_READS, id="the-head"),
        pytest.param(range(3, 6), False, BODY_READS, id="the-body"),
        pytest.param(range(6, 8), True, TAIL_READS, id="the-tail"),
    ],
)
def test_a_qwen_stage_fetches_exactly_the_shards_its_load_reads(
    written: tuple[Path, Checkpoint], tmp_path: Path, layers: range, drafter: bool, reads: frozenset[str]
):
    """Each stage's fetch from a stand-in store beside the checkpoint's pinned manifest places in its folder the index
    and exactly the shards the layout above gives that stage by hand, each with its pinned bytes, and the stage, the
    tail with its MTP drafter, then loads from that folder. A fetch that took a stage's layers alone would leave out
    the head's embedding shard, or the tail's copy of it for the drafter, and the load would refuse naming the file;
    one that took a neighbour's layers or every shard would place a file the table doesn't list."""
    source, checkpoint = written
    with served_checkpoint(source, checkpoint) as sources:
        missed, _ = fetched(sources, checkpoint, "qwen3.8-tiny", layers, tmp_path, deadline_s=20.0)
    folder = tmp_path / "fetched"
    placed = {path.name: pinned(path) for path in folder.iterdir() if path.is_file()}
    assert (missed, placed) == ([], {name: checkpoint.shard(name) for name in reads} | {INDEX_NAME: checkpoint.index})
    load_stage_weights(TINY, checkpoint, folder, layers, drafter=drafter, device=CPU)
