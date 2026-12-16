"""The repackage (VARIANT-1, VARIANT-2) on a small checkpoint sharded by expert, as MiMo-V2.6-Pro-RL's is.

The fixture: an index and two shards, the first holding the embedding, layer 0, layer 1's attention and experts 0 and
1, the output head, the final norm, a vision tensor and a tensor no group takes once the test adds it, the second
holding layer 1's experts 2 and 3; a drafter's file whose own tensors are named `layers.0.` like the model's; and the
drafter's mask embedding as a pickle. A third shard, MTP's, sits in the index but is never read. Every expected file
and layer is written by hand; every expected tensor is the fixture's own bytes, read back with safetensors.
"""

import hashlib
import json
import re
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from pluralis.engine.plugins.mimo_v2.config import MIMO_V26_PRO_RL_ID
from pluralis.engine.plugins.registry import CHECKPOINTS
from pluralis.testing.repackage import (
    INDEX_NAME,
    Group,
    PickledVector,
    RepackageError,
    UpstreamFile,
    Variant,
    check,
    model_layers,
    repackage,
)
from pluralis.testing.variants import MIMO_PER_LAYER, variant_of

GROUPS = (
    Group(pattern=re.compile(r"model\.embed_tokens\.weight$"), stem="embedding"),
    Group(pattern=re.compile(r"model\.layers\.(?P<layer>\d+)\."), stem="layer-{layer:03d}", model_layer=True),
    Group(pattern=re.compile(r"(?:model\.norm|lm_head)\.weight$"), stem="head"),
    Group(pattern=re.compile(r"drafter\.layers\.(?P<layer>\d+)\."), stem="drafter-layer-{layer}"),
    Group(pattern=re.compile(r"drafter\.(?:fc|norm\.weight|mask)"), stem="drafter-rest"),
)
MASK_ID = 7
# why: each tensor costs its bytes and 512 for its header entry, so layer 1's six tensors of experts 0 and 1 fill 3,464
# bytes of its first file, and experts 2 and 3 with the attention's scale 3,992 of its second
PART_BYTES = 4000


def _shard(path: Path, tensors: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    path.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(path), metadata={"format": "pt"})
    return tensors


def _experts(layer: int, experts: range) -> dict[str, torch.Tensor]:
    return {
        f"model.layers.{layer}.mlp.experts.{expert}.{kind}.weight": torch.full(
            (8, 8), expert * 3 + offset, dtype=torch.uint8
        )
        for expert in experts
        for offset, kind in enumerate(("gate_proj", "up_proj", "down_proj"))
    }


@pytest.fixture
def upstream(tmp_path: Path) -> tuple[Path, Variant, dict[str, torch.Tensor]]:
    """The fixture checkpoint in a folder, its variant pinned to its files' bytes, and every tensor the variant
    holds, by its variant name."""
    folder = tmp_path / "upstream"
    generator = torch.Generator().manual_seed(0)
    first = _shard(
        folder / "ep0.safetensors",
        {
            "model.embed_tokens.weight": torch.randn(16, 4, generator=generator).bfloat16(),
            "model.layers.0.mlp.gate_proj.weight": torch.randn(4, 4, generator=generator).to(torch.float8_e4m3fn),
            "model.layers.1.self_attn.qkv_proj.weight_scale_inv": torch.rand(2, 2, generator=generator),
            **_experts(1, range(2)),
            "model.norm.weight": torch.ones(4, dtype=torch.bfloat16),
            "lm_head.weight": torch.randn(16, 4, generator=generator).bfloat16(),
            "visual.patch.weight": torch.zeros(2, dtype=torch.bfloat16),
        },
    )
    second = _shard(folder / "ep1.safetensors", _experts(1, range(2, 4)))
    _shard(folder / "mtp.safetensors", {"model.mtp.layers.0.weight": torch.zeros(2, dtype=torch.bfloat16)})
    drafter = _shard(
        folder / "drafter" / "draft.safetensors",
        {
            "layers.0.self_attn.q_proj.weight": torch.randn(4, 4, generator=generator).bfloat16(),
            "fc.weight": torch.randn(4, 8, generator=generator).bfloat16(),
            "norm.weight": torch.ones(4, dtype=torch.bfloat16),
        },
    )
    mask = torch.randn(4, generator=generator).bfloat16()
    torch.save({"mask_token_id": MASK_ID, "embedding": mask}, folder / "drafter" / "mask.pt")
    weight_map = dict.fromkeys(first, "ep0.safetensors") | dict.fromkeys(second, "ep1.safetensors")
    weight_map["model.mtp.layers.0.weight"] = "mtp.safetensors"
    (folder / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": weight_map}))
    vector = PickledVector(
        tensor="drafter.mask",
        vector_key="embedding",
        id_key="mask_token_id",
        id_value=MASK_ID,
        length=4,
        dtype=torch.bfloat16,
    )
    variant = Variant(
        name="per-layer",
        repo="org/model",
        revision="0" * 40,
        index=pinned(folder, "model.safetensors.index.json"),
        files=(
            pinned(folder, "ep0.safetensors"),
            pinned(folder, "ep1.safetensors"),
            replace(pinned(folder, "drafter/draft.safetensors"), prefix="drafter."),
            replace(pinned(folder, "drafter/mask.pt"), vector=vector),
        ),
        excluded=("visual.", "model.mtp."),
        groups=GROUPS,
        part_bytes=PART_BYTES,
    )
    held = {name: tensor for name, tensor in (first | second).items() if not name.startswith("visual.")}
    held |= {f"drafter.{name}": tensor for name, tensor in drafter.items()} | {"drafter.mask": mask}
    return folder, variant, held


def pinned(folder: Path, path: str) -> UpstreamFile:
    data = (folder / path).read_bytes()
    return UpstreamFile(path=path, size_bytes=len(data), sha256=hashlib.sha256(data).hexdigest())


def read_back(folder: Path) -> dict[str, torch.Tensor]:
    """Every tensor of every safetensors file in `folder`, by name."""
    tensors: dict[str, torch.Tensor] = {}
    for path in sorted(folder.glob("*.safetensors")):
        with safe_open(str(path), "pt") as handle:
            tensors |= {name: handle.get_tensor(name) for name in handle.keys()}  # noqa: SIM118  # why: safe_open is no mapping
    return tensors


@pytest.mark.unit
@pytest.mark.assertion("VARIANT-1")
def test_a_checkpoint_sharded_by_expert_becomes_files_per_layer_of_its_own_bytes(upstream, tmp_path):
    """The variant holds every tensor the model and its drafter read with its upstream bytes under its upstream name,
    the drafter's under its prefix, the mask embedding as the pickled vector, and no vision or MTP tensor; layer 1,
    past one file's bytes, splits into two files, experts 2 and 3 in the second; the index maps each tensor to its
    file; the drafter's file, whose tensors are named `layers.0.`, holds no model layer; and a second run writes the
    same bytes, which the check confirms and which names a file whose last byte then changes. A repackage that changed
    a tensor, dropped one, kept a vision tensor, wrote a file past its bytes, or drifted between runs, or a check that
    passed a changed file, would fail here."""
    folder, variant, held = upstream
    first, second = tmp_path / "first", tmp_path / "second"
    first.mkdir()
    second.mkdir()

    digests = repackage(variant, folder, first, workers=2)
    again = repackage(variant, folder, second, workers=2)

    files = sorted(path.name for path in first.glob("*.safetensors"))
    assert files == [
        "drafter-layer-0.safetensors",
        "drafter-rest.safetensors",
        "embedding.safetensors",
        "head.safetensors",
        "layer-000.safetensors",
        "layer-001-1-of-2.safetensors",
        "layer-001-2-of-2.safetensors",
    ]
    stored = read_back(first)
    assert stored.keys() == held.keys()
    assert all(torch.equal(stored[name].view(torch.uint8), held[name].view(torch.uint8)) for name in held)
    with safe_open(str(first / "layer-001-2-of-2.safetensors"), "pt") as handle:
        second_file = set(handle.keys())
    experts = {
        f"model.layers.1.mlp.experts.{e}.{k}.weight" for e in (2, 3) for k in ("gate_proj", "up_proj", "down_proj")
    }
    assert second_file == experts | {"model.layers.1.self_attn.qkv_proj.weight_scale_inv"}
    weight_map = json.loads((first / INDEX_NAME).read_text())["weight_map"]
    assert weight_map["model.layers.1.mlp.experts.3.down_proj.weight"] == "layer-001-2-of-2.safetensors"
    assert model_layers(variant, weight_map) == {
        "drafter-layer-0.safetensors": (),
        "drafter-rest.safetensors": (),
        "embedding.safetensors": (),
        "head.safetensors": (),
        "layer-000.safetensors": (0,),
        "layer-001-1-of-2.safetensors": (1,),
        "layer-001-2-of-2.safetensors": (1,),
    }
    assert all(path.stat().st_size <= PART_BYTES for path in first.glob("*.safetensors"))
    assert digests == again
    assert check(variant, folder, first, workers=2) == []
    flipped = first / "layer-001-2-of-2.safetensors"
    flipped.write_bytes(flipped.read_bytes()[:-1] + b"\x00")
    assert check(variant, folder, first, workers=2) == ["layer-001-2-of-2.safetensors"]


def _flip_shard(folder: Path, variant: Variant) -> Variant:
    path = folder / "ep1.safetensors"
    data = bytearray(path.read_bytes())
    data[-1] ^= 1
    path.write_bytes(bytes(data))
    return variant


def _mask(document: dict[str, object]) -> Callable[[Path, Variant], Variant]:
    def plant(folder: Path, variant: Variant) -> Variant:
        torch.save(document, folder / "drafter" / "mask.pt")
        mask = replace(pinned(folder, "drafter/mask.pt"), vector=variant.files[-1].vector)
        return replace(variant, files=(*variant.files[:-1], mask))

    return plant


def _ungrouped(folder: Path, variant: Variant) -> Variant:
    return replace(variant, groups=GROUPS[:2] + GROUPS[3:])


def _repeated(folder: Path, variant: Variant) -> Variant:
    _shard(folder / "ep2.safetensors", {"model.norm.weight": torch.ones(4, dtype=torch.bfloat16)})
    return replace(variant, files=(*variant.files, pinned(folder, "ep2.safetensors")))


def _two_groups(folder: Path, variant: Variant) -> Variant:
    extra = Group(pattern=re.compile(r"model\.norm\."), stem="norm")
    return replace(variant, groups=(*variant.groups, extra))


def _misplaced(folder: Path, variant: Variant) -> Variant:
    index = folder / "model.safetensors.index.json"
    document = json.loads(index.read_text())
    document["weight_map"]["model.norm.weight"] = "ep1.safetensors"
    index.write_text(json.dumps(document))
    return replace(variant, index=pinned(folder, "model.safetensors.index.json"))


def _unread(folder: Path, variant: Variant) -> Variant:
    return replace(variant, excluded=("visual.",))


@pytest.mark.unit
@pytest.mark.assertion("VARIANT-2")
@pytest.mark.parametrize(
    ("plant", "message"),
    [
        pytest.param(_flip_shard, "ep1.safetensors has SHA-256", id="a-shard-off-its-pin"),
        pytest.param(
            _mask({"mask_token_id": MASK_ID, "embedding": torch.zeros(4, dtype=torch.bfloat16), "extra": 1}),
            "is not exactly",
            id="a-mask-pickle-with-another-key",
        ),
        pytest.param(
            _mask({"mask_token_id": MASK_ID + 1, "embedding": torch.zeros(4, dtype=torch.bfloat16)}),
            "mask_token_id is 8",
            id="a-mask-for-another-token",
        ),
        pytest.param(
            _mask({"mask_token_id": MASK_ID, "embedding": torch.zeros(2, 2, dtype=torch.bfloat16)}),
            "is not one vector of 4 values",
            id="a-mask-of-another-shape",
        ),
        pytest.param(
            _mask({"mask_token_id": MASK_ID, "embedding": torch.zeros(4)}),
            "is not one vector of 4 values of torch.bfloat16",
            id="a-mask-in-fp32",
        ),
        pytest.param(
            _mask({"mask_token_id": MASK_ID, "embedding": torch.zeros(4, dtype=torch.bfloat16), "x": Path("/")}),
            "is not a file the restricted loader reads",
            id="a-mask-pickle-holding-another-object",
        ),
        pytest.param(_ungrouped, "is matched by 0", id="a-tensor-no-group-takes"),
        pytest.param(_two_groups, "is matched by 2", id="a-tensor-two-groups-take"),
        pytest.param(
            _repeated, "two upstream files give the tensors ['model.norm.weight']", id="a-name-two-files-give"
        ),
        pytest.param(
            _misplaced, "sit in another file than the upstream index names", id="a-tensor-the-index-misplaces"
        ),
        pytest.param(_unread, "the variant never reads", id="a-tensor-in-a-file-never-read"),
    ],
)
def test_an_upstream_the_variant_cannot_be_written_from_is_refused_before_any_file(upstream, tmp_path, plant, message):
    """A shard whose bytes are not its pin's, a mask embedding pickle that is not exactly one BF16 vector of the
    configuration's mask token, one holding any object the restricted loader refuses, a tensor no group or two groups
    place, a name two files give, a tensor in another file than the index names, and a tensor the index keeps in a
    file the variant never reads are each refused by name, and the output folder stays empty. A repackage that read
    past any of these would publish unchecked bytes, unpickle more than a tensor, or drop a tensor the stages need."""
    folder, variant, _ = upstream
    out = tmp_path / "out"
    out.mkdir()

    with pytest.raises(RepackageError, match=re.escape(message)):
        repackage(plant(folder, variant), folder, out, workers=2)

    assert list(out.iterdir()) == []


@pytest.mark.unit
@pytest.mark.assertion("VARIANT-1")
def test_the_engines_mimo_record_names_the_variant_the_publisher_writes():
    """The engine's MiMo checkpoint record names the per-layer variant the publisher's table writes, so `manifest`
    builds its layer map from that variant's groups; a record and a table that drifted apart would refuse the
    manifest on the box or count DFlash's files as layers 0 to 4."""
    assert variant_of(CHECKPOINTS[MIMO_V26_PRO_RL_ID]) is MIMO_PER_LAYER
