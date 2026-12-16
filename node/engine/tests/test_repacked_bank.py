"""A checkpoint stage's bank rewritten in place into the fused routed experts' layout refuses every row-major read of
it afterwards (REPACK-1), in the DeepSeek V4 plugin and the MiMo-V2 plugin, and a V4 source that loads no bank gets a
rewritten copy instead.

The weights are each plugin's `CheckpointWeights` over two mixtures of experts, each expert's projections views of its
layer's bank as the plugin's checkpoint loader lays them out, at the smallest widths the fused layout takes (a model
and an expert width of 128). The rewrite runs on the CPU, where the layout's permutation runs as on a GPU. Nothing of
ours is faked.
"""

import pytest
import torch

from pluralis.engine.kernels import mimo_layer
from pluralis.engine.plugins.checkpoint import LoadReport
from pluralis.engine.plugins.deepseek_v4.checkpoint_weights import (
    CheckpointWeights,
    RepackedError,
    RowMajorHeldError,
)
from pluralis.engine.plugins.deepseek_v4.weights import ExpertBank, fused_bank
from pluralis.engine.plugins.mimo_v2 import checkpoint_weights as mimo

EXPERTS = 2
# why: the fused layout's least widths, one 128-row block and one 128-K group of scales, for both GEMMs
WIDTH = 128
REPORT = LoadReport(
    file_count=0,
    byte_count=0,
    load_ns=0,
    read_ns=0,
    hash_ns=0,
    read_wait_ns=0,
    copy_ns=0,
    planned_files_at_once=1,
    files_at_once=1,
    usable_cpus=1,
    weights_digest="",
)


def bank[B: (ExpertBank, mimo_layer.ExpertBank)](seed: int, of: type[B] = ExpertBank) -> B:
    """A bank of random bytes: w13 [2, 2 x 128, 64] and w2 [2, 128, 64] in packed fp4, scales one per 32 values."""
    generator = torch.Generator().manual_seed(seed)

    def drawn(*shape: int, dtype: torch.dtype) -> torch.Tensor:
        return torch.randint(0, 256, shape, dtype=torch.uint8, generator=generator).view(dtype)

    fp4, e8m0 = torch.float4_e2m1fn_x2, torch.float8_e8m0fnu
    return of(
        w13=drawn(EXPERTS, 2 * WIDTH, WIDTH // 2, dtype=fp4),
        w13_scale=drawn(EXPERTS, 2 * WIDTH, WIDTH // 32, dtype=e8m0),
        w2=drawn(EXPERTS, WIDTH, WIDTH // 2, dtype=fp4),
        w2_scale=drawn(EXPERTS, WIDTH, WIDTH // 32, dtype=e8m0),
    )


def views(prefix: str, of: ExpertBank) -> dict[str, torch.Tensor]:
    """Each expert's projections as views of the bank, w1 the first half of its w13 rows and w3 the second."""
    found = {}
    for expert in range(EXPERTS):
        name = f"{prefix}experts.{expert}."
        found[f"{name}w1.weight"], found[f"{name}w3.weight"] = of.w13[expert].chunk(2)
        found[f"{name}w2.weight"] = of.w2[expert]
    return found


@pytest.mark.unit
@pytest.mark.assertion("REPACK-1")
def test_a_rewritten_bank_refuses_its_row_major_reads_and_is_rewritten_once():
    """Once a layer's bank is rewritten into the fused kernel's layout, `bank` and every expert projection `tensor`
    gives of that layer are refused by name, while the other layer's still read; the second call gives the same bank
    with the same bytes, not rewritten twice. A source that let the loop or a second reference read a rewritten bank's
    experts would compute other values with no error; a second rewrite would scramble the layout the kernel reads."""
    first, second = bank(1), bank(2)
    tensors = views("layers.0.ffn.", first) | views("layers.1.ffn.", second)
    weights = CheckpointWeights(tensors, REPORT, {"layers.0.ffn.": first, "layers.1.ffn.": second})
    loaded = first.w13.view(torch.uint8).clone()
    rewritten = weights.fused_bank("layers.0.ffn.")
    once = rewritten.w13.view(torch.uint8).clone()
    assert not torch.equal(once, loaded)
    again = weights.fused_bank("layers.0.ffn.")
    assert again is rewritten
    assert torch.equal(again.w13.view(torch.uint8), once)
    with pytest.raises(RepackedError, match=r"layers\.0\.ffn\.experts"):
        weights.bank("layers.0.ffn.")
    for name in ("layers.0.ffn.experts.1.w1.weight", "layers.0.ffn.experts.0.w2.weight"):
        with pytest.raises(RepackedError, match="fused kernel's layout"):
            weights.tensor(name)
    assert weights.bank("layers.1.ffn.") is second
    assert weights.tensor("layers.1.ffn.experts.1.w3.weight").data_ptr() == second.w13[1].chunk(2)[1].data_ptr()


@pytest.mark.unit
@pytest.mark.assertion("REPACK-1")
@pytest.mark.parametrize(
    "borrow",
    [
        pytest.param(lambda weights: weights.bank("layers.0.ffn."), id="the-bank"),
        pytest.param(lambda weights: weights.tensor("layers.0.ffn.experts.1.w2.weight"), id="one-projection"),
    ],
)
def test_a_bank_handed_out_row_major_refuses_its_rewrite(borrow):
    """A bank whose row-major form went out, as the bank or as one expert's projection, refuses its rewrite by name
    and keeps its bytes. A rewrite after either would turn a consumer built on those bytes, the loop or a second
    reference, into one reading the fused layout as rows, with no error."""
    first = bank(1)
    weights = CheckpointWeights(views("layers.0.ffn.", first), REPORT, {"layers.0.ffn.": first})
    loaded = first.w13.view(torch.uint8).clone()
    borrow(weights)
    with pytest.raises(RowMajorHeldError, match="read row-major before"):
        weights.fused_bank("layers.0.ffn.")
    assert torch.equal(first.w13.view(torch.uint8), loaded)


class Tensors:
    """A weight source of named tensors that loads no bank of its own, as a seeded source holds its experts."""

    def __init__(self, tensors: dict[str, torch.Tensor]) -> None:
        self._tensors = tensors

    def names(self) -> tuple[str, ...]:
        return tuple(self._tensors)

    def tensor(self, name: str) -> torch.Tensor:
        return self._tensors[name]


@pytest.mark.unit
@pytest.mark.assertion("REPACK-1")
def test_a_source_without_a_bank_gets_a_rewritten_copy_and_keeps_its_own_tensors():
    """From a source that loads no bank, the fused kernel's bank is a stacked copy in MegaMoE's layout, its w13 row 8
    the first expert's w3 row 0 and row 16 its w1 row 8, its w2 codes the source's, and the source's own tensors keep
    their bytes. A rewrite done in the source's tensors would hand the loop another layout; a copy out of order would
    hand the kernel scrambled rows."""
    first = bank(1)
    tensors = views("layers.0.ffn.", first)
    for expert in range(EXPERTS):
        name = f"layers.0.ffn.experts.{expert}."
        tensors[f"{name}w1.scale"], tensors[f"{name}w3.scale"] = first.w13_scale[expert].chunk(2)
        tensors[f"{name}w2.scale"] = first.w2_scale[expert]
    source = {name: tensor.view(torch.uint8).clone() for name, tensor in tensors.items()}
    fused = fused_bank(Tensors(tensors), "layers.0.ffn.", EXPERTS)
    codes = first.w13.view(torch.uint8)
    assert torch.equal(fused.w13[0, 8], codes[0, WIDTH])
    assert torch.equal(fused.w13[0, 16], codes[0, 8])
    assert torch.equal(fused.w2, first.w2.view(torch.uint8))
    assert all(torch.equal(tensors[name].view(torch.uint8), held) for name, held in source.items())


# why: two of the MiMo-V2 checkpoint's mixtures of experts, as its loader names them
MIMO_FIRST, MIMO_SECOND = "model.layers.1.mlp.", "model.layers.2.mlp."


def mimo_views(prefix: str, of: mimo_layer.ExpertBank) -> dict[str, torch.Tensor]:
    """Each expert's projections as views of the bank, gate_proj the first half of its w13 rows and up_proj the
    second, as the MiMo-V2 loader places them."""
    found = {}
    for expert in range(EXPERTS):
        name = f"{prefix}experts.{expert}."
        found[f"{name}gate_proj.weight"], found[f"{name}up_proj.weight"] = of.w13[expert].chunk(2)
        found[f"{name}down_proj.weight"] = of.w2[expert]
    return found


@pytest.mark.unit
@pytest.mark.assertion("REPACK-1")
def test_a_rewritten_mimo_bank_refuses_its_row_major_reads_and_is_rewritten_once():
    """Once a MiMo-V2 layer's bank is rewritten into the fused kernel's layout, its row-major bank and every expert
    projection of that layer are refused by name, while the other layer's still read; a second request gives the same
    bank with the same bytes, not rewritten twice. A source that let a row-major consumer read a rewritten bank would
    compute other values with no error; a second rewrite would scramble the layout the kernel reads."""
    first, second = bank(1, mimo_layer.ExpertBank), bank(2, mimo_layer.ExpertBank)
    tensors = mimo_views(MIMO_FIRST, first) | mimo_views(MIMO_SECOND, second)
    weights = mimo.CheckpointWeights(tensors, REPORT, {MIMO_FIRST: first, MIMO_SECOND: second})
    loaded = first.w13.view(torch.uint8).clone()
    rewritten = weights.fused_bank(MIMO_FIRST)
    once = rewritten.w13.view(torch.uint8).clone()
    assert not torch.equal(once, loaded)
    again = weights.fused_bank(MIMO_FIRST)
    assert again is rewritten
    assert torch.equal(again.w13.view(torch.uint8), once)
    with pytest.raises(mimo.RepackedError, match=r"layers\.1\.mlp\.experts"):
        weights.bank(MIMO_FIRST)
    for name in (f"{MIMO_FIRST}experts.1.up_proj.weight", f"{MIMO_FIRST}experts.0.down_proj.weight"):
        with pytest.raises(mimo.RepackedError, match="fused kernel's layout"):
            weights.tensor(name)
    assert weights.bank(MIMO_SECOND) is second
    assert weights.tensor(f"{MIMO_SECOND}experts.1.up_proj.weight").data_ptr() == second.w13[1].chunk(2)[1].data_ptr()


@pytest.mark.unit
@pytest.mark.assertion("REPACK-1")
@pytest.mark.parametrize(
    "borrow",
    [
        pytest.param(lambda weights: weights.bank(MIMO_FIRST), id="the-bank"),
        pytest.param(lambda weights: weights.tensor(f"{MIMO_FIRST}experts.1.down_proj.weight"), id="one-projection"),
    ],
)
def test_a_mimo_bank_handed_out_row_major_refuses_its_rewrite(borrow):
    """A MiMo-V2 bank whose row-major form went out, as the bank or as one expert's projection, refuses its rewrite
    by name and keeps its bytes. A rewrite after either would turn a consumer built on those bytes into one reading
    the fused layout as rows, with no error."""
    first = bank(1, mimo_layer.ExpertBank)
    weights = mimo.CheckpointWeights(mimo_views(MIMO_FIRST, first), REPORT, {MIMO_FIRST: first})
    loaded = first.w13.view(torch.uint8).clone()
    borrow(weights)
    with pytest.raises(mimo.RowMajorHeldError, match="read row-major before"):
        weights.fused_bank(MIMO_FIRST)
    assert torch.equal(first.w13.view(torch.uint8), loaded)
