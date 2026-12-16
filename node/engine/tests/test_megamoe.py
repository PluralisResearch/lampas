"""MegaMoE's wrapper on the CPU (ROUTED-8): the fused routed experts' bank as MegaMoE reads it, byte for byte what
the vendored tree's own transform writes from the same checkpoint bytes; the knob set a V4 stage binds at each prompt
chunk; and the refusals of `megamoe.bind`.

The transform (`kernels/vendor/megamoe/shim/weights.py`) is loaded from its file, since importing the vendored package
imports Triton, which comes with the `cuda` extra alone; the file itself imports torch alone. The knob sets are those
the bake-off's tuning sweep timed fastest at each model shape and width.
"""

import importlib.util
from dataclasses import replace
from pathlib import Path
from types import ModuleType
from typing import Final

import pytest
import torch

from pluralis.engine.kernels import fused_experts, megamoe
from pluralis.engine.kernels.binding import KernelMismatchError
from pluralis.engine.plugins.deepseek_v4.config import FLASH_0731, PRO_0813, TINY, TINY_QUANTISED, V4Config
from pluralis.engine.plugins.deepseek_v4.moe import MoeDispatch, MoeLevers, megamoe_knobs, megamoe_shape

pytestmark = pytest.mark.unit

TRANSFORM: Final = Path(megamoe.__file__).parent / "vendor" / "megamoe" / "shim" / "weights.py"
# why: 3 experts of an expert width of 256 and a width of 512: w13's 512 rows hold 32 interleaved groups of 8 and four
# 128-row scale atoms, and each 512-K row four 128-K groups, so the interleave and the atoms each repeat
EXPERTS: Final = 3
INTER: Final = 256
HIDDEN: Final = 512
# why: the knob sets the bake-off's tuning sweep timed fastest at each model shape and width, written out here by hand
# rather than read from the table they check
TILE: Final = ("k2_tile", (64, 16, 128))
FLASH_SET: Final = (
    TILE,
    ("k2_stages", 5),
    ("ready_queue_bundle", 2),
    ("k1_sms", 112),
    ("k2_sms", 76),
    ("tx_sms", 0),
    ("rx_sms", 0),
)
PRO_32: Final = (TILE, ("k2_stages", 5), ("ready_queue_bundle", 2))
PRO_128: Final = (
    TILE,
    ("k2_stages", 5),
    ("ready_queue_bundle", 1),
    ("k1_sms", 128),
    ("k2_sms", 60),
    ("tx_sms", 0),
    ("rx_sms", 0),
)
CPU: Final = torch.device("cpu")


def flashinfer_transform() -> ModuleType:
    """The vendored `shim/weights.py`, loaded from its file alone."""
    spec = importlib.util.spec_from_file_location("megamoe_weights", TRANSFORM)
    if spec is None or spec.loader is None:
        pytest.fail(f"can't load {TRANSFORM}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.assertion("ROUTED-8")
def test_the_fused_bank_is_the_bank_megamoe_s_own_transform_writes(monkeypatch: pytest.MonkeyPatch):
    """A random checkpoint bank, rewritten in place by `fused_experts.megamoe_layout` and viewed by `megamoe.bank`,
    holds the bytes, shapes and dtypes FlashInfer's `transform_prequantized_weights` writes from the same bytes: w13's
    codes and scales interleaved 8 gate rows then 8 up rows, each expert's scales in 512-byte atoms, w2's codes as
    stored. A row or a scale MegaMoE would read from another place than the fused kernel fails it."""
    # why: the transform allocates fp4 with `new_empty`, which torch can't fill under deterministic algorithms, and a
    # test before this one in the worker may have turned them on
    monkeypatch.setattr(torch.utils.deterministic, "fill_uninitialized_memory", False)
    generator = torch.Generator().manual_seed(3)

    def draw(*size: int) -> torch.Tensor:
        return torch.randint(0, 256, size, dtype=torch.uint8, generator=generator)

    w13, w2 = draw(EXPERTS, 2 * INTER, HIDDEN // 2), draw(EXPERTS, HIDDEN, INTER // 2)
    w13_scale, w2_scale = draw(EXPERTS, 2 * INTER, HIDDEN // 32), draw(EXPERTS, HIDDEN, INTER // 32)
    (fc1, fc1_scale), (fc2, fc2_scale) = flashinfer_transform().transform_prequantized_weights(
        w13, w2, w13_scale, w2_scale, hidden=HIDDEN, intermediate=INTER
    )
    fused = fused_experts.megamoe_layout(w13.clone(), w13_scale.clone(), w2.clone(), w2_scale.clone())
    (ours1, ours1_scale), (ours2, ours2_scale) = megamoe.bank(fused)
    pairs = ((ours1, fc1), (ours1_scale, fc1_scale), (ours2, fc2), (ours2_scale, fc2_scale))
    assert [(a.shape, a.dtype) for a, _ in pairs] == [(b.shape, b.dtype) for _, b in pairs]
    assert [torch.equal(a.view(torch.uint8), b.view(torch.uint8)) for a, b in pairs] == [True] * len(pairs)


@pytest.mark.assertion("ROUTED-8")
@pytest.mark.parametrize(
    ("config", "rows", "knobs"),
    [
        (FLASH_0731, 32, FLASH_SET),
        (FLASH_0731, 128, FLASH_SET),
        (PRO_0813, 32, PRO_32),
        (PRO_0813, 64, ()),
        (PRO_0813, 128, PRO_128),
        (TINY_QUANTISED, 32, ()),
    ],
    ids=["flash at 32", "flash at 128", "pro at 32", "pro at 64", "pro at 128", "an untuned shape"],
)
def test_a_v4_stage_binds_the_knob_set_its_prompt_chunk_takes(config: V4Config, rows: int, knobs: megamoe.Knobs):
    """A stage of P rows binds the knob set the bake-off chose for its shape's widths up to P: one set on V4 Flash
    from 17 to 128 rows, and on V4 Pro one to 32, FlashInfer's own from 33 to 64 and another from 65 to 128; a shape
    the bake-off never tuned takes FlashInfer's own."""
    assert megamoe_knobs(config, rows) == knobs


@pytest.mark.assertion("ROUTED-8")
@pytest.mark.parametrize(
    ("config", "rows", "reason"),
    [
        (FLASH_0731, 31, "a workspace of 31 rows, where MegaMoE serves frames of 32 rows or more"),
        (replace(TINY, moe_inter_dim=64), 32, "width 256 and expert width 64 must both be multiples of 128"),
        (FLASH_0731, 32, "the device is cpu, not an sm_120 GPU"),
    ],
    ids=["under 32 rows", "a width that isn't a multiple of 128", "the cpu"],
)
def test_megamoe_refuses_a_layer_it_cannot_serve_by_its_number_and_reason(config: V4Config, rows: int, reason: str):
    """`megamoe.bind` refuses a layer at fewer than 32 rows, where the fused kernel is faster, at a width or expert
    width that isn't a multiple of 128, and on a device other than an sm_120 GPU, naming the layer and why, before it
    imports the vendored tree."""
    with pytest.raises(KernelMismatchError, match="layer 5's routed experts can't run on MegaMoE") as refused:
        megamoe.bind(megamoe_shape(config), rows, CPU, layer=5)
    assert str(refused.value).endswith(reason)


@pytest.mark.assertion("ROUTED-8")
def test_the_grouped_dispatch_s_family_names_megamoe_when_its_lever_is_on():
    """A stage's report and its graph keys name MegaMoE beside the fused kernel when the lever is on, so a measurement
    of a stage that sends its prompt chunks to MegaMoE never reads as one that keeps the fused kernel."""
    on = MoeLevers(dispatch=MoeDispatch.GROUPED, in_graph=True, megamoe=True)
    off = MoeLevers(dispatch=MoeDispatch.GROUPED, in_graph=True)
    assert (on.family, off.family) == ("moe-grouped-fused-megamoe-in-graph", "moe-grouped-fused-in-graph")
