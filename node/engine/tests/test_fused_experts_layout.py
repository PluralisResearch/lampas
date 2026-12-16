"""The fused routed experts' bank in MegaMoE's layout, their bind refusals and their workspace, on the CPU
(ROUTED-1).

The kernel reads row r's 32 block j of an expert's scales at byte 512 * (R * k / 128 + C) + 16 * (r % 32) +
4 * ((r % 128) / 32) + j % 4, with R = r / 128 and C = j / 4, and w13's row 16p + i as gate row 8p + i and row
16p + 8 + i as up row 8p + i. Each expected offset and row below is worked by hand from those two rules, never from the
transform, so a transform that writes a byte where the kernel doesn't read it fails here before a GPU runs.
"""

from typing import Final

import pytest
import torch

from pluralis.engine.kernels import fused_experts
from pluralis.engine.kernels.binding import KernelMismatchError

pytestmark = pytest.mark.unit

# why: one expert of 256 rows by 512 K: two 128-row blocks, 16 blocks of 32 a row, four 128-K groups
ROWS: Final = 256
BLOCKS: Final = 16
# why: MiMo's recipe, whose bf16 routed sum is the smallest workspace
RECIPE: Final = fused_experts.Recipe(
    swiglu_limit=0.0, weight_in_fc1=False, bf16_chain=True, amax_floor=1e-10, out_dtype=torch.bfloat16
)


def zero_bank(inter: int, hidden: int) -> fused_experts.FusedBank:
    """A one-expert bank of zero bytes in the kernel's layout, an expert width of `inter` and a width of `hidden`."""
    return fused_experts.megamoe_layout(
        torch.zeros(1, 2 * inter, hidden // 2, dtype=torch.uint8),
        torch.zeros(1, 2 * inter, hidden // 32, dtype=torch.uint8),
        torch.zeros(1, hidden, inter // 2, dtype=torch.uint8),
        torch.zeros(1, hidden, inter // 32, dtype=torch.uint8),
    )


@pytest.mark.assertion("ROUTED-1")
@pytest.mark.parametrize(
    ("row", "block", "offset"),
    [(0, 0, 0), (1, 0, 16), (32, 0, 4), (97, 3, 31), (0, 5, 513), (130, 6, 2594), (255, 15, 4095)],
    ids=[
        "first",
        "next row",
        "row 32 shares row 0's 16 bytes",
        "row 97 block 3",
        "second group",
        "second row block",
        "last byte",
    ],
)
def test_blocked_scales_put_each_scale_where_the_kernel_reads_it(row: int, block: int, offset: int) -> None:
    """Row `row`'s scale of 32 block `block` sits at `offset` of the expert's atoms; a wrong atom, row slot or byte
    selector puts another scale there."""
    index = torch.arange(ROWS * BLOCKS, dtype=torch.int32).view(ROWS, BLOCKS)
    assert int(fused_experts.blocked_scales(index)[offset]) == row * BLOCKS + block


@pytest.mark.assertion("ROUTED-1")
def test_megamoe_layout_interleaves_gate_and_up_and_blocks_every_scale() -> None:
    """In place over a bank of two experts (inter 128, hidden 256): w13's row 8 holds up row 0 (the checkpoint's row
    128) and row 16 gate row 8, codes and scales alike, at the kernel's addresses; w2 keeps its codes and its scales
    take the atoms; the counters start at zero. Each byte is its source row, so a misplaced row shows its index."""
    experts, inter, hidden = 2, 128, 256
    w13 = torch.arange(2 * inter, dtype=torch.uint8)[None, :, None].repeat(experts, 1, hidden // 2)
    w13_scale = torch.arange(2 * inter, dtype=torch.uint8)[None, :, None].repeat(experts, 1, hidden // 32)
    w2 = torch.arange(hidden, dtype=torch.uint8)[None, :, None].repeat(experts, 1, inter // 2)
    w2_scale = torch.arange(hidden, dtype=torch.uint8)[None, :, None].repeat(experts, 1, inter // 32)
    codes2 = w2.clone()
    bank = fused_experts.megamoe_layout(w13, w13_scale, w2, w2_scale)
    # why: row 8, block 0: atom 0, 16 * 8 = byte 128; row 16, block 3: 16 * 16 + 3 = byte 259
    assert [int(bank.w13[1, 8, 0]), int(bank.w13[1, 16, 0])] == [128, 8]
    assert [int(bank.w13_scale[0, 128]), int(bank.w13_scale[1, 259])] == [128, 8]
    # why: w2's row 40, block 2: 16 * (40 % 32) + 4 * (40 / 32) + 2 = byte 134
    assert int(bank.w2_scale[1, 134]) == 40
    assert torch.equal(bank.w2, codes2)
    assert int(bank.block_counters.abs().sum() + bank.tile_counters.abs().sum()) == 0
    assert (bank.block_counters.numel(), bank.tile_counters.numel()) == (experts, hidden // 16)


@pytest.mark.assertion("ROUTED-1")
@pytest.mark.parametrize(
    ("hidden", "inter", "picks", "widest", "reason"),
    [
        (4100, 2048, 6, 32, "multiples of 128"),
        (4096, 2048, 9, 32, "9 picks a row"),
        (6144, 2048, 8, 2048, "don't fit a block's shared memory"),
    ],
    ids=["width off 128", "nine picks", "frame too wide for the ring"],
)
def test_bind_refuses_a_shape_the_kernel_cannot_run(
    hidden: int, inter: int, picks: int, widest: int, reason: str
) -> None:
    """A width off 128, more picks than the sum holds, or a frame whose grouping (2,048 rows of 8 picks over 384
    experts: 71,680 bytes of a 2-stage ring with its B, 4,096 of partial sums and 38,976 of grouping, over 101,376)
    leaves no room for the ring, is refused naming the layer and its reason; a kernel bound past them would read or
    write out of its tables."""
    assert fused_experts.refusal(384, hidden, inter, picks, widest) is not None
    with pytest.raises(KernelMismatchError, match=f"layer 3's routed experts can't run .*{reason}"):
        fused_experts.bind(384, hidden, inter, picks, widest, torch.device("cpu"), layer=3)


@pytest.mark.assertion("ROUTED-1")
def test_bind_refuses_a_device_other_than_sm_120() -> None:
    """A layer the kernel could compute is still refused on a device without sm_120's block-scaled MMA."""
    assert fused_experts.refusal(384, 6144, 2048, 8, 1024) is None
    with pytest.raises(KernelMismatchError, match="not an sm_120 GPU"):
        fused_experts.bind(384, 6144, 2048, 8, 1024, torch.device("cpu"), layer=3)


@pytest.mark.assertion("ROUTED-1")
def test_workspace_holds_the_last_scale_word_fc2_reads() -> None:
    """At an expert width of 128 a slot has one e8m0 scale code, and fc2 reads codes by aligned 4-byte words, so a
    1-row frame's word covers bytes 0 to 3; the workspace's code buffer holds 1 code over 4 bytes of storage, where a
    buffer of its codes alone would let the read leave it."""
    space = fused_experts.workspace(zero_bank(inter=128, hidden=256), RECIPE, rows=1, picks=1)
    assert (space.down_scale.numel(), space.down_scale.untyped_storage().nbytes()) == (1, 4)


@pytest.mark.assertion("ROUTED-1")
def test_a_frame_wider_than_its_workspace_is_refused_before_the_kernel_runs() -> None:
    """A workspace for frames of 2 rows refuses a call of 3 rows of 2 picks by name before anything launches: the
    kernel would write the third row's slots past every buffer the workspace holds."""
    bank = zero_bank(inter=128, hidden=256)
    space = fused_experts.workspace(bank, RECIPE, rows=2, picks=2)
    values = torch.zeros(3, 256, dtype=torch.uint8).view(torch.float8_e4m3fn)
    scales = torch.ones(3, 2, dtype=torch.float32)
    ids = torch.tensor([[0, 0]] * 3, dtype=torch.int32)
    with pytest.raises(KernelMismatchError, match=r"a frame of 3 rows \(6 slots\) is past the 4 slots"):
        fused_experts.routed_sum(values, scales, ids, torch.ones(3, 2), bank, space)


@pytest.mark.assertion("ROUTED-1")
def test_a_stages_layers_share_one_workspace_and_refuse_a_layer_of_another_shape() -> None:
    """Two layers of one shape take the same workspace, so a stage holds one where a workspace a layer would hold its
    bytes once a layer; a layer of another expert width is refused by name, since the first layer's buffers don't fit
    its calls."""
    shared = fused_experts.SharedWorkspace()
    first = shared.take(zero_bank(inter=128, hidden=256), RECIPE, 4, 2)
    assert shared.take(zero_bank(inter=128, hidden=256), RECIPE, 4, 2) is first
    with pytest.raises(KernelMismatchError, match="can't share the stage's workspace"):
        shared.take(zero_bank(inter=256, hidden=256), RECIPE, 4, 2)
