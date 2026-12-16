"""The fused routed experts (`kernels.fused_experts`) on sm_120, in the gpu lane: each model's routed sum against an
fp64 oracle and against its reference one position at a time (ROUTED-2), its bits twice, from a CUDA graph and with
later rows changed, with the fixup counters back at zero after every call and every buffer the call writes set to NaN
before it (ROUTED-3), every intermediate bit for bit where every product and sum is exact (ROUTED-4), and each random
32 block's partial from the block-scaled MMA within MARGIN-1 of its exact sum in fp64, DeepSeek's fp4_gemm the
reference (ROUTED-5).

The shapes are V4 Flash 0731's, V4 Pro 0813's, MiMo-V2.6-Pro-RL's and the tiny MiMo checkpoint's (whose expert width of
128 takes fc2's half-line stages and whose scale rows of 2 codes take the word-aligned copy) over a bank of 48 random
experts, each frame picking among 16 of them that straddle the grouping's 32-id scan step and end at the bank's last
expert, or, in REPEAT's wide and whole-bank frames, among all 48: the kernel reads an expert by its index, so a bank's
size changes no expert's product. The fp64 oracle
dequantises the e4m3 rows and e2m1 weights exactly and rounds where the model's reference rounds (gate and up to
bf16, the SwiGLU to bf16, its quantisation to e4m3 under a power-of-two scale, each slot's down product to bf16, on
MiMo times its fp32 weight), then sums each row's slots in fp64. V4's reference one position at a time is DeepSeek's
chain on the same GPU (`tilelang_v4.fp4_gemm` and `fp8_quant`, the engine's `swiglu`, an fp32 sum in ascending expert
id); MiMo's is its torch arm on the CPU in fp32, each slot's bf16 output times its fp32 weight, summed in ascending
expert id, then bf16.

MARGIN-1 floors both sides at half a bf16 ulp of the row's largest oracle value, the floor for a routed sum of
bf16-rounded slots, since every path, the model's reference included, rounds each slot to bf16 before the sum. Under
the 4 fp32 ulps every other kernel keeps, any kernel that sums a slot's K in another order than the reference fails
where a single slot's bf16 rounding flips, as MegaMoE does; this one splits K in eighths.

FlashInfer's split MegaMoE (`kernels.megamoe`), which V4 Flash and V4 Pro serve at prompt chunks of 32 rows or more,
runs on the same banks in the same layout, at each chunk's served knob set: its routed sum against the same oracle and
reference at 1, 4, 6, 32 and 128 rows (ROUTED-6), and its bits twice at 1 to 128 rows, with later rows changed at 4 to
128 rows and from a CUDA graph at 32 and 128 rows, its output set to NaN before each call (ROUTED-7). Its rows go in as
bf16, each frame's e4m3 values times their scales, which bf16 holds exactly and MegaMoE's staging quantises back to
the same values, so the oracle reads the same activations as for the fused kernel.
"""

import functools
from dataclasses import dataclass, replace
from pathlib import Path
from types import ModuleType
from typing import Final, cast

import pytest
import torch
import torch.nn.functional as F
from torch import Tensor
from torch.utils import cpp_extension

from pluralis.engine.kernels import fused_experts, megamoe, tilelang_v4
from pluralis.engine.kernels.fused_experts import FusedBank, Recipe, Workspace
from pluralis.engine.kernels.routed_experts_checks import build_folder, check_build_folder
from pluralis.engine.kernels.vendor.deepseek_v4 import kernel as deepseek
from pluralis.engine.plugins.deepseek_v4.config import FLASH_0731, PRO_0813
from pluralis.engine.plugins.deepseek_v4.moe import megamoe_knobs, swiglu
from pluralis.engine.plugins.mimo_v2.config import MIMO_V26_PRO_RL
from pluralis.engine.plugins.mimo_v2.config import TINY as MIMO_TINY
from pluralis.testing.reference import first_difference, outside_gate, outside_margins

CUDA: Final = torch.device("cuda", 0)
E4M3: Final = torch.float8_e4m3fn
E8M0: Final = torch.float8_e8m0fnu
E2M1_VALUES: Final = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)
GROUP: Final = 128
# why: 48 experts put the grouping's scan of expert ids past its 32-id step and hold MiMo's wide T of 41
BANK_EXPERTS: Final = 48
# why: 31 and 32 straddle the scan's step and 47 is the bank's last expert; 16 candidates give 32 rows of 6 or 8 picks
# slots in company and 2 rows of 8 picks no expert shared
CANDIDATES: Final = (0, 1, 2, 3, 4, 5, 30, 31, 32, 33, 34, 35, 44, 45, 46, 47)
# why: the widest frame the tests call, 128 rows
WIDEST: Final = 128
# why: e8m0 codes 2^-10 to 2^-4 keep a random bank's sums near a real checkpoint's magnitudes
SCALE_CODES: Final = (117, 124)
# why: MARGIN-1's bar, each row's error at most 4 times the reference's
MARGIN: Final = 4
# why: the floor for a routed sum of bf16-rounded slots, half a bf16 ulp of the row's largest oracle value, since every
# path rounds each slot to bf16 before the sum
FLOOR_ULPS: Final = 0.5
V4_RECIPE: Final = Recipe(
    swiglu_limit=FLASH_0731.swiglu_limit,
    weight_in_fc1=True,
    bf16_chain=False,
    amax_floor=1e-4,
    out_dtype=torch.float32,
)
MIMO_RECIPE: Final = Recipe(
    swiglu_limit=0.0, weight_in_fc1=False, bf16_chain=True, amax_floor=1e-10, out_dtype=torch.bfloat16
)
PARTIALS: Final = Path(__file__).with_name("fused_experts_partials.cu")
PARTIALS_EXTENSION: Final = "fused_experts_partials"
PARTIALS_DECLARATION: Final = (
    "torch::Tensor block_partials(torch::Tensor w2, torch::Tensor w2_scale, torch::Tensor act,"
    " torch::Tensor act_scale);"
)
# why: the probe's one whole-line stage, 256 K, and its 8 activation rows, one MMA's columns
PROBE_K: Final = 256
PROBE_SLOTS: Final = 8
# why: 512 weight rows give 32 tiles, 32,768 partials a draw
PROBE_ROWS: Final = 512
# why: e8m0 codes 2^-7 to 2^8 for the activations of the draw over every e4m3 code
PROBE_ACT_CODES: Final = (120, 136)
# why: e4m3's NaN codes are 0x7F and 0xFF, which no quantiser writes; a byte drawn from 0 to 253 and moved up one from
# 0x7F on takes every other code
E4M3_NAN: Final = 0x7F


@dataclass(frozen=True, slots=True, kw_only=True)
class Shape:
    """A model's routed experts: its width, expert width, picks a row, recipe and the touched experts of REPEAT's wide
    frame."""

    hidden: int
    inter: int
    picks: int
    recipe: Recipe
    wide: int


# why: REPEAT's wide T, the experts a W 6 frame touches (V4 Flash 33, MiMo 41)
V4_WIDE: Final = 33
MIMO_WIDE: Final = 41


SHAPES: Final = {
    "flash": Shape(
        hidden=FLASH_0731.dim,
        inter=FLASH_0731.moe_inter_dim,
        picks=FLASH_0731.n_activated_experts,
        recipe=V4_RECIPE,
        wide=V4_WIDE,
    ),
    "pro": Shape(
        hidden=PRO_0813.dim,
        inter=PRO_0813.moe_inter_dim,
        picks=PRO_0813.n_activated_experts,
        recipe=V4_RECIPE,
        wide=V4_WIDE,
    ),
    "mimo": Shape(
        hidden=MIMO_V26_PRO_RL.hidden_size,
        inter=MIMO_V26_PRO_RL.moe_intermediate_size,
        picks=MIMO_V26_PRO_RL.num_experts_per_tok,
        recipe=MIMO_RECIPE,
        wide=MIMO_WIDE,
    ),
    "tiny": Shape(
        hidden=MIMO_TINY.hidden_size,
        inter=MIMO_TINY.moe_intermediate_size,
        picks=MIMO_TINY.num_experts_per_tok,
        recipe=MIMO_RECIPE,
        wide=MIMO_WIDE,
    ),
}


@dataclass(frozen=True, slots=True, kw_only=True)
class Bank:
    """A random bank in the checkpoint's layout (gate rows then up rows, scales [experts, rows, k / 32]), the same
    bytes in MegaMoE's layout for the kernel, and a workspace for frames up to WIDEST rows."""

    w13: Tensor
    w13_scale: Tensor
    w2: Tensor
    w2_scale: Tensor
    fused: FusedBank
    space: Workspace


@pytest.fixture(scope="module", params=list(SHAPES), ids=list(SHAPES))
def model(request: pytest.FixtureRequest) -> tuple[Shape, Bank]:
    """One model's shape and a random bank of BANK_EXPERTS experts at it."""
    shape = SHAPES[request.param]
    return shape, random_bank(shape)


def random_bank(shape: Shape) -> Bank:
    """A random bank of BANK_EXPERTS experts at `shape`, the same bytes at every call."""
    generator = torch.Generator(device=CUDA).manual_seed(7)

    def draw(*size: int, low: int = 0, high: int = 256) -> Tensor:
        return torch.randint(low, high, size, dtype=torch.uint8, device=CUDA, generator=generator)

    w13 = draw(BANK_EXPERTS, 2 * shape.inter, shape.hidden // 2)
    w13_scale = draw(BANK_EXPERTS, 2 * shape.inter, shape.hidden // 32, low=SCALE_CODES[0], high=SCALE_CODES[1])
    w2 = draw(BANK_EXPERTS, shape.hidden, shape.inter // 2)
    w2_scale = draw(BANK_EXPERTS, shape.hidden, shape.inter // 32, low=SCALE_CODES[0], high=SCALE_CODES[1])
    fused = fused_experts.megamoe_layout(w13.clone(), w13_scale.clone(), w2.clone(), w2_scale.clone())
    space = fused_experts.workspace(fused, shape.recipe, WIDEST, shape.picks)
    return Bank(w13=w13, w13_scale=w13_scale, w2=w2, w2_scale=w2_scale, fused=fused, space=space)


@dataclass(frozen=True, slots=True, kw_only=True)
class Frame:
    """A call's operands: e4m3 rows and their e8m0 scales, each row's distinct experts and fp32 routing weights."""

    values: Tensor
    scales: Tensor
    ids: Tensor
    weights: Tensor


def frame(shape: Shape, rows: int, case: str, seed: int) -> Frame:
    """`rows` random rows, each picking distinct CANDIDATES at random (`distinct`), every row the same experts (`same`,
    T = picks), no expert shared (`disjoint`, T = rows * picks), or slot s taking the (s mod T)th of T experts drawn
    from the whole bank, so a row's picks are distinct and a frame of at least T slots touches all T (`wide`, T =
    shape.wide; `bank`, T = BANK_EXPERTS)."""
    generator = torch.Generator(device=CUDA).manual_seed(seed)
    x = torch.randn(rows, shape.hidden, dtype=torch.bfloat16, device=CUDA, generator=generator)
    values, scales = tilelang_v4.fp8_quant(x, GROUP, round_scale=True, scale_dtype=E8M0)
    w = torch.rand(rows, shape.picks, device=CUDA, generator=generator) + 0.1
    weights = (w / w.sum(-1, keepdim=True) * 2.5).float()
    if case in {"wide", "bank"}:
        touched = shape.wide if case == "wide" else BANK_EXPERTS
        chosen = torch.randperm(BANK_EXPERTS, device=CUDA, generator=generator)[:touched]
        ids = chosen[torch.arange(rows * shape.picks, device=CUDA) % touched].view(rows, shape.picks)
        return Frame(values=values, scales=scales, ids=ids.to(torch.int32).contiguous(), weights=weights.contiguous())
    candidates = torch.tensor(CANDIDATES, device=CUDA)
    order = [candidates[torch.randperm(len(CANDIDATES), device=CUDA, generator=generator)] for _ in range(rows)]
    if case == "same":
        ids = order[0][: shape.picks].expand(rows, -1)
    elif case == "disjoint":
        ids = order[0][: rows * shape.picks].view(rows, shape.picks)
    else:
        ids = torch.stack([o[: shape.picks] for o in order])
    return Frame(values=values, scales=scales, ids=ids.to(torch.int32).contiguous(), weights=weights.contiguous())


def dequant_fp4(codes: Tensor, scales: Tensor) -> Tensor:
    """e2m1 codes [n, k / 2] (value 2i in byte i's low nibble) under e8m0 scales [n, k / 32], in fp64."""
    table = torch.tensor(E2M1_VALUES, dtype=torch.float64, device=codes.device)
    nibbles = torch.stack((codes & 15, codes >> 4), dim=-1).flatten(-2).long()
    return table[nibbles] * torch.exp2(scales.double() - 127).repeat_interleave(32, dim=-1)


def bf16(x: Tensor) -> Tensor:
    """x rounded to bf16, in fp64."""
    return x.to(torch.bfloat16).double()


def e4m3_blocks(x: Tensor, floor: float) -> tuple[Tensor, Tensor]:
    """bf16-exact rows [n, k] as e4m3 codes under each 128 block's power-of-two scale, 2^ceil(log2(max(amax, floor) *
    fp32(1/448))), both as bytes: the codes [n, k] and the scales' e8m0 codes [n, k / 128]."""
    blocks = x.float().reshape(x.size(0), -1, GROUP)
    raw = blocks.abs().amax(-1, keepdim=True).clamp_min(floor) * torch.tensor(1 / 448, dtype=torch.float32)
    bits = raw.view(torch.int32)
    code = ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).int()
    values = (blocks.double() / torch.exp2(code.double() - 127)).clamp(-448, 448).to(E4M3)
    return values.reshape(x.shape).view(torch.uint8), code.squeeze(-1).to(torch.uint8)


def quantised(x: Tensor, floor: float) -> Tensor:
    """bf16-exact rows quantised as `e4m3_blocks` quantises them, returned dequantised in fp64."""
    codes, scales = e4m3_blocks(x, floor)
    return codes.view(E4M3).double() * torch.exp2(scales.double() - 127).repeat_interleave(GROUP, dim=-1)


def oracle(shape: Shape, bank: Bank, f: Frame) -> Tensor:
    """The routed sum in fp64 [rows, hidden], each slot rounded where its model's reference rounds it, its down product
    to bf16 among them, and the slots summed in fp64."""
    recipe = shape.recipe
    x = f.values.double() * torch.exp2(f.scales.view(torch.uint8).double() - 127).repeat_interleave(GROUP, dim=-1)
    out = torch.zeros(f.values.size(0), shape.hidden, dtype=torch.float64, device=CUDA)
    for expert in f.ids.unique().tolist():
        rows, picks = torch.where(f.ids == expert)
        both = x[rows] @ dequant_fp4(bank.w13[expert], bank.w13_scale[expert]).T
        gate, up = bf16(both[:, : shape.inter]), bf16(both[:, shape.inter :])
        weight = f.weights[rows, picks, None].double()
        if recipe.bf16_chain:
            hidden = bf16(bf16(F.silu(gate)) * up)
        else:
            up = up.clamp(-recipe.swiglu_limit, recipe.swiglu_limit)
            hidden = bf16(F.silu(gate.clamp(max=recipe.swiglu_limit)) * up * weight)
        y = bf16(quantised(hidden, recipe.amax_floor) @ dequant_fp4(bank.w2[expert], bank.w2_scale[expert]).T)
        out.index_add_(0, rows, y if recipe.weight_in_fc1 else y * weight)
    return out


def reference(shape: Shape, bank: Bank, f: Frame) -> Tensor:
    """The model's reference: DeepSeek's chain on the GPU one position at a time for V4, the torch arm on the CPU for
    MiMo, each row's slots summed in fp32 in ascending expert id."""
    if shape.recipe.weight_in_fc1:
        return _v4_one_position(shape, bank, f)
    return _mimo_torch_arm(shape, bank, f)


def _v4_one_position(shape: Shape, bank: Bank, f: Frame) -> Tensor:
    """Each V4 row's slots by DeepSeek's fp4 GEMM and quantiser and the engine's SwiGLU, one position at a time, their
    bf16 down products summed in fp32 in ascending expert id."""
    w13, w2 = bank.w13.view(torch.float4_e2m1fn_x2), bank.w2.view(torch.float4_e2m1fn_x2)
    out = torch.zeros(f.values.size(0), shape.hidden, dtype=torch.float32, device=CUDA)
    for row in range(f.values.size(0)):
        one = slice(row, row + 1)
        for pick in torch.argsort(f.ids[row]).tolist():
            expert = int(f.ids[row, pick])
            both = tilelang_v4.fp4_gemm(f.values[one], f.scales[one], w13[expert], bank.w13_scale[expert].view(E8M0))
            gate, up = both[:, : shape.inter].float(), both[:, shape.inter :].float()
            hidden = swiglu(gate, up, f.weights[one, pick, None], shape.recipe.swiglu_limit)
            hv, hs = tilelang_v4.fp8_quant(hidden.to(torch.bfloat16), GROUP, round_scale=True, scale_dtype=E8M0)
            out[row] += tilelang_v4.fp4_gemm(hv, hs, w2[expert], bank.w2_scale[expert].view(E8M0))[0].float()
    return out


def _mimo_torch_arm(shape: Shape, bank: Bank, f: Frame) -> Tensor:
    """MiMo's routed sum by the torch arm on the CPU in fp32: each expert's rows through its dequantised GEMMs, gate
    and up, silu(gate) and its product with up rounded to bf16, the product quantised, the down product to bf16, then
    each slot times its fp32 weight, added in ascending expert id, and the sum to bf16."""
    scales = torch.exp2(f.scales.view(torch.uint8).double() - 127).repeat_interleave(GROUP, dim=-1)
    x = (f.values.double() * scales).float().cpu()
    ids, weights = f.ids.cpu(), f.weights.cpu()
    out = torch.zeros(x.size(0), shape.hidden, dtype=torch.float32)
    for expert in sorted(ids.unique().tolist()):
        rows, picks = torch.where(ids == expert)
        w13 = dequant_fp4(bank.w13[expert].cpu(), bank.w13_scale[expert].cpu()).float()
        both = (x[rows] @ w13.T).to(torch.bfloat16)
        hidden = F.silu(both[:, : shape.inter]) * both[:, shape.inter :]
        q = quantised(hidden, shape.recipe.amax_floor).float()
        w2 = dequant_fp4(bank.w2[expert].cpu(), bank.w2_scale[expert].cpu()).float()
        out.index_add_(0, rows, (q @ w2.T).to(torch.bfloat16).float() * weights[rows, picks, None])
    return out.to(torch.bfloat16)


def outside_margin(out: Tensor, ref: Tensor, truth: Tensor) -> str | None:
    """None when each row of `out` errs against `truth` by at most MARGIN times `ref`'s row, both floored at FLOOR_ULPS
    bf16 ulps of the row's largest oracle value; otherwise the first row past it, or a non-finite reference, against
    which every error would pass."""
    if not bool(torch.isfinite(ref).all()):
        return "the reference holds a non-finite value"
    top = truth.abs().amax(-1).clamp_min(torch.finfo(torch.bfloat16).tiny)
    floor = FLOOR_ULPS * torch.exp2(torch.floor(torch.log2(top))) * torch.finfo(torch.bfloat16).eps
    error = torch.maximum((out.double() - truth).abs().amax(-1), floor)
    own = torch.maximum((ref.double().to(truth.device) - truth).abs().amax(-1), floor)
    past = (error > MARGIN * own).nonzero().flatten()
    if past.numel() == 0:
        return None
    row = int(past[0])
    return f"{past.numel()} rows past {MARGIN} times the reference; row {row}: {error[row]:.3e} against {own[row]:.3e}"


def counters_left(bank: FusedBank) -> int:
    """The fixup counters' total, zero after every call whose fixups all fired."""
    return int(bank.block_counters.abs().sum() + bank.tile_counters.abs().sum())


def poison(space: Workspace) -> None:
    """Every buffer a call writes set to NaN, 0xFF in the e4m3 and e8m0 codes, so a write a call skips or a read
    before another launch's write lands shows in its output."""
    for buffer in (space.products, space.slot_out, space.out):
        buffer.fill_(float("nan"))
    space.down_act.fill_(255)
    space.down_scale.fill_(255)


def call(f: Frame, bank: Bank, *, pdl: bool = True) -> Tensor:
    """The kernel's routed sum of `f` on the bank's workspace, a view the next call overwrites."""
    return fused_experts.routed_sum(f.values, f.scales, f.ids, f.weights, bank.fused, bank.space, pdl=pdl)


@pytest.mark.assertion("ROUTED-2")
@pytest.mark.parametrize(
    ("rows", "case"),
    [
        (1, "distinct"),
        (4, "distinct"),
        (6, "distinct"),
        (8, "distinct"),
        (32, "distinct"),
        (6, "same"),
        (33, "same"),
        (2, "disjoint"),
        (128, "distinct"),
    ],
    ids=["W1", "W4", "W6", "W8", "W32", "T=k at 6", "T=k at 33, two chunks", "no shared expert", "W128"],
)
def test_routed_sum_within_gate_and_margin(model: tuple[Shape, Bank], rows: int, case: str) -> None:
    """The routed sum is within the kernel gate of the fp64 oracle and each row within 4 times the error of the model's
    reference one position at a time; a wrong rounding place, recipe, scale selector or a column block or chunk edge
    fails one or both. MARGIN-1 runs at the decode and verify widths (1 to 32), where the reference one position at a
    time costs seconds."""
    shape, bank = model
    f = frame(shape, rows, case, seed=rows)
    out = call(f, bank)
    truth = oracle(shape, bank, f)
    assert outside_gate(out.double(), truth) is None
    if rows <= 32 and case == "distinct":
        assert outside_margin(out, reference(shape, bank, f), truth) is None


@pytest.mark.assertion("ROUTED-3")
def test_calls_repeat_their_bits_and_leave_counters_zero(model: tuple[Shape, Bank]) -> None:
    """Each call gives its first call's bits after calls at other widths and touched sets in between (T of k, the
    design's wide T on the fewest rows that touch it, 6 on V4 and MiMo, and all 48 experts on 41 rows), with every
    buffer it writes set to NaN before it, a finite output and every fixup counter back at zero after each call; a
    counter left above zero misfires the next call's fixups, a fixup that never fires leaves its counter up, and a
    write skipped or a read before this call's write lands takes the NaN. The wide and whole-bank frames touch the T
    they name."""
    shape, bank = model
    frames = {
        name: frame(shape, rows, case, seed)
        for seed, (name, rows, case) in enumerate(
            [
                ("W1", 1, "distinct"),
                ("W6", 6, "distinct"),
                ("W32", 32, "distinct"),
                ("T=k", 6, "same"),
                ("wide", -(-shape.wide // shape.picks), "wide"),
                ("bank", 41, "bank"),
            ]
        )
    }
    # why: T of 33 or more among 48 ids always holds one at or past 32, the scan's step
    wide, whole = frames["wide"].ids.unique().numel(), frames["bank"].ids.unique().numel()
    assert (wide, whole) == (shape.wide, BANK_EXPERTS)
    first: dict[str, Tensor] = {}
    for name in ["W1", "W6", "W32", "T=k", "wide", "T=k", "bank", "W1", "wide", "W32", "bank", "W6"]:
        poison(bank.space)
        out = call(frames[name], bank)
        assert (counters_left(bank.fused), bool(torch.isfinite(out).all())) == (0, True), name
        if name in first:
            assert first_difference(out, first[name]) is None, name
        else:
            first[name] = out.clone()


@pytest.mark.assertion("ROUTED-3")
@pytest.mark.parametrize(
    ("rows", "kept"),
    [(6, 0), (6, 3), (33, 0), (33, 16)],
    ids=["6 rows keep 0", "6 rows keep 0..3", "33 rows keep 0", "33 rows keep 0..16"],
)
def test_earlier_rows_keep_bits_when_later_rows_change(model: tuple[Shape, Bank], rows: int, kept: int) -> None:
    """Rows 0 to `kept` keep their bits when every later row's input, picks and weights change; at 33 rows the later
    rows take row 0's experts, so they join its experts and push each across several 8-slot chunks. A split, order or
    chunk that follows the touched set or the frame fails it."""
    shape, bank = model
    base = frame(shape, rows, "distinct", seed=40)
    later = frame(shape, rows, "distinct", seed=41)
    tail = slice(kept + 1, None)
    ids = base.ids.clone()
    ids[tail] = base.ids[0] if rows > 32 else later.ids[tail]
    changed = Frame(
        values=torch.cat((base.values[: kept + 1], later.values[tail])),
        scales=torch.cat((base.scales[: kept + 1], later.scales[tail])),
        ids=ids.contiguous(),
        weights=torch.cat((base.weights[: kept + 1], later.weights[tail])),
    )
    first = call(base, bank).clone()
    poison(bank.space)
    second = call(changed, bank)
    assert first_difference(second[: kept + 1], first[: kept + 1]) is None


@pytest.mark.assertion("ROUTED-3")
@pytest.mark.parametrize("rows", [1, 6, 32], ids=["W1", "W6", "W32"])
@pytest.mark.parametrize("pdl", [True, False], ids=["pdl on", "pdl off"])
def test_graph_replay_gives_eager_bits(model: tuple[Shape, Bank], rows: int, pdl: bool) -> None:
    """A CUDA graph of a call, with fc2 by programmatic dependent launch or after fc1 ends, replays the eager call's
    bits twice and then, with another frame's operands copied into its inputs, that frame's eager bits, each replay
    after every buffer it writes is set to NaN; fc2 reading fc1's products before they land, or a replay keeping an
    earlier replay's values, would differ."""
    shape, bank = model
    f, g = frame(shape, rows, "distinct", seed=50), frame(shape, rows, "distinct", seed=51)
    eager_f, eager_g = call(f, bank, pdl=pdl).clone(), call(g, bank, pdl=pdl).clone()
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        call(f, bank, pdl=pdl)
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = call(f, bank, pdl=pdl)
    replays = []
    for operands in (f, f, g):
        for into, source in zip(
            (f.values, f.scales, f.ids, f.weights),
            (operands.values, operands.scales, operands.ids, operands.weights),
            strict=True,
        ):
            into.copy_(source)
        poison(bank.space)
        graph.replay()
        torch.cuda.synchronize()
        replays.append(captured.clone())
    assert [first_difference(r, e) for r, e in zip(replays, (eager_f, eager_f, eager_g), strict=True)] == [None] * 3


# why: the prompt chunks V4 Flash and V4 Pro serve on MegaMoE that its bake-off measured, each a workspace of its rows
CHUNKS: Final = (32, 128)
V4_CONFIGS: Final = {"flash": FLASH_0731, "pro": PRO_0813}


@dataclass(frozen=True, slots=True, kw_only=True)
class Wide:
    """MegaMoE on a model's random bank: the bank as MegaMoE reads it and a workspace for each of CHUNKS, under the
    knob set the model serves at that chunk."""

    experts: megamoe.Bank
    spaces: dict[int, megamoe.Workspace]


@pytest.fixture(scope="module", params=list(V4_CONFIGS), ids=list(V4_CONFIGS))
def wide_model(request: pytest.FixtureRequest) -> tuple[Shape, Bank, Wide]:
    """V4 Flash's or V4 Pro's shape, a random bank of BANK_EXPERTS experts at it, and MegaMoE bound on the bank at
    each of CHUNKS."""
    shape, config = SHAPES[request.param], V4_CONFIGS[request.param]
    bank = random_bank(shape)
    layer = megamoe.Shape(
        experts=BANK_EXPERTS,
        hidden=shape.hidden,
        inter=shape.inter,
        picks=shape.picks,
        swiglu_limit=shape.recipe.swiglu_limit,
    )
    spaces = {}
    for rows in CHUNKS:
        megamoe.bind(layer, rows, CUDA, layer=0)
        spaces[rows] = megamoe.workspace(layer, megamoe_knobs(config, rows), rows, CUDA)
    return shape, bank, Wide(experts=megamoe.bank(bank.fused), spaces=spaces)


def bf16_rows(f: Frame) -> Tensor:
    """The frame's rows in bf16: its e4m3 values times their power-of-two scales, which bf16 holds exactly."""
    scales = torch.exp2(f.scales.view(torch.uint8).float() - 127).repeat_interleave(GROUP, dim=-1)
    return (f.values.float() * scales).to(torch.bfloat16)


def mega_call(x: Tensor, f: Frame, wide: Wide) -> Tensor:
    """MegaMoE's routed sum of the bf16 rows `x` under `f`'s picks and weights, on the narrowest workspace that holds
    them, a view the next call on that workspace overwrites."""
    chunk = next(chunk for chunk in CHUNKS if x.size(0) <= chunk)
    return megamoe.routed_sum(x, f.weights, f.ids, wide.experts, wide.spaces[chunk])


@pytest.mark.assertion("ROUTED-6")
@pytest.mark.parametrize(
    ("rows", "case"),
    [
        (1, "distinct"),
        (4, "distinct"),
        (6, "distinct"),
        (32, "distinct"),
        (32, "same"),
        (2, "disjoint"),
        (128, "distinct"),
    ],
    ids=["W1", "W4", "W6", "W32", "T=k at 32", "no shared expert", "W128"],
)
def test_megamoe_routed_sum_within_gate_and_margin(wide_model: tuple[Shape, Bank, Wide], rows: int, case: str) -> None:
    """MegaMoE's routed sum is within the kernel gate of the fp64 oracle and each row within 4 times the error of the
    model's reference one position at a time, the fused kernel's bars (ROUTED-2), at the decode, verify and prompt
    chunk widths; a wrong rounding place, a misread bank or a knob set that drops a slot fails one or both. MARGIN-1
    runs at every width of distinct picks, 128 rows included, since V4 serves MegaMoE at 128-row chunks."""
    shape, bank, wide = wide_model
    f = frame(shape, rows, case, seed=rows)
    out = mega_call(bf16_rows(f), f, wide)
    truth = oracle(shape, bank, f)
    assert outside_gate(out.double(), truth) is None
    if case == "distinct":
        assert outside_margin(out, reference(shape, bank, f), truth) is None


@pytest.mark.assertion("ROUTED-7")
def test_megamoe_calls_repeat_their_bits(wide_model: tuple[Shape, Bank, Wide]) -> None:
    """Each MegaMoE call gives its first call's bits after calls at other widths, buckets and touched sets in between,
    on both workspaces: 32 and 128 rows over distinct picks, over one set of 6 experts and over all 48, and 1, 4 and 6
    rows in the 32-row workspace's smaller buckets, with each workspace's output set to NaN before each call and a
    finite output after; a row K3 skips, or a sum whose order follows the ready queues' timing, shows as NaN or other
    bits."""
    shape, _, wide = wide_model
    cases = {
        "W1": (1, "distinct"),
        "W4": (4, "distinct"),
        "W6": (6, "distinct"),
        "W32": (32, "distinct"),
        "T=k at 32": (32, "same"),
        "bank at 32": (32, "bank"),
        "W128": (128, "distinct"),
        "bank at 128": (128, "bank"),
    }
    frames = {name: frame(shape, rows, case, seed) for seed, (name, (rows, case)) in enumerate(cases.items())}
    first: dict[str, Tensor] = {}
    order = ["W32", "W128", "W1", "W6", "T=k at 32", "W4", "bank at 128", "W32", "bank at 32", "W6", "W1", "W128"]
    for name in [*order, "W4", "T=k at 32", "bank at 32", "bank at 128"]:
        for space in wide.spaces.values():
            space.out.fill_(float("nan"))
        f = frames[name]
        out = mega_call(bf16_rows(f), f, wide)
        assert bool(torch.isfinite(out).all()), name
        if name in first:
            assert first_difference(out, first[name]) is None, name
        else:
            first[name] = out.clone()


@pytest.mark.assertion("ROUTED-7")
@pytest.mark.parametrize(
    ("rows", "kept"),
    [(4, 0), (6, 0), (6, 3), (32, 0), (32, 16), (128, 0), (128, 64)],
    ids=[
        "4 rows keep 0",
        "6 rows keep 0",
        "6 rows keep 0..3",
        "32 rows keep 0",
        "32 rows keep 0..16",
        "128 rows keep 0",
        "128 rows keep 0..64",
    ],
)
def test_megamoe_earlier_rows_keep_bits_when_later_rows_change(
    wide_model: tuple[Shape, Bank, Wide], rows: int, kept: int
) -> None:
    """Rows 0 to `kept` keep their bits when every later row's input and weights change and every later row takes
    row 0's experts, so each of row 0's experts gains rows and its tiles and ready queues change. A split, order or
    schedule that follows the frame's other rows fails it."""
    shape, _, wide = wide_model
    base = frame(shape, rows, "distinct", seed=40)
    later = frame(shape, rows, "distinct", seed=41)
    tail = slice(kept + 1, None)
    ids = base.ids.clone()
    ids[tail] = base.ids[0]
    changed = Frame(
        values=torch.cat((base.values[: kept + 1], later.values[tail])),
        scales=torch.cat((base.scales[: kept + 1], later.scales[tail])),
        ids=ids.contiguous(),
        weights=torch.cat((base.weights[: kept + 1], later.weights[tail])),
    )
    first = mega_call(bf16_rows(base), base, wide).clone()
    for space in wide.spaces.values():
        space.out.fill_(float("nan"))
    second = mega_call(bf16_rows(changed), changed, wide)
    assert first_difference(second[: kept + 1], first[: kept + 1]) is None


@pytest.mark.assertion("ROUTED-7")
@pytest.mark.parametrize("rows", CHUNKS, ids=["W32", "W128"])
def test_megamoe_graph_replay_gives_eager_bits(wide_model: tuple[Shape, Bank, Wide], rows: int) -> None:
    """A CUDA graph of a MegaMoE call, the staging and MegaMoE's own graph as a child, captured after an eager call
    built that graph, replays the eager call's bits twice and then, with another frame's operands copied into its
    inputs, that frame's eager bits, each replay after the output is set to NaN; a replay that kept the capture's
    staged rows or an earlier replay's sums would differ."""
    shape, _, wide = wide_model
    f, g = frame(shape, rows, "distinct", seed=50), frame(shape, rows, "distinct", seed=51)
    x = bf16_rows(f)
    eager_f, eager_g = mega_call(x, f, wide).clone(), mega_call(bf16_rows(g), g, wide).clone()
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        mega_call(x, f, wide)
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = mega_call(x, f, wide)
    replays = []
    for operands in (f, f, g):
        for into, source in zip(
            (x, f.ids, f.weights), (bf16_rows(operands), operands.ids, operands.weights), strict=True
        ):
            into.copy_(source)
        wide.spaces[rows].out.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        replays.append(captured.clone())
    assert [first_difference(r, e) for r, e in zip(replays, (eager_f, eager_f, eager_g), strict=True)] == [None] * 3


def probe(shape: Shape) -> tuple[Bank, Frame]:
    """A 2-expert bank at the shape, whose expert 1 has positive gate codes under scales 2^7 to 2^9, any up code under
    2^-7 to 2^-5 and one nonzero w2 code a row (row h at column h mod inter) under 2^-3 to 2^-1, all scales drawn
    a row and a 32 block; and its frame of `hidden` rows, row r one 1.0 at K position r under an activation scale of
    2^-1 to 2^1 drawn a row and a 128 block, one pick of expert 1 at weight 0.5. Then every gate value is at least 32,
    where fp32's silu(g) = g / (1 + exp(-g)) is g, every gate, up and SwiGLU value has at most 4 significant bits, a
    128 block's products lie within 2,304 times of each other, so each takes an e4m3 code exactly, and each down
    product is one e4m3 value times one e2m1 value."""
    generator = torch.Generator(device=CUDA).manual_seed(11)
    hidden, inter = shape.hidden, shape.inter

    def codes(values: tuple[int, ...], *size: int) -> Tensor:
        pick = torch.randint(0, len(values), size, device=CUDA, generator=generator)
        return torch.tensor(values, dtype=torch.uint8, device=CUDA)[pick]

    def packed(nibbles: Tensor) -> Tensor:
        return nibbles[..., 0::2] | (nibbles[..., 1::2] << 4)

    nonzero = (*range(1, 8), *range(9, 16))
    diagonal = torch.arange(hidden, device=CUDA)
    w2_nibbles = torch.zeros(hidden, inter, dtype=torch.uint8, device=CUDA)
    w2_nibbles[diagonal, diagonal % inter] = codes(nonzero, hidden)
    w13 = torch.stack(
        (
            packed(codes(tuple(range(16)), 2 * inter, hidden)),
            torch.cat(
                (packed(codes(tuple(range(1, 8)), inter, hidden)), packed(codes(tuple(range(16)), inter, hidden)))
            ),
        )
    )
    w13_scale = torch.stack(
        (
            codes((127,), 2 * inter, hidden // 32),
            torch.cat((codes((134, 135, 136), inter, hidden // 32), codes((120, 121, 122), inter, hidden // 32))),
        )
    )
    w2 = torch.stack((packed(codes(tuple(range(16)), hidden, inter)), packed(w2_nibbles)))
    w2_scale = codes((124, 125, 126), 2, hidden, inter // 32)
    fused = fused_experts.megamoe_layout(w13.clone(), w13_scale.clone(), w2.clone(), w2_scale.clone())
    recipe = replace(shape.recipe, swiglu_limit=0.0)
    space = fused_experts.workspace(fused, recipe, hidden, 1)
    bank = Bank(w13=w13, w13_scale=w13_scale, w2=w2, w2_scale=w2_scale, fused=fused, space=space)
    values = torch.zeros(hidden, hidden, dtype=torch.uint8, device=CUDA)
    # why: 0x38 is e4m3's 1.0
    values[diagonal, diagonal] = 0x38
    one_hot = Frame(
        values=values.view(E4M3),
        scales=codes((126, 127, 128), hidden, hidden // GROUP).view(E8M0),
        ids=torch.ones(hidden, 1, dtype=torch.int32, device=CUDA),
        weights=torch.full((hidden, 1), 0.5, device=CUDA),
    )
    return bank, one_hot


@pytest.mark.assertion("ROUTED-4")
def test_every_intermediate_is_exact_where_every_product_is(model: tuple[Shape, Bank]) -> None:
    """On the probe's bank and frame at the model's width and expert width, fc1's SwiGLU products, their e4m3 codes and
    scale codes, each slot's down product and the routed sum each equal their fp64 values bit for bit; a wrong lane,
    byte, nibble, gate and up interleave, expert offset or scale selector of either GEMM, the bank's layout or the
    activations reads another code or exponent and fails one of them."""
    shape, _ = model
    bank, f = probe(shape)
    poison(bank.space)
    out = call(f, bank)
    rows, inter, space = shape.hidden, shape.inter, bank.space
    diagonal = torch.arange(rows, device=CUDA)
    activation = torch.exp2(f.scales.view(torch.uint8).double() - 127)[diagonal, diagonal // GROUP]
    # why: an MMA's sum starts at +0, so a zero product comes out +0 whatever its sign
    gate = dequant_fp4(bank.w13[1, :inter], bank.w13_scale[1, :inter]).T * activation[:, None] + 0.0
    up = dequant_fp4(bank.w13[1, inter:], bank.w13_scale[1, inter:]).T * activation[:, None] + 0.0
    products = gate * up * (0.5 if shape.recipe.weight_in_fc1 else 1.0)
    codes, scales = e4m3_blocks(products, shape.recipe.amax_floor)
    columns = diagonal % inter
    w2 = dequant_fp4(bank.w2[1], bank.w2_scale[1])[diagonal, columns]
    down = quantised(products, shape.recipe.amax_floor)[:, columns] * w2 + 0.0
    expected = down if shape.recipe.weight_in_fc1 else bf16(down * 0.5)
    assert [
        first_difference(space.products[:rows], products.to(torch.bfloat16)),
        first_difference(space.down_act[:rows], codes),
        first_difference(space.down_scale[: rows * inter // GROUP].view(rows, -1), scales),
        first_difference(space.slot_out[:rows], down.to(torch.bfloat16)),
        first_difference(out, expected.to(shape.recipe.out_dtype)),
    ] == [None] * 5


@functools.cache
def partials() -> ModuleType:
    """The probe (`fused_experts_partials.cu`) built after the kernel's source in one translation unit as its own
    extension, in a build folder checked as the kernel's is."""
    check_build_folder(build_folder(PARTIALS_EXTENSION))
    # why: `load_inline` returns the module when `is_python_module` is True, its default
    return cast(
        "ModuleType",
        cpp_extension.load_inline(
            name=PARTIALS_EXTENSION,
            cpp_sources=PARTIALS_DECLARATION,
            cuda_sources=fused_experts.SOURCE.read_text() + "\n" + PARTIALS.read_text(),
            functions=["block_partials"],
            extra_cuda_cflags=list(fused_experts.CUDA_FLAGS),
            verbose=False,
        ),
    )


def probe_activations(draw: str, generator: torch.Generator) -> tuple[Tensor, Tensor]:
    """8 rows of 256 K as e4m3 bytes with their e8m0 codes [8, 2]: normal bf16 rows quantised as a frame's are
    (`quantised rows`), or every byte but e4m3's two NaN codes at random under codes of PROBE_ACT_CODES (`every e4m3
    code`)."""
    if draw == "quantised rows":
        x = torch.randn(PROBE_SLOTS, PROBE_K, dtype=torch.bfloat16, device=CUDA, generator=generator)
        values, scales = tilelang_v4.fp8_quant(x, GROUP, round_scale=True, scale_dtype=E8M0)
        return values.view(torch.uint8).contiguous(), scales.view(torch.uint8).contiguous()
    raw = torch.randint(0, 254, (PROBE_SLOTS, PROBE_K), dtype=torch.uint8, device=CUDA, generator=generator)
    shape = (PROBE_SLOTS, PROBE_K // GROUP)
    codes = torch.randint(*PROBE_ACT_CODES, shape, dtype=torch.uint8, device=CUDA, generator=generator)
    return raw + (raw >= E4M3_NAN).to(torch.uint8), codes


def kernel_partials(w2: Tensor, w2_scale: Tensor, act: Tensor, act_scale: Tensor) -> Tensor:
    """Each 32 block's partial [blocks, n, 8] by the probe, from w2 [n, 128] and its scales [n, 8] in the checkpoint's
    layout, the scales put in MegaMoE's atoms, and act [8, 256] with its codes [8, 2] in word-padded storage. Lane
    4g + t holds the m16n8 fp32 fragment's rows g and g + 8 at columns 2t and 2t + 1, as `store_unit` reads it."""
    codes = torch.empty(act_scale.numel() + fused_experts.WORD_PAD, dtype=torch.uint8, device=CUDA)
    codes = codes[: act_scale.numel()].copy_(act_scale.flatten())
    raw = partials().block_partials(w2[None], fused_experts.blocked_scales(w2_scale)[None], act, codes)
    lane, value = torch.arange(32, device=CUDA)[:, None], torch.arange(4, device=CUDA)
    tiles = torch.empty(*raw.shape[:2], 16, 8, dtype=torch.float32, device=CUDA)
    tiles[:, :, lane // 4 + 8 * (value // 2), 2 * (lane % 4) + value % 2] = raw
    return tiles.transpose(0, 1).reshape(raw.size(1), -1, 8)


def deepseek_partials(w2: Tensor, w2_scale: Tensor, act: Tensor, act_scale: Tensor) -> Tensor:
    """Each 32 block's partial [blocks, n, 8] as DeepSeek's fp4_gemm computes it, the e4m3 x e4m3 MMA's sum from zero
    times the activation's scale and then the weight's in fp32: its kernel with an fp32 output, on the activations
    with every other block set to zero, whose partials add +0."""
    n, blocks = w2.size(0), PROBE_K // 32
    gemm = deepseek.fp4_gemm_kernel(n, PROBE_K, out_dtype=deepseek.FP32, scale_dtype=deepseek.FE8M0)
    out = torch.empty(blocks, PROBE_SLOTS, n, dtype=torch.float32, device=CUDA)
    for block in range(blocks):
        alone = torch.zeros_like(act)
        alone[:, 32 * block : 32 * (block + 1)] = act[:, 32 * block : 32 * (block + 1)]
        gemm(alone.view(E4M3), w2.view(torch.float4_e2m1fn_x2), out[block], act_scale.view(E8M0), w2_scale.view(E8M0))
    return out.transpose(1, 2)


def exact_partials(w2: Tensor, w2_scale: Tensor, act: Tensor, act_scale: Tensor) -> Tensor:
    """Each 32 block's partial [blocks, n, 8] in fp64, the sum of its 32 products of the dequantised e2m1 weights and
    e4m3 activations, each under its scale. It is exact: the products are multiples of 2^-10 under 6 x 448 before the
    scales, which are powers of two, so a block's sum needs at most 27 of fp64's 53 bits in any order."""
    blocks = PROBE_K // 32
    weights = dequant_fp4(w2, w2_scale).view(-1, blocks, 32)
    scales = torch.exp2(act_scale.double() - 127).repeat_interleave(GROUP, dim=-1)
    activations = (act.view(E4M3).double() * scales).view(PROBE_SLOTS, blocks, 32)
    return torch.einsum("nbk,sbk->bns", weights, activations)


def slot_rows(partials: Tensor) -> Tensor:
    """Block partials [blocks, n, 8] as one row a block and activation row, over the weight rows, [blocks * 8, n]."""
    return partials.transpose(1, 2).flatten(0, 1).cpu()


@pytest.mark.assertion("ROUTED-5")
@pytest.mark.parametrize("draw", ["quantised rows", "every e4m3 code"], ids=["quantised rows", "every e4m3 code"])
def test_block_partials_are_within_the_error_margins_of_their_exact_sums(draw: str) -> None:
    """Each random 32 block's partial of the kernel's block-scaled MMA, through fc2's own stage copies, B scale read
    and block sum, is within MARGIN-1 of the block's exact sum in fp64, each block and activation row's partials over
    the 512 weight rows erring by at most 4 times DeepSeek's fp4_gemm's own, the e4m3 x e4m3 MMA's sum times both
    scales in fp32, and within KERNEL-1's gate of DeepSeek's, over every e2m1 code and weight scales 2^-10 to 2^-4,
    with quantised activation rows and with every finite e4m3 code. Both errors are floored at 4 ulps of fp32, not the
    routed sum's half bf16 ulp, which can't see a few fp32 ulps in a block's partial. A scale read for the wrong block
    moves a row past them."""
    generator = torch.Generator(device=CUDA).manual_seed(13)
    w2 = torch.randint(0, 256, (PROBE_ROWS, PROBE_K // 2), dtype=torch.uint8, device=CUDA, generator=generator)
    scale_shape = (PROBE_ROWS, PROBE_K // 32)
    w2_scale = torch.randint(*SCALE_CODES, scale_shape, dtype=torch.uint8, device=CUDA, generator=generator)
    act, act_scale = probe_activations(draw, generator)
    ours = kernel_partials(w2, w2_scale, act, act_scale)
    theirs = deepseek_partials(w2, w2_scale, act, act_scale)
    exact = exact_partials(w2, w2_scale, act, act_scale)
    assert outside_margins(slot_rows(ours), slot_rows(theirs), slot_rows(exact)) is None
