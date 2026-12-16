"""The routed experts of one mixture-of-experts layer on sm_120 in two fused launches (`fused_experts.cu`): fc1, the
gate and up GEMM with each slot's SwiGLU and the quantisation of its products, then fc2, the down GEMM and each row's
sum over its slots in ascending expert id. Every value rounds where its model's reference rounds it, and the model's
recipe (`Recipe`) is data, so the kernel never branches on a model.

Precedent: DeepSeek's `model.py` and `kernel.py`, Xiaomi's `modeling_mimo_v2.py`, the PTX ISA's block-scaled `mma` and
CUTLASS's SM120 atoms, which the kernel is written from. A call is memory-bound, so its floor is the touched experts'
fp4 codes and e8m0 scales read at the card's linear read rate; each slot's SwiGLU and quantisation and each row's sum
run inside the two GEMM launches, since launches of their own would add time above that floor. The bank layout is
MegaMoE's, FlashInfer 0.7.3's `transform_prequantized_weights` (`moe_ep/kernel_src/sm120/split_cutedsl_megakernel/shim/
weights.py:50-135`, github.com/flashinfer-ai/flashinfer, Apache-2.0): w13's rows interleaved 8 gate rows then 8 up
rows (`interleave_gate_up_8`) and each expert's e8m0 scales in 512-byte atoms (`to_blocked`). Changed from FlashInfer:
`megamoe_layout` rewrites a bank in place one expert at a time, so the temporary is one expert where FlashInfer's
function allocates the layer, and the fp4 codes keep the checkpoint's row-major bytes.

A stage reads 16 weight rows by 256 K, one 128-byte line a row, by 16-byte `cp.async` copies: on the RTX PRO 6000
reading half a line a row streams about 1.1 TB/s at V4 Flash's touched experts against 1.53 TB/s for whole lines, the
card's rate for a linear read of the same bytes. A shape whose K is an odd multiple of 128 takes half-line stages. B,
the slots' activations, rides the same `cp.async` pipeline, since a load issued apart returns behind the SM's queued
weight copies; so a unit takes 8 slots, one MMA's columns, and the ring 2 stages of 4,480 bytes a warp.

A call writes its intermediates and its routed sum into a `Workspace` a stage allocates once for its widest frame and
its layers share (`SharedWorkspace`), so a CUDA graph replays at fixed addresses. A call on a served model's shapes
with int32 ids and fp32 weights allocates nothing; scales that aren't whole aligned words (the tiny checkpoints' rows
of 2 codes) and other dtypes are copied, and a frame wider than the workspace is refused.

Every routed-expert layer of DeepSeek V4 and MiMo-V2 on a CUDA stage runs it, at every width; a CPU stage keeps
DeepSeek's GEMM. `bind` refuses a device other than sm_120, a width or expert width that isn't a multiple
of 128, more than 8 picks a row and a frame whose grouping leaves no room for the ring, and nothing else computes a
layer it refuses. The extension compiles with torch's `load_inline` when a stage binds it, which needs nvcc and ninja
on the process's `PATH`; torch loads it from a build folder no other local user can write
(`routed_experts_checks.check_build_folder`).
"""

import functools
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Final, cast

import torch
from torch import Tensor
from torch.utils import cpp_extension

from pluralis.engine.kernels.binding import KernelBinding, KernelMismatchError
from pluralis.engine.kernels.routed_experts_checks import build_folder, check_build_folder

SOURCE: Final = Path(__file__).with_suffix(".cu")
EXTENSION: Final = "fused_experts"
OPERATOR: Final = "routed_experts"
KERNEL: Final = "fused_experts.gemm_kernel"
# why: the RTX PRO 6000's architecture, sm_120, whose block-scaled MMA the kernel issues
ARCH: Final = (12, 0)
# why: the activations' quantisation group and the scale atom's K group, so a width and an expert width are multiples
GROUP: Final = 128
# why: the kernel's sum over a row's slots holds at most 8 picks, MiMo's; V4 picks 6
MAX_PICKS: Final = 8
# why: a 128-byte line of fp4 codes, the K a stage reads of each weight row
LINE_K: Final = 256
# why: a slot's index is stored in 16 bits in the grouping each CTA builds
MAX_SLOTS: Final = 2**15 - 1
# why: sm_120's opt-in shared memory a block, 99 KiB, which the ring, the partial sums and the grouping share
MAX_SHARED_BYTES: Final = 101_376
# why: an MMA tile's weight rows, which a fc2 tile's counter counts
TILE_ROWS: Final = 16
# why: e8m0 and e2m1 bytes a scale atom covers: 128 rows by 4 blocks of 32 K
ATOM_ROWS: Final = 128
ATOM_BYTES: Final = 512
INTERLEAVE: Final = 8
# why: the kernel copies e8m0 scale codes by aligned 4-byte words, so a frame's last word reaches up to 3 bytes past
# its last code
WORD_PAD: Final = 3
CUDA_FLAGS: Final = ("-O3", f"-gencode=arch=compute_{ARCH[0]}{ARCH[1]}a,code=sm_{ARCH[0]}{ARCH[1]}a")
DECLARATION: Final = (
    "void run(torch::Tensor act, torch::Tensor act_scale, torch::Tensor ids, torch::Tensor weights, torch::Tensor w13,"
    " torch::Tensor w13_scale, torch::Tensor w2, torch::Tensor w2_scale, torch::Tensor products,"
    " torch::Tensor down_act, torch::Tensor down_scale, torch::Tensor slot_out, torch::Tensor out,"
    " torch::Tensor block_counters, torch::Tensor tile_counters, double swiglu_limit, bool weight_in_fc1,"
    " bool bf16_chain, double amax_floor, int64_t grid, bool pdl);"
)


@dataclass(frozen=True, slots=True, kw_only=True)
class Recipe:
    """Where a model's reference rounds and scales inside its routed experts. `swiglu_limit` clamps up to plus or minus
    it and gate to at most it before the SwiGLU, 0 for none; `weight_in_fc1` scales each slot's SwiGLU product by its
    routing weight in fp32 before the bf16 rounding (V4's `Expert.forward`), and otherwise each slot's bf16 output by
    its fp32 weight before the sum (MiMo's `MiMoV2MoE.moe`); `bf16_chain` rounds silu(gate) to bf16 and its product
    with up to bf16 (MiMo's `MiMoV2MLP`), and otherwise computes the SwiGLU in fp32; `amax_floor` is the quantiser's
    floor on a 128 block's largest magnitude before fc2; `out_dtype` is the routed sum's, fp32 for V4's shared add and
    bf16 for MiMo."""

    swiglu_limit: float
    weight_in_fc1: bool
    bf16_chain: bool
    amax_floor: float
    out_dtype: torch.dtype


@dataclass(frozen=True, slots=True, kw_only=True)
class FusedBank:
    """One layer's routed experts in MegaMoE's layout (`megamoe_layout`), as bytes: `w13` [experts, 2 * inter,
    hidden / 2] and `w2` [experts, hidden, inter / 2] in e2m1, `w13_scale` [experts, 2 * inter * hidden / 32] and
    `w2_scale` [experts, hidden * inter / 32] in e8m0 atoms, with the fixup counters the layer's calls share, zero
    between calls: one a (expert, 128-column block) of fc1 and one a 16-row tile of fc2. Two calls on one bank never
    run at once."""

    w13: Tensor
    w13_scale: Tensor
    w2: Tensor
    w2_scale: Tensor
    block_counters: Tensor
    tile_counters: Tensor

    @property
    def experts(self) -> int:
        """The layer's routed experts."""
        return self.w13.size(0)

    @property
    def hidden(self) -> int:
        """The model's width, fc1's K and fc2's outputs."""
        return self.w2.size(1)

    @property
    def inter(self) -> int:
        """An expert's width, fc1's outputs a half and fc2's K."""
        return self.w13.size(1) // 2


@dataclass(frozen=True, slots=True, kw_only=True)
class Workspace:
    """A stage's buffers for calls of one model's routed experts at frames up to `out`'s rows, and the recipe the
    calls run, whose output dtype `out` has: fc1's SwiGLU products [slots, inter] in bf16, their e4m3 codes
    [slots, inter] and e8m0 scale codes [slots * inter / 128], each slot's down product [slots, hidden] in bf16, and
    each row's routed sum [rows, hidden]. A call writes a prefix of each, slot s being row s / picks's pick s % picks,
    and returns its routed sum as a view of `out` that the next call on the workspace overwrites. The scale codes'
    storage runs `WORD_PAD` bytes past the widest frame's last code. Two calls on one workspace never run at once."""

    recipe: Recipe
    products: Tensor
    down_act: Tensor
    down_scale: Tensor
    slot_out: Tensor
    out: Tensor


def workspace(bank: FusedBank, recipe: Recipe, rows: int, picks: int) -> Workspace:
    """The buffers for calls of up to `rows` rows of `picks` picks on banks of `bank`'s shape and device."""
    slots, inter, hidden, device = rows * picks, bank.inter, bank.hidden, bank.w13.device
    codes = slots * inter // GROUP
    return Workspace(
        recipe=recipe,
        products=torch.empty(slots, inter, dtype=torch.bfloat16, device=device),
        down_act=torch.empty(slots, inter, dtype=torch.uint8, device=device),
        down_scale=torch.empty(codes + WORD_PAD, dtype=torch.uint8, device=device)[:codes],
        slot_out=torch.empty(slots, hidden, dtype=torch.bfloat16, device=device),
        out=torch.empty(rows, hidden, dtype=recipe.out_dtype, device=device),
    )


class SharedWorkspace:
    """The one `Workspace` a stage's layers share, made by the first layer that takes it and the same for every later
    one. A stage runs its layers one call at a time on one stream, as its graphs share one pool, so no two calls on it
    run at once, and the stage holds one workspace for its widest frame where one a layer would hold its bytes once a
    layer: about 13 MB a layer at V4 Flash's 128 rows. A layer of another shape, device, recipe or frame width is
    refused (`KernelMismatchError`), since the first layer's buffers don't fit its calls."""

    def __init__(self) -> None:
        self._space: Workspace | None = None
        self._key: tuple[object, ...] = ()

    def take(self, bank: FusedBank, recipe: Recipe, rows: int, picks: int) -> Workspace:
        """The stage's workspace for calls of up to `rows` rows of `picks` picks on banks of `bank`'s shape, made at
        the first call (`workspace`)."""
        key = (bank.hidden, bank.inter, bank.w13.device, recipe, rows, picks)
        if self._space is None:
            self._space, self._key = workspace(bank, recipe, rows, picks), key
        elif key != self._key:
            detail = f"a layer of {key} can't share the stage's workspace, made for {self._key}"
            raise KernelMismatchError(detail)
        return self._space


def interleave_gate_up(rows: Tensor) -> Tensor:
    """One expert's w13 rows [2 * inter, ...], its gate rows then its up rows, as MegaMoE's alternation: row 16p + i
    is gate row 8p + i and row 16p + 8 + i is up row 8p + i, for i under 8 (`interleave_gate_up_8`)."""
    n = rows.size(0)
    gate, up = rows[: n // 2], rows[n // 2 :]
    rest = rows.shape[1:]
    pairs = (gate.reshape(-1, INTERLEAVE, *rest), up.reshape(-1, INTERLEAVE, *rest))
    return torch.stack(pairs, dim=1).reshape(rows.shape)


def blocked_scales(scale: Tensor) -> Tensor:
    """One expert's e8m0 scales [n, k / 32], as bytes, in MegaMoE's 512-byte atoms, flat [n * k / 32]: the atom of
    128-row block R and 128-K group C at byte 512 * (R * k / 128 + C), row r's 32 block j of the group at byte
    16 * (r % 32) + 4 * ((r % 128) / 32) + j of it (`to_blocked`)."""
    n, blocks = scale.shape
    atoms = scale.reshape(n // ATOM_ROWS, 4, 32, blocks // 4, 4)
    return atoms.permute(0, 3, 2, 1, 4).reshape(-1)


def megamoe_layout(w13: Tensor, w13_scale: Tensor, w2: Tensor, w2_scale: Tensor) -> FusedBank:
    """A layer's bank, each expert's w1 rows then w3 rows in `w13` [experts, 2 * inter, hidden / 2] and its w2 in `w2`
    [experts, hidden, inter / 2] in packed e2m1, with e8m0 scales [experts, rows, k / 32], rewritten in place into
    MegaMoE's layout one expert at a time: w13's rows and their scales interleaved (`interleave_gate_up`) and every
    expert's scales in atoms (`blocked_scales`). The codes of w2 keep their bytes. Returns the bank as bytes with its
    zeroed counters; the four tensors' own views now hold the new layout."""
    experts, rows, _ = w13.shape
    hidden, inter = w2.size(1), rows // 2
    codes13, scale13 = w13.view(torch.uint8), w13_scale.view(torch.uint8)
    scale2 = w2_scale.view(torch.uint8)
    for expert in range(experts):
        codes13[expert] = interleave_gate_up(codes13[expert].clone())
        scale13[expert] = blocked_scales(interleave_gate_up(scale13[expert].clone())).view(scale13[expert].shape)
        scale2[expert] = blocked_scales(scale2[expert].clone()).view(scale2[expert].shape)
    device = w13.device
    return FusedBank(
        w13=codes13,
        w13_scale=scale13.reshape(experts, -1),
        w2=w2.view(torch.uint8),
        w2_scale=scale2.reshape(experts, -1),
        block_counters=torch.zeros(experts * inter // GROUP, dtype=torch.int32, device=device),
        tile_counters=torch.zeros(hidden // TILE_ROWS, dtype=torch.int32, device=device),
    )


def shared_bytes(stage_k: int, stages: int, experts: int, slots: int) -> int:
    """A block's shared memory for a ring of `stages` stages of 16 rows by `stage_k` with their B for 8 warps, the K
    split's partial sums and the grouping of `slots` slots over `experts` experts, the kernel's `shared_bytes`."""
    weights = TILE_ROWS * stage_k // 2 + TILE_ROWS * 4 * (stage_k // GROUP)
    b = stage_k // 32 * 32 * 8 + 32 * 8
    partials = 8 * 32 * 16
    grouping = 4 * (4 + 8) + 4 * (4 * experts + 2) + 2 * slots
    return 8 * stages * (weights + b) + partials + (grouping + 15) // 16 * 16


def refusal(experts: int, hidden: int, inter: int, picks: int, widest: int) -> str | None:
    """Why the kernel can't compute a layer of this shape at frames up to `widest` rows, or None: a width or expert
    width that isn't a multiple of 128, more than 8 picks a row, or a frame whose grouping leaves no room for a
    2-stage ring in a block's shared memory."""
    if hidden % GROUP or inter % GROUP:
        return f"width {hidden} and expert width {inter} must both be multiples of {GROUP}"
    if not 1 <= picks <= MAX_PICKS:
        return f"{picks} picks a row, where the kernel sums at most {MAX_PICKS}"
    slots = widest * picks
    # why: the GEMM whose K is a multiple of 256 takes whole-line stages, the largest ring
    stage_k = LINE_K if hidden % LINE_K == 0 or inter % LINE_K == 0 else GROUP
    if slots > MAX_SLOTS or shared_bytes(stage_k, 2, experts, slots) > MAX_SHARED_BYTES:
        return f"frames of {widest} rows ({slots} slots over {experts} experts) don't fit a block's shared memory"
    return None


def bind(
    experts: int, hidden: int, inter: int, picks: int, widest: int, device: torch.device, *, layer: int
) -> KernelBinding:
    """Build the kernel once a process for layer `layer`, of this shape, on `device` and name it, or refuse the layer
    (`KernelMismatchError`) by its number, its shape and the reason, where `serves` doesn't hold."""
    shape = f"experts={experts},hidden={hidden},inter={inter},picks={picks},widest={widest}"
    reason = refusal(experts, hidden, inter, picks, widest)
    if reason is None and (device.type != "cuda" or _architecture(device) != ARCH):
        reason = f"the device is {device}, not an sm_{ARCH[0]}{ARCH[1]} GPU"
    if reason is not None:
        detail = f"layer {layer}'s routed experts can't run on the fused kernel ({shape}): {reason}"
        raise KernelMismatchError(detail)
    with torch.cuda.device(device):
        _extension()
    return KernelBinding(operator=OPERATOR, kernel=KERNEL, config=shape)


def routed_sum(
    values: Tensor,
    scales: Tensor,
    ids: Tensor,
    weights: Tensor,
    bank: FusedBank,
    space: Workspace,
    *,
    pdl: bool = True,
) -> Tensor:
    """Each row's routed sum [rows, hidden] in `space.recipe.out_dtype` of the e4m3 rows `values` [rows, hidden] under
    their power-of-two scales `scales` [rows, hidden / 128] (e8m0 or fp32), through the experts `ids` [rows, picks]
    with the fp32 routing weights `weights` [rows, picks], in two launches on torch's current stream, fc2 by
    programmatic dependent launch when `pdl` holds. A row's picks are distinct. A frame of more slots than `space`
    holds is refused (`KernelMismatchError`) naming the frame and the workspace, where the binding would refuse it as
    a bare size mismatch. Returns a view of `space.out`. On a bank `bind` accepted."""
    rows, picks = ids.shape
    slots, inter = rows * picks, bank.inter
    held = space.products.size(0)
    if slots > held:
        detail = f"a frame of {rows} rows ({slots} slots) is past the {held} slots its workspace holds"
        raise KernelMismatchError(detail)
    recipe = space.recipe
    out = space.out[:rows]
    scale_bytes = scales.contiguous() if scales.dtype == torch.float32 else _whole_words(scales.view(torch.uint8))
    _extension().run(
        values.view(torch.uint8).contiguous(),
        scale_bytes,
        ids.to(torch.int32).contiguous(),
        weights.to(torch.float32).contiguous(),
        bank.w13,
        bank.w13_scale,
        bank.w2,
        bank.w2_scale,
        space.products[:slots],
        space.down_act[:slots],
        space.down_scale[: slots * inter // GROUP],
        space.slot_out[:slots],
        out,
        bank.block_counters,
        bank.tile_counters,
        recipe.swiglu_limit,
        recipe.weight_in_fc1,
        recipe.bf16_chain,
        recipe.amax_floor,
        _multiprocessors(values.device),
        pdl,
    )
    return out


def _whole_words(codes: Tensor) -> Tensor:
    """e8m0 scale codes as the kernel reads them, by aligned 4-byte words from an 8-byte aligned start: `codes` when
    they already are (every served model's rows hold a multiple of 8 codes), else a copy whose storage starts aligned
    and runs `WORD_PAD` bytes past its last code."""
    codes = codes.contiguous()
    if codes.numel() % 4 == 0 and codes.data_ptr() % 8 == 0:
        return codes
    padded = torch.empty(codes.numel() + WORD_PAD, dtype=torch.uint8, device=codes.device)[: codes.numel()]
    return padded.view(codes.shape).copy_(codes)


@functools.cache
def _architecture(device: torch.device) -> tuple[int, int]:
    """The device's compute capability."""
    return torch.cuda.get_device_capability(device)


@functools.cache
def _multiprocessors(device: torch.device) -> int:
    """The device's streaming multiprocessors, one persistent CTA each."""
    return torch.cuda.get_device_properties(device).multi_processor_count


@functools.cache
def _extension() -> ModuleType:
    """The kernel compiled once a process after its build folder is checked, and kept on disk by torch."""
    check_build_folder(build_folder(EXTENSION))
    # why: `load_inline` returns the module, not its path, when `is_python_module` is True, its default
    return cast(
        "ModuleType",
        cpp_extension.load_inline(
            name=EXTENSION,
            cpp_sources=DECLARATION,
            cuda_sources=SOURCE.read_text(),
            functions=["run"],
            extra_cuda_cflags=list(CUDA_FLAGS),
            verbose=False,
        ),
    )
