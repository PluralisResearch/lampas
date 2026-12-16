"""DeepSeek V4's routed experts at frames of 32 rows or more on FlashInfer's SM120 split MegaMoE (`vendor/megamoe/`),
reading the fused routed experts' bank (`fused_experts.FusedBank`), whose layout is MegaMoE's, so a stage holds its
experts once. A call stages its bf16 rows into e4m3 and its picks into the workspace (`stage_inputs`), then launches
MegaMoE's graph: fc1 and fc2 as two persistent CuTe DSL kernels on two Green Context partitions of the card's SMs,
linked by ready queues, and a third kernel that sums each row's slots into the stage's fixed fp32 output.

Precedent: FlashInfer 0.7.3's `run_split_mega_moe` and its staging, called as its bake-off against the fused kernel
called them on one RTX PRO 6000 S, each shape's knob set from that bake-off's tuning sweep. It was faster than the
fused kernel in 9 of 9 paired rounds at 32 and 128 rows on V4 Flash and V4 Pro, by 10.5 ms a round on V4 Pro at 32 rows
and 41.5 ms at 128, and slower by 1.1 to 5.1 ms a round at 1 to 6 rows, so it serves from `MIN_ROWS`.

Formats, against DeepSeek V4's reference: the rows in e4m3 under power-of-two scales over blocks of 128, as
`act_quant` makes them, with its amax floor of 1e-4; fc1's epilogue rounds to bf16 where `Expert.forward` does, the
SwiGLU of the clamped gate and up times the routing weight among them; fc2's input in e4m3 under power-of-two scales
over blocks of 32 where `act_quant` takes 128, the same format under a finer scale, which rounds no value more
coarsely; each slot's down product in bf16; and each row's sum in fp32, as the reference hands it to the shared
expert's add.

A stage's layers share one workspace of its prompt chunk's rows (`SharedWorkspace`), with a fixed fp32 output, so a
CUDA graph replays at fixed addresses. A layer's first call at a width compiles MegaMoE's kernels for that width's
bucket and builds the layer's graph, about 2 s once a bucket and 0.1 s once a layer, which can't run inside a capture;
a stage's warm-up runs every step before capturing it, and a captured call joins the capture as a child graph. `bind`
refuses a device other than sm_120, a width or expert width that isn't a multiple of 128, and a workspace of fewer than
`MIN_ROWS` rows. The vendored tree runs on one GPU, so it never imports NVSHMEM, and its first import puts its own
packages on `sys.path` (`shim/_paths.py`); it imports Triton and the CUTLASS DSL, which come with the engine's `cuda`
extra alone, so it's imported at a stage's first bind.
"""

import functools
import importlib
from dataclasses import dataclass
from types import ModuleType
from typing import Any, Final

import torch
from torch import Tensor

from pluralis.engine.kernels.binding import KernelBinding, KernelMismatchError
from pluralis.engine.kernels.fused_experts import FusedBank

VENDORED: Final = "pluralis.engine.kernels.vendor.megamoe"
OPERATOR: Final = "routed_experts"
KERNEL: Final = "megamoe.run_split_mega_moe"
# why: the RTX PRO 6000's architecture, sm_120, the only one the split kernels are built and were measured for
ARCH: Final = (12, 0)
# why: `act_quant`'s block, over which the staging quantises a row, and the bank's scale atom's K group
GROUP: Final = 128
# why: the narrowest frame MegaMoE serves; at 1 to 6 rows the fused kernel is faster by 1.1 to 5.1 ms a round
MIN_ROWS: Final = 32

type Knob = int | tuple[int, ...]
# why: a knob set as MegaMoE's config takes it, as name and value pairs, hashable so a workspace is keyed by it; the
# empty set is FlashInfer's own heuristic
type Knobs = tuple[tuple[str, Knob], ...]
# why: MegaMoE's `TransformedWeights`, fc1's codes and scales then fc2's, which the vendored module carries untyped
type Bank = tuple[tuple[Tensor, Tensor], tuple[Tensor, Tensor]]


@dataclass(frozen=True, slots=True, kw_only=True)
class Shape:
    """One layer's routed experts as MegaMoE compiles for them: the layer's experts, the model's width (fc1's K), an
    expert's width (fc2's K), the picks a row and the SwiGLU's clamp, 0 for none."""

    experts: int
    hidden: int
    inter: int
    picks: int
    swiglu_limit: float


@dataclass(frozen=True, slots=True, kw_only=True)
class Workspace:
    """MegaMoE's buffers for calls of up to `rows` rows on one shape and knob set (the vendored
    `MegaMoESm120W4A8Workspace`: the staged rows, their scales and picks, and the compiled kernels, execution buffers
    and graphs a width and a bank add at their first call), and each row's routed sum [rows, hidden] in fp32, which a
    call returns a view of and the next call overwrites. Two calls on one workspace never run at once."""

    rows: int
    # why: the vendored tree's workspace, whose module is imported at the first bind and carries no types
    buffers: Any
    out: Tensor


class SharedWorkspace:
    """The one MegaMoE workspace a stage's layers share, for frames of up to `rows` rows, the stage's prompt chunk,
    made by the first layer that takes it and the same for every later one. A stage runs its layers one call at a time
    on one stream, as its graphs share one pool, so no two calls on it run at once. A layer of another shape, knob set
    or device is refused (`KernelMismatchError`), since the first layer's kernels and buffers don't fit its calls."""

    def __init__(self, rows: int) -> None:
        self._rows = rows
        self._space: Workspace | None = None
        self._key: tuple[object, ...] = ()

    @property
    def rows(self) -> int:
        """The widest frame the workspace takes."""
        return self._rows

    def take(self, shape: Shape, knobs: Knobs, device: torch.device) -> Workspace:
        """The stage's workspace for calls on layers of `shape` under `knobs` on `device`, made at the first take."""
        key = (shape, knobs, device)
        if self._space is None:
            self._space, self._key = workspace(shape, knobs, self._rows, device), key
        elif key != self._key:
            detail = f"a layer of {key} can't share the stage's MegaMoE workspace, made for {self._key}"
            raise KernelMismatchError(detail)
        return self._space


def workspace(shape: Shape, knobs: Knobs, rows: int, device: torch.device) -> Workspace:
    """MegaMoE's buffers for calls of up to `rows` rows on layers of `shape` under `knobs` on `device`, as one GPU
    holds them, with the fixed fp32 output."""
    tree = _vendored()
    config = tree.MegaMoESm120W4A8Config(
        rank=0,
        world_size=1,
        max_tokens_per_rank=rows,
        num_topk=shape.picks,
        num_total_experts=shape.experts,
        hidden=shape.hidden,
        intermediate=shape.inter,
        gate_up_clamp=shape.swiglu_limit if shape.swiglu_limit > 0 else None,
        data_parallel_size=1,
        tensor_parallel_size=1,
        knobs=dict(knobs) or None,
    )
    with torch.cuda.device(device):
        buffers = tree.allocate_workspace(config, control_group=None)
    out = torch.empty(rows, shape.hidden, dtype=torch.float32, device=device)
    return Workspace(rows=rows, buffers=buffers, out=out)


def bank(fused: FusedBank) -> Bank:
    """`fused`'s bytes as MegaMoE reads them: w13 and w2 as packed e2m1, their scales as e8m0. Views, no copy."""
    return (
        (fused.w13.view(torch.float4_e2m1fn_x2), fused.w13_scale.view(torch.float8_e8m0fnu)),
        (fused.w2.view(torch.float4_e2m1fn_x2), fused.w2_scale.view(torch.float8_e8m0fnu)),
    )


def refusal(shape: Shape, rows: int) -> str | None:
    """Why MegaMoE can't serve layers of `shape` at frames up to `rows` rows, or None: a width or expert width that
    isn't a multiple of 128, which the staging's blocks and the bank's scale atoms take, or fewer than `MIN_ROWS`."""
    if shape.hidden % GROUP or shape.inter % GROUP:
        return f"width {shape.hidden} and expert width {shape.inter} must both be multiples of {GROUP}"
    if rows < MIN_ROWS:
        return f"a workspace of {rows} rows, where MegaMoE serves frames of {MIN_ROWS} rows or more"
    return None


def bind(shape: Shape, rows: int, device: torch.device, *, layer: int) -> KernelBinding:
    """Import the vendored tree once a process for layer `layer`, of `shape`, at frames up to `rows` rows on `device`
    and name it, or refuse the layer (`KernelMismatchError`) by its number, its shape and the reason."""
    named = (
        f"experts={shape.experts},hidden={shape.hidden},inter={shape.inter},picks={shape.picks},"
        f"limit={shape.swiglu_limit},rows={rows}"
    )
    reason = refusal(shape, rows)
    if reason is None and (device.type != "cuda" or _architecture(device) != ARCH):
        reason = f"the device is {device}, not an sm_{ARCH[0]}{ARCH[1]} GPU"
    if reason is not None:
        detail = f"layer {layer}'s routed experts can't run on MegaMoE ({named}): {reason}"
        raise KernelMismatchError(detail)
    _vendored()
    return KernelBinding(operator=OPERATOR, kernel=KERNEL, config=named)


def routed_sum(x: Tensor, weights: Tensor, ids: Tensor, experts: Bank, space: Workspace) -> Tensor:
    """Each row's routed sum [rows, hidden] in fp32 of the bf16 rows `x` [rows, hidden] through the experts `ids`
    [rows, picks] with the fp32 routing weights `weights` [rows, picks], on torch's current stream: the rows staged
    into e4m3 over blocks of 128 with their picks, then MegaMoE's graph for the bucket of `rows` rows. A row's picks
    are distinct. A frame wider than `space` is refused (`KernelMismatchError`). Returns a view of `space.out`. On a
    bank and a workspace `bind` accepted."""
    rows = x.size(0)
    if rows > space.rows:
        detail = f"a frame of {rows} rows is past the {space.rows} rows its MegaMoE workspace holds"
        raise KernelMismatchError(detail)
    tree, buffers = _vendored(), space.buffers
    tree.set_compile_tokens_per_rank(buffers, rows)
    # why: the runner reads the bucket's rows from the staged buffers, so the staging writes the bucket and marks the
    # rows past this frame's as picking no expert; both attributes are the tree's own, as its benchmark sets them
    bucket = buffers._compile_bucket
    tree.stage_inputs(
        x,
        weights,
        ids,
        buffers.x[:bucket],
        buffers.x_scale[:bucket],
        buffers.topk_ids[:bucket],
        buffers.topk_weights[:bucket],
        quantize_input=True,
        scales=None,
        group_k=GROUP,
    )
    buffers._staged_tokens = rows
    return tree.run_split_mega_moe(buffers, experts, output=space.out)[:rows]


@functools.cache
def _architecture(device: torch.device) -> tuple[int, int]:
    """The device's compute capability."""
    return torch.cuda.get_device_capability(device)


@functools.cache
def _vendored() -> ModuleType:
    """The vendored tree, imported at a stage's first bind, since Triton and the CUTLASS DSL come with the `cuda` extra
    alone."""
    return importlib.import_module(VENDORED)
