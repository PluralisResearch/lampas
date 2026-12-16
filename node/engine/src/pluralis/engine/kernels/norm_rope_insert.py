"""DeepSeek V4's attention from its two latents to the window ring on a CUDA device by vLLM's kernels: one Triton
launch normalises the query latent and the key-value latent of every row of a call, and after the query's up-projection
one CUDA launch scales each query head to unit RMS, rotates the rotary dims of the query and of the key-value, and
writes each row's key-value into its ring slot.

Precedent: vLLM v0.33.0's DeepSeek V4 attention (`vllm/models/deepseek_v4/attention.py`, lines 821-833), Apache-2.0:
its `fused_q_kv_rmsnorm` (`vllm/models/common/ops/fused_qk_rmsnorm.py`) and its op
`fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_bf16_insert`
(`csrc/fused_deepseek_v4_qnorm_rope_kv_insert_kernel.cu`), vendored in `vendor/vllm/` (VENDOR-1). They replace the
engine's two `rms_norm` calls, `attention.unit_rms`, the two `rotary` calls and the ring's `scatter_rows`; `act_quant`
on the key-value's non-rotary dims stays, between the two launches. The released-kernel bake-off on the RTX PRO 6000
ran these kernels at V4 Flash's and V4 Pro's shapes at 1, 4, 6, 32, 128 and 512 rows. Every cell passed KERNEL-1,
MARGIN-1 (a ratio of 1.00 to the engine's one-position error), REPEAT and DRAFTS-1, and the bound on its saving beyond
the engine's path, with the ring write on the scatter, was 0.615 to 0.767 ms a round on V4 Flash at 1 to 32 rows (0.953
and 1.990 at 128 and 512) and 0.905 to 1.363 on V4 Pro (1.863 and 7.056).

Where it serves (`serves`, `measured_shape`): a V4 attention of V4 Flash's or V4 Pro's shape, the two the bake-off ran
(a query latent of 1,024 values and 64 heads, or 1,536 and 128, each head of 512 values with 64 rotary), on the
architecture it measured, at every row count. That's the served-shapes rule: every measured cell saves time and passes
every check, so V4 Pro serves although its saving is under the 1% bar. It serves above 512 rows, the widest cell
measured, since every operation is row-local: a Triton program normalises one row of one latent, and a warp of the CUDA
kernel handles one head or the key-value of one row, so a row's arithmetic doesn't depend on how many rows the call
holds. Every other shape and architecture, and the CPU, keep the engine's own path, and a stage names the path its
attention runs, and why, when it binds its kernels (`bind`).

The CUDA kernel reads the rotary table as vLLM lays it out, [max_positions, cos | sin] in fp32, which a stage builds
once a rope kind from the engine's complex table at load (`attention.insert_table`), and takes the ring as one cache
block of `window_slots` rows, each row's slot `positions % window_slots`. It changes the query in place and leaves the
key-value latent as it was, so the ring holds the rotated copy. Changed from vLLM: both kernels launch with
programmatic dependent launch (PDL) off, so each waits for the launch before it in stream order, and the op is
registered under its own library namespace, `vllm_deepseek_v4`, so it can't clash with an installed vLLM's `_C`. The
extension compiles with torch's `load_inline` at the first call or when a stage binds its kernels, with vLLM's flags
for the file (C++20, which torch passes, `-O3`, `-DENABLE_FP8`, the stable ABI's `USE_CUDA` and `TORCH_TARGET_VERSION`,
and torch's half and bf16 operator macros undefined, as vLLM's build removes them), into torch's extension folder,
which is checked first as the routed experts' build folder is (`routed_experts_checks.check_build_folder`). Triton
loads through `importlib` at the first call, since only the `cuda` extra installs it.
"""

import functools
import importlib
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any, Final

import torch
from torch import Tensor
from torch.utils import cpp_extension

from pluralis.engine.kernels.binding import KernelBinding
from pluralis.engine.kernels.routed_experts_checks import build_folder, check_build_folder

VENDOR: Final = Path(__file__).parent / "vendor" / "vllm"
MODULE: Final = "pluralis.engine.kernels.vendor.vllm.fused_qk_rmsnorm"
# why: the name `load_inline` builds the extension under, which names its build folder
EXTENSION: Final = "fused_deepseek_v4_qnorm_rope_kv_insert"
# why: the op's library namespace, ours, so an installed vLLM's `_C` and this one never define the same op
NAMESPACE: Final = "vllm_deepseek_v4"
OP: Final = "fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_bf16_insert"
# why: the op vLLM's DeepSeek V4 attention runs over its `fp8_ds_mla` cache, which an fp8 attention state takes
# (`kernels.fp8_ds_mla`); it writes the query to a new tensor and quantises the key-value as it stores it
QUANT_OP: Final = "fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert"
OPERATOR: Final = "attention_norm_rope_insert"
NORM_KERNEL: Final = "vllm.fused_qk_rmsnorm.fused_q_kv_rmsnorm_kernel"
INSERT_KERNEL: Final = "vllm.fused_deepseek_v4_qnorm_rope_kv_insert_kernel.fusedDeepseekV4FullCacheKernel"
QUANT_INSERT_KERNEL: Final = (
    "vllm.fused_deepseek_v4_qnorm_rope_kv_insert_kernel.fusedDeepseekV4QNormRopeKVRopeQuantInsertKernel"
)
OURS: Final = "rms_norm, unit_rms, rotary and scatter_rows"
# why: the RTX PRO 6000's architecture, sm_120, the only one the bake-off measured the kernels on
ARCH: Final = (12, 0)
# why: the CUDA kernel is written for V4's attention head, 512 values with the last 64 rotated (its HEAD_DIM and
# ROPE_DIM), and the bake-off ran V4 Flash's query latent and heads (1,024 and 64) and V4 Pro's (1,536 and 128)
HEAD_DIM: Final = 512
ROPE_DIM: Final = 64
MEASURED: Final = frozenset({(1024, 64), (1536, 128)})
# why: vLLM's flags for `_C_stable_libtorch` (its CMakeLists.txt and cmake/utils.cmake at v0.33.0): the stable ABI's
# CUDA shim and target version, fp8, a release build's -O3, torch's four half and bf16 operator macros undefined, as
# vLLM's build removes them on CUDA 12 and later, and the device's architecture
CUDA_FLAGS: Final = (
    "-DUSE_CUDA",
    "-DENABLE_FP8",
    "-DTORCH_TARGET_VERSION=0x020B000000000000ULL",
    "-O3",
    "-U__CUDA_NO_HALF_OPERATORS__",
    "-U__CUDA_NO_HALF_CONVERSIONS__",
    "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
    "-U__CUDA_NO_HALF2_OPERATORS__",
    f"-gencode=arch=compute_{ARCH[0]}{ARCH[1]},code=sm_{ARCH[0]}{ARCH[1]}",
)

REGISTRATION: Final = rf"""
#include "csrc/fused_deepseek_v4_qnorm_rope_kv_insert_kernel.cu"

#include <torch/csrc/stable/library.h>

// the schema vLLM's csrc/torch_bindings.cpp defines for the op
STABLE_TORCH_LIBRARY({NAMESPACE}, ops) {{
  ops.def(
      "{OP}("
      "Tensor! q, Tensor kv, Tensor! k_cache, Tensor slot_mapping, "
      "Tensor position_ids, Tensor cos_sin_cache, float eps, "
      "int cache_block_size, bool apply_q_norm=True) -> ()");
  ops.def(
      "{QUANT_OP}("
      "Tensor q_in, Tensor kv, Tensor! k_cache, "
      "Tensor slot_mapping, Tensor position_ids, Tensor cos_sin_cache, "
      "int q_head_padded, float eps, int cache_block_size, "
      "bool apply_q_norm=True, bool kv_mxfp8=False, bool apply_q_rope=True, "
      "bool is_q_interleaved=False) -> Tensor");
}}

STABLE_TORCH_LIBRARY_IMPL({NAMESPACE}, CUDA, ops) {{
  ops.impl("{OP}", TORCH_BOX(&{OP}));
  ops.impl("{QUANT_OP}", TORCH_BOX(&{QUANT_OP}));
}}
"""


def serves(q_width: int, heads: int, head_dim: int, rope_dim: int, device: torch.device) -> bool:
    """Whether vLLM's kernels run the attention of a query latent of `q_width` values and `heads` heads of `head_dim`
    values with `rope_dim` rotary dims on the CUDA device `device`: a measured shape on the measured architecture."""
    return measured_shape(q_width, heads, head_dim, rope_dim) and _measured(device)


def measured_shape(q_width: int, heads: int, head_dim: int, rope_dim: int) -> bool:
    """Whether the bake-off ran the attention's shape, V4 Flash's or V4 Pro's; the shape half of `serves`, which a
    stage's memory declaration reads with no device."""
    return head_dim == HEAD_DIM and rope_dim == ROPE_DIM and (q_width, heads) in MEASURED


def norms(q: Tensor, kv: Tensor, q_weight: Tensor, kv_weight: Tensor, eps: float) -> tuple[Tensor, Tensor]:
    """The query latent q [s, q_width] and the key-value latent kv [s, head_dim], bf16 views dense in their last dim,
    each normalised with its fp32 weight in one launch, as new contiguous bf16 tensors."""
    return _norm_module().fused_q_kv_rmsnorm(q, kv, q_weight, kv_weight, eps)


def rope_insert(
    q: Tensor, kv: Tensor, ring: Tensor, slots: Tensor, positions: Tensor, cos_sin: Tensor, eps: float
) -> None:
    """Scale each head of q [s, heads, 512] (contiguous bf16) to unit RMS and rotate its last 64 dims in place, and
    write kv [s, 512] (contiguous bf16) with its last 64 dims rotated into the rows `slots` [s] int64 of the ring
    [1, n, 512] (dense in its last dim), each row rotated by its position's row of `cos_sin` [max_positions, 64] fp32,
    the cosines then the sines (`positions` [s] int64, contiguous). kv is left as it was."""
    _op(OP)(q, kv, ring, slots, positions, cos_sin, eps, ring.size(1), True)


def rope_quant_insert(
    q: Tensor, kv: Tensor, state: Tensor, slots: Tensor, positions: Tensor, cos_sin: Tensor, eps: float
) -> Tensor:
    """`rope_insert` into an fp8 attention state [pages, 64, 584] uint8 (`kernels.fp8_ds_mla`): each head of q [s,
    heads, 512] scaled to unit RMS and rotated, as a new tensor, q left as it was, and each row of kv [s, 512] with its
    last 64 dims rotated written into the rows `slots` of the state, its first 448 quantised to e4m3 with one
    power-of-two scale for each 64, `act_quant`'s rule, as vLLM's DeepSeek V4 attention writes its `fp8_ds_mla`
    cache (`vllm/models/deepseek_v4/attention.py`, lines 796-813, the cache viewed as [pages, page bytes])."""
    return _op(QUANT_OP)(
        q, kv, state.view(state.size(0), -1), slots, positions, cos_sin, q.size(1), eps, state.size(1)
    )


def bind(
    q_width: int, heads: int, head_dim: int, rope_dim: int, device: torch.device, *, bf16_ring: bool, fp8_ring: bool
) -> tuple[KernelBinding, ...]:
    """Build the extension for `device` once a process where vLLM's kernels serve the attention's shape and name the
    kernels it runs: the norm, the bf16 insert where a layer of the model keeps a bf16 ring (`bf16_ring`) and the
    quantising insert where a layer of the model holds an fp8 attention state (`fp8_ring`); or name the engine's path
    and why it keeps the attention."""
    config = f"q_width={q_width},heads={heads},head_dim={head_dim},rope_dim={rope_dim}"
    if not measured_shape(q_width, heads, head_dim, rope_dim):
        return (KernelBinding(operator=OPERATOR, kernel=OURS, config=f"{config},unmeasured-shape"),)
    if not _measured(device):
        return (KernelBinding(operator=OPERATOR, kernel=OURS, config=f"{config},unmeasured-architecture"),)
    with torch.cuda.device(device):
        _op(OP)
    runs = ((NORM_KERNEL, True), (INSERT_KERNEL, bf16_ring), (QUANT_INSERT_KERNEL, fp8_ring))
    return tuple(
        KernelBinding(operator=OPERATOR, kernel=kernel, config=f"{config},pdl=off") for kernel, run in runs if run
    )


@functools.cache
def _measured(device: torch.device) -> bool:
    """Whether `device` has the architecture the kernels were measured on."""
    return torch.cuda.get_device_capability(device) == ARCH


@functools.cache
def _norm_module() -> ModuleType:
    """The vendored Triton norm, imported at the first call, since it imports Triton at module scope."""
    return importlib.import_module(MODULE)


def _op(name: str) -> Callable[..., Any]:
    """The op `name` of the library, `OP` or `QUANT_OP`."""
    return getattr(_library(), name)


@functools.cache
def _library() -> object:
    """The library's ops, built once a process after its build folder is checked, kept on disk by torch and loaded
    into torch's op registry."""
    check_build_folder(build_folder(EXTENSION))
    # why: with `is_python_module` False, `load_inline` loads the library, whose static initialisers register the op
    # under NAMESPACE, instead of importing it as a Python module
    cpp_extension.load_inline(
        name=EXTENSION,
        cpp_sources="",
        cuda_sources=REGISTRATION,
        extra_cuda_cflags=list(CUDA_FLAGS),
        extra_include_paths=[str(VENDOR)],
        # why: torch's own headers stay out; vLLM's file includes only the stable ABI's
        no_implicit_headers=True,
        is_python_module=False,
        verbose=False,
    )
    return getattr(torch.ops, NAMESPACE)
