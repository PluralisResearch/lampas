"""A mixture of experts' learned gate on a CUDA device by SGLang's tiny GEMM and fused router: each bf16 row's logits
against the stored bf16 gate weight in fp32, then sqrt(softplus), the bias for the choice alone, the top k with ties to
the lowest expert index, and the chosen unbiased scores renormalised and scaled, in two launches.

Precedent: SGLang's DeepSeek gate (`python/sglang/srt/models/deepseek_v2.py:578-593`, github.com/sgl-project/sglang
at v0.5.23, Apache-2.0): `tiny_gemm_bf16` (`kernels/jit/csrc/gemm/tiny_gemm.cuh`, launched by `kernels/ops/gemm/
tiny_gemm.py`) up to `tiny_router_gemm_max_tokens` rows, cuBLAS bf16 to fp32 above (`linear_bf16_fp32`), then
`moe_fused_gate` (`kernels/ops/moe/moe_fused_gate.py`) with sqrtsoftplus, renormalised and scaled on its output. The
CUDA kernel and the header it adds are vendored byte for byte in `vendor/sglang/`, and the router's Triton kernel with
its launcher trimmed (VENDOR-1, the folder's `PROVENANCE.md`). The released-kernel bake-off on the RTX PRO 6000 ran
this pair at V4 Flash's and V4 Pro's gate shapes at 1 to 512 rows, and every cell passed every check: each pick within
the near-tie rule of the fp64 oracle's, the routing weights at its own picks within KERNEL-1 and MARGIN-1, REPEAT and
DRAFTS-1. It took 4.14 against ours' 25.64 us a call at one row of V4 Flash. A bf16 x bf16 product is exact in fp32, so
the stored bf16 weight gives ours' products from half the bytes, summed in another order, and a row's logits are its
own dot products, so a row's result doesn't depend on the rows beside it.

It serves a learned layer's gate at a shape the bake-off measured, V4 Flash's or V4 Pro's experts, width and top k,
on the architecture it measured (`serves`), at every row count: the bake-off's 1 to 512 rows, and above 512, untimed,
since a row's error doesn't grow with the rows. The tiny GEMM takes up to 16 rows and cuBLAS the rest, SGLang's
boundary. Everything else keeps ours (`moe.route`): the hash-routed layers, which read their experts from a table,
other shapes and other architectures, and a stage names what its learned layers run when it starts (`bind`).

Changed from SGLang: the launch. SGLang's host side (`TinyNGemmKernel::run`) takes tvm-ffi tensors and launches on
tvm-ffi's stream; here a launcher of our own launches the kernel `TinyNGemmKernel`'s table holds for the row count on
torch's current stream, and the binding checks the tensors as SGLang's host side does. Neither kernel launches with
programmatic dependent launch, so each waits in stream order for the kernel before it: the router's launcher sets it
off in its vendored copy, and the tiny GEMM is built without it. The experts a block computes (`n_split`) follow
SGLang's `_default_n_gemm_n_split` from the device's multiprocessor count. The build takes the tiny GEMM's JIT flags
(`-O3` and SGLang's defaults, no fast math) and undefines torch's half and bf16 operator macros, which SGLang's build
never defines. Left out: the tiny GEMM's K variant, for more experts than the width, its fp32 weights and bf16
output, and the router's grouped, softmax, sigmoid and fused-shared-expert paths, which no V4 gate runs. The extension
compiles with torch's `load_inline` at the first call or when a stage binds its kernels, one a shape, which needs nvcc
and ninja on the process's `PATH` and tvm-ffi's headers, which the engine's `cuda` extra installs; torch loads it from
a build folder no other local user can write (`routed_experts_checks.check_build_folder`).
"""

import functools
import importlib
from pathlib import Path
from types import ModuleType
from typing import Final, cast

import torch
from torch import Tensor
from torch.utils import cpp_extension

from pluralis.engine.kernels.binding import KernelBinding
from pluralis.engine.kernels.routed_experts_checks import build_folder, check_build_folder

VENDOR: Final = Path(__file__).parent / "vendor" / "sglang"
ROUTER_MODULE: Final = "pluralis.engine.kernels.vendor.sglang.moe_fused_gate"
TVM_FFI_LIBINFO: Final = "tvm_ffi.libinfo"
OPERATOR: Final = "router_gate"
TINY_GEMM: Final = "sglang.tiny_gemm.tiny_n_gemm_kernel"
CUBLAS: Final = "torch.mm bf16 to fp32 on cuBLAS"
ROUTER: Final = "sglang.moe_fused_gate._router_triton_kernel"
OURS: Final = "torch fp32 linear, sqrt(softplus) and ordered_topk"
# why: SGLang's `tiny_router_gemm_max_tokens` (`srt/models/deepseek_common/utils.py:184`), the most rows its tiny GEMM
# takes before cuBLAS; the kernel is built for 1 to this many rows, one template instance a row count
TINY_ROWS: Final = 16
# why: the gate shapes the bake-off measured, (experts, width, top k): V4 Flash's 256 experts over 4,096 and V4 Pro's
# 384 over 7,168, both top 6
MEASURED_SHAPES: Final = frozenset({(256, 4096, 6), (384, 7168, 6)})
# why: the RTX PRO 6000's architecture, sm_120, the only one the bake-off measured the kernels on
ARCH: Final = (12, 0)
# why: a thread owns 32 bytes, 16 bf16 values, of a row (`GEMMTraitN`'s kBytes), so a block is width / 16 threads
THREAD_VALUES: Final = 16
# why: a thread loads its 16 values at once on sm_120 (`kMaxVecBytes`), so each row and the weight start 32-byte
# aligned
ALIGNMENT: Final = 32
# why: SGLang's JIT flags for the tiny GEMM on sm_120 (`-std=c++20`, which torch passes, `--expt-relaxed-constexpr`,
# in torch's own nvcc flags, and `-O3`), and the four macros torch defines and SGLang's build doesn't
CUDA_FLAGS: Final = (
    f"-DSGL_CUDA_ARCH={ARCH[0] * 100 + ARCH[1] * 10}",
    "-O3",
    "-U__CUDA_NO_HALF_OPERATORS__",
    "-U__CUDA_NO_HALF_CONVERSIONS__",
    "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
    "-U__CUDA_NO_HALF2_OPERATORS__",
    f"-gencode=arch=compute_{ARCH[0]}{ARCH[1]}a,code=sm_{ARCH[0]}{ARCH[1]}a",
)

LAUNCHER: Final = r"""
#include <tiny_gemm.cuh>

#include <cstdint>

namespace {
// bf16 rows and weight, fp32 logits, 1 to GATE_MAX_ROWS rows, programmatic dependent launch off; SGLang declares its
// dtype names in its own namespace (sgl_kernel/utils.cuh)
using Kernel = sglang::TinyNGemmKernel<GATE_EXPERTS, GATE_WIDTH, GATE_MAX_ROWS, GATE_N_SPLIT, float, false>;
}  // namespace

cudaError_t launch_tiny_gemm(
    const void* x, const void* weight, void* out, uint32_t rows, int64_t row_stride, cudaStream_t stream) {
  const sglang::TinyGEMMParams params{
      .out = out,
      .x = static_cast<const sglang::bf16_t*>(x),
      .w = weight,
      .stride_x = row_stride,
  };
  // one block for each GATE_N_SPLIT experts, width / 16 threads, as SGLang's run launches it, with no attribute
  cudaLaunchConfig_t config{};
  config.gridDim = dim3(Kernel::Trait::kNumBlocks);
  config.blockDim = dim3(Kernel::Trait::kBlockSize);
  config.stream = stream;
  return cudaLaunchKernelEx(&config, Kernel::kTable[rows], params);
}
"""

BINDING: Final = r"""
#include <torch/extension.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime_api.h>

#include <cstdint>

cudaError_t launch_tiny_gemm(
    const void* x, const void* weight, void* out, uint32_t rows, int64_t row_stride, cudaStream_t stream);

void tiny_gemm(const torch::Tensor& x, const torch::Tensor& weight, const torch::Tensor& out) {
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::ScalarType::BFloat16 && x.dim() == 2 && x.stride(1) == 1
                  && x.size(1) == GATE_WIDTH,
              "the tiny GEMM takes bf16 rows of ", GATE_WIDTH, " values, dense in their last dim, on a CUDA device");
  const int64_t rows = x.size(0);
  TORCH_CHECK(rows >= 1 && rows <= GATE_MAX_ROWS, "the tiny GEMM takes 1 to ", GATE_MAX_ROWS, " rows, not ", rows);
  // why: each thread loads 32 bytes of a row at once (expert_gate.ALIGNMENT)
  TORCH_CHECK(x.stride(0) % 16 == 0 && reinterpret_cast<std::uintptr_t>(x.const_data_ptr()) % 32 == 0,
              "the rows don't each start 32-byte aligned");
  TORCH_CHECK(weight.scalar_type() == at::ScalarType::BFloat16 && weight.dim() == 2
                  && weight.size(0) == GATE_EXPERTS && weight.size(1) == GATE_WIDTH && weight.is_contiguous()
                  && weight.device() == x.device()
                  && reinterpret_cast<std::uintptr_t>(weight.const_data_ptr()) % 32 == 0,
              "the weight is not a contiguous, 32-byte aligned bf16 matrix of ", GATE_EXPERTS, " rows of ",
              GATE_WIDTH, " on the input's device");
  TORCH_CHECK(out.scalar_type() == at::ScalarType::Float && out.dim() == 2 && out.size(0) == rows
                  && out.size(1) == GATE_EXPERTS && out.is_contiguous() && out.device() == x.device(),
              "the logits are not a contiguous fp32 matrix of a row for each input row on its device");
  const c10::cuda::CUDAGuard guard(x.device());
  C10_CUDA_CHECK(launch_tiny_gemm(x.const_data_ptr(), weight.const_data_ptr(), out.mutable_data_ptr(),
                                  static_cast<uint32_t>(rows), x.stride(0),
                                  c10::cuda::getCurrentCUDAStream(x.get_device()).stream()));
}
"""


def measured_shape(experts: int, width: int, topk: int) -> bool:
    """Whether the bake-off measured a gate of `experts` over rows of `width` choosing `topk`, V4 Flash's or V4
    Pro's; the shape half of `serves`, which a stage's memory declaration reads with no device."""
    return (experts, width, topk) in MEASURED_SHAPES


def serves(experts: int, width: int, topk: int, device: torch.device) -> bool:
    """Whether the tiny GEMM and the router compute a learned gate of this shape on `device`: a measured shape on the
    measured architecture."""
    return measured_shape(experts, width, topk) and _measured(device)


def route(x: Tensor, weight: Tensor, bias: Tensor, *, topk: int, route_scale: float) -> tuple[Tensor, Tensor]:
    """The routing weights [n, topk] in fp32 and expert indices [n, topk] in int32 of bf16 rows x [n, width] under the
    bf16 gate `weight` [experts, width] and the fp32 `bias` [experts], where `serves` holds: the logits in fp32
    (`logits`), then SGLang's router, sqrt(softplus), the bias for the choice alone, the top `topk` by biased score
    with ties to the lowest index, and the chosen unbiased scores over their sum, times `route_scale`."""
    return cast(
        "tuple[Tensor, Tensor]",
        _router().moe_fused_gate(
            logits(x, weight),
            bias,
            topk,
            scoring_func="sqrtsoftplus",
            renormalize=True,
            routed_scaling_factor=route_scale,
            apply_routed_scaling_factor_on_output=True,
        ),
    )


def logits(x: Tensor, weight: Tensor) -> Tensor:
    """x [n, width] in bf16 times `weight` [experts, width] in bf16, transposed, [n, experts] in fp32: the tiny GEMM up
    to TINY_ROWS rows and cuBLAS above."""
    rows = x.size(0)
    if rows > TINY_ROWS:
        return torch.mm(x, weight.t(), out_dtype=torch.float32)
    experts, width = weight.shape
    contiguous = x.contiguous()
    if contiguous.data_ptr() % ALIGNMENT:
        # why: a view that starts inside an allocation; a copy starts at the allocator's own alignment
        contiguous = contiguous.clone()
    out = contiguous.new_empty(rows, experts, dtype=torch.float32)
    split = n_split(experts, width, _multiprocessors(x.device))
    _extension(experts, width, split).tiny_gemm(contiguous, weight, out)
    return out


def n_split(experts: int, width: int, multiprocessors: int) -> int:
    """The experts each block of the tiny GEMM computes, SGLang's `_default_n_gemm_n_split`: the smallest divisor of
    `experts` that fits the blocks in one wave of `multiprocessors`, among those no larger than the block's threads
    over TINY_ROWS, or the largest of them if none fits."""
    cap = width // THREAD_VALUES // TINY_ROWS
    candidates = [split for split in range(1, min(experts, cap) + 1) if experts % split == 0]
    return next((split for split in candidates if experts // split <= multiprocessors), candidates[-1])


def bind(experts: int, width: int, topk: int, device: torch.device) -> tuple[KernelBinding, ...]:
    """Build the tiny GEMM for a learned gate of this shape on `device` once a process where it serves, and name what
    a learned layer's gate runs: the tiny GEMM up to TINY_ROWS rows, cuBLAS above and the router after either, or ours
    at a shape or on an architecture the bake-off didn't measure. A hash-routed layer runs ours at every shape."""
    shape = f"experts={experts},width={width},topk={topk}"
    if not measured_shape(experts, width, topk):
        return (KernelBinding(operator=OPERATOR, kernel=OURS, config=f"{shape},unmeasured-shape"),)
    if not _measured(device):
        return (KernelBinding(operator=OPERATOR, kernel=OURS, config=f"{shape},unmeasured-architecture"),)
    split = n_split(experts, width, _multiprocessors(device))
    with torch.cuda.device(device):
        _extension(experts, width, split)
    _router()
    return (
        KernelBinding(operator=OPERATOR, kernel=TINY_GEMM, config=f"{shape},rows=1-{TINY_ROWS},n_split={split}"),
        KernelBinding(operator=OPERATOR, kernel=CUBLAS, config=f"{shape},rows={TINY_ROWS + 1}-"),
        KernelBinding(operator=OPERATOR, kernel=ROUTER, config=shape),
    )


@functools.cache
def _measured(device: torch.device) -> bool:
    """Whether `device` has the architecture the kernels are built for and were measured on."""
    return torch.cuda.get_device_capability(device) == ARCH


@functools.cache
def _multiprocessors(device: torch.device) -> int:
    """The device's streaming multiprocessors, which one wave of the tiny GEMM's blocks fills."""
    return torch.cuda.get_device_properties(device).multi_processor_count


@functools.cache
def _router() -> ModuleType:
    """SGLang's router, imported at the first gate or when a stage binds its kernels, since Triton comes only with the
    CUDA build of torch."""
    return importlib.import_module(ROUTER_MODULE)


@functools.cache
def _extension(experts: int, width: int, split: int) -> ModuleType:
    """The tiny GEMM compiled for one gate shape and split, built once a process after its build folder is checked,
    and kept on disk by torch."""
    name = f"tiny_gemm_{experts}x{width}_split_{split}"
    check_build_folder(build_folder(name))
    shape = (
        f"-DGATE_EXPERTS={experts}u",
        f"-DGATE_WIDTH={width}u",
        f"-DGATE_MAX_ROWS={TINY_ROWS}u",
        f"-DGATE_N_SPLIT={split}u",
    )
    # why: tvm-ffi installs only on a CUDA machine (the engine's `cuda` extra); importing it loads its library, whose
    # headers the vendored files include
    libinfo = importlib.import_module(TVM_FFI_LIBINFO)
    # why: `load_inline` returns the module, not its path, when `is_python_module` is True, its default
    return cast(
        "ModuleType",
        cpp_extension.load_inline(
            name=name,
            cpp_sources=BINDING,
            cuda_sources=LAUNCHER,
            functions=["tiny_gemm"],
            extra_cflags=list(shape),
            extra_cuda_cflags=[*CUDA_FLAGS, *shape],
            extra_include_paths=[str(VENDOR), libinfo.find_include_path(), libinfo.find_dlpack_include_path()],
            # why: torch's headers stay out of the launcher, which includes tvm-ffi's and DLPack's
            no_implicit_headers=True,
            verbose=False,
        ),
    )
