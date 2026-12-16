"""The fp8 quantisation of a GEMM's bf16 input on a CUDA device by SGLang's per-token group quantiser, every row of a
call in one launch, its values and scales the bytes DeepSeek's tilelang `act_quant` and the CPU reference give.

Precedent: SGLang's `per_token_group_quant` (`python/sglang/kernels/jit/csrc/gemm/per_token_group_quant.cuh` and its
launcher `per_token_group_quant.py`), github.com/sgl-project/sglang at v0.5.23, Apache-2.0, vendored in
`vendor/sglang/` (VENDOR-1) with V4's amax floor of 1e-4 in place of SGLang's 1e-10, the one change its `PROVENANCE.md`
names. The released-kernel bake-off on the RTX PRO 6000 ran those bytes at V4 Flash's and V4 Pro's five input widths at
1 to 512 rows: every cell equal to the CPU reference in every byte and faster than DeepSeek's kernel in every round,
0.69 against 4.07 us a call at one row of V4 Flash's model width. One subwarp of 8 lanes quantises one group of 128
values, and every group of every row is one work item of a flat grid, so a row's bytes don't depend on the rows beside
it. It serves the variant every quantised V4 configuration runs (`serves`): bf16 values in groups of 128 with
power-of-two scales stored as e8m0, at a width that is a multiple of 512, so a row's scales fill whole 4-byte words,
which the aligned kernel writes, on the architecture the bake-off measured, and only for a caller whose input widths
the bake-off ran, which asks for it (`kernels.fp8_quant(..., sglang=True)`, V4's projections and experts). Every other
call keeps DeepSeek's kernel, and a stage names the kernel each of its widths runs when it starts (`bind`).

Changed from SGLang: the launch. SGLang's host side (`PerTokenGroupQuantFlatKernel::run`) takes tvm-ffi tensors and
launches on tvm-ffi's stream; here a launcher of our own fills the kernel's parameters for a contiguous bf16 matrix
and launches it on torch's current stream with programmatic dependent launch, as SGLang's `launch_flat_kernel` does,
and the binding checks the tensors as SGLang's host side does. The scales are allocated as e8m0 [..., width / 128],
whose bytes are the row-major int32 words SGLang allocates. The build takes SGLang's JIT flags with the bake-off's
`--use_fast_math` and undefines torch's half and bf16 operator macros, which SGLang's build never defines. Left out:
the masked and sorted kernels, the fp32-scale and column-major variants and the fused SiLU, which no V4 call runs.
The extension compiles with torch's `load_inline` at the first call or when a stage binds its kernels, which needs
nvcc and ninja on the process's `PATH` and tvm-ffi's headers, which the engine's `cuda` extra installs; torch loads it
from a build folder no other local user can write (`routed_experts_checks.check_build_folder`).
"""

import functools
import importlib
from collections.abc import Iterable
from pathlib import Path
from types import ModuleType
from typing import Final, cast

import torch
from torch import Tensor
from torch.utils import cpp_extension

from pluralis.engine.kernels.binding import KernelBinding
from pluralis.engine.kernels.routed_experts_checks import build_folder, check_build_folder

VENDOR: Final = Path(__file__).parent / "vendor" / "sglang"
# why: the name `load_inline` builds the extension under, which names its build folder
EXTENSION: Final = "per_token_group_quant"
OPERATOR: Final = "fp8_quant"
KERNEL: Final = "sglang.per_token_group_quant.per_token_group_quant_flat_kernel"
DEEPSEEK: Final = "deepseek_v4.kernel.act_quant"
TVM_FFI_LIBINFO: Final = "tvm_ffi.libinfo"
E8M0: Final = torch.float8_e8m0fnu
# why: the kernel is built for groups of 128 values (QuantTrait's kGroupSize), and its aligned scale store writes a
# row's e8m0 scales four to a word, so a row of a multiple of 4 x 128 values
GROUP: Final = 128
ALIGNED_WIDTH: Final = 4 * GROUP
# why: the RTX PRO 6000's architecture, sm_120, the only one the bake-off measured the kernel on
ARCH: Final = (12, 0)
# why: a lane loads 16 bf16 values, 32 bytes, at once (QuantTrait's kVecSize), so the input's base is 32-byte aligned
ALIGNMENT: Final = 32
# why: SGLang's JIT flags for sm_120 (`-std=c++20`, which torch passes, and `--expt-relaxed-constexpr`, in torch's
# own nvcc flags), the bake-off's `--use_fast_math`, and the four macros torch defines and SGLang's build doesn't
CUDA_FLAGS: Final = (
    f"-DSGL_CUDA_ARCH={ARCH[0] * 100 + ARCH[1] * 10}",
    "-O3",
    "--use_fast_math",
    "-U__CUDA_NO_HALF_OPERATORS__",
    "-U__CUDA_NO_HALF_CONVERSIONS__",
    "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
    "-U__CUDA_NO_HALF2_OPERATORS__",
    f"-gencode=arch=compute_{ARCH[0]}{ARCH[1]}a,code=sm_{ARCH[0]}{ARCH[1]}a",
)

LAUNCHER: Final = r"""
#include <per_token_group_quant.cuh>

#include <cstdint>

namespace {
// bf16 in, fp8 e4m3 out, groups of 128, ue8m0 scales, row-major, aligned, no fused SiLU; SGLang declares its dtype
// names in its own namespace (sgl_kernel/utils.cuh)
using Trait = sglang::QuantTrait<sglang::bf16_t, sglang::fp8_e4m3_t, 128u, true, true, true, false>;
constexpr bool kUsePDL = true;
}  // namespace

cudaError_t launch_group_quant(
    const void* x, void* values, void* scales, uint32_t rows, uint32_t width, cudaStream_t stream) {
  const uint32_t groups = width / Trait::kGroupSize;
  // strides in elements for the values and in bytes for the e8m0 scales, as SGLang's build_quant_context sets them
  const sglang::QuantKernelParams params{
      .input = {.ptr = const_cast<void*>(x), .expert_stride = 0, .token_stride = width},
      .output = {.ptr = values, .expert_stride = 0, .token_stride = width},
      .scale = {.base = scales, .expert_stride = 0, .token_stride = groups, .group_stride = 1, .num_groups = groups},
      .num_tokens = rows,
      .hidden_size = width,
  };
  const int64_t threads = int64_t{rows} * groups * Trait::kNumLanes;
  if (threads == 0) {
    return cudaSuccess;
  }
  cudaLaunchAttribute attribute{};
  attribute.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attribute.val.programmaticStreamSerializationAllowed = 1;
  cudaLaunchConfig_t config{};
  config.gridDim = dim3(static_cast<uint32_t>((threads + Trait::kBlockSize - 1) / Trait::kBlockSize));
  config.blockDim = dim3(Trait::kBlockSize);
  config.stream = stream;
  config.attrs = &attribute;
  config.numAttrs = 1;
  // the dense row layout, as SGLang's launch_flat_kernel instantiates it (kSortedRows false)
  return cudaLaunchKernelEx(&config, sglang::per_token_group_quant_flat_kernel<Trait, kUsePDL, false>, params);
}
"""

BINDING: Final = r"""
#include <torch/extension.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime_api.h>

#include <cstdint>
#include <limits>

cudaError_t launch_group_quant(
    const void* x, void* values, void* scales, uint32_t rows, uint32_t width, cudaStream_t stream);

void quantise(const torch::Tensor& x, const torch::Tensor& values, const torch::Tensor& scales) {
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::ScalarType::BFloat16 && x.dim() == 2 && x.is_contiguous(),
              "the group quantiser takes a contiguous bf16 matrix on a CUDA device");
  const int64_t rows = x.size(0);
  const int64_t width = x.size(1);
  TORCH_CHECK(width % 512 == 0, "the aligned group quantiser takes a width that is a multiple of 512, not ", width);
  // why: each lane loads 32 bytes at once (group_quant.ALIGNMENT)
  TORCH_CHECK(reinterpret_cast<std::uintptr_t>(x.const_data_ptr()) % 32 == 0, "the input is not 32-byte aligned");
  TORCH_CHECK(values.scalar_type() == at::ScalarType::Float8_e4m3fn && values.sizes() == x.sizes()
                  && values.is_contiguous() && values.device() == x.device(),
              "the values are not a contiguous fp8 e4m3 matrix of the input's shape on its device");
  TORCH_CHECK(scales.scalar_type() == at::ScalarType::Float8_e8m0fnu && scales.dim() == 2 && scales.size(0) == rows
                  && scales.size(1) == width / 128 && scales.is_contiguous() && scales.device() == x.device(),
              "the scales are not a contiguous e8m0 matrix of one scale per 128 values on the input's device");
  // why: the kernel counts its threads, 8 a group of 128 values, in 32 bits
  TORCH_CHECK(rows * (width / 16) <= std::numeric_limits<uint32_t>::max(), "too many values for one launch");
  const c10::cuda::CUDAGuard guard(x.device());
  C10_CUDA_CHECK(launch_group_quant(x.const_data_ptr(), values.mutable_data_ptr(), scales.mutable_data_ptr(),
                                    static_cast<uint32_t>(rows), static_cast<uint32_t>(width),
                                    c10::cuda::getCurrentCUDAStream(x.get_device()).stream()));
}
"""


def serves(x: Tensor, block_size: int, *, round_scale: bool, scale_dtype: torch.dtype) -> bool:
    """Whether the kernel computes `kernels.fp8_quant(x, block_size, ...)`: bf16 values on a device of the measured
    architecture, groups of 128 with power-of-two scales stored as e8m0, and a width that is a multiple of 512."""
    return (
        x.dtype == torch.bfloat16
        and block_size == GROUP
        and round_scale
        and scale_dtype == E8M0
        and _aligned(x.size(-1))
        and _measured(x.device)
    )


def quantise(x: Tensor) -> tuple[Tensor, Tensor]:
    """x [..., n] in bf16 quantised to fp8 e4m3 values [..., n] and e8m0 scales [..., n / 128] in one launch, where
    `serves` holds."""
    width = x.size(-1)
    contiguous = x.contiguous()
    if contiguous.data_ptr() % ALIGNMENT:
        # why: a view that starts inside an allocation; a copy starts at the allocator's own alignment
        contiguous = contiguous.clone()
    values = torch.empty_like(contiguous, dtype=torch.float8_e4m3fn)
    scales = contiguous.new_empty(*x.shape[:-1], width // GROUP, dtype=E8M0)
    _extension().quantise(contiguous.view(-1, width), values.view(-1, width), scales.view(-1, width // GROUP))
    return values, scales


def bind(widths: Iterable[int], device: torch.device) -> tuple[KernelBinding, ...]:
    """Build the extension for `device` once a process where the kernel serves its architecture, and name the kernel
    each width of the power-of-two e8m0 quantisation runs: the group quantiser, or DeepSeek's kernel at a width that
    isn't a multiple of 512 or on another architecture."""
    measured = _measured(device)
    if measured:
        with torch.cuda.device(device):
            _extension()
    return tuple(_binding(width, measured=measured) for width in sorted(set(widths)))


def _binding(width: int, *, measured: bool) -> KernelBinding:
    """The kernel one width runs, with why DeepSeek's kernel keeps it where it does."""
    if not measured:
        return KernelBinding(operator=OPERATOR, kernel=DEEPSEEK, config=f"width={width},unmeasured-architecture")
    if not _aligned(width):
        return KernelBinding(operator=OPERATOR, kernel=DEEPSEEK, config=f"width={width},unaligned-width")
    return KernelBinding(operator=OPERATOR, kernel=KERNEL, config=f"width={width}")


def _aligned(width: int) -> bool:
    """Whether a row of `width` values is whole groups that fill whole 4-byte words of scales, which the aligned kernel
    stores; the one width rule `serves` and `bind` share, so a binding names the kernel V4's call runs."""
    return width > 0 and width % ALIGNED_WIDTH == 0


@functools.cache
def _measured(device: torch.device) -> bool:
    """Whether `device` has the architecture the kernel is built for and was measured on."""
    return torch.cuda.get_device_capability(device) == ARCH


@functools.cache
def _extension() -> ModuleType:
    """The compiled extension, built once a process, after its build folder is checked, and kept on disk by torch."""
    check_build_folder(build_folder(EXTENSION))
    # why: tvm-ffi installs only on a CUDA machine (the engine's `cuda` extra); importing it loads its library, whose
    # headers the vendored files include
    libinfo = importlib.import_module(TVM_FFI_LIBINFO)
    # why: `load_inline` returns the module, not its path, when `is_python_module` is True, its default
    return cast(
        "ModuleType",
        cpp_extension.load_inline(
            name=EXTENSION,
            cpp_sources=BINDING,
            cuda_sources=LAUNCHER,
            functions=["quantise"],
            extra_cuda_cflags=list(CUDA_FLAGS),
            extra_include_paths=[str(VENDOR), libinfo.find_include_path(), libinfo.find_dlpack_include_path()],
            # why: torch's headers stay out of the launcher, which includes tvm-ffi's and DLPack's
            no_implicit_headers=True,
            verbose=False,
        ),
    )
