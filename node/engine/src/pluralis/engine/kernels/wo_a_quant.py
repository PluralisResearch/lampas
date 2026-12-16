"""The fp8 quantisation of V4's attention output o before its output latent projection `wo_a` on a CUDA device, by
SGLang's `wo_a` quantiser, in the layout DeepGEMM's `fp8_einsum` reads.

Precedent: SGLang's `fp8_wo_a_group_major_quant_ue8m0_kernel`
(`python/sglang/kernels/jit/csrc/deepseek_v4/fp8_wo_a_group_major_quant.cuh` and its launcher
`fp8_group_major_quant_ue8m0.py`), github.com/sgl-project/sglang at v0.5.23, Apache-2.0, vendored unchanged in
`vendor/sglang/` (VENDOR-1). SGLang runs it before DeepGEMM's `fp8_einsum("bhr,hdr->bhd", recipe=(1, 1, 128))` over the
stored fp8 weight, by default on B200 and B300 and opt-in on sm_90 and sm_120, and vLLM 0.33.0 runs the same einsum
after its own quantiser on every CUDA card. One subwarp of 8 lanes quantises one block of 128 values of one row and
group: the largest magnitude, floored at 1e-10, the scale 2^ceil(log2(amax / 448)) as an e8m0 byte, and each value
times the scale's inverse rounded to fp8 e4m3. Every block of every row is one work item of a flat grid, so a row's
bytes don't depend on the rows beside it. The values and scales equal `reference.fp8_wo_a_quant`'s byte for byte
(KERNEL-1). The scales come four to an int32 word in DeepGEMM's group-major layout, storage [groups, words, rows
rounded up to 4]; the kernel zeroes a row's bytes past its last scale and never writes the rows past the frame's, which
DeepGEMM doesn't read.

Changed from SGLang: the launch. SGLang's host side takes tvm-ffi tensors, launches on tvm-ffi's stream and builds the
kernel with programmatic dependent launch (PDL) from compute capability 9; here a launcher of our own instantiates it
with PDL off (`kUsePDL` false) and launches it plainly on torch's current stream, so it starts only after the kernel
before it has finished, and the binding checks the tensors as SGLang's host side does, for a contiguous input. Left
out: SGLang's strided input view and its fp32 and fp16 inputs, which no V4 call passes. The extension compiles with
torch's `load_inline` at the first call or when a stage binds its kernels, whichever comes first, with `group_quant`'s
flags, headers and build-folder check, on the architecture the timing measured; both paths refuse a device of any other
architecture before anything builds or launches.
"""

import functools
import importlib
from types import ModuleType
from typing import Final, cast

import torch
from torch import Tensor
from torch.utils import cpp_extension

from pluralis.engine.kernels.binding import KernelBinding
from pluralis.engine.kernels.group_quant import ARCH, CUDA_FLAGS, TVM_FFI_LIBINFO, VENDOR
from pluralis.engine.kernels.reference import E8M0_PER_WORD, GEMM_BLOCK
from pluralis.engine.kernels.routed_experts_checks import build_folder, check_build_folder

# why: the name `load_inline` builds the extension under, which names its build folder
EXTENSION: Final = "fp8_wo_a_group_major_quant"
OPERATOR: Final = "fp8_wo_a_quant"
KERNEL: Final = "sglang.fp8_wo_a_group_major_quant.fp8_wo_a_group_major_quant_ue8m0_kernel"
# why: a lane loads its 16 bf16 values as two 16-byte vectors, and the scale storage's base is checked the same way
ALIGNMENT: Final = 16

LAUNCHER: Final = r"""
#include <fp8_wo_a_group_major_quant.cuh>

#include <cstdint>

cudaError_t launch_wo_a_quant(
    const void* o, void* values, void* scales, int64_t rows, int64_t groups, int64_t width, cudaStream_t stream) {
  const int64_t blocks = width / sglang::GROUP_SIZE;
  const int64_t words = (blocks + sglang::UE8M0_SCALES_PER_PACK - 1) / sglang::UE8M0_SCALES_PER_PACK;
  const int64_t aligned_rows =
      (rows + sglang::UE8M0_SCALES_PER_PACK - 1) / sglang::UE8M0_SCALES_PER_PACK * sglang::UE8M0_SCALES_PER_PACK;
  const int64_t total = rows * groups * blocks;
  if (total == 0) {
    return cudaSuccess;
  }
  const dim3 grid(static_cast<uint32_t>((total + sglang::SUBWARPS_PER_BLOCK - 1) / sglang::SUBWARPS_PER_BLOCK));
  const dim3 block(sglang::SUBWARPS_PER_BLOCK * sglang::THREADS_PER_GROUP);
  // programmatic dependent launch off: a plain launch, and the kernel's PDL wait and trigger compiled out
  sglang::fp8_wo_a_group_major_quant_ue8m0_kernel<sglang::bf16_t, false><<<grid, block, 0, stream>>>(
      static_cast<const sglang::bf16_t*>(o), static_cast<sglang::fp8_e4m3_t*>(values), static_cast<int32_t*>(scales),
      total, static_cast<int>(blocks), static_cast<int>(words), static_cast<int>(groups), aligned_rows,
      groups * width);
  return cudaGetLastError();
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

cudaError_t launch_wo_a_quant(
    const void* o, void* values, void* scales, int64_t rows, int64_t groups, int64_t width, cudaStream_t stream);

void quantise(const torch::Tensor& o, const torch::Tensor& values, const torch::Tensor& scales) {
  TORCH_CHECK(o.is_cuda() && o.scalar_type() == at::ScalarType::BFloat16 && o.dim() == 3 && o.is_contiguous(),
              "the wo_a quantiser takes a contiguous bf16 [rows, groups, width] tensor on a CUDA device");
  const int64_t rows = o.size(0);
  const int64_t groups = o.size(1);
  const int64_t width = o.size(2);
  TORCH_CHECK(width % 128 == 0, "the wo_a quantiser takes a width that is a multiple of 128, not ", width);
  // why: each lane loads 16-byte vectors (wo_a_quant.ALIGNMENT)
  TORCH_CHECK(reinterpret_cast<std::uintptr_t>(o.const_data_ptr()) % 16 == 0, "the input is not 16-byte aligned");
  TORCH_CHECK(values.scalar_type() == at::ScalarType::Float8_e4m3fn && values.sizes() == o.sizes()
                  && values.is_contiguous() && values.device() == o.device(),
              "the values are not a contiguous fp8 e4m3 tensor of the input's shape on its device");
  const int64_t words = (width / 128 + 3) / 4;
  const int64_t aligned_rows = (rows + 3) / 4 * 4;
  TORCH_CHECK(scales.scalar_type() == at::ScalarType::Int && scales.dim() == 3 && scales.size(0) == groups
                  && scales.size(1) == words && scales.size(2) == aligned_rows
                  && scales.stride(0) == words * aligned_rows && scales.stride(1) == aligned_rows
                  && scales.stride(2) == 1 && scales.device() == o.device(),
              "the scales are not int32 storage [groups, words, rows rounded up to 4] on the input's device");
  TORCH_CHECK(reinterpret_cast<std::uintptr_t>(scales.const_data_ptr()) % 16 == 0,
              "the scales are not 16-byte aligned");
  // why: the launch's grid counts blocks of 16 work items in 32 bits, and the kernel indexes groups and words in int
  TORCH_CHECK(rows * groups * (width / 128) / 16 < std::numeric_limits<uint32_t>::max(),
              "too many values for one launch");
  const c10::cuda::CUDAGuard guard(o.device());
  C10_CUDA_CHECK(launch_wo_a_quant(o.const_data_ptr(), values.mutable_data_ptr(), scales.mutable_data_ptr(), rows,
                                   groups, width, c10::cuda::getCurrentCUDAStream(o.get_device()).stream()));
}
"""


def scale_storage(rows: int, groups: int, width: int, *, device: torch.device) -> Tensor:
    """Uninitialised int32 storage for the packed scales of o [rows, groups, width], [groups, words, rows rounded up
    to 4], as SGLang allocates it; the quantiser writes every word of the frame's rows and none of the others."""
    words = -(-width // GEMM_BLOCK // E8M0_PER_WORD)
    aligned_rows = -(-rows // E8M0_PER_WORD) * E8M0_PER_WORD
    return torch.empty(groups, words, aligned_rows, dtype=torch.int32, device=device)


def quantise(o: Tensor) -> tuple[Tensor, Tensor]:
    """o [t, g, d] in bf16 quantised to fp8 e4m3 values [t, g, d] and packed scales [t, g, ceil(d / 512)], the view
    DeepGEMM reads of their storage (`reference.fp8_wo_a_quant`), in one launch."""
    contiguous = o.contiguous()
    if contiguous.data_ptr() % ALIGNMENT:
        # why: a view that starts inside an allocation; a copy starts at the allocator's own alignment
        contiguous = contiguous.clone()
    rows, groups, width = contiguous.shape
    values = torch.empty_like(contiguous, dtype=torch.float8_e4m3fn)
    storage = scale_storage(rows, groups, width, device=contiguous.device)
    quantise_into(contiguous, values, storage)
    return values, scale_view(storage, rows)


def scale_view(storage: Tensor, rows: int) -> Tensor:
    """The packed scales of the frame's `rows` rows in `storage` (`scale_storage`), [rows, groups, words], the view
    DeepGEMM's einsum reads, which leaves the storage's padding rows out."""
    return storage.transpose(-1, -2)[:, :rows].transpose(0, 1)


def quantise_into(o: Tensor, values: Tensor, storage: Tensor) -> None:
    """Write o's fp8 values into `values` and its packed scales into `storage` (`scale_storage`), leaving the storage's
    rows past o's as they were; on a device of an architecture the timing didn't measure, refused before anything
    builds or launches (`_extension`)."""
    _extension(o.device).quantise(o, values, storage)


def bind(device: torch.device) -> KernelBinding:
    """Build the extension for `device` once a process and name the kernel; a device of an architecture the timing
    didn't measure is refused, since the fp8 `wo_a` has no other kernel there (`_extension`)."""
    with torch.cuda.device(device):
        _extension(device)
    return KernelBinding(operator=OPERATOR, kernel=KERNEL, config="")


class UnmeasuredArchitectureError(RuntimeError):
    """The fp8 `wo_a` was asked of a CUDA device whose architecture its kernels weren't measured on."""

    def __init__(self, device: torch.device) -> None:
        self.device = device
        major, minor = ARCH
        super().__init__(
            f"the fp8 wo_a runs only on sm_{major}{minor}, which its timing measured, not on {device}; serve this "
            f"model's stages on sm_{major}{minor} cards, or take the model out of FP8_WO_A in "
            "plugins/deepseek_v4/config.py and out of FP8_WO_A's default in contracts/knobs.toml, a change to the "
            "code after which every stage of the model loads wo_a in bf16 on any card"
        )


@functools.cache
def _measured(device: torch.device) -> bool:
    """Whether `device` has the architecture the kernel is built for and was measured on."""
    return torch.cuda.get_device_capability(device) == ARCH


def _extension(device: torch.device) -> ModuleType:
    """The compiled extension for `device`, built once a process (`_built`), whichever path asks first, a stage's
    binding or a call; a device of an architecture the timing didn't measure is refused on either path, so no caller
    that skips the binding runs the kernel there."""
    if not _measured(device):
        raise UnmeasuredArchitectureError(device)
    return _built()


@functools.cache
def _built() -> ModuleType:
    """The compiled extension, built once a process, after its build folder is checked, and kept on disk by torch."""
    check_build_folder(build_folder(EXTENSION))
    # why: tvm-ffi installs only on a CUDA machine (the engine's `cuda` extra), and the vendored kernel includes its
    # headers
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
