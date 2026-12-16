"""DeepSeek V4's sparse attention over an fp8 attention state on a CUDA device: the state in FlashInfer's 584-byte
`fp8_ds_mla` rows and a bf16-math variant of FlashInfer's split-K decode kernel reading them, for a model
`config.FP8_ATTENTION_STATE` names.

The state. A row of a layer's attention state, its window ring and its compressed entries, holds the 448 non-rotary
values as fp8 e4m3 codes with one power-of-two scale for each 64, DeepSeek's `act_quant` rule, and the 64 rotary
values in bf16: 584 bytes against the 1,024 of the bf16 row, the layout vLLM's DeepSeek V4 keeps its cache in
(`fp8_ds_mla`). Rows come in pages of 64, [pages, 64, 584] uint8, each page its 64 rows' 576 data bytes (the 448 codes,
then the 64 rotary values) and then their 8 footer bytes (the 7 scale exponents as UE8M0 bytes and a zero pad), and
row n sits at page n // 64, slot n % 64, so a lane names the same row as in the bf16 state. The values are the bf16
state's: the bf16 path stores `act_quant`'s values, which are these codes times these scales exactly, since e4m3 has 3
mantissa bits and bf16 7 and a scale is a power of two. The ring insert writes the rows through vLLM's quantising
insert (`norm_rope_insert.rope_quant_insert`) and the compressor writes its entries through `store_rows`, both of which
quantise by `act_quant`'s rule, so neither runs `act_quant` first. The layout's sizes, the pages a state takes and the
shapes the kernel was measured at are `fp8_ds_mla_layout`'s, which runs without a GPU.

The kernel. `sparse_mla_decode_dsv4_bf16_kernel` is FlashInfer 0.7.3's DSV4 sparse MLA decode kernel
(`include/flashinfer/attention/sparse_mla_sm120/kernels/fp8_decode/decode.cuh`, BSD-3-Clause, NVIDIA) with its math in
bf16, vendored in `vendor/flashinfer/` (VENDOR-1) with the patch's two new files: its IO warp gathers each lane's 584
bytes with `cp.async.bulk` into a double buffer and its 8 math warps convert the e4m3 codes times their scales to bf16
for both products, q and the probabilities stay bf16, and the sums are fp32. FlashInfer's released kernel quantises q
and the probabilities to e4m3 and failed KERNEL-1 in its bake-off. The bf16 variant's bake-off on the RTX PRO 6000 ran
it at V4 Flash's and V4 Pro's attention shapes at 1 to 512 rows. Each split of a row's lanes, `chunks_per_block` chunks
of 64, runs as one block, and FlashInfer's merge kernel combines the splits with the head's sink.

Changed from FlashInfer: the launch. FlashInfer's host side (`execution/decode_launch.cuh`, `attention_binding.cu`)
takes tvm-ffi tensors and launches `chunk_capacity` splits, the most any row could take, of which every split past
`active_splits` writes its empty marker and returns, and the merge skips. The launcher here launches `active_splits`
alone, so the scratch holds `active_splits` partial rows where FlashInfer's holds `chunk_capacity`, and the merge sums
the same splits in the same order. The split count is FlashInfer's `resolve_wave_cpb` (`attention_resolve.cu`) with the
patch's rule: past 3 waves of blocks it takes one split a row. The extension compiles with torch's `load_inline` at the
first call or when a stage binds its kernels, with FlashInfer's nvcc flags for the module and, as FlashInfer's build
does, a newer CCCL's headers before the toolkit's (NVIDIA's CCCL wheel, `CCCL`), into torch's extension folder, which
is checked first as the routed experts' build folder is (`routed_experts_checks.check_build_folder`). Triton loads the
row writer through `importlib` at its first call.
"""

import functools
import importlib
import importlib.metadata
from pathlib import Path
from types import ModuleType
from typing import Final, cast

import torch
from torch import Tensor
from torch.utils import cpp_extension

from pluralis.engine.kernels.binding import KernelBinding
from pluralis.engine.kernels.routed_experts_checks import build_folder, check_build_folder

VENDOR: Final = Path(__file__).parent / "vendor" / "flashinfer" / "include"
# why: FlashInfer's `fastdiv.cuh` divides through CCCL's `cuda::fast_mod_div`, which CUDA 13.0's own CCCL (3.0.1)
# lacks; FlashInfer builds against the CCCL its wheel bundles (3.6.0), put before the toolkit's, and NVIDIA's
# header-only CCCL wheel at 13.3.5.0.6 (CCCL 3.5.0) holds that bundle's `fast_modulo_division.h` byte for byte
CCCL: Final = "nvidia-cuda-cccl"
CCCL_INCLUDE: Final = "nvidia/cu13/include/cccl"
WRITER: Final = "pluralis.engine.kernels.fp8_ds_mla_kernel"
# why: the name `load_inline` builds the extension under, which names its build folder
EXTENSION: Final = "fp8_ds_mla_attention"
OPERATOR: Final = "fp8_sparse_attention"
KERNEL: Final = "flashinfer.dsv4_bf16.sparse_mla_decode_dsv4_bf16_kernel"
MERGE: Final = "flashinfer.merge.sparse_mla_decode_dsv4_merge_kernel"
WRITE_OPERATOR: Final = "fp8_state_write"
WRITE_KERNEL: Final = "fp8_ds_mla_kernel.store_rows"
# why: the RTX PRO 6000's architecture, sm_120, the only one the bake-off measured the kernel on
ARCH: Final = (12, 0)
# why: FlashInfer's nvcc flags for its sparse MLA module (`jit/mla.py`, `gen_sparse_mla_sm120_module`, as the box's
# build file recorded them), torch's four half and bf16 operator macros undefined, which FlashInfer's build never
# defines, and the device's architecture-specific target
CUDA_FLAGS: Final = (
    "-O3",
    "-DNDEBUG",
    "--use_fast_math",
    "--expt-relaxed-constexpr",
    "-DFLASHINFER_ENABLE_F16",
    "-DFLASHINFER_ENABLE_BF16",
    "-DFLASHINFER_ENABLE_FP8_E4M3",
    "-DFLASHINFER_ENABLE_FP8_E5M2",
    "-DFLASHINFER_ENABLE_FP8_E8M0",
    "-DFLASHINFER_ENABLE_FP4_E2M1",
    "-U__CUDA_NO_HALF_OPERATORS__",
    "-U__CUDA_NO_HALF_CONVERSIONS__",
    "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
    "-U__CUDA_NO_HALF2_OPERATORS__",
    f"-gencode=arch=compute_{ARCH[0]}{ARCH[1]}a,code=sm_{ARCH[0]}{ARCH[1]}a",
)

LAUNCHER: Final = r"""
#include <flashinfer/attention/sparse_mla_sm120/execution/merge.cuh>
#include <flashinfer/attention/sparse_mla_sm120/kernels/dsv4_bf16/decode.cuh>

#include <cstdint>

namespace {

namespace sm120 = flashinfer::sparse_mla_sm120;

constexpr int PAGE_ROWS = 64;
constexpr int MERGE_THREADS = 64;
constexpr int VALUE_DIM = 512;

template <int HEADS>
cudaError_t launch(const void* q, const void* pages, const int32_t* lanes, void* partial, float* partial_lse,
                   void* out, const float* sink, int tokens, int topk, int splits, int chunks_per_block,
                   float scale, int64_t page_bytes, cudaStream_t stream) {
  auto kernel = sm120::sparse_mla_decode_dsv4_bf16_kernel<HEADS>;
  constexpr int SHARED = static_cast<int>(sm120::Dsv4Bf16DecodeSharedLayout::TOTAL_BYTES);
  cudaError_t result = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SHARED);
  if (result != cudaSuccess) {
    return result;
  }
  // no second cache: its pointers null, its lane count 0 and its page size the main one's, never divided by
  const Dsv4PageDivisors divisors{flashinfer::uint_fastdiv(PAGE_ROWS), flashinfer::uint_fastdiv(PAGE_ROWS)};
  const dim3 grid(tokens, HEADS / HPB, splits);
  kernel<<<grid, sm120::DecodeTileCfg<ModelType::DSV4>::BASE_BLOCK_THREADS, SHARED, stream>>>(
      static_cast<const bf16*>(q), static_cast<const uint8_t*>(pages), lanes, static_cast<bf16*>(partial),
      partial_lse, nullptr, nullptr, nullptr, nullptr, 0, PAGE_ROWS, 0, tokens, HEADS, topk, splits,
      chunks_per_block, scale, static_cast<size_t>(page_bytes), static_cast<size_t>(topk), 0, divisors);
  result = cudaGetLastError();
  if (result != cudaSuccess) {
    return result;
  }
  auto merge = sm120::sparse_mla_decode_dsv4_merge_kernel<HEADS, VALUE_DIM, MERGE_THREADS, VALUE_DIM / MERGE_THREADS>;
  merge<<<dim3(tokens, HEADS), MERGE_THREADS, static_cast<size_t>(splits) * sizeof(float), stream>>>(
      static_cast<const bf16*>(partial), partial_lse, static_cast<bf16*>(out), nullptr, sink, tokens, splits, HEADS,
      HEADS, 0, 1.0f);
  return cudaGetLastError();
}

}  // namespace

cudaError_t launch_fp8_ds_mla(const void* q, const void* pages, const int32_t* lanes, void* partial,
                              float* partial_lse, void* out, const float* sink, int heads, int tokens, int topk,
                              int splits, int chunks_per_block, float scale, int64_t page_bytes,
                              cudaStream_t stream) {
  if (heads == 64) {
    return launch<64>(q, pages, lanes, partial, partial_lse, out, sink, tokens, topk, splits, chunks_per_block,
                      scale, page_bytes, stream);
  }
  return launch<128>(q, pages, lanes, partial, partial_lse, out, sink, tokens, topk, splits, chunks_per_block, scale,
                     page_bytes, stream);
}
"""

BINDING: Final = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime_api.h>

#include <cstdint>

cudaError_t launch_fp8_ds_mla(const void* q, const void* pages, const int32_t* lanes, void* partial,
                              float* partial_lse, void* out, const float* sink, int heads, int tokens, int topk,
                              int splits, int chunks_per_block, float scale, int64_t page_bytes,
                              cudaStream_t stream);

namespace {

constexpr int64_t CHUNK = 64;
constexpr int64_t HEADS_PER_BLOCK = 16;
constexpr int64_t MAX_WAVES = 3;

// FlashInfer's resolve_wave_cpb (csrc/sparse_mla_sm120/attention_resolve.cu) with no count asked for: the most chunks
// a block whose launch fills its last wave of blocks best within 3 waves; then the patch's rule, one split a row,
// where even one chunk a block takes more than 3 waves
int64_t chunks_per_block(int64_t tokens, int64_t head_blocks, int64_t chunks, int64_t sms) {
  const int64_t per_token_head = tokens * head_blocks;
  if ((per_token_head + sms - 1) / sms > MAX_WAVES) {
    return chunks;
  }
  int64_t chosen = 1;
  float best_gap = 2.0f;
  for (int64_t candidate = 1; candidate <= chunks; ++candidate) {
    const int64_t active = per_token_head * ((chunks + candidate - 1) / candidate);
    const int64_t waves = (active + sms - 1) / sms;
    if (waves > MAX_WAVES) {
      continue;
    }
    const float gap = static_cast<float>(waves) - static_cast<float>(active) / static_cast<float>(sms);
    if (gap < best_gap - 1e-6f || (gap < best_gap + 1e-6f && candidate > chosen)) {
      best_gap = gap;
      chosen = candidate;
    }
  }
  return chosen;
}

}  // namespace

torch::Tensor attend(const torch::Tensor& q, const torch::Tensor& pages, const torch::Tensor& lanes,
                     const torch::Tensor& sink, double scale) {
  TORCH_CHECK(q.is_cuda() && q.scalar_type() == at::ScalarType::BFloat16 && q.dim() == 3 && q.size(2) == 512
                  && q.is_contiguous() && (q.size(1) == 64 || q.size(1) == 128),
              "the query is not a contiguous bf16 [rows, 64 or 128 heads, 512] tensor on a CUDA device");
  TORCH_CHECK(pages.scalar_type() == at::ScalarType::Byte && pages.dim() == 3 && pages.size(1) == 64
                  && pages.size(2) == 584 && pages.is_contiguous() && pages.device() == q.device(),
              "the state is not contiguous uint8 pages [pages, 64, 584] on the query's device");
  TORCH_CHECK(lanes.scalar_type() == at::ScalarType::Int && lanes.dim() == 2 && lanes.size(0) == q.size(0)
                  && lanes.is_contiguous() && lanes.size(1) > 0 && lanes.device() == q.device(),
              "the lanes are not contiguous int32 [rows, lanes] on the query's device");
  TORCH_CHECK(sink.scalar_type() == at::ScalarType::Float && sink.dim() == 1 && sink.size(0) == q.size(1)
                  && sink.is_contiguous() && sink.device() == q.device(),
              "the sink is not a contiguous fp32 [heads] tensor on the query's device");
  const int64_t tokens = q.size(0);
  const int64_t heads = q.size(1);
  const int64_t topk = lanes.size(1);
  auto out = torch::empty_like(q);
  if (tokens == 0) {
    return out;
  }
  const c10::cuda::CUDAGuard guard(q.device());
  const int64_t sms = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
  const int64_t chunks = (topk + CHUNK - 1) / CHUNK;
  const int64_t per_block = chunks_per_block(tokens, heads / HEADS_PER_BLOCK, chunks, sms);
  const int64_t splits = (chunks + per_block - 1) / per_block;
  auto partial = torch::empty({tokens, heads, splits, 512}, q.options());
  auto partial_lse = torch::empty({tokens, heads, splits}, q.options().dtype(at::ScalarType::Float));
  C10_CUDA_CHECK(launch_fp8_ds_mla(q.const_data_ptr(), pages.const_data_ptr(), lanes.const_data_ptr<int32_t>(),
                                   partial.mutable_data_ptr(), partial_lse.mutable_data_ptr<float>(),
                                   out.mutable_data_ptr(), sink.const_data_ptr<float>(), static_cast<int>(heads),
                                   static_cast<int>(tokens), static_cast<int>(topk), static_cast<int>(splits),
                                   static_cast<int>(per_block), static_cast<float>(scale), pages.stride(0),
                                   c10::cuda::getCurrentCUDAStream(q.get_device()).stream()));
  return out;
}
"""


def attend(q: Tensor, state: Tensor, sink: Tensor, lanes: Tensor, softmax_scale: float) -> Tensor:
    """Each head of each query q [1, s, heads, 512] in bf16 over the rows of the fp8 state [pages, 64, 584] uint8 its
    lanes [1, s, k] int32 name, -1 for none, with the head's sink, fp32 [heads], in the softmax's denominator, [1, s,
    heads, 512] in bf16 (`reference.sparse_attention` over the state's values)."""
    return _extension().attend(q[0], state, lanes[0], sink, softmax_scale).unsqueeze(0)


def store_rows(state: Tensor, index: Tensor, rows: Tensor, *, offset: int = 0) -> None:
    """Write rows [1, n, 512] in bf16 into the rows `offset` + `index` [n] int64 of the fp8 state [pages, 64, 584]
    uint8, each row's 448 non-rotary values quantised by `act_quant`'s rule with power-of-two scales, as codes and
    scale bytes, and its 64 rotary values as they are. The indices are distinct, as `kernels.scatter_rows` takes
    them; the offset is added in the kernel, so a compressor's entries need no launch to place them."""
    importlib.import_module(WRITER).launch(state, index, rows, offset)


def bind(device: torch.device) -> tuple[KernelBinding, ...]:
    """Build the extension for `device` once a process and name the kernels an fp8 state's attention and writes run;
    a device of an architecture the bake-off didn't measure is refused, since an fp8 state has no other reader
    there."""
    if not _measured(device):
        raise UnmeasuredArchitectureError(device)
    with torch.cuda.device(device):
        _extension()
    return (
        KernelBinding(operator=OPERATOR, kernel=KERNEL, config="splits=wave-rule"),
        KernelBinding(operator=OPERATOR, kernel=MERGE, config=""),
        KernelBinding(operator=WRITE_OPERATOR, kernel=WRITE_KERNEL, config=""),
    )


class UnmeasuredArchitectureError(RuntimeError):
    """An fp8 attention state was asked of a CUDA device whose architecture its kernel wasn't measured on."""

    def __init__(self, device: torch.device) -> None:
        self.device = device
        major, minor = ARCH
        super().__init__(
            f"the fp8 attention state runs only on sm_{major}{minor}, which its bake-off measured, not on {device}; "
            f"serve this model's stages on sm_{major}{minor} cards, or take the model out of FP8_ATTENTION_STATE in "
            "plugins/deepseek_v4/config.py and out of its row in contracts/knobs.toml, a change to the code after "
            "which every stage of the model holds the bf16 state on any card"
        )


@functools.cache
def _measured(device: torch.device) -> bool:
    """Whether `device` has the architecture the kernel is built for and was measured on."""
    return torch.cuda.get_device_capability(device) == ARCH


@functools.cache
def _extension() -> ModuleType:
    """The compiled extension, built once a process, after its build folder is checked, and kept on disk by torch."""
    check_build_folder(build_folder(EXTENSION))
    # why: `load_inline` returns the module, not its path, when `is_python_module` is True, its default
    return cast(
        "ModuleType",
        cpp_extension.load_inline(
            name=EXTENSION,
            cpp_sources=BINDING,
            cuda_sources=LAUNCHER,
            functions=["attend"],
            extra_cuda_cflags=list(CUDA_FLAGS),
            extra_include_paths=[str(_cccl_include()), str(VENDOR)],
            # why: torch's headers stay out of the launcher, which includes FlashInfer's alone
            no_implicit_headers=True,
            verbose=False,
        ),
    )


def _cccl_include() -> Path:
    """The include folder of NVIDIA's CCCL wheel (`CCCL`), which the build puts before the toolkit's own CCCL, as
    FlashInfer's build puts the CCCL it bundles."""
    return Path(str(importlib.metadata.distribution(CCCL).locate_file(CCCL_INCLUDE)))
