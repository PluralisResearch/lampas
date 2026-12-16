"""V4's dense fp8 projections on a CUDA device by DeepGEMM's block-scaled fp8 GEMM (`fp8_gemm_nt`), the form a stage
runs behind `config.DEEP_GEMM_FP8_GEMM` at each projection shape and row count where the released-kernel bake-off,
rerun on the joined projections, timed it faster than DeepSeek's tilelang GEMM (`serves`), with DeepSeek's GEMM
(`kernels.fp8_gemm`) everywhere else.

Precedent: vLLM 0.33.0's `DeepGemmFp8BlockScaledMMKernel` (`model_executor/kernels/linear/scaled_mm/deep_gemm.py`),
which puts each fp8 weight's 128 x 128 block scales into DeepGEMM's layout once at load
(`deepgemm_post_process_fp8_weight_block`) and calls `fp8_gemm_nt` with the activation's packed scales; DeepGEMM is
vLLM's fork at 0820030 (`deep_gemm_library`), with programmatic dependent launch off. On sm_120 the call runs
`sm120_fp8_fp4_gemm_1d1d`, which reads both operands' scales one per row and per 128 values, four e8m0 to an int32
word, rows innermost, and at 16 rows or fewer swaps the operands inside the call. The load puts each weight's block
scales into that layout once (`weight_scales`, each row its block's copy), so the call runs no transform and no
gather. Changed from vLLM: the activation's scales come from SGLang's group quantiser (`kernels.fp8_quant`), e8m0
[rows, k / 128] in row order, where vLLM's quantiser writes DeepGEMM's layout, so one transposing copy packs them; and
PDL is off, where vLLM's first DeepGEMM call turns it on.

DeepGEMM compiles each kernel with nvcc at its first call of a configuration, and with the operands swapped at 16
rows or fewer the row count is one of the compiled dimensions, so a stage builds the GEMM when it binds its kernels
(`bind`), at each row count its frames take, as SGLang's `compile_deep_gemm` runs every width before its server
serves. A kernel then loads from DeepGEMM's cache and none compiles inside a graph capture or a request.

The cells it serves (`SERVED`) are the bake-off's, each projection shape [out, in] of V4 Flash 0731 and V4 Pro 0813 as
the stage runs it, the joined pairs included, at the widths 1, 4, 6, 32, 128 and 512 where it served under the 4-ulp
floor: faster than DeepSeek's GEMM beyond both arms' p10 to p90 spread with a bound saving above 0 over 5 rounds, and
passing KERNEL-1, MARGIN-1, REPEAT, DRAFTS-1 and the graph capture. A row count between two measured widths serves only
where both of them do, and none past 512 does, since DeepGEMM changes its kernel with the rows (its swapped tile at 16
rows or fewer, another kernel above 32). So V4 Flash's `wo_b` and the drafter's `main_proj`, which served at 1 to 32
rows and at 512 but not at 128, serve at 1 to 32 and at 512 alone; the shapes that first served at 128 serve from 128;
and the shapes that served only at 512 serve there alone.
"""

import functools
from collections.abc import Iterable
from typing import Final

import torch
from torch import Tensor

from pluralis.engine.kernels import deep_gemm_library, reference
from pluralis.engine.kernels.binding import KernelBinding
from pluralis.engine.kernels.reference import E8M0_PER_WORD

OPERATOR: Final = "fp8_gemm"
KERNEL: Final = "deep_gemm.fp8_gemm_nt"
DEEPSEEK: Final = "deepseek_v4.kernel.fp8_gemm_kernel"
# why: the RTX PRO 6000's architecture, sm_120, the only one the bake-off measured DeepGEMM on
ARCH: Final = (12, 0)
# why: the bake-off's cells that served under the 4-ulp floor, each projection shape [out, in] with the row ranges,
# both ends measured, where DeepGEMM serves it; each line's comment names the projection and the widths that served
SERVED: Final[dict[tuple[int, int], tuple[tuple[int, int], ...]]] = {
    (1536, 4096): ((1, 512),),  # why: V4 Flash's wq_a with wkv served at 1, 4, 6, 32, 128 and 512 rows
    (4096, 8192): ((1, 32), (512, 512)),  # why: V4 Flash's wo_b served at 1, 4, 6, 32 and 512
    (4096, 12288): ((1, 32), (512, 512)),  # why: V4 Flash's drafter's main_proj served at 1, 4, 6, 32 and 512
    (32768, 1024): ((128, 512),),  # why: V4 Flash's wq_b served at 128 and 512
    (8192, 1024): ((128, 512),),  # why: V4 Flash's indexer's wq_b served at 128 and 512
    (4096, 4096): ((512, 512),),  # why: V4 Flash's shared expert's w1 with w3 served at 512
    (4096, 2048): ((512, 512),),  # why: V4 Flash's shared expert's w2 served at 512
    (2048, 7168): ((1, 512),),  # why: V4 Pro's wq_a with wkv served at 1, 4, 6, 32, 128 and 512
    (7168, 21504): ((1, 512),),  # why: V4 Pro's drafter's main_proj served at 1, 4, 6, 32, 128 and 512
    (8192, 1536): ((128, 512),),  # why: V4 Pro's indexer's wq_b served at 128 and 512
    (6144, 7168): ((128, 512),),  # why: V4 Pro's shared expert's w1 with w3 served at 128 and 512
    (7168, 16384): ((128, 512),),  # why: V4 Pro's wo_b served at 128 and 512
    (65536, 1536): ((128, 512),),  # why: V4 Pro's wq_b served at 128 and 512
    (7168, 3072): ((512, 512),),  # why: V4 Pro's shared expert's w2 served at 512
}


def serves(n: int, k: int, rows: int) -> bool:
    """Whether DeepGEMM computes a projection [n, k] over `rows` rows on the measured architecture (`SERVED`)."""
    return any(low <= rows <= high for low, high in SERVED.get((n, k), ()))


def measured(n: int, k: int, device: torch.device) -> bool:
    """Whether a projection [n, k] on `device` serves at some row count: a CUDA device of the measured architecture
    and a shape with a served cell."""
    return device.type == "cuda" and (n, k) in SERVED and _measured_architecture(device)


def weight_scales(scale: Tensor, rows: int) -> Tensor:
    """A weight's stored block scales [ceil(rows / 128), k / 128] in e8m0 as DeepGEMM reads them, each row its block's
    copy packed four to an int32 word, [rows, ceil(k / 512)] stored rows innermost (`reference.wo_a_weight_scales`, for
    which a dense weight is one group of `rows` rows), on the scales' own device."""
    return reference.wo_a_weight_scales(scale, 1, rows)[0]


def weight_scale_bytes(rows: int, k: int) -> int:
    """The bytes `weight_scales` holds for a weight [rows, k]: one int32 word for every four of a row's scales."""
    return rows * -(-k // (reference.GEMM_BLOCK * E8M0_PER_WORD)) * torch.int32.itemsize


def gemm(a: Tensor, a_scale: Tensor, b: Tensor, b_scale: Tensor) -> Tensor:
    """a [..., k] in fp8 e4m3 on a CUDA device with e8m0 scales a_scale [..., k / 128] in row order, k a multiple of
    512, times b [n, k] in fp8 e4m3 with its scales in DeepGEMM's layout (`weight_scales`), transposed, giving [..., n]
    in bf16 by DeepGEMM's `fp8_gemm_nt`."""
    width, n = a.size(-1), b.size(0)
    rows = a.numel() // width
    # why: four e8m0 scales of a row are one int32 word, the lowest group in the low byte, as DeepGEMM packs them; the
    # copy into storage rows innermost, its column stride rows rounded up to 4 (16 bytes, TMA's alignment), is the
    # transposition DeepGEMM's layout needs
    words = a_scale.reshape(rows, -1).view(torch.int32)
    stride = -(-rows // E8M0_PER_WORD) * E8M0_PER_WORD
    packed = torch.empty_strided(words.shape, (1, stride), dtype=torch.int32, device=a.device).copy_(words)
    out = a.new_empty(rows, n, dtype=torch.bfloat16)
    deep_gemm_library.library().fp8_gemm_nt((a.reshape(rows, width), packed), (b, b_scale), out)
    return out.view(*a.shape[:-1], n)


def bind(shapes: Iterable[tuple[int, int]], device: torch.device, *, rows: Iterable[int]) -> tuple[KernelBinding, ...]:
    """Import DeepGEMM on `device` once a process where a shape serves, build its GEMM at each such shape by running
    it once at each row count of `rows` the shape serves (`_build_on_device`), so each count's kernel compiles here,
    and name what each dense fp8 projection shape [n, k] runs: DeepGEMM at its served rows, or DeepSeek's GEMM at a
    shape without a served cell or on another architecture."""
    unique, counts = sorted(set(shapes)), sorted(set(rows))
    bindings = tuple(_binding(n, k, device) for n, k in unique)
    if any(binding.kernel == KERNEL for binding in bindings):
        deep_gemm_library.library()
    for n, k in unique:
        served = [count for count in counts if serves(n, k, count)]
        if served and measured(n, k, device):
            _build_on_device(n, k, device, served)
    return bindings


def _build_on_device(n: int, k: int, device: torch.device, counts: list[int]) -> None:
    """Build DeepGEMM's GEMM for a weight [n, k] at each row count of `counts` by running `gemm` once there, as a
    projection runs it, over zero activations and a zero weight in fp8 with zero e8m0 scales, a byte of zeros being 0
    in e4m3 and 2^-127 in e8m0, the weight's scales in DeepGEMM's layout as the load puts them (`weight_scales`)."""
    blocks = k // reference.GEMM_BLOCK
    with torch.cuda.device(device):
        weight = torch.zeros(n, k, dtype=torch.uint8, device=device).view(torch.float8_e4m3fn)
        stored = torch.zeros(-(-n // reference.GEMM_BLOCK), blocks, dtype=torch.uint8, device=device)
        scales = weight_scales(stored, n)
        for count in counts:
            values = torch.zeros(count, k, dtype=torch.uint8, device=device).view(torch.float8_e4m3fn)
            value_scales = torch.zeros(count, blocks, dtype=torch.uint8, device=device).view(torch.float8_e8m0fnu)
            gemm(values, value_scales, weight, scales)


def _binding(n: int, k: int, device: torch.device) -> KernelBinding:
    """The kernel one shape runs, with its served rows or why DeepSeek's GEMM keeps it."""
    shape = f"shape={n}x{k}"
    if not _measured_architecture(device):
        return KernelBinding(operator=OPERATOR, kernel=DEEPSEEK, config=f"{shape},unmeasured-architecture")
    if (n, k) not in SERVED:
        return KernelBinding(operator=OPERATOR, kernel=DEEPSEEK, config=f"{shape},unserved-shape")
    rows = "+".join(f"{low}-{high}" for low, high in SERVED[n, k])
    return KernelBinding(operator=OPERATOR, kernel=KERNEL, config=f"{shape},rows={rows},pdl=off")


@functools.cache
def _measured_architecture(device: torch.device) -> bool:
    """Whether `device` is a CUDA device with the architecture DeepGEMM's cells were measured on."""
    return device.type == "cuda" and torch.cuda.get_device_capability(device) == ARCH
