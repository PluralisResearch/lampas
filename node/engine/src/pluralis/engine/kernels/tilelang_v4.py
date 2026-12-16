"""This module provides DeepSeek V4's operators on a CUDA device, whose block-FP8 GEMM MiMo-V2's dense projections
also run. They are DeepSeek's own tilelang kernels and fast_hadamard_transform, behind typed wrappers.

Precedent: DeepSeek's `inference/kernel.py` (MIT), vendored byte for byte in `vendor/deepseek_v4/` (VENDOR-1), and its
callers in `inference/model.py`, which give each kernel its arguments: `linear` for the activation's quantisation and
the two GEMMs; the attention, the compressor and the indexer for the in-place quantisers and the sparse attention;
`rotate_activation` for the Hadamard rotation; and `Block.hc_pre` for the Sinkhorn split. The rotation is
fast_hadamard_transform (BSD-3-Clause, Tri Dao), which `tools/gpu-setup` builds from a pinned commit for the machine's
GPU. Each wrapper passes what DeepSeek's caller passes, so the plugin and the GPU oracle run the same kernels on the
same arguments (MODEL-1 to MODEL-3 on a CUDA device), and KERNEL-1 holds each kernel to its CPU reference. Changed from
DeepSeek's calls: a GEMM returns bf16 whatever torch's default dtype is, where `kernel.py` gives its output the default
dtype and DeepSeek's model runs under bf16, so the wrappers call its kernel factories with a bf16 output of their own;
a GEMM reads its two scales' dtype from the activation's scales, where DeepSeek's model passes the configured scale
dtype, the same one; the in-place fp8 quantiser keeps float32 scales, which it discards, since its output does not
depend on how the kernel stores them; and the packed fp4 quantiser allocates its output as bytes viewed as fp4, as the
CPU reference does, since under deterministic algorithms torch fills a new tensor and has no fill for fp4. The sparse
attention runs DeepSeek's kernel where the shared memory it declares fits the GPU's per block (`deepseek_fits`), and is
refused elsewhere (`SharedMemoryError`): on sm_120 that is V4 Flash's 64 heads of 512 and V4 Pro's 128, whose CUDA
stages attend over an fp8 state instead (`fp8_ds_mla`). Both modules load at the first call: `kernel.py` imports
tilelang at module scope, and tilelang and the Hadamard extension exist only on a CUDA machine (the engine's `cuda`
extra and `tools/gpu-setup`). tilelang compiles a kernel at its first call with each new configuration and keeps it for
the process. The operands are contiguous where `kernel.py` asserts it, as every caller in the layer code makes them.
"""

import functools
import importlib
from collections.abc import Callable
from types import ModuleType
from typing import Any, Final

import torch
from torch import Tensor

DEEPSEEK: Final = "pluralis.engine.kernels.vendor.deepseek_v4.kernel"
HADAMARD: Final = "fast_hadamard_transform"
# why: kernel.py rounds a scale to a power of two for any scale_fmt but None; DeepSeek's configurations name it "ue8m0"
ROUND_TO_POWER_OF_TWO: Final = "ue8m0"
E8M0: Final = torch.float8_e8m0fnu
# why: `sparse_attn_kernel`'s tiling in kernel.py, 64 cached rows a step of its online softmax, and its wrapper's
# padding of the heads up to 16, the MMA's rows
DEEPSEEK_BLOCK: Final = 64
DEEPSEEK_MIN_HEADS: Final = 16
BF16_BYTES: Final = 2


@functools.cache
def _deepseek() -> ModuleType:
    """DeepSeek's `kernel.py`, imported at the first call on a CUDA device."""
    return importlib.import_module(DEEPSEEK)


@functools.cache
def _hadamard() -> ModuleType:
    """fast_hadamard_transform, imported at the first rotation on a CUDA device."""
    return importlib.import_module(HADAMARD)


def act_quant(x: Tensor, block_size: int, *, round_scale: bool) -> None:
    """Simulate fp8 e4m3 in place, with one scale per `block_size` elements of the last dim (`kernel.py`'s `act_quant`
    with `inplace=True`). `x` may be a view."""
    _deepseek().act_quant(x, block_size, ROUND_TO_POWER_OF_TWO if round_scale else None, torch.float32, True)


def fp8_quant(x: Tensor, block_size: int, *, round_scale: bool, scale_dtype: torch.dtype) -> tuple[Tensor, Tensor]:
    """Quantise to fp8 e4m3: the values, and one scale per `block_size` elements of the last dim in `scale_dtype`
    (`kernel.py`'s `act_quant`)."""
    values, scales = _deepseek().act_quant(x, block_size, ROUND_TO_POWER_OF_TWO if round_scale else None, scale_dtype)
    return values, scales


def fp4_simulate(x: Tensor, block_size: int) -> None:
    """Simulate fp4 e2m1 in place, one power-of-two scale per `block_size` elements (`kernel.py`'s `fp4_act_quant`
    with `inplace=True`)."""
    _deepseek().fp4_act_quant(x, block_size, True)


def fp4_quant(x: Tensor, block_size: int) -> tuple[Tensor, Tensor]:
    """Quantise to packed fp4 e2m1, [..., n / 2] as `float4_e2m1fn_x2`, with one e8m0 scale per `block_size` elements
    (`kernel.py`'s `fp4_act_quant` on its kernel factory, the packed output allocated as bytes)."""
    width = x.size(-1)
    contiguous = x.contiguous()
    values = contiguous.new_empty(*x.shape[:-1], width // 2, dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
    scales = contiguous.new_empty(*x.shape[:-1], width // block_size, dtype=E8M0)
    kernel = _deepseek().fp4_quant_kernel(width, block_size, inplace=False)
    kernel(contiguous.view(-1, width), values.view(-1, width // 2), scales.view(-1, width // block_size))
    return values, scales


def _gemm(build: Callable[..., Any], a: Tensor, a_scale: Tensor, b: Tensor, b_scale: Tensor) -> Tensor:
    """`kernel.py`'s GEMM wrapper on the kernel `build` makes, with its output in bf16. It computes a [..., k] times b
    [n, ...] transposed, [..., n]."""
    width, rows = a.size(-1), b.size(0)
    count = a.numel() // width
    kernels = _deepseek()
    scale_type = kernels.FE8M0 if a_scale.dtype == E8M0 else kernels.FP32
    out = a.new_empty(*a.shape[:-1], rows, dtype=torch.bfloat16)
    kernel = build(rows, width, scale_dtype=scale_type)
    kernel(a.view(count, width), b, out.view(count, rows), a_scale.view(count, -1), b_scale)
    return out


def fp8_gemm(a: Tensor, a_scale: Tensor, b: Tensor, b_scale: Tensor) -> Tensor:
    """a [..., k] in fp8 e4m3 with a_scale [..., k / 128], times b [n, k] in fp8 e4m3 with b_scale [n / 128, k / 128],
    transposed, giving [..., n] in bf16 (`kernel.py`'s `fp8_gemm_kernel`)."""
    return _gemm(_deepseek().fp8_gemm_kernel, a, a_scale, b, b_scale)


def fp4_gemm(a: Tensor, a_scale: Tensor, b: Tensor, b_scale: Tensor) -> Tensor:
    """a [..., k] in fp8 e4m3 with a_scale [..., k / 128], times b [n, k / 2] in packed fp4 e2m1 with b_scale
    [n, k / 32] in e8m0, transposed, giving [..., n] in bf16 (`kernel.py`'s `fp4_gemm_kernel`)."""
    return _gemm(_deepseek().fp4_gemm_kernel, a, a_scale, b, b_scale)


def hadamard(x: Tensor) -> Tensor:
    """The orthonormal Hadamard rotation of the last dim, a power of two, in bf16 (`rotate_activation`)."""
    return _hadamard().hadamard_transform(x, scale=x.size(-1) ** -0.5)


@functools.cache
def _shared_limit(device_index: int) -> int:
    """The opt-in shared memory per block, in bytes, of a CUDA device: the most a kernel launch may ask for."""
    return torch.cuda.get_device_properties(device_index).shared_memory_per_block_optin


def deepseek_shared_bytes(heads: int, head_dim: int) -> int:
    """The shared memory, in bytes, that DeepSeek's `sparse_attn_kernel` declares for one thread block at `heads`
    heads of `head_dim`, the heads padded to 16 as its wrapper pads them: its four bf16 buffers, q_shared and o_shared
    [h, d], kv_shared [64, d] and acc_s_cast [h, 64], counted as if all four were live at once. tilelang lays
    o_shared, first written after the loop, over q_shared, last read inside it, and adds a workspace for the row
    reductions smaller than the h x d x 2 bytes that reuse frees, so the kernel asks for less than this count."""
    padded = max(heads, DEEPSEEK_MIN_HEADS)
    return BF16_BYTES * (2 * padded * head_dim + DEEPSEEK_BLOCK * head_dim + padded * DEEPSEEK_BLOCK)


def deepseek_fits(heads: int, head_dim: int, device: torch.device) -> bool:
    """Whether the engine runs DeepSeek's sparse attention kernel on CUDA `device` at `heads` heads of `head_dim`:
    the shared memory its buffers declare, counted as if all were live (`deepseek_shared_bytes`, more than the kernel
    asks for), is within the device's opt-in shared memory per block."""
    return deepseek_shared_bytes(heads, head_dim) <= _shared_limit(_index(device))


def sparse_attention(q: Tensor, kv: Tensor, sink: Tensor, indices: Tensor, softmax_scale: float) -> Tensor:
    """Attention of q [b, s, h, d] over the kv [b, n, d] rows each query's int32 indices [b, s, k] name, -1 for none,
    with a per-head sink in fp32, by `kernel.py`'s `sparse_attn`. A shape whose kernel doesn't fit the GPU's shared
    memory per block (`deepseek_fits`) is refused before any launch (`SharedMemoryError`)."""
    heads, head_dim = q.size(2), q.size(3)
    if not deepseek_fits(heads, head_dim, q.device):
        raise SharedMemoryError(heads, head_dim, q.device)
    return _deepseek().sparse_attn(q, kv, sink, indices, softmax_scale)


def _index(device: torch.device) -> int:
    """The index of CUDA `device`, the current device's where it names none."""
    return torch.cuda.current_device() if device.index is None else device.index


class SharedMemoryError(RuntimeError):
    """DeepSeek's sparse attention kernel's buffers, counted as if all were live, take more shared memory a block at a
    shape than a CUDA device allows, so the engine doesn't start it there. A V4 model's CUDA stages on sm_120 attend
    over an fp8 state (`fp8_ds_mla`), which a model `FP8_ATTENTION_STATE` names; a model it doesn't name meets this at
    its stage's warm-up, before it serves."""

    def __init__(self, heads: int, head_dim: int, device: torch.device) -> None:
        self.heads = heads
        self.head_dim = head_dim
        self.device = device
        need, limit = deepseek_shared_bytes(heads, head_dim), _shared_limit(_index(device))
        super().__init__(
            f"refused: DeepSeek's sparse attention kernel declares {need:,} B of shared memory a block for {heads} "
            f"heads of {head_dim} and {device} allows {limit:,} B; name the model in FP8_ATTENTION_STATE "
            "(plugins/deepseek_v4/config.py) so its stages attend over an fp8 state on an sm_120 card, or serve it on "
            "a card with more shared memory per block"
        )


def hc_split_sinkhorn(
    mixes: Tensor, hc_scale: Tensor, hc_base: Tensor, hc_mult: int, iterations: int, eps: float
) -> tuple[Tensor, Tensor, Tensor]:
    """The hyper-connection mixer split into (pre, post, comb), comb by Sinkhorn rounds (`kernel.py`'s
    `hc_split_sinkhorn`)."""
    pre, post, comb = _deepseek().hc_split_sinkhorn(mixes, hc_scale, hc_base, hc_mult, iterations, eps)
    return pre, post, comb
