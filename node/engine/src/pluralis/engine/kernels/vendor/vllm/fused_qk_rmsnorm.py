# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""vLLM's fused q and kv RMSNorm: one launch over a frame's rows, grid (rows, 2), program 0 normalising the query
latent and program 1 the key-value latent, each row in fp32 with one cast at the store.

Copied from vLLM v0.33.0 (tag v0.33.0, commit 4ba787ec9959e566d3b587a796dff07673324da5), Apache-2.0 (LICENSE), file
`vllm/models/common/ops/fused_qk_rmsnorm.py`: `fused_q_kv_rmsnorm_kernel` is `FusedQKVRMSNormKernel.kernel` (lines
33-90) and `fused_q_kv_rmsnorm` is upstream's `fused_q_kv_rmsnorm` (lines 195-221) launching it with the grid, block
and warps `FusedQKVRMSNormKernel.__call__` computes (lines 166-192). Changed: the kernel is a module-level `@triton.jit`
function named `fused_q_kv_rmsnorm_kernel`, so a profile names it, without `@staticmethod`, its lines dedented by four
spaces; the warm-up machinery (`VllmTritonJitKernel`, `kernel_launcher`, `next_power_of_2` from `vllm.utils`) is a
plain Triton launch with `triton.next_power_of_2`; and `launch_pdl` is False, so the kernel waits for its producer in
stream order. The kernel's other lines are unchanged.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def fused_q_kv_rmsnorm_kernel(
    q_ptr,
    q_out_ptr,
    q_weight_ptr,
    q_in_stride,
    q_out_stride,
    kv_ptr,
    kv_out_ptr,
    kv_weight_ptr,
    kv_in_stride,
    kv_out_stride,
    eps,
    Q_SIZE: tl.constexpr,
    KV_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    launch_pdl: tl.constexpr,
):
    # num_tokens goes on grid-x (max 2**31 - 1); task goes on grid-y.
    # CUDA's grid-y/z are capped at 65535, so putting num_tokens there crashes
    # the launch at max-num-batched-tokens >= 65536 with "invalid argument".
    # int64: q_in_stride can be ~24K (128 heads × 192) and overflows int32
    # past num_tokens ~87K under large chunked prefill.
    token_idx = tl.program_id(0).to(tl.int64)
    pid_task = tl.program_id(1)

    if pid_task == 0:
        SIZE = Q_SIZE
        row_in = q_ptr + token_idx * q_in_stride
        weight_ptr = q_weight_ptr
        row_out = q_out_ptr + token_idx * q_out_stride
    else:
        SIZE = KV_SIZE
        row_in = kv_ptr + token_idx * kv_in_stride
        weight_ptr = kv_weight_ptr
        row_out = kv_out_ptr + token_idx * kv_out_stride

    # RMSNorm in fp32 throughout — matches
    # csrc/layernorm_kernels.cu's
    # `(scalar_t)(x * s_variance * w)` and DeepseekV4's compressor kernel, which
    # keep x, rrms, and w all in fp32 and perform a single cast at store.
    block = tl.arange(0, BLOCK_SIZE)
    mask = block < SIZE
    # The weight load does not depend on the producer's output, so issue it
    # before the PDL wait: gamma streams in while the producer finishes,
    # leaving a single dependent global round trip (x) after the wait.
    w = tl.load(weight_ptr + block, mask=mask, other=0.0).to(tl.float32)

    if launch_pdl:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()

    x = tl.load(row_in + block, mask=mask, other=0.0).to(tl.float32)
    variance = tl.sum(x * x, axis=0) / SIZE
    rrms = tl.rsqrt(variance + eps)
    y = x * rrms * w
    tl.store(row_out + block, y.to(row_out.dtype.element_ty), mask=mask)


def fused_q_kv_rmsnorm(
    qr: torch.Tensor,
    kv: torch.Tensor,
    q_weight: torch.Tensor,
    kv_weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    assert qr.ndim == 2 and kv.ndim == 2
    assert qr.shape[0] == kv.shape[0], (
        f"token dim mismatch: qr={qr.shape}, kv={kv.shape}"
    )
    assert qr.stride(-1) == 1 and kv.stride(-1) == 1
    assert q_weight.is_contiguous() and kv_weight.is_contiguous()

    qr_out = torch.empty(qr.shape, dtype=qr.dtype, device=qr.device)
    kv_out = torch.empty(kv.shape, dtype=kv.dtype, device=kv.device)
    if qr.shape[0] > 0:
        q_size = qr.shape[1]
        kv_size = kv.shape[1]
        block_size = triton.next_power_of_2(max(q_size, kv_size))
        fused_q_kv_rmsnorm_kernel[(qr.shape[0], 2)](
            qr,
            qr_out,
            q_weight,
            qr.stride(0),
            qr_out.stride(0),
            kv,
            kv_out,
            kv_weight,
            kv.stride(0),
            kv_out.stride(0),
            eps,
            Q_SIZE=q_size,
            KV_SIZE=kv_size,
            BLOCK_SIZE=block_size,
            launch_pdl=False,
            # One vectorized 128-bit access per thread for K3/DSv4-sized rows,
            # instead of a serial per-thread chain at the default 4 warps.
            num_warps=8 if block_size >= 2048 else 4,
        )
    return qr_out, kv_out
