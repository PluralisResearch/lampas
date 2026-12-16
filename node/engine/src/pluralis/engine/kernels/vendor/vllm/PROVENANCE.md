# vLLM's DeepSeek V4 attention norms, rotation and ring insert

DeepSeek V4's attention, from its two latents to the window ring, runs two of vLLM's kernels on a CUDA device
(`pluralis.engine.kernels.norm_rope_insert`). The Triton kernel `fused_q_kv_rmsnorm_kernel` normalises the query latent
and the key-value latent of every row of a call in one launch, grid (rows, 2), each row in fp32 with its weight and one
cast to bf16 at the store. After the query's up-projection, the CUDA kernel `fusedDeepseekV4FullCacheKernel`, behind
the op `fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_bf16_insert`, scales each query head to unit RMS in fp32,
rotates the last 64 dims of each head and of the key-value by its position's cosines and sines (GPT-J's interleaved
pairs, which equal the engine's complex multiply), and writes each row's rotated key-value into its slot of the ring.
One warp handles one head, or the key-value, of one row, so a row's values don't depend on the rows beside it.

The released-kernel bake-off on the RTX PRO 6000 ran these kernels at V4 Flash's and V4 Pro's shapes at 1, 4, 6, 32,
128 and 512 rows. All 48 lines (four outputs in each of 12 cells) pass KERNEL-1 and MARGIN-1 with a ratio of 1.00 to
the engine's one-position error, every cell passes REPEAT and DRAFTS-1, and the kernels took 6.15, 8.41 and 10.60 µs a
layer at V4 Flash's 1, 6 and 32 rows, against 20.51, 26.09 and 28.46 for the engine's path with its ring write on the
Triton scatter.

## What is changed

`csrc/fused_deepseek_v4_qnorm_rope_kv_insert_kernel.cu` is upstream's file with two lines changed, the
`config.numAttrs` of the two `cudaLaunchKernelEx` calls, in `launchFusedDeepseekV4Templated` (line 695) and
`launchFullCacheKernel` (line 1031): upstream's `config.numAttrs = (sm_version >= 90) ? 1 : 0;` is
`config.numAttrs = 0;  // changed: programmatic dependent launch off (PROVENANCE.md)`. The launch attribute that
allows programmatic dependent launch (PDL) is still filled in but no longer passed, so each kernel starts only after
the launch before it in the stream has finished, and the kernels' `cudaGridDependencySynchronize` calls return at
once. The SHA-256 below is that of the changed file; the upstream column names the blob it was changed from.

`fused_qk_rmsnorm.py` is an extract of upstream's `vllm/models/common/ops/fused_qk_rmsnorm.py`, with upstream's SPDX
header. `fused_q_kv_rmsnorm_kernel` is `FusedQKVRMSNormKernel.kernel` (lines 33 to 90) as a module-level `@triton.jit`
function, without `@staticmethod`, dedented by four spaces and renamed so a profile names it; its other lines are
upstream's. `fused_q_kv_rmsnorm` is upstream's function (lines 195 to 221) with upstream's checks and output
tensors, and it launches the kernel itself with the grid, block size and warps `FusedQKVRMSNormKernel.__call__`
computes (lines 166 to 192), using `triton.next_power_of_2` in place of vLLM's own, and with `launch_pdl=False` in
place of `current_platform.is_arch_support_pdl()`, so this kernel too runs with PDL off. vLLM's warm-up machinery
(`VllmTritonJitKernel`, `kernel_launcher`) is left out, since the engine has no vLLM package to import it from.

Every other file is upstream's bytes.

## How the engine builds it

The engine compiles the op with torch's `load_inline` at the first call or when a stage binds its kernels
(`norm_rope_insert.bind`), into torch's extension folder, which is checked first as the routed experts' build folder is
(`routed_experts_checks.check_build_folder`). Its one source, written in `norm_rope_insert.py`, includes the `.cu` file
here and registers the op with the schema vLLM's `csrc/torch_bindings.cpp` gives it, through torch's stable ABI
(`STABLE_TORCH_LIBRARY` and `TORCH_BOX`), under the library namespace `vllm_deepseek_v4` rather than vLLM's `_C`, so
an installed vLLM and the engine never define the same op. `load_inline` loads the library with `is_python_module`
False, so torch's op registry holds the op and the engine calls it as
`torch.ops.vllm_deepseek_v4.fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_bf16_insert`. The compiler flags are those
vLLM's `CMakeLists.txt` and `cmake/utils.cmake` give the stable-ABI library that holds the op: C++20 (which torch
passes), `-O3`, `-DENABLE_FP8`, `-DUSE_CUDA`, `-DTORCH_TARGET_VERSION=0x020B000000000000ULL`, torch's four half and
bf16 operator macros undefined (as vLLM's build removes them on CUDA 12 and later), and the device's architecture. The
Triton extract loads through `importlib` at the first call.

## Why the folder is excluded from the gates

This is third-party code kept byte for byte as upstream wrote it, apart from the changes above, so that the engine runs
vLLM's kernels and not a reformatted copy; formatting or linting it would change the bytes VENDOR-1 pins. The whole
`kernels/vendor/` folder is excluded for that reason at each gate: `ruff.toml`, `pyrightconfig.json`,
`.pre-commit-config.yaml` and `tools/lint/repo_files.py`.

## The files

Upstream is github.com/vllm-project/vllm at commit 4ba787ec9959e566d3b587a796dff07673324da5 (tag v0.33.0). The op is
`csrc/fused_deepseek_v4_qnorm_rope_kv_insert_kernel.cu` there, the headers are the ones it includes from `csrc/` and
the ones they include, and the Triton kernel is `vllm/models/common/ops/fused_qk_rmsnorm.py`.

| file | upstream | SHA-256 | licence |
|---|---|---|---|
| `csrc/fused_deepseek_v4_qnorm_rope_kv_insert_kernel.cu` | `csrc/fused_deepseek_v4_qnorm_rope_kv_insert_kernel.cu`, git blob c90c48d1, with the change above | `eb3b431a96563a30f7e796a21e4c32bca878710ff372270bd4cf45bfaf04841c` | Apache-2.0 (the `LICENSE` beside it) |
| `csrc/torch_utils.h` | `csrc/torch_utils.h`, git blob f0234673 | `f619e1943039a67a3254f7e0679e1f3e0faa9d8fccae795f3b20df9e91a8a429` | Apache-2.0 |
| `csrc/dispatch_utils.h` | `csrc/dispatch_utils.h`, git blob aa125a08 | `0397432fab9020f2b39f3053d019f8b4fee78d78f4ac41c72490dd1b84a41fed` | Apache-2.0 |
| `csrc/type_convert.cuh` | `csrc/type_convert.cuh`, git blob 8093c4bc | `9274a7464c53de92976f6b5a19cc548b315f5d85e68b825515a6ff1fd73be4ca` | Apache-2.0 |
| `csrc/core/cuda_compat.h` | `csrc/core/cuda_compat.h`, git blob 0eafeff6 | `07ff1081cb1ee616b4cb84b6ed3e81e536a08865b47f1f7890c8250645716a02` | Apache-2.0 |
| `fused_qk_rmsnorm.py` | `vllm/models/common/ops/fused_qk_rmsnorm.py`, git blob fec8719a, extracted as above | `6fc7db55f73453e0784694b06126cea4788d302c91fa28f8c8167fe41960ec6b` | Apache-2.0 |
| `LICENSE` | `LICENSE`, git blob 261eeb9e | `c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4` | the Apache License 2.0 of every file here |
