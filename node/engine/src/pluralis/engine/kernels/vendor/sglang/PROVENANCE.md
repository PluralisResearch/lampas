# SGLang's per-token group quantiser, wo_a quantiser and router gate

Three of SGLang's kernel families run on a CUDA device: the per-token group quantiser before each of DeepSeek V4's
block-scaled GEMMs, the `wo_a` quantiser before DeepGEMM's fp8 einsum when V4's fp8 `wo_a` switch is on, and the tiny
GEMM and fused router that score and choose a learned layer's experts. The sections below take the quantisers first,
then the router gate.

The fp8 activation quantisation before each of DeepSeek V4's block-scaled GEMMs (`kernels.fp8_quant` with groups of 128,
power-of-two scales stored as e8m0) runs SGLang's `per_token_group_quant` on a CUDA device
(`pluralis.engine.kernels.group_quant`). One subwarp of 8 lanes quantises one group of 128 bf16 values: the largest
magnitude over the lanes, floored at 1e-4, the scale 2^ceil(log2(amax / 448)) as an e8m0 byte, and each value times
the scale's inverse, a power of two, rounded to fp8 e4m3. Every group of every row is one work item of a flat grid, so
a call's rows run in one launch and a row's bytes don't depend on the rows beside it. Its values and scales equal the
engine's CPU reference (`kernels.reference.fp8_quant`), and DeepSeek's tilelang `act_quant`, byte for byte.

The released-kernel bake-off on the RTX PRO 6000 ran these bytes at V4 Flash's and V4 Pro's five input widths (the
model's width, the query latent, the grouped output latent, the experts' width and the drafter's three taps) at 1, 4,
6, 32, 128 and 512 rows. All 60 cells equal the CPU reference in every byte, pass REPEAT and DRAFTS-1, and are faster
than DeepSeek's tilelang kernel in every round (0.69 against 4.07 us a call at one row of V4 Flash's model width, 3.54
against 4.75 at 512 rows).

V4's output latent projection `wo_a` runs SGLang's second quantiser on a CUDA device when the fp8 `wo_a` switch is on
(`pluralis.engine.kernels.wo_a_quant`): `fp8_wo_a_group_major_quant_ue8m0_kernel`, which rounds the attention's output
o [rows, groups, width] to fp8 e4m3 in blocks of 128 values, its amax floored at SGLang's 1e-10, and writes the e8m0
scales four to an int32 word in the group-major layout DeepGEMM's `fp8_einsum` reads ([groups, words, rows rounded up
to 4]). Its values and scales equal `kernels.reference.fp8_quant` at the 1e-10 floor byte for byte. The engine
instantiates it with programmatic dependent launch off and launches it on torch's current stream itself.

## What is changed

`per_token_group_quant.cuh` is upstream's file with two lines changed and four comment lines added at its top: at the
two amax floors, in `run_packed16` and `run_fp32`, SGLang's 1e-10f is V4's 1e-4f, the floor DeepSeek's `act_quant`
applies, so a group whose largest magnitude is under 1e-4 gets V4's scale. The SHA-256 below is that of the changed
file; the upstream column names the blob it was changed from. Every other file the quantisers include,
`fp8_wo_a_group_major_quant.cuh` among them, is upstream's bytes.

## How the engine builds it

The engine compiles the kernel with torch's `load_inline` at the first call or when a stage binds its kernels
(`group_quant.bind`), into torch's extension folder, which is checked first as the routed experts' build folder is
(`routed_experts_checks.check_build_folder`). Its own two sources, written in `group_quant.py`, include the files here:
a launcher that fills `sglang::QuantKernelParams` for a contiguous bf16 matrix and launches
`per_token_group_quant_flat_kernel` on torch's current stream with programmatic dependent launch, as SGLang's
`launch_flat_kernel` does, and a binding that checks the tensors and calls it. SGLang's host side
(`PerTokenGroupQuantFlatKernel::run` and `build_quant_context`) takes tvm-ffi tensors and launches on tvm-ffi's stream,
so the engine doesn't call it; the headers still need tvm-ffi's and DLPack's headers to compile, which the engine takes
from the installed `apache-tvm-ffi`. The compiler flags are SGLang's JIT flags (`-std=c++20 -O3
--expt-relaxed-constexpr`, `-DSGL_CUDA_ARCH` at the device's architecture, the bake-off's `--use_fast_math`, and the
device's architecture-specific target), with torch's half and bf16 operator macros undefined, as SGLang's build never
defines them.

The kernel is built for one variant: bf16 input, fp8 e4m3 values, groups of 128, ue8m0 scales in row-major order,
aligned (a row's groups a multiple of 4, so its width a multiple of 512), no fused SiLU. It serves only a caller that
asks for it (`kernels.fp8_quant(..., sglang=True)`), which V4's projections and routed experts do, at input widths the
bake-off ran; every other call of `kernels.fp8_quant` keeps DeepSeek's tilelang kernel.

## Why the folder is excluded from the gates

This is third-party code kept byte for byte as upstream wrote it, apart from the changes named above, so that the engine runs
SGLang's kernel and not a reformatted copy; formatting or linting it would change the bytes VENDOR-1 pins. The whole
`kernels/vendor/` folder is excluded for that reason at each gate: `ruff.toml`, `pyrightconfig.json`,
`.pre-commit-config.yaml` and `tools/lint/repo_files.py`.

## The router gate

A learned layer's gate of V4 Flash or V4 Pro (`moe.route`) runs SGLang's DeepSeek gate on a CUDA device
(`pluralis.engine.kernels.expert_gate`): the logits of the bf16 rows against the stored bf16 gate weight in fp32, by
SGLang's tiny GEMM (`tiny_n_gemm_kernel`, one block for each few experts, each thread a 16-value slice of the width,
`fma.rn.f32.bf16` products) up to 16 rows and cuBLAS above, then SGLang's fused router (`_router_triton_kernel`):
sqrt(softplus) of each logit, the bias added for the choice alone, the top 6 by biased score with ties to the lowest
expert index, and the chosen unbiased scores over their sum, times the route scale, in one Triton launch. The
released-kernel bake-off ran the pair at V4 Flash's and V4 Pro's gate shapes at 1, 4, 6, 32, 128 and 512 rows; every
pick passed the near-tie rule against the fp64 oracle's, the weights at its own picks passed KERNEL-1 and MARGIN-1, and
every cell passed REPEAT and DRAFTS-1 (4.14 against ours' 25.64 us a call at one row of V4 Flash).

`tiny_gemm.cuh` and `sgl_kernel/gemm/dot_product.cuh` are upstream's bytes. `moe_fused_gate.py` is upstream's file with
the launcher trimmed, its docstring naming each change: SGLang's imports are gone, the sm_120 top-22 branch and the
radix branch, which V4's sqrtsoftplus routing takes neither of, are dropped, and programmatic dependent launch is off;
the kernel and `_dummy_i32` are upstream's lines. Its SHA-256 below is that of the changed file.

The engine compiles the tiny GEMM with `load_inline` as it does the quantiser, one extension for each gate shape and
split, with SGLang's JIT flags for the tiny GEMM (`-std=c++20 -O3 --expt-relaxed-constexpr` and `-DSGL_CUDA_ARCH`, no
fast math) and the same four macros undefined. Its launcher, in `expert_gate.py`, launches the kernel
`TinyNGemmKernel`'s table holds for the call's row count on torch's current stream, without programmatic dependent
launch, and its binding checks the tensors as SGLang's `TinyNGemmKernel::run` does. The router imports as a Python
module and compiles with Triton at its first launch.

## The files

Upstream is github.com/sgl-project/sglang at commit 297e54fd105e974cdf401e5b4d20253a22c16f90 (tag v0.5.23, committed
2026-10-29). The kernel is `python/sglang/kernels/jit/csrc/gemm/per_token_group_quant.cuh` there and the headers are
`python/sglang/kernels/jit/include/sgl_kernel/<file>`, the ones the kernels include and the ones they include. The
`wo_a` quantiser is `python/sglang/kernels/jit/csrc/deepseek_v4/fp8_wo_a_group_major_quant.cuh`. The tiny GEMM is
`python/sglang/kernels/jit/csrc/gemm/tiny_gemm.cuh`, which adds one header, `include/sgl_kernel/gemm/dot_product.cuh`,
and the router is `python/sglang/kernels/ops/moe/moe_fused_gate.py`.

| file | upstream | SHA-256 | licence |
|---|---|---|---|
| `per_token_group_quant.cuh` | `csrc/gemm/per_token_group_quant.cuh`, git blob 6aecf510, with the change above | `b2381b580ec0b0b215b00bd4aaa1ce7f653a9b78f3578d249659996cdcdafb6d` | Apache-2.0 (the `LICENSE` beside it) |
| `fp8_wo_a_group_major_quant.cuh` | `csrc/deepseek_v4/fp8_wo_a_group_major_quant.cuh`, git blob 152fe8ed | `461cebf137d3f11934c0059db65aee7a8c35bb785a3f6a74f6657a7f911372a9` | Apache-2.0 |
| `tiny_gemm.cuh` | `csrc/gemm/tiny_gemm.cuh`, git blob c543905f | `617b32071bc32827abecfd38519f9863ca052bb0058bf2e8237835ee06ab92f0` | Apache-2.0 |
| `moe_fused_gate.py` | `python/sglang/kernels/ops/moe/moe_fused_gate.py`, git blob 8f3dd117, with the launcher trimmed | `d13337b2101482dde05ef427f0f326898c544caaa6128dd40de7088051b8e09f` | Apache-2.0 (named in its docstring) |
| `sgl_kernel/bits.h` | `include/sgl_kernel/bits.h`, git blob c2d7713a | `5bab56d2578d151d3224994eeeae0abb939c26a1ac1e84205a1c942dab9cd605` | Apache-2.0 |
| `sgl_kernel/math.cuh` | `include/sgl_kernel/math.cuh`, git blob cb8d381b | `73e182466976d821f8ad89017fd2492c50ea456d5e7007d4e869cb6730568477` | Apache-2.0 |
| `sgl_kernel/source_location.h` | `include/sgl_kernel/source_location.h`, git blob d8c70c44 | `300026cbeeabe03b10b0c46b70e2e85b19a743cbe9ff462faa1dff4268cf806e` | Apache-2.0 |
| `sgl_kernel/tensor.h` | `include/sgl_kernel/tensor.h`, git blob 196a00a5 | `c66eba28e0f7661711947309c12014d2e880025c7d91ff8a7ac544d4ece60ce2` | Apache-2.0 |
| `sgl_kernel/tile.cuh` | `include/sgl_kernel/tile.cuh`, git blob 332e167c | `692446727a0353f1eb0d7249f6564d2c79ee6c9066e2c61e2ab450014fb217b7` | Apache-2.0 |
| `sgl_kernel/type.cuh` | `include/sgl_kernel/type.cuh`, git blob db9a90f0 | `4c72b0892e8d003490bdab2633056172a674bc6a9689be552861564c7aaf8edc` | Apache-2.0 |
| `sgl_kernel/utils.cuh` | `include/sgl_kernel/utils.cuh`, git blob d69de6c3 | `18b0bb2e27dccc20d7509e8b6b6c16e2b57a5ce98be648865fb75059be8a13db` | Apache-2.0 |
| `sgl_kernel/utils.h` | `include/sgl_kernel/utils.h`, git blob 38ad89ba | `fe54010a29dd4d65110bf4afe60ff91b0f37f3b9704bb5bae4f1086347d7e32d` | Apache-2.0 |
| `sgl_kernel/vec.cuh` | `include/sgl_kernel/vec.cuh`, git blob ca8e36e8 | `11224cc483b7fbc93e2bcb1c2092715d80f1fa645920f4c82ee0e1d45a4eb551` | Apache-2.0 |
| `sgl_kernel/warp.cuh` | `include/sgl_kernel/warp.cuh`, git blob 0697e111 | `264e64c3f386a70de938ed831f05f7a5f3c4b3ed9cfea58e1fbad433a8f860db` | Apache-2.0 |
| `sgl_kernel/gemm/dot_product.cuh` | `include/sgl_kernel/gemm/dot_product.cuh`, git blob bb393cc6 | `6ecbb572adb59d8d1580b142b187a4f00a6eb28b8e29e22422a4019c2d9ded1c` | Apache-2.0 |
| `sgl_kernel/deepseek_v4/fp8_utils.cuh` | `include/sgl_kernel/deepseek_v4/fp8_utils.cuh`, git blob 7b600211 | `6b686494e4ee7ac6f12f972e1033837ff020d1629e833e06f57f304ed0c5f022` | Apache-2.0 |
| `LICENSE` | `LICENSE`, git blob 9c422689 | `1495e1e757ef4d0925a2350563cf5754bb23c51701a8ec4fb3c5cdcbedae6747` | the Apache License 2.0 of every file here |
