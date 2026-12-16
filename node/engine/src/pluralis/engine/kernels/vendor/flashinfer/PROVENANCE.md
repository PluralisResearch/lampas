# FlashInfer's sparse MLA decode kernel for DeepSeek V4, with its math in bf16

For a model `config.FP8_ATTENTION_STATE` names, a compressing V4 layer's sparse attention on a CUDA stage reads its fp8
attention state, FlashInfer's 584-byte `fp8_ds_mla` rows, through a bf16-math variant of FlashInfer 0.7.3's DSV4 sparse
MLA decode kernel (`pluralis.engine.kernels.fp8_ds_mla`). FlashInfer's released kernel quantises the query and the
softmax's probabilities to e4m3 for its two products and failed KERNEL-1 in the attention bake-off. The variant keeps
the released kernel's IO warp, its `cp.async.bulk` gather of each lane's 584 bytes into a double buffer, its split-K
grid and its merge, and does the math in bf16: the query stays bf16, the cache's e4m3 codes times their power-of-two
scales become bf16 fragments for both products (exactly, since e4m3 has 3 mantissa bits and a scale is a power of two),
the probabilities stay bf16, and the sums are fp32. Its bake-off on the RTX PRO 6000 ran it at V4 Flash's and V4 Pro's
attention shapes at 1 to 512 rows; every cell passed KERNEL-1, MARGIN-1, REPEAT and DRAFTS-1, and it was adopted at V4
Flash width 6 and V4 Pro width 4.

## What is changed

Two files are new, written for the variant and carrying NVIDIA's BSD-3-Clause header with a line naming the change:
`kernels/dsv4_bf16/decode.cuh`, the kernel `sparse_mla_decode_dsv4_bf16_kernel`, and `kernels/dsv4_bf16/resources.cuh`,
its shared-memory layout (96,800 bytes). The variant's change to tag v0.7.3 also routes FlashInfer's own Python and
resolver to it; the engine takes only the two new files, since its own launcher replaces FlashInfer's host side. Every
other file here is upstream's bytes: the headers the two files and FlashInfer's merge kernel (`execution/merge.cuh`)
include, and the headers those include, 29 in all.

## How the engine builds it

The engine compiles the kernel with torch's `load_inline` at the first call or when a stage binds its kernels
(`fp8_ds_mla.bind`), into torch's extension folder, which is checked first as the routed experts' build folder is
(`routed_experts_checks.check_build_folder`), with FlashInfer's nvcc flags for its sparse MLA module (`-O3`,
`--use_fast_math`, `--expt-relaxed-constexpr`, its `FLASHINFER_ENABLE_*` defines and sm_120a), and torch's half and
bf16 operator macros undefined, which FlashInfer's build never defines. FlashInfer's `fastdiv.cuh` divides through
CCCL's `cuda::fast_mod_div`, which CUDA 13.0's own CCCL (3.0.1) lacks, so the build puts NVIDIA's header-only CCCL
wheel (`nvidia-cuda-cccl` 13.3.5.0.6, CCCL 3.5.0, in the engine's `cuda` extra) before the toolkit's headers, as
FlashInfer's build puts the CCCL 3.6.0 its wheel bundles; the two hold the same `cuda/__cmath/fast_modulo_division.h`,
byte for byte. The CCCL wheel's METADATA states its licence as `LicenseRef-NVIDIA-Proprietary`, and its `License.txt`
is NVIDIA's CUDA Toolkit End User License Agreement, byte for byte the licence file of 11 of the 15 NVIDIA wheels torch
2.14.1's CUDA build installs (`nvidia-cublas`, `-cuda-cupti`, `-cuda-nvrtc`, `-cuda-runtime`, `-cufft`, `-cufile`,
`-curand`, `-cusolver`, `-cusparse`, `-nvjitlink` and `-nvshmem-cu13`); `nvidia-cudnn-cu13`, `-cusparselt-cu13`,
`-nccl-cu13` and `-nvtx` carry their own. The CCCL headers in it carry CCCL's own
licence file and SPDX lines: libcu++ under the Apache License 2.0 with LLVM exceptions, `fast_modulo_division.h`
among them, and Thrust under the Apache License 2.0. The engine's launcher, in `fp8_ds_mla.py`, launches the kernel and
the merge on torch's current stream for 64 or 128 heads. FlashInfer's host side takes tvm-ffi tensors and launches
`chunk_capacity` splits, the most a row could take; every split past `active_splits` writes its empty marker and
returns, and the merge skips it. The launcher launches `active_splits` alone, which gives the merge the same splits in
the same order with a smaller scratch. The split count is FlashInfer's `resolve_wave_cpb` with the patch's rule, one
split a row past 3 waves of blocks.

## Why the folder is excluded from the gates

This is third-party code kept byte for byte as upstream wrote it, apart from the two new files, so that the engine runs
FlashInfer's kernel and not a reformatted copy; formatting or linting it would change the bytes VENDOR-1 pins. The
whole `kernels/vendor/` folder is excluded for that reason at each gate: `ruff.toml`, `pyrightconfig.json`,
`.pre-commit-config.yaml` and `tools/lint/repo_files.py`.

## The files

Upstream is github.com/flashinfer-ai/flashinfer at commit 775207deb34055667df89ed618fb4b06fc84de74 (tag v0.7.3,
committed 2026-11-03). Each upstream file sits at its path in the repository, and these are the bytes the bake-off's
patched FlashInfer compiled (its wheel's `flashinfer/data/include`, checked by SHA-256 on the box).

| file | upstream | SHA-256 | licence |
|---|---|---|---|
| `LICENSE` | `LICENSE`, git blob ba557f2b | `cb67c224f503e0a063908950b12f89a7280c6e527dcffac972aa114e4bf3c5de` | the Apache License 2.0 of FlashInfer's files |
| `LICENSE-BSD-3-Clause` | the conditions of `licenses/LICENSE.cutlass.txt` under the copyright line of the `sparse_mla_sm120` headers | `6be1fc1e46fcc9277a302656d9e94931ce49e6620dc1de8e60ec1fa09309c27f` | the BSD-3-Clause licence of NVIDIA's files |
| `NOTICE` | `NOTICE`, git blob 8f8886ae | `4a1e17948c6cae4d3a18c763232937677d9265911351ce8d43a114939b0a96fc` | FlashInfer's notice, which the Apache License 2.0 asks to keep |
| `include/flashinfer/attention/sparse_mla_sm120/arch/barrier.cuh` | `include/flashinfer/attention/sparse_mla_sm120/arch/barrier.cuh`, git blob 7aaad22f | `015f9507382fd2a6ad244078574c0f56f692c827619c879b44cfcb1833787615` | BSD-3-Clause, NVIDIA |
| `include/flashinfer/attention/sparse_mla_sm120/arch/common.cuh` | `include/flashinfer/attention/sparse_mla_sm120/arch/common.cuh`, git blob 30edcbce | `73b6af81827f4c96105d315a2683044f89fe5bbea7cc575281da18c12ccc7836` | BSD-3-Clause, NVIDIA |
| `include/flashinfer/attention/sparse_mla_sm120/arch/cp_async.cuh` | `include/flashinfer/attention/sparse_mla_sm120/arch/cp_async.cuh`, git blob a72ee93c | `3f758121ff701fa33eaeeef7c3b0ae79c6508c305b89c9e8796e1c364a4560d4` | BSD-3-Clause, NVIDIA |
| `include/flashinfer/attention/sparse_mla_sm120/arch/matrix_memory.cuh` | `include/flashinfer/attention/sparse_mla_sm120/arch/matrix_memory.cuh`, git blob 8f2c9381 | `aa0e5f9adac20b8eb29e225f75b2eff4962d1e13792deb53105ebbc795f41252` | BSD-3-Clause, NVIDIA |
| `include/flashinfer/attention/sparse_mla_sm120/arch/mma_sm120.cuh` | `include/flashinfer/attention/sparse_mla_sm120/arch/mma_sm120.cuh`, git blob 5012382c | `ab0e9962c610845f39b5bc97eba2e2264ad041b63d2971e55fcc9d20055bb486` | BSD-3-Clause, NVIDIA |
| `include/flashinfer/attention/sparse_mla_sm120/arch/mma_sm120_nvfp4.cuh` | `include/flashinfer/attention/sparse_mla_sm120/arch/mma_sm120_nvfp4.cuh`, git blob 0af357aa | `8e469edd1bcd75ecbdc468762287f3bd22af7457d67e4acc89e79c1538e9570a` | Apache-2.0, SageAttention team and FlashInfer team |
| `include/flashinfer/attention/sparse_mla_sm120/common/d2_load_b.cuh` | `include/flashinfer/attention/sparse_mla_sm120/common/d2_load_b.cuh`, git blob 377d1713 | `bcb8dec92916bc802853268a431f5ec53f8ea771fa6dab6b0f647912993a2d20` | BSD-3-Clause, NVIDIA |
| `include/flashinfer/attention/sparse_mla_sm120/common/lse.cuh` | `include/flashinfer/attention/sparse_mla_sm120/common/lse.cuh`, git blob f99ccf4f | `6d290586bba677bf0c93e30c8b32a581d8b086a0402a2edc35384849a77e6d32` | BSD-3-Clause, FlashInfer team |
| `include/flashinfer/attention/sparse_mla_sm120/common/zero_row.cuh` | `include/flashinfer/attention/sparse_mla_sm120/common/zero_row.cuh`, git blob 4f2d75cc | `4e5e7b2ec81006477f9910d9dafc1084c5eaebf1c16559e88c324cce785ad4e5` | BSD-3-Clause, NVIDIA |
| `include/flashinfer/attention/sparse_mla_sm120/compute/nvfp4_vt_layout.cuh` | `include/flashinfer/attention/sparse_mla_sm120/compute/nvfp4_vt_layout.cuh`, git blob 857c5310 | `a2a9c057b0cbfe5ee8c51725edf0f290540009f5a40fdd7770819e1c05c2d39b` | Apache-2.0, FlashInfer team |
| `include/flashinfer/attention/sparse_mla_sm120/compute/online_softmax.cuh` | `include/flashinfer/attention/sparse_mla_sm120/compute/online_softmax.cuh`, git blob 4e8317f1 | `4b7110122e9576d72f4f40ab9b999e4f95f33738d69cf21f8f8a5448c382c459` | BSD-3-Clause, NVIDIA |
| `include/flashinfer/attention/sparse_mla_sm120/compute/q_stage.cuh` | `include/flashinfer/attention/sparse_mla_sm120/compute/q_stage.cuh`, git blob 40c7ad81 | `0f2a08547897ed3c132251d8d7dd407562e77276fa7892fb2309ecfebb71f18d` | BSD-3-Clause, NVIDIA |
| `include/flashinfer/attention/sparse_mla_sm120/compute/scale_mma.cuh` | `include/flashinfer/attention/sparse_mla_sm120/compute/scale_mma.cuh`, git blob 454aff29 | `3a0bdb43d15f4205496ece85f3d7b46b1b22d44512a4768d6cc409b0db5badbc` | BSD-3-Clause, NVIDIA |
| `include/flashinfer/attention/sparse_mla_sm120/compute/tile_traits.cuh` | `include/flashinfer/attention/sparse_mla_sm120/compute/tile_traits.cuh`, git blob b5b9e348 | `ee3b27cf19ea91761a69c9fd7566bf130687b8258e7d8dabaead94c6470b5daf` | BSD-3-Clause, NVIDIA |
| `include/flashinfer/attention/sparse_mla_sm120/compute/warp_tiles.cuh` | `include/flashinfer/attention/sparse_mla_sm120/compute/warp_tiles.cuh`, git blob 4887b4d0 | `407d0101fb228a80d5f4b1347d178f3a4c67b0c93134112b0ea40c8d723f2b70` | BSD-3-Clause, NVIDIA |
| `include/flashinfer/attention/sparse_mla_sm120/execution/attention_params.cuh` | `include/flashinfer/attention/sparse_mla_sm120/execution/attention_params.cuh`, git blob 301e2718 | `a75435f949382965641287854e0dd43e9165f1ed4a5703908bab01cd58bd6dd2` | BSD-3-Clause, NVIDIA |
| `include/flashinfer/attention/sparse_mla_sm120/execution/merge.cuh` | `include/flashinfer/attention/sparse_mla_sm120/execution/merge.cuh`, git blob 6c64ee22 | `6ce18adedd26206520f9cbb1ad20abc88397497bd038bbfd306c3b2cdfdcf573` | BSD-3-Clause, NVIDIA |
| `include/flashinfer/attention/sparse_mla_sm120/kernels/dsv41_fp8/resources.cuh` | `include/flashinfer/attention/sparse_mla_sm120/kernels/dsv41_fp8/resources.cuh`, git blob 00d0ef64 | `6fafe87fb1484456effc0df44a520a7c47238e352b6ecf42c104a91b79c12f09` | BSD-3-Clause, NVIDIA |
| `include/flashinfer/attention/sparse_mla_sm120/kernels/dsv4_bf16/decode.cuh` | new in the patch, beside `include/flashinfer/attention/sparse_mla_sm120/kernels/fp8_decode/decode.cuh` | `a3777b51edb1a3d8851f6c053d2cfa421ab92a43228c5af4de21f6c7255e9de8` | BSD-3-Clause, NVIDIA, modified by Pluralis Research |
| `include/flashinfer/attention/sparse_mla_sm120/kernels/dsv4_bf16/resources.cuh` | new in the patch, beside `include/flashinfer/attention/sparse_mla_sm120/kernels/fp8_decode/decode.cuh` | `491e90c5d0b0d59c86f51c24b17cc62c454008447a4c4aefd427de66f95132f0` | BSD-3-Clause, NVIDIA, modified by Pluralis Research |
| `include/flashinfer/attention/sparse_mla_sm120/kernels/fp8_decode/resources.cuh` | `include/flashinfer/attention/sparse_mla_sm120/kernels/fp8_decode/resources.cuh`, git blob 215db835 | `b9d0421b02d147e5262ca03c3d126c6a1af3a70c8e791cc8faf1ac976245c009` | BSD-3-Clause, NVIDIA |
| `include/flashinfer/attention/sparse_mla_sm120/model/dsv41_layout.cuh` | `include/flashinfer/attention/sparse_mla_sm120/model/dsv41_layout.cuh`, git blob f910f707 | `ce998eac819be4599c3945c628bfd7ff94118a98ac1822ee1033de10bc64b05b` | BSD-3-Clause, NVIDIA |
| `include/flashinfer/attention/sparse_mla_sm120/model/dsv4_geometry.cuh` | `include/flashinfer/attention/sparse_mla_sm120/model/dsv4_geometry.cuh`, git blob 9b716cc8 | `2e5132382b4f77ec936b06373b845c353d1376b5dc1854b31df3868cacebac87` | Apache-2.0, FlashInfer team |
| `include/flashinfer/attention/sparse_mla_sm120/model/dsv4_nvfp4_layout.cuh` | `include/flashinfer/attention/sparse_mla_sm120/model/dsv4_nvfp4_layout.cuh`, git blob e3f9c014 | `f9d500e818534be07def938d20ec34415f5659dd6978cac6a90d5a34a73c5a1f` | Apache-2.0, FlashInfer team |
| `include/flashinfer/attention/sparse_mla_sm120/model/kv_cache_traits.cuh` | `include/flashinfer/attention/sparse_mla_sm120/model/kv_cache_traits.cuh`, git blob 3f2e24c6 | `5aadffcbb31b017cd7136bb53570b92632500389d8466323497125a8029f60fb` | BSD-3-Clause, NVIDIA |
| `include/flashinfer/attention/sparse_mla_sm120/model/kv_storage.cuh` | `include/flashinfer/attention/sparse_mla_sm120/model/kv_storage.cuh`, git blob e68698f2 | `417f0bc55289e70832177955dd73c5865b2f21ac927f25d7d74943af9a254124` | BSD-3-Clause, NVIDIA |
| `include/flashinfer/attention/sparse_mla_sm120/model/model_type.h` | `include/flashinfer/attention/sparse_mla_sm120/model/model_type.h`, git blob 29e18546 | `1d015ccc8e9c03d1d939d5a37078ee7e1042aa34863a6df61b2c4c4bdbf3d424` | BSD-3-Clause, NVIDIA |
| `include/flashinfer/attention/sparse_mla_sm120/model/scale_convert.cuh` | `include/flashinfer/attention/sparse_mla_sm120/model/scale_convert.cuh`, git blob f633f733 | `6289618364e2397b1ee4ca7f01d600b76056846884bba11719442ba3359e5d6c` | BSD-3-Clause, NVIDIA |
| `include/flashinfer/attention/sparse_mla_sm120/pipeline/stage_contracts.cuh` | `include/flashinfer/attention/sparse_mla_sm120/pipeline/stage_contracts.cuh`, git blob 878c0a44 | `e4efdded49a8a0defde97b2fe0146bbc7472b7b3e5d5a425730cc72057f7c7c1` | BSD-3-Clause, NVIDIA |
| `include/flashinfer/attention/sparse_mla_sm120/pipeline/staged_pipeline.cuh` | `include/flashinfer/attention/sparse_mla_sm120/pipeline/staged_pipeline.cuh`, git blob f97f5c33 | `152cd982b35ffe4c0e9478c0f7f332e3359aeacf8b97a1bbc228289603e15cb2` | BSD-3-Clause, NVIDIA |
| `include/flashinfer/fastdiv.cuh` | `include/flashinfer/fastdiv.cuh`, git blob 4a3984ef | `5d79e2d63bd133f9da4fd3236342999cb585812eb07326ce55775d353ae62832` | Apache-2.0, FlashInfer team |
