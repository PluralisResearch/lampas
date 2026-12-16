# vLLM's and SGLang's hyper-connection kernels

The CUDA path of a frame's hyper-connection mixes (`pluralis.engine.kernels.hyper_connections`) runs these tilelang
kernels for DeepSeek V4. Up to 32 rows a call, SGLang's `mhc_fused_post_pre_fma_tilelang` mixes the previous
sub-layer's output back into the streams and computes the next mixer's fp32 product and mean square in the same pass,
and vLLM's `mhc_pre_big_fuse_with_norm_tilelang` then runs the Sinkhorn split, the sum over the four streams and the
sub-layer's RMSNorm in one launch. Above 32 rows, vLLM's `mhc_post_tilelang` mixes the streams and its fp32
`hc_prenorm_gemm_tilelang` computes the product, before the same big fuse. The choice and its numbers are the
released-kernel bake-off's: fp32 only, since the TF32 product SGLang ships fails MARGIN-1 at 128 and 512 rows.

## Why one extract, and not upstream's files

Neither upstream file runs outside its engine. vLLM's imports its warm-up helpers, its platform module and its tilelang
wrapper at module scope, and SGLang's imports its JIT kernel helpers and `sglang.srt`. So `mhc.py` holds the
four kernel factories copied from upstream's lines, with the smallest change that runs them on tilelang alone, which
its docstring lists line by line, and nothing else from either file. VENDOR-1 (`tests/lint/test_vendor.py`) checks
`mhc.py`'s own SHA-256 against the digest below, so an edit in place fails the lint lane; the table also records each
upstream file's digest, from which the extract's lines and changes can be checked again. The bake-off ran the same
four functions from the same upstream lines with the same changes, plus a TF32 product and a pre-weight output this
extract leaves out.

## Why the folder is excluded from the gates

This is third-party code kept as upstream wrote it, so that the engine runs vLLM's and SGLang's kernels and not a
reformatted copy; formatting or linting it would change the bytes VENDOR-1 pins. The whole `kernels/vendor/` folder is
excluded for that reason at each gate: `ruff.toml`, `pyrightconfig.json`, `.pre-commit-config.yaml` and
`tools/lint/repo_files.py`. Only the CUDA path imports `mhc.py`, since it imports tilelang at module scope, which only
the engine's `cuda` extra installs.

## The files

vLLM is github.com/vllm-project/vllm at tag v0.33.0, commit 4ba787ec9959e566d3b587a796dff07673324da5; its
`vllm/model_executor/kernels/mhc/tilelang_kernels.py` there is git blob d79f7f42, SHA-256
`1cf58ea6d51dd56f886b0a9571dc0ad9d75a0a908fd68b1c2d6d28234bd13d55`. SGLang is github.com/sgl-project/sglang at
v0.5.23, commit 297e54fd105e974cdf401e5b4d20253a22c16f90; its `python/sglang/kernels/ops/layernorm/mhc.py` there is git
blob 398eef6d, SHA-256 `28897208a7b13f9e245678e1203890d5efe121ebb2da7a05ec5fc3e262be506b`. Both were fetched on
2026-11-07.

| file | upstream | SHA-256 | licence |
|---|---|---|---|
| `mhc.py` | vLLM's `tilelang_kernels.py` lines 318-527, 813-863 and 866-947, and SGLang's `mhc.py` lines 1361-1605, with the changes its docstring lists | `6d128399539c27e0bcfca12485a5970be3c0cb880cdee1362679e0506b2e35b9` | Apache-2.0, Copyright contributors to the vLLM project (its vLLM section) and Copyright 2023-2024 SGLang Team (its SGLang section) |
| `LICENSE-vllm` | `LICENSE` of vLLM at the same commit | `c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4` | the Apache License 2.0 of `mhc.py`'s vLLM section |
| `LICENSE-sglang` | `LICENSE` of SGLang at the same commit | `1495e1e757ef4d0925a2350563cf5754bb23c51701a8ec4fb3c5cdcbedae6747` | the Apache License 2.0 of `mhc.py`'s SGLang section, with SGLang's copyright line |
