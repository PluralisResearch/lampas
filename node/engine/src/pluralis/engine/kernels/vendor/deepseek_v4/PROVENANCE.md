# DeepSeek V4's tilelang kernels

The CUDA path of the engine's operators (`pluralis.engine.kernels`) runs DeepSeek's own tilelang kernels for DeepSeek
V4: `act_quant`, `fp4_act_quant`, `fp8_gemm`, `fp4_gemm`, `sparse_attn` and `hc_split_sinkhorn`. The files are copied
byte for byte; nothing here is edited, formatted or linted. VENDOR-1 (`tests/lint/test_vendor.py`) checks each file's
SHA-256 against the digest below. The test kit's copy, which the GPU oracle runs
(`tools/testing/vendor/deepseek_v4/PROVENANCE.md`), carries the same digests, so the engine and the oracle run the same
kernels, and an edit in place fails the lint lane.

## Why the folder is excluded from the gates

This is third-party code kept byte for byte as upstream wrote it, so that the engine runs DeepSeek's kernels and not a
reformatted copy; formatting or linting it would change the bytes VENDOR-1 pins. The same reason is written at each
exclusion: `ruff.toml`, `pyrightconfig.json`, `.pre-commit-config.yaml` and `tools/lint/repo_files.py`. deptry reads
the folder, so tilelang, which `kernel.py` imports at module scope, stays a declared dependency of the engine's `cuda`
extra. Only that extra installs tilelang, so only the CUDA path may import `kernel.py`.

## The files

| file | upstream | SHA-256 | licence |
|---|---|---|---|
| `kernel.py` | `inference/kernel.py` of huggingface.co/deepseek-ai/DeepSeek-V4-Flash-0731 at revision 7872f01b1d1fe23eabc4c98b48bffcef5a386062, fetched on 2026-10-27; the same bytes as the test kit's `tools/testing/vendor/deepseek_v4/kernel.py` | `59b325083d7103975cba025bd0d60ea343bb82d8fff53088afb7c04bd380c0c2` | MIT, Copyright (c) 2023 DeepSeek (the `LICENSE` beside it) |
| `LICENSE` | `LICENSE` of huggingface.co/deepseek-ai/DeepSeek-V4-Flash-0731 at the same revision; the same bytes as the test kit's `tools/testing/vendor/deepseek_v4/LICENSE` | `f2c6c602815669d292889e5be8c802f2ed950653b77999b1584e8e6aed25d040` | the licence of `kernel.py`: MIT, Copyright (c) 2023 DeepSeek |
