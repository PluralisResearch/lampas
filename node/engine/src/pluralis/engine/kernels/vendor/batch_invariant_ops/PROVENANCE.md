# thinking-machines' batch-invariant matrix product

The CUDA path's matrix products for Qwen3.5 run `matmul_persistent` from thinking-machines-lab's `batch_invariant_ops`,
a persistent Triton GEMM with one fixed tile for each dtype, so a row's result does not depend on how many rows the
call holds. A verify frame's K + 1 rows then give each row the bits a frame of one row gives it. vLLM's and SGLang's
batch-invariant modes descend from this file. The file is copied byte for byte; nothing here is edited, formatted or
linted. VENDOR-1 (`tests/lint/test_vendor.py`) checks each file's SHA-256 against the digest below.

The engine calls `matmul_persistent` directly. It doesn't turn on the file's batch-invariant mode, which overrides
torch's `aten::mm`, `aten::addmm`, `aten::_log_softmax` and `aten::mean.dim` for every CUDA call in the process. The
file imports only torch and Triton, and Triton comes with the CUDA build of torch, so only the CUDA path imports it.

## Why the folder is excluded from the gates

This is third-party code kept byte for byte as upstream wrote it, so that the engine runs the published kernel and not a
reformatted copy; formatting or linting it would change the bytes VENDOR-1 pins. The whole `kernels/vendor/` folder is
excluded for that reason at each gate: `ruff.toml`, `pyrightconfig.json`, `.pre-commit-config.yaml` and
`tools/lint/repo_files.py`.

## The files

Upstream is github.com/thinking-machines-lab/batch_invariant_ops at commit f22b1fbe534b1fe045080f44a970a441caaf3c4f
(committed 2025-11-04), fetched on 2026-10-28.

| file | upstream | SHA-256 | licence |
|---|---|---|---|
| `batch_invariant_ops.py` | `batch_invariant_ops/batch_invariant_ops.py`, git blob b9021bbe | `dec3895a6d8ebdde31a1007f68d8f6fa562f3af2f96fee94c647075078811ddb` | MIT, Copyright 2025 Thinking Machines Lab (the `LICENSE` beside it) |
| `LICENSE` | `LICENSE`, git blob b12ed580 | `92c5eb1a58091e16d15241de42613872451b0d09455e95072154c974582bd89d` | the licence of `batch_invariant_ops.py` |

Left out: the package's `__init__.py`, which re-exports the mode switches, and its tests and vLLM example.
