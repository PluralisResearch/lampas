# vLLM's copy of flash-linear-attention's gated delta rule kernels

The CUDA path of the Gated DeltaNet's operators (`pluralis.engine.kernels`) runs these Triton kernels for Qwen3.5: the
recurrent form, which writes the state after each position into its slot (`fused_recurrent.py`), and the chunk form for
a prompt chunk (`chunk.py` and the files it calls). They are vLLM's copy of flash-linear-attention (FLA), which vLLM
changed to write a state per position and to keep the state value-major, `[value dim, key dim]` per head. The files are
copied byte for byte from vLLM v0.31.0, the newest release older than the dependency cooldown's 14 days; nothing here
is edited, formatted or linted. VENDOR-1 (`tests/lint/test_vendor.py`) checks each file's SHA-256 against the digest
below.

## How the engine loads them

The files import five names from vLLM: `tl`, `triton` and `tldevice` from `vllm.triton_utils`, `current_platform` from
`vllm.platforms`, and `gpu_sync_allowed` and `async_tensor_h2d` from `vllm.utils`. vLLM is not a dependency, so the
engine's loader supplies those names while the files import and refuses to load when a module named `vllm` is already
present. The files read eight environment variables when they import (`FLA_USE_FAST_OPS`, `FLA_COMPILER_MODE`,
`FLA_CI_ENV`, `GDN_RECOMPUTE_SUPPRESS_LEVEL`, `FLA_USE_CUDA_GRAPH`, `FLA_USE_TMA`, `USE_DEFAULT_FLA_NORM` and
`FLA_TRIL_PRECISION`), and the loader refuses to load while any is set, since two of them change the kernels'
arithmetic. Only the CUDA path imports these files, and only on a machine with Triton, which comes with the CUDA build
of torch.

## Why the folder is excluded from the gates

This is third-party code kept byte for byte as upstream wrote it, so that the engine runs vLLM's kernels and not a
reformatted copy; formatting or linting it would change the bytes VENDOR-1 pins. The whole `kernels/vendor/` folder is
excluded for that reason at each gate: `ruff.toml`, `pyrightconfig.json`, `.pre-commit-config.yaml` and
`tools/lint/repo_files.py`.

## The files

Each `.py` file is Apache-2.0, Copyright contributors to the vLLM project, over code copied from flash-linear-attention
under the MIT License, Copyright (c) 2023-2025 Songlin Yang and Yu Zhang, as its header says. Upstream is
github.com/vllm-project/vllm at commit db9527a46873454610df6dbedf79a36d6bf1a7f6 (tag v0.31.0, committed 2026-10-02),
fetched on 2026-10-28; each file is `vllm/third_party/flash_linear_attention/ops/<file>` there, and `LICENSE` is
`vllm/third_party/flash_linear_attention/LICENSE`.

| file | upstream | SHA-256 | licence |
|---|---|---|---|
| `chunk.py` | `ops/chunk.py`, git blob caf8b0c9 | `c105ead259e86aedc248c53e7c4cef07034d0ff12da608d80265d1dd0990803f` | Apache-2.0 over MIT |
| `chunk_delta_h.py` | `ops/chunk_delta_h.py`, git blob eb1c3af1 | `1b3ad391f939d9443c6b7adb19e57fe381bd5dccea064e8417a4f85b0e713b26` | Apache-2.0 over MIT |
| `chunk_o.py` | `ops/chunk_o.py`, git blob 0c323b8c | `3b63b836a8cc561723c23db5a528a0b474d9cd78508d610f0b348c585a889a19` | Apache-2.0 over MIT |
| `chunk_scaled_dot_kkt.py` | `ops/chunk_scaled_dot_kkt.py`, git blob 10ff970c | `7ae41df3755acc7e925a134d848f78bb5fc00b90069039d86403c5853323ea42` | Apache-2.0 over MIT |
| `cumsum.py` | `ops/cumsum.py`, git blob b0820104 | `d818215669b451868823202ac0bcea77e7a9d75957254c7c1060a73a55dc39b6` | Apache-2.0 over MIT |
| `fused_recurrent.py` | `ops/fused_recurrent.py`, git blob eb08b938 | `fe6f1311014809040497aa0a623e7fa97f4b3457cdc7ee1f1f8aed21f326f755` | Apache-2.0 over MIT |
| `index.py` | `ops/index.py`, git blob 880be774 | `a4f8b2c052635cb519a80099e8a85411d1d5d6880b38f466788259bbe66b154d` | Apache-2.0 over MIT |
| `l2norm.py` | `ops/l2norm.py`, git blob 2eb137a2 | `520f4513ef4fc97e6b88dc07877cca8e29da0d34e44673fe989e3af002d86381` | Apache-2.0 over MIT |
| `op.py` | `ops/op.py`, git blob 777ca585 | `456da84fd12411cf53c96a90dd4f78f49afb454c3d51d2c524ea8e7106fe8ae5` | Apache-2.0 over MIT |
| `solve_tril.py` | `ops/solve_tril.py`, git blob 8d3811ca | `d1a4ff27623a938825052500afa7e2aa24fadd2fa4c9be6376c9128824f86f82` | Apache-2.0 over MIT |
| `utils.py` | `ops/utils.py`, git blob d8e7db93 | `d6c90d36505e02086954c23ca4dd2fea82a69416d68ff1d0501e16b3148b5b0c` | Apache-2.0 over MIT |
| `wy_fast.py` | `ops/wy_fast.py`, git blob 52d2b281 | `c9fc8259db0a8746dc04f1d799cb73333457118cf89a0bdce8dde8a80a28cd96` | Apache-2.0 over MIT |
| `LICENSE` | `LICENSE` of the folder, git blob 559c4d95 | `1350bfbef13ce4d3d3bdaa2f1fc4b1d1117d846732a2a62f891a67f3d5356d0d` | flash-linear-attention's MIT notice, Copyright (c) 2023-2025 Songlin Yang, Yu Zhang |

Left out of vLLM's folder: `ops/__init__.py`, which imports `layernorm_guard.py` and through it einops and vLLM's
warm-up modules, and the kernels the engine never calls (`fused_sigmoid_gating.py`, `fused_gdn_prefill_post_conv.py`,
`fused_norm_gate.py`, `layernorm_guard.py`, `kda.py`). After v0.31.0, vLLM changed these files only to move the chunk
kernels off `tl.make_block_ptr` for Triton's main branch (#60502) and to retune the packed decode kernel for capability
9.0 and the 10.x family, neither of which this engine runs.
