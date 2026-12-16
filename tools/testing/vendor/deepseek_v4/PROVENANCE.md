# The vendored DeepSeek V4 reference

The ring lane's oracle for the tiny DeepSeek V4: DeepSeek's own reference model, whose GPU kernels the test kit's
`pluralis.testing.reference.deepseek_v4_kernels` transcribes in plain torch for the CPU. MODEL-1 to MODEL-3
(`tests/ring/`, and `node/engine/tests/gpu/` on a CUDA device) hold the plugin's layer code within the error margins of
these files, run in bf16 and in float64 on the plugin's seeded weights through the driver
`pluralis.testing.reference.deepseek_v4`: MARGIN-1 against the float64 run and KERNEL-1's gate against the bf16 run,
row by row. DeepSeek's
GPU kernels are here too, for the GPU oracle, which runs DeepSeek's model over them on a CUDA device. Every file is
copied byte for byte; nothing here is edited, formatted or linted. VENDOR-1 (`tests/lint/test_vendor.py`) checks each
file's SHA-256 against the digest below, so an edit in place fails the lint lane instead of quietly moving the oracle.

## Why the folder is excluded from the gates

This is third-party code kept byte for byte as upstream wrote it, so that MODEL-1 compares against DeepSeek's code
and not a reformatted copy; formatting or linting it would change the bytes VENDOR-1 pins. The same reason is written
at each exclusion: `ruff.toml`, `pyrightconfig.json`, `.pre-commit-config.yaml`, `tools/lint/repo_files.py` and the test
kit's deptry table in `tools/testing/pyproject.toml`. No other folder of source is excluded.

## The files

| file | upstream | SHA-256 | licence |
|---|---|---|---|
| `model.py` | `inference/model.py` of DeepSeek V4 Flash, huggingface.co/deepseek-ai/DeepSeek-V4-Flash-0731, the snapshot of 2026-07-31, as vendored in wan-pp at `vendor/deepseek_v4_ref/inference/model.py` (commit 020a01c). The same bytes are `inference/model.py` of huggingface.co/deepseek-ai/DeepSeek-V4-Pro-DSpark at revision 7c09739fd136abfb70a49ec334157f65f45b52cd, and of huggingface.co/deepseek-ai/DeepSeek-V4-Pro-0813 at revision 72e1d3230f6c080a530b0a1d46f8eb4602340597, whose tree lists this file's git blob id (76122da98a9abd3ecab9e3e6d6ed181abcba3bee), so V4 Pro 0813's oracle is this file | `c0c19e6c9fa439bac7fbb1c5bc1868232dfd5aa2f439a548d0e33dcc2a9edd3f` | MIT, DeepSeek (the model card's `license: mit` and the repository's `LICENSE`) |
| `LICENSE` | `LICENSE` of huggingface.co/deepseek-ai/DeepSeek-V4-Flash-0731, byte for byte the same file as in huggingface.co/deepseek-ai/DeepSeek-V4-Pro-DSpark, fetched on 2026-10-23 | `f2c6c602815669d292889e5be8c802f2ed950653b77999b1584e8e6aed25d040` | the licence of `model.py`: MIT, Copyright (c) 2023 DeepSeek |
| `kernel.py` | `inference/kernel.py` of huggingface.co/deepseek-ai/DeepSeek-V4-Flash-0731 at revision 7872f01b1d1fe23eabc4c98b48bffcef5a386062, fetched on 2026-10-27; the same bytes as wan-pp's `vendor/deepseek_v4_ref/inference/kernel.py` (commit 020a01c), and at that revision `inference/model.py` is the vendored `model.py` and `LICENSE` the vendored `LICENSE`; DeepSeek-V4-Pro-0813 at 72e1d323 lists the same git blob id (ad550ce13382a964ec5613acddcd96315b662f9a) for its `inference/kernel.py` | `59b325083d7103975cba025bd0d60ea343bb82d8fff53088afb7c04bd380c0c2` | MIT, Copyright (c) 2023 DeepSeek (the `LICENSE` above) |
| `convert.py` | `inference/convert.py` of huggingface.co/deepseek-ai/DeepSeek-V4-Flash-0731 at revision 7872f01b1d1fe23eabc4c98b48bffcef5a386062, fetched on 2026-10-28, its git blob id the one that revision's tree lists; the same bytes as wan-pp's `vendor/deepseek_v4_ref/inference/convert.py` (commit 020a01c), and as `inference/convert.py` of DeepSeek-V4-Pro-0813 at 72e1d323, whose tree lists the same git blob id (ab0b3cb7a122c785bad0f82babde50515be954ed) | `6efe65ebc66b18c9f2656816608f941cacfe20da79c2dee19040ecbee8b42bfe` | MIT, Copyright (c) 2023 DeepSeek (the `LICENSE` above) |
| `encoding_tests/test_input_1.json` | `encoding/tests/test_input_1.json` of the same revision, fetched on 2026-11-03, its git blob id (d423b221fa88153a826f7724cc938e0703858c21) the one that revision's tree lists: DeepSeek's first encoding case: a system prompt, two tools, a tool call and its result; RENDER-1's oracle for the plugin's V4 rendering | `10e0c074c977c3a80daab758af28219c6b1c2bd7f3f5cf2890c84b361cc32897` | MIT, Copyright (c) 2023 DeepSeek (the `LICENSE` above) |
| `encoding_tests/test_output_1.txt` | `encoding/tests/test_output_1.txt` of the same revision, fetched on 2026-11-03, its git blob id (7e3c9bd5a394617f02d76384d613d991e60d48bd) the one that revision's tree lists: the prompt DeepSeek's encoding gives the first case in thinking mode; RENDER-1's oracle for the plugin's V4 rendering | `9b366d9d2eac842a6e890594aac0b58648e5623717202b33497afadf03e26540` | MIT, Copyright (c) 2023 DeepSeek (the `LICENSE` above) |
| `encoding_tests/test_input_2.json` | `encoding/tests/test_input_2.json` of the same revision, fetched on 2026-11-03, its git blob id (13b3454a902deecafe75644b41cd6b3e4a0e5354) the one that revision's tree lists: DeepSeek's second encoding case: two turns with reasoning and no tools; RENDER-1's oracle for the plugin's V4 rendering | `c44ae0db20fafff38a6021e8068d7ed6e28605d76cafd20be80b03398509f447` | MIT, Copyright (c) 2023 DeepSeek (the `LICENSE` above) |
| `encoding_tests/test_output_2.txt` | `encoding/tests/test_output_2.txt` of the same revision, fetched on 2026-11-03, its git blob id (fc397ef549728ad6083a577010192e62f3edeee4) the one that revision's tree lists: the prompt DeepSeek's encoding gives the second case in thinking mode, the first turn's reasoning dropped; RENDER-1's oracle for the plugin's V4 rendering | `ca66b01a1ac3a204bb032c928fb607d4877171e998a50f7f89f39fa821b75665` | MIT, Copyright (c) 2023 DeepSeek (the `LICENSE` above) |

`model.py` imports `act_quant`, `fp4_act_quant`, `fp8_gemm`, `fp4_gemm`, `sparse_attn` and `hc_split_sinkhorn` from a
module named `kernel`, and `rotate_activation` imports `hadamard_transform` from `fast_hadamard_transform` at call
time. Upstream both are CUDA code (`kernel.py`'s tilelang kernels, and a CUDA extension). The driver loads `model.py`
once per device type, with the kernels of that device registered under `kernel` only while `model.py` executes: on the
CPU the test kit's `deepseek_v4_kernels`, which defines the same names in plain torch, and on a CUDA device `kernel.py`
itself, the GPU oracle, which imports tilelang, so only the CUDA build can load it. It binds each loaded model's
`rotate_activation` to its device's Hadamard transform, `deepseek_v4_kernels`' or fast_hadamard_transform's, since
upstream imports `fast_hadamard_transform` at call time, a name the two models would share. It then aligns the two
top-k sites of `model.py`, the MoE gate and the indexer, to one total order (score descending, then index ascending) by
subclassing `Gate` and `Indexer`, because `Tensor.topk` leaves the order of tied scores undefined; the files themselves
are not touched.

## What is left out

Upstream's `generate.py` and the tokenizer: the tiny model takes token ids. The chat encoding itself is the engine's
(`node/engine/src/pluralis/engine/plugins/vendor/deepseek_v4/`); only its test cases are here, as RENDER-1's oracle. The weights: the driver
copies the plugin's seeded weights into the reference model, so no checkpoint is vendored. The quantised tiny
configuration's weights take `convert.py`'s rules, which the plugin's `weights.py` ports, since the engine installs
neither `tqdm` nor `safetensors`, both of which `convert.py` imports.

`convert.py` itself is here as the oracle of the checkpoint path (LOAD-5). The driver runs it over a tiny checkpoint in
V4 Flash's stored formats, as DeepSeek's `inference/README.md` runs it but with one rank of model parallelism, and the
test loads its output into DeepSeek's model with `load_model`, as `generate.py` does, so the plugin's reading of a
checkpoint is graded against DeepSeek's own. The test environment has both of its imports through transformers. Each real model's `inference/config.json`
is the plugin's (`node/engine/src/pluralis/engine/plugins/vendor/deepseek_v4/`), which CONFIG-5 holds to the
`ModelArgs` that DeepSeek builds from it.
