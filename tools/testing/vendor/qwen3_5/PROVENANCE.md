# The vendored Qwen3.8-27B configuration and index

The configuration files and the index of the checkpoint the Qwen3.5 plugin loads. QCONFIG-1
(`node/engine/tests/test_qwen_config.py`) holds the plugin's `qwen3.8-27b` to the configuration field for field, to
every field the layer code takes as given, and to the generation configuration's end-of-sequence ids. QLOAD-1 (`tests/ring/test_qwen_checkpoint.py`) reads the index through
the plugin's pinned table and holds each stage of the three-stage cut to the shards worked out by hand from the
checkpoint's headers. The files are copied byte for byte; nothing here is edited or formatted. VENDOR-1 (`tests/lint/test_vendor.py`) checks its SHA-256
against the digest below, so an edit in place fails the lint lane instead of quietly moving the configuration the
plugin is held to. The folder sits under `tools/testing/vendor/`, which the gates leave out for the reason
`tools/testing/vendor/deepseek_v4/PROVENANCE.md` gives.

## The files

| file | upstream | SHA-256 | licence |
|---|---|---|---|
| `model.safetensors.index.json` | `model.safetensors.index.json` of huggingface.co/Qwen/Qwen3.8-27B at revision 1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0, fetched on 2026-10-29, its git blob id (da35e3c564457dface7d138f0b6cac284ff8958c) the one that revision's tree lists: the weight map of the checkpoint's 1,199 tensors over its 18 shards, its total size written as a float | `77042094076611b69791a610065f28b7013b8c621795fa86ddccc8bac7d1b9df` | Apache-2.0, Copyright 2026 Alibaba Cloud (the model card's `license: apache-2.0` and the repository's `LICENSE`) |
| `config.json` | `config.json` of huggingface.co/Qwen/Qwen3.8-27B at revision 1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0, fetched on 2026-10-29, its git blob id (706cebd746c4b6f2b1d1f892630867acfdfd3df8) the one that revision's tree lists: the model's configuration as transformers 5.8.0.dev0 wrote it, its text model under `text_config` | `191e0af232104ed8b65258cf3fb2b842e288008baca7633c11b82a1ac7203aab` | Apache-2.0, Copyright 2026 Alibaba Cloud (the model card's `license: apache-2.0` and the repository's `LICENSE`) |
| `generation_config.json` | `generation_config.json` of huggingface.co/Qwen/Qwen3.8-27B at revision 1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0, fetched on 2026-11-03, its git blob id (023756cfadf88e5bf69eefeee3e172f38c448d64) the one that revision's tree lists: the sampling defaults and the end-of-sequence ids generation stops at, `<\|im_end\|>` (248046) and `<\|endoftext\|>` (248044) | `e70c136c1b78ddc1fb0905bac8e733a4dc448d4f852a5dd75143fffc70be550e` | Apache-2.0, Copyright 2026 Alibaba Cloud (the model card's `license: apache-2.0` and the repository's `LICENSE`) |
