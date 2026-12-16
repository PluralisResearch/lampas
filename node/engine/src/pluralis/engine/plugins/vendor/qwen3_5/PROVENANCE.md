# Qwen3.5 revisions' chat template and configuration

The coordinator's endpoint renders a chat request for each Qwen3.5 model with its revision's own Jinja chat template, in the
environment transformers renders it in, so the prompt ids it serves are the ones transformers' `apply_chat_template`
gives (`pluralis.engine.plugins.qwen3_5.chat`). The plugin builds each real model's configuration from its revision's
`config.json`, `tokenizer_config.json` and, where the revision has one, `generation_config.json`, in a folder named
after the repository (`pluralis.engine.plugins.qwen3_5.config`), and the engine build hashes every file here
(`pluralis.engine.config.ENGINE_BUILD`). The files are copied byte for byte; nothing here is edited or formatted. VENDOR-1 (`tests/lint/test_vendor.py`) checks each file's SHA-256 against the digest below, and the plugin
holds the template to the same digest each time it reads it.

## Why the folder is excluded from the gates

The template is upstream's bytes, without a final newline, so the fixers would change what VENDOR-1 pins; the same
reason is written at each exclusion: `ruff.toml`, `pyrightconfig.json`, `.pre-commit-config.yaml` and
`tools/lint/repo_files.py`.

## The files

| file | upstream | SHA-256 | licence |
|---|---|---|---|
| `Qwen3.8-27B/chat_template.jinja` | `chat_template.jinja` of huggingface.co/Qwen/Qwen3.8-27B at revision 1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0, its git blob id (c0c686f9c38d70d179fb7b5f5aa7530bc913dda3) the one that revision's tree lists | `c3cf9e34abf4f9e36c2d72165aa9c132d3e2a725b6c2586aaa3a8af9d7a81041` | Apache-2.0, Copyright 2026 Alibaba Cloud (the `LICENSE` beside it and the model card's `license: apache-2.0`) |
| `LICENSE` | `LICENSE` of the same revision, its git blob id (f938136e3adacfd92be087f6e113b5d6d97f678f) the one that revision's tree lists | `bbedc3fda3305820b977265f01b8619d87570a6739de3a5582c3464840f1e57a` | the licence of every file here: Apache-2.0 |
| `Qwen3.8-27B/config.json` | `config.json` of huggingface.co/Qwen/Qwen3.8-27B at revision 1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0, fetched on 2026-11-03, its git blob id (706cebd746c4b6f2b1d1f892630867acfdfd3df8) the one that revision's tree lists | `191e0af232104ed8b65258cf3fb2b842e288008baca7633c11b82a1ac7203aab` | Apache-2.0 (the `LICENSE` beside it) |
| `Qwen3.8-27B/generation_config.json` | `generation_config.json` of huggingface.co/Qwen/Qwen3.8-27B at revision 1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0, fetched on 2026-11-03, its git blob id (023756cfadf88e5bf69eefeee3e172f38c448d64) the one that revision's tree lists | `e70c136c1b78ddc1fb0905bac8e733a4dc448d4f852a5dd75143fffc70be550e` | Apache-2.0 (the `LICENSE` beside it) |
| `Qwen3.8-27B/tokenizer_config.json` | `tokenizer_config.json` of huggingface.co/Qwen/Qwen3.8-27B at revision 1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0, fetched on 2026-11-03, its git blob id (5de744b3fca2129d7186979ae47c06be33903243) the one that revision's tree lists | `b11349aafa7cdc6a320767cf7ceb29ed82f7eda5d65e8e0819e76f0ce947bf27` | Apache-2.0 (the `LICENSE` beside it) |
| `Qwen3.5-4B/config.json` | `config.json` of huggingface.co/Qwen/Qwen3.5-4B at revision 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a, fetched on 2026-11-03, its git blob id (557d961b205319c6a7da5f757f565b69b3967b7d) the one that revision's tree lists; the revision has no generation_config.json | `ddc63e1c717afa86c865bb5e01313d89d72bb53b97ad4a8a03ba8510c0621670` | Apache-2.0 (the model card's `license: apache-2.0`; the revision's `LICENSE` has the blob id of the `LICENSE` beside it) |
| `Qwen3.5-4B/tokenizer_config.json` | `tokenizer_config.json` of huggingface.co/Qwen/Qwen3.5-4B at revision 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a, fetched on 2026-11-03, its git blob id (eda48d3e75a8e59a8479ee4ec8b37f76e711d9c1) the one that revision's tree lists; the revision has no generation_config.json | `316230d6a809701f4db5ea8f8fc862bc3a6f3229c937c174e674ff3ca0a64ac8` | Apache-2.0 (the model card's `license: apache-2.0`; the revision's `LICENSE` has the blob id of the `LICENSE` beside it) |
| `Qwen3.5-4B/chat_template.jinja` | `chat_template.jinja` of huggingface.co/Qwen/Qwen3.5-4B at revision 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a, fetched on 2026-11-03, its git blob id (a585dec894e63da457d9440ec6aa7caa16d20860) the one that revision's tree lists | `a4aee8afcf2e0711942cf848899be66016f8d14a889ff9ede07bca099c28f715` | Apache-2.0 (the model card's `license: apache-2.0`) |
