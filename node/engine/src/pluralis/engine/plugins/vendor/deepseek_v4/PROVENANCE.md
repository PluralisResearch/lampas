# DeepSeek V4's chat encoding and revisions' configuration

The coordinator's endpoint renders a chat request for DeepSeek V4 with DeepSeek's own prompt encoding, so the prompt
ids it serves are the ones DeepSeek's code gives (`pluralis.engine.plugins.deepseek_v4.chat`). The plugin builds each
real model's configuration from its revision's `inference/config.json`, the file DeepSeek's `generate.py` reads into
`ModelArgs`, and its `generation_config.json`, in a folder named after the repository
(`pluralis.engine.plugins.deepseek_v4.config`), and the engine build hashes every file here
(`pluralis.engine.config.ENGINE_BUILD`). The files are copied byte for byte; nothing here is edited, formatted or
linted. VENDOR-1 (`tests/lint/test_vendor.py`) checks each file's
SHA-256 against the digest below, so an edit in place fails the lint lane instead of quietly changing the prompts the
ring serves.

## Why the folder is excluded from the gates

This is third-party code kept byte for byte as upstream wrote it, so that the endpoint renders with DeepSeek's code
and not a reformatted copy; formatting or linting it would change the bytes VENDOR-1 pins. The same reason is written
at each exclusion: `ruff.toml`, `pyrightconfig.json`, `.pre-commit-config.yaml` and `tools/lint/repo_files.py`. The
plugin imports the module by name and calls only `encode_messages`, with messages the contracts package has already
checked, so the module's own asserts and its bare `except` never decide what is served.

## The files

| file | upstream | SHA-256 | licence |
|---|---|---|---|
| `encoding_dsv4.py` | `encoding/encoding_dsv4.py` of huggingface.co/deepseek-ai/DeepSeek-V4-Flash-0731 at revision 7872f01b1d1fe23eabc4c98b48bffcef5a386062, its git blob id (66f2d30ece5a93e08fbab47aeb9f3541830930ef) the one that revision's tree lists | `abc0d26120250dda0ae077dc64aa28836026e61e970854aaeb792445e6a0dde6` | MIT, Copyright (c) 2023 DeepSeek (the `LICENSE` beside it) |
| `LICENSE` | `LICENSE` of the same revision, its git blob id (d62e3bef9f054f21b7fc616365850fbf879a99ff) the one that revision's tree lists; the same bytes as `kernels/vendor/deepseek_v4/LICENSE` | `f2c6c602815669d292889e5be8c802f2ed950653b77999b1584e8e6aed25d040` | the licence of every file here: MIT, Copyright (c) 2023 DeepSeek |
| `DeepSeek-V4-Flash-0731/inference/config.json` | `inference/config.json` of huggingface.co/deepseek-ai/DeepSeek-V4-Flash-0731 at revision 7872f01b1d1fe23eabc4c98b48bffcef5a386062, fetched on 2026-11-04, its git blob id (ae821a241ede20512c84f4eacb6a429ceea187c1) the one that revision's tree lists | `c90861f3d10a9e4ef5954f8f1a34c529d480da1c5799f84660028f4e38e14e71` | MIT, Copyright (c) 2023 DeepSeek (the `LICENSE` beside it) |
| `DeepSeek-V4-Flash-0731/generation_config.json` | `generation_config.json` of the same revision, fetched on 2026-11-04, its git blob id (c56a8c5bf06ff7740b6a33ee67b38b6237a230b1) the one that revision's tree lists | `5fccff80f55a4d455bbe516bdd552edf3e9623df95e99fbf2a3c3389fdf91af0` | MIT, Copyright (c) 2023 DeepSeek (the `LICENSE` beside it) |
| `DeepSeek-V4-Pro-0813/inference/config.json` | `inference/config.json` of huggingface.co/deepseek-ai/DeepSeek-V4-Pro-0813 at revision 72e1d3230f6c080a530b0a1d46f8eb4602340597, fetched on 2026-11-04, its git blob id (1e35b694f10a64330588a0591d804b5727520435) the one that revision's tree lists | `801bc719d08cd5be57cddc185cac621417522810e29d0314849c939bf0176ee7` | MIT, Copyright (c) 2023 DeepSeek (the `LICENSE` beside it, whose git blob id that revision's tree lists too) |
| `DeepSeek-V4-Pro-0813/generation_config.json` | `generation_config.json` of the same revision, fetched on 2026-11-04, its git blob id (c56a8c5bf06ff7740b6a33ee67b38b6237a230b1) the one that revision's tree lists, the same bytes as V4 Flash 0731's | `5fccff80f55a4d455bbe516bdd552edf3e9623df95e99fbf2a3c3389fdf91af0` | MIT, Copyright (c) 2023 DeepSeek (the `LICENSE` beside it) |
