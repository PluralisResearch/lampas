# MiMo-V2.6-Pro-RL's configuration and chat template

The MiMo-V2 plugin builds MiMo-V2.6-Pro-RL's configuration from its revision's `config.json`, `generation_config.json`,
`tokenizer_config.json` and DFlash's `dflash/config.json`, in a folder named after the repository
(`pluralis.engine.plugins.mimo_v2.config`), and its chat text renders with the revision's own Jinja template. The engine
build hashes every file here (`pluralis.engine.config.ENGINE_BUILD`). The files are copied byte for byte; nothing here is
edited or formatted. VENDOR-1 (`tests/lint/test_vendor.py`) checks each file's SHA-256 against the digest below.

## Why the folder is excluded from the gates

The files are upstream's bytes, so the fixers would change what VENDOR-1 pins; the same reason is written at each
exclusion: `ruff.toml`, `pyrightconfig.json`, `.pre-commit-config.yaml` and `tools/lint/repo_files.py`.

## The files

Every file is from huggingface.co/XiaomiMiMo/MiMo-V2.6-Pro-RL at revision 73875d00b30a89ef8cc353a0b60b0e9f9561952d,
fetched on 2026-11-06, its git blob id the one that revision's tree lists. Licence: MIT, the model card's `license: mit`
at that revision. The revision holds no LICENSE file and its model card no copyright line, so `LICENSE` here is the MIT
License's text, as `plugins/vendor/deepseek_v4/LICENSE` gives it, under the copyright line the same revision's
`configuration_mimo_v2.py` and `modeling_mimo_v2.py` carry: `Copyright 2026 Xiaomi Corporation.`

| file | upstream, git blob id | SHA-256 |
|---|---|---|
| `MiMo-V2.6-Pro-RL/config.json` | `config.json`, 74943bea08368aca2990c1e1e1c243c8c885df73 | `a9dc00e2a0c2c172efd198f42e81e41c95472021b57c65366c06587d44038b62` |
| `MiMo-V2.6-Pro-RL/generation_config.json` | `generation_config.json`, 167a2b078ebc16fc7633618141c1f9869783a65c | `eecf00d9701921271c904a916c425ba6db61bcd190902e200d0a322bfd5572dd` |
| `MiMo-V2.6-Pro-RL/tokenizer_config.json` | `tokenizer_config.json`, 39a944cb3f85e797da58bd4ebd0091c60f7bd6d0 | `413a7845f52943ccf4de0e5c838414507d16c44dbf573da9e20bc8902b384d06` |
| `MiMo-V2.6-Pro-RL/chat_template.jinja` | `chat_template.jinja`, 92597ade0e30303fd06966e63f5983efd2d10d16 | `11ea52e156de38a458e6b7720ad45915d65b97d4ec979a09f55e3c9bd1b4d059` |
| `MiMo-V2.6-Pro-RL/dflash/config.json` | `dflash/config.json`, c82619369420e08d64bdcf1ca5a86a7091bc851f | `84addf4aa8d216f15715b571ba045ae06e341eb7ac646ba4db940bad5ffaad3f` |
| `LICENSE` | written here, the MIT License the model card names, as above | `61086f49b6b8288d6bc542b761007a7614ecfffe35917ef6b0f4848777547042` |
