# Xiaomi's MiMo-V2 modelling code

The oracle MMODEL-1 (`tests/ring/test_mimo_model.py`) holds the MiMo-V2 plugin's layer code to. The driver
`pluralis.testing.reference.mimo_v2` loads both files as one package, so the modelling file's relative import of its
configuration resolves, builds the text model only and passes in the masks transformers 5.10's own functions make,
since the modelling file calls them with a keyword 5.10 renamed. The files are copied byte for byte; nothing here is
edited or formatted. VENDOR-1 (`tests/lint/test_vendor.py`) checks each file's SHA-256 against the digest below, so an
edit in place fails the lint lane instead of quietly moving the oracle under the test that judges the port. The folder
sits under `tools/testing/vendor/`, which the gates leave out for the reason `tools/testing/vendor/deepseek_v4/
PROVENANCE.md` gives.

## The files

Both are from huggingface.co/XiaomiMiMo/MiMo-V2.6-Pro-RL at revision 73875d00b30a89ef8cc353a0b60b0e9f9561952d, fetched
on 2026-11-06, each git blob id the one that revision's tree lists. Licence: Apache-2.0, as each file's header states
(Copyright 2026 Xiaomi Corporation and Copyright 2026 The HuggingFace Inc. team; the licence's text is the repository's
`LICENSE`); the model card's `license: mit` covers the weights.

| file | upstream, git blob id | SHA-256 |
|---|---|---|
| `modeling_mimo_v2.py` | `modeling_mimo_v2.py`, 40225ab4e30d790eab2a4dbbd74690dbb71c55ad | `a8c3cb3aae473bcc15f023010547c919f15eba6546e6ed7efb61a8937b12f3ad` |
| `configuration_mimo_v2.py` | `configuration_mimo_v2.py`, bb6f447232de5b0a5d773ccd42db63d05ae5acea | `773062ac9850b908eb54751b3e4dbe00e653c0e80595599409e97d0c1af2ce3e` |
