"""A Qwen3.5 configuration built from its revision's vendored files (QCONFIG-1).

The plugin builds `qwen3.8-27b` from the `config.json`, `generation_config.json` and `tokenizer_config.json` of
Qwen/Qwen3.8-27B at 1d4bf0f2, vendored byte for byte in `plugins/vendor/qwen3_5/Qwen3.8-27B/` under VENDOR-1. The first
test holds what it builds to the configuration written by hand from the file, the one the plugin served as a literal
before; the second gives the end ids as the files name them, with and without `generation_config.json`; the third
changes one field the layer code takes as given and expects the build refused by that field's name.
"""

import json
import shutil
from pathlib import Path

import pytest

from pluralis.engine.plugins.qwen3_5.config import (
    CONFIG_FILE,
    FULL,
    GENERATION_FILE,
    LINEAR,
    QWEN38_27B,
    TOKENIZER_FILE,
    VENDOR,
    Qwen35Config,
    RevisionConfigError,
    from_revision_files,
)

REVISION = VENDOR / "Qwen3.8-27B"
# why: by hand from the vendored config.json's text configuration, the served 8,192 positions in place of its 262,144,
# and the end ids generation_config.json names, <|im_end|> then <|endoftext|>
EXPECTED = Qwen35Config(
    vocab_size=248320,
    hidden_size=5120,
    intermediate_size=17408,
    num_hidden_layers=64,
    layer_types=(LINEAR, LINEAR, LINEAR, FULL) * 16,
    num_attention_heads=24,
    num_key_value_heads=4,
    head_dim=256,
    partial_rotary_factor=0.25,
    rope_theta=10_000_000.0,
    mrope_section=(11, 11, 10),
    rms_norm_eps=1e-6,
    linear_conv_kernel_dim=4,
    linear_key_head_dim=128,
    linear_value_head_dim=128,
    linear_num_key_heads=16,
    linear_num_value_heads=48,
    weight_seed=0,
    max_positions=8192,
    eos_token_ids=(248046, 248044),
    tie_word_embeddings=False,
    revision="Qwen3.8-27B",
)


def copied(tmp_path: Path) -> Path:
    """A copy of the vendored revision's folder that a test may change."""
    return Path(shutil.copytree(REVISION, tmp_path / REVISION.name))


def with_fields(folder: Path, file: str, edits: tuple[tuple[tuple[object, ...], object], ...]) -> Path:
    """`folder` with each field at an edit's path of its JSON file `file`, the keys from the file's root, set to the
    edit's value."""
    whole = json.loads((folder / file).read_text(encoding="utf-8"))
    for path, value in edits:
        *parents, last = path
        node = whole
        for key in parents:
            node = node[key]
        node[last] = value
    (folder / file).write_text(json.dumps(whole), encoding="utf-8")
    return folder


@pytest.mark.unit
@pytest.mark.assertion("QCONFIG-1")
def test_qwen3_8_27b_built_from_its_files_is_the_configuration_written_from_its_file():
    """`qwen3.8-27b` built from its vendored files equals, field for field, the configuration written by hand from the
    file. A field read wrong (a head count, a width, a layer type, the rotary base) builds layers that cannot hold the
    checkpoint's tensors or that compute other rows, and a wrong end id serves past each chat turn's `<|im_end|>`."""
    assert QWEN38_27B == EXPECTED


@pytest.mark.unit
@pytest.mark.assertion("QCONFIG-1")
@pytest.mark.parametrize(
    ("generation", "expected"),
    [
        (None, (248046, 248044)),
        ([248044], (248044, 248046)),
        (7, (7, 248046, 248044)),
    ],
    ids=["no-generation-file", "generation-file-ends-at-endoftext-alone", "generation-file-names-another-id"],
)
def test_the_end_ids_are_the_generation_files_then_the_tokenizers_then_the_configs_without_repeats(
    tmp_path, generation, expected
):
    """The end ids are `generation_config.json`'s `eos_token_id` (a list or one id) where the revision has the file,
    then the id of `tokenizer_config.json`'s `eos_token`, `<|im_end|>` 248046, then `config.json`'s `eos_token_id`,
    `<|endoftext|>` 248044, each once. A rule that skipped the generation file would lose its ids or their order, and
    one that read the config's id alone would serve past each chat turn's end."""
    folder = copied(tmp_path)
    if generation is None:
        (folder / GENERATION_FILE).unlink()
    else:
        with_fields(folder, GENERATION_FILE, ((("eos_token_id",), generation),))

    assert from_revision_files(folder).eos_token_ids == expected


@pytest.mark.unit
@pytest.mark.assertion("QCONFIG-1")
@pytest.mark.parametrize(
    ("file", "edits", "field"),
    [
        (CONFIG_FILE, ((("text_config", "tie_word_embeddings"), True),), "tie_word_embeddings"),
        (CONFIG_FILE, ((("tie_word_embeddings",), True),), "tie_word_embeddings"),
        (CONFIG_FILE, ((("text_config", "attn_output_gate"), False),), "attn_output_gate"),
        (CONFIG_FILE, ((("text_config", "mtp_num_hidden_layers"), 2),), "mtp_num_hidden_layers"),
        (CONFIG_FILE, ((("text_config", "rope_parameters", "rope_type"), "yarn"),), "rope_type"),
        (CONFIG_FILE, ((("text_config", "layer_types", 3), "sliding_attention"),), "layer_types"),
        (CONFIG_FILE, ((("architectures",), ["Qwen3_5MoeForConditionalGeneration"]),), "architectures"),
        (TOKENIZER_FILE, ((("eos_token",), "<|no-such-token|>"),), "eos_token"),
    ],
    ids=[
        "text-model-tied-alone",
        "top-level-flag-tied-alone",
        "no-output-gate",
        "two-mtp-layers",
        "yarn-rotary",
        "sliding-attention-layer",
        "another-architecture",
        "end-token-not-in-the-tokenizer",
    ],
)
def test_a_revision_naming_a_value_the_layer_code_does_not_take_is_refused_by_that_field(tmp_path, file, edits, field):
    """A revision whose files name a value the layer code does not compute with, or an end token its tokenizer does
    not hold, is refused before any layer is built, the field named. Built anyway, its checkpoint would load into
    layers that compute another model, or its sessions would run past each chat turn's end."""
    folder = with_fields(copied(tmp_path), file, edits)

    with pytest.raises(RevisionConfigError, match=f"'s {field} is "):
        from_revision_files(folder)
