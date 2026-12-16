"""MiMo-V2.6-Pro-RL's configuration built from its revision's vendored files (MCONFIG-1), and the padded QKV form its
checkpoint needs (MWEIGHTS-1).

The plugin builds `mimo-v2.6-pro-rl` from `config.json`, `generation_config.json`, `tokenizer_config.json` and
`dflash/config.json` of XiaomiMiMo/MiMo-V2.6-Pro-RL at 73875d00, vendored byte for byte in
`plugins/vendor/mimo_v2/MiMo-V2.6-Pro-RL/` under VENDOR-1. The first test holds what it builds to the configuration
written by hand from those files; the second changes one value the layer code takes as given and expects the build
refused by that field's name; the third pads a fused projection's chunks and reads its block scales.
"""

import json
import re
import shutil
from pathlib import Path

import pytest
import torch

from pluralis.engine.plugins.checkpoint import CheckpointError
from pluralis.engine.plugins.mimo_v2.config import (
    CONFIG_FILE,
    DENSE,
    DRAFTER_FILE,
    GLOBAL,
    MIMO_V26_PRO_RL,
    ROUTED,
    TOKENIZER_FILE,
    VENDOR,
    WINDOW,
    DrafterConfig,
    MiMoConfig,
    RevisionConfigError,
    from_revision_files,
)
from pluralis.engine.plugins.stored_forms import bf16_from_fp8, padded_chunks

REVISION = VENDOR / "MiMo-V2.6-Pro-RL"
REVISION_CONFIG = json.loads((REVISION / CONFIG_FILE).read_text())
PATTERN, IGNORED = REVISION_CONFIG["hybrid_layer_pattern"], REVISION_CONFIG["quantization_config"]["ignored_layers"]
# why: by hand from the vendored files: hybrid_layer_pattern's zeros at 0, 7, 15, 23, 31, 39, 47, 55, 62 and 69,
# moe_layer_freq's one zero at 0, int(192 x 0.334) = 64 rotary dims, int(128 x 0.5) = 64 for DFlash, the end ids of
# generation_config.json (the tokenizer's <|im_end|>, 151645, and the config's are among them), and the served
# context, the engine's cap of 262,144 positions, under the revision's 1,048,576
GLOBALS = (0, 7, 15, 23, 31, 39, 47, 55, 62, 69)
BY_HAND = MiMoConfig(
    vocab_size=152576,
    hidden_size=6144,
    intermediate_size=16384,
    moe_intermediate_size=2048,
    num_hidden_layers=70,
    layer_types=tuple(GLOBAL if layer in GLOBALS else WINDOW for layer in range(70)),
    mlp_types=(DENSE, *(ROUTED,) * 69),
    num_attention_heads=128,
    num_key_value_heads=8,
    head_dim=192,
    v_head_dim=128,
    rotary_dim=64,
    rope_theta=10_000_000.0,
    swa_rope_theta=10_000.0,
    sliding_window=128,
    attention_value_scale=0.612,
    rms_norm_eps=1e-5,
    n_routed_experts=384,
    num_experts_per_tok=8,
    drafter=DrafterConfig(
        num_hidden_layers=5,
        num_attention_heads=128,
        num_key_value_heads=8,
        head_dim=128,
        intermediate_size=16384,
        block_size=8,
        sliding_window=1024,
        taps=(0, 15, 31, 47, 69),
        mask_token_id=151675,
        rope_theta=10_000.0,
        rotary_dim=64,
    ),
    weight_seed=0,
    max_positions=262_144,
    eos_token_ids=(151643, 151645, 151672),
    revision="MiMo-V2.6-Pro-RL",
)


def copied(tmp_path: Path) -> Path:
    folder = tmp_path / REVISION.name
    shutil.copytree(REVISION, folder)
    return folder


def with_field(folder: Path, file: str, path: tuple[str, ...], value: object) -> Path:
    document = json.loads((folder / file).read_text())
    target = document
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    (folder / file).write_text(json.dumps(document))
    return folder


@pytest.mark.unit
@pytest.mark.assertion("MCONFIG-1")
def test_mimo_v2_6_pro_rl_built_from_its_files_is_the_configuration_written_from_them():
    """The configuration built from the vendored files equals, field for field, the one written by hand from them,
    and its fused QKV chunk is 16 query heads and one key and one value head, 3,392 rows padded to 3,456. A build that
    read the window layers as global, the rotary width as 65, DFlash's taps or mask token from another field, or the
    end ids without generation_config.json's would serve another model or run past each turn's end."""
    assert MIMO_V26_PRO_RL == BY_HAND
    assert (MIMO_V26_PRO_RL.qkv_chunk_rows(), MIMO_V26_PRO_RL.padded_chunk_rows()) == (3392, 3456)


@pytest.mark.unit
@pytest.mark.assertion("MCONFIG-1")
@pytest.mark.parametrize(
    ("file", "path", "value", "field"),
    [
        (CONFIG_FILE, ("scoring_func",), "softmax", "scoring_func"),
        (CONFIG_FILE, ("n_group",), 8, "n_group"),
        (CONFIG_FILE, ("n_shared_experts",), 1, "n_shared_experts"),
        (CONFIG_FILE, ("tie_word_embeddings",), True, "tie_word_embeddings"),
        (CONFIG_FILE, ("quantization_config", "weight_block_size"), [64, 64], "quantization_config.weight_block_size"),
        (CONFIG_FILE, ("swa_head_dim",), 128, "swa head shape"),
        (DRAFTER_FILE, ("is_causal",), True, "dflash/is_causal"),
        (DRAFTER_FILE, ("hidden_size",), 4096, "dflash/hidden_size"),
        (CONFIG_FILE, ("rope_parameters", "rope_type"), "yarn", "rope_parameters.rope_type"),
        (CONFIG_FILE, ("rope_scaling",), {"factor": 4.0}, "rope_scaling"),
        (CONFIG_FILE, ("rope_parameters", "partial_rotary_factor"), 0.5, "rope_parameters.partial_rotary_factor"),
        (CONFIG_FILE, ("hybrid_layer_pattern",), [*PATTERN, 1], "hybrid_layer_pattern length"),
        (DRAFTER_FILE, ("layer_types",), ["sliding_attention"] * 4, "dflash/layer_types length"),
        (DRAFTER_FILE, ("sliding_window",), 4, "dflash/block_size"),
        (DRAFTER_FILE, ("dflash_config", "target_layer_ids"), [0, 15, 31, 47, 70], "dflash/target_layer_ids"),
        (DRAFTER_FILE, ("dflash_config", "target_layer_ids"), [0, 15, 15, 47, 69], "dflash/target_layer_ids repeated"),
        (TOKENIZER_FILE, ("eos_token",), "<|no-such-token|>", "eos_token"),
        (CONFIG_FILE, ("sliding_window_size",), 256, "sliding_window_size"),
        (CONFIG_FILE, ("quantization_config", "ignored_layers"), IGNORED[1:], "quantization_config.ignored_layers"),
        (CONFIG_FILE, ("rope_parameters", "type"), "yarn", "rope_parameters.type"),
        (CONFIG_FILE, ("rope_theta",), 1_000_000.0, "rope_theta"),
        (CONFIG_FILE, ("moe_layer_freq",), [0, *[1] * 70], "moe_layer_freq length"),
        (CONFIG_FILE, ("moe_router_dtype",), "float32", "moe_router_dtype"),
    ],
    ids=[
        "softmax-router",
        "group-limited-routing",
        "a-shared-expert",
        "tied-embeddings",
        "another-fp8-block",
        "window-layers-of-another-head-shape",
        "a-causal-drafter",
        "a-drafter-of-another-width",
        "yarn-rotary",
        "rotary-scaling",
        "two-rotary-factors",
        "a-pattern-longer-than-the-layers",
        "a-drafter-of-another-layer-count",
        "a-block-longer-than-the-drafters-window",
        "a-tap-past-the-last-layer",
        "a-layer-tapped-twice",
        "an-end-token-not-in-the-tokenizer",
        "two-windows",
        "an-o-proj-in-fp8",
        "yarn-by-the-legacy-key",
        "two-rotary-bases",
        "a-routing-pattern-longer-than-the-layers",
        "an-fp32-router",
    ],
)
def test_a_revision_naming_a_value_the_layer_code_does_not_take_is_refused_by_that_field(
    tmp_path, file, path, value, field
):
    """A revision whose files name a value the layer code does not compute with is refused before any layer is built,
    the field named: another router, group-limited routing, a shared expert, tied embeddings, another FP8 block, window
    layers of another head shape, a causal drafter or one of another width, yarn or scaled rotary embedding, two
    rotary factors, a layer pattern of another length, a drafter of another layer count or with a block past its
    window, a tap past the last layer or a layer tapped twice, an end token the tokenizer lacks, two window sizes, a
    layer's `o_proj` quantised, yarn named by the legacy `type` key, two rotary bases, a routing pattern of another
    length, or an fp32 router. Built anyway, the checkpoint would load into layers that compute another model, or
    DFlash would draft from a context it was not trained on, or from a sum missing a tap's product."""
    folder = with_field(copied(tmp_path), file, path, value)

    with pytest.raises(RevisionConfigError, match=f"'s {field} is "):
        from_revision_files(folder)


@pytest.mark.unit
@pytest.mark.assertion("MWEIGHTS-1")
def test_a_padded_chunk_reads_its_own_block_scales_and_its_added_rows_are_zero():
    """A fused projection stored as two chunks of 200 rows serves as two chunks of 256, each chunk's rows where they
    were and its added rows zero, so with the scales the checkpoint counts from each chunk's first row, one per 128 x
    128 block, the second chunk's first 128 rows take scale 3.0 and its next 72 take 5.0. Padding at the end of the
    whole tensor, or no padding, would scale the second chunk by the first's blocks; and stored values of another
    dtype, chunks two rows short, or a padding shorter than a chunk are refused by name."""
    values = (torch.arange(400 * 128) % 7 + 1).reshape(400, 128).to(torch.float8_e4m3fn)
    scales = torch.tensor([[2.0], [0.5], [3.0], [5.0]])

    padded = padded_chunks("qkv", values, torch.float8_e4m3fn, chunks=2, rows=200, padded_rows=256)
    served = bf16_from_fp8(padded, scales, 128).float()

    stored = values.float()
    assert torch.equal(padded[200:256].float(), torch.zeros(56, 128))
    assert torch.equal(padded[456:].float(), torch.zeros(56, 128))
    assert torch.equal(served[256:384], stored[200:328] * 3.0)
    assert torch.equal(served[384:456], stored[328:400] * 5.0)
    with pytest.raises(CheckpointError, match=re.escape("qkv is stored as torch.bfloat16")):
        padded_chunks("qkv", values.bfloat16(), torch.float8_e4m3fn, chunks=2, rows=200, padded_rows=256)
    with pytest.raises(CheckpointError, match=re.escape("qkv is stored as torch.float8_e4m3fn of shape [398, 128]")):
        padded_chunks("qkv", values[:398], torch.float8_e4m3fn, chunks=2, rows=200, padded_rows=256)
    with pytest.raises(CheckpointError, match="don't fit 128 rows each"):
        padded_chunks("qkv", values, torch.float8_e4m3fn, chunks=2, rows=200, padded_rows=128)
