"""The DeepSeek V4 configuration rules that no conformance test can see (CONFIG-4), and V4 Flash against its file
(CONFIG-5).

For CONFIG-4, DeepSeek's GEMM kernels read an activation's scales and a weight's with one dtype, and a weight's
scales are e8m0. With fp8 or fp4 weights and fp32 activation scales, the GPU reads the weight's scales as fp32, in
the plugin and in the GPU oracle alike, so MODEL-1 to MODEL-3 compare two equal wrong answers. Each configuration
below breaks only that rule. The tiny quantised configuration's widths meet the 128 blocks, and its scale format is
None, as fp32 scales allow. For CONFIG-5, the oracle is DeepSeek's own `ModelArgs`, built from each real model's
vendored `inference/config.json` as `generate.py` builds it, over DeepSeek's vendored model.py."""

import json
from dataclasses import asdict, replace
from typing import Any

import pytest

from pluralis.engine.plugins.deepseek_v4.config import (
    BF16,
    CONFIGS,
    FP32,
    INFERENCE_FILE,
    REVISIONS,
    TINY_QUANTISED,
    ConfigError,
    check_config,
)
from pluralis.testing.reference.deepseek_v4 import load_reference, model_args

# why: the fields the plugin sets apart from the file: the served context, one sequence and the reference's argmax
# sampling, which `model_args` fixes for the oracle
SET_APART = frozenset({"max_seq_len", "max_batch_size", "temperature"})


@pytest.mark.unit
@pytest.mark.assertion("CONFIG-4")
@pytest.mark.parametrize(
    "config",
    [
        pytest.param(replace(TINY_QUANTISED, scale_dtype=FP32, scale_fmt=None), id="fp8-projections-and-fp4-experts"),
        pytest.param(
            replace(TINY_QUANTISED, expert_dtype=None, scale_dtype=FP32, scale_fmt=None), id="fp8-projections-only"
        ),
        pytest.param(replace(TINY_QUANTISED, dtype=BF16, scale_dtype=FP32, scale_fmt=None), id="fp4-experts-only"),
    ],
)
def test_quantised_weights_with_fp32_activation_scales_are_refused_by_name(config):
    """A configuration with fp8 projections, fp4 experts or both, and fp32 activation scales, is refused by the rule's
    name before a layer is built. Without the rule, the GPU reads e8m0 weight scales as fp32 and no MODEL test sees
    it, and a rule that counts a configuration as quantised only when both kinds are lets the one-kind rows through."""
    with pytest.raises(ConfigError, match="quantised weights take e8m0 activation scales"):
        check_config(config)


def fields_of(model_args_value: Any) -> dict[str, object]:
    """A ModelArgs' fields by name, lists as tuples, without the fields the plugin sets apart; the dataclass is the
    vendored module's, which the type checker cannot see."""
    fields = asdict(model_args_value)
    return {
        name: tuple(value) if isinstance(value, list) else value
        for name, value in fields.items()
        if name not in SET_APART
    }


@pytest.mark.model
@pytest.mark.assertion("CONFIG-5")
@pytest.mark.parametrize("model_id", sorted(REVISIONS))
def test_a_real_v4_configuration_is_the_one_deepseeks_code_reads_from_its_file(model_id):
    """Each real model's configuration equals, field for field, the ModelArgs that DeepSeek's code builds from its
    revision's vendored `inference/config.json`, with ModelArgs' own defaults for the fields the file leaves out. A
    field read wrong (a compress ratio dropped, a rank, a rope factor or a tap layer under another name, a default
    guessed) builds layers that cannot hold the checkpoint's tensors or compute other rows."""
    reference = load_reference("cpu")
    from_file = reference.ModelArgs(**json.loads((REVISIONS[model_id] / INFERENCE_FILE).read_text()))
    assert fields_of(reference.ModelArgs(**model_args(CONFIGS[model_id]))) == fields_of(from_file)
