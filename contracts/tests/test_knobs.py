"""The knob registry, `contracts/knobs.toml`, makes every field of the execution profile a registered knob with its
decided range. The manifest decoder holds each range exactly, and holds a temperature of 0 and the greedy test ring's
flag to each other (MANIFEST-3). Each knob whose home is the engine's code names the setting that holds it, at the
value the registry enters, each model `FP8_WO_A` lists is one whose `wo_a` the switch can keep in fp8, each model
`FP8_ATTENTION_STATE` lists has a layer whose attention state the switch can hold in fp8, each model
`DEEP_GEMM_FP8_GEMM` lists has projections DeepGEMM's GEMM can take, and each switch's rule refuses an id no V4
configuration holds."""

import importlib
import re
import tomllib
from pathlib import Path
from types import ModuleType
from typing import Literal

import msgspec
import msgspec.inspect as mi
import pytest

from pluralis.contracts.errors import ContractError, ErrorCode
from pluralis.contracts.manifest import EpochManifest, decode_manifest, encode_manifest
from pluralis.contracts.profile import ExecutionProfile
from pluralis.testing.corpus_values import MANIFEST_FLASH, MANIFEST_GREEDY
from pluralis.testing.fields import leaf_fields
from pluralis.testing.lanes import find_root

ROOT = find_root(Path(__file__).resolve().parent)


class Knob(msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True):
    """One registry entry, as `contracts/knobs.toml` states it."""

    path: str
    unit: str | None = None
    minimum: int | None = None
    maximum: int | None = None
    values: tuple[str, ...] | None = None
    pattern: str | None = None
    # why: a code knob whose home is the model class lists the ids of the models its setting is on for, which the
    # setting holds as a set, so the list's order means nothing
    default: str | int | float | bool | frozenset[str] | None = None
    default_source: Literal["plugin", "fleet", "operator", "launcher", "measured"]
    lands: Literal["epoch", "code"]
    decision: str


KNOBS = msgspec.convert(
    tomllib.loads((ROOT / "contracts" / "knobs.toml").read_text(encoding="utf-8"))["knob"], list[Knob]
)
FIELDS = leaf_fields(ExecutionProfile, "profile")
PROFILE = [knob for knob in KNOBS if knob.lands == "epoch"]
CODE = [knob for knob in KNOBS if knob.lands == "code"]
NUMERIC = [knob for knob in PROFILE if knob.minimum is not None]
CHOICES = [knob for knob in PROFILE if knob.values is not None]
STRINGS = [knob for knob in PROFILE if knob.pattern is not None]
FLAGS = [knob for knob in PROFILE if isinstance(knob.default, bool)]
# why: a temperature of 0 and the greedy test ring's flag are each legal only beside the other, in a greedy test ring's
# profile, so a test of either value starts from that ring's manifest
GREEDY_TEST_RING = frozenset({("profile.sampling.temperature_milli", 0), ("profile.test_ring_greedy", True)})


@pytest.fixture(scope="module")
def v4_config() -> ModuleType:
    """The V4 plugin's configuration module, imported by the path the registry gives `FP8_WO_A`, as the code knobs'
    case imports each setting's module, so an engine that fails to import fails the cases that read it, not the
    collection of every case in this file."""
    module, _, _ = next(knob.path for knob in CODE if knob.path.endswith(".FP8_WO_A")).rpartition(".")
    return importlib.import_module(module)


def with_knob(path: str, value: object, base: EpochManifest = MANIFEST_FLASH) -> EpochManifest:
    """The manifest `base`, by default V4 Flash's, with one profile field set to `value`, valid or not; the encoder
    does not check."""
    _, *names = path.split(".")
    return msgspec.structs.replace(base, profile=_replace(base.profile, names, value))


def legal_base(path: str, value: object) -> EpochManifest:
    """The manifest in which `value` is legal at `path`: the greedy test ring's for its temperature of 0 and its flag,
    V4 Flash's for every other value."""
    return MANIFEST_GREEDY if (path, value) in GREEDY_TEST_RING else MANIFEST_FLASH


def _replace(struct: msgspec.Struct, names: list[str], value: object) -> msgspec.Struct:
    head, *rest = names
    inner = _replace(getattr(struct, head), rest, value) if rest else value
    return msgspec.structs.replace(struct, **{head: inner})


def read_knob(manifest: EpochManifest, path: str) -> object:
    """The value at a profile path of a decoded manifest."""
    value: object = manifest
    for name in path.split("."):
        value = getattr(value, name)
    return value


@pytest.mark.assertion("KNOBS-1")
def test_the_registry_names_exactly_the_profile_fields():
    """A profile field with no home in the registry is a knob with no decision; a stale entry documents a knob the
    profile no longer has, such as the removed prefill share cap."""
    assert sorted(knob.path for knob in PROFILE) == sorted(FIELDS)


@pytest.mark.assertion("KNOBS-1")
@pytest.mark.parametrize("knob", NUMERIC, ids=lambda knob: knob.path)
def test_a_numeric_knob_has_the_range_of_its_type(knob):
    """The registry states the decided range; a type whose bounds drifted from it accepts a value the decision
    excludes or refuses one it allows."""
    kind = FIELDS[knob.path]
    assert isinstance(kind, mi.IntType)
    assert (kind.ge, kind.le) == (knob.minimum, knob.maximum)
    assert knob.default is None


@pytest.mark.assertion("KNOBS-1")
@pytest.mark.parametrize("knob", CHOICES, ids=lambda knob: knob.path)
def test_a_choice_knob_has_the_values_of_its_enum_and_a_fleet_default_among_them(knob):
    """An enum value missing from the registry is a choice no decision covers; a fleet default outside the values
    would be written into every manifest and refused by every decoder."""
    kind = FIELDS[knob.path]
    assert isinstance(kind, mi.EnumType)
    assert tuple(member.value for member in kind.cls) == knob.values
    assert knob.default_source == "fleet"
    assert knob.default in knob.values


@pytest.mark.assertion("KNOBS-1")
@pytest.mark.parametrize("knob", STRINGS, ids=lambda knob: knob.path)
def test_a_string_knob_has_the_pattern_of_its_type(knob):
    """The registry states the decided pattern; a type whose pattern drifted from it accepts a name the decision
    excludes or refuses one it allows."""
    kind = FIELDS[knob.path]
    assert isinstance(kind, mi.StrType)
    assert kind.pattern == knob.pattern
    assert knob.default is None


@pytest.mark.assertion("KNOBS-1")
@pytest.mark.parametrize("knob", FLAGS, ids=lambda knob: knob.path)
def test_a_flag_knob_is_a_boolean_whose_fleet_default_is_false(knob):
    """A flag whose type is not a boolean takes values no decision names; a fleet default of true would set it on
    every ring, and the greedy test ring's flag would make every production ring decode greedily."""
    assert isinstance(FIELDS[knob.path], mi.BoolType)
    assert (knob.default_source, knob.default) == ("fleet", False)


@pytest.mark.assertion("KNOBS-2")
@pytest.mark.parametrize("edge", ["minimum", "maximum"])
@pytest.mark.parametrize("knob", NUMERIC, ids=lambda knob: knob.path)
def test_a_knob_at_its_bound_is_accepted(knob, edge):
    """A parser that refuses a decided bound makes a legal profile unservable; the value read back must be the one
    written, a temperature of 0 in a greedy test ring's profile."""
    value = getattr(knob, edge)
    decoded = decode_manifest(encode_manifest(with_knob(knob.path, value, legal_base(knob.path, value))))
    assert read_knob(decoded, knob.path) == value


@pytest.mark.assertion("KNOBS-2")
@pytest.mark.parametrize(("edge", "step"), [("minimum", -1), ("maximum", 1)], ids=["below", "above"])
@pytest.mark.parametrize("knob", NUMERIC, ids=lambda knob: knob.path)
def test_a_knob_one_step_past_its_bound_is_refused_naming_the_field(knob, edge, step):
    """A parser that accepts a value past the range, or refuses it without naming the field, lets a profile hold a
    value no decision allows (a negative temperature, which turns the softmax upside down) or leaves the operator
    guessing which value was wrong."""
    field = knob.path.rsplit(".", 1)[-1]
    with pytest.raises(ContractError, match=re.escape(field)) as refused:
        decode_manifest(encode_manifest(with_knob(knob.path, getattr(knob, edge) + step)))
    assert refused.value.code is ErrorCode.MANIFEST_INVALID


@pytest.mark.assertion("KNOBS-2")
@pytest.mark.parametrize("value", [False, True], ids=["false", "true"])
@pytest.mark.parametrize("knob", FLAGS, ids=lambda knob: knob.path)
def test_a_flag_is_accepted_at_both_values(knob, value):
    """A parser that refuses either value of a flag makes a legal profile unservable; the value read back must be the
    one written, the greedy test ring's flag in that ring's profile."""
    decoded = decode_manifest(encode_manifest(with_knob(knob.path, value, legal_base(knob.path, value))))
    assert read_knob(decoded, knob.path) is value


@pytest.mark.assertion("KNOBS-2")
@pytest.mark.parametrize("value", [1, 0, "true", None], ids=["one", "zero", "a-string", "null"])
@pytest.mark.parametrize("knob", FLAGS, ids=lambda knob: knob.path)
def test_a_flag_that_is_not_a_boolean_is_refused_naming_the_field(knob, value):
    """A parser that reads 1, 0, a string or null as a flag lets a manifest set a test ring's greedy decoding by
    another spelling than the one the signed bytes must hold, or leaves the operator guessing which value was wrong."""
    field = knob.path.rsplit(".", 1)[-1]
    with pytest.raises(ContractError, match=re.escape(field)) as refused:
        decode_manifest(encode_manifest(with_knob(knob.path, value)))
    assert refused.value.code is ErrorCode.MANIFEST_INVALID


@pytest.mark.assertion("MANIFEST-3")
@pytest.mark.parametrize(
    ("base", "temperature_milli", "named"),
    [
        pytest.param(MANIFEST_FLASH, 0, "temperature_milli", id="temperature-zero-without-the-flag"),
        pytest.param(MANIFEST_GREEDY, 1, "test_ring_greedy", id="the-flag-at-the-least-temperature-above-zero"),
        pytest.param(MANIFEST_GREEDY, 1000, "test_ring_greedy", id="the-flag-at-the-cards-temperature"),
    ],
)
def test_temperature_zero_and_the_greedy_test_rings_flag_are_refused_apart(base, temperature_milli, named):
    """Greedy decoding entering a ring through the profile without the greedy test ring's flag, or the flag over a
    sampled temperature, which would mark a ring greedy that samples, is refused as manifest_invalid naming the field
    at fault."""
    manifest = with_knob("profile.sampling.temperature_milli", temperature_milli, base)
    with pytest.raises(ContractError, match=rf"^manifest_invalid: profile\.\S*{named}") as refused:
        decode_manifest(encode_manifest(manifest))
    assert refused.value.code is ErrorCode.MANIFEST_INVALID


@pytest.mark.assertion("KNOBS-2")
@pytest.mark.parametrize("knob", CHOICES, ids=lambda knob: knob.path)
def test_a_choice_outside_its_values_is_refused(knob):
    """A drafting rule no decision names, such as greedy drafts sent as their own rule, is refused, never mapped."""
    with pytest.raises(ContractError, match="manifest_invalid") as refused:
        decode_manifest(encode_manifest(with_knob(knob.path, "greedy")))
    assert refused.value.code is ErrorCode.MANIFEST_INVALID


# why: the engine build's edges written out by hand from its decided pattern: 1 to 128 characters, a letter or a digit
# first, then letters, digits, dots, underscores, plus signs and hyphens; "0.1.0+" is 6 characters
@pytest.mark.assertion("KNOBS-2")
@pytest.mark.parametrize("value", ["7", "0.1.0+" + "a" * 122], ids=["shortest", "longest"])
def test_the_engine_build_is_accepted_at_its_shortest_and_longest(value):
    """A parser that refuses a legal build name makes a ring unstartable; the name read back must be the one
    written."""
    decoded = decode_manifest(encode_manifest(with_knob("profile.engine_build", value)))
    assert decoded.profile.engine_build == value


@pytest.mark.assertion("KNOBS-2")
@pytest.mark.parametrize(
    "value",
    ["", "0.1.0+" + "a" * 123, "+0.1.0", "0.1.0/1a2b3c4d"],
    ids=["empty", "one-too-long", "sign-first", "slash"],
)
def test_the_engine_build_outside_its_pattern_is_refused_naming_the_field(value):
    """A parser that accepts an empty or a malformed build name lets a manifest pin no build at all, or a name the
    decision excludes; the refusal names the field."""
    with pytest.raises(ContractError, match="engine_build") as refused:
        decode_manifest(encode_manifest(with_knob("profile.engine_build", value)))
    assert refused.value.code is ErrorCode.MANIFEST_INVALID


@pytest.mark.assertion("KNOBS-3")
@pytest.mark.parametrize("knob", CODE, ids=lambda knob: knob.path)
def test_a_code_knob_names_the_engine_setting_that_holds_its_value(knob):
    """A knob whose home is the engine's code names the sourced setting that holds it, at the value the registry
    enters. A setting changed without its entry, or an entry left behind by a setting renamed or removed, is a decision
    the registry no longer records."""
    module, _, name = knob.path.rpartition(".")
    setting = getattr(importlib.import_module(module), name)
    assert setting.value == knob.default


@pytest.mark.assertion("KNOBS-3")
def test_fp8_wo_a_lists_only_v4_models_whose_configuration_stores_wo_a_in_fp8(v4_config):
    """Each model the `FP8_WO_A` knob lists is a V4 configuration that stores `wo_a` in fp8, the form the switch keeps.
    An id with a typo, or a model whose `wo_a` is bf16, would sit in the list while every stage of that model kept
    `wo_a` in bf16, so the knob would read as on for a model it never changes."""
    stored_in_fp8 = {model_id for model_id, config in v4_config.CONFIGS.items() if config.dtype == v4_config.FP8}
    assert sorted(v4_config.FP8_WO_A.value - stored_in_fp8) == []


@pytest.mark.assertion("KNOBS-3")
def test_fp8_attention_state_lists_only_v4_models_whose_layers_fit_an_fp8_state(v4_config):
    """Each model the `FP8_ATTENTION_STATE` knob lists is a V4 configuration whose layers fit an fp8 attention state
    (`state.fits_fp8_state`): a measured attention shape, with power-of-two scales. An id with a typo, or a model
    whose layers don't fit, such as a tiny configuration, would sit in the list while every stage of that model kept
    the bf16 state, so the knob would read as on for a model it never changes."""
    # why: the state module comes from the configuration's package, as the configuration comes from the registry's
    # path, so an engine that fails to import fails the cases that read it, not the collection of this file
    state = importlib.import_module(f"{v4_config.__package__}.state")
    fitting = {model_id for model_id, config in v4_config.CONFIGS.items() if state.fits_fp8_state(config, switch=True)}
    assert sorted(v4_config.FP8_ATTENTION_STATE.value - fitting) == []


@pytest.mark.assertion("KNOBS-3")
def test_deep_gemm_fp8_gemm_lists_only_v4_models_with_fp8_projections_and_e8m0_input_scales(v4_config):
    """Each model the `DEEP_GEMM_FP8_GEMM` knob lists is a V4 configuration whose projections are fp8 and whose
    projections' inputs take power-of-two scales kept in e8m0, the operands DeepGEMM's GEMM reads. An id with a typo,
    or a model with bf16 projections or fp32 input scales, would sit in the list while every stage of that model ran
    DeepSeek's GEMM, so the knob would read as on for a model it never changes."""
    takes = {
        model_id
        for model_id, config in v4_config.CONFIGS.items()
        if config.dtype == v4_config.FP8 and config.scale_fmt is not None and config.scale_dtype == v4_config.FP8
    }
    assert sorted(v4_config.DEEP_GEMM_FP8_GEMM.value - takes) == []


@pytest.mark.assertion("KNOBS-3")
@pytest.mark.parametrize("rule", ["keeps_wo_a_in_fp8", "keeps_attention_state_in_fp8", "runs_fp8_gemms_on_deep_gemm"])
@pytest.mark.parametrize(
    "model_id",
    ["deepseek-ai/DeepSeek-V4-Flash-0732", "qwen3.8-27b"],
    ids=["a-misspelled-v4-flash-0731", "a-model-of-another-plugin"],
)
def test_each_fp8_switch_rule_refuses_an_id_no_v4_configuration_holds_naming_it(v4_config, rule, model_id):
    """The rule of each fp8 switch, `wo_a`'s, the attention state's and DeepGEMM's GEMM's, raises on an id no V4
    configuration holds, naming it. A rule that answered no instead (its two checks swapped, a lookup that defaults, or
    a bare membership test of the switch's set) would give a caller that misspelled Flash 0731's id the bf16 form or
    DeepSeek's GEMM without a word, so a profiler would time, and a memory check size, a form the ring doesn't run."""
    with pytest.raises(KeyError, match=re.escape(model_id)):
        getattr(v4_config, rule)(model_id)
