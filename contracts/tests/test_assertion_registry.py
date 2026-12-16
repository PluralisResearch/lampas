"""The assertion registry is a contract. Its file conforms to its schema, and the schema refuses malformed entries."""

import json
import tomllib
from pathlib import Path

import jsonschema
import pytest

from pluralis.testing.lanes import find_root, load_lanes

ROOT = find_root(Path(__file__).resolve().parent)
SCHEMA = json.loads((ROOT / "contracts" / "assertions.schema.json").read_text(encoding="utf-8"))
VALIDATOR = jsonschema.Draft202012Validator(SCHEMA)
WELL_FORMED = {
    "id": "EXAMPLE-1",
    "clause": "a well-formed entry passes the schema",
    "source": "contracts/assertions.schema.json",
    "tier": 2,
    "lanes": ["unit"],
    "platforms": ["any"],
    "faults": [],
    "evidence": "schema validation",
    "owner": "contracts",
}


def entry_with(**changes):
    """The well-formed entry with fields replaced, or removed where the change is None."""
    return {key: value for key, value in (WELL_FORMED | changes).items() if value is not None}


@pytest.mark.assertion("ASSERTIONS-1")
def test_the_registry_conforms_to_its_schema_and_names_only_known_lanes():
    """A malformed entry, or a lane missing from tools/lanes.toml, fails here instead of tripping the collection hook
    in some unrelated run."""
    registry = tomllib.loads((ROOT / "contracts" / "assertions.toml").read_text(encoding="utf-8"))
    named_lanes = {lane for entry in registry["assertion"] for lane in entry["lanes"]}
    VALIDATOR.validate(registry)
    assert named_lanes <= set(load_lanes(ROOT))


@pytest.mark.assertion("ASSERTIONS-2")
def test_the_schema_accepts_the_well_formed_entry():
    """This is the control. The refusals below are about their one changed field, not a schema that refuses
    everything."""
    VALIDATOR.validate({"assertion": [WELL_FORMED]})


@pytest.mark.assertion("ASSERTIONS-2")
@pytest.mark.parametrize(
    ("entry", "reason"),
    [
        pytest.param(entry_with(clause=None), "'clause' is a required property", id="missing-clause"),
        pytest.param(entry_with(id="sampler-1"), "does not match", id="lowercase-id"),
        pytest.param(entry_with(lanes=[]), "should be non-empty", id="no-lanes"),
        pytest.param(entry_with(colour="red"), "Additional properties are not allowed", id="unknown-key"),
        pytest.param(entry_with(tier=3), "is greater than the maximum", id="tier-above-two"),
        pytest.param(entry_with(platforms=["any", "linux"]), "should not be valid under", id="any-beside-a-system"),
    ],
)
def test_the_schema_refuses_a_malformed_entry(entry, reason):
    """Each row changes one field; a schema too loose to refuse it would let the registry drift from its contract."""
    with pytest.raises(jsonschema.ValidationError, match=reason):
        VALIDATOR.validate({"assertion": [entry]})
