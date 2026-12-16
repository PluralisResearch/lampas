"""The glossary defines the wire field names. Every field a contract puts on the wire is a defined term, and every
term names a field."""

import re
import tomllib
from pathlib import Path

import pytest

from pluralis.contracts.schemas import CONTRACTS, EXTENSIONS
from pluralis.testing.fields import wire_names
from pluralis.testing.lanes import find_root

ROOT = find_root(Path(__file__).resolve().parent)
TERMS = tomllib.loads((ROOT / "contracts" / "glossary.toml").read_text(encoding="utf-8"))["term"]
FIELD_NAME = re.compile(r"^[a-z][a-z0-9_]*\Z")
TERM_KEYS = {"name", "definition", "unit"}


@pytest.mark.assertion("GLOSSARY-1")
def test_the_glossary_defines_exactly_the_wire_field_names():
    """A field coined with no definition, in a contract or in this repository's extension of a protocol, or a term
    left behind when its field was renamed or removed, fails here."""
    names = [term["name"] for term in TERMS]
    assert len(names) == len(set(names))
    assert set(names) == wire_names(iter((*CONTRACTS.values(), *EXTENSIONS)))


@pytest.mark.assertion("GLOSSARY-1")
@pytest.mark.parametrize("term", TERMS, ids=lambda term: term["name"])
def test_each_term_is_a_lowercase_ascii_name_with_a_definition(term):
    """A name outside lowercase ASCII would sort one way under RFC 8785's UTF-16 order and another under msgspec's
    code-point order, giving one value two canonical encodings; a term without a definition defines nothing."""
    assert FIELD_NAME.match(term["name"])
    assert term["definition"].strip()
    assert set(term) <= TERM_KEYS
