"""The golden corpus holds the committed bytes every decoder must agree on, along with the drift check that keeps
them current.

The cases come from `pluralis.testing.corpus`; the Rust crates replay the same files, listed in
`contracts/goldens/corpus.json`, under `tools/check rust`. Rewriting the goldens is one command,
`uv run --no-sync pytest --run-contracts --update-goldens -n 0`, followed by a review of the diff and a fresh
`tools/check contracts`.
"""

from pathlib import Path

import pytest

from pluralis.contracts.errors import ContractError, ErrorCode
from pluralis.contracts.schemas import CONTRACTS, PROTOCOLS, schema_text
from pluralis.testing.corpus import cases, corpus_json, decode_case, encode_case, render
from pluralis.testing.corpus_values import CORPUS_FILE, GOLDENS
from pluralis.testing.lanes import find_root

ROOT = find_root(Path(__file__).resolve().parent)
CASES = cases()
VALID_CASES = [case for case in CASES if case.value is not None]
MALFORMED_CASES = [case for case in CASES if case.value is None]


def _text(data: bytes) -> str:
    return data.decode("utf-8")


@pytest.mark.assertion("GOLDEN-1")
@pytest.mark.parametrize("case", VALID_CASES, ids=lambda case: case.case_id)
def test_a_valid_golden_decodes_to_its_value_and_reencodes_to_its_bytes(case):
    """A decoder that drops, renames or reorders a field returns another value, and an encoder whose output moved
    produces other bytes; either way the frames, manifests and records already written stop meaning what they said."""
    data = (ROOT / GOLDENS / case.file).read_bytes()
    decoded = decode_case(case.kind, data)
    assert decoded == case.value
    assert encode_case(case.kind, decoded) == data


@pytest.mark.assertion("GOLDEN-2")
@pytest.mark.parametrize("case", MALFORMED_CASES, ids=lambda case: case.case_id)
def test_a_malformed_golden_is_refused_with_its_code(case):
    """A decoder that accepts a malformed case, fills in a default or names the refusal differently from the Rust
    crates lets a lying or broken peer through, or makes the two languages disagree on what was wrong."""
    data = (ROOT / GOLDENS / case.file).read_bytes()
    with pytest.raises(ContractError, match=case.expect) as refused:
        decode_case(case.kind, data)
    assert refused.value.code == case.expect


@pytest.mark.assertion("GOLDEN-3")
@pytest.mark.parametrize("case", CASES, ids=lambda case: case.case_id)
def test_each_golden_file_is_what_its_builder_produces(case, golden):
    """This test is the drift check. A contract change that alters any encoding fails here until the goldens are
    rewritten and reviewed, and the Rust crates then read the new bytes."""
    golden(ROOT / GOLDENS / case.file, case.data, render=lambda data: render(case.kind, data))


@pytest.mark.assertion("GOLDEN-3")
def test_the_corpus_manifest_lists_every_case(golden):
    """The Rust replay reads this file; a case missing from it is a case the Rust crates never check."""
    golden(ROOT / CORPUS_FILE, corpus_json(CASES).encode(), render=_text)


@pytest.mark.assertion("GOLDEN-3")
@pytest.mark.parametrize("name", sorted({*CONTRACTS, *PROTOCOLS}))
def test_each_schema_file_is_generated_from_the_types(name, golden):
    """A type changed without its regenerated schema leaves a range, a field or a pattern that the published schema
    no longer describes, a canonical contract's or a protocol's that a client reads."""
    golden(ROOT / "contracts" / "schemas" / f"{name}.schema.json", schema_text(name).encode(), render=_text)


@pytest.mark.assertion("GOLDEN-3")
def test_every_refusal_code_has_a_golden_and_no_golden_is_stray():
    """A code no golden exercises is a refusal the two languages were never compared on; a file no case names is a
    golden no test reads."""
    expected = {case.expect for case in MALFORMED_CASES}
    on_disk = {path.relative_to(ROOT / GOLDENS).as_posix() for path in (ROOT / GOLDENS).rglob("*.bin")}
    assert expected == {code.value for code in ErrorCode}
    assert on_disk == {str(case.file) for case in CASES}
