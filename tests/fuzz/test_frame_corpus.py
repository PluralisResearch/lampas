"""The fuzz lane's frame corpus. Every saved input decodes or is refused by name, and so does every mutation of one.

`tests/fuzz/corpus/frame/` is the seed corpus of the frame decoder, ready for phase 2's `cargo fuzz` target. It
holds one file per frame case of the golden corpus (valid, malformed, hostile and bound cases, written from their
builders), plus any input a fuzzer saves there later, which this lane then replays as an ordinary test. Rewriting
the seeds is `uv run --no-sync pytest --run-fuzz --update-goldens -n 0`."""

import contextlib
from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import strategies as st

from pluralis.contracts.errors import ContractError
from pluralis.contracts.frame import decode_frame
from pluralis.testing.corpus import cases, render
from pluralis.testing.corpus_values import Kind
from pluralis.testing.lanes import find_root

ROOT = find_root(Path(__file__).resolve().parent)
CORPUS = ROOT / "tests" / "fuzz" / "corpus" / "frame"
SEED_CASES = [case for case in cases() if case.kind is Kind.FRAME]
SAVED = sorted(CORPUS.glob("*.bin"))
SEEDS = [case.data for case in SEED_CASES]


def decode_or_refuse(data: bytes) -> None:
    """Decode `data`, letting only a named refusal through; any other exception fails the calling test."""
    with contextlib.suppress(ContractError):
        decode_frame(data)


@st.composite
def mutated_seeds(draw: st.DrawFn) -> bytes:
    """A seed with some bytes replaced and a short insertion at one point, covering flips, truncations and growth."""
    data = bytearray(draw(st.sampled_from(SEEDS)))
    for position, value in draw(st.lists(st.tuples(st.integers(0, 2**15), st.integers(0, 255)), max_size=8)):
        if data:
            data[position % len(data)] = value
    point = draw(st.integers(0, len(data)))
    tail = bytes(data[point:]) if draw(st.booleans()) else b""
    return bytes(data[:point]) + draw(st.binary(max_size=16)) + tail


@pytest.mark.assertion("FUZZ-3")
@pytest.mark.parametrize("case", SEED_CASES, ids=lambda case: case.case_id)
def test_each_seed_file_is_what_its_builder_produces(case, golden):
    """A seed edited by hand stops exercising what its name says, and a fuzzer started from it explores elsewhere."""
    golden(CORPUS / f"{case.case_id}.bin", case.data, render=lambda data: render(Kind.FRAME, data))


@pytest.mark.assertion("FUZZ-1")
@pytest.mark.parametrize("path", SAVED, ids=lambda path: path.stem)
def test_a_saved_input_decodes_or_is_refused_by_name(path):
    """A crash, an unnamed exception or a hang on a saved input, which is what a hostile peer would send a stage
    first."""
    decode_or_refuse(path.read_bytes())


@pytest.mark.assertion("FUZZ-2")
@given(data=mutated_seeds())
def test_a_mutated_seed_decodes_or_is_refused_by_name(data):
    """Byte flips, a truncation and an insertion over every seed. A decoder path the saved inputs miss, which escapes
    with another exception, fails on the shrunk input."""
    decode_or_refuse(data)
