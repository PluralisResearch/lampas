"""The em-dash rule over planted files; the characters are built at run time so this file holds none."""

import pytest

EM_DASH, EN_DASH = "\N{EM DASH}", "\N{EN DASH}"


@pytest.mark.assertion("EMDASH-1")
@pytest.mark.parametrize(
    ("name", "text", "expected"),
    [
        pytest.param("notes.md", f"one\ntwo {EM_DASH} three\n", ["notes.md:2: em-dash"], id="markdown"),
        pytest.param("module.py", f'"""A docstring {EM_DASH} here."""\n', ["module.py:1: em-dash"], id="python"),
        pytest.param("notes.md", f"pages 10{EN_DASH}12\n", [], id="en-dash-is-allowed"),
    ],
)
def test_an_em_dash_fails_in_any_text_file(scratch, name, text, expected):
    """The writing rules ban the em-dash in prose, comments and docstrings alike; it fails at its line, and the
    en-dash of a range passes."""
    scratch.write(name, text)
    result = scratch.check("em_dash", name)
    found = [line.rsplit(": ", 1)[0] for line in result.stdout.splitlines()]
    assert (result.returncode, found) == (1 if expected else 0, expected)


@pytest.mark.assertion("EMDASH-1")
def test_a_binary_file_is_skipped(scratch):
    """Bytes that happen to encode an em-dash inside a binary file are not prose."""
    (scratch.root / "blob.bin").write_bytes(b"\0\1" + EM_DASH.encode("utf-8"))
    assert scratch.check("em_dash", "blob.bin").returncode == 0
