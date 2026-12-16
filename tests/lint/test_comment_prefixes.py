"""The comment rule runs over planted Python and Rust files. Each row is one source and the findings expected in it."""

import pytest


def findings(scratch, name: str, source: str) -> list[str]:
    """Plant `source` as `name`, run the comment check on it, and return its findings as `line: rule`."""
    scratch.write(name, source)
    result = scratch.check("comment_prefixes", name)
    lines = [line.split(": ", 2) for line in result.stdout.splitlines()]
    found = [f"{location.rsplit(':', 1)[1]}: {rule}" for location, rule, _ in lines]
    assert result.returncode == (1 if found else 0), result.stdout + result.stderr
    return found


@pytest.mark.assertion("COMMENT-1")
@pytest.mark.parametrize(
    ("source", "expected"),
    [
        pytest.param("x = 1  # set x\n", ["1: unprefixed-comment"], id="trailing-narration"),
        pytest.param("# narration\nx = 1\n", ["1: unprefixed-comment"], id="full-line-narration"),
        pytest.param(
            "# why: the queue is bounded\n#   so a slow stage pushes back\nx = 1\n", [], id="block-continues"
        ),
        pytest.param("x = 1  # units: bytes\n", [], id="units-prefix"),
        pytest.param("x = 1  # boundary: the socket read\n", [], id="boundary-prefix"),
        pytest.param("#!/usr/bin/env python3\nx = 1\n", [], id="shebang"),
        pytest.param("# SPDX-License-Identifier: Apache-2.0\nx = 1\n", [], id="licence-line"),
        pytest.param('"""A docstring # with a hash."""\nx = "# in a string"\n', [], id="docstring-and-string"),
        pytest.param(
            "x = 1  # invariant: x stays positive\ny = 2  # trailing note\n",
            ["2: unprefixed-comment"],
            id="a-trailing-comment-is-never-a-continuation",
        ),
    ],
)
def test_a_python_comment_needs_an_allowed_prefix(scratch, source, expected):
    """A comment that narrates the code fails at its line; a reason, a unit, an invariant, a boundary, a pragma, a
    shebang, a block's later lines, docstrings and strings pass."""
    assert findings(scratch, "module.py", source) == expected


@pytest.mark.assertion("COMMENT-1")
@pytest.mark.parametrize(
    ("source", "expected"),
    [
        pytest.param("// a note\nfn f() {}\n", ["1: unprefixed-comment"], id="line-comment"),
        pytest.param("fn f() {} /* block note */\n", ["1: unprefixed-comment"], id="block-comment"),
        pytest.param("/// Item docs.\nfn f() {}\n", [], id="outer-doc-comment"),
        pytest.param("//! Crate docs.\n", [], id="inner-doc-comment"),
        pytest.param("fn f() {\n    // SAFETY: the slice outlives the view\n}\n", [], id="safety-comment"),
        pytest.param("fn f() { let s = \"// text\"; let c = '/'; }\n", [], id="string-and-char-literals"),
    ],
)
def test_a_rust_comment_needs_an_allowed_prefix(scratch, source, expected):
    """The same rule in Rust, read from ast-grep's syntax tree, so doc comments and literals are never mistaken for
    comments."""
    assert findings(scratch, "lib.rs", source) == expected


@pytest.mark.assertion("COMMENT-2")
@pytest.mark.parametrize(
    ("source", "expected"),
    [
        pytest.param("# why: the 2030-01-02 run showed it\n", ["1: history-in-comment"], id="iso-date"),
        pytest.param("# why: measured on Oct 3\n", ["1: history-in-comment"], id="month-and-day"),
        pytest.param("# why: see run-7\n", ["1: history-in-comment"], id="run-id"),
        pytest.param("# why: from runs/latest\n", ["1: history-in-comment"], id="run-folder"),
        pytest.param("# why: stamped 20300102T1015Z\n", ["1: history-in-comment"], id="timestamp"),
        pytest.param("# units: 3/4 of the window, 10-20 ms per round\n", [], id="units-are-not-dates"),
    ],
)
def test_a_comment_naming_a_date_or_a_run_fails(scratch, source, expected):
    """Even a prefixed comment fails when it names a date or a run, since history belongs in version control and
    goes stale in the source."""
    assert findings(scratch, "module.py", source) == expected


@pytest.mark.assertion("COMMENT-3")
@pytest.mark.parametrize(
    ("source", "expected"),
    [
        pytest.param("import os  # noqa: F401\n", ["1: suppression-without-reason"], id="bare-noqa"),
        pytest.param("import os  # noqa: F401  # why: re-exported\n", [], id="noqa-with-reason"),
        pytest.param(
            "x: int = 'a'  # type: ignore[assignment]\n", ["1: suppression-without-reason"], id="bare-type-ignore"
        ),
        pytest.param(
            "x: int = 'a'  # type: ignore[assignment]  # why: a wrong stub\n", [], id="type-ignore-with-reason"
        ),
        pytest.param(
            "x = f()  # pyright: ignore[reportX]\n", ["1: suppression-without-reason"], id="bare-pyright-ignore"
        ),
        pytest.param(
            "x = f()  # pyright: ignore[reportX]  # why: an untyped library\n", [], id="pyright-ignore-with-reason"
        ),
        pytest.param(
            "def f():  # noqa: PLR0915\n    pass\n", ["1: suppression-without-reason"], id="bare-function-limit"
        ),
        pytest.param("# ruff: noqa: E501\nx = 1\n", ["1: suppression-without-reason"], id="bare-file-level-noqa"),
    ],
)
def test_a_suppression_needs_its_reason(scratch, source, expected):
    """Every suppression carries why: in the same comment; one without it is a gate silenced with no record of whether
    the rule was wrong for the case or the fix cost too much."""
    assert findings(scratch, "module.py", source) == expected
