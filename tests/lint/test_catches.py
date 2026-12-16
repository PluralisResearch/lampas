"""The Rust swallowed-error rules over a scratch crate, with boundaries and the crate's budget."""

import pytest

SWALLOWS = """pub fn arm(x: Result<u8, ()>) -> u8 {
    match x {
        Ok(v) => v,
        Err(_) => 0,
    }
}

pub fn discard(x: Result<u8, ()>) {
    x.ok();
}

pub fn fabricate(x: Result<u8, ()>) -> u8 {
    x.unwrap_or_default()
}
"""
COMMENTED = """pub fn arm(x: Result<u8, ()>) -> u8 {
    match x {
        Ok(v) => v,
        // boundary: decode
        Err(_) => 0,
    }
}
"""


@pytest.fixture
def crate(scratch):
    """A crate named demo, the real rules, and a budget table."""
    scratch.write("Cargo.toml", '[package]\nname = "demo"\nversion = "0.1.0"\nedition = "2024"\n')
    scratch.copy_from_repo("tools/lint/catches.yml")
    scratch.write("tools/lint/catch-budget.toml", "[crate]\ndemo = 3\n")
    return scratch


def findings(repo) -> list[str]:
    """Run the check over the crate and return its findings as `path:line: rule`."""
    result = repo.check("catches")
    found = [line.rsplit(": ", 1)[0] for line in result.stdout.splitlines()]
    assert result.returncode == (1 if found else 0), result.stdout + result.stderr
    return found


@pytest.mark.assertion("CATCH-1")
@pytest.mark.parametrize(
    ("path", "source", "expected"),
    [
        pytest.param(
            "src/lib.rs",
            SWALLOWS,
            ["src/lib.rs:4: err-wildcard-arm", "src/lib.rs:9: ok-discarded", "src/lib.rs:13: unwrap-or-default"],
            id="outside-a-boundary",
        ),
        pytest.param("src/boundary/decode.rs", SWALLOWS, [], id="boundary-folder"),
        pytest.param("src/lib.rs", COMMENTED, [], id="boundary-comment"),
    ],
)
def test_a_swallowed_error_fails_only_outside_a_boundary(crate, path, source, expected):
    """An `Err(_) =>` arm, a `.ok();` statement and `unwrap_or_default()` each swallow an error and fail at their lines
    outside a boundary; under a boundary folder, or on the line after a `// boundary:` comment, the form is a designed
    handler, counted only against the crate's budget of three."""
    crate.write(path, source)
    assert findings(crate) == expected


@pytest.mark.assertion("CATCH-1")
def test_a_crate_over_its_budget_fails(crate):
    """Three allowed sites and one more exceed the budget, which stops a boundary from accreting swallowed errors."""
    crate.write("src/boundary/decode.rs", SWALLOWS)
    crate.write("src/lib.rs", COMMENTED)
    assert findings(crate) == ["tools/lint/catch-budget.toml:1: over-budget"]
