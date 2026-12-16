"""The test kit's golden fixture, driven through pytester in a miniature repository. It compares goldens, rewrites them
on request, and refuses the rewrite in CI."""

import pytest

LANES = """
[unit]
kind = "pytest"
summary = "the fast lane"
"""

REGISTRY = """
[[assertion]]
id = "DEMO-1"
clause = "a clause registered for the unit lane"
lanes = ["unit"]
"""

INI = """[pytest]
addopts = -p pluralis.testing.plugin -p no:randomly -p no:cacheprovider
markers =
    assertion(id): the registry id
    unit: a unit test
    model: a property
"""

TEST = """
from pathlib import Path

import pytest


@pytest.mark.unit
@pytest.mark.assertion("DEMO-1")
def test_bytes_match_the_golden(golden):
    golden(Path(__file__).parent / "goldens" / "case.bin", b"produced, field 2", render=lambda data: data.decode())
"""


@pytest.fixture
def repo(pytester):
    """A miniature repository with one golden test and a golden that holds other bytes than the test produces."""
    (pytester.path / "tools").mkdir()
    (pytester.path / "tools" / "lanes.toml").write_text(LANES, encoding="utf-8")
    (pytester.path / "contracts").mkdir()
    (pytester.path / "contracts" / "assertions.toml").write_text(REGISTRY, encoding="utf-8")
    pytester.makeini(INI)
    (pytester.path / "tests" / "goldens").mkdir(parents=True)
    (pytester.path / "tests" / "goldens" / "case.bin").write_bytes(b"produced, field 1")
    (pytester.path / "tests" / "test_golden.py").write_text(TEST, encoding="utf-8")
    return pytester


@pytest.mark.assertion("GOLDENFIX-1")
def test_a_golden_that_differs_fails_with_a_rendered_diff(repo):
    """A comparison that passes on changed bytes would let any encoding drift through the drift check."""
    result = repo.runpytest()
    assert result.ret == pytest.ExitCode.TESTS_FAILED
    result.stdout.fnmatch_lines(
        ["*the produced bytes differ from the golden*", "*-produced, field 1*", "*+produced, field 2*"]
    )


@pytest.mark.assertion("GOLDENFIX-2")
def test_the_update_flag_rewrites_the_golden_and_reports_a_skip(repo, monkeypatch):
    """An update run that reads as a pass would hide a rewritten golden; the rewrite must also land on disk."""
    monkeypatch.delenv("CI", raising=False)
    result = repo.runpytest("--update-goldens")
    result.assert_outcomes(skipped=1)
    assert (repo.path / "tests" / "goldens" / "case.bin").read_bytes() == b"produced, field 2"


@pytest.mark.assertion("GOLDENFIX-3")
def test_the_update_flag_is_refused_in_ci(repo, monkeypatch):
    """A CI run that rewrote its goldens would turn every drift into a pass."""
    monkeypatch.setenv("CI", "true")
    result = repo.runpytest("--update-goldens")
    assert result.ret == pytest.ExitCode.USAGE_ERROR
    result.stderr.fnmatch_lines(["*--update-goldens is a local command*"])
    assert (repo.path / "tests" / "goldens" / "case.bin").read_bytes() == b"produced, field 1"
