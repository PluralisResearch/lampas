"""The try budget over a scratch workspace with one package, one allowlisted boundary module and a budget of one."""

import pytest

BOUNDARY = "pkg/src/pluralis/demo/boundary.py"
CORE = "pkg/src/pluralis/demo/core.py"
BUDGET = """[package."pluralis.demo"]
budget = 1

[[package."pluralis.demo".module]]
path = "pkg/src/pluralis/demo/boundary.py"
reason = "the planted boundary: a file read whose missing file is an enumerated condition"
"""
ONE_HANDLER = "def read():\n    try:\n        return 1\n    except KeyError:\n        return 0\n"


@pytest.fixture
def workspace(scratch):
    """A workspace with the package `pluralis.demo`, its budget table and a clean boundary module."""
    scratch.write("pyproject.toml", '[tool.uv.workspace]\nmembers = ["pkg"]\n')
    scratch.write(
        "pkg/pyproject.toml",
        '[project]\nname = "pluralis-demo"\ndependencies = []\n\n'
        '[tool.uv.build-backend]\nmodule-name = "pluralis.demo"\n',
    )
    scratch.write("tools/lint/try-budget.toml", BUDGET)
    scratch.write(BOUNDARY, "VALUE = 1\n")
    return scratch


@pytest.mark.assertion("TRY-1")
@pytest.mark.parametrize(
    ("path", "source", "expected"),
    [
        pytest.param(CORE, ONE_HANDLER, [f"{CORE}:2: catch-outside-boundary"], id="handler-outside-the-boundary"),
        pytest.param(BOUNDARY, ONE_HANDLER, [], id="handler-in-the-boundary"),
        pytest.param(
            CORE, "def run(f):\n    try:\n        f()\n    finally:\n        f()\n", [], id="cleanup-only-try"
        ),
        pytest.param(
            CORE,
            "import contextlib\n\nwith contextlib.suppress(KeyError):\n    VALUE = 1\n",
            [f"{CORE}:3: catch-outside-boundary"],
            id="contextlib-suppress",
        ),
        pytest.param(
            CORE,
            "from contextlib import suppress as quiet\n\nwith quiet(KeyError):\n    VALUE = 1\n",
            [f"{CORE}:3: catch-outside-boundary"],
            id="suppress-under-another-name",
        ),
        pytest.param(
            CORE,
            "try:\n    VALUE = 1\nexcept* ValueError:\n    VALUE = 0\n",
            [f"{CORE}:1: catch-outside-boundary"],
            id="except-star",
        ),
        pytest.param("pkg/tests/test_core.py", ONE_HANDLER, [], id="test-code-is-not-production"),
    ],
)
def test_a_catch_is_allowed_only_in_a_boundary_module(workspace, path, source, expected):
    """Each row plants one module; a catch in production code outside the allowlisted module fails at its line, since
    agents sprinkle try/except where nothing needs it, while the boundary, cleanup and test code pass."""
    workspace.write(path, source)
    result = workspace.check("try_budget")
    found = [line.rsplit(": ", 1)[0] for line in result.stdout.splitlines()]
    assert (result.returncode, found) == (1 if expected else 0, expected)


@pytest.mark.assertion("TRY-2")
def test_a_package_over_its_budget_fails(workspace):
    """Two handlers in the allowlisted module against a budget of one. The budget is what stops a boundary module from
    accreting handlers one review at a time."""
    workspace.write(BOUNDARY, ONE_HANDLER + "\n\n" + ONE_HANDLER.replace("read", "read_again"))
    result = workspace.check("try_budget")
    assert result.returncode == 1
    assert result.stdout.splitlines() == [
        "tools/lint/try-budget.toml:1: over-budget: pluralis.demo has 2 catches against a budget of 1"
    ]
