"""Declarations between workspace packages, over a scratch workspace of two members, alpha and beta."""

import pytest

BETA_MODULE = "beta/src/pluralis/beta/core.py"


@pytest.fixture
def workspace(scratch):
    """The workspace has two members, pluralis-alpha (pluralis.alpha) and pluralis-beta (pluralis.beta), with no code
    yet."""
    scratch.write("pyproject.toml", '[tool.uv.workspace]\nmembers = ["alpha", "beta"]\n')
    for name in ("alpha", "beta"):
        scratch.write(f"{name}/src/pluralis/{name}/__init__.py", '"""A member."""\n')
    return scratch


def declare(repo, *dependencies: str) -> None:
    """Write beta's manifest with the given dependencies."""
    listed = ", ".join(f'"{name}"' for name in dependencies)
    for name, deps in (("alpha", ""), ("beta", listed)):
        repo.write(
            f"{name}/pyproject.toml",
            f'[project]\nname = "pluralis-{name}"\ndependencies = [{deps}]\n\n'
            f'[tool.uv.build-backend]\nmodule-name = "pluralis.{name}"\n',
        )


def findings(repo) -> list[str]:
    """Run the check over the workspace and return its findings as `path:line: rule`."""
    result = repo.check("package_deps")
    found = [line.rsplit(": ", 1)[0] for line in result.stdout.splitlines()]
    assert result.returncode == (1 if found else 0), result.stdout + result.stderr
    return found


@pytest.mark.assertion("DEPS-1")
@pytest.mark.parametrize(
    ("declared", "source", "expected"),
    [
        pytest.param((), "import pluralis.alpha\n", [f"{BETA_MODULE}:1: undeclared"], id="import-without-declaring"),
        pytest.param(("pluralis-alpha>=0.1",), "from pluralis.alpha import x\n", [], id="declared-and-imported"),
        pytest.param(
            ("pluralis-alpha",), "VALUE = 1\n", ["beta/pyproject.toml:3: unused"], id="declared-never-imported"
        ),
        pytest.param(
            (), "from pluralis import gamma\n", [f"{BETA_MODULE}:1: unknown-package"], id="no-member-provides-it"
        ),
        pytest.param((), "from pluralis.beta import core\n", [], id="own-package"),
    ],
)
def test_imports_between_workspace_packages_match_their_declarations(workspace, declared, source, expected):
    """deptry sees every one of our packages as the top-level `pluralis`, so this check is what catches a member
    importing a sibling it never declared, which breaks the day the member is installed alone."""
    declare(workspace, *declared)
    workspace.write(BETA_MODULE, source)
    assert findings(workspace) == expected
