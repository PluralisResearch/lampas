"""The generators run in a copy of the tree, and what they create must pass the gates from its first file."""

import json
import os
import sys

import pytest

LINT_IMPORTS = os.path.join(os.path.dirname(sys.executable), "lint-imports")


@pytest.mark.assertion("SCAFFOLD-1")
def test_a_generated_package_is_registered_and_covered_by_the_import_law(repo_copy):
    """The new member is in the workspace and on the production side of the import law from its first file. A planted
    import of the test kit inside it breaks that contract, which it could not if the generator had missed the
    registration. Its manifest passes deptry and its module passes ruff."""
    created = repo_copy.run(
        sys.executable, "tools/scaffold/new.py", "package", "demo", "--summary", "A demonstration package", "--no-lock"
    )
    assert created.returncode == 0, created.stderr
    module = repo_copy.root / "node/demo/src/pluralis/demo/__init__.py"
    assert (repo_copy.root / "node/demo/src/pluralis/demo/py.typed").is_file()
    assert (repo_copy.root / "node/demo/tests").is_dir()
    assert '"node/demo"' in (repo_copy.root / "pyproject.toml").read_text(encoding="utf-8")
    sources = os.pathsep.join(
        str(repo_copy.root / member / "src")
        for member in ("cli", "contracts", "node/engine", "node/telemetry", "tools/testing", "node/demo")
    )
    env = {**os.environ, "PYTHONPATH": sources}
    kept = repo_copy.run(LINT_IMPORTS, "--no-cache", env=env)
    assert "Contracts: 8 kept, 0 broken." in kept.stdout, kept.stdout
    module.write_text(module.read_text(encoding="utf-8") + "\nimport pluralis.testing\n", encoding="utf-8")
    broken = repo_copy.run(LINT_IMPORTS, "--no-cache", env=env)
    assert "production code never imports the test kit BROKEN" in broken.stdout, broken.stdout
    module.write_text('"""A demonstration package."""\n', encoding="utf-8")
    assert repo_copy.run(sys.executable, "-m", "ruff", "check", "node/demo").returncode == 0
    deptry = repo_copy.run(sys.executable, "-m", "deptry", "node/demo", "--config", "node/demo/pyproject.toml")
    assert deptry.returncode == 0, deptry.stdout + deptry.stderr


@pytest.mark.assertion("SCAFFOLD-1")
def test_a_strict_package_joins_the_strict_zone(repo_copy):
    """With --strict, the package is in pyright's blocking zone from its first file."""
    created = repo_copy.run(
        sys.executable,
        "tools/scaffold/new.py",
        "package",
        "demo",
        "--summary",
        "A strict package",
        "--strict",
        "--no-lock",
    )
    assert created.returncode == 0, created.stderr
    config = json.loads((repo_copy.root / "pyrightconfig.json").read_text(encoding="utf-8"))
    assert "node/demo/src" in config["strict"]


@pytest.mark.assertion("SCAFFOLD-2")
def test_a_generated_lane_has_its_flag_and_reports_its_phase(repo_copy):
    """The new lane is defined once and seen everywhere. The runner reports it unsupported with the phase, and pytest
    accepts its flag (exit 5, nothing to collect yet) instead of refusing an unknown option (exit 4)."""
    created = repo_copy.run(
        sys.executable,
        "tools/scaffold/new.py",
        "lane",
        "soak",
        "--summary",
        "long runs on one box",
        "--phase",
        "phase 9 adds this lane",
    )
    assert created.returncode == 0, created.stderr
    assert (repo_copy.root / "tests/soak/README.md").is_file()
    runner = repo_copy.run(sys.executable, "tools/runner/check.py", "soak", "--out-dir", "out")
    record = json.loads((repo_copy.root / "out/soak.json").read_text(encoding="utf-8"))
    assert (runner.returncode, record["status"], record["reason"]) == (4, "unsupported", "phase 9 adds this lane")
    collected = repo_copy.run(sys.executable, "-m", "pytest", "--run-soak", "--collect-only", "-n", "0", "-q")
    assert collected.returncode == 5, collected.stdout + collected.stderr
