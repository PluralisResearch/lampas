"""Every import-linter contract fails on a planted violating import, and the unmodified tree keeps them all.

Each case copies the four packages' sources into one scratch tree, plants one import, and runs lint-imports with the
real `.importlinter`. The scratch sources come first on PYTHONPATH, so import-linter reads them and not the installed
tree.
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
LINT_IMPORTS = Path(sys.executable).parent / "lint-imports"
PORTIONS = {
    "cli": "cli/src/pluralis/cli",
    "contracts": "contracts/src/pluralis/contracts",
    "engine": "node/engine/src/pluralis/engine",
    "telemetry": "node/telemetry/src/pluralis/telemetry",
    "testing": "tools/testing/src/pluralis/testing",
}
CONTRACTS = 8


def plant_tree(tmp_path: Path) -> Path:
    """Copy the sources and the import law into tmp_path; return the folder that goes on PYTHONPATH."""
    source = tmp_path / "src"
    for name, portion in PORTIONS.items():
        shutil.copytree(REPO / portion, source / "pluralis" / name)
    shutil.copy2(REPO / ".importlinter", tmp_path / ".importlinter")
    return source


def lint_imports(tmp_path: Path, source: Path) -> subprocess.CompletedProcess[str]:
    """Run lint-imports over the planted tree, with no cache, so every run reads the files as they are now."""
    env = {**os.environ, "PYTHONPATH": str(source)}
    command = [str(LINT_IMPORTS), "--config", str(tmp_path / ".importlinter"), "--no-cache"]
    return subprocess.run(command, cwd=tmp_path, capture_output=True, text=True, check=False, env=env)


def append(path: Path, line: str) -> None:
    """Add one line to the end of a module."""
    path.write_text(path.read_text(encoding="utf-8") + f"\n{line}\n", encoding="utf-8")


@pytest.mark.assertion("IMPORTS-1")
def test_the_unmodified_tree_keeps_every_contract(tmp_path):
    """This is the positive control. A contract that fails on the clean tree would be red by construction, and switched
    off."""
    result = lint_imports(tmp_path, plant_tree(tmp_path))
    assert result.returncode == 0, result.stdout
    assert f"Contracts: {CONTRACTS} kept, 0 broken." in result.stdout


@pytest.mark.assertion("IMPORTS-2")
@pytest.mark.parametrize(
    ("module", "planted", "contract"),
    [
        pytest.param(
            "engine/kernels/__init__.py",
            "import pluralis.engine.ports",
            "the engine's object model: root above roles above model above ports above base",
            id="the-base-reaches-up-to-the-ports",
        ),
        pytest.param(
            "engine/stage/stage.py",
            "import pluralis.engine.backends.cpu",
            "no role imports a model plugin or an execution backend; the composition root passes the adapters in",
            id="a-role-imports-a-backend",
        ),
        pytest.param(
            "engine/frames/codec.py",
            "import pluralis.engine.plugins.deepseek_v4.plugin",
            "no role imports a model plugin or an execution backend; the composition root passes the adapters in",
            id="a-role-imports-a-model-plugin",
        ),
        pytest.param(
            "engine/coordinator/__init__.py",
            "import pluralis.engine.stage",
            "the coordinator reaches the ring only through ExecutorPort",
            id="coordinator-bypasses-the-executor-port",
        ),
        pytest.param(
            "engine/stage/__init__.py",
            "import pluralis.engine.coordinator",
            "the engine role never depends on the tail-only coordinator",
            id="stage-depends-on-the-coordinator",
        ),
        pytest.param(
            "engine/sampling/__init__.py",
            "import pluralis.testing",
            "production code never imports the test kit",
            id="engine-imports-the-test-kit",
        ),
        # why: a CLI module that imports none of ours, so the planted import reaches no layer above the sampler
        pytest.param(
            "engine/sampling/__init__.py",
            "import pluralis.cli.probe_verdict",
            "production code never imports the test kit",
            id="engine-imports-the-cli",
        ),
        # why: the planted import sits in the engine's top layer, where the CLI package's imports break no layer
        pytest.param(
            "engine/__main__.py",
            "import pluralis.cli",
            "production code never imports the test kit",
            id="the-engine-entry-imports-the-cli-package",
        ),
        pytest.param(
            "cli/names.py",
            "import pluralis.engine.ports",
            "the CLI imports neither the test kit, the engine nor the transport",
            id="the-cli-imports-the-engine",
        ),
        pytest.param(
            "testing/clock.py",
            "import pluralis.engine.composition_root",
            "nothing imports the composition root",
            id="test-kit-imports-the-composition-root",
        ),
        pytest.param(
            "contracts/__init__.py",
            "import pluralis.telemetry",
            "the engine and the daemon never import each other, and both stand on telemetry and the contracts",
            id="contracts-import-telemetry",
        ),
    ],
)
def test_a_planted_import_breaks_exactly_its_contract(tmp_path, module, planted, contract):
    """Each row plants one import a contract forbids; the contract must report broken and every other one kept, or
    the gate would pass the defect it exists to stop."""
    source = plant_tree(tmp_path)
    append(source / "pluralis" / module, planted)
    result = lint_imports(tmp_path, source)
    assert result.returncode == 1, result.stdout
    assert f"{contract} BROKEN" in " ".join(result.stdout.split())
    assert f"Contracts: {CONTRACTS - 1} kept, 1 broken." in result.stdout


@pytest.mark.assertion("IMPORTS-2")
def test_the_engine_importing_the_daemon_breaks_the_runtime_contract(tmp_path):
    """The daemon package does not exist yet. Planted as `tools/new package nodelet` will register it, an engine
    import of it must break the runtime contract the day the daemon lands, not the day someone notices."""
    source = plant_tree(tmp_path)
    (source / "pluralis" / "nodelet").mkdir()
    (source / "pluralis" / "nodelet" / "__init__.py").write_text('"""The daemon, planted."""\n', encoding="utf-8")
    config = tmp_path / ".importlinter"
    text = config.read_text(encoding="utf-8")
    config.write_text(
        text.replace("root_packages =\n", "root_packages =\n    pluralis.nodelet\n", 1), encoding="utf-8"
    )
    append(source / "pluralis" / "engine" / "engine.py", "import pluralis.nodelet")
    result = lint_imports(tmp_path, source)
    assert result.returncode == 1, result.stdout
    runtime = "the engine and the daemon never import each other, and both stand on telemetry and the contracts"
    assert f"{runtime} BROKEN" in " ".join(result.stdout.split())
    assert f"Contracts: {CONTRACTS - 1} kept, 1 broken." in result.stdout
