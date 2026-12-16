"""The commit stage's secret scanners. The gitleaks hook scans only with the release checks.yml's secret scan pins,
which CONTRIBUTING.md names, and both scanners read every path, the vendored folders included.

gitleaks has no Python package, so the hook runs the machine's copy. The hook's own entry runs here against a
stand-in gitleaks that reports a chosen version and records any scan it is asked for; the vendored-folder case runs
pre-commit itself over a scratch repository's staged files, so its file selection is the one a commit gets."""

import base64
import os
import secrets
import shlex
import sys
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[2]
HOOKS = yaml.safe_load((REPO / ".pre-commit-config.yaml").read_text(encoding="utf-8"))
[GITLEAKS] = [hook for repo in HOOKS["repos"] for hook in repo["hooks"] if hook["id"] == "gitleaks"]
CHECKS = yaml.safe_load((REPO / ".github" / "workflows" / "checks.yml").read_text(encoding="utf-8"))
[PINNED] = [
    step["env"]["GITLEAKS_VERSION"]
    for job in CHECKS["jobs"].values()
    for step in job["steps"]
    if "GITLEAKS_VERSION" in step.get("env", {})
]
STAND_IN = """#!/bin/sh
if [ "$1" = version ]; then echo "{version}"; exit 0; fi
echo "$@" >> "{record}"
"""
SCAN = "git --pre-commit --staged --redact --no-banner"
# why: one package of each vendored folder, the oracle's, the engine's kernels' and the engine's chat templates'
VENDORED = (
    "tools/testing/vendor/deepseek_v4",
    "node/engine/src/pluralis/engine/kernels/vendor/deepseek_v4",
    "node/engine/src/pluralis/engine/plugins/vendor/deepseek_v4",
)
# why: joined at run time, so this file's own text never holds the marker detect-private-key looks for
KEY_KIND = " ".join(("PRIVATE", "KEY"))


@pytest.mark.assertion("SECRETS-1")
@pytest.mark.parametrize(
    ("version", "scans"),
    [("8.29.0", []), (None, []), (PINNED, ["git --pre-commit --staged --redact --no-banner"])],
    ids=["another-release", "no-gitleaks", "the-pinned-release"],
)
def test_the_hook_scans_only_with_the_pinned_gitleaks(scratch, tmp_path, version, scans):
    """A machine's gitleaks of another release scans with other rules than CI, so a secret CI refuses could pass at
    commit; the hook must refuse it, and a missing one, by naming the release CI pins, and scan with that release."""
    scratch.copy_from_repo(".github/workflows/checks.yml")
    stand_ins, record = tmp_path / "stand-ins", tmp_path / "scans.txt"
    stand_ins.mkdir()
    record.touch()
    if version is not None:
        (stand_ins / "gitleaks").write_text(STAND_IN.format(version=version, record=record), encoding="utf-8")
        (stand_ins / "gitleaks").chmod(0o755)
    path = os.pathsep.join((str(stand_ins), "/usr/bin", "/bin"))
    completed = scratch.run(*shlex.split(GITLEAKS["entry"]), env={**os.environ, "PATH": path})
    refused = completed.returncode != 0 and f"gitleaks {PINNED} is required" in completed.stderr
    assert (refused, record.read_text(encoding="utf-8").splitlines()) == (not scans, scans)


@pytest.mark.assertion("SECRETS-1")
def test_contributing_names_the_gitleaks_release_the_hook_requires():
    """The hook's refusal sends a contributor to CONTRIBUTING.md; naming another release there would have them install
    one the hook refuses."""
    assert f"gitleaks {PINNED}" in (REPO / "CONTRIBUTING.md").read_text(encoding="utf-8")


def private_key_block() -> str:
    """A private-key block made at run time, so no key, real or fake, is stored in the repository."""
    body = base64.b64encode(secrets.token_bytes(48)).decode()
    return f"-----BEGIN {KEY_KIND}-----\n{body}\n-----END {KEY_KIND}-----\n"


@pytest.mark.assertion("SECRETS-2")
@pytest.mark.parametrize(
    ("hook", "returncode", "line", "scans"),
    [
        pytest.param("gitleaks", 0, "Passed", [SCAN], id="gitleaks-scans-the-staged-changes"),
        pytest.param(
            "detect-private-key",
            1,
            "Private key found: {folder}/PROVENANCE.md",
            [],
            id="detect-private-key-refuses-the-key",
        ),
        pytest.param("ruff-format", 0, "(no files to check)Skipped", [], id="ruff-format-leaves-the-files"),
        pytest.param("ruff", 0, "(no files to check)Skipped", [], id="ruff-leaves-the-files"),
        pytest.param("end-of-file-fixer", 0, "(no files to check)Skipped", [], id="end-of-file-fixer-leaves-them"),
        pytest.param("trailing-whitespace", 0, "(no files to check)Skipped", [], id="trailing-whitespace-leaves-them"),
    ],
)
@pytest.mark.parametrize("folder", VENDORED, ids=["the-oracle", "the-engine-kernels", "the-engine-chat-templates"])
def test_a_vendor_only_commit_reaches_the_secret_scanners_and_no_fixer(
    scratch, tmp_path, folder, hook, returncode, line, scans
):
    """A commit that stages only vendored files, a key in one, goes through pre-commit's own selection. Gitleaks scans
    the staged changes and detect-private-key refuses the key, while the formatters, the fixers and ruff never
    receive the files. A scanner that skips the folder lets a credential in through a vendor-only commit; a fixer
    that reaches it rewrites the upstream bytes VENDOR-1 pins."""
    scratch.copy_from_repo(".pre-commit-config.yaml", ".github/workflows/checks.yml")
    scratch.write(f"{folder}/PROVENANCE.md", f"# Provenance  \n\n{private_key_block()}\nno final newline")
    scratch.write(f"{folder}/model.py", "import os\nvalue=1\n")
    scratch.run("git", "add", folder)
    stand_ins, record = tmp_path / "stand-ins", tmp_path / "scans.txt"
    stand_ins.mkdir()
    record.touch()
    (stand_ins / "gitleaks").write_text(STAND_IN.format(version=PINNED, record=record), encoding="utf-8")
    (stand_ins / "gitleaks").chmod(0o755)
    # why: the hooks run their tools through `uv run`, which takes them from the environment running this test
    tools = Path(sys.executable).parent
    env = {
        **os.environ,
        "PATH": os.pathsep.join((str(stand_ins), str(tools), os.environ["PATH"])),
        "VIRTUAL_ENV": sys.prefix,
        "PRE_COMMIT_HOME": str(tmp_path / "pre-commit-home"),
    }
    completed = scratch.run(sys.executable, "-m", "pre_commit", "run", hook, env=env)
    found = (
        completed.returncode,
        line.format(folder=folder) in completed.stdout,
        record.read_text(encoding="utf-8").splitlines(),
    )
    assert found == (returncode, True, scans), completed.stdout
