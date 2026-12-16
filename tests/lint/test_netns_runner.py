"""The netns lane's runner side: the static probe's build key (`tools/runner/probe_build.py`), which names the artifact
main's nightly keeps and placement looks up, read in a scratch repository as the netns job reads it; the folder a run
keeps its reports in, read from the lane's plan in a child process that puts `tools/runner` on the path, since it is a
folder of scripts, not a package; and the network suite the lane runs, built by cargo from a scratch crate. Every
expected value is written by hand."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from pluralis.testing import netns

REPO = Path(__file__).resolve().parents[2]
TOOL = REPO / "tools" / "runner" / "probe_build.py"
# why: one file of each kind the probe's build reads, then two it doesn't
TREE = (
    "node/transport/crates/transport/src/bin/probe.rs",
    "node/transport/crates/transport/Cargo.toml",
    "node/transport/Cargo.toml",
    "node/transport/Cargo.lock",
    "rust-toolchain.toml",
    ".cargo/config.toml",
    "tools/runner/probe_build.py",
    ".github/workflows/rust.yml",
    "README.md",
    "node/engine/src/pluralis/engine/config.py",
)
# why: the netns lane's plan for a run whose results go to the folder given, each step's name and environment
PLAN = """
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path("tools/runner").resolve()))
import steps
from pluralis.testing.lanes import load_lanes
root = Path.cwd()
context = steps.Context(root=root, out_dir=Path(sys.argv[1]), seed=1, coverage=False)
print(json.dumps({step.name: dict(step.env) for step in steps.plan(load_lanes(root)["netns"], context)}))
"""
# why: a crate named as the transport whose network test holds one case named for the build it came from: `checkout`
# as the checkout builds it, `other` with the feature a second build turns on
SCRATCH = {
    "node/transport/Cargo.toml": (
        '[package]\nname = "pluralis-transport"\nversion = "0.0.0"\nedition = "2021"\n\n[features]\nother = []\n\n'
        '[[test]]\nname = "network"\npath = "network.rs"\n'
    ),
    "node/transport/src/lib.rs": "",
    "node/transport/network.rs": (
        '#[cfg(not(feature = "other"))]\n#[test]\nfn checkout() {}\n\n'
        '#[cfg(feature = "other")]\n#[test]\nfn other() {}\n'
    ),
}


def _commit(root: Path, text: str, paths: tuple[str, ...]) -> str:
    """Write `text` to each of `paths` under `root`, commit, and return the build key of the new HEAD."""
    env = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.invalid"}
    env |= {"GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@example.invalid"}
    for name in paths:
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text, encoding="utf-8")
    for command in (["add", "-A"], ["commit", "-q", "-m", text]):
        subprocess.run(["git", *command], cwd=root, env=env, capture_output=True, check=True)
    done = subprocess.run([sys.executable, str(TOOL), "key"], cwd=root, capture_output=True, text=True, check=True)
    return done.stdout.strip()


@pytest.mark.assertion("NETCLASS-13")
@pytest.mark.parametrize(
    ("changed", "moves"),
    [
        ("node/transport/crates/transport/src/bin/probe.rs", True),
        ("node/transport/crates/transport/Cargo.toml", True),
        ("node/transport/Cargo.toml", True),
        ("node/transport/Cargo.lock", True),
        ("rust-toolchain.toml", True),
        (".cargo/config.toml", True),
        ("tools/runner/probe_build.py", True),
        (".github/workflows/rust.yml", True),
        ("README.md", False),
        ("node/engine/src/pluralis/engine/config.py", False),
    ],
    ids=[
        "a-transport-source",
        "the-transport-crates-manifest",
        "the-workspace-manifest",
        "the-lock",
        "the-toolchain-pin",
        "cargos-configuration",
        "the-build-command",
        "the-workflow-that-sets-the-target",
        "a-readme",
        "an-engine-module",
    ],
)
def test_the_probe_key_follows_every_file_its_build_reads_and_no_other(tmp_path, changed, moves):
    """The key changes with a file the probe's build reads, and stays when another file changes, since it follows
    content, not the commit. A key that missed a build input would let placement run a probe built from another lock
    or toolchain under its checkout's name; one that followed any file would leave a checkout without a build."""
    subprocess.run(["git", "init", "-q", "-b", "main"], cwd=tmp_path, capture_output=True, check=True)
    before = _commit(tmp_path, "first", TREE)

    after = _commit(tmp_path, "second", (changed,))

    assert (after != before) is moves


@pytest.mark.assertion("NETCLASS-14")
def test_a_netns_run_keeps_its_reports_under_its_own_out_folder(tmp_path):
    """The suite's step names `<out>/netns` under the variable the namespace kit reads, so a run given --out-dir keeps
    its decoded reports beside its JUnit file and result; the lane table's `out/netns` alone would put every run's
    reports in one folder, where the next run of the same tests overwrites them."""
    command = [sys.executable, "-c", PLAN, str(tmp_path)]
    done = subprocess.run(command, cwd=REPO, capture_output=True, text=True, check=True)

    planned = json.loads(done.stdout)

    assert planned == {"build": {}, "suite": {}, "pytest": {netns.RECORDS_ENV: str(tmp_path / "netns")}}


@pytest.mark.assertion("NETCLASS-16")
def test_the_netns_suite_is_the_executable_cargo_builds_for_the_checkout(tmp_path, monkeypatch):
    """The suite the netns lane runs is the one cargo builds for the checkout, though a later build with another
    feature left a newer `network-<hash>` beside it; the newest such file ran the other build's tests under the
    checkout's name."""
    for name, text in SCRATCH.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(text, encoding="utf-8")
    for variable in ("CARGO_TARGET_DIR", "CARGO_BUILD_TARGET"):
        monkeypatch.delenv(variable, raising=False)
    build = ["cargo", "test", "--manifest-path", "node/transport/Cargo.toml", "--test", "network", "--no-run"]
    subprocess.run(build, cwd=tmp_path, capture_output=True, check=True)
    subprocess.run([*build, "--features", "other"], cwd=tmp_path, capture_output=True, check=True)

    suite = netns.suite_binary(tmp_path)

    listed = subprocess.run([suite, "--list"], capture_output=True, text=True, check=True)
    assert listed.stdout.startswith("checkout: test\n"), listed.stdout
