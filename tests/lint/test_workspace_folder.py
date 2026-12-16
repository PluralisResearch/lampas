"""The Cargo workspace's folder is named once in the lane runner (`tools/runner/gate.py`, WORKSPACE), and every cargo
call the runner makes takes its manifest, or for cargo machete its folders, from there. The files below can't import
that name, so each names the folder itself: the workflows, the commit hook, pyright's configuration, the hook box's
side, the ring box's setup, the netns lane's probe path and the bridge's build. Each is read as its tool reads it, and
every path it should hold is built from the folder whose Cargo.toml holds the workspace, so a move that misses one
fails here instead of in a cold cache, a nightly, a hook box or a ring's boxes."""

import importlib.util
import itertools
import json
import re
import shlex
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest
import yaml

from pluralis.cli import ring_setup
from pluralis.testing import netns

REPO = Path(__file__).resolve().parents[2]
WORKFLOWS = REPO / ".github" / "workflows"
# why: a cargo command word: at a line's start or after whitespace, `;`, `&`, `|`, `(` or `!`, so one after an
# environment assignment, `time`, `if !` or `&&` is found too
CARGO = re.compile(r"(?:^|(?<=[\s;&|(!]))cargo\s")
# why: the shell's operators that end a command, as shlex's punctuation mode splits them
OPERATORS = frozenset({";", "&", "&&", "|", "||", ")", "(", ";;"})
# why: the runner is a folder of scripts, not a package, so a child process puts it on the path to read the name
RUNNER_WORKSPACE = "import sys; sys.path.insert(0, 'tools/runner'); import gate; print(gate.WORKSPACE)"
# why: the two cargo commands that run from the root and name no workspace: `cargo install` builds a tool from its
# crates.io source, and `cargo fuzz` names the fuzz crate's own folder, a workspace of its own with its own lock
NOT_THE_WORKSPACE = frozenset({"install", "fuzz"})


@pytest.fixture(scope="module")
def workspace() -> str:
    """The folder, as a repository path, of the one tracked Cargo.toml that is a virtual manifest, a `[workspace]`
    table with no `[package]`; the fuzz crate's manifest holds both, a workspace of one package with its own lock."""
    listed = subprocess.run(
        ["git", "ls-files", "--", ":(glob)**/Cargo.toml"], cwd=REPO, capture_output=True, text=True, check=True
    )
    manifests = {
        Path(name): tomllib.loads((REPO / name).read_text(encoding="utf-8")) for name in listed.stdout.split()
    }
    [root] = [
        path.parent.as_posix() for path, table in manifests.items() if "workspace" in table and "package" not in table
    ]
    return root


def _steps() -> list[tuple[str, str, dict]]:
    """Every step of every workflow, with its file's name and its job's id."""
    found = []
    for path in sorted(WORKFLOWS.glob("*.yml")):
        for job_id, job in yaml.safe_load(path.read_text(encoding="utf-8"))["jobs"].items():
            found += [(path.name, job_id, step) for step in job.get("steps", [])]
    return found


def _cargo_lines() -> list[tuple[str, list[str]]]:
    """Every cargo command a workflow step, the commit hook or the ring box's setup runs, each with where it is and its
    words as the shell splits them, but those NOT_THE_WORKSPACE names."""
    texts = [(f"{name} {job_id}", step.get("run", "")) for name, job_id, step in _steps()]
    hooks = yaml.safe_load((REPO / ".pre-commit-config.yaml").read_text(encoding="utf-8"))["repos"]
    texts += [
        (f".pre-commit-config.yaml {hook['id']}", hook.get("entry", "")) for repo in hooks for hook in repo["hooks"]
    ]
    texts.append(("ring_setup.SETUP_SCRIPT", ring_setup.SETUP_SCRIPT))
    found = []
    for where, text in texts:
        for line in text.splitlines():
            if line.lstrip().startswith("#"):
                continue
            for start in CARGO.finditer(line):
                lexer = shlex.shlex(line[start.start() :], posix=True, punctuation_chars=True)
                lexer.whitespace_split = True
                words = list(itertools.takewhile(lambda word: word not in OPERATORS, lexer))
                subcommand = next((word for word in words[1:] if not word.startswith("+")), "")
                if subcommand not in NOT_THE_WORKSPACE:
                    found.append((where, words))
    return found


@pytest.mark.assertion("RUNNER-28")
def test_the_runners_folder_is_the_one_whose_manifest_holds_the_workspace(workspace):
    """Every cargo step the runner plans passes `--manifest-path` built from WORKSPACE, and machete folders under it; a
    name that misses the folder whose manifest holds the workspace fails each of them, and leaves the paths the tests
    below hold the other files to without the runner beside them."""
    done = subprocess.run(
        [sys.executable, "-c", RUNNER_WORKSPACE], cwd=REPO, capture_output=True, text=True, check=True
    )
    assert done.stdout.strip() == workspace


@pytest.mark.assertion("RUNNER-28")
def test_every_cargo_command_run_from_the_root_names_the_workspaces_manifest(workspace):
    """A cargo command run from the root without `--manifest-path` finds no manifest and fails, but only where it runs
    against a real cargo: the nightly's miri steps on main, the ring box's build on a ring's boxes. On pull requests
    WORKFLOWS-4's stand-in cargo fails only a path that doesn't exist, so a missing flag passes it. Each command found
    names the workspace's manifest, and the list holds every place one runs, so a new one is held here too."""
    manifest = f"{workspace}/Cargo.toml"
    found = [
        (where, words[words.index("--manifest-path") + 1] if "--manifest-path" in words else "")
        for where, words in _cargo_lines()
    ]
    wanted = [
        (".pre-commit-config.yaml cargo-fmt", manifest),
        ("nightly.yml miri", manifest),
        ("nightly.yml miri", manifest),
        ("ring_setup.SETUP_SCRIPT", manifest),
        ("rust.yml msrv", manifest),
    ]
    assert sorted(found) == wanted


@pytest.mark.assertion("RUNNER-28")
def test_each_file_that_cant_import_the_folder_names_the_workspaces_folder(workspace, monkeypatch):
    """Each of these names the workspace's folder, and a miss fails nowhere else: a Rust cache left at the root stays
    green and caches no build; pyright walks the build folder; GitHub's diffs show the vet store's imports; the hook
    box on a full disk removes whole worktree folders instead of their builds; a ring box's probe ring starts a binary
    that isn't there; the netns lane's tests look for the probe where the build didn't put it; the netns job's static
    probe check and upload read an empty path; and uv stops rebuilding the bridge when the lock changes."""
    monkeypatch.delenv("CARGO_TARGET_DIR", raising=False)
    monkeypatch.delenv("CARGO_BUILD_TARGET", raising=False)
    caches = [
        step.get("with", {}).get("workspaces")
        for _, _, step in _steps()
        if step.get("uses", "").startswith("Swatinem/rust-cache@")
    ]
    [probe] = [step["run"] for _, job_id, step in _steps() if job_id == "netns" and step.get("id") == "probe"]
    [upload] = [
        step["with"]["path"].splitlines()
        for _, job_id, step in _steps()
        if job_id == "netns" and step.get("with", {}).get("name", "").startswith("probe-")
    ]
    pyright = json.loads((REPO / "pyrightconfig.json").read_text(encoding="utf-8"))
    attributes = (REPO / ".gitattributes").read_text(encoding="utf-8").splitlines()
    spec = importlib.util.spec_from_file_location("hook_box", REPO / "tools" / "runner" / "hook_box.py")
    assert spec
    assert spec.loader
    hook_box = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(hook_box)
    bridge = tomllib.loads((REPO / "node" / "transport" / "pyproject.toml").read_text(encoding="utf-8"))
    [lock_key] = [key["file"] for key in bridge["tool"]["uv"]["cache-keys"] if key["file"].endswith("Cargo.lock")]
    target = f"{workspace}/target"
    found = {
        "rust caches": set(caches),
        "the static probe": f'binary="{target}/$CARGO_BUILD_TARGET/release/probe"' in probe.splitlines(),
        "its upload": [Path(path).parent.parent.parent.as_posix() for path in upload],
        "pyright's exclude": target in pyright["exclude"],
        "the vet store's imports": f"{workspace}/supply-chain/imports.lock linguist-generated=true" in attributes,
        "the hook box's build": hook_box.DEBUG_BUILD,
        "the ring box's probe": ring_setup.PROBE_BINARY,
        "the netns lane's probe": netns.probe_binary(REPO),
        "the bridge's lock key": (REPO / "node" / "transport" / lock_key).resolve(),
    }
    wanted = {
        "rust caches": {workspace},
        "the static probe": True,
        "its upload": [target, target, target],
        "pyright's exclude": True,
        "the vet store's imports": True,
        "the hook box's build": Path(workspace, "target", "debug"),
        "the ring box's probe": f"work/{target}/release/ring-probe",
        "the netns lane's probe": REPO / target / "release" / "probe",
        "the bridge's lock key": REPO / workspace / "Cargo.lock",
    }
    assert found == wanted
