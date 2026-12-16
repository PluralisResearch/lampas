"""The gate proofs share a scratch repository to plant files in, and a copy of the real tree."""

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
PYTHON = sys.executable


class Scratch:
    """A git repository under the test's tmp_path, where the test writes files and runs the real repository's tools."""

    def __init__(self, root: Path) -> None:
        self.root = root

    def write(self, relative: str, text: str) -> str:
        """Write a file, creating its folders, and return its relative path."""
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return relative

    def copy_from_repo(self, *relatives: str) -> None:
        """Copy files from the real repository to the same relative paths."""
        for relative in relatives:
            target = self.root / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(REPO / relative, target)

    def run(self, *command: str, env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
        """Run a command in this repository and capture its output."""
        return subprocess.run(list(command), cwd=self.root, capture_output=True, text=True, check=False, env=env)

    def check(self, name: str, *args: str) -> subprocess.CompletedProcess[str]:
        """Run the real repository's hard check `name` against this repository."""
        return self.run(PYTHON, str(REPO / "tools" / "lint" / f"{name}.py"), "--root", str(self.root), *args)


@pytest.fixture
def scratch(tmp_path: Path) -> Scratch:
    """An empty git repository with no commit; untracked files are what the checks list."""
    root = tmp_path / "scratch"
    root.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    return Scratch(root)


@pytest.fixture
def repo_copy(tmp_path: Path) -> Scratch:
    """A copy of every file git tracks or would track, symlinks kept, with the real environment linked in."""
    root = tmp_path / "copy"
    listed = subprocess.run(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
        cwd=REPO,
        capture_output=True,
        check=True,
    )
    for name in filter(None, listed.stdout.decode("utf-8").split("\0")):
        source, target = REPO / name, root / name
        if not source.is_symlink() and not source.is_file():
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        if source.is_symlink():
            target.symlink_to(source.readlink())
        else:
            shutil.copy2(source, target)
    (root / ".venv").symlink_to(REPO / ".venv")
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    return Scratch(root)
