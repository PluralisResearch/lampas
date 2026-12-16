"""The helpers that the hard checks share cover the files they read, the workspace layout and how they report.

Every check takes explicit files (pre-commit passes the staged ones) or, given none, reads every tracked and untracked
file git does not ignore. Paths are POSIX paths relative to the repository root. A check prints one line per finding,
`path:line: rule: message`, and exits 0 when clean, 1 with findings and 2 when it cannot run.
"""

import argparse
import shutil
import subprocess
import sys
import tomllib
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

CLEAN, FOUND, CANNOT_RUN = 0, 1, 2
# why: third-party source is kept byte for byte as upstream wrote it, so that VENDOR-1 can pin its digests.
# These folders hold the oracle the ring lane grades against, the DeepSeek kernels that the engine's CUDA path runs,
# the chat templates the coordinator's endpoint renders with and the noq-proto package the transport builds, and no
# hard check reads them. No other source is left out.
VENDORED = (
    PurePosixPath("tools/testing/vendor"),
    PurePosixPath("node/engine/src/pluralis/engine/kernels/vendor"),
    PurePosixPath("node/engine/src/pluralis/engine/plugins/vendor"),
    PurePosixPath("node/transport/vendor"),
)


@dataclass(frozen=True, slots=True, kw_only=True)
class Finding:
    """One violation, located at a line (1-based) of a repository-relative file."""

    path: PurePosixPath
    line: int
    rule: str
    message: str


@dataclass(frozen=True, slots=True, kw_only=True)
class Member:
    """One uv workspace member, described by its folder, distribution, import package and declared dependencies."""

    path: PurePosixPath
    distribution: str
    package: str
    dependencies: tuple[str, ...]


def arguments(doc: str | None, argv: Sequence[str] | None = None) -> argparse.Namespace:
    """The common command line, described by the first line of the check's docstring. It takes `--root DIR`, which
    defaults to the working directory, and the files to check."""
    parser = argparse.ArgumentParser(description=(doc or "").split("\n", 1)[0])
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="the repository root")
    parser.add_argument("files", nargs="*", help="the files to check; every repository file when none are given")
    namespace = parser.parse_args(argv)
    namespace.root = namespace.root.resolve()
    return namespace


def repository_files(root: Path, files: Sequence[str]) -> list[PurePosixPath]:
    """The given files that exist, or every tracked and untracked file git does not ignore, as relative paths; the
    vendored folders are left out either way."""
    if files:
        resolved = (Path(name) if Path(name).is_absolute() else root / name for name in files)
        found = {PurePosixPath(path.resolve().relative_to(root).as_posix()) for path in resolved if path.is_file()}
    else:
        listed = subprocess.run(
            ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
            cwd=root,
            capture_output=True,
            check=True,
        )
        names = listed.stdout.decode("utf-8").split("\0")
        found = {PurePosixPath(name) for name in names if name and (root / name).is_file()}
    return sorted(path for path in found if not any(folder in path.parents for folder in VENDORED))


def ast_grep() -> str | None:
    """The ast-grep executable, taken from beside this interpreter when the lock installs it, else from PATH."""
    pinned = Path(sys.executable).parent / "ast-grep"
    return str(pinned) if pinned.is_file() else shutil.which("ast-grep")


def read_text(root: Path, path: PurePosixPath) -> str | None:
    """The file's text, or None for a binary file (a NUL byte, or bytes that are not UTF-8)."""
    data = (root / path).read_bytes()
    if b"\0" in data[:8192]:
        return None
    try:  # boundary: undecodable bytes mark a binary file, which the text checks skip
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return None


def workspace_members(root: Path) -> list[Member]:
    """The uv workspace members named in the root `pyproject.toml`, each read from its own `pyproject.toml`."""
    workspace = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["tool"]["uv"]["workspace"]
    members: list[Member] = []
    for folder in workspace["members"]:
        project = tomllib.loads((root / folder / "pyproject.toml").read_text(encoding="utf-8"))
        members.append(
            Member(
                path=PurePosixPath(folder),
                distribution=project["project"]["name"],
                package=_package(project["tool"]),
                dependencies=tuple(requirement_name(item) for item in project["project"].get("dependencies", [])),
            )
        )
    return members


def _package(tool: dict[str, Any]) -> str:
    """A member's import package is uv_build's module name, or for maturin the package of its extension."""
    if "maturin" in tool:
        return str(tool["maturin"]["module-name"]).rsplit(".", 1)[0]
    return str(tool["uv"]["build-backend"]["module-name"])


def requirement_name(requirement: str) -> str:
    """The distribution name of a PEP 508 requirement, normalised to lowercase with hyphens."""
    name = requirement
    for separator in "<>=!~[;( ":
        name = name.split(separator, 1)[0]
    return name.strip().lower().replace("_", "-").replace(".", "-")


def report(findings: Iterable[Finding], check: str) -> int:
    """Print every finding and a one-line summary; return the exit code."""
    ordered = sorted(findings, key=lambda finding: (str(finding.path), finding.line, finding.rule))
    for finding in ordered:
        print(f"{finding.path}:{finding.line}: {finding.rule}: {finding.message}")
    if ordered:
        print(f"{check}: {len(ordered)} findings", file=sys.stderr)
        return FOUND
    return CLEAN
