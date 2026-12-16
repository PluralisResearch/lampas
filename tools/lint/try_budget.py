"""Catches in production code stay in allowlisted boundary modules, within the try budget.

A catch is a try statement with an `except` or `except*` handler, or a `contextlib.suppress` call. A cleanup-only
try/finally is not a catch and is not counted. Production code is every Python file under a workspace member's `src/`.
`tools/lint/try-budget.toml` lists, per package, its budget and the boundary modules allowed a catch, each with the
reason it is a boundary; a package missing from the file has a budget of zero. The check always reads the whole tree,
since a budget is a per-package count.
"""

import ast
import sys
import tomllib
from pathlib import Path, PurePosixPath

from repo_files import CANNOT_RUN, Finding, Member, arguments, report, repository_files, workspace_members

BUDGET_FILE = PurePosixPath("tools/lint/try-budget.toml")


def catches(tree: ast.Module) -> list[int]:
    """The line of every catch in a module. A catch is a try with handlers or a call of `contextlib.suppress`."""
    suppress_names = {
        alias.asname or alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module == "contextlib"
        for alias in node.names
        if alias.name == "suppress"
    }
    return sorted(
        node.lineno
        for node in ast.walk(tree)
        if (isinstance(node, ast.Try | ast.TryStar) and node.handlers)
        or (isinstance(node, ast.Call) and _is_suppress(node.func, suppress_names))
    )


def _is_suppress(func: ast.expr, suppress_names: set[str]) -> bool:
    if isinstance(func, ast.Name):
        return func.id in suppress_names
    return (
        isinstance(func, ast.Attribute)
        and func.attr == "suppress"
        and isinstance(func.value, ast.Name)
        and func.value.id == "contextlib"
    )


def check(root: Path) -> list[Finding]:
    """Every catch outside an allowlisted module, every package over budget, every stale or unknown table entry."""
    table = tomllib.loads((root / BUDGET_FILE).read_text(encoding="utf-8")).get("package", {})
    members = {member.package: member for member in workspace_members(root)}
    findings = [
        Finding(path=BUDGET_FILE, line=1, rule="unknown-package", message=f"{name} is not a workspace package")
        for name in table
        if name not in members
    ]
    files = repository_files(root, [])
    for package, member in members.items():
        entry = table.get(package, {})
        allowed = {PurePosixPath(module["path"]): module for module in entry.get("module", [])}
        findings += _stale(root, package, allowed)
        sites = _sites(root, member, files)
        for path, line in sites:
            if path not in allowed:
                message = f"a catch outside the boundary modules of {package}; list its boundary in {BUDGET_FILE}"
                findings.append(Finding(path=path, line=line, rule="catch-outside-boundary", message=message))
        budget = entry.get("budget", 0)
        if len(sites) > budget:
            message = f"{package} has {len(sites)} catches against a budget of {budget}"
            findings.append(
                Finding(path=BUDGET_FILE, line=_header_line(root, package), rule="over-budget", message=message)
            )
    return findings


def _sites(root: Path, member: Member, files: list[PurePosixPath]) -> list[tuple[PurePosixPath, int]]:
    source = member.path / "src"
    sites: list[tuple[PurePosixPath, int]] = []
    for path in files:
        if path.suffix == ".py" and source in path.parents:
            tree = ast.parse((root / path).read_text(encoding="utf-8"), filename=str(path))
            sites += [(path, line) for line in catches(tree)]
    return sites


def _stale(root: Path, package: str, allowed: dict[PurePosixPath, dict[str, str]]) -> list[Finding]:
    findings: list[Finding] = []
    for path, module in allowed.items():
        if not module.get("reason"):
            findings.append(
                Finding(
                    path=BUDGET_FILE,
                    line=_header_line(root, package),
                    rule="no-reason",
                    message=f"{path} names no boundary reason",
                )
            )
        if not (root / path).is_file():
            findings.append(
                Finding(
                    path=BUDGET_FILE,
                    line=_header_line(root, package),
                    rule="stale-entry",
                    message=f"{path} does not exist",
                )
            )
    return findings


def _header_line(root: Path, package: str) -> int:
    lines = (root / BUDGET_FILE).read_text(encoding="utf-8").splitlines()
    header = f'[package."{package}"]'
    return next((number for number, line in enumerate(lines, start=1) if line.strip() == header), 1)


def main() -> int:
    """Check the whole tree; file arguments are accepted and ignored, since the budget counts whole packages."""
    args = arguments(__doc__)
    if not (args.root / BUDGET_FILE).is_file():
        print(f"try-budget: {BUDGET_FILE} is missing", file=sys.stderr)
        return CANNOT_RUN
    return report(check(args.root), "try-budget")


if __name__ == "__main__":
    sys.exit(main())
