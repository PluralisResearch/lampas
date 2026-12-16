"""Declarations between our own packages. A package imports another `pluralis` package only if it declares it.

deptry checks third-party dependencies but reasons in top-level module names, and every package of ours shares the
top-level name `pluralis` (PEP 420 namespace packages), so deptry cannot tell `pluralis.engine` from
`pluralis.contracts`. This check covers that gap for the production code under each member's `src/`. It flags an
import of a `pluralis.<name>` package that the member does not declare, a declared `pluralis-<name>` dependency the
member never imports, and an import of a `pluralis` package no member provides. The check always reads the whole
workspace.
"""

import ast
import sys
from pathlib import Path, PurePosixPath

from repo_files import Finding, Member, arguments, report, repository_files, workspace_members

ROOT_PACKAGE = "pluralis"


def imported_packages(tree: ast.Module, providers: dict[str, Member]) -> dict[str, int]:
    """Each workspace package that a module imports, or an unknown `pluralis.<name>`, with its first importing line."""
    found: dict[str, int] = {}
    for node in ast.walk(tree):
        modules: list[str] = []
        line = 0
        if isinstance(node, ast.Import):
            modules, line = [alias.name for alias in node.names], node.lineno
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            prefix = node.module
            modules = [f"{prefix}.{alias.name}" for alias in node.names] if prefix == ROOT_PACKAGE else [prefix]
            line = node.lineno
        for module in modules:
            parts = module.split(".")
            if parts[0] == ROOT_PACKAGE and len(parts) > 1:
                package = next(
                    (name for name in providers if module == name or module.startswith(f"{name}.")),
                    ".".join(parts[:2]),
                )
                found.setdefault(package, line)
    return found


def check(root: Path) -> list[Finding]:
    """Every undeclared, unused or unknown dependency between workspace packages."""
    members = workspace_members(root)
    providers = {member.package: member for member in members}
    files = repository_files(root, [])
    findings: list[Finding] = []
    for member in members:
        used: set[str] = set()
        for path in (path for path in files if path.suffix == ".py" and member.path / "src" in path.parents):
            tree = ast.parse((root / path).read_text(encoding="utf-8"), filename=str(path))
            for package, line in imported_packages(tree, providers).items():
                provider = providers.get(package)
                if provider is None:
                    findings.append(
                        Finding(
                            path=path,
                            line=line,
                            rule="unknown-package",
                            message=f"no workspace member provides {package}",
                        )
                    )
                elif provider is not member and provider.distribution not in member.dependencies:
                    message = f"{member.distribution} imports {package} without declaring {provider.distribution}"
                    findings.append(Finding(path=path, line=line, rule="undeclared", message=message))
                used.add(provider.distribution if provider else package)
        manifest = member.path / "pyproject.toml"
        for dependency in member.dependencies:
            if dependency.startswith(f"{ROOT_PACKAGE}-") and dependency not in used:
                message = f"{member.distribution} declares {dependency} and never imports it"
                findings.append(
                    Finding(path=manifest, line=_line_of(root, manifest, dependency), rule="unused", message=message)
                )
    return findings


def _line_of(root: Path, manifest: PurePosixPath, dependency: str) -> int:
    lines = (root / manifest).read_text(encoding="utf-8").splitlines()
    return next((number for number, line in enumerate(lines, start=1) if f'"{dependency}' in line), 1)


def main() -> int:
    """Check the whole workspace; file arguments are accepted and ignored."""
    args = arguments(__doc__)
    return report(check(args.root), "package-deps")


if __name__ == "__main__":
    sys.exit(main())
