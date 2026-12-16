"""Swallowed errors in Rust, found by the ast-grep rules in `tools/lint/catches.yml` and limited by per-crate budgets.

A match is allowed only in a boundary module (a `boundary/` or `bin/` folder, or a `boundary.rs` file) or on the line
right after a `// boundary: <name>` comment, and each crate's count of allowed matches stays within
`tools/lint/catch-budget.toml`. Every other match is a finding. The check always reads every Rust file, since a budget
is a per-crate count.
"""

import json
import subprocess
import sys
import tomllib
from collections import Counter
from pathlib import Path, PurePosixPath
from typing import Any

from repo_files import CANNOT_RUN, Finding, arguments, ast_grep, report, repository_files

RULES = PurePosixPath("tools/lint/catches.yml")
BUDGETS = PurePosixPath("tools/lint/catch-budget.toml")
BOUNDARY_FOLDERS = frozenset({"boundary", "bin"})


def crate_of(root: Path, path: PurePosixPath) -> str:
    """The package name of the nearest Cargo.toml above the file."""
    for folder in path.parents:
        manifest = root / folder / "Cargo.toml"
        if manifest.is_file():
            package = tomllib.loads(manifest.read_text(encoding="utf-8")).get("package", {})
            if "name" in package:
                return str(package["name"])
    return "(no crate)"


def is_boundary(root: Path, path: PurePosixPath, line: int) -> bool:
    """Whether a match sits in a boundary module or right after a `// boundary:` comment."""
    if BOUNDARY_FOLDERS & set(path.parent.parts) or path.name == "boundary.rs":
        return True
    lines = (root / path).read_text(encoding="utf-8").splitlines()
    return line > 1 and lines[line - 2].strip().startswith("// boundary:")


def matches(root: Path, paths: list[PurePosixPath]) -> list[dict[str, Any]] | None:
    """Every rule match in the files, or None when ast-grep failed rather than reporting."""
    if not paths:
        return []
    command = [str(ast_grep()), "scan", "--rule", str(RULES), "--json=compact", *map(str, paths)]
    completed = subprocess.run(command, cwd=root, capture_output=True, text=True, check=False)
    output = completed.stdout.strip()
    if not output.startswith("["):
        sys.stderr.write(completed.stderr)
        return None
    found: list[dict[str, Any]] = json.loads(output)
    return found


def main() -> int:
    """Check every Rust file; file arguments are accepted and ignored, since the budget counts whole crates."""
    args = arguments(__doc__)
    rust = [path for path in repository_files(args.root, []) if path.suffix == ".rs"]
    if rust and ast_grep() is None:
        print("catches: ast-grep is not on PATH and the repository has Rust files", file=sys.stderr)
        return CANNOT_RUN
    found = matches(args.root, rust)
    if found is None:
        return CANNOT_RUN
    budgets = tomllib.loads((args.root / BUDGETS).read_text(encoding="utf-8")).get("crate", {})
    findings: list[Finding] = []
    allowed: Counter[str] = Counter()
    for match in found:
        path = PurePosixPath(str(match["file"]))
        line = int(match["range"]["start"]["line"]) + 1
        if is_boundary(args.root, path, line):
            allowed[crate_of(args.root, path)] += 1
        else:
            findings.append(Finding(path=path, line=line, rule=str(match["ruleId"]), message=str(match["message"])))
    for crate, count in sorted(allowed.items()):
        if count > budgets.get(crate, 0):
            message = f"{crate} has {count} allowed swallowed-error sites against a budget of {budgets.get(crate, 0)}"
            findings.append(Finding(path=BUDGETS, line=1, rule="over-budget", message=message))
    return report(findings, "catches")


if __name__ == "__main__":
    sys.exit(main())
