"""`tools/check fix` runs the tools' own safe fixers, then the static checks, and prints what is left.

The fixers run in this order: `ruff format`, `ruff check --fix` (safe fixes only; `--unsafe-fixes` is never passed),
`cargo fmt --all`, and `cargo clippy --fix --allow-dirty --allow-staged --workspace --all-targets`, which applies only
machine-applicable suggestions. Then the static checks of the lint and rust lanes run in machine-readable form, and
every finding left prints as one line, `rule path:line message`. Exit 0 when nothing is left, 1 when findings remain,
3 when a tool could not run. The list is the gate-fixer agent's input; what it may not fix goes back to its caller,
line by line.
"""

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import steps
from gate import MANIFEST, WORKSPACE

_HARD_CHECK_LINE = re.compile(r"^(?P<path>[^:\n]+):(?P<line>\d+): (?P<rule>[\w-]+): (?P<message>.*)$")
_BROKEN_CONTRACT = re.compile(r"^(?P<name>.+) BROKEN$")
_REFORMAT = re.compile(r"^Would reformat: (?P<path>.+)$")


@dataclass(frozen=True, slots=True, kw_only=True, order=True)
class Left:
    """One finding no fixer removed."""

    path: str
    line: int
    rule: str
    message: str

    def render(self) -> str:
        """The one-line form that the gate-fixer reads, in the order `rule path:line message`."""
        return f"{self.rule} {self.path}:{self.line} {self.message}"


class ToolMissingError(LookupError):
    """A fixer or a check needs an executable that is not on PATH."""

    def __init__(self, tool: str) -> None:
        super().__init__(f"{tool} is not on PATH")


def run_fix(root: Path) -> int:
    """Run every fixer, then every static check, print what is left, and return the exit code."""
    python = sys.executable
    fixers = [
        [python, "-m", "ruff", "format", "."],
        [python, "-m", "ruff", "check", "--fix", "--exit-zero", "--quiet", "."],
    ]
    cargo = [
        ["cargo", "fmt", *MANIFEST, "--all"],
        [
            "cargo",
            "clippy",
            *MANIFEST,
            "--fix",
            "--allow-dirty",
            "--allow-staged",
            "--workspace",
            "--all-targets",
            "--locked",
        ],
    ]
    try:  # boundary: a missing executable is an infrastructure error the caller must see, never a clean pass
        for command in fixers + (cargo if (root / WORKSPACE / "Cargo.toml").is_file() else []):
            _run(command, root)
        left = sorted(_left(root))
    except ToolMissingError as error:
        print(f"infrastructure-error -:0 {error}")
        return 3
    for finding in left:
        print(finding.render())
    print(f"tools/check fix: {len(left)} findings left", file=sys.stderr)
    return 1 if left else 0


def _run(command: list[str], root: Path, env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    if shutil.which(command[0]) is None:
        raise ToolMissingError(command[0])
    return subprocess.run(
        command, cwd=root, capture_output=True, text=True, check=False, env={**os.environ, **(env or {})}
    )


def _left(root: Path) -> list[Left]:
    left = _ruff_format(root) + _ruff(root) + _hard_checks(root) + _imports(root) + _deptry(root) + _pyright(root)
    if (root / WORKSPACE / "Cargo.toml").is_file():
        left += _rustfmt(root) + _clippy(root)
    return left


def _relative(root: Path, path: str) -> str:
    absolute = Path(path) if Path(path).is_absolute() else root / path
    return absolute.resolve().relative_to(root).as_posix() if absolute.resolve().is_relative_to(root) else path


def _ruff_format(root: Path) -> list[Left]:
    output = _run([sys.executable, "-m", "ruff", "format", "--check", "."], root).stdout
    return [
        Left(path=match["path"], line=1, rule="format", message="ruff format would rewrite this file")
        for match in map(_REFORMAT.match, output.splitlines())
        if match
    ]


def _ruff(root: Path) -> list[Left]:
    output = _run([sys.executable, "-m", "ruff", "check", "--output-format=json", "--exit-zero", "."], root).stdout
    return [
        Left(
            path=_relative(root, item["filename"]),
            line=item["location"]["row"],
            rule=item["code"] or "syntax-error",
            message=item["message"],
        )
        for item in json.loads(output or "[]")
    ]


def _hard_checks(root: Path) -> list[Left]:
    left: list[Left] = []
    for check in steps.HARD_CHECKS:
        output = _run([sys.executable, f"tools/lint/{check}.py"], root).stdout
        left += [
            Left(path=match["path"], line=int(match["line"]), rule=match["rule"], message=match["message"])
            for match in map(_HARD_CHECK_LINE.match, output.splitlines())
            if match
        ]
    return left


def _imports(root: Path) -> list[Left]:
    lint_imports = str(Path(sys.executable).parent / "lint-imports")
    completed = _run([lint_imports, "--no-cache"], root, env=steps.import_path(root))
    config = (root / ".importlinter").read_text(encoding="utf-8").splitlines()
    left: list[Left] = []
    for match in map(_BROKEN_CONTRACT.match, completed.stdout.splitlines()):
        if match:
            name = match["name"].strip()
            line = next((n for n, text in enumerate(config, start=1) if text.strip() == f"name = {name}"), 1)
            left.append(Left(path=".importlinter", line=line, rule="import-contract", message=f"{name} is broken"))
    return left


def _deptry(root: Path) -> list[Left]:
    left: list[Left] = []
    with tempfile.TemporaryDirectory() as scratch:
        for member in steps.workspace_members(root):
            report = Path(scratch) / "deptry.json"
            _run([sys.executable, "-m", "deptry", ".", "-o", str(report)], root / member)
            items: list[dict[str, Any]] = json.loads(report.read_text(encoding="utf-8")) if report.is_file() else []
            left += [
                Left(
                    path=_relative(root, f"{member}/{item['location']['file']}"),
                    line=item["location"]["line"] or 1,
                    rule=item["error"]["code"],
                    message=item["error"]["message"],
                )
                for item in items
            ]
    return left


def _pyright(root: Path) -> list[Left]:
    output = _run([sys.executable, "-m", "pyright", "--outputjson"], root).stdout
    diagnostics: list[dict[str, Any]] = json.loads(output).get("generalDiagnostics", []) if output.strip() else []
    return [
        Left(
            path=_relative(root, item["file"]),
            line=item["range"]["start"]["line"] + 1,
            rule=item.get("rule", "pyright"),
            message=item["message"].splitlines()[0],
        )
        for item in diagnostics
        if item["severity"] == "error"
    ]


def _rustfmt(root: Path) -> list[Left]:
    output = _run(["cargo", "fmt", *MANIFEST, "--all", "--", "--check", "--files-with-diff"], root).stdout
    return [
        Left(path=_relative(root, name), line=1, rule="rustfmt", message="cargo fmt would rewrite this file")
        for name in output.splitlines()
        if name.strip()
    ]


def _clippy(root: Path) -> list[Left]:
    command = [
        "cargo",
        "clippy",
        *MANIFEST,
        "--workspace",
        "--all-targets",
        "--all-features",
        "--locked",
        "--message-format=json",
    ]
    output = _run([*command, "--", "-D", "warnings"], root).stdout
    left: set[Left] = set()
    for record in map(json.loads, filter(None, output.splitlines())):
        message = record.get("message") if record.get("reason") == "compiler-message" else None
        code = (message or {}).get("code") or {}
        spans = [span for span in (message or {}).get("spans", []) if span.get("is_primary")]
        if message and code.get("code") and spans:
            span = spans[0]
            left.add(
                Left(
                    path=_relative(root, (Path(WORKSPACE) / span["file_name"]).as_posix()),
                    line=span["line_start"],
                    rule=code["code"],
                    message=message["message"],
                )
            )
    return sorted(left)
