"""`tools/new`: generators for the conventions that are fixed today, so a new piece is born registered everywhere.

`tools/new package <name> --summary TEXT [--parent node|tools] [--strict] [--no-lock]` creates the workspace member
`<parent>/<name>` (distribution `pluralis-<name>`, namespace package `pluralis.<name>`, src layout, `py.typed`, a
`tests/` folder) and registers it in the root `pyproject.toml` (members, the dev group, sources), `.importlinter`
(root packages and the production side of the test-kit contract), `ruff.toml` (`src`), `.coveragerc` (for `node`
packages), `tools/lint/try-budget.toml` (budget zero) and, with `--strict`, pyright's strict zone; the member's own
`pyproject.toml` carries its deptry table. Its place in the object-model layers is the author's decision, so it is
printed, not made.

`tools/new lane <name> --summary TEXT --phase TEXT` adds the lane to `tools/lanes.toml`, unsupported until its runner
exists, and writes `tests/<name>/README.md`.

Adapter and plugin generators arrive with phases 2 and 3, when those conventions exist.
"""

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

PACKAGE_NAME = re.compile(r"^[a-z][a-z0-9_]*$")
LANE_NAME = re.compile(r"^[a-z][a-z0-9]*$")
RESERVED_LANES = frozenset({"fix"})

MEMBER_PYPROJECT = """[project]
name = "{distribution}"
version = "0.1.0"
description = "{summary}"
requires-python = ">=3.12"
license = "Apache-2.0"
dependencies = []

[build-system]
requires = ["uv_build==0.12.3"]
build-backend = "uv_build"

[tool.uv.build-backend]
module-name = "{module}"

[tool.deptry]
known_first_party = ["pluralis"]
"""

LANE_README = """# The {name} lane

{summary}.

`tools/check {name}` runs it; until {phase}, it reports `unsupported` with that reason. `pytest --run-{name}`
collects this folder and nothing else, and no other run collects it. Every test here names its clause with
`@pytest.mark.assertion("ID")`, registered in `contracts/assertions.toml` for this lane.
"""


class GeneratorError(ValueError):
    """The request cannot be generated as asked; the message says why."""


def _insert_after_last(text: str, pattern: str, line: str, where: str) -> str:
    matches = list(re.finditer(pattern, text, re.MULTILINE))
    if not matches:
        raise GeneratorError(where)
    end = matches[-1].end()
    return f"{text[:end]}\n{line}{text[end:]}"


def new_package(root: Path, name: str, summary: str, parent: str, *, strict: bool) -> Path:
    """Create the member and register it; return the member's folder."""
    if not PACKAGE_NAME.match(name):
        message = f"{name!r} is not a package name of lowercase letters, digits and underscores"
        raise GeneratorError(message)
    folder = root / parent / name
    if folder.exists():
        message = f"{folder.relative_to(root)} already exists"
        raise GeneratorError(message)
    distribution, module, member = f"pluralis-{name.replace('_', '-')}", f"pluralis.{name}", f"{parent}/{name}"
    source = folder / "src" / "pluralis" / name
    source.mkdir(parents=True)
    (folder / "tests").mkdir()
    (source / "py.typed").write_text("", encoding="utf-8")
    (source / "__init__.py").write_text(f'"""{summary.rstrip(".")}."""\n', encoding="utf-8")
    pyproject = MEMBER_PYPROJECT.format(distribution=distribution, summary=summary.replace('"', "'"), module=module)
    (folder / "pyproject.toml").write_text(pyproject, encoding="utf-8")
    _register(root, member=member, distribution=distribution, module=module, parent=parent, strict=strict)
    return folder


def _register(root: Path, *, member: str, distribution: str, module: str, parent: str, strict: bool) -> None:
    edit = _Editor(root)
    edit(
        "pyproject.toml", r'^    "[^"\n]+",$(?=\n\]\n\n\[tool\.uv\.sources\])', f'    "{member}",', "workspace members"
    )
    edit("pyproject.toml", r'^    "pluralis-[a-z0-9-]+",$', f'    "{distribution}",', "the dev group's members")
    edit(
        "pyproject.toml",
        r"^pluralis-[a-z0-9-]+ = \{ workspace = true \}$",
        f"{distribution} = {{ workspace = true }}",
        "sources",
    )
    edit(".importlinter", r"^\[importlinter\]\nroot_packages =(?:\n    [\w.]+)+", f"    {module}", "root_packages")
    test_kit = r"^name = production code never imports the test kit\n[^\[]*?source_modules =(?:\n    [\w.]+)+"
    edit(".importlinter", test_kit, f"    {module}", "the test-kit contract's source modules")
    edit("ruff.toml", r'^    "[\w/]+/src",$', f'    "{member}/src",', "ruff's src list")
    if parent == "node":
        edit(".coveragerc", r"^source_pkgs =(?:\n    [\w.]+)+", f"    {module}", "coverage's source_pkgs")
    budget = root / "tools/lint/try-budget.toml"
    budget.write_text(budget.read_text(encoding="utf-8") + f'\n[package."{module}"]\nbudget = 0\n', encoding="utf-8")
    if strict:
        config_path = root / "pyrightconfig.json"
        config = json.loads(config_path.read_text(encoding="utf-8"))
        config["strict"].append(f"{member}/src")
        config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")


class _Editor:
    """Inserts one line after the last match of a pattern in a repository file, or says which anchor was missing."""

    def __init__(self, root: Path) -> None:
        self.root = root

    def __call__(self, relative: str, pattern: str, line: str, what: str) -> None:
        path = self.root / relative
        text = path.read_text(encoding="utf-8")
        path.write_text(_insert_after_last(text, pattern, line, f"{relative}: cannot find {what}"), encoding="utf-8")


def new_lane(root: Path, name: str, summary: str, phase: str) -> Path:
    """Add an unsupported lane to the lane table and write its README; return the README's path."""
    table = root / "tools/lanes.toml"
    text = table.read_text(encoding="utf-8")
    if not LANE_NAME.match(name) or name in RESERVED_LANES:
        message = f"{name!r} is not a free lane name of lowercase letters and digits"
        raise GeneratorError(message)
    if re.search(rf"^\[{name}\]$", text, re.MULTILINE):
        message = f"the lane {name} already exists"
        raise GeneratorError(message)
    entry = f'\n[{name}]\nkind = "pytest"\nsummary = "{summary}"\npaths = ["tests/{name}"]\nunsupported = "{phase}"\n'
    table.write_text(text.rstrip("\n") + "\n" + entry, encoding="utf-8")
    readme = root / "tests" / name / "README.md"
    readme.parent.mkdir(parents=True, exist_ok=True)
    readme.write_text(LANE_README.format(name=name, summary=summary.rstrip("."), phase=phase), encoding="utf-8")
    return readme


def main(argv: list[str]) -> int:
    """Parse the command line and run one generator."""
    parser = argparse.ArgumentParser(prog="tools/new", description=(__doc__ or "").split("\n", 1)[0])
    kinds = parser.add_subparsers(dest="kind", required=True)
    package = kinds.add_parser("package", help="a workspace member with its registrations")
    package.add_argument("name")
    package.add_argument("--summary", required=True, help="one sentence: what the package owns")
    package.add_argument("--parent", choices=["node", "tools"], default="node")
    package.add_argument("--strict", action="store_true", help="put the package in pyright's strict zone")
    package.add_argument("--no-lock", action="store_true", help="skip `uv lock` (the caller locks later)")
    lane = kinds.add_parser("lane", help="a lane in tools/lanes.toml with its README")
    lane.add_argument("name")
    lane.add_argument("--summary", required=True, help="what the lane tests")
    lane.add_argument("--phase", required=True, help="why it is unsupported today, naming the phase that adds it")
    args = parser.parse_args(argv)
    root = Path.cwd()
    try:  # boundary: a refused request is reported by name, with nothing half-written
        if args.kind == "package":
            folder = new_package(root, args.name, args.summary, args.parent, strict=args.strict)
            if not args.no_lock:
                subprocess.run(["uv", "lock"], cwd=root, check=True)
            print(f"created {folder.relative_to(root)}; place pluralis.{args.name} in the .importlinter layers if it")
            print("belongs to the object model, then run `uv sync --frozen` and `tools/check lint`")
        else:
            readme = new_lane(root, args.name, args.summary, args.phase)
            print(f"added the {args.name} lane and {readme.relative_to(root)}; register its first assertion in")
            print("contracts/assertions.toml, then give it a plan in tools/runner/steps.py and drop `unsupported`")
    except GeneratorError as error:
        print(f"tools/new: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
