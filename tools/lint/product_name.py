"""The product name appears only in the repository's root folder and in prose.

It is refused in any file or folder name below the root, and anywhere in a Python, Rust, TOML, YAML, JSON or INI file
(code and configuration), so a rename of the product touches the root folder and the documents, never an identifier.
Markdown and plain text may name it. The one line of code or configuration that may is the command's own definition,
a `pyproject.toml` console script keyed by the product name (`[project.scripts]`) whose target does not name it, and
only while it is the repository's one such line, so the command's name is defined once. That count reads every manifest
in the repository whichever files are checked, so a commit hook that passes only the staged files still sees a second
definition. The name is read from the title of the root `README.md`, the one place it is defined, so this file does
not spell it.
"""

import re
import sys
import tomllib
from pathlib import Path, PurePosixPath

from repo_files import CANNOT_RUN, Finding, arguments, read_text, report, repository_files

CODE_AND_CONFIG = frozenset({".py", ".rs", ".toml", ".yaml", ".yml", ".json", ".ini", ".cfg", ".lock"})
INI_NAMES = frozenset({".importlinter", ".coveragerc"})
# why: the table whose keys name the commands a package installs, and the only file that holds it
CONSOLE_SCRIPTS = "[project.scripts]"
MANIFEST = "pyproject.toml"
TABLE = re.compile(r"^\[{1,2}[^\[\]]+\]{1,2}\s*(#.*)?$")
# why: a run record the release publishes, `results/<name>/record.json`, is data the command wrote, its bytes fixed by
# the release's pins, so its lines keep the paths of the machine that ran it, the command's data folder among them
RESULTS = "results"
RECORD = "record.json"


def product_name(root: Path) -> str | None:
    """The product name, read as the first heading of the root README.md and lowercased."""
    readme = root / "README.md"
    if not readme.is_file():
        return None
    title = next((line for line in readme.read_text(encoding="utf-8").splitlines() if line.startswith("# ")), "")
    return title.removeprefix("# ").strip().lower() or None


def is_code_or_config(path: PurePosixPath, text: str) -> bool:
    """Whether the file is code or configuration by its suffix, its name, or a Python shebang; a published run record
    (RESULTS) is neither."""
    if path.parent.parent == PurePosixPath(RESULTS) and path.name == RECORD:
        return False
    if path.suffix in CODE_AND_CONFIG or path.name in INI_NAMES:
        return True
    return not path.suffix and text.startswith("#!") and "python" in text.splitlines()[0]


def definitions(root: Path, name: str) -> set[tuple[PurePosixPath, int]]:
    """Every line of the repository's manifests that defines the command: a `<name> = <target>` key under
    `[project.scripts]` whose target does not name the product, in a manifest whose parsed scripts hold that key, so a
    table header inside a string defines nothing."""
    pattern = re.compile(re.escape(name), re.IGNORECASE)
    command = re.compile(rf"^{re.escape(name)}\s*=(?P<target>.*)$")
    found: set[tuple[PurePosixPath, int]] = set()
    for path in repository_files(root, ()):
        text = read_text(root, path) if path.name == MANIFEST else None
        if text is None:
            continue
        table = ""
        lines: set[tuple[PurePosixPath, int]] = set()
        for number, line in enumerate(text.splitlines(), start=1):
            if TABLE.match(line):
                table = line.split("#", 1)[0].strip()
            key = command.match(line)
            if table == CONSOLE_SCRIPTS and key and not pattern.search(key["target"]):
                lines.add((path, number))
        if lines and name in tomllib.loads(text).get("project", {}).get("scripts", {}):
            found |= lines
    return found


def check(root: Path, paths: list[PurePosixPath], name: str) -> list[Finding]:
    """Every path component and every code or configuration line that names the product, but the command's definition
    while the repository holds exactly one; with two or more, each one checked is refused."""
    pattern = re.compile(re.escape(name), re.IGNORECASE)
    defined = definitions(root, name)
    allowed = defined if len(defined) == 1 else set()
    findings: list[Finding] = []
    for path in paths:
        if any(pattern.search(part) for part in path.parts):
            message = "the product name appears only in the root folder; give the file or folder a plain name"
            findings.append(Finding(path=path, line=1, rule="name-in-path", message=message))
        text = read_text(root, path)
        if text is None or not is_code_or_config(path, text):
            continue
        for number, line in enumerate(text.splitlines(), start=1):
            if not pattern.search(line) or (path, number) in allowed:
                continue
            if (path, number) in defined:
                message = f"the command is defined by {len(defined)} console scripts; keep one"
                findings.append(Finding(path=path, line=number, rule="duplicate-command", message=message))
                continue
            message = "the product name stays out of code and configuration; use the plain name or the company root"
            findings.append(Finding(path=path, line=number, rule="name-in-code", message=message))
    return findings


def main() -> int:
    """Check the given files, or every file in the repository."""
    args = arguments(__doc__)
    name = product_name(args.root)
    if name is None:
        print("product-name: README.md has no `# <name>` title to read the product name from", file=sys.stderr)
        return CANNOT_RUN
    return report(check(args.root, repository_files(args.root, args.files), name), "product-name")


if __name__ == "__main__":
    sys.exit(main())
