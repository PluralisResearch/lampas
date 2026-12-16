"""File size: a Python or Rust source module fails above 600 physical lines, a test file above 1,000.

The limits keep a file readable in one or two reads by an agent that pages files in chunks of 250 to 500 lines (the
basis is in the coding-practices skill). A test file is one under a `tests` folder, a `test_*.py` or `*_test.py` file,
a `conftest.py`, or a Rust file under a crate's `tests`, `benches` or `fuzz` folder. Files marked `@generated` in their
first five lines are skipped. `tools/lint/file-size.toml` raises the ceiling for a named file, each entry with its
`max_lines` and a written reason; with no file arguments the check also refuses a stale entry, one whose file is gone
or back under the default limit.
"""

import sys
import tomllib
from pathlib import Path, PurePosixPath

from repo_files import CANNOT_RUN, Finding, arguments, read_text, report, repository_files

SOURCE_LIMIT = 600
TEST_LIMIT = 1_000
EXEMPTIONS = PurePosixPath("tools/lint/file-size.toml")
TEST_FOLDERS = frozenset({"tests", "benches", "fuzz"})


def limit_for(path: PurePosixPath) -> int:
    """The default ceiling for a file: the test limit for test files, the source limit for the rest."""
    is_test = (
        bool(TEST_FOLDERS & set(path.parent.parts))
        if path.suffix == ".rs"
        else (
            "tests" in path.parent.parts
            or path.name.startswith("test_")
            or path.name.endswith("_test.py")
            or path.name == "conftest.py"
        )
    )
    return TEST_LIMIT if is_test else SOURCE_LIMIT


def load_exemptions(root: Path) -> tuple[dict[PurePosixPath, int], list[Finding]]:
    """The raised ceilings by file, and the findings for entries without a reason or below the default limit."""
    entries = tomllib.loads((root / EXEMPTIONS).read_text(encoding="utf-8")).get("exempt", [])
    ceilings: dict[PurePosixPath, int] = {}
    findings: list[Finding] = []
    for entry in entries:
        path, ceiling = PurePosixPath(entry.get("path", "")), entry.get("max_lines", 0)
        if not entry.get("reason") or not isinstance(ceiling, int) or ceiling <= limit_for(path):
            message = f"{path} needs a reason and a max_lines above its default limit of {limit_for(path)}"
            findings.append(Finding(path=EXEMPTIONS, line=1, rule="bad-exemption", message=message))
        ceilings[path] = ceiling if isinstance(ceiling, int) else 0
    return ceilings, findings


def main() -> int:
    """Check the given files, or every Python and Rust file in the repository and the exemptions' freshness."""
    args = arguments(__doc__)
    if not (args.root / EXEMPTIONS).is_file():
        print(f"file-size: {EXEMPTIONS} is missing", file=sys.stderr)
        return CANNOT_RUN
    ceilings, findings = load_exemptions(args.root)
    counted: dict[PurePosixPath, int] = {}
    for path in repository_files(args.root, args.files):
        text = read_text(args.root, path) if path.suffix in {".py", ".rs"} else None
        if text is None or any("@generated" in line for line in text.splitlines()[:5]):
            continue
        lines = counted[path] = len(text.splitlines())
        ceiling = ceilings.get(path, limit_for(path))
        if lines > ceiling:
            message = f"{lines} lines against a ceiling of {ceiling}; split it by concept, one concept per module"
            findings.append(Finding(path=path, line=ceiling + 1, rule="file-too-long", message=message))
    if not args.files:
        for path, ceiling in ceilings.items():
            if path not in counted:
                findings.append(
                    Finding(path=EXEMPTIONS, line=1, rule="stale-exemption", message=f"{path} does not exist")
                )
            elif counted[path] <= limit_for(path):
                message = f"{path} is back under {limit_for(path)} lines; delete its exemption (ceiling {ceiling})"
                findings.append(Finding(path=EXEMPTIONS, line=1, rule="stale-exemption", message=message))
    return report(findings, "file-size")


if __name__ == "__main__":
    sys.exit(main())
