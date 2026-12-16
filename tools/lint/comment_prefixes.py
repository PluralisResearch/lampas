"""Comments state a reason, never a narration. Every comment in Python and Rust source starts with an allowed prefix.

Allowed prefixes are `why:`, `units:`, `invariant:`, `SAFETY:` and `boundary:`. Tool pragmas (`noqa`, `ruff:`,
`type: ignore`, `pyright:`, an `SPDX-License-Identifier:` line) and a shebang on the first line are allowed too. A
comment block, consecutive full-line comments at one indentation, needs the prefix on its first line only. Docstrings
and Rust doc comments document the code, so the check does not read them. A comment that names a date or a run id is
refused, since history belongs in version control. Every suppression (`# noqa`, `# ruff: noqa`, `# type: ignore`,
`# pyright: ignore` or a pyright downgrade) carries `why:` and its reason in the same comment. The reason is either
that the rule is wrong for this case or that the proper fix costs more than it gains. Files marked `@generated`
in their first five lines are skipped. Rust comments come from ast-grep, so string and character literals are never
mistaken for them.
"""

import io
import json
import re
import subprocess
import sys
import tokenize
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from repo_files import CANNOT_RUN, Finding, arguments, ast_grep, read_text, report, repository_files

PREFIXES = ("why:", "units:", "invariant:", "SAFETY:", "boundary:")
PRAGMAS = ("noqa", "ruff:", "type: ignore", "pyright:", "SPDX-License-Identifier:")
SUPPRESSION = re.compile(r"^(?:noqa\b|ruff:\s*noqa\b|type:\s*ignore\b|pyright:\s*(?:ignore|basic|standard)\b)")
_MONTH = r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*"
HISTORY = (
    re.compile(r"\b(?:19|20)\d{2}-(?:0[1-9]|1[0-2])\b"),
    re.compile(r"\b(?:19|20)\d{2}/(?:0[1-9]|1[0-2])/\d{1,2}\b"),
    re.compile(r"\b\d{1,2}/\d{1,2}/(?:19|20)\d{2}\b"),
    re.compile(r"\b(?:19|20)\d{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])(?:T\d{4,6}Z?)?\b"),
    re.compile(rf"\b{_MONTH}\.? \d{{1,2}}(?:st|nd|rd|th)?\b"),
    re.compile(rf"\b\d{{1,2}}(?:st|nd|rd|th)? {_MONTH}\b"),
    re.compile(rf"\b{_MONTH},? (?:19|20)\d{{2}}\b"),
    re.compile(r"\brun[-_#]\d+\b|\brun[-_ ]id\b|\bruns/\S+", re.IGNORECASE),
)
_WHY = re.compile(r"why:\s*\S")
_RUST_COMMENTS = "{id: comments, language: rust, rule: {any: [{kind: line_comment}, {kind: block_comment}]}}"


@dataclass(frozen=True, slots=True, kw_only=True)
class Comment:
    """One comment, with its 1-based line, its column, its text without the marker, and whether code precedes it."""

    line: int
    column: int
    body: str
    full_line: bool


def python_comments(text: str) -> Iterator[Comment]:
    """Every comment token in Python source, shebang included."""
    lines = text.splitlines()
    for token in tokenize.generate_tokens(io.StringIO(text).readline):
        if token.type == tokenize.COMMENT:
            row, column = token.start
            body = token.string if row == 1 and token.string.startswith("#!") else token.string[1:].strip()
            yield Comment(line=row, column=column, body=body, full_line=not lines[row - 1][:column].strip())


def rust_comments(root: Path, paths: list[PurePosixPath]) -> dict[PurePosixPath, list[Comment]]:
    """Every non-doc comment in the Rust files, by file, read through ast-grep's syntax tree."""
    found: dict[PurePosixPath, list[Comment]] = {path: [] for path in paths}
    if not paths:
        return found
    command = [str(ast_grep()), "scan", "--inline-rules", _RUST_COMMENTS, "--json=compact", *map(str, paths)]
    matches = json.loads(subprocess.run(command, cwd=root, capture_output=True, text=True, check=True).stdout)
    sources = {path: (root / path).read_text(encoding="utf-8").splitlines() for path in paths}
    for match in sorted(matches, key=lambda item: (item["file"], item["range"]["start"]["line"])):
        text, path = match["text"].rstrip("\n"), PurePosixPath(match["file"])
        if text.startswith(("///", "//!", "/**", "/*!")) and not text.startswith("////"):
            continue
        row, column = match["range"]["start"]["line"], match["range"]["start"]["column"]
        body = text[2:-2].strip() if text.startswith("/*") else text[2:].strip()
        found[path].append(
            Comment(line=row + 1, column=column, body=body, full_line=not sources[path][row][:column].strip())
        )
    return found


def check_comments(path: PurePosixPath, comments: list[Comment]) -> list[Finding]:
    """The findings for one file's comments, in order, treating a block's later lines as its continuation."""
    findings: list[Finding] = []
    previous: Comment | None = None
    for comment in comments:
        continues = previous is not None and comment.full_line and previous.full_line
        continues = (
            continues
            and previous is not None
            and (comment.line, comment.column) == (previous.line + 1, previous.column)
        )
        previous = comment
        if comment.line == 1 and comment.body.startswith("#!"):
            continue
        if not continues and not comment.body.startswith(PREFIXES + PRAGMAS):
            message = f"a comment starts with {', '.join(PREFIXES)} or is a tool pragma; say why, or delete it"
            findings.append(Finding(path=path, line=comment.line, rule="unprefixed-comment", message=message))
        if any(pattern.search(comment.body) for pattern in HISTORY):
            message = "a comment names a date or a run id; history belongs in version control"
            findings.append(Finding(path=path, line=comment.line, rule="history-in-comment", message=message))
        if SUPPRESSION.match(comment.body) and not _WHY.search(comment.body):
            message = "a suppression carries `# why: <reason>` in the same comment, or the finding gets its proper fix"
            findings.append(Finding(path=path, line=comment.line, rule="suppression-without-reason", message=message))
    return findings


def is_generated(text: str) -> bool:
    """Whether the file declares itself generated in its first five lines."""
    return any("@generated" in line for line in text.splitlines()[:5])


def _is_python(path: PurePosixPath, text: str) -> bool:
    return path.suffix == ".py" or (not path.suffix and text.startswith("#!") and "python" in text.splitlines()[0])


def main() -> int:
    """Check the given files, or every Python and Rust file in the repository."""
    args = arguments(__doc__)
    findings: list[Finding] = []
    rust: list[PurePosixPath] = []
    for path in repository_files(args.root, args.files):
        text = read_text(args.root, path)
        if text is None or is_generated(text):
            continue
        if path.suffix == ".rs":
            rust.append(path)
        elif _is_python(path, text):
            findings += check_comments(path, list(python_comments(text)))
    if rust and ast_grep() is None:
        print("comment-prefixes: ast-grep is not on PATH and the change has Rust files", file=sys.stderr)
        return CANNOT_RUN
    for path, comments in rust_comments(args.root, rust).items():
        findings += check_comments(path, comments)
    return report(findings, "comment-prefixes")


if __name__ == "__main__":
    sys.exit(main())
