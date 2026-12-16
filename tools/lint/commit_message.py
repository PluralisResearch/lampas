"""Commit messages and pull-request titles need a Conventional Commits subject and no AI attribution.

The check refuses, anywhere in a message, a `Co-Authored-By:` trailer naming Claude or Anthropic, a "Generated with"
line, the robot emoji, and any link to claude.com or claude.ai. The subject, the first line git keeps, is
`type(scope)!: summary` with a type from feat, fix, chore, docs, test, refactor, perf, ci, build or revert. A subject
git writes itself is allowed too (`Merge ...`, `Revert "..."`, `fixup! `, `squash! `, `amend! `). Git strips comment
lines, and everything after its scissors line, before the commit exists, so the check does not read them.

Usage: `commit_message.py FILE` (the commit-msg hook passes the message file) or `commit_message.py --subject TEXT`
(the pull-request title job).
"""

import argparse
import re
import sys
from pathlib import Path, PurePosixPath

from repo_files import Finding, report

TYPES = ("feat", "fix", "chore", "docs", "test", "refactor", "perf", "ci", "build", "revert")
SUBJECT = re.compile(rf"^(?:{'|'.join(TYPES)})(?:\([a-z0-9][a-z0-9._/-]*\))?!?: \S")
GIT_SUBJECT = re.compile(r'^(?:Merge |Revert "|fixup! |squash! |amend! )')
ATTRIBUTION = (
    (re.compile(r"co-authored-by:.*\b(?:claude|anthropic)\b", re.IGNORECASE), "an AI co-author trailer"),
    (re.compile(r"\bGenerated with\b"), 'a "Generated with" line'),
    (re.compile("\U0001f916"), "the robot emoji"),
    (re.compile(r"\bclaude\.(?:com|ai)\b", re.IGNORECASE), "a claude.com or claude.ai link"),
)
SCISSORS = "# ------------------------ >8 ------------------------"


def kept_lines(message: str) -> list[tuple[int, str]]:
    """The numbered lines that git keeps, meaning everything before the scissors line that is not a comment."""
    kept: list[tuple[int, str]] = []
    for number, line in enumerate(message.splitlines(), start=1):
        if line == SCISSORS:
            break
        if not line.startswith("#"):
            kept.append((number, line))
    return kept


def check(message: str, source: PurePosixPath) -> list[Finding]:
    """The findings for one message, covering its subject's shape and every attribution line."""
    lines = kept_lines(message)
    subject = next(((number, line) for number, line in lines if line.strip()), None)
    findings: list[Finding] = []
    if subject is None:
        return [Finding(path=source, line=1, rule="empty-message", message="the message has no subject")]
    number, text = subject
    if not (SUBJECT.match(text) or GIT_SUBJECT.match(text)):
        message_text = f"the subject is `type(scope): summary` with a type from {', '.join(TYPES)}"
        findings.append(Finding(path=source, line=number, rule="conventional-commits", message=message_text))
    for number, text in lines:
        findings += [
            Finding(
                path=source,
                line=number,
                rule="ai-attribution",
                message=f"{what}; nothing credits an AI, a model or Anthropic",
            )
            for pattern, what in ATTRIBUTION
            if pattern.search(text)
        ]
    return findings


def main() -> int:
    """Check a commit message file, or a pull-request title given with --subject."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n", 1)[0])
    parser.add_argument(
        "--root", type=Path, default=Path.cwd(), help="the repository root a relative FILE is read from"
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("file", nargs="?", type=Path, help="the commit message file the commit-msg hook passes")
    source.add_argument("--subject", help="a pull-request title")
    args = parser.parse_args()
    if args.subject is not None:
        return report(check(args.subject, PurePosixPath("pull-request-title")), "commit-message")
    path = args.file if args.file.is_absolute() else args.root / args.file
    return report(check(path.read_text(encoding="utf-8"), PurePosixPath(args.file.as_posix())), "commit-message")


if __name__ == "__main__":
    sys.exit(main())
