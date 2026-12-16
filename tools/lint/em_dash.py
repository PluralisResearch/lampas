"""The check refuses an em-dash (U+2014) in any text file of the repository.

It covers prose, comments, docstrings and configuration alike. The writing rules ban the character, and a comma,
a colon before a real list, parentheses or a new sentence does the job. Binary files are skipped.
"""

import sys

from repo_files import Finding, arguments, read_text, report, repository_files

EM_DASH = "\u2014"


def main() -> int:
    """Check the given files, or every file in the repository."""
    args = arguments(__doc__)
    findings: list[Finding] = []
    for path in repository_files(args.root, args.files):
        text = read_text(args.root, path)
        if text is None:
            continue
        findings += [
            Finding(
                path=path,
                line=number,
                rule="em-dash",
                message="replace the em-dash with a comma, parentheses or a new sentence",
            )
            for number, line in enumerate(text.splitlines(), start=1)
            if EM_DASH in line
        ]
    return report(findings, "em-dash")


if __name__ == "__main__":
    sys.exit(main())
