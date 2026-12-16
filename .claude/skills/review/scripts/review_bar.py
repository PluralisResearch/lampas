"""Name the changed paths that a repository's review bar, `tools/review-bar.toml`, puts in the review class.

Usage: review_bar.py <bar.toml>... < <changed paths, each ended by a NUL byte, as `git diff --name-only -z` ends them>

Prints `path<TAB>groups` for each changed path a group of any of the bars names, its groups comma-separated, in the
order the paths came, and exits 0; every other path lands on its checks alone. A path prints on one line and
unambiguously: a backslash is doubled, and a control character (a newline or a tab among them, which git allows in a
name) or a byte that isn't UTF-8 is written `\\xNN`.
Exits 2, with the reason on stderr, when a bar can't be read: a bar that fails to parse would land paths of the class
without their review, so it stops the review instead.

The bar is a table `strict` of groups, each with a `summary`, the globs in `paths` and, optionally, globs in `future`
for paths the repository doesn't hold yet, which name paths as strict all the same. A glob is a path relative to the
repository root in which `*` matches any characters within one segment, `?` one character, and `**`, as a whole
segment, any number of segments: none when it leads (`**/pyproject.toml` names the root's), at least one when it ends
(`node/**` names every file under `node/`).
"""

import re
import sys
import tomllib
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any

GROUP_KEYS = frozenset({"summary", "paths", "future"})
# why: a group's name is printed beside each path it holds strict, one row per path, so it carries no delimiter
GROUP_NAME = re.compile(r"^[a-z][a-z0-9_-]*$")
ESCAPED = re.compile(r"[\\\x00-\x1f\x7f\udc80-\udcff]")


class BarError(ValueError):
    """The review bar is malformed; the message names the group and the reason."""


@dataclass(frozen=True, slots=True)
class Group:
    """One group of strict globs: its name, what it covers, the globs of paths that exist and of paths to come."""

    name: str
    summary: str
    paths: tuple[str, ...]
    future: tuple[str, ...]

    def names(self, path: str) -> bool:
        """Whether one of this group's globs, of either kind, matches `path`."""
        return any(matches(glob, path) for glob in (*self.paths, *self.future))


@cache
def segments(glob: str) -> tuple[str, ...]:
    """A glob's segments; a glob that is empty, absolute, or holds an empty, `.` or `..` segment is refused, since it
    would match no path the diff can name."""
    parts = tuple(glob.split("/"))
    if not glob or any(part in {"", ".", ".."} for part in parts):
        message = f"{glob!r} is not a glob relative to the repository root"
        raise BarError(message)
    return parts


def _segment_matches(pattern: str, name: str) -> bool:
    """Whether one glob segment matches one path segment, `*` any characters and `?` one, in time bounded by the
    product of their lengths: a mismatch returns to the last `*` only, never through every earlier one."""
    p = n = 0
    star = mark = -1
    while n < len(name):
        if p < len(pattern) and pattern[p] == "*":
            star, mark, p = p, n, p + 1
        elif p < len(pattern) and pattern[p] in {"?", name[n]}:
            p, n = p + 1, n + 1
        elif star >= 0:
            p, mark = star + 1, mark + 1
            n = mark
        else:
            return False
    return all(rest == "*" for rest in pattern[p:])


def matches(glob: str, path: str) -> bool:
    """Whether `glob` names `path`, a POSIX path relative to the repository root, over every name git allows, a
    newline in it included. `**` as a whole segment matches any number of segments, at least one when it ends the
    glob; the other segments match one each."""
    parts, names = segments(glob), path.split("/")
    reach = [True] + [False] * len(names)
    for index, part in enumerate(parts):
        if part == "**":
            first = reach.index(True) if True in reach else len(names) + 1
            first += index == len(parts) - 1
            reach = [count >= first for count in range(len(names) + 1)]
        else:
            reach = [False] + [reach[count] and _segment_matches(part, names[count]) for count in range(len(names))]
    return reach[len(names)]


def _globs(group: str, value: object, key: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not all(isinstance(glob, str) for glob in value):
        message = f"[strict.{group}] {key} must be a list of globs"
        raise BarError(message)
    globs = tuple(value)
    for glob in globs:
        segments(glob)
    return globs


def load(text: str) -> tuple[Group, ...]:
    """The groups of a review bar's text, in file order; a malformed bar raises `BarError` or `tomllib`'s error."""
    table: dict[str, Any] = tomllib.loads(text)
    groups = table.get("strict")
    if set(table) != {"strict"} or not isinstance(groups, dict) or not groups:
        message = "the bar is one table, strict, of one or more groups"
        raise BarError(message)
    loaded: list[Group] = []
    for name, entry in groups.items():
        if not GROUP_NAME.fullmatch(name):
            message = f"[strict.{name!r}] a group's name is lowercase letters, digits, - and _, starting with a letter"
            raise BarError(message)
        if not isinstance(entry, dict) or not set(entry) <= GROUP_KEYS or not isinstance(entry.get("summary"), str):
            message = f"[strict.{name}] needs a summary and paths, and holds only {sorted(GROUP_KEYS)}"
            raise BarError(message)
        paths = _globs(name, entry.get("paths"), "paths")
        if not paths:
            message = f"[strict.{name}] paths must name at least one glob"
            raise BarError(message)
        loaded.append(Group(name, entry["summary"], paths, _globs(name, entry.get("future", []), "future")))
    return tuple(loaded)


def _escape(match: re.Match[str]) -> str:
    character = match[0]
    return "\\\\" if character == "\\" else f"\\x{ord(character) & 0xFF:02x}"


def shown(path: str) -> str:
    """`path` on one line, unambiguously: a backslash doubled, a control character as `\\xNN`, and a byte that isn't
    UTF-8, which the reading kept as a lone surrogate, as `\\xNN` of that byte."""
    return ESCAPED.sub(_escape, path)


def changed(raw: bytes) -> list[str]:
    """The changed paths in git's NUL-separated list, each byte that isn't UTF-8 kept as a lone surrogate, so two
    names that differ in such a byte stay two."""
    return [path for path in raw.decode("utf-8", errors="surrogateescape").split("\0") if path]


def strict_groups(groups: tuple[Group, ...], path: str) -> list[str]:
    """The names of the groups that hold `path` strict, in file order; an empty list means the path is tooling."""
    return [group.name for group in groups if group.names(path)]


def main(argv: list[str]) -> int:
    """Print the strict paths among the changed paths on stdin, under the bars named on the command line."""
    try:  # boundary: a bar is the target repository's file; one that can't be read stops the review, not the process
        bars = [load(Path(name).read_text(encoding="utf-8")) for name in argv[1:]]
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError, BarError) as error:
        print(f"review bar unreadable: {error}", file=sys.stderr)
        return 2
    for path in changed(sys.stdin.buffer.read()):
        names = list(dict.fromkeys(name for groups in bars for name in strict_groups(groups, path)))
        if names:
            print(f"{shown(path)}\t{', '.join(names)}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
