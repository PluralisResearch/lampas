"""The lane table, `tools/lanes.toml`, is the one definition of the test and gate lanes.

`tools/check` runs a lane by its kind, the pytest plugin derives each `--run-<lane>` flag and each test file's lane
from the lanes' paths, and the registry refuses an assertion that names a lane missing from the table. A lane's `env`
is the environment every test of it needs, which the plugin sets before any test runs, so a test replayed without the
runner runs as the lane ran it. A lane's `inputs` are the data and configuration its tests read that no import shows,
and the table's `[select]` table, which is no lane, tells `tools/check select` which lanes a change runs.

An input or a selection pattern is a path relative to the repository root, naming a file or a folder and everything
below it, or `**/` and a file name pattern (`*` and `?` within the name), which names a file of that name in any
folder, the root's included.
"""

import fnmatch
import re
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path, PurePosixPath
from typing import cast

UNIT = "unit"
SELECT = "select"
KINDS = frozenset({"pytest", "lint", "cargo", "operator"})
MODES = frozenset({"shadow"})
LANES_FILE = PurePosixPath("tools/lanes.toml")
REGISTRY_FILE = PurePosixPath("contracts/assertions.toml")
LANE_NAME = re.compile(r"^[a-z][a-z0-9]*$")
ENV_NAME = re.compile(r"^[A-Z_][A-Z0-9_]*$")
ANYWHERE = "**/"
WILDCARDS = frozenset("*?[]")
_KEYS = frozenset({"kind", "summary", "paths", "budget_s", "unsupported", "env", "inputs"})
_SELECT_KEYS = frozenset({"mode", "always", "every", "machinery", "docs"})


class LaneProblem(StrEnum):
    """Why the lane table was refused."""

    NOT_A_TABLE = "must be a table named in lowercase letters and digits"
    UNKNOWN_KEYS = "has keys outside kind, summary, paths, budget_s, unsupported and env"
    NO_KIND_OR_SUMMARY = "needs a kind (pytest, lint, cargo or operator) and a summary"
    BAD_BUDGET = "budget_s must be a positive number of seconds"
    BAD_UNSUPPORTED = "unsupported must name the phase that adds the lane"
    BAD_PATHS = "paths must be a list of paths relative to the repository root"
    BAD_ENV = "env must be a table of upper-case variable names to strings"
    UNIT_OWNS_PATHS = "the unit lane must exist and own no paths; it is every test file no other lane owns"
    SHARED_PATH = "claims a path that another lane also claims"
    BAD_PATTERNS = "must be a list of repository paths, or `**/` and a file name pattern"
    NO_SELECT = "the selection needs a [select] table with mode, always, every, machinery and docs"
    BAD_SELECT = "has keys outside mode, always, every, machinery and docs"
    BAD_MODE = "mode must be shadow; live mode, which skips lanes, is a change of its own with its full-run gate"
    BAD_ALWAYS = "always must name lanes of the table that run in CI"


class LaneTableError(ValueError):
    """The lane table is malformed. `lane` names the entry and `problem` gives the reason."""

    def __init__(self, lane: str, problem: LaneProblem, detail: object = "") -> None:
        self.lane = lane
        self.problem = problem
        suffix = f": {detail}" if detail else ""
        super().__init__(f"{LANES_FILE}: [{lane}] {problem.value}{suffix}")


@dataclass(frozen=True, slots=True, kw_only=True)
class SelectionTable:
    """The `[select]` table: the selection's mode, `shadow` alone for now, in which it records the lanes it would skip
    while every lane runs; the lanes every change runs; the patterns a change to which runs every lane; the files
    whose import closure every lane loads (the lane runner and the pytest plugin); and the documentation, which
    selects no lane by itself."""

    mode: str
    always: tuple[str, ...]
    every: tuple[str, ...]
    machinery: tuple[PurePosixPath, ...]
    docs: tuple[str, ...]


class RootNotFoundError(LookupError):
    """No directory at or above the start holds both the lane table and the assertion registry."""

    def __init__(self, start: Path) -> None:
        super().__init__(f"no {LANES_FILE} and {REGISTRY_FILE} at or above {start}")


@dataclass(frozen=True, slots=True, kw_only=True)
class Lane:
    """One lane. It records how `tools/check` runs it, which test files are its own, why it cannot run yet if it
    cannot, and the environment every run of it needs."""

    name: str
    kind: str
    summary: str
    paths: tuple[PurePosixPath, ...] = ()
    budget_s: float | None = None
    unsupported: str | None = None
    env: Mapping[str, str] = field(default_factory=dict[str, str])
    inputs: tuple[str, ...] = ()

    def contains(self, relative: PurePosixPath) -> bool:
        """Whether a repository-relative path is one of this lane's paths or lies below one."""
        return any(relative == path or path in relative.parents for path in self.paths)

    def is_below(self, relative: PurePosixPath) -> bool:
        """Whether a repository-relative directory is an ancestor of one of this lane's paths."""
        return any(relative in path.parents for path in self.paths)


def find_root(start: Path) -> Path:
    """The repository root is the nearest directory at or above `start` that holds the lane table and the registry."""
    for candidate in (start, *start.parents):
        if (candidate / LANES_FILE).is_file() and (candidate / REGISTRY_FILE).is_file():
            return candidate
    raise RootNotFoundError(start)


def load_lanes(root: Path) -> dict[str, Lane]:
    """Read and check the lane table under `root`; a malformed table raises `LaneTableError` naming the entry. The
    `[select]` table is the selection's, not a lane, and `load_selection` reads it."""
    raw = tomllib.loads((root / LANES_FILE).read_text(encoding="utf-8"))
    lanes = {name: _parse_lane(name, entry) for name, entry in raw.items() if name != SELECT}
    if UNIT not in lanes or lanes[UNIT].paths:
        raise LaneTableError(UNIT, LaneProblem.UNIT_OWNS_PATHS)
    _check_paths_are_disjoint(lanes)
    return lanes


def load_selection(root: Path, lanes: Mapping[str, Lane]) -> SelectionTable:
    """Read and check the `[select]` table under `root` against the lanes; a missing or malformed table raises
    `LaneTableError`."""
    raw = tomllib.loads((root / LANES_FILE).read_text(encoding="utf-8")).get(SELECT)
    if not isinstance(raw, dict):
        raise LaneTableError(SELECT, LaneProblem.NO_SELECT)
    table = cast("dict[str, object]", raw)
    unknown = sorted(set(table) - _SELECT_KEYS)
    if unknown:
        raise LaneTableError(SELECT, LaneProblem.BAD_SELECT, ", ".join(unknown))
    if frozenset(table) != _SELECT_KEYS:
        raise LaneTableError(SELECT, LaneProblem.NO_SELECT)
    mode, always = table["mode"], table["always"]
    if not isinstance(mode, str) or mode not in MODES:
        raise LaneTableError(SELECT, LaneProblem.BAD_MODE)
    ci = {name for name, lane in lanes.items() if lane.kind != "operator" and lane.unsupported is None}
    names = cast("list[object]", always) if isinstance(always, list) else None
    if names is None or not all(isinstance(name, str) and name in ci for name in names):
        raise LaneTableError(SELECT, LaneProblem.BAD_ALWAYS)
    return SelectionTable(
        mode=mode,
        always=tuple(cast("list[str]", names)),
        every=_parse_patterns(SELECT, table["every"]),
        machinery=_parse_paths(SELECT, table["machinery"]),
        docs=_parse_patterns(SELECT, table["docs"]),
    )


def matches(pattern: str, relative: PurePosixPath) -> bool:
    """Whether a repository-relative path is one a pattern names: the path itself or one below it, or, for `**/`
    and a name pattern, a file of a matching name in any folder."""
    if pattern.startswith(ANYWHERE):
        return fnmatch.fnmatchcase(relative.name, pattern.removeprefix(ANYWHERE))
    target = PurePosixPath(pattern)
    return relative == target or target in relative.parents


def lane_of(lanes: Mapping[str, Lane], relative: PurePosixPath) -> str:
    """A repository-relative test path belongs to the lane whose paths contain it, or else to the unit lane."""
    for lane in lanes.values():
        if lane.contains(relative):
            return lane.name
    return UNIT


def _parse_lane(name: str, entry: object) -> Lane:
    if not LANE_NAME.match(name) or not isinstance(entry, dict):
        raise LaneTableError(name, LaneProblem.NOT_A_TABLE)
    table = cast("dict[str, object]", entry)
    unknown = sorted(set(table) - _KEYS)
    if unknown:
        raise LaneTableError(name, LaneProblem.UNKNOWN_KEYS, ", ".join(unknown))
    kind, summary = table.get("kind"), table.get("summary")
    if not isinstance(kind, str) or kind not in KINDS or not isinstance(summary, str) or not summary:
        raise LaneTableError(name, LaneProblem.NO_KIND_OR_SUMMARY)
    budget, unsupported = table.get("budget_s"), table.get("unsupported")
    if budget is not None and (isinstance(budget, bool) or not isinstance(budget, int | float) or budget <= 0):
        raise LaneTableError(name, LaneProblem.BAD_BUDGET)
    if unsupported is not None and (not isinstance(unsupported, str) or not unsupported):
        raise LaneTableError(name, LaneProblem.BAD_UNSUPPORTED)
    return Lane(
        name=name,
        kind=kind,
        summary=summary,
        paths=_parse_paths(name, table.get("paths", [])),
        budget_s=None if budget is None else float(budget),
        unsupported=unsupported,
        env=_parse_env(name, table.get("env", {})),
        inputs=_parse_patterns(name, table.get("inputs", [])),
    )


def _parse_paths(name: str, raw: object) -> tuple[PurePosixPath, ...]:
    if not isinstance(raw, list):
        raise LaneTableError(name, LaneProblem.BAD_PATHS)
    paths: list[PurePosixPath] = []
    for item in cast("list[object]", raw):
        if not isinstance(item, str) or not item:
            raise LaneTableError(name, LaneProblem.BAD_PATHS)
        path = PurePosixPath(item)
        if path.is_absolute() or ".." in path.parts:
            raise LaneTableError(name, LaneProblem.BAD_PATHS, path)
        paths.append(path)
    return tuple(paths)


def _parse_patterns(name: str, raw: object) -> tuple[str, ...]:
    """Patterns as `matches` reads them: each a repository path with no wildcard, or `**/` and a name pattern."""
    if not isinstance(raw, list):
        raise LaneTableError(name, LaneProblem.BAD_PATTERNS)
    patterns: list[str] = []
    for item in cast("list[object]", raw):
        if not isinstance(item, str) or not item:
            raise LaneTableError(name, LaneProblem.BAD_PATTERNS)
        rest = item.removeprefix(ANYWHERE)
        named = item.startswith(ANYWHERE) and rest and "/" not in rest
        path = PurePosixPath(item)
        plain = not WILDCARDS & set(item) and not path.is_absolute() and ".." not in path.parts
        if not (named or plain):
            raise LaneTableError(name, LaneProblem.BAD_PATTERNS, item)
        patterns.append(item)
    return tuple(patterns)


def _parse_env(name: str, raw: object) -> dict[str, str]:
    if not isinstance(raw, dict):
        raise LaneTableError(name, LaneProblem.BAD_ENV)
    table = cast("dict[object, object]", raw)
    named = all(isinstance(key, str) and ENV_NAME.match(key) for key in table)
    if not named or not all(isinstance(value, str) for value in table.values()):
        raise LaneTableError(name, LaneProblem.BAD_ENV)
    return cast("dict[str, str]", table)


def _check_paths_are_disjoint(lanes: Mapping[str, Lane]) -> None:
    owners = [(path, lane.name) for lane in lanes.values() for path in lane.paths]
    for path, owner in owners:
        for other_path, other_owner in owners:
            if other_owner != owner and (path == other_path or path in other_path.parents):
                raise LaneTableError(other_owner, LaneProblem.SHARED_PATH, other_path)
