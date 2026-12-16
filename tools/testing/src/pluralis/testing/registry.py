"""The assertion registry, `contracts/assertions.toml`, holds every clause a test may claim to be the oracle for.

The registry's full shape is `contracts/assertions.schema.json`, which the contracts lane validates the file against.
This loader checks what the collection hook and the lane runner rely on: the id shape, unique ids, lanes that exist in
the lane table, and the platforms an entry names, which decide where a test must be its oracle.
"""

import re
import sys
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import cast

from pluralis.testing.lanes import REGISTRY_FILE, Lane

ID_SHAPE = re.compile(r"^[A-Z][A-Z0-9]*-[0-9]+$")

# why: the schema's platform names that are operating systems; "any" and "cuda" restrict no operating system
OPERATING_SYSTEMS = frozenset({"linux", "macos", "windows"})
# why: the schema's operating-system names keyed by Python's `sys.platform`
SYSTEM_NAMES = {"linux": "linux", "darwin": "macos", "win32": "windows"}


def host_system() -> str:
    """This host's operating system as the registry names it, or `sys.platform` itself for one the registry does not
    name, which then matches no entry that is limited to named systems."""
    return SYSTEM_NAMES.get(sys.platform, sys.platform)


class RegistryProblem(StrEnum):
    """Why the registry was refused."""

    NOT_A_LIST = "must be a list of [[assertion]] tables"
    NOT_A_TABLE = "is not a table"
    BAD_ID = "has no id of the shape ^[A-Z][A-Z0-9]*-[0-9]+$"
    NO_CLAUSE = "states no clause"
    NO_LANES = "names no lanes"
    UNKNOWN_LANE = "names a lane that tools/lanes.toml lacks"
    BAD_PLATFORMS = "names its platforms as something other than a non-empty list of strings"
    DUPLICATE_ID = "is registered twice"


class RegistryError(ValueError):
    """The registry is malformed. `entry` names the entry (its id, or its position) and `problem` gives the reason."""

    def __init__(self, entry: str, problem: RegistryProblem, detail: object = "") -> None:
        self.entry = entry
        self.problem = problem
        suffix = f": {detail}" if detail else ""
        super().__init__(f"{REGISTRY_FILE}: {entry} {problem.value}{suffix}")


@dataclass(frozen=True, slots=True, kw_only=True)
class Assertion:
    """One registered clause. It records what it states, the lanes where a test must be its oracle, and the
    platforms it holds on."""

    assertion_id: str
    clause: str
    lanes: frozenset[str]
    platforms: frozenset[str] = frozenset({"any"})

    def expected_on(self, system: str) -> bool:
        """Whether a test must be this clause's oracle on a host running `system`. A test must always be the oracle
        when the entry names no operating system, and otherwise only on one it names."""
        named = self.platforms & OPERATING_SYSTEMS
        return not named or system in named


def load_registry(root: Path, lanes: Mapping[str, Lane]) -> dict[str, Assertion]:
    """Read the registry under `root`, keyed by id; a malformed entry raises `RegistryError` naming it."""
    raw = tomllib.loads((root / REGISTRY_FILE).read_text(encoding="utf-8"))
    entries = raw.get("assertion", [])
    if not isinstance(entries, list):
        raise RegistryError("assertion", RegistryProblem.NOT_A_LIST)
    registry: dict[str, Assertion] = {}
    for position, entry in enumerate(cast("list[object]", entries), start=1):
        assertion = _parse_assertion(position, entry, lanes)
        if assertion.assertion_id in registry:
            raise RegistryError(assertion.assertion_id, RegistryProblem.DUPLICATE_ID)
        registry[assertion.assertion_id] = assertion
    return registry


def _parse_assertion(position: int, entry: object, lanes: Mapping[str, Lane]) -> Assertion:
    where = f"entry {position}"
    if not isinstance(entry, dict):
        raise RegistryError(where, RegistryProblem.NOT_A_TABLE)
    table = cast("dict[str, object]", entry)
    assertion_id, clause, raw_lanes = table.get("id"), table.get("clause"), table.get("lanes")
    if not isinstance(assertion_id, str) or not ID_SHAPE.match(assertion_id):
        raise RegistryError(where, RegistryProblem.BAD_ID)
    if not isinstance(clause, str) or not clause:
        raise RegistryError(assertion_id, RegistryProblem.NO_CLAUSE)
    if not isinstance(raw_lanes, list) or not raw_lanes:
        raise RegistryError(assertion_id, RegistryProblem.NO_LANES)
    names: set[str] = set()
    for lane in cast("list[object]", raw_lanes):
        if not isinstance(lane, str) or lane not in lanes:
            raise RegistryError(assertion_id, RegistryProblem.UNKNOWN_LANE, repr(lane))
        names.add(lane)
    raw_platforms = table.get("platforms", ["any"])
    as_written = repr(raw_platforms)
    platforms = cast("list[object]", raw_platforms) if isinstance(raw_platforms, list) else []
    if not platforms or not all(isinstance(platform, str) for platform in platforms):
        raise RegistryError(assertion_id, RegistryProblem.BAD_PLATFORMS, as_written)
    return Assertion(
        assertion_id=assertion_id,
        clause=clause,
        lanes=frozenset(names),
        platforms=frozenset(cast("list[str]", platforms)),
    )
