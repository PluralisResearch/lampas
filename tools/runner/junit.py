"""Reading the JUnit output of pytest and of cargo-nextest gives the test cases, each with the assertion ids it names.

The test kit's plugin writes `nodeid`, `assertion` and `size` properties into every pytest record, in the unit lane a
`gc_pause_s` property with the seconds the cyclic garbage collector paused the test, and under `--shard` a
`collection` property naming the session's collection; a case without them is a module that failed to collect, named
by its path. A Rust test carries its id as its name's prefix
(`golden_4__frames_decode` is GOLDEN-4), so a nextest record yields its id from the name, and a Rust test whose name
carries no id registered for the lane is reported as a failure, as the plugin refuses such a Python test at
collection. From the cases, the runner checks the unit lane's per-test budgets and joins the lane against the registry.
Every id registered for the lane needs at least one passing test in this run.

A Rust case's replay command is the nextest command that ran it, its profile included, narrowed to the one test with
the profile's default filter ignored. That default filter leaves other lanes' binaries out, and nextest intersects an
explicit filter with it, so a replay under another profile selects no test.
"""

import re
import shlex
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from pluralis.testing.registry import Assertion

BUDGET_S = {"unit": 0.1, "model": 2.0}
_MESSAGE_LIMIT = 400
NEXTEST_RUN = "nextest-run"
# why: the registry's id shape, ^[A-Z][A-Z0-9]*-[0-9]+$, lowercased with its hyphen as an underscore
_RUST_ID = re.compile(r"^([a-z][a-z0-9]*)_([0-9]+)$")


@dataclass(frozen=True, slots=True, kw_only=True)
class Case:
    """One test case from a JUnit file; `collection` is its session's collection when it ran in a part of its lane, and
    `gc_pause_s` the seconds of its duration the cyclic garbage collector held the process."""

    nodeid: str
    duration_s: float
    outcome: str
    message: str
    assertion_ids: tuple[str, ...]
    size: str | None
    replay: tuple[str, ...] | None = None
    collection: str | None = None
    gc_pause_s: float = 0.0

    @property
    def own_s(self) -> float:
        """The seconds the test took less the collector's pauses inside it, the time its size budget holds, to the
        microsecond the pauses are recorded at."""
        return round(self.duration_s - self.gc_pause_s, 6)


def read_cases(path: Path, command: Sequence[str]) -> list[Case]:
    """Every test case in a JUnit file, written by pytest or by cargo-nextest; `command` is the step that wrote it."""
    root = ET.parse(path).getroot()  # noqa: S314  # why: the tool wrote this file in this run, so it is trusted
    if root.get("name") == NEXTEST_RUN:
        return [_rust_case(testcase, command) for testcase in root.iter("testcase")]
    return [_case(testcase) for testcase in root.iter("testcase")]


def _outcome(testcase: ET.Element) -> tuple[str, str]:
    for kind in ("failure", "error", "skipped"):
        child = testcase.find(kind)
        if child is not None:
            outcome = {"failure": "failed", "error": "error", "skipped": "skipped"}[kind]
            return outcome, (child.get("message") or child.text or "").strip()[:_MESSAGE_LIMIT]
    return "passed", ""


def _case(testcase: ET.Element) -> Case:
    properties = [(prop.get("name", ""), prop.get("value", "")) for prop in testcase.iter("property")]
    outcome, message = _outcome(testcase)
    return Case(
        nodeid=next((value for key, value in properties if key == "nodeid"), testcase.get("name", "")),
        duration_s=float(testcase.get("time", "0") or 0),
        outcome=outcome,
        message=message,
        assertion_ids=tuple(value for key, value in properties if key == "assertion"),
        size=next((value for key, value in properties if key == "size"), None),
        collection=next((value for key, value in properties if key == "collection"), None),
        gc_pause_s=float(next((value for key, value in properties if key == "gc_pause_s"), "0")),
    )


def rust_assertion_id(test_name: str) -> str | None:
    """The registry id a Rust test's name carries before its double underscore, or None when it carries none."""
    prefix, separator, _ = test_name.rpartition("::")[2].partition("__")
    match = _RUST_ID.match(prefix) if separator else None
    return f"{match[1].upper()}-{match[2]}" if match else None


def _rust_case(testcase: ET.Element, command: Sequence[str]) -> Case:
    binary, name = testcase.get("classname", ""), testcase.get("name", "")
    outcome, message = _outcome(testcase)
    assertion_id = rust_assertion_id(name)
    return Case(
        nodeid=f"{binary} {name}",
        duration_s=float(testcase.get("time", "0") or 0),
        outcome=outcome,
        message=message,
        assertion_ids=(assertion_id,) if assertion_id else (),
        size=None,
        replay=(*command, "--ignore-default-filter", "-E", f"binary_id({binary}) & test(={name})"),
    )


def counts(cases: Iterable[Case]) -> dict[str, int]:
    """The totals by outcome."""
    tally = {"total": 0, "passed": 0, "failed": 0, "error": 0, "skipped": 0}
    for case in cases:
        tally["total"] += 1
        tally[case.outcome] += 1
    return tally


def failures(cases: Iterable[Case], replay_prefix: list[str]) -> list[dict[str, object]]:
    """Each failed or erroring case with its assertion ids, its message and the command that replays it alone."""
    return [
        {
            "nodeid": case.nodeid,
            "assertion_ids": list(case.assertion_ids),
            "message": case.message,
            "replay": shlex.join(case.replay or [*replay_prefix, case.nodeid]),
        }
        for case in cases
        if case.outcome in {"failed", "error"}
    ]


def unregistered(cases: Iterable[Case], registry: Mapping[str, Assertion], lane: str) -> list[dict[str, object]]:
    """Each Rust test whose name carries no id registered for `lane`, as a failure with the command that runs it."""
    return [
        {
            "nodeid": case.nodeid,
            "assertion_ids": list(case.assertion_ids),
            "message": f"the test's name carries no id registered for the {lane} lane, as <id>__<behaviour>",
            "replay": shlex.join(case.replay),
        }
        for case in cases
        if case.replay is not None and not any(lane in registry[i].lanes for i in case.assertion_ids if i in registry)
    ]


def budget_overruns(cases: Iterable[Case]) -> list[dict[str, object]]:
    """Each test whose own time, its duration less the collector's pauses inside it, is longer than its size class
    allows. The budgets are 100 ms for `unit` and 2 s for `model`."""
    return [
        {
            "nodeid": case.nodeid,
            "size": case.size,
            "duration_s": case.duration_s,
            "gc_pause_s": case.gc_pause_s,
            "budget_s": BUDGET_S[case.size],
        }
        for case in cases
        if case.size in BUDGET_S and case.own_s > BUDGET_S[case.size]
    ]


def missing_oracles(cases: Iterable[Case], registry: Mapping[str, Assertion], lane: str, system: str) -> list[str]:
    """The ids registered for `lane` and expected on a host running `system` that no passing test in this run names."""
    covered = {assertion_id for case in cases if case.outcome == "passed" for assertion_id in case.assertion_ids}
    return sorted(
        assertion_id
        for assertion_id, entry in registry.items()
        if lane in entry.lanes and entry.expected_on(system) and assertion_id not in covered
    )
