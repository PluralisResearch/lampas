"""The lane runner, run against a scratch repository. The tests cover its outcomes, exit codes and result records."""

import json
import os
import shlex
import subprocess
import sys
import xml.etree.ElementTree as ET
from collections.abc import Iterable
from pathlib import Path

import jsonschema
import pytest

REPO = Path(__file__).resolve().parents[2]
RUNNER = REPO / "tools" / "runner" / "check.py"
SCHEMA = json.loads((REPO / "tools" / "runner" / "result.schema.json").read_text(encoding="utf-8"))
VALIDATOR = jsonschema.Draft202012Validator(SCHEMA, format_checker=jsonschema.FormatChecker())

LANES = """
[unit]
kind = "pytest"
summary = "the fast lane"

[heavy]
kind = "pytest"
summary = "a lane not built yet"
paths = ["tests/heavy"]
unsupported = "phase 9 adds this lane"

[rust]
kind = "cargo"
summary = "the cargo gates"

[network]
kind = "cargo"
summary = "the suite that opens sockets"
"""

INI = """[pytest]
addopts = -p pluralis.testing.plugin -p no:cacheprovider
markers =
    assertion(id): the registry id
    unit: a unit test
    model: a property
    serial: runs alone
"""


def registry(*ids: str, platform: str = "any") -> str:
    """A registry with one unit-lane clause per id, each limited to `platform`."""
    return "".join(
        f'[[assertion]]\nid = "{i}"\nclause = "a clause for the unit lane"\nlanes = ["unit"]\n'
        f'platforms = ["{platform}"]\n\n'
        for i in ids
    )


def unit_test(name: str, body: str, assertion_id: str = "DEMO-1") -> str:
    """One unit-lane test function."""
    return f'\n@pytest.mark.unit\n@pytest.mark.assertion("{assertion_id}")\ndef {name}():\n    {body}\n'


@pytest.fixture
def lane_repo(scratch):
    """A scratch repository with the lane table, the plugin's ini and an empty registry, ready for tests."""
    scratch.write("tools/lanes.toml", LANES)
    scratch.write("pytest.ini", INI)
    scratch.write("contracts/assertions.toml", registry("DEMO-1"))
    return scratch


def run_lane(repo, lane: str, *flags: str, env: dict[str, str] | None = None) -> tuple[int, dict]:
    """Run the runner on a lane with seed 7 and `flags`; return the exit code and the schema-checked result record."""
    completed = repo.run(sys.executable, str(RUNNER), lane, "--out-dir", "out", "--seed", "7", *flags, env=env)
    record = json.loads((repo.root / "out" / f"{lane}.json").read_text(encoding="utf-8"))
    VALIDATOR.validate(record)
    return completed.returncode, record


@pytest.mark.assertion("RUNNER-1")
def test_a_failing_test_fails_the_lane_and_names_its_replay(lane_repo):
    """A red test must make the lane red with exit 1 and leave a replay command carrying the run's seed; a red run
    that read green, or a failure nobody could replay, would defeat the lane."""
    lane_repo.write(
        "tests/test_demo.py",
        "import pytest\n" + unit_test("test_passes", "pass") + unit_test("test_fails", "assert 1 == 2"),
    )
    code, record = run_lane(lane_repo, "unit")
    assert (code, record["status"]) == (1, "fail")
    [failure] = record["failures"]
    assert (failure["nodeid"], failure["assertion_ids"]) == ("tests/test_demo.py::test_fails", ["DEMO-1"])
    assert "--randomly-seed=7" in failure["replay"]
    assert failure["replay"].endswith("tests/test_demo.py::test_fails")


@pytest.mark.assertion("RUNNER-2")
@pytest.mark.parametrize(
    ("flags", "judged", "timed_again"),
    [
        pytest.param((), (1, "fail", False), True, id="without-coverage-the-overrun-fails-the-lane"),
        pytest.param(("--coverage",), (0, "pass", True), False, id="under-coverage-the-overrun-is-reported"),
        pytest.param(("--report-budgets",), (0, "pass", True), False, id="the-commit-hooks-run-reports-the-overrun"),
    ],
)
def test_a_unit_test_over_its_budget_fails_the_lane_on_a_run_without_coverage(lane_repo, flags, judged, timed_again):
    """A unit test taking 300 ms against its 100 ms budget fails the lane by name on a run without coverage, the commit
    loop the budgets are defined for, once its second timing alone is over again; without the check, slow tests
    creep into it one by one. Under coverage, the CI run, the tracer inflates every duration, so the overrun is
    reported, judges nothing and is not timed again, since a coverage run that failed on it would fail every
    pure-Python test on a 2-CPU runner. The manual `lanes` hook's run, `--report-budgets`, reports it the same way,
    since other work on the laptop slows passing tests past their budgets."""
    lane_repo.write("tests/test_slow.py", "import time\nimport pytest\n" + unit_test("test_sleeps", "time.sleep(0.3)"))
    code, record = run_lane(lane_repo, "unit", *flags)
    [budget] = [step for step in record["steps"] if step["name"] == "budget"]
    assert (code, record["status"], budget["report_only"]) == judged
    assert budget["status"] == "fail"
    [overrun] = record["budget_overruns"]
    assert (overrun["nodeid"], overrun["size"], overrun["budget_s"]) == (
        "tests/test_slow.py::test_sleeps",
        "unit",
        0.1,
    )
    assert overrun["duration_s"] >= 0.3
    assert ((overrun.get("retimed_s") or 0.0) >= 0.3) is timed_again
    assert record["budget_retimed"] == []


PAUSES_ONCE = """import pathlib
import time

import pytest


@pytest.mark.unit
@pytest.mark.assertion("DEMO-1")
def test_pauses_once():
    marker = pathlib.Path("paused-once")
    if not marker.exists():
        marker.write_text("paused")
        time.sleep(0.3)
"""

FAILS_SLOWLY = """import pathlib
import time

import pytest


@pytest.mark.unit
@pytest.mark.assertion("DEMO-1")
def test_fails_slowly():
    runs = pathlib.Path("runs.txt")
    runs.write_text((runs.read_text() if runs.exists() else "") + "run\\n")
    time.sleep(0.3)
    assert False
"""


@pytest.mark.assertion("RUNNER-2")
def test_a_test_slow_only_once_passes_when_timed_again_alone(lane_repo):
    """A unit test the machine paused once, 300 ms in the lane and quick when timed again alone, passes the budget and
    is named among the re-timed; without the second timing a pause of the machine, under load from other programs,
    fails a correct commit at random, and without the record the pause would leave no trace."""
    lane_repo.write("tests/test_pause.py", PAUSES_ONCE)
    code, record = run_lane(lane_repo, "unit")
    [budget] = [step for step in record["steps"] if step["name"] == "budget"]
    assert (code, record["status"], budget["status"], record["budget_overruns"]) == (0, "pass", "pass", [])
    [retimed] = record["budget_retimed"]
    assert retimed["nodeid"] == "tests/test_pause.py::test_pauses_once"
    assert retimed["duration_s"] >= 0.3
    assert retimed["retimed_s"] < 0.1


COLLECTS = """import gc
import time

import pytest

# why: half a million lists the test did not make, so each full pass of the collector takes milliseconds
HEAP = [[] for _ in range(500_000)]


@pytest.mark.unit
@pytest.mark.assertion("DEMO-1")
def test_collects():
    start = time.perf_counter()
    while time.perf_counter() - start < 0.3:
        gc.collect()
"""


@pytest.mark.assertion("RUNNER-2")
def test_a_test_over_its_budget_only_in_garbage_collection_passes_untimed_again(lane_repo):
    """A unit test that spends 300 ms in full passes of the cyclic garbage collector over half a million objects it
    did not make, and almost nothing on its own, passes the budget without a second timing. A full pass costs time in
    proportion to every object the process tracks, so a budget that charged it would fail whichever test tripped one,
    as a commit hook's passes over a worker's imports, 0.04 to 0.35 s, failed stage-memory tests of 0.02 s."""
    lane_repo.write("tests/test_collects.py", COLLECTS)
    code, record = run_lane(lane_repo, "unit")
    [budget] = [step for step in record["steps"] if step["name"] == "budget"]
    [case] = ET.parse(lane_repo.root / "out" / "unit.xml").getroot().iter("testcase")  # noqa: S314  # why: the run's own report
    assert float(case.get("time", "0")) >= 0.3
    assert (code, budget["status"], record["budget_overruns"], record["budget_retimed"]) == (0, "pass", [], [])


@pytest.mark.assertion("RUNNER-2")
def test_a_failing_test_over_its_budget_runs_once(lane_repo):
    """A failing unit test that is also over its budget runs exactly once and keeps its first timing. A second timing
    that ran every overrun again would re-run failures, which the testing rules forbid (no retry, ever)."""
    lane_repo.write("tests/test_fails.py", FAILS_SLOWLY)
    code, record = run_lane(lane_repo, "unit")
    assert (code, record["status"]) == (1, "fail")
    assert (lane_repo.root / "runs.txt").read_text() == "run\n"
    [overrun] = record["budget_overruns"]
    assert (overrun["nodeid"], overrun["retimed_s"]) == ("tests/test_fails.py::test_fails_slowly", None)


@pytest.mark.assertion("RUNNER-3")
def test_a_registered_id_without_a_passing_test_fails_the_lane(lane_repo):
    """DEMO-2 is registered for the unit lane and no test names it; the lane must fail and name it, or a clause would
    read as covered with no oracle behind it."""
    lane_repo.write("contracts/assertions.toml", registry("DEMO-1", "DEMO-2"))
    lane_repo.write("tests/test_demo.py", "import pytest\n" + unit_test("test_passes", "pass"))
    code, record = run_lane(lane_repo, "unit")
    assert (code, record["status"], record["missing_oracles"]) == (1, "fail", ["DEMO-2"])


# why: the registry schema's names for the operating systems the lanes run on, keyed by Python's `sys.platform`
SYSTEMS = {"linux": "linux", "darwin": "macos", "win32": "windows"}


@pytest.mark.assertion("RUNNER-8")
@pytest.mark.parametrize(
    ("here", "outcome"),
    [(False, (0, "pass", [])), (True, (1, "fail", ["DEMO-2"]))],
    ids=["registered for another operating system", "registered for this operating system"],
)
def test_an_id_is_expected_only_on_the_platforms_its_entry_names(lane_repo, here, outcome):
    """DEMO-2 has no test. Registered only for another operating system it must not fail the lane, or a Linux-only
    oracle would fail every macOS run; registered for this one it must, or the platform field would hide a missing
    oracle."""
    system = SYSTEMS[sys.platform]
    platform = system if here else ("linux" if system == "windows" else "windows")
    lane_repo.write("contracts/assertions.toml", registry("DEMO-1") + registry("DEMO-2", platform=platform))
    lane_repo.write("tests/test_demo.py", "import pytest\n" + unit_test("test_passes", "pass"))
    code, record = run_lane(lane_repo, "unit")
    assert (code, record["status"], record["missing_oracles"]) == outcome


@pytest.mark.assertion("RUNNER-4")
def test_an_unsupported_lane_exits_4_and_names_its_phase(lane_repo):
    """An unbuilt lane reports unsupported with the phase that adds it; reading it as a pass would hide a missing
    gate."""
    code, record = run_lane(lane_repo, "heavy")
    assert (code, record["status"], record["reason"]) == (4, "unsupported", "phase 9 adds this lane")


@pytest.mark.assertion("RUNNER-5")
@pytest.mark.parametrize(
    ("lane", "only", "fixes"),
    [
        pytest.param("rust", [], [], id="no-cargo"),
        pytest.param("lint", ["--only", "actionlint"], ["actionlint"], id="no-actionlint-prints-its-install"),
    ],
)
def test_a_missing_tool_is_an_infrastructure_error(lane_repo, tmp_path, lane, only, fixes):
    """With no cargo, or no actionlint, on PATH the lane did not judge the code. It exits 3, never a pass and never a
    failure blamed on the code, and a step that knows how its tool is installed prints that command as a `fix` line,
    without which the user has nothing to copy."""
    lane_repo.write("tools/lanes.toml", LANES + '[lint]\nkind = "lint"\nsummary = "the static gates"\n')
    lane_repo.write("pyproject.toml", "[tool.uv.workspace]\nmembers = []\n")
    lane_repo.write("pyrightconfig.json", '{"strict": []}\n')
    empty = tmp_path / "empty-path"
    empty.mkdir()
    run = lane_repo.run(sys.executable, str(RUNNER), lane, "--out-dir", "out", *only, env={"PATH": str(empty)})
    record = json.loads((lane_repo.root / "out" / f"{lane}.json").read_text(encoding="utf-8"))
    assert (run.returncode, record["status"]) == (3, "infrastructure_error")
    assert {step["status"] for step in record["steps"]} == {"infrastructure_error"}
    assert [line.split()[-1] for line in run.stdout.splitlines() if line.startswith("fix ")] == fixes


# why: the lane runner finds the workspace at node/transport (tools/runner/gate.py, WORKSPACE), so each scratch crate
# sits there
SCRATCH_MANIFEST = ("--manifest-path", "node/transport/Cargo.toml")
RUST_TESTS = """
#[cfg(test)]
#[expect(non_snake_case, reason = "the assertion id leads each test name")]
mod tests {
    #[test]
    fn demo_1__a_registered_test_passes() {}

    #[test]
    fn a_test_whose_name_names_no_clause() {}
}
"""


@pytest.mark.assertion("RUNNER-6")
def test_the_rust_lane_joins_nextest_names_against_the_registry(lane_repo):
    """`demo_1__...` counts as DEMO-1; a Rust test naming no clause and DEMO-2, registered for the rust lane with no
    test, both fail the lane by name. Without the join, a Rust test could claim nothing and a Rust clause could go
    untested while the lane reads green."""
    lane_repo.write(
        "contracts/assertions.toml",
        "".join(
            f'[[assertion]]\nid = "{i}"\nclause = "a clause for the rust lane"\nlanes = ["rust"]\n\n'
            for i in ("DEMO-1", "DEMO-2")
        ),
    )
    lane_repo.write("node/transport/Cargo.toml", '[package]\nname = "demo"\nversion = "0.1.0"\nedition = "2024"\n')
    lane_repo.write("node/transport/src/lib.rs", "//! A crate with two tests." + RUST_TESTS)
    lane_repo.write(
        "node/transport/.config/nextest.toml",
        '[profile.ci]\nfail-fast = false\n\n[profile.ci.junit]\npath = "junit.xml"\n',
    )
    assert lane_repo.run("cargo", "generate-lockfile", "--offline", *SCRATCH_MANIFEST).returncode == 0
    completed = lane_repo.run(sys.executable, str(RUNNER), "rust", "--only", "nextest", "--out-dir", "out")
    record = json.loads((lane_repo.root / "out" / "rust.json").read_text(encoding="utf-8"))
    VALIDATOR.validate(record)
    assert (completed.returncode, record["status"], record["missing_oracles"]) == (1, "fail", ["DEMO-2"])
    [unnamed] = record["failures"]
    assert unnamed["nodeid"] == "demo tests::a_test_whose_name_names_no_clause"
    assert unnamed["replay"].startswith("cargo nextest run")
    assert record["tests"]["passed"] == 2


NETWORK_SUITE = """//! The suite that opens sockets, which every profile but the network one leaves out.
#![expect(non_snake_case, reason = "the assertion id leads each test name")]

#[test]
fn demo_1__the_peer_answers() {
    assert_eq!(1, 2, "the peer never answers");
}

#[test]
fn demo_1__the_peer_listens() {}
"""
NEXTEST_PROFILES = """[profile.default]
default-filter = "not binary_id(demo::network)"

[profile.network]
fail-fast = false
default-filter = "binary_id(demo::network)"

[profile.network.junit]
path = "junit.xml"
"""


@pytest.mark.assertion("RUNNER-7")
def test_a_rust_failure_replays_under_the_profile_that_ran_it(lane_repo):
    """The default profile leaves the network binary out and nextest intersects a replay's filter with it, so a replay
    without the lane's profile and --ignore-default-filter selects no test; the replay of the failed network test must
    run that one test again and fail again."""
    lane_repo.write(
        "contracts/assertions.toml",
        '[[assertion]]\nid = "DEMO-1"\nclause = "a clause for the network lane"\nlanes = ["network"]\n',
    )
    lane_repo.write("node/transport/Cargo.toml", '[package]\nname = "demo"\nversion = "0.1.0"\nedition = "2024"\n')
    lane_repo.write("node/transport/src/lib.rs", "//! A crate whose network suite has one failing test.\n")
    lane_repo.write("node/transport/tests/network.rs", NETWORK_SUITE)
    lane_repo.write("node/transport/.config/nextest.toml", NEXTEST_PROFILES)
    assert lane_repo.run("cargo", "generate-lockfile", "--offline", *SCRATCH_MANIFEST).returncode == 0
    lane_repo.run(sys.executable, str(RUNNER), "network", "--only", "nextest", "--out-dir", "out")
    record = json.loads((lane_repo.root / "out" / "network.json").read_text(encoding="utf-8"))
    [failure] = record["failures"]
    replayed = lane_repo.run(*shlex.split(failure["replay"]))
    assert failure["nodeid"] == "demo::network demo_1__the_peer_answers"
    assert (replayed.returncode, "1 test run: 0 passed, 1 failed" in replayed.stderr) == (100, True), replayed.stderr


RING_LANES = """
[unit]
kind = "pytest"
summary = "the fast lane"

[ring]
kind = "pytest"
summary = "the lane of whole rings"
paths = ["tests/ring"]
"""
RING_REGISTRY = "".join(
    f'[[assertion]]\nid = "{i}"\nclause = "a clause for the ring lane"\nlanes = ["ring"]\n\n'
    for i in ("DEMO-1", "DEMO-2")
)
RING_TESTS = """import pytest
from pathlib import Path


def seen(kind, nightly):
    with Path("seen.txt").open("a", encoding="utf-8") as record:
        record.write(f"{kind} {nightly}\\n")


@pytest.mark.assertion("DEMO-1")
def test_quick(nightly):
    seen("quick", nightly)


@pytest.mark.slow
@pytest.mark.assertion("DEMO-2")
def test_slow(nightly):
    seen("slow", nightly)
"""


def timeout_s(words: Iterable[str]) -> int:
    """The per-test bound that pytest-timeout applies is the value of the last `--timeout=` among the words."""
    return [int(word.partition("=")[2]) for word in words if word.startswith("--timeout=")][-1]


@pytest.mark.assertion("RUNNER-9")
def test_the_ring_lane_runs_its_slow_tests_in_a_step_that_a_nightly_run_sizes(lane_repo):
    """The ring lane runs its quick and its slow tests in two steps, each test once, and a nightly run gives the slow
    step alone the nightly flag and a bound per test above the repository's default; a lane without nightly sizes
    refuses the flag. A slow test run twice or never, a nightly run that serves pull-request sizes or stops its tests
    at the default bound, or a flag another lane ignores, fails."""
    lane_repo.write("tools/lanes.toml", RING_LANES)
    lane_repo.write("pytest.ini", INI + "    slow: a test of its lane's slow step\n")
    lane_repo.write("contracts/assertions.toml", RING_REGISTRY)
    lane_repo.write("tests/ring/test_demo.py", RING_TESTS)
    seen = lane_repo.root / "seen.txt"
    code, _ = run_lane(lane_repo, "ring")
    plain = sorted(seen.read_text(encoding="utf-8").splitlines())
    seen.unlink()
    nightly_code, record = run_lane(lane_repo, "ring", "--nightly")
    sized = sorted(seen.read_text(encoding="utf-8").splitlines())
    refused = lane_repo.run(sys.executable, str(RUNNER), "unit", "--nightly", "--out-dir", "out")
    quick, slow = (step["command"] for step in record["steps"][:2])
    assert (code, nightly_code, refused.returncode) == (0, 0, 64)
    assert (plain, sized) == (["quick False", "slow False"], ["quick False", "slow True"])
    assert [step["name"] for step in record["steps"]] == ["pytest", "slow", "registry"]
    assert ("--nightly" in quick, "--nightly" in slow) == (False, True)
    assert timeout_s(slow) > timeout_s((REPO / "pytest.ini").read_text(encoding="utf-8").split())


# why: a scratch default bound of 1 s a test, so each test below, sleeping 1.5 s, runs past it
ONE_SECOND_INI = INI.replace("-p no:cacheprovider", "-p no:cacheprovider --timeout=1")
RING_PAST_THE_DEFAULT = """import time

import pytest


@pytest.mark.assertion("DEMO-1")
def test_quick_past_the_default_bound():
    time.sleep(1.5)


@pytest.mark.slow
@pytest.mark.assertion("DEMO-2")
def test_slow_past_the_default_bound():
    time.sleep(1.5)
"""


@pytest.mark.assertion("RUNNER-9")
def test_a_slow_ring_test_outlives_the_default_bound_that_stops_a_quick_one(lane_repo):
    """In a pull-request run the slow step's tests run under their own bound per test, so a whole-session test that
    outlives the repository's default bound passes, while a quick test past the default still fails. A slow step left
    at the default stops whole-session tests whenever a runner is slow, as DIST-1 was stopped at 120 s on a shared
    2-CPU host."""
    lane_repo.write("tools/lanes.toml", RING_LANES)
    lane_repo.write("pytest.ini", ONE_SECOND_INI + "    slow: a test of its lane's slow step\n")
    lane_repo.write("contracts/assertions.toml", RING_REGISTRY)
    lane_repo.write("tests/ring/test_demo.py", RING_PAST_THE_DEFAULT)
    code, record = run_lane(lane_repo, "ring")
    [failure] = record["failures"]
    assert (code, failure["nodeid"]) == (1, "tests/ring/test_demo.py::test_quick_past_the_default_bound")
    assert [(step["name"], step["status"]) for step in record["steps"][:2]] == [("pytest", "fail"), ("slow", "pass")]


RING_NIGHTLY_FAILURE = """import pytest


@pytest.mark.assertion("DEMO-1")
def test_quick():
    pass


@pytest.mark.slow
@pytest.mark.assertion("DEMO-2")
def test_slow_at_nightly_sizes(nightly):
    assert not nightly
"""


@pytest.mark.assertion("RUNNER-10")
def test_a_failure_of_the_nightly_run_names_a_replay_at_the_nightly_sizes(lane_repo):
    """A slow test that fails only at the nightly sizes fails the nightly run, and the replay it names keeps the
    nightly flag and the slow step's bound per test, so running the replay fails again; a replay at the pull-request
    sizes and the default bound passes and hides the failure."""
    lane_repo.write("tools/lanes.toml", RING_LANES)
    lane_repo.write("pytest.ini", INI + "    slow: a test of its lane's slow step\n")
    lane_repo.write("contracts/assertions.toml", RING_REGISTRY)
    lane_repo.write("tests/ring/test_demo.py", RING_NIGHTLY_FAILURE)
    code, record = run_lane(lane_repo, "ring", "--nightly")
    [failure] = record["failures"]
    replay = shlex.split(failure["replay"])
    replayed = lane_repo.run(sys.executable, "-m", *replay[replay.index("pytest") :])
    assert (code, failure["nodeid"]) == (1, "tests/ring/test_demo.py::test_slow_at_nightly_sizes")
    assert "--nightly" in replay
    assert timeout_s(replay) == timeout_s(record["steps"][1]["command"])
    assert replayed.returncode == 1


@pytest.mark.assertion("RUNNER-11")
def test_the_gpu_lane_without_a_cuda_device_runs_nothing_and_reports_unsupported(tmp_path):
    """With every CUDA device hidden, the real gpu lane runs no step and reports unsupported, "not run: no CUDA
    device", with exit 4. A lane that ran its GPU tests on a machine without a GPU would fail for no defect, and one
    that read a run of nothing as a pass would let a pull request claim the gpu lane it never ran."""
    hidden = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
    completed = subprocess.run(
        [sys.executable, str(RUNNER), "gpu", "--out-dir", str(tmp_path)],
        cwd=REPO,
        env=hidden,
        capture_output=True,
        text=True,
        check=False,
    )
    record = json.loads((tmp_path / "gpu.json").read_text(encoding="utf-8"))
    VALIDATOR.validate(record)
    assert (completed.returncode, record["status"], record["reason"]) == (4, "unsupported", "not run: no CUDA device")
    assert record["steps"] == []


LANE_ENV = RING_LANES.replace(
    'paths = ["tests/ring"]', 'paths = ["tests/ring"]\nenv = { LANE_DEMO = "from-the-table" }'
)
RECORDS_LANE_ENV = """import os
from pathlib import Path

import pytest


@pytest.mark.assertion("DEMO-1")
def test_quick():
    Path("seen.txt").write_text(os.environ.get("LANE_DEMO", "unset"), encoding="utf-8")


@pytest.mark.slow
@pytest.mark.assertion("DEMO-2")
def test_slow():
    pass
"""


@pytest.mark.assertion("RUNNER-12")
def test_a_lanes_env_reaches_its_tests_through_the_runner_and_a_replay(lane_repo):
    """A lane's env from the table is set for its tests by the runner and by a replay command that runs pytest alone,
    and a value the caller set already is kept. The gpu lane's cuBLAS workspace missing from a replay would turn a
    replayed failure into torch's refusal of cuBLAS, and an override of the caller's value would hide what ran."""
    lane_repo.write("tools/lanes.toml", LANE_ENV)
    lane_repo.write("pytest.ini", INI + "    slow: a test of its lane's slow step\n")
    lane_repo.write("contracts/assertions.toml", RING_REGISTRY)
    lane_repo.write("tests/ring/test_demo.py", RECORDS_LANE_ENV)
    seen = lane_repo.root / "seen.txt"
    run_lane(lane_repo, "ring")
    by_runner = seen.read_text(encoding="utf-8")
    lane_repo.run(sys.executable, "-m", "pytest", "--run-ring", "tests/ring/test_demo.py::test_quick")
    by_replay = seen.read_text(encoding="utf-8")
    run_lane(lane_repo, "ring", env={**os.environ, "LANE_DEMO": "from-the-caller"})
    by_caller = seen.read_text(encoding="utf-8")
    assert (by_runner, by_replay, by_caller) == ("from-the-table", "from-the-table", "from-the-caller")


# why: a unit-lane test that records the measuring headroom its run names and fails, so the runner prints its replay
RECORDS_HEADROOM = """from pathlib import Path

import pytest


@pytest.mark.unit
@pytest.mark.assertion("DEMO-1")
def test_fails_with_its_headroom(measure_headroom_bytes):
    Path("seen.txt").write_text(str(measure_headroom_bytes), encoding="utf-8")
    assert False
"""


@pytest.mark.assertion("RUNNER-17")
def test_a_failures_replay_keeps_the_options_its_run_took_from_pytest_addopts(lane_repo):
    """A failure in a run whose pytest options came through PYTEST_ADDOPTS, a measuring run's headroom here and a
    marker expression, prints a replay that runs the test as its step did where PYTEST_ADDOPTS is unset: with the same
    headroom, 123 bytes, and with the step's own marker expression, `not serial`, which overrode `serial` in the step.
    A replay that dropped the headroom would hold a measuring test to its card's row instead, which on a card no run
    measured refuses before the failure it was to replay, and one that kept `serial` alone deselected the failure."""
    lane_repo.write("tests/test_demo.py", RECORDS_HEADROOM)
    addopts = {"PYTEST_ADDOPTS": "-m serial --measure-headroom-bytes=123"}
    code, record = run_lane(lane_repo, "unit", env={**os.environ, **addopts})
    (failure,) = record["failures"]
    replay = shlex.split(str(failure["replay"]))
    (lane_repo.root / "seen.txt").unlink()
    unset = {name: value for name, value in os.environ.items() if name != "PYTEST_ADDOPTS"}

    lane_repo.run(sys.executable, "-m", *replay[replay.index("pytest") :], env=unset)

    assert (code, (lane_repo.root / "seen.txt").read_text(encoding="utf-8")) == (1, "123")


FACTS = REPO / "tools" / "runner" / "gpu_facts.py"


def facts_run(repo, out: Path) -> tuple[int, list[str], dict]:
    """The facts step run in `repo`, returning its exit status, its GPU COMMIT lines and the facts it wrote."""
    completed = repo.run(sys.executable, str(FACTS), "--out", str(out))
    lines = [line for line in completed.stdout.splitlines() if line.startswith("GPU COMMIT")]
    return completed.returncode, lines, json.loads(out.read_text(encoding="utf-8"))


@pytest.mark.assertion("RUNNER-13")
def test_the_facts_step_names_a_commit_only_for_a_tree_that_is_that_commit(scratch, tmp_path):
    """GPU COMMIT names the commit only when the working tree is exactly it. A changed tracked file or a new untracked
    one ran too, so the line would name code that did not run, and the step exits 1 instead, which fails the lane."""
    scratch.write("module.py", "VALUE = 1\n")
    scratch.run("git", "add", "module.py")
    scratch.run("git", "-c", "user.name=test", "-c", "user.email=test@example.com", "commit", "-q", "-m", "one")
    commit = scratch.run("git", "rev-parse", "HEAD").stdout.strip()
    clean = facts_run(scratch, tmp_path / "clean.json")
    scratch.write("module.py", "VALUE = 2\n")
    changed = facts_run(scratch, tmp_path / "changed.json")
    scratch.run("git", "checkout", "--", "module.py")
    scratch.write("new_module.py", "VALUE = 3\n")
    untracked = facts_run(scratch, tmp_path / "untracked.json")
    assert clean[:2] == (0, [f"GPU COMMIT {commit}"])
    assert (clean[2]["commit"], clean[2]["clean"]) == (commit, True)
    assert [(code, lines, facts["clean"]) for code, lines, facts in (changed, untracked)] == [(1, [], False)] * 2


# why: a stand-in for cargo-nextest's run, so a test can say whether the nextest step writes its JUnit file, without a
# build: it copies STAND_IN_REPORT, when the test names one, to where nextest writes the ci profile's JUnit file
STAND_IN_CARGO = """#!/bin/sh
set -eu
if [ -n "${STAND_IN_REPORT:-}" ]; then
  mkdir -p "$CARGO_TARGET_DIR/nextest/ci"
  cp "$STAND_IN_REPORT" "$CARGO_TARGET_DIR/nextest/ci/junit.xml"
fi
"""


def nextest_report(*names: str) -> str:
    """A JUnit file in cargo-nextest's shape holding one passing test of the `demo` binary per name."""
    cases = "".join(f'<testcase name="{name}" classname="demo" time="0.001"/>' for name in names)
    suite = f'<testsuite name="demo">{cases}</testsuite>'
    return f'<?xml version="1.0"?>\n<testsuites name="nextest-run">{suite}</testsuites>\n'


@pytest.mark.assertion("RUNNER-18")
def test_a_cargo_step_is_judged_on_the_junit_file_it_wrote_in_this_run_and_never_an_older_one(lane_repo, tmp_path):
    """A run whose nextest step never started, or passed without writing its JUnit file, would otherwise be judged on
    the file an earlier run left, or pass with its tests unchecked against the registry. The first run passes on its
    report; the second, with no cargo-nextest on PATH, reads no tests; the third, whose step passes and writes nothing,
    is an infrastructure error naming the file that isn't there."""
    full, bare = tmp_path / "bin", tmp_path / "bin-without-nextest"
    for folder, tools in ((full, ("cargo", "cargo-nextest")), (bare, ("cargo",))):
        folder.mkdir()
        for tool in tools:
            (folder / tool).write_text(STAND_IN_CARGO if tool == "cargo" else "#!/bin/sh\n", encoding="utf-8")
            (folder / tool).chmod(0o755)
    target = lane_repo.root / "target"

    def environment(tools: Path, **settings: str) -> dict[str, str]:
        path = os.pathsep.join([str(tools), "/usr/bin", "/bin"])
        return {**os.environ, "PATH": path, "CARGO_TARGET_DIR": str(target), **settings}

    lane_repo.write(
        "contracts/assertions.toml",
        '[[assertion]]\nid = "DEMO-1"\nclause = "a clause for the rust lane"\nlanes = ["rust"]\n',
    )
    report = lane_repo.root / lane_repo.write("report.xml", nextest_report("demo_1__passes"))
    nextest = ("rust", "--only", "nextest")
    runs = [
        run_lane(lane_repo, *nextest, env=environment(full, STAND_IN_REPORT=str(report))),
        run_lane(lane_repo, *nextest, env=environment(bare)),
        run_lane(lane_repo, *nextest, env=environment(full)),
    ]
    assert [(code, record["status"], (record["tests"] or {}).get("passed")) for code, record in runs] == [
        (0, "pass", 1),
        (3, "infrastructure_error", None),
        (3, "infrastructure_error", None),
    ]
    last = runs[2][1]["steps"][-1]
    junit = target / "nextest" / "ci" / "junit.xml"
    assert (last["name"], last["message"]) == ("junit", f"a step passed and its JUnit file isn't there: {junit}")


SPLIT = {
    "tests/test_a.py": unit_test("test_a1", "pass") + unit_test("test_a2", "pass"),
    "tests/test_b.py": unit_test("test_b1", "pass", "DEMO-2"),
    "tests/test_c.py": unit_test("test_c1", "pass", "DEMO-3"),
}


@pytest.fixture
def split_repo(lane_repo):
    """The scratch repository with three modules, a.py with two tests and b.py and c.py with one each, each module the
    only oracle of its id, and no recorded seconds, so every test counts the same."""
    lane_repo.write("contracts/assertions.toml", registry("DEMO-1", "DEMO-2", "DEMO-3"))
    for path, tests in SPLIT.items():
        lane_repo.write(path, "import pytest\n" + tests)
    return lane_repo


def run_part(repo, index: int) -> tuple[int, dict]:
    """Run part `index` of 2 of the unit lane into parts/<index>; the exit code and the schema-checked record."""
    folder = f"parts/{index}"
    shard = ("--shard", f"{index}/2")
    completed = repo.run(sys.executable, str(RUNNER), "unit", "--out-dir", folder, "--seed", "7", *shard)
    record = json.loads((repo.root / folder / "unit.json").read_text(encoding="utf-8"))
    VALIDATOR.validate(record)
    return completed.returncode, record


def run_merge(repo, *folders: str) -> tuple[int, dict]:
    """Merge the unit lane's parts in `folders` into out/; the exit code and the schema-checked record."""
    completed = repo.run(sys.executable, str(RUNNER), "unit", "--out-dir", "out", "--merge", *folders)
    record = json.loads((repo.root / "out" / "unit.json").read_text(encoding="utf-8"))
    VALIDATOR.validate(record)
    return completed.returncode, record


def ran(repo, index: int) -> set[str]:
    """The node ids part `index` ran, from its JUnit file."""
    root = ET.parse(repo.root / f"parts/{index}" / "unit.xml").getroot()  # noqa: S314  # why: the run's own report
    return {str(prop.get("value")) for prop in root.iter("property") if prop.get("name") == "nodeid"}


@pytest.mark.assertion("RUNNER-19")
def test_a_lane_run_in_two_parts_runs_each_test_once_and_merges_into_one_lanes_result(split_repo):
    """CI runs a lane as parts, one job each. Each part runs whole modules, a.py's two tests in part 1 and b.py and
    c.py in part 2 (two seconds' worth each, by hand), and passes though the other part holds some of the lane's ids;
    the merge of both folders passes with all four tests counted once and the registry joined over both, and notes the
    four tests the split had no recorded seconds for, which it counted at the mean. A split that
    dropped a test would leave it untested, one that put a module in two parts would set up its fixtures twice, and a
    part joined against the whole registry would fail every split run."""
    parts = [run_part(split_repo, index) for index in (1, 2)]
    code, merged = run_merge(split_repo, "parts/1", "parts/2")
    assert [(code, record["part"], record["status"]) for code, record in parts] == [
        (0, "1/2", "pass"),
        (0, "2/2", "pass"),
    ]
    assert [ran(split_repo, 1), ran(split_repo, 2)] == [
        {"tests/test_a.py::test_a1", "tests/test_a.py::test_a2"},
        {"tests/test_b.py::test_b1", "tests/test_c.py::test_c1"},
    ]
    assert (code, merged["status"], merged["tests"]["total"], merged["tests"]["passed"]) == (0, "pass", 4, 4)
    assert [step["name"] for step in merged["steps"]] == ["parts", "pytest", "serial", "registry", "durations"]
    assert merged["steps"][-1]["message"].startswith("4 tests have no recorded seconds")


def _as_planted(repo) -> None:
    """Leave the repository as the fixture wrote it."""


def _failing(repo) -> None:
    """Make c.py's test fail, so part 2 fails."""
    repo.write("tests/test_c.py", "import pytest\n" + unit_test("test_c1", "assert 1 == 2", "DEMO-3"))


def _unowned(repo) -> None:
    """Register DEMO-4, which no test names."""
    repo.write("contracts/assertions.toml", registry("DEMO-1", "DEMO-2", "DEMO-3", "DEMO-4"))


def _dropped(repo) -> None:
    """Remove c.py's test from part 2's report, as a split that lost a test would leave it."""
    path = repo.root / "parts/2" / "unit.xml"
    tree = ET.parse(path)  # noqa: S314  # why: the run's own report
    for suite in tree.getroot().iter("testsuite"):
        for case in [case for case in suite.iter("testcase") if case.get("name") == "test_c1"]:
            suite.remove(case)
    tree.write(path)


@pytest.mark.assertion("RUNNER-20")
@pytest.mark.parametrize(
    ("before", "after", "folders", "step", "message"),
    [
        pytest.param(_as_planted, _as_planted, ("parts/1",), "parts", "parts ['2/2'] are missing", id="missing-part"),
        pytest.param(
            _as_planted,
            _as_planted,
            ("parts/1", "parts/1", "parts/2"),
            "parts",
            "parts ['1/2'] appear more than once",
            id="part-given-twice",
        ),
        pytest.param(_failing, _as_planted, ("parts/1", "parts/2"), "parts", "part 2/2 ended fail", id="failed-part"),
        pytest.param(
            _as_planted,
            _dropped,
            ("parts/1", "parts/2"),
            "pytest",
            "the parts ran 3 of the 4 tests collected",
            id="dropped-test",
        ),
        pytest.param(
            _unowned,
            _as_planted,
            ("parts/1", "parts/2"),
            "registry",
            "1 registered ids without a passing test",
            id="id-without-a-test",
        ),
    ],
)
def test_the_merge_fails_a_split_that_misses_a_part_or_a_test_or_an_id(
    split_repo, before, after, folders, step, message
):
    """The merge is the lane's verdict in CI, so it fails on what one run of the whole lane would fail on and on what
    only a split can get wrong: a part not given, a part given twice, a part that failed, a test that a part collected
    and no part reported, and a registered id no part's test names. Passing any of them would merge a lane that never
    ran in full."""
    before(split_repo)
    run_part(split_repo, 1)
    run_part(split_repo, 2)
    after(split_repo)
    code, merged = run_merge(split_repo, *folders)
    [named] = [entry for entry in merged["steps"] if entry["name"] == step]
    assert (code, merged["status"], named["status"]) == (1, "fail", "fail")
    assert message in named["message"]
