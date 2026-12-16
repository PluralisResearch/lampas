"""The CI jobs as they run. Each job has every tool its lanes need, the nightly jobs start on a fresh runner, the
nightly ring job's time limit outlasts its lane's bounds, every job's time limit holds its longest run on the slowest
host, and the test jobs' lanes, run with --coverage in each job's order, leave the data the coverage job adds up into
the report its diff-cover step reads.

A job's lanes are its `tools/check <lane> [--only STEP]...` commands, matrix and env values filled in. What a lane
needs is what the runner's own plan says (`tools/runner/steps.py`). What a job has is what it installs. The tools
are those of the locked environment after `uv sync`, cargo after `rustup toolchain install`, each tool
`taiki-e/install-action` names, and each release binary a step extracts into a folder it adds to `$GITHUB_PATH`. The
nightly jobs' shell steps run as GitHub runs them on a run that has not failed, with recording stand-ins for rustup,
cargo and uv, each noting the paths its arguments or its step's environment name that are missing when it starts;
`uv run` goes on to the real uv, so the copy's own lane runner runs its lane.
A test job's measured lanes are the `tools/check <lane> --coverage` commands its matrix entry runs: a step runs when it
has no condition, `always()`, or `matrix.<key>` for a key the entry sets. Each job keeps its coverage data under the
name the coverage job adds up, uploads it, and the coverage job downloads every job's data, combines it and writes the
Cobertura report diff-cover reads, failing a pull request whose changed lines in it are under 80% covered. The proof
runs each entry as a fresh runner would, one test of each measured lane through every step that adds to the data, the
network lane's Python suite included and its Rust suite left out, and the ring lane's two steps in each part each
collecting one test without running it, since its slow step serves whole sessions for minutes on a 2-CPU runner; then
the coverage job's combining step."""

import ast
import itertools
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from collections.abc import Iterator
from datetime import UTC, date, datetime, timedelta
from pathlib import Path, PurePosixPath

import pytest
import yaml

from pluralis.testing.lanes import load_lanes

REPO = Path(__file__).resolve().parents[2]
WORKFLOWS = REPO / ".github" / "workflows"
BIN = Path(sys.executable).parent
MATRIX = re.compile(r"\$\{\{\s*matrix\.(\w+)\s*\}\}")
# why: the two forms of step condition the test jobs use on their matrix; the step runs where the entry sets the key,
# and with `!cancelled() && ` also after an earlier step failed
MATRIX_KEY = re.compile(r"(?:!cancelled\(\) && )?matrix\.(\w+)")
VARIABLE = re.compile(r"\$\{(\w+)\}|\$(\w+)")
DATED_NIGHTLY = re.compile(r"nightly-(\d{4}-\d{2}-\d{2})")
# why: the commands each Debian package a job installs puts on the PATH, for the packages the lanes' steps need; a
# package the table doesn't name adds no tool, so a step that needs a new one fails here until its package is named
APT_COMMANDS = {
    "iproute2": {"ip"},
    "procps": {"sysctl"},
    "util-linux": {"setpriv"},
    "nftables": {"nft"},
    "conntrack": {"conntrack"},
    "traceroute": {"traceroute"},
    "wireguard-tools": {"wg"},
}
# why: an apt-get install's arguments run to the end of its command, its redirection or its next command
APT_INSTALL = re.compile(r"apt-get install ([^\n>|&;]*)")
# why: the members a release archive's extraction names, which a step that adds their folder to `$GITHUB_PATH` puts on
# the PATH of every later step
TAR_MEMBERS = re.compile(r"tar -x\w* \S+ -C \S+ ([^\n>|&;]*)")
# why: the expression GitHub replaces with the runner's temporary folder before a step starts
RUNNER_TEMP_EXPRESSION = re.compile(r"\$\{\{\s*runner\.temp\s*\}\}")
# why: the supply-chain rule for every pin, a release at least 14 days old, so others meet a broken nightly first
MINIMUM_AGE = timedelta(days=14)
# why: the runner's plan is the one statement of what each lane runs and needs; tools/runner is a folder of scripts,
# not a package, so the plan is read in a child process that puts it on the path
PLAN = """
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path("tools/runner").resolve()))
import steps
from pluralis.testing.lanes import load_lanes
root = Path.cwd()
context = steps.Context(root=root, out_dir=root / "out", seed=1, coverage=False)
lanes = load_lanes(root)
needs = []
for lane, only in json.load(sys.stdin):
    planned = [] if lanes[lane].unsupported else steps.select(steps.plan(lanes[lane], context), only)
    needs.append(sorted({tool for step in planned for tool in step.requires}))
print(json.dumps(needs))
"""
# why: the bound of each step a lane runs at its nightly sizes, from the same plan, read the same way
NIGHTLY_BOUNDS = """
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path("tools/runner").resolve()))
import steps
from pluralis.testing.lanes import load_lanes
root = Path.cwd()
context = steps.Context(root=root, out_dir=root / "out", seed=1, coverage=False, nightly=True)
print(json.dumps([step.bound_s for step in steps.plan(load_lanes(root)[sys.argv[1]], context)]))
"""
# why: the nightly ring job's time outside its lane: checkout through `uv sync`, which builds the transport bridge,
# took 3 m 55 s and 5 m 21 s on two of GitHub's 2-CPU hosts, and the steps after the lane under 20 s, so 10 minutes,
# about 1.8 times the slower host's 5 m 41 s
NIGHTLY_RING_SETUP_S = 600
# why: GitHub ends a job on its hosted runners at 6 hours, whatever the job's timeout-minutes says
HOSTED_JOB_LIMIT_S = 6 * 3600
# why: each job's longest completed run on GitHub's hosted runners, in seconds, passed or failed in a run nobody
# cancelled, over ci.yml's 700 latest runs and each other workflow's 100 latest or all it has; a called workflow's job
# counts the runs of every workflow that calls it now
LONGEST_RUN_S = {
    ("audit.yml", "pip-audit"): 422,
    # why: its longest run failed when a test hit a 300 s bound, now 600 s, so a pass there takes up to 300 s more
    ("checks.yml", "hard-checks"): 1212 + 300,
    ("ci.yml", "select"): 23,
    ("ci.yml", "gate"): 18,
    ("gpu-setup.yml", "gpu-setup"): 429,
    ("nightly.yml", "decide"): 10,
    ("nightly.yml", "fuzz"): 696,
    ("nightly.yml", "miri"): 187,
    ("nightly.yml", "ring"): 5105,
    ("nightly.yml", "issue"): 4,
    ("pr-title.yml", "title"): 12,
    ("python.yml", "static"): 306,
    ("python.yml", "test"): 1491,
    ("python.yml", "clis"): 270,
    ("python.yml", "coverage"): 210,
    ("rust.yml", "source"): 85,
    ("rust.yml", "build"): 315,
    ("rust.yml", "loom"): 262,
    ("rust.yml", "msrv"): 214,
    ("rust.yml", "netns"): 425,
}
# why: the same 473 tests took 2.02 times as long on the slowest of GitHub's 2-CPU hosts measured as on the fastest
HOST_SPREAD = 2.02
# why: a measured job's limit past three times its need on the slowest host lets a hung step bill that much longer
# than any healthy run, up to GitHub's 6-hour default; 5 minutes is the floor, for a runner's start and checkout
LIMIT_HEADROOM = 3
SHORTEST_LIMIT_S = 5 * 60
# why: the gpu lane needs a CUDA device, which GitHub's hosted runners lack, so `box run` runs it on a rented box, and
# the landing does so for a change the lane covers
RENTED_BOX_LANES = {"gpu"}
STAND_IN = """#!{python}
import json, os, sys
argv = sys.argv[1:]
named = argv + [os.environ[name] for name in os.environ["STAND_IN_PATHS"].split()]
missing = [path for path in named if "/" in path and not os.path.exists(path)]
with open(os.environ["STAND_IN_RECORD"], "a", encoding="utf-8") as record:
    record.write(json.dumps({{"tool": os.path.basename(sys.argv[0]), "argv": argv, "missing": missing}}) + "\\n")
"""
# why: `uv sync` would build the transport bridge into the environment the copy links in, so uv's stand-in records a
# sync and runs nothing; `uv run` is how `tools/check` starts the lane runner, so it goes on to the real uv
UV_STAND_IN = (
    STAND_IN
    + """if argv[:1] == ["run"]:
    os.execv({uv!r}, [{uv!r}, *argv])
"""
)
# why: the ring lane's two pytest sessions, each narrowed to one ring file and a name that selects none of its tests,
# so neither serves a ring. One xdist worker keeps the session's start as CI runs it. xdist makes the workers' folders
# inside pytest's temporary root, which is where a root that does not exist stops the session (exit 3).
EMPTY_RING_SESSION = ("-n", "1", "-k", "selects_no_test", "tests/ring/test_one_process.py")
# why: the package each measured lane exists to test. The lines a lane adds to its job's data must show that its tests
# called that package's code. A line inside one of its functions does that, while a file name in the data shows only
# that coverage knew the package, and a module-level line only that something imported it. The transport's Python
# package re-exports the PyO3 bridge and defines no function, so its lines, which run on import, are all it has to
# show.
LANE_PACKAGES = {"contracts": "contracts/src/pluralis/contracts", "network": "node/transport/src/pluralis/transport"}
PLUGIN = "tools/testing/src/pluralis/testing/plugin.py"
# why: the lines a job's coverage data holds as run, as a report of it marks them: the statements of each file that
# ran, less those it missed. A report would also analyse every measured file that never ran. It runs in the copy, where
# the lanes wrote the data, since `relative_files` names a file relative to the working directory both when coverage
# writes the data and when it reads it back.
RAN = """
import json, sys
import coverage
measured = coverage.Coverage()
measured.load()
data = measured.get_data()
ran = []
for name in data.measured_files():
    if data.lines(name):
        _, statements, _, missing, _ = measured.analysis2(name)
        ran += [[name, line] for line in set(statements) - set(missing)]
json.dump(ran, sys.stdout)
"""
# why: the network lane's Rust suite adds no Python coverage and would build the transport again in the copy; the step
# it keeps appends to the data through the same command as the step left out
NARROWED = {"network": ("--only", "pytest")}
# why: each measured lane runs one test of its own, given to every pytest command of the lane through PYTEST_ADDOPTS,
# since the proof is about the commands' coverage flags and the suites in full ran out pytest's 120 s on a 2-CPU
# runner. The contracts test calls the frame decoder and the network test imports the transport's package, which the
# lines they add must show; the unit test calls the engine's draw address, which no later lane's test calls, so a lane
# that drops the data before it loses those lines. Each ring step collects one test of its own without running it. The
# quick step takes the ordered top-k's, and the slow step takes DIST-1's first tokens, since the cheapest slow test
# serves sessions for seconds here, half a minute on a 2-CPU runner. Collecting still runs each step's command with its
# coverage flags, so a step that drops the data before it leaves the data without those lines.
SELECTED = {
    "unit": ("node/engine/tests/test_draw_address.py::test_a_committed_address_gives_its_recorded_draw",),
    "contracts": ("contracts/tests/test_frame.py::test_the_hand_written_frame_decodes_to_the_plan_it_spells",),
    "network": ("node/transport/tests/test_settings.py::test_a_window_override_within_the_production_window_binds",),
    "ring": (
        "--collect-only",
        "tests/ring/test_model_conformance.py::test_tied_scores_are_ordered_by_index_also_at_the_kth_place",
        "tests/ring/test_one_process.py::test_the_first_token_follows_the_row_of_the_prompts_last_position",
    ),
}


def _workflow(name: str) -> dict:
    return yaml.safe_load((WORKFLOWS / name).read_text(encoding="utf-8"))


def _variants(job: dict) -> list[dict[str, str]]:
    """Each matrix entry of a job as its variables, or one empty entry for a job with no matrix."""
    include = job.get("strategy", {}).get("matrix", {}).get("include", [])
    return [{key: str(value) for key, value in entry.items()} for entry in include] or [{}]


def _fill(text: str, matrix: dict[str, str]) -> str:
    """A text with each matrix expression replaced by the entry's value, or by nothing for a key the entry does not
    set, as GitHub reads it."""
    return MATRIX.sub(lambda found: matrix.get(found[1], ""), text)


def _commands(script: str, env: dict[str, str]) -> Iterator[tuple[str, tuple[str, ...]]]:
    """Each `tools/check <lane> <word>...` of a shell script as its lane and the words after it, with its variables
    read from `env`."""
    for line in script.splitlines():
        words = shlex.split(VARIABLE.sub(lambda found: env.get(found[1] or found[2], found[0]), line), comments=True)
        for index, word in enumerate(words[:-1]):
            if word == "tools/check":
                yield words[index + 1], tuple(words[index + 2 :])


def _lane_runs(script: str, env: dict[str, str]) -> Iterator[tuple[str, tuple[str, ...]]]:
    """Each `tools/check <lane> [--only STEP]...` of a shell script, with its variables read from `env`."""
    for lane, after in _commands(script, env):
        yield lane, tuple(value for flag, value in itertools.pairwise(after) if flag == "--only")


def _installed(job: dict, matrix: dict[str, str]) -> set[str]:
    """The tools a job's steps install are the locked environment's after `uv sync`, cargo after rustup, the tools
    install-action names, the commands of the Debian packages an `apt-get install` names, and the members a step
    extracts from a release archive when it adds a folder to `$GITHUB_PATH`."""
    tools: set[str] = set()
    for step in job["steps"]:
        if str(step.get("uses", "")).startswith("taiki-e/install-action@"):
            listed = _fill(step["with"]["tool"], matrix)
            tools |= {item.split("@")[0].strip() for item in listed.split(",") if item.strip()}
        script = step.get("run", "")
        if "uv sync" in script:
            tools |= {path.name for path in BIN.iterdir()}
        if "rustup toolchain install" in script:
            tools.add("cargo")
        for listed in APT_INSTALL.findall(script):
            tools |= set().union(*(APT_COMMANDS.get(package, set()) for package in listed.split()))
        if "$GITHUB_PATH" in script:
            tools |= {member for listed in TAR_MEMBERS.findall(script) for member in listed.split()}
    return tools


def _lane_runs_of_every_job() -> list[tuple[str, set[str], str, tuple[str, ...]]]:
    """(job, the tools it installs, lane, --only steps) for every lane command of every job and matrix entry. A job
    that calls a reusable workflow has no steps of its own; the loop reads the called workflow's jobs in its file."""
    runs = []
    for path in sorted(WORKFLOWS.glob("*.yml")):
        workflow = _workflow(path.name)
        for name, job in workflow["jobs"].items():
            if "uses" in job:
                continue
            for matrix in _variants(job):
                label, installed = f"{path.name} {name} {matrix or ''}".strip(), _installed(job, matrix)
                for step in job["steps"]:
                    variables = {**workflow.get("env", {}), **job.get("env", {}), **step.get("env", {})}
                    env = {key: _fill(str(value), matrix) for key, value in variables.items()}
                    script = _fill(step.get("run", ""), matrix)
                    runs += [(label, installed, *run) for run in _lane_runs(script, env)]
    return runs


def _missing_tools(runs: list[tuple[str, set[str], str, tuple[str, ...]]]) -> dict[str, list[str]]:
    """Per job, the tools its lanes' steps require that the job does not install."""
    queries = json.dumps([[lane, list(only)] for _, _, lane, only in runs])
    planned = subprocess.run(
        [sys.executable, "-c", PLAN], cwd=REPO, input=queries, capture_output=True, text=True, check=True
    )
    missing: dict[str, list[str]] = {}
    for (label, installed, lane, only), needs in zip(runs, json.loads(planned.stdout), strict=True):
        if set(needs) - installed:
            missing[f"{label}: tools/check {shlex.join([lane, *only])}"] = sorted(set(needs) - installed)
    return missing


def _run_shell_steps(job: str, root: Path, scratch: Path) -> list[dict]:
    """Run a nightly job's shell steps under bash, as a fresh runner would on a run that has not failed, with rustup,
    cargo and uv replaced by stand-ins that record their arguments and which paths their arguments or their step's
    environment name are missing; `uv run` goes on to the real uv, so the copy's own lane runner runs its lane, and the
    lane's result file, not the step's exit, tells how the lane went. The records, in order."""
    workflow = _workflow("nightly.yml")
    stand_ins, runner_temp, record = scratch / "stand-ins", scratch / "runner-temp", scratch / "record.jsonl"
    stand_ins.mkdir()
    runner_temp.mkdir()
    record.touch()
    uv = shutil.which("uv")
    assert uv is not None, "uv is not on PATH"
    scripts = {"rustup": STAND_IN.format(python=sys.executable), "cargo": STAND_IN.format(python=sys.executable)}
    scripts["uv"] = UV_STAND_IN.format(python=sys.executable, uv=uv)
    for name, script in scripts.items():
        (stand_ins / name).write_text(script, encoding="utf-8")
        (stand_ins / name).chmod(0o755)
    for step in workflow["jobs"][job]["steps"]:
        if "run" not in step or "failure()" in str(step.get("if", "")):
            continue
        variables = {**workflow.get("env", {}), **workflow["jobs"][job].get("env", {}), **step.get("env", {})}
        values = {key: RUNNER_TEMP_EXPRESSION.sub(str(runner_temp), str(value)) for key, value in variables.items()}
        env = {
            **os.environ,
            **values,
            "PATH": f"{stand_ins}{os.pathsep}{os.environ['PATH']}",
            "RUNNER_TEMP": str(runner_temp),
            "STAND_IN_RECORD": str(record),
            "STAND_IN_PATHS": " ".join(key for key, value in values.items() if os.path.isabs(value)),
        }
        lane = "tools/check" in step["run"]
        subprocess.run(["bash", "--noprofile", "--norc", "-e", "-c", step["run"]], cwd=root, env=env, check=not lane)
    return [json.loads(line) for line in record.read_text(encoding="utf-8").splitlines()]


def _age(toolchain: str) -> timedelta | None:
    """How old a dated nightly is today, or None for any other toolchain name."""
    pinned = DATED_NIGHTLY.fullmatch(toolchain)
    return datetime.now(UTC).date() - date.fromisoformat(pinned[1]) if pinned else None


@pytest.mark.assertion("WORKFLOWS-3")
def test_every_job_installs_every_tool_its_lanes_need():
    """A job without a tool one of its lane's steps requires reports an infrastructure error on a clean runner and
    never judges the code, as the fuzz job did without cargo-nextest; and every lane that runs at all runs in some
    job but the gpu lane, which runs in none, so the check cannot pass by finding no lane commands and no job spends
    its minutes on a lane its runner can only report as not run."""
    runs = _lane_runs_of_every_job()
    assert _missing_tools(runs) == {}
    supported = {name for name, lane in load_lanes(REPO).items() if not lane.unsupported}
    assert {lane for _, _, lane, _ in runs} == supported - RENTED_BOX_LANES


@pytest.mark.assertion("WORKFLOWS-4")
@pytest.mark.parametrize("job", ["fuzz", "miri"])
def test_a_nightly_job_starts_on_a_fresh_runner_with_the_nightly_it_installs(repo_copy, tmp_path, job):
    """On a fresh runner RUNNER_TEMP is empty, and `nightly` names another compiler every day. A corpus directory the
    job never makes stops libFuzzer before it fuzzes, and a floating nightly runs a compiler nobody reviewed. The
    job installs one dated nightly at least 14 days old, runs every cargo command on it, and makes every path a
    command names before the command starts."""
    records = _run_shell_steps(job, repo_copy.root, tmp_path)
    [toolchain] = [record["argv"][2] for record in records if record["tool"] == "rustup"]
    cargo = [record for record in records if record["tool"] == "cargo"]
    age = _age(toolchain)
    assert age is not None, f"{toolchain!r} is not a dated nightly"
    assert age >= MINIMUM_AGE
    assert cargo, "the job runs no cargo command"
    assert [record["argv"][0] for record in cargo] == [f"+{toolchain}"] * len(cargo)
    assert [record["missing"] for record in cargo] == [[]] * len(cargo)


@pytest.mark.assertion("WORKFLOWS-5")
def test_the_nightly_fuzz_run_names_the_gnu_target(repo_copy, tmp_path):
    """A cargo-fuzz built against musl, as `cargo binstall` installs it, builds for the musl target unless told
    otherwise, where AddressSanitizer refuses to build ("sanitizer is incompatible with statically linked libc"); the
    run names the gnu target, which holds whichever build of cargo-fuzz the runner has."""
    [fuzz] = [record for record in _run_shell_steps("fuzz", repo_copy.root, tmp_path) if record["tool"] == "cargo"]
    assert "--target x86_64-unknown-linux-gnu" in shlex.join(fuzz["argv"])


@pytest.mark.assertion("WORKFLOWS-6")
def test_the_nightly_ring_job_makes_pytests_temporary_root_before_the_lane_runs(repo_copy, tmp_path, monkeypatch):
    """pytest makes its own folder inside PYTEST_DEBUG_TEMPROOT but never the root, and RUNNER_TEMP starts empty. A
    root the job never makes stops both of the ring lane's pytest sessions at their start with an internal error,
    exit 3, so the run judges no code, as the nightly run of 2026-10-28 did. The job's own lane runner runs both
    sessions, narrowed to select no test, and each starts and ends with nothing run, exit 5."""
    monkeypatch.setenv("PYTEST_ADDOPTS", shlex.join(EMPTY_RING_SESSION))
    _run_shell_steps("ring", repo_copy.root, tmp_path)
    result = json.loads((repo_copy.root / "out" / "ring.json").read_text(encoding="utf-8"))
    sessions = [step["exit_code"] for step in result["steps"] if step["name"] in {"pytest", "slow"}]
    assert sessions == [pytest.ExitCode.NO_TESTS_COLLECTED] * 2


@pytest.mark.assertion("WORKFLOWS-7")
def test_the_nightly_ring_jobs_time_limit_outlasts_its_setup_and_every_bound_of_its_lane():
    """GitHub stops a job at its time limit and skips the steps that run only on a failure, so a nightly ring job whose
    limit ends before its setup and its lane's step bounds stops a slow run before the lane's own bound does: the run
    keeps no `ring.json`, no seed and no replay commands, and its issue names only a cancelled job. The job runs the
    lane once, with --nightly, and its limit, which GitHub caps at 6 hours on its hosted runners, holds the setup and
    every step bound of that plan."""
    job = _workflow("nightly.yml")["jobs"]["ring"]
    planned = subprocess.run(
        [sys.executable, "-c", NIGHTLY_BOUNDS, "ring"], cwd=REPO, capture_output=True, text=True, check=True
    )
    needed_s = NIGHTLY_RING_SETUP_S + sum(json.loads(planned.stdout))
    assert [run for step in job["steps"] for run in _commands(step.get("run", ""), {})] == [("ring", ("--nightly",))]
    assert needed_s <= job["timeout-minutes"] * 60
    assert needed_s <= HOSTED_JOB_LIMIT_S


def _time_limits() -> dict[tuple[str, str], int | None]:
    """Each job that runs steps, by its workflow's file and its id, with its timeout-minutes or None, from every
    workflow file GitHub runs, `.yml` and `.yaml`. A job that calls a reusable workflow takes no limit; the jobs it
    calls carry theirs."""
    return {
        (path.name, name): job.get("timeout-minutes")
        for path in sorted([*WORKFLOWS.glob("*.yml"), *WORKFLOWS.glob("*.yaml")])
        for name, job in _workflow(path.name)["jobs"].items()
        if "uses" not in job
    }


@pytest.mark.assertion("WORKFLOWS-8")
def test_every_job_stops_at_a_time_limit_that_holds_its_longest_run_on_the_slowest_host():
    """A job with no time limit, or one far past its need, runs until GitHub's 6-hour ceiling when a step hangs, every
    minute of it billed, and a limit under a job's longest run on the slowest host stops a healthy run there as a
    failure. Every job that runs steps has a limit, every measured job is one of them, and each measured job's limit
    holds its longest run times the hosts' spread and stays within three times that, or within 5 minutes."""
    limits = _time_limits()
    assert [job for job, minutes in limits.items() if minutes is None] == []
    assert LONGEST_RUN_S.keys() - limits.keys() == set()
    needs_s = {job: longest_s * HOST_SPREAD for job, longest_s in LONGEST_RUN_S.items()}
    short = {job: limits[job] for job, need_s in needs_s.items() if limits[job] * 60 < need_s}
    ceiling_s = {job: max(SHORTEST_LIMIT_S, LIMIT_HEADROOM * need_s) for job, need_s in needs_s.items()}
    loose = {job: limits[job] for job, top_s in ceiling_s.items() if limits[job] * 60 > top_s}
    assert short == {}
    assert loose == {}


def _measured_runs(job: dict, matrix: dict[str, str]) -> list[tuple[str, tuple[str, ...]]]:
    """The `tools/check <lane> ... --coverage` commands a test job's matrix entry runs, in the job's order, as each
    lane and the words after it, matrix and env values filled in."""
    runs = []
    for step in job["steps"]:
        condition = str(step.get("if", "always()"))
        key = MATRIX_KEY.fullmatch(condition)
        assert key or condition == "always()", f"the proof cannot read the step condition {condition!r}"
        if key and key[1] not in matrix:
            continue
        env = {name: _fill(str(value), matrix) for name, value in step.get("env", {}).items()}
        commands = _commands(_fill(step.get("run", ""), matrix), env)
        runs += [(lane, after) for lane, after in commands if "--coverage" in after]
    return runs


def _step_script(job: dict, marker: str) -> str:
    """The shell script of a job's one step whose script holds `marker`."""
    [script] = [step["run"] for step in job["steps"] if marker in step.get("run", "")]
    return script


def _action_input(job: dict, action: str, name: str, matrix: dict[str, str]) -> str:
    """An input of a job's one step that uses `action`, matrix values filled in."""
    [step] = [step for step in job["steps"] if str(step.get("uses", "")).startswith(f"{action}@")]
    return _fill(str(step["with"][name]), matrix)


def _diff_cover_report(job: dict) -> str:
    """The report a job's diff-cover command reads is its first argument that is not an option."""
    [command] = [line for step in job["steps"] for line in step.get("run", "").splitlines() if "diff-cover" in line]
    words = shlex.split(command)
    return next(word for word in words[words.index("diff-cover") + 1 :] if not word.startswith("-"))


def _in_repository(filename: str) -> str:
    """A file the report names, by its path in this repository, is the longest ending of the name that is a file here.

    The lanes run in a copy whose environment imports the product code from this tree, so coverage names each file
    by where it is, outside the copy's working directory."""
    parts = PurePosixPath(filename.lstrip("/")).parts
    endings = (PurePosixPath(*parts[start:]) for start in range(len(parts)))
    return next((ending.as_posix() for ending in endings if (REPO / ending).is_file()), filename)


def _ran(report: Path) -> set[tuple[str, int]]:
    """Each (file, line) the report marks as run."""
    root = ET.parse(report).getroot()  # noqa: S314  # why: the report is coverage.py's own output from this run
    return {
        (_in_repository(record.attrib["filename"]), int(line.attrib["number"]))
        for record in root.iter("class")
        for line in record.iter("line")
        if int(line.attrib["hits"]) > 0
    }


def _ran_in_data(repo_copy) -> set[tuple[str, int]]:
    """Each (file, line) the copy's coverage data holds as run, as a report of it marks them; none before a lane
    writes the data."""
    completed = repo_copy.run(sys.executable, "-c", RAN)
    assert completed.returncode == 0, completed.stderr
    return {(_in_repository(name), line) for name, line in json.loads(completed.stdout)}


def _import_lines(report: Path, module: str) -> set[tuple[str, int]]:
    """The lines the report lists for a module that run when it is imported: each one outside every function's body,
    which are its imports, its constants and its decorator, `def` and `class` lines."""
    root = ET.parse(report).getroot()  # noqa: S314  # why: the report is coverage.py's own output from this run
    listed = {
        int(line.attrib["number"])
        for record in root.iter("class")
        if _in_repository(record.attrib["filename"]) == module
        for line in record.iter("line")
    }
    bodies = {
        number
        for node in ast.walk(ast.parse((REPO / module).read_text(encoding="utf-8")))
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef)
        for number in range(node.body[0].lineno, (node.end_lineno or node.lineno) + 1)
    }
    return {(module, number) for number in listed - bodies}


def _function_lines(package: str) -> set[tuple[str, int]]:
    """The first line of each statement inside a function of a package, docstrings left out. These are the lines that
    run only when a test calls the function, never when it imports the module."""
    lines: set[tuple[str, int]] = set()
    for module in sorted((REPO / package).rglob("*.py")):
        for node in ast.walk(ast.parse(module.read_text(encoding="utf-8"))):
            if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
                body = node.body[1:] if ast.get_docstring(node) is not None else node.body
                lines |= {(module.relative_to(REPO).as_posix(), statement.lineno) for statement in body}
    return lines


def _called(lines: set[tuple[str, int]], package: str) -> set[tuple[str, int]]:
    """The lines among `lines` that show a test called a package's code are those inside its functions or, for a
    package that defines no function, every line of it."""
    functions = _function_lines(package)
    return lines & functions if functions else {line for line in lines if line[0].startswith(f"{package}/")}


def _bash(repo_copy, script: str) -> None:
    """Run a step's shell script in the copy as GitHub runs it, failing on its first failed command."""
    completed = repo_copy.run("bash", "--noprofile", "--norc", "-e", "-c", script)
    assert completed.returncode == 0, completed.stderr


def _run_entry(
    repo_copy, test: dict, matrix: dict[str, str], runs: list[tuple[str, tuple[str, ...]]], parts: Path
) -> tuple[list[set[str]], list[set[tuple[str, int]]]]:
    """Run one test-job entry in the copy as a fresh runner would: its measured lanes in order, each narrowed to one of
    its tests, then its step that keeps the coverage data, then its upload, as a copy of the files its paths name into
    the folder the coverage job downloads it to, each at the artifact's root as the upload stores the files under out/.
    It returns the statuses of the commands each lane ran, read from its result file, and the run lines of the job's
    coverage data after each lane."""
    (repo_copy.root / ".coverage").unlink(missing_ok=True)
    statuses, ran = [], []
    for lane, after in runs:
        selected = {**os.environ, "PYTEST_ADDOPTS": shlex.join(SELECTED[lane])}
        repo_copy.run(sys.executable, "tools/runner/check.py", lane, *after, *NARROWED.get(lane, ()), env=selected)
        result = json.loads((repo_copy.root / "out" / f"{lane}.json").read_text(encoding="utf-8"))
        # why: the commands are what measured the code; the registry join of a lane run in part, as every lane is
        # here, finds the ids of the tests left out without a passing test by design
        statuses.append({step["status"] for step in result["steps"] if step["command"] is not None})
        ran.append(_ran_in_data(repo_copy))
    _bash(repo_copy, _step_script(test, ".coverage"))
    artifact = parts / _action_input(test, "actions/upload-artifact", "name", matrix)
    artifact.mkdir(parents=True)
    for pattern in _action_input(test, "actions/upload-artifact", "path", matrix).split():
        for path in repo_copy.root.glob(pattern):
            shutil.copy2(path, artifact / path.name)
    shutil.rmtree(repo_copy.root / "out")
    return statuses, ran


def _added(lanes: list[str], ran: list[set[tuple[str, int]]]) -> dict[str, set[tuple[str, int]]]:
    """The run lines each lane added to its job's data, against the data before it."""
    return dict(zip(lanes, (after - before for before, after in itertools.pairwise([set(), *ran])), strict=True))


@pytest.mark.assertion("COVERAGE-1")
# why: it runs every measured lane's commands under coverage, 19 s on a 15-core laptop with two workers a session.
# Actions' 2-core runners have taken 3.3 to 4.6 times its laptop time (median to slowest), up to about 90 s against
# the suite's 120 s, and a slow one took 299 s, so its own bound gives that runner twice its time
@pytest.mark.timeout(600)
def test_the_diff_coverage_step_reads_the_lines_that_every_measured_lane_ran(repo_copy):
    """The diff-coverage step measured nothing. The unit lane's tests import no measured package, so `tools/check unit
    --coverage` wrote no report and the step skipped itself, while the product code is tested in the contracts and
    network lanes; and a test job whose data never reached the coverage job would pass diff-cover on what the others
    ran. Every lane that tests a measured package runs with --coverage in some test job; run as each matrix entry
    runs, each lane narrowed to one of its tests, the network lane to the step that appends and each ring part's two
    steps to collecting their test, each lane's commands pass, no lane drops a line an earlier lane of its job ran,
    and the lines each lane adds to its job's data show that its tests called its package's code. The coverage job's
    combining step, over every job's data where its download puts it, writes the report diff-cover reads, holding
    every line every job ran. The added lines are the oracle, not the final report, since the network lane's tests
    also call the contracts' frame codec. Every session imports the test kit's plugin, and the report marks each of
    its import-time lines run: a plugin loaded with `-p` ran them before pytest-cov started, so they read as never run
    and diff-cover failed any change to them."""
    jobs = _workflow("python.yml")["jobs"]
    test, coverage = jobs["test"], jobs["coverage"]
    parts = repo_copy.root / _action_input(coverage, "actions/download-artifact", "path", {})
    entries = [(matrix, _measured_runs(test, matrix)) for matrix in _variants(test)]
    runs = [_run_entry(repo_copy, test, matrix, measured, parts) for matrix, measured in entries]
    (repo_copy.root / "out").mkdir()
    _bash(repo_copy, _step_script(coverage, "coverage combine"))
    combined = _ran(repo_copy.root / _diff_cover_report(coverage))
    lanes = [[lane for lane, _ in measured] for _, measured in entries]
    added = {
        lane: lines for job, (_, ran) in zip(lanes, runs, strict=True) for lane, lines in _added(job, ran).items()
    }
    assert set(LANE_PACKAGES) <= {lane for job in lanes for lane in job}
    assert [statuses for statuses, _ in runs] == [[{"pass"}] * len(job) for job in lanes]
    assert all(earlier <= later for _, ran in runs for earlier, later in itertools.pairwise(ran))
    assert {lane: bool(_called(added[lane], package)) for lane, package in LANE_PACKAGES.items()} == dict.fromkeys(
        LANE_PACKAGES, True
    )
    assert set().union(*(ran[-1] for _, ran in runs if ran)) <= combined
    imported = _import_lines(repo_copy.root / _diff_cover_report(coverage), PLUGIN)
    assert imported
    assert imported <= combined
