"""The steps of each lane, and how a step's exit code becomes its outcome.

Python gate tools run from the workspace environment, the interpreter running this runner; cargo, its subcommands and
actionlint come from PATH. A missing executable is an infrastructure error, since the step did not judge the code. A
step that outlives its bound is a failure, since a hang is a defect. The ring lane runs in two steps, which are its
quick tests and its slow ones. The slow ones serve whole sessions or run a reference over the whole context (the `slow`
marker) under a bound per test sized from their measured times, and a nightly run (`--nightly`) gives the slow step the
nightly sizes and bounds that fit them. The netns lane runs only on Linux, as root or with sudo that asks for no
password: it builds the release probe command (`probe_build.BUILD`), then runs the namespace suite against it, which
keeps its reports under the run's out folder. The gpu lane runs only where torch sees a CUDA device (`unrunnable` says
why it cannot run elsewhere). It starts with its facts step, which prints `GPU COMMIT <hash>` and records the device
and the toolchain in `<out>/gpu-facts.json`, and then runs its tests one at a time on the one device; the test kit's
plugin gives those tests the lane's `env`, cuBLAS's fixed workspace. A profiled run (`--profile`) adds the profile's
three steps after the tests (`pluralis.testing.profiling`): Nsight Compute over the engine's kernels, Nsight Systems
over a served sequence, and their summary. Each gets the run's id, so the summary takes only the records this run
wrote. A profile step the box refuses (no performance counters, a tool not installed) exits with that outcome's own
status, which the step reports as an infrastructure error naming the outcome, never as a pass. A run given a checkpoint
folder (`--checkpoint-folder`) adds the checkpoint step after the tests and before the profile. It runs the gpu lane's
tests marked `checkpoint`, which load a model's real checkpoint from that folder, with their own JUnit file and a bound
that covers loading and comparing every stage of the checkpoint, and each failure's replay keeps the folder.
"""

import json
import os
import secrets
import shlex
import shutil
import subprocess
import sys
import time
import tomllib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import probe_build
from gate import MANIFEST, WORKSPACE
from pluralis.cli import nsight
from pluralis.testing.lanes import Lane
from result import StepResult

STEP_BOUND_S = 1800
# why: the slow step's tests serve whole sessions or run a reference over the whole context, under coverage on two
# CPUs; DIST-1's point-mass case took 88.3 s on GitHub's 2-CPU runner and up to 118.6 s on the 2-CPU Linux mirror
# while other jobs shared its host, and MODEL-3's taps case in V4 Flash's formats 108.2 s on the runner, close to
# pytest's default of 120 s per test, so the slow step's bound is three times the slowest
SLOW_TEST_BOUND_S = 360
# why: the slowest nightly test, DIST-2 at temperature 0.25, took 764 s and 1,171 s on two of GitHub's 2-CPU hosts,
# 1.33 and 1.51 times each host's quick step, by what the other worker runs beside it. The slowest host measured ran
# the quick step in 1,162 s, 2.02 times the fastest, so there the case can take 1.51 times that, about 1,750 s, and
# 2,400 s holds that 1.37 times
NIGHTLY_TEST_BOUND_S = 2400
# why: the runner serves the slow step's tests two at a time. Its 94 tests took 3,557 s on a host that ran the quick
# step in 778 s, about 5,310 s scaled to the slowest host's 1,162 s. A hung test adds at most its whole 2,400 s to
# its worker, about 7,710 s in all, so at 8,400 s a hang ends at its own test's bound, before the step's
NIGHTLY_STEP_BOUND_S = 8400
NIGHTLY_LANES = frozenset({"ring"})
GPU = "gpu"
NETNS = "netns"
NO_NETWORK_NAMESPACES = "not run: network namespaces need Linux"
NO_ROOT = "not run: network namespaces need root, or sudo that asks for no password"
# why: what the namespace suite runs: root's tools through sudo, setpriv to drop to the user, and the route tool's
# traceroute; one missing is an infrastructure error, since the suite would fail on the host, not on the code
NETNS_TOOLS = ("ip", "sysctl", "nft", "conntrack", "wg", "setpriv", "traceroute")
# why: the variable the netns lane's env names for its reports' folder (tools/lanes.toml, pluralis.testing.netns's
# RECORDS_ENV); the plugin keeps a value the caller set, so the step's folder under the run's --out-dir wins
NETNS_RECORDS = "NETNS_RECORDS"
PROFILE_LANES = frozenset({GPU})
CHECKPOINT_LANES = frozenset({GPU})
CHECKPOINT_MARKER = "checkpoint"
PROFILE = "pluralis.testing.profiling"
INFRASTRUCTURE_ERROR = "infrastructure_error"
NO_CUDA_DEVICE = "not run: no CUDA device"
# why: the gpu lane's tests compile DeepSeek's tilelang kernels at their first call (KERNEL-1) and serve whole sessions
# through three processes on the GPU (RING-1). A cold tilelang cache compiles each kernel for tens of seconds, so 30
# minutes a test stops a hang without stopping a slow first compile, and two hours is the step bound
GPU_TEST_BOUND_S = 1800
GPU_STEP_BOUND_S = 7200
# why: the checkpoint step outlives its one long test, which sets up every stage of the folder's model in turn under a
# bound the test kit derives from the model's stage count (`stage_memory.checkpoint_bound_s`), by ten minutes
CHECKPOINT_STEP_MARGIN_S = 600
# why: Nsight Compute replays about 35 kernels some tens of passes each, and each tool's run is bounded inside its
# step too (pluralis.cli.nsight), so the step outlives its tool's bound by the export and the parse
PROFILE_STEP_BOUND_S = 2400
# why: torch.cuda.is_available() is true only for a CUDA build of torch with a device the process can see, so a CPU
# build, a host without a GPU and CUDA_VISIBLE_DEVICES="" all read as no device
CUDA_PROBE = "import sys, torch; sys.exit(0 if torch.cuda.is_available() else 1)"
NO_TESTS_COLLECTED = 5
PYTEST_OUTCOMES = {0: "pass", 1: "fail", 2: "fail", 3: "infrastructure_error", 4: "fail", 5: "fail"}
INSTALLS = {"actionlint": "brew install actionlint"}
HARD_CHECKS = (
    "try_budget",
    "comment_prefixes",
    "product_name",
    "em_dash",
    "sentinels",
    "file_size",
    "package_deps",
    "catches",
)
NEEDS_AST_GREP = frozenset({"comment_prefixes", "catches"})


@dataclass(frozen=True, slots=True, kw_only=True)
class Step:
    """One command of a lane: `junit` is the JUnit file a pytest step writes, `requires` the executables it needs, each
    missing one with its `fix` line from `INSTALLS`, `replay` the flags of its command that a replay of one of its
    tests keeps, so the test runs as it ran here, and `outcomes` the exit statuses its command gives a named outcome
    other than a failure, each with its status and message."""

    name: str
    group: str
    command: tuple[str, ...]
    env: Mapping[str, str] = field(default_factory=dict[str, str])
    report_only: bool = False
    pytest: bool = False
    empty_is_pass: bool = False
    junit: Path | None = None
    requires: tuple[str, ...] = ()
    cwd: str = "."
    bound_s: int = STEP_BOUND_S
    replay: tuple[str, ...] = ()
    outcomes: Mapping[int, tuple[str, str]] = field(default_factory=dict[int, tuple[str, str]])


@dataclass(frozen=True, slots=True, kw_only=True)
class Context:
    """What every lane's plan needs: where the repository is, where results go, the seed, the coverage switch, the
    switch that makes the unit lane's budgets report only, the nightly switch, the profile switch, the folder of a real
    checkpoint for the checkpoint step, the part of the lane's tests a CI job runs (K of N, `--shard`), and the run's
    id, which the profile's records carry."""

    root: Path
    out_dir: Path
    seed: int
    coverage: bool
    report_budgets: bool = False
    nightly: bool = False
    profile: bool = False
    checkpoint_folder: Path | None = None
    shard: tuple[int, int] | None = None
    run_id: str = field(default_factory=lambda: secrets.token_hex(8))


def run(step: Step, root: Path) -> StepResult:
    """Run one step to completion or to its bound, streaming its output, and classify the exit code."""
    base = StepResult(
        name=step.name, group=step.group, command=list(step.command), status="pass", report_only=step.report_only
    )
    if step.junit is not None:
        # why: a JUnit file left by an earlier run would be read as this run's evidence if the tool died before writing
        # it or never started
        step.junit.unlink(missing_ok=True)
    missing = [tool for tool in step.requires if find_tool(tool) is None]
    if missing:
        base.status, base.message = INFRASTRUCTURE_ERROR, f"not run: no {' or '.join(missing)} on PATH; install it"
        print(base.message, *(f"fix {INSTALLS[tool]}" for tool in missing if tool in INSTALLS), sep="\n", flush=True)
        return base
    print(f"\n== {step.name}: {shlex.join(step.command)}", flush=True)
    started = time.monotonic()
    try:  # boundary: a hung tool is stopped at the step's bound and reported as a failure, never waited on forever
        completed = subprocess.run(
            step.command, cwd=root / step.cwd, env={**os.environ, **step.env}, timeout=step.bound_s, check=False
        )
    except subprocess.TimeoutExpired:
        base.status, base.message = "fail", f"exceeded its bound of {step.bound_s} s"
        return base
    base.exit_code = completed.returncode
    base.duration_s = round(time.monotonic() - started, 3)
    base.status = _outcome(step, completed.returncode)
    if completed.returncode in step.outcomes:
        base.status, base.message = step.outcomes[completed.returncode]
    elif base.status != "pass":
        base.message = f"exit {completed.returncode}"
    return base


def find_tool(name: str) -> str | None:
    """An executable from the workspace environment first (ruff, ast-grep), else from PATH (cargo, actionlint)."""
    pinned = Path(sys.executable).parent / name
    return str(pinned) if pinned.is_file() else shutil.which(name)


def _outcome(step: Step, exit_code: int) -> str:
    if step.pytest and exit_code == NO_TESTS_COLLECTED and step.empty_is_pass:
        return "pass"
    if step.pytest:
        return PYTEST_OUTCOMES.get(exit_code, "infrastructure_error")
    return "pass" if exit_code == 0 else "fail"


def plan(lane: Lane, context: Context) -> list[Step]:
    """Every step of an implemented lane, in order."""
    planners = {
        "unit": _unit,
        "contracts": _contracts,
        "fuzz": _fuzz,
        "lint": _lint,
        "rust": _rust,
        "network": _network,
        "ring": _ring,
        NETNS: _netns,
        "clis": _clis,
        GPU: _gpu,
    }
    return planners[lane.name](context)


def unrunnable(lane: Lane) -> str | None:
    """Why a supported lane cannot run on this machine, or None when it can. The netns lane needs Linux's network
    namespaces and root to build them, its own or through sudo that asks for no password, and the gpu lane a CUDA
    device that torch, in the workspace environment, can see."""
    if lane.name == NETNS:
        if sys.platform != "linux":
            return NO_NETWORK_NAMESPACES
        return None if os.geteuid() == 0 or _sudo_asks_nothing() else NO_ROOT
    if lane.name != GPU:
        return None
    probe = subprocess.run((sys.executable, "-c", CUDA_PROBE), check=False)
    return None if probe.returncode == 0 else NO_CUDA_DEVICE


def _sudo_asks_nothing() -> bool:
    """Whether sudo runs a command as root here without asking for a password, as the namespace suite's calls do."""
    if shutil.which("sudo") is None:
        return False
    return subprocess.run(("sudo", "-n", "true"), capture_output=True, check=False).returncode == 0


def pytest_command(context: Context, *args: str) -> tuple[str, ...]:
    """A pytest invocation from the workspace environment with this run's seed, and its part of the lane's tests when
    the run has one."""
    part = () if context.shard is None else (f"--shard={context.shard[0]}/{context.shard[1]}",)
    return (sys.executable, "-m", "pytest", f"--randomly-seed={context.seed}", *part, *args)


def _coverage(context: Context, *, append: bool) -> tuple[str, ...]:
    """The pytest-cov flags under --coverage. The unit lane's first step starts the data, and every later measured
    step, the contracts, network and ring lanes' included, appends to it. A step writes the data and no report: CI's
    coverage job writes the one report diff-cover reads, from every test job's data."""
    if not context.coverage:
        return ()
    # why: pytest-cov writes a terminal report unless given an empty one, and every report analyses each file of the
    # measured packages, run or not
    flags = ("--cov", "--cov-report=")
    return (*flags, "--cov-append") if append else flags


def _unit(context: Context) -> list[Step]:
    parallel, serial = context.out_dir / "unit.xml", context.out_dir / "unit-serial.xml"
    not_serial, only_serial = ("-m", "not serial"), ("-m", "serial")
    return [
        Step(
            name="pytest",
            group="pytest",
            command=pytest_command(context, *not_serial, f"--junitxml={parallel}", *_coverage(context, append=False)),
            pytest=True,
            junit=parallel,
            replay=not_serial,
        ),
        Step(
            name="serial",
            group="pytest",
            command=pytest_command(
                context, *only_serial, "-n", "0", f"--junitxml={serial}", *_coverage(context, append=True)
            ),
            pytest=True,
            empty_is_pass=True,
            junit=serial,
            replay=only_serial,
        ),
    ]


def _contracts(context: Context) -> list[Step]:
    junit = context.out_dir / "contracts.xml"
    command = pytest_command(context, "--run-contracts", f"--junitxml={junit}", *_coverage(context, append=True))
    return [Step(name="pytest", group="pytest", command=command, pytest=True, junit=junit)]


def _clis(context: Context) -> list[Step]:
    junit = context.out_dir / "clis.xml"
    command = pytest_command(context, "--run-clis", f"--junitxml={junit}")
    return [Step(name="pytest", group="pytest", command=command, pytest=True, junit=junit)]


def _fuzz(context: Context) -> list[Step]:
    junit = context.out_dir / "fuzz.xml"
    command = pytest_command(context, "--run-fuzz", f"--junitxml={junit}")
    return [
        Step(name="pytest", group="pytest", command=command, pytest=True, junit=junit),
        Step(
            name="nextest",
            group="nextest",
            command=_cargo("nextest run", "--workspace", "--locked", "--profile", "fuzz"),
            junit=nextest_junit(context, "fuzz"),
            requires=("cargo", "cargo-nextest"),
        ),
    ]


def _lint(context: Context) -> list[Step]:
    python, bin_dir = sys.executable, Path(sys.executable).parent
    steps = [
        Step(name="format", group="ruff", command=(python, "-m", "ruff", "format", "--check", "--diff", ".")),
        Step(name="ruff", group="ruff", command=(python, "-m", "ruff", "check", ".")),
    ]
    steps += [
        Step(
            name=check.replace("_", "-"),
            group="hard-checks",
            command=(python, f"tools/lint/{check}.py"),
            requires=("ast-grep",) if check in NEEDS_AST_GREP else (),
        )
        for check in HARD_CHECKS
    ]
    steps += [
        Step(
            name="actionlint",
            group="workflows",
            # why: with shellcheck and pyflakes off, actionlint's verdict doesn't depend on what else is on PATH
            command=("actionlint", "-shellcheck=", "-pyflakes="),
            requires=("actionlint",),
        ),
        Step(
            name="zizmor",
            group="workflows",
            # why: offline needs no GitHub token and reads only the files, so the gate is deterministic
            command=(str(bin_dir / "zizmor"), "--offline", ".github/workflows"),
            requires=("zizmor",),
        ),
    ]
    steps.append(
        Step(name="imports", group="imports", command=(str(bin_dir / "lint-imports"),), env=import_path(context.root))
    )
    steps += [
        Step(
            name=f"deptry:{member}",
            group="deptry",
            command=(python, "-m", "deptry", "."),
            cwd=member,
        )
        for member in workspace_members(context.root)
    ]
    steps.append(
        Step(name="typecheck", group="typecheck", command=(python, "-m", "pyright", *strict_zone(context.root)))
    )
    steps.append(
        Step(name="typecheck-full", group="typecheck-full", command=(python, "-m", "pyright"), report_only=True)
    )
    junit = context.out_dir / "lint.xml"
    steps.append(
        Step(
            name="proofs",
            group="proofs",
            command=pytest_command(context, "--run-lint", f"--junitxml={junit}"),
            pytest=True,
            junit=junit,
        )
    )
    return steps


def _cargo(subcommand: str, *arguments: str) -> tuple[str, ...]:
    """cargo's `subcommand`, its words split on spaces, on the workspace's manifest (`gate.MANIFEST`), then
    `arguments`, so the command runs as printed from the repository root."""
    return ("cargo", *subcommand.split(), *MANIFEST, *arguments)


def nextest_junit(context: Context, profile: str) -> Path:
    """Where cargo-nextest writes a profile's JUnit file, under `<target dir>/nextest/<profile>/junit.xml`."""
    target = Path(os.environ.get("CARGO_TARGET_DIR", context.root / WORKSPACE / "target"))
    return target / "nextest" / profile / "junit.xml"


def _rust(context: Context) -> list[Step]:
    locked = "--locked"
    return [
        Step(name="fmt", group="fmt", command=_cargo("fmt", "--all", "--", "--check"), requires=("cargo",)),
        Step(
            name="clippy",
            group="clippy",
            command=_cargo("clippy", "--workspace", "--all-targets", "--all-features", locked, "--", "-D", "warnings"),
            requires=("cargo",),
        ),
        Step(
            name="nextest",
            group="nextest",
            command=_cargo("nextest run", "--workspace", "--all-features", locked, "--profile", "ci"),
            junit=nextest_junit(context, "ci"),
            requires=("cargo", "cargo-nextest"),
        ),
        Step(
            name="doctest",
            group="nextest",
            command=_cargo("test", "--doc", "--workspace", locked),
            requires=("cargo",),
        ),
        Step(
            name="doc",
            group="doc",
            command=_cargo("doc", "--workspace", "--no-deps", "--document-private-items", locked),
            env={"RUSTDOCFLAGS": "-D warnings"},
            requires=("cargo",),
        ),
        Step(name="deny", group="deny", command=_cargo("deny", locked, "check"), requires=("cargo", "cargo-deny")),
        Step(
            name="machete",
            group="machete",
            # why: machete reads every manifest under the folders it is given, and node/transport/vendor/ holds
            # upstream's noq-proto package byte for byte (VENDOR-1); our crates are the workspace members and the fuzz
            # crate
            command=("cargo", "machete", "--with-metadata", f"{WORKSPACE}/crates", f"{WORKSPACE}/fuzz"),
            requires=("cargo", "cargo-machete"),
        ),
        Step(name="vet", group="vet", command=_cargo("vet", locked), requires=("cargo", "cargo-vet")),
        Step(
            name="loom",
            group="loom",
            command=_cargo("test", "--package", "pluralis-transport", "--lib", locked),
            # why: tokio reads cfg(loom) for its own model, so the transport's model has its own cfg name, and its
            # own target folder keeps the main build's cache from being rebuilt under other flags
            env={
                "RUSTFLAGS": "--cfg transport_loom",
                "CARGO_TARGET_DIR": str(context.root / WORKSPACE / "target" / "loom"),
            },
            requires=("cargo",),
        ),
    ]


def _network(context: Context) -> list[Step]:
    junit = context.out_dir / "network.xml"
    return [
        Step(
            name="nextest",
            group="nextest",
            command=_cargo("nextest run", "--workspace", "--locked", "--profile", "network"),
            junit=nextest_junit(context, "network"),
            requires=("cargo", "cargo-nextest"),
        ),
        Step(
            name="pytest",
            group="pytest",
            command=pytest_command(context, "--run-network", f"--junitxml={junit}", *_coverage(context, append=True)),
            pytest=True,
            junit=junit,
        ),
    ]


def _ring(context: Context) -> list[Step]:
    """The quick tests, then the slow ones under their own bound per test; a nightly run gives the slow step
    `--nightly` and the bounds of its sizes. A replay of a slow test keeps the slow step's flags."""
    quick, slow = context.out_dir / "ring.xml", context.out_dir / "ring-slow.xml"
    sized = (
        ("--nightly", f"--timeout={NIGHTLY_TEST_BOUND_S}") if context.nightly else (f"--timeout={SLOW_TEST_BOUND_S}",)
    )
    not_slow, only_slow = ("-m", "not slow"), ("-m", "slow")
    return [
        Step(
            name="pytest",
            group="pytest",
            command=pytest_command(
                context, "--run-ring", *not_slow, f"--junitxml={quick}", *_coverage(context, append=True)
            ),
            pytest=True,
            junit=quick,
            replay=not_slow,
        ),
        Step(
            name="slow",
            group="slow",
            command=pytest_command(
                context, "--run-ring", *only_slow, *sized, f"--junitxml={slow}", *_coverage(context, append=True)
            ),
            pytest=True,
            junit=slow,
            bound_s=NIGHTLY_STEP_BOUND_S if context.nightly else STEP_BOUND_S,
            replay=(*only_slow, *sized),
        ),
    ]


# why: the transport's network suite, whose TLS cases on a shaped path the namespace suite runs by its binary
NETWORK_SUITE = ("cargo", "test", *MANIFEST, "--locked", "-p", "pluralis-transport", "--test", "network", "--no-run")


def _netns(context: Context) -> list[Step]:
    """The release probe command and the transport's network suite, each built for the target CARGO_BUILD_TARGET
    names when it names one, then the namespace suite, which runs both and keeps the probe's reports in
    `<out>/netns`."""
    junit = context.out_dir / "netns.xml"
    return [
        Step(name="build", group="build", command=probe_build.BUILD, requires=("cargo",)),
        Step(name="suite", group="build", command=NETWORK_SUITE, requires=("cargo",)),
        Step(
            name="pytest",
            group="pytest",
            command=pytest_command(context, "--run-netns", f"--junitxml={junit}"),
            env={NETNS_RECORDS: str(context.out_dir / NETNS)},
            pytest=True,
            junit=junit,
            requires=NETNS_TOOLS,
        ),
    ]


def _gpu(context: Context) -> list[Step]:
    """The facts of the device and the commit under test, then the gpu lane's tests, one at a time, since they share
    the one device and KERNEL-1 times its kernels on it, then with a checkpoint folder the checkpoint step, then under
    `--profile` the profile's steps. A replay keeps the bound per test."""
    junit = context.out_dir / "gpu.xml"
    bound = (f"--timeout={GPU_TEST_BOUND_S}",)
    checkpoint = [] if context.checkpoint_folder is None else [_checkpoint(context, context.checkpoint_folder)]
    profile = _profile(context) if context.profile else []
    return [
        Step(
            name="facts",
            group="facts",
            command=(sys.executable, "tools/runner/gpu_facts.py", "--out", str(context.out_dir / "gpu-facts.json")),
        ),
        Step(
            name="pytest",
            group="pytest",
            command=pytest_command(context, "--run-gpu", "-n", "0", *bound, f"--junitxml={junit}"),
            pytest=True,
            junit=junit,
            bound_s=GPU_STEP_BOUND_S,
            replay=bound,
        ),
        *checkpoint,
        *profile,
    ]


def _checkpoint(context: Context, folder: Path) -> Step:
    """The gpu lane's tests marked `checkpoint`, on the real checkpoint in `folder`, one at a time; a replay keeps the
    marker expression, the folder and the bound per test."""
    from pluralis.testing.stage_memory import checkpoint_bound_s  # noqa: PLC0415  # why: torch loads only in a run with a folder

    junit = context.out_dir / "gpu-checkpoint.xml"
    test_bound = checkpoint_bound_s(folder)
    kept = ("-m", CHECKPOINT_MARKER, f"--timeout={test_bound}", f"--checkpoint-folder={folder}")
    return Step(
        name="checkpoint",
        group="checkpoint",
        command=pytest_command(context, "--run-gpu", "-n", "0", *kept, f"--junitxml={junit}"),
        pytest=True,
        junit=junit,
        bound_s=test_bound + CHECKPOINT_STEP_MARGIN_S,
        replay=kept,
    )


def _profile(context: Context) -> list[Step]:
    """Nsight Compute over the engine's kernels, Nsight Systems over a served sequence, then their summary; a tool
    step the box refused reports the refusal by name as an infrastructure error."""
    refused = {status: (INFRASTRUCTURE_ERROR, reason.value) for reason, status in nsight.EXIT_STATUS.items()}
    out = ("--out", str(context.out_dir), "--run-id", context.run_id)
    tools = [
        Step(
            name=step,
            group="profile",
            command=(sys.executable, "-m", PROFILE, step, *out),
            outcomes=refused,
            bound_s=PROFILE_STEP_BOUND_S,
        )
        for step in ("kernels", "sequence")
    ]
    return [*tools, Step(name="summary", group="profile", command=(sys.executable, "-m", PROFILE, "summary", *out))]


def workspace_members(root: Path) -> list[str]:
    """The uv workspace members named in the root `pyproject.toml`."""
    workspace = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["tool"]["uv"]["workspace"]
    return [str(member) for member in workspace["members"]]


def import_path(root: Path) -> dict[str, str]:
    """PYTHONPATH naming this tree's member sources first, so import-linter reads the tree it runs in."""
    sources = [str(root / member / "src") for member in workspace_members(root)]
    return {"PYTHONPATH": os.pathsep.join(sources)}


def strict_zone(root: Path) -> list[str]:
    """The paths of pyright's strict zone that exist today, so the blocking run and the config never drift apart."""
    config = json.loads((root / "pyrightconfig.json").read_text(encoding="utf-8"))
    return [path for path in config["strict"] if (root / path).exists()]


def select(steps: Sequence[Step], only: Sequence[str]) -> list[Step]:
    """The steps named in `only`, by step name or group; every step when `only` is empty."""
    return [step for step in steps if not only or step.name in only or step.group in only]
