"""The test kit's pytest plugin covers lane selection, the assertion-registry hook and the evidence the lane runner
reads.

The root conftest.py loads it, after pytest-cov starts. A run belongs to one lane, which is the lane of its one
`--run-<lane>` flag, or the unit lane when it has none. Collection takes only that lane's test files
(`tools/lanes.toml`), so a heavy lane's directory is never collected by accident and a lane run never executes the
unit suite. Every collected test names its clause with `@pytest.mark.assertion("ID")`, an id registered in
`contracts/assertions.toml` for the run's lane, and a unit-lane test carries exactly one size marker, `unit` (100
ms) or `model` (2 s). Anything else is a collection error naming each offending test, raised while its module is
collected, so it surfaces the same way with and without xdist. Each test's assertion ids and size go into its JUnit
record as properties, which `tools/check` joins against the registry and the budgets, and in the unit lane so do the
seconds the cyclic garbage collector paused the process inside the test's setup, call and teardown (`gc_pause_s`),
which the budget leaves out: a full pass costs time in proportion to every object the process tracks, the modules it
imported and what earlier tests left, not to the test that happens to trip it. The `golden` fixture comes
from here too (`pluralis.testing.golden`); its `--update-goldens` flag is refused when `CI` is set. The `nightly`
fixture says whether the run carries `--nightly`, the nightly CI job's flag, under which a test with a size runs at
its nightly size (the ring lane's DIST-1 at ten times its pull-request tokens). The run's lane's `env` from the lane
table goes into the process environment before any test runs, each variable the caller has not set already, so the
tests and the processes they start see it whether the runner or a replay command started pytest. The gpu lane's
cuBLAS workspace is one such variable, and cuBLAS is not deterministic without it. A test marked `checkpoint`
names its model (`checkpoint("qwen3.8-27b")`) and loads that model's real checkpoint from the folder a run names with
`--checkpoint-folder`, which the `checkpoint_folder` fixture gives it. A run that names no folder deselects every such
test, so an ordinary run never needs a checkpoint's files, and a run that names one deselects the tests of every model
but the one whose pinned index the folder holds, found by the index's SHA-256 among the engine's pinned checkpoints
(`pluralis.testing.fetch.PINNED`). A folder that holds no pinned index, and a test marked `checkpoint` that names no
model, are usage errors. A run names the stage cut such a test runs with `--stage-cut`, the first layer of each stage
after the first (`--stage-cut=22,46`), which the `stage_cut` fixture gives it, or None for its model's default cut; the
lane runner's steps take it through `PYTEST_ADDOPTS`. A measuring run names with `--measure-headroom-bytes` the
headroom, beyond each stage's weights and state, that its memory tests cap a stage at on a card no run has measured for
its model, which the `measure_headroom_bytes` fixture gives them, or None in a run held to the headroom measured for
its card (`pluralis.engine.plugins.memory`); the CLI's `box` group passes it to the lane runner's steps through
`PYTEST_ADDOPTS`. A run names the whole-model teacher-forcing reference's run folder, its frozen noise floor and the
calibration frozen from the floor's two runs with `--teacher-reference`, `--teacher-floor` and `--teacher-calibration`,
which the `teacher_reference` fixture gives TEACHER-3, and a run that leaves out any of them skips it. A run with
`--shard K/N` keeps part K of the N parts its collected tests split into, after every other deselection, so CI runs
one lane as N jobs (`pluralis.testing.shard`); each test it keeps records the session's collection in its JUnit
record, which the lane runner's merge reads to prove the parts ran each test exactly once.
"""

import argparse
import gc
import os
from collections.abc import Generator
from pathlib import Path, PurePosixPath
from time import time as _wall_clock

import pytest

from pluralis.testing import hypothesis_profiles, shard
from pluralis.testing.golden import UPDATE_FLAG, golden
from pluralis.testing.lanes import UNIT, Lane, LaneTableError, RootNotFoundError, find_root, lane_of, load_lanes
from pluralis.testing.registry import ID_SHAPE, Assertion, RegistryError, load_registry

__all__ = ["checkpoint_folder", "golden", "measure_headroom_bytes", "nightly", "stage_cut", "teacher_reference"]

SIZE_MARKERS = ("unit", "model")
NIGHTLY_FLAG = "--nightly"
CHECKPOINT_FLAG = "--checkpoint-folder"
CHECKPOINT_MARKER = "checkpoint"
STAGE_CUT_FLAG = "--stage-cut"
MEASURE_HEADROOM_FLAG = "--measure-headroom-bytes"
SHARD_FLAG = "--shard"
TEACHER_REFERENCE_FLAG = "--teacher-reference"
TEACHER_FLOOR_FLAG = "--teacher-floor"
TEACHER_CALIBRATION_FLAG = "--teacher-calibration"

_ROOT = pytest.StashKey[Path]()
_LANES = pytest.StashKey[dict[str, Lane]]()
_REGISTRY = pytest.StashKey[dict[str, Assertion]]()
_LANE = pytest.StashKey[str]()
_GC_PAUSES = pytest.StashKey["_GcPauses"]()
_PAUSED_S = pytest.StashKey[float]()


class _GcPauses:
    """The cyclic garbage collector's passes, each as its start and end on `time.time`, the clock pytest stamps a
    test's phases with, read through `gc.callbacks`. Python runs the callbacks around every pass, automatic or asked
    for, on the thread whose allocation tripped it, while every other thread waits. The clock is bound at import, as
    pytest binds its own, so a test that patches `time.time` moves neither."""

    def __init__(self) -> None:
        self._start = 0.0
        self._passes: list[tuple[float, float]] = []

    def __call__(self, phase: str, _info: dict[str, int]) -> None:
        now = _wall_clock()
        if phase == "start":
            self._start = now
        else:
            self._passes.append((self._start, now))

    def within(self, start: float, stop: float) -> float:
        """The seconds of the passes since the last call that overlap `start` to `stop`; every pass is forgotten."""
        paused = sum(min(end, stop) - max(begin, start) for begin, end in self._passes if begin < stop and end > start)
        self._passes.clear()
        return paused


def pytest_addoption(parser: pytest.Parser) -> None:
    """Define one `--run-<lane>` flag for every lane that owns test paths (the unit lane needs none), and the goldens'
    update flag."""
    parser.addoption(
        UPDATE_FLAG, action="store_true", default=False, help="rewrite golden files; refused when CI is set"
    )
    parser.addoption(
        NIGHTLY_FLAG, action="store_true", default=False, help="run each test with a size at its nightly size"
    )
    parser.addoption(
        CHECKPOINT_FLAG,
        type=Path,
        default=None,
        metavar="DIR",
        help="the folder of a model's real checkpoint, which the tests marked checkpoint load; without it they are "
        "deselected",
    )
    parser.addoption(
        STAGE_CUT_FLAG,
        type=stage_starts,
        default=None,
        metavar="LAYER,LAYER",
        help="the first layer of each stage after the first, the stage cut the tests marked checkpoint run; without "
        "it they run their model's default cut",
    )
    parser.addoption(
        MEASURE_HEADROOM_FLAG,
        type=positive_bytes,
        default=None,
        metavar="BYTES",
        help="a measuring run's headroom, the bytes beyond a stage's weights and state its memory tests cap it at on "
        "a card no run has measured for its model; without it they hold each stage to its card's measured headroom",
    )
    parser.addoption(
        TEACHER_REFERENCE_FLAG,
        type=Path,
        default=None,
        metavar="DIR",
        help="the whole-model teacher-forcing reference's run folder, which TEACHER-3 holds the stage oracle to",
    )
    parser.addoption(
        TEACHER_FLOOR_FLAG,
        type=Path,
        default=None,
        metavar="FILE",
        help="the frozen noise floor whose bounds TEACHER-3 holds the reference to",
    )
    parser.addoption(
        TEACHER_CALIBRATION_FLAG,
        type=Path,
        default=None,
        metavar="FILE",
        help="the model check's calibration frozen from the floor's two runs, whose δ TEACHER-3 judges flips by",
    )
    parser.addoption(
        SHARD_FLAG,
        type=shard.parse_part,
        default=None,
        metavar="K/N",
        help="keep only part K of the N parts the collected tests split into, one CI job's share of a lane",
    )
    try:  # boundary: options are defined before pytest can report a usage error; pytest_configure reports this one
        lanes = load_lanes(find_root(Path.cwd()))
    except (RootNotFoundError, LaneTableError):
        return
    group = parser.getgroup("lanes", "lane selection, from tools/lanes.toml")
    for lane in lanes.values():
        if lane.paths:
            group.addoption(f"--run-{lane.name}", action="store_true", default=False, help=f"run the {lane.summary}")


def pytest_configure(config: pytest.Config) -> None:
    """Load the lane table and the registry, and fix the run's lane from its one lane flag."""
    try:  # boundary: a malformed table or registry becomes a usage error that names the entry
        root = find_root(config.rootpath)
        lanes = load_lanes(root)
        registry = load_registry(root, lanes)
    except (RootNotFoundError, LaneTableError, RegistryError) as error:
        raise pytest.UsageError(str(error)) from error
    if config.getoption(UPDATE_FLAG) and os.environ.get("CI"):
        message = f"{UPDATE_FLAG} is a local command; a golden changes only in a reviewed commit, never in CI"
        raise pytest.UsageError(message)
    chosen = [name for name, lane in lanes.items() if lane.paths and config.getoption(f"--run-{name}", default=False)]
    if len(chosen) > 1:
        flags = ", ".join(f"--run-{name}" for name in chosen)
        message = f"one lane per run, got {flags}"
        raise pytest.UsageError(message)
    config.stash[_ROOT] = root
    config.stash[_LANES] = lanes
    config.stash[_REGISTRY] = registry
    config.stash[_LANE] = chosen[0] if chosen else UNIT
    for name, value in lanes[config.stash[_LANE]].env.items():
        os.environ.setdefault(name, value)
    if config.stash[_LANE] == UNIT:
        pauses = config.stash[_GC_PAUSES] = _GcPauses()
        gc.callbacks.append(pauses)
        config.add_cleanup(lambda: gc.callbacks.remove(pauses))


@pytest.fixture(scope="session")
def nightly(request: pytest.FixtureRequest) -> bool:
    """Whether this run is the nightly one, where a test with a size runs at its nightly size."""
    return bool(request.config.getoption(NIGHTLY_FLAG))


def stage_starts(value: str) -> tuple[int, ...]:
    """A `--stage-cut` value, `22,46`, as the first layer of each stage after the first."""
    return tuple(int(start) for start in value.split(","))


@pytest.fixture(scope="session")
def stage_cut(request: pytest.FixtureRequest) -> tuple[int, ...] | None:
    """The stage cut this run names with `--stage-cut`, the first layer of each stage after the first, or None when
    it names none and a test runs its model's default cut."""
    return request.config.getoption(STAGE_CUT_FLAG)


def positive_bytes(value: str) -> int:
    """A `--measure-headroom-bytes` value, a whole number of bytes above zero, refused at parse otherwise: a headroom
    of zero or less leaves no room for the CUDA context, so every stage would be refused once the box is paid for."""
    count = int(value)
    if count <= 0:
        message = f"{value!r} is not a whole number of bytes above zero"
        raise argparse.ArgumentTypeError(message)
    return count


@pytest.fixture(scope="session")
def measure_headroom_bytes(request: pytest.FixtureRequest) -> int | None:
    """The headroom this measuring run names with `--measure-headroom-bytes`, in bytes beyond a stage's weights and
    state, or None in a run held to the headroom measured for its card and model."""
    headroom: int | None = request.config.getoption(MEASURE_HEADROOM_FLAG)
    return headroom


@pytest.fixture(scope="session")
def checkpoint_folder(request: pytest.FixtureRequest) -> Path:
    """The folder of the real checkpoint this run names with `--checkpoint-folder`, made absolute; only a test marked
    `checkpoint` takes it, and a run that names no folder deselects such a test."""
    folder: Path | None = request.config.getoption(CHECKPOINT_FLAG)
    if folder is None:
        message = (
            f"a test that loads a real checkpoint is marked {CHECKPOINT_MARKER} and runs only with {CHECKPOINT_FLAG}"
        )
        raise pytest.UsageError(message)
    return folder.resolve()


@pytest.fixture(scope="session")
def teacher_reference(request: pytest.FixtureRequest) -> tuple[Path, Path, Path]:
    """The whole-model reference's run folder, its frozen noise floor and the calibration frozen from the floor's runs
    this run names with `--teacher-reference`, `--teacher-floor` and `--teacher-calibration`, made absolute; a run that
    leaves out any of them skips the test that takes them."""
    flags = (TEACHER_REFERENCE_FLAG, TEACHER_FLOOR_FLAG, TEACHER_CALIBRATION_FLAG)
    folder, floor, calibration = (request.config.getoption(flag) for flag in flags)
    if folder is None or floor is None or calibration is None:
        pytest.skip(f"the reference's rows are compared only with {', '.join(flags)}")
    return folder.resolve(), floor.resolve(), calibration.resolve()


@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Deselect every test marked `checkpoint` from a run that names no checkpoint folder, and in a run that names one
    every such test of another model than the folder's; then, under `--shard K/N`, every test outside part K. It runs
    after the marker and keyword deselections, so a part is cut from the tests the session would run."""
    marked = [item for item in items if item.get_closest_marker(CHECKPOINT_MARKER) is not None]
    if marked:
        folder: Path | None = config.getoption(CHECKPOINT_FLAG)
        model = None if folder is None else _folder_model(folder)
        _deselect(config, items, [item for item in marked if model is None or _marked_model(item) != model])
    part: tuple[int, int] | None = config.getoption(SHARD_FLAG)
    if part is not None:
        _keep_part(config, items, part)


def _keep_part(config: pytest.Config, items: list[pytest.Item], part: tuple[int, int]) -> None:
    """Deselect the tests outside part K of N, and record the session's collection on each test kept."""
    index, count = part
    nodeids = [item.nodeid for item in items]
    recorded = shard.recorded_seconds(config.stash[_ROOT], config.stash[_LANE])
    kept = shard.split(nodeids, recorded, count)[index - 1]
    collection = shard.collection_tag(nodeids)
    for item in items:
        if shard.module_of(item.nodeid) in kept:
            item.user_properties.append(("collection", collection))
    _deselect(config, items, [item for item in items if shard.module_of(item.nodeid) not in kept])


def _deselect(config: pytest.Config, items: list[pytest.Item], other: list[pytest.Item]) -> None:
    if other:
        config.hook.pytest_deselected(items=other)
        dropped = {item.nodeid for item in other}
        items[:] = [item for item in items if item.nodeid not in dropped]


def _marked_model(item: pytest.Item) -> str:
    """The model a test marked `checkpoint` names; a marker that names no model, or more than one, is a usage
    error."""
    marker = item.get_closest_marker(CHECKPOINT_MARKER)
    names = () if marker is None else marker.args
    if len(names) != 1 or not isinstance(names[0], str):
        message = f"{item.nodeid} is marked {CHECKPOINT_MARKER} and names no one model, as {CHECKPOINT_MARKER}(model)"
        raise pytest.UsageError(message)
    return names[0]


def _folder_model(folder: Path) -> str:
    """The model whose pinned index `folder` holds (`stage_memory.held_models`); a folder that holds none of them, or
    several, is a usage error."""
    from pluralis.testing.fetch import PINNED  # noqa: PLC0415  # why: torch loads only in a run with a folder
    from pluralis.testing.stage_memory import held_models  # noqa: PLC0415  # why: as above

    held = held_models(folder)
    if len(held) != 1:
        message = f"{folder} holds the pinned index of {len(held)} models, not one of {sorted(PINNED)}"
        raise pytest.UsageError(message)
    return held[0]


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_makereport(item: pytest.Item, call: pytest.CallInfo[None]) -> None:
    """Add up, in a unit-lane run, the collector's pauses within each phase's own span, the span its JUnit duration
    counts, and record their sum as the test's `gc_pause_s` before its teardown's report is made, the report JUnit
    reads properties from."""
    pauses = item.config.stash.get(_GC_PAUSES, None)
    if pauses is None:
        return
    paused = item.stash[_PAUSED_S] = item.stash.get(_PAUSED_S, 0.0) + pauses.within(call.start, call.stop)
    if call.when == "teardown":
        item.user_properties.append(("gc_pause_s", f"{paused:.6f}"))


def pytest_report_header(config: pytest.Config) -> str:
    """Name the run's lane and the shared Hypothesis profiles at the top of the report."""
    profiles = f"{hypothesis_profiles.NIGHTLY}, {hypothesis_profiles.DEBUG}"
    return f"lane: {config.stash[_LANE]} (tools/lanes.toml); shared hypothesis profiles: {profiles}"


def pytest_ignore_collect(collection_path: Path, config: pytest.Config) -> bool | None:
    """Ignore every path outside the run's lane. Another lane's files are always ignored, and in a lane run anything
    else is too."""
    root, lanes, lane = config.stash[_ROOT], config.stash[_LANES], config.stash[_LANE]
    if not collection_path.is_relative_to(root):
        return None
    relative = PurePosixPath(collection_path.relative_to(root).as_posix())
    if lane_of(lanes, relative) == lane:
        return None
    if lane != UNIT and lanes[lane].is_below(relative):
        return None
    return True


@pytest.hookimpl(wrapper=True)
def pytest_make_collect_report(
    collector: pytest.Collector,
) -> Generator[None, pytest.CollectReport, pytest.CollectReport]:
    """Fail the collection of a module or class whose tests name no registered clause for the run's lane, listing every
    offending test; record the assertion ids and the size of the others in their JUnit records."""
    report = yield
    items = [node for node in report.result if isinstance(node, pytest.Item)] if report.passed else []
    registry, lane = collector.config.stash[_REGISTRY], collector.config.stash[_LANE]
    problems = [problem for item in items for problem in _problems(item, registry, lane)]
    if problems:
        return pytest.CollectReport(report.nodeid, "failed", "\n".join(problems), [], report.sections)
    for item in items:
        item.user_properties.append(("nodeid", item.nodeid))
        item.user_properties.extend(("assertion", assertion_id) for assertion_id in _assertion_ids(item))
        if lane == UNIT:
            item.user_properties.append(("size", _sizes(item)[0]))
    return report


def _problems(item: pytest.Item, registry: dict[str, Assertion], lane: str) -> list[str]:
    markers = list(item.iter_markers("assertion"))
    if not markers:
        return [f"{item.nodeid}: no assertion marker; name the clause or do not write the test"]
    problems: list[str] = []
    if not all(_is_well_formed(marker) for marker in markers):
        problems.append(f'{item.nodeid}: the marker takes exactly one id, @pytest.mark.assertion("ID")')
    ids = _assertion_ids(item)
    unknown = [
        assertion_id for assertion_id in ids if not ID_SHAPE.match(assertion_id) or assertion_id not in registry
    ]
    if unknown:
        problems.append(f"{item.nodeid}: {unknown} are not registered ids")
    elsewhere = [
        assertion_id for assertion_id in ids if assertion_id in registry and lane not in registry[assertion_id].lanes
    ]
    if elsewhere:
        problems.append(f"{item.nodeid}: {elsewhere} are not registered for the {lane} lane")
    if lane == UNIT and len(_sizes(item)) != 1:
        problems.append(
            f"{item.nodeid}: a unit-lane test carries exactly one size marker, unit (100 ms) or model (2 s)"
        )
    return problems


def _is_well_formed(marker: pytest.Mark) -> bool:
    return len(marker.args) == 1 and isinstance(marker.args[0], str) and not marker.kwargs


def _assertion_ids(item: pytest.Item) -> list[str]:
    return [marker.args[0] for marker in item.iter_markers("assertion") if _is_well_formed(marker)]


def _sizes(item: pytest.Item) -> list[str]:
    return [name for name in SIZE_MARKERS if item.get_closest_marker(name) is not None]
