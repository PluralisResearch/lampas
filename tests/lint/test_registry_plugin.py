"""The test kit's plugin, driven through pytester in a miniature repository with its own lanes and registry."""

import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from pluralis.engine.plugins.qwen3_5.checkpoints import INDEX_NAME

LANES = """
[unit]
kind = "pytest"
summary = "the fast lane"

[heavy]
kind = "pytest"
summary = "a lane behind a flag"
paths = ["tests/heavy"]

[other]
kind = "pytest"
summary = "a second lane behind a flag"
paths = ["tests/other"]
"""

REGISTRY = """
[[assertion]]
id = "DEMO-1"
clause = "a clause registered for the unit lane"
lanes = ["unit"]

[[assertion]]
id = "HEAVY-1"
clause = "a clause registered for the heavy lane"
lanes = ["heavy"]
"""

INI = """[pytest]
addopts = -p pluralis.testing.plugin -p no:randomly -p no:cacheprovider
markers =
    assertion(id): the registry id
    unit: a unit test
    model: a property
"""


@pytest.fixture
def repo(pytester):
    """A miniature repository with a lane table of two flagged lanes, a two-entry registry, and the plugin loaded."""
    (pytester.path / "tools").mkdir()
    (pytester.path / "tools" / "lanes.toml").write_text(LANES, encoding="utf-8")
    (pytester.path / "contracts").mkdir()
    (pytester.path / "contracts" / "assertions.toml").write_text(REGISTRY, encoding="utf-8")
    pytester.makeini(INI)
    return pytester


def write_test(repo, relative, body):
    """Write a test module at a path relative to the miniature repository."""
    path = repo.path / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("import pytest\n\n" + body, encoding="utf-8")


@pytest.mark.assertion("REGISTRY-1")
def test_a_test_with_no_assertion_marker_is_refused_at_collection(repo):
    """A test that names no clause cannot run; letting it through would grow tests that guard nothing."""
    write_test(repo, "tests/test_bare.py", "@pytest.mark.unit\ndef test_bare():\n    assert True\n")
    result = repo.runpytest()
    assert result.ret == pytest.ExitCode.INTERRUPTED
    result.stdout.fnmatch_lines(["*tests/test_bare.py::test_bare: no assertion marker*"])


@pytest.mark.assertion("REGISTRY-1")
def test_a_test_naming_a_registered_clause_runs_and_records_its_evidence(repo):
    """The control case checks that a well-formed unit test runs and that its JUnit record carries the node id, the
    assertion id, the size and the seconds the garbage collector paused it, which the lane runner's join and budget
    check read; without them the join would report every id uncovered, and the budget would charge a test for the
    collector's passes over the whole process."""
    write_test(
        repo,
        "tests/test_good.py",
        '@pytest.mark.unit\n@pytest.mark.assertion("DEMO-1")\ndef test_good():\n    assert True\n',
    )
    result = repo.runpytest("--junitxml=out.xml")
    result.assert_outcomes(passed=1)
    junit = ET.parse(repo.path / "out.xml")  # noqa: S314  # why: the file is the inner run's own JUnit output
    testcase = junit.getroot().find(".//testcase")
    assert testcase is not None
    properties = {(prop.get("name"), prop.get("value")) for prop in testcase.iter("property")}
    [paused] = [float(value or "") for name, value in properties if name == "gc_pause_s"]
    assert properties - {("gc_pause_s", f"{paused:.6f}")} == {
        ("nodeid", "tests/test_good.py::test_good"),
        ("assertion", "DEMO-1"),
        ("size", "unit"),
    }
    assert paused >= 0.0


@pytest.mark.assertion("REGISTRY-2")
@pytest.mark.parametrize(
    "assertion_id",
    [
        pytest.param("NOPE-1", id="unregistered-id"),
        pytest.param("demo-1", id="lowercase-id"),
        pytest.param("DEMO", id="id-without-number"),
    ],
)
def test_an_unregistered_or_malformed_id_is_refused(repo, assertion_id):
    """An id outside the registry, or one of the wrong shape, would let ids drift from the clauses they claim."""
    write_test(
        repo,
        "tests/test_x.py",
        f'@pytest.mark.unit\n@pytest.mark.assertion("{assertion_id}")\ndef test_x():\n    pass\n',
    )
    result = repo.runpytest()
    assert result.ret == pytest.ExitCode.INTERRUPTED
    assert f"tests/test_x.py::test_x: ['{assertion_id}'] are not registered ids" in result.stdout.str()


@pytest.mark.assertion("REGISTRY-3")
def test_an_id_from_another_lane_is_refused(repo):
    """A unit-lane test citing the heavy lane's clause would count as that clause's oracle in the wrong lane."""
    write_test(
        repo, "tests/test_x.py", '@pytest.mark.unit\n@pytest.mark.assertion("HEAVY-1")\ndef test_x():\n    pass\n'
    )
    result = repo.runpytest()
    assert result.ret == pytest.ExitCode.INTERRUPTED
    assert "tests/test_x.py::test_x: ['HEAVY-1'] are not registered for the unit lane" in result.stdout.str()


@pytest.mark.assertion("REGISTRY-4")
@pytest.mark.parametrize(
    "markers",
    [
        pytest.param("", id="no-size-marker"),
        pytest.param("@pytest.mark.unit\n@pytest.mark.model\n", id="two-size-markers"),
    ],
)
def test_a_unit_test_without_exactly_one_size_marker_is_refused(repo, markers):
    """The budget check reads the size marker; a test without exactly one would escape its budget unseen."""
    write_test(repo, "tests/test_x.py", f'{markers}@pytest.mark.assertion("DEMO-1")\ndef test_x():\n    pass\n')
    result = repo.runpytest()
    assert result.ret == pytest.ExitCode.INTERRUPTED
    result.stdout.fnmatch_lines(["*test_x.py::test_x: a unit-lane test carries exactly one size marker*"])


@pytest.mark.assertion("LANES-1")
@pytest.mark.parametrize(
    ("flags", "expected"),
    [
        pytest.param((), "tests/test_fast.py::test_fast", id="bare-run"),
        pytest.param(("--run-heavy",), "tests/heavy/test_slow.py::test_slow", id="heavy-run"),
    ],
)
def test_each_run_collects_only_its_own_lane(repo, flags, expected):
    """A bare run never collects a flagged lane's folder, so a GPU lane cannot run by accident, and a lane run never
    collects the unit suite, so one lane's result never stands for another's."""
    write_test(
        repo, "tests/test_fast.py", '@pytest.mark.unit\n@pytest.mark.assertion("DEMO-1")\ndef test_fast():\n    pass\n'
    )
    write_test(repo, "tests/heavy/test_slow.py", '@pytest.mark.assertion("HEAVY-1")\ndef test_slow():\n    pass\n')
    result = repo.runpytest("--collect-only", "-q", *flags)
    assert result.ret == pytest.ExitCode.OK
    collected = [line for line in result.stdout.lines if "::" in line]
    assert collected == [expected]


@pytest.mark.assertion("LANES-2")
def test_two_lane_flags_in_one_run_are_refused(repo):
    """One run's result names one lane; two flags would let one result stand for two lanes."""
    result = repo.runpytest("--run-heavy", "--run-other")
    assert result.ret == pytest.ExitCode.USAGE_ERROR
    result.stderr.fnmatch_lines(["*one lane per run, got --run-heavy, --run-other*"])


# why: a heavy-lane module with an ordinary test and one marked checkpoint for each of two models, each reading the
# index of its folder
CHECKPOINT_TESTS = """@pytest.mark.assertion("HEAVY-1")
def test_plain():
    pass


@pytest.mark.checkpoint("qwen3.8-27b")
@pytest.mark.assertion("HEAVY-1")
def test_on_qwen(checkpoint_folder):
    assert (checkpoint_folder / "model.safetensors.index.json").is_file()


@pytest.mark.checkpoint("deepseek-ai/DeepSeek-V4-Flash-0731")
@pytest.mark.assertion("HEAVY-1")
def test_on_flash(checkpoint_folder):
    assert (checkpoint_folder / "model.safetensors.index.json").is_file()
"""
# why: Qwen3.8-27B's own pinned index, vendored, so the plugin finds that model's checkpoint in a folder that holds it
QWEN_INDEX = Path(__file__).resolve().parents[2] / "tools" / "testing" / "vendor" / "qwen3_5" / INDEX_NAME


@pytest.mark.assertion("LANES-3")
@pytest.mark.parametrize(
    ("named", "outcomes", "ran"),
    [
        pytest.param(False, {"passed": 1, "deselected": 2}, {"test_plain"}, id="no-folder-named"),
        pytest.param(
            True, {"passed": 2, "deselected": 1}, {"test_plain", "test_on_qwen"}, id="a-folder-of-qwen3-8-27b-named"
        ),
    ],
)
def test_a_test_marked_checkpoint_runs_only_with_a_folder_of_its_models_checkpoint(repo, named, outcomes, ran):
    """A test marked checkpoint is deselected from a run that names no checkpoint folder, so the gpu lane's ordinary
    tests never need a real checkpoint's files. In a run that names a folder holding Qwen3.8-27B's pinned index, the
    test marked for that model runs with the folder from the checkpoint_folder fixture and the one marked for V4
    Flash 0731 is deselected, so a run on one model's files never runs another model's stages on them. The tests that
    ran are named, since a run that took V4 Flash's test in Qwen3.8-27B's place would pass and deselect as many."""
    repo.makeini(INI + "    checkpoint(model): a test on a real checkpoint\n")
    folder = repo.path / "checkpoint"
    folder.mkdir()
    shutil.copyfile(QWEN_INDEX, folder / INDEX_NAME)
    write_test(repo, "tests/heavy/test_checkpoint.py", CHECKPOINT_TESTS)
    named_folder = (f"--checkpoint-folder={folder}",) if named else ()

    result = repo.runpytest("--run-heavy", "-rA", *named_folder)

    result.assert_outcomes(**outcomes)
    assert {line.rsplit("::", 1)[-1] for line in result.outlines if line.startswith("PASSED ")} == ran


@pytest.mark.assertion("LANES-3")
@pytest.mark.parametrize(
    ("index", "marker", "message"),
    [
        pytest.param(
            b"{}",
            '"qwen3.8-27b"',
            "*holds the pinned index of 0 models*",
            id="a-folder-of-no-pinned-checkpoint",
        ),
        pytest.param(None, "", "*is marked checkpoint and names no one model*", id="a-marker-naming-no-model"),
    ],
)
def test_a_checkpoint_run_that_cannot_tell_its_model_is_a_usage_error(repo, index, marker, message):
    """A run whose folder holds no pinned checkpoint's index, and a test marked checkpoint that names no model, are
    usage errors naming what is missing, before any test runs; a run that guessed would load one model's stages from
    another's files."""
    repo.makeini(INI + "    checkpoint(model): a test on a real checkpoint\n")
    folder = repo.path / "checkpoint"
    folder.mkdir()
    if index is None:
        shutil.copyfile(QWEN_INDEX, folder / INDEX_NAME)
    else:
        (folder / INDEX_NAME).write_bytes(index)
    body = (
        f"@pytest.mark.checkpoint({marker})\n"
        '@pytest.mark.assertion("HEAVY-1")\n'
        "def test_on_one(checkpoint_folder):\n    pass\n"
    )
    write_test(repo, "tests/heavy/test_checkpoint.py", body)

    result = repo.runpytest("--run-heavy", f"--checkpoint-folder={folder}")

    assert result.ret == pytest.ExitCode.USAGE_ERROR
    result.stderr.fnmatch_lines([message])


STAGE_CUT_TEST = """@pytest.mark.checkpoint("qwen3.8-27b")
@pytest.mark.assertion("HEAVY-1")
def test_on_a_cut(checkpoint_folder, stage_cut):
    assert stage_cut == {expected}
"""


@pytest.mark.assertion("LANES-4")
@pytest.mark.parametrize(
    ("named", "expected"),
    [
        pytest.param(("--stage-cut=22,46",), "(22, 46)", id="a-cut-named"),
        pytest.param((), "None", id="no-cut-named"),
    ],
)
def test_a_checkpoint_test_takes_the_stage_cut_its_run_names(repo, named, expected):
    """A test marked checkpoint gets from the stage_cut fixture the cut its run names with --stage-cut, as the first
    layer of each stage after the first, and None from a run that names none, where it runs its model's default cut.
    A cut that reached the test as text, or not at all, would run another cut than the one the run named."""
    repo.makeini(INI + "    checkpoint(model): a test on a real checkpoint\n")
    folder = repo.path / "checkpoint"
    folder.mkdir()
    shutil.copyfile(QWEN_INDEX, folder / INDEX_NAME)
    write_test(repo, "tests/heavy/test_cut.py", STAGE_CUT_TEST.format(expected=expected))

    result = repo.runpytest("--run-heavy", f"--checkpoint-folder={folder}", *named)

    result.assert_outcomes(passed=1)


# why: a heavy-lane test that reads the headroom a measuring run names, against the value written in for each case
HEADROOM_TEST = """@pytest.mark.assertion("HEAVY-1")
def test_the_runs_headroom(measure_headroom_bytes):
    assert measure_headroom_bytes == @EXPECTED@
"""


@pytest.mark.assertion("HEADROOM-3")
@pytest.mark.parametrize(
    ("flags", "expected"),
    [
        pytest.param(("--measure-headroom-bytes=2147483648",), "2147483648", id="a-measuring-run"),
        pytest.param((), "None", id="a-run-held-to-the-measured-headroom"),
    ],
)
def test_a_measuring_runs_headroom_reaches_its_tests(repo, flags, expected):
    """The headroom a measuring run names with --measure-headroom-bytes reaches a test through the
    measure_headroom_bytes fixture as a whole number of bytes, and a run that names none gives None, so its memory
    tests hold each stage to its card's measured headroom. A fixture that dropped the value would refuse every stage of
    the card the run was rented to measure."""
    write_test(repo, "tests/heavy/test_headroom.py", HEADROOM_TEST.replace("@EXPECTED@", expected))

    result = repo.runpytest("--run-heavy", *flags)

    result.assert_outcomes(passed=1)


@pytest.mark.assertion("HEADROOM-3")
@pytest.mark.parametrize("value", ["0", "-1", "2.5", "two"])
def test_a_measuring_headroom_not_a_whole_number_of_bytes_above_zero_is_a_usage_error(repo, value):
    """A measuring headroom of zero, below zero, a fraction of a byte or not a number is a usage error before any test
    runs: at zero the cap leaves no room for the CUDA context and every stage would be refused once the box is paid
    for, and below zero it falls under the stage's own weights."""
    write_test(repo, "tests/heavy/test_headroom.py", HEADROOM_TEST.replace("@EXPECTED@", "None"))

    result = repo.runpytest("--run-heavy", f"--measure-headroom-bytes={value}")

    assert result.ret == pytest.ExitCode.USAGE_ERROR
    result.stderr.fnmatch_lines([f"*argument --measure-headroom-bytes: *{value}*"])


@pytest.mark.assertion("HYPOTHESIS-1")
@pytest.mark.parametrize("profile", ["nightly", "debug"])
def test_the_shared_hypothesis_profiles_are_selectable(repo, profile):
    """The nightly job selects its profile by name. Were the plugin not registering it, Hypothesis would refuse the
    name; were the selection not in effect, the run would search with the default settings."""
    body = (
        "from hypothesis import settings\n\n"
        '@pytest.mark.unit\n@pytest.mark.assertion("DEMO-1")\ndef test_profile_in_effect():\n'
        f'    chosen = settings.get_profile("{profile}")\n'
        "    in_effect = (settings.default.max_examples, settings.default.verbosity)\n"
        "    assert in_effect == (chosen.max_examples, chosen.verbosity)\n"
    )
    write_test(repo, "tests/test_profile.py", body)
    result = repo.runpytest(f"--hypothesis-profile={profile}")
    result.assert_outcomes(passed=1)
