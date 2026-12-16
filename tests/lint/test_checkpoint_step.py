"""The lane runner plans the gpu lane's checkpoint step only for a run given a checkpoint folder, after the lane's
tests and before its profile, and refuses the folder for any other lane (`tools/runner/steps.py` and `check.py`); and
every clause the registry holds for the gpu lane has an oracle outside that step, so a run without a folder can pass,
while every id a gpu-lane test claims is registered for the lane, so its collection can't refuse one. A registry change
chooses no gpu lane (`tools/lanes.toml`), so these two joins are the registry's check for the gpu lane.

The plan is read in a child process that puts `tools/runner` on the path, since it is a folder of scripts, not a
package, as `test_profile_steps.py` reads it. The gpu lane's tests are read as source, since collecting them needs the
lane's CUDA build. Every expected value is written by hand.
"""

import ast
import json
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

from pluralis.testing.lanes import load_lanes

REPO = Path(__file__).resolve().parents[2]
RUNNER = REPO / "tools" / "runner" / "check.py"
# why: the gpu lane's plan without a folder and with one, each step as its name, its command and its replay's flags
PLAN = """
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path("tools/runner").resolve()))
import steps
from pluralis.testing.lanes import load_lanes
root, folder = Path.cwd(), Path(sys.argv[1])
for checkpoint_folder in (None, folder):
    context = steps.Context(
        root=root, out_dir=root / "out", seed=1, coverage=False, profile=True, checkpoint_folder=checkpoint_folder
    )
    planned = steps.plan(load_lanes(root)["gpu"], context)
    print(json.dumps([[step.name, list(step.command), list(step.replay)] for step in planned]))
"""


@pytest.mark.assertion("RUNNER-16")
def test_the_gpu_lane_plans_its_checkpoint_step_only_with_a_folder_after_its_tests(tmp_path):
    """A gpu lane run given no folder plans no checkpoint step, so it needs no real checkpoint. Given one, the step
    comes after the lane's tests and before the profile, selects the tests marked checkpoint, names the folder to
    them, and keeps the folder in its replays, so a failed stage replays against the same files."""
    completed = subprocess.run(
        [sys.executable, "-c", PLAN, str(tmp_path)], cwd=REPO, capture_output=True, text=True, check=True
    )
    ordinary, given = (json.loads(line) for line in completed.stdout.splitlines())
    (_, command, replay) = next(step for step in given if step[0] == "checkpoint")
    folder_flag = f"--checkpoint-folder={tmp_path}"

    assert [step[0] for step in ordinary] == ["facts", "pytest", "kernels", "sequence", "summary"]
    assert [step[0] for step in given] == ["facts", "pytest", "checkpoint", "kernels", "sequence", "summary"]
    assert ["-m", "checkpoint"] in [command[index : index + 2] for index in range(len(command))]
    assert folder_flag in command
    assert folder_flag in replay


@pytest.mark.assertion("RUNNER-16")
def test_a_lane_without_a_checkpoint_step_refuses_a_checkpoint_folder(tmp_path):
    """The unit lane given a checkpoint folder is a usage error, exit 64, with no result written, since it would run
    no checkpoint step and its result would claim a check that never ran."""
    completed = subprocess.run(
        [
            sys.executable,
            str(RUNNER),
            "unit",
            "--checkpoint-folder",
            str(tmp_path),
            "--out-dir",
            str(tmp_path / "out"),
        ],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 64
    assert "has no checkpoint step" in completed.stderr
    assert not (tmp_path / "out" / "unit.json").exists()


# why: the files pytest collects under the gpu lane's paths, by pytest's default patterns, which pytest.ini keeps, and
# the conftest files, which can mark a module's tests (tools/runner/selection.py names the same three)
TEST_FILES = ("test_*.py", "*_test.py", "conftest.py")


def gpu_modules() -> list[Path]:
    """Every file under the gpu lane's paths that pytest collects or that marks the tests it collects."""
    return sorted(
        module
        for path in load_lanes(REPO)["gpu"].paths
        for pattern in TEST_FILES
        for module in (REPO / path).rglob(pattern)
    )


def marker(node: ast.AST) -> str | None:
    """The marker `node` is, `pytest.mark.<name>` or `mark.<name>`, bare or called, when it is checkpoint or
    assertion."""
    match node.func if isinstance(node, ast.Call) else node:
        case ast.Attribute(
            attr="checkpoint" | "assertion" as name, value=ast.Attribute(attr="mark") | ast.Name(id="mark")
        ):
            return name
        case _:
            return None


def listed(node: ast.expr) -> list[ast.expr]:
    """The marks of a `pytestmark` or a parameter's `marks=`: one mark, or a list or tuple of them."""
    return list(node.elts) if isinstance(node, ast.List | ast.Tuple) else [node]


def outside_the_checkpoint_step(source: str) -> tuple[set[str], list[int]]:
    """The ids a gpu-lane module's tests claim outside the checkpoint step, by an assertion mark on a test or on one of
    its parameters, and the lines of every checkpoint or assertion mark the read can't judge: one anywhere else (a
    parameter's checkpoint mark on a test outside the step, a class, an alias) or an id that isn't one string literal.
    A module whose `pytestmark` is checkpoint claims nothing outside the step."""
    tree = ast.parse(source)
    module_marks = [
        mark
        for node in tree.body
        if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "pytestmark"
        for mark in listed(node.value)
    ]
    if any(marker(mark) == "checkpoint" for mark in module_marks):
        return set(), []
    ids: set[str] = set()
    judged: set[ast.AST] = set()
    tests = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef) and node.name.startswith("test_")
    ]
    for test in tests:
        in_step = any(marker(decorator) == "checkpoint" for decorator in test.decorator_list)
        parameter_marks = [
            mark
            for decorator in test.decorator_list
            for call in ast.walk(decorator)
            if isinstance(call, ast.Call)
            for keyword in call.keywords
            if keyword.arg == "marks"
            for mark in listed(keyword.value)
        ]
        for mark in [*test.decorator_list, *parameter_marks]:
            match marker(mark), mark:
                case "checkpoint", _ if in_step:
                    judged.add(mark.func if isinstance(mark, ast.Call) else mark)
                case "assertion", ast.Call(args=[ast.Constant(value=str() as found)], keywords=[]):
                    judged.add(mark.func)
                    ids |= set() if in_step else {found}
                case _:
                    pass
    unread = [
        node.lineno
        for node in ast.walk(tree)
        if isinstance(node, ast.Attribute) and marker(node) and node not in judged
    ]
    return ids, sorted(unread)


@pytest.mark.assertion("REGISTRY-5")
@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ('@pytest.mark.assertion("A-1")\ndef test_a(): ...', ({"A-1"}, [])),
        ('@pytest.mark.checkpoint("m")\n@pytest.mark.assertion("B-1")\ndef test_b(): ...', (set(), [])),
        ('pytestmark = pytest.mark.checkpoint\n@pytest.mark.assertion("C-1")\ndef test_c(): ...', (set(), [])),
        (
            '@pytest.mark.parametrize("x", [param(1, marks=[pytest.mark.assertion("D-1")])])\ndef test_d(x): ...',
            ({"D-1"}, []),
        ),
        (
            (
                '@pytest.mark.parametrize("x", [param(1, marks=pytest.mark.checkpoint("m"))])\n'
                '@pytest.mark.assertion("E-1")\ndef test_e(x): ...'
            ),
            ({"E-1"}, [1]),
        ),
        ('ID = "F-1"\n@pytest.mark.assertion(ID)\ndef test_f(): ...', (set(), [2])),
        (
            'step = pytest.mark.checkpoint("m")\n@step\n@pytest.mark.assertion("G-1")\ndef test_g(): ...',
            ({"G-1"}, [1]),
        ),
    ],
    ids=[
        "a test's claim",
        "a checkpoint test's claim left out",
        "a checkpoint module's claims left out",
        "a parameter's claim",
        "a parameter's checkpoint mark",
        "a name for the id",
        "an alias of the checkpoint mark",
    ],
)
def test_the_checkpoint_step_read_judges_every_mark_or_names_it(source, expected):
    """A reader that misses a checkpoint mark counts a claim only the checkpoint step runs as an oracle outside it, so
    REGISTRY-5 passes a registry change that the next gpu run's oracle join refuses; one that drops a claim it can
    read fails a registry that is right."""
    assert outside_the_checkpoint_step(source) == expected


@pytest.mark.assertion("REGISTRY-5")
def test_every_gpu_clause_has_an_oracle_outside_the_checkpoint_step():
    """Every clause the registry holds for the gpu lane is claimed by a gpu-lane test that runs without a checkpoint
    folder, so the lane's registry step can pass in a run without the checkpoint step: the ordinary `tools/check gpu`,
    a gpu-run without --checkpoint, and a checkpoint run of another model, whose tests the plugin leaves out. A clause
    whose only oracle is a test marked checkpoint fails all three, however their tests end. Every checkpoint and
    assertion mark is one the read judges, since a registry change rents no box to catch a mark it misses."""
    registry = tomllib.loads((REPO / "contracts" / "assertions.toml").read_text(encoding="utf-8"))
    gpu_clauses = {entry["id"] for entry in registry["assertion"] if "gpu" in entry["lanes"]}
    claimed: set[str] = set()
    unread: list[str] = []
    for module in gpu_modules():
        found, lines = outside_the_checkpoint_step(module.read_text(encoding="utf-8"))
        claimed |= found
        unread += [f"{module.relative_to(REPO)}:{line}" for line in lines]
    assert unread == []
    assert sorted(gpu_clauses - claimed) == []


def claims(source: str) -> tuple[set[str], list[int]]:
    """The ids a module's source claims with an `assertion(...)` mark, on a test, a parameter or its `pytestmark`, and
    the lines of every such mark whose id is not one string literal, which a source read can't resolve."""
    ids: set[str] = set()
    unread: list[int] = []
    for node in ast.walk(ast.parse(source)):
        match node:
            case ast.Call(
                func=ast.Attribute(attr="assertion") | ast.Name(id="assertion"),
                args=[ast.Constant(value=str() as found)],
                keywords=[],
            ):
                ids.add(found)
            case ast.Call(func=ast.Attribute(attr="assertion") | ast.Name(id="assertion")):
                unread.append(node.lineno)
            case _:
                pass
    return ids, sorted(unread)


def gpu_claims() -> tuple[set[str], list[str]]:
    """The ids every gpu-lane module claims, and each mark the source read can't resolve as `path:line`."""
    ids: set[str] = set()
    unread: list[str] = []
    for module in gpu_modules():
        found, lines = claims(module.read_text(encoding="utf-8"))
        ids |= found
        unread += [f"{module.relative_to(REPO)}:{line}" for line in lines]
    return ids, unread


@pytest.mark.assertion("REGISTRY-6")
@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ('@pytest.mark.assertion("A-1")\ndef test_a(): ...', ({"A-1"}, [])),
        (
            '@pytest.mark.parametrize("x", [pytest.param(1, marks=pytest.mark.assertion("B-1"))])\ndef test_b(x): ...',
            ({"B-1"}, []),
        ),
        ('pytestmark = pytest.mark.assertion("C-1")', ({"C-1"}, [])),
        ('ID = "D-1"\n@assertion(ID)\ndef test_d(): ...', (set(), [2])),
        ('@pytest.mark.assertion("E-1", "E-2")\ndef test_e(): ...', (set(), [1])),
    ],
    ids=["a decorator", "a parameter's marks", "the module's pytestmark", "a name for the id", "two ids in one mark"],
)
def test_the_source_read_finds_every_form_of_claim_and_names_each_it_cannot_read(source, expected):
    """A reader that skips a form of claim, or passes over a mark whose id it can't read, lets REGISTRY-6 pass a claim
    the collection hook refuses on the rented box."""
    assert claims(source) == expected


@pytest.mark.assertion("REGISTRY-6")
def test_every_id_a_gpu_test_claims_is_registered_for_the_gpu_lane():
    """A registry change that drops or renames an id a gpu-lane test still claims, or takes the gpu lane off its lanes,
    fails here on the CPU instead of at the collection of the next rented gpu run, since it chooses no gpu lane. Every
    mark is one the source read resolves, and it finds at least one claim, so neither an unreadable mark nor a reader
    that finds none passes it."""
    registry = tomllib.loads((REPO / "contracts" / "assertions.toml").read_text(encoding="utf-8"))
    gpu_clauses = {entry["id"] for entry in registry["assertion"] if "gpu" in entry["lanes"]}
    ids, unread = gpu_claims()
    assert unread == []
    assert ids
    assert sorted(ids - gpu_clauses) == []
