"""The lane selection, `tools/check select`: the plan's counterexamples and the every-lane rules against the real lane
table and the real repository's import graph, computed in a child process as the runner computes them; shadow mode,
changed and vanished modules, data files and the machinery through the real runner in a scratch repository with a
table, a package and tests of its own; and the table's own checks."""

import json
import os
import subprocess
import sys
from pathlib import Path, PurePosixPath

import jsonschema
import pytest

from pluralis.testing.lanes import LaneTableError, load_lanes, load_selection

REPO = Path(__file__).resolve().parents[2]
RUNNER = REPO / "tools" / "runner" / "check.py"
VALIDATOR = jsonschema.Draft202012Validator(
    json.loads((REPO / "tools" / "runner" / "selection.schema.json").read_text(encoding="utf-8"))
)
ALWAYS = {"unit", "contracts", "lint"}
EVERY_LANE = {*ALWAYS, "rust", "ring", "network", "fuzz", "gpu", "netns", "clis"}
# why: the clis lane declares no Rust input, so a crate's source never chooses it, and its tests import the CLI's
# modules only below its package, so they load the initializer and never run the command, whose `down` reaches the
# transport's Python through the ring run
BUT_THE_CLIS = EVERY_LANE - {"clis"}
# why: the runner's own choice over the real repository, for each change given on stdin as a list of paths; the
# runner's folder is scripts, not a package, so it runs in a child process that puts the folder on the path
CHOOSE = """
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path("tools/runner").resolve()))
import selection
from pluralis.testing.lanes import load_lanes, load_selection
root = Path.cwd()
lanes = load_lanes(root)
table = load_selection(root, lanes)
read = selection.readers(root, lanes, table, "HEAD")
chosen = []
for paths in json.load(sys.stdin):
    choices = selection.choose(paths, lanes, table, read)
    chosen.append(sorted(name for name, choice in choices.items() if choice.selected))
print(json.dumps(chosen))
"""
COUNTEREXAMPLES = {
    "the-vendored-oracle": (["tools/testing/vendor/deepseek_v4/model.py"], {*ALWAYS, "ring", "network", "gpu"}),
    "the-nextest-profiles": (
        ["node/transport/.config/nextest.toml"],
        {*ALWAYS, "rust", "network", "fuzz", "ring", "netns"},
    ),
    "the-bridge-the-gpu-tests-import": (["node/transport/crates/bridge/src/lib.rs"], BUT_THE_CLIS),
    "the-transport-module-the-gpu-tests-import": (["node/transport/src/pluralis/transport/__init__.py"], BUT_THE_CLIS),
    "a-corpus-only-change": (["tests/fuzz/corpus/frame/frame-bad-magic.bin"], {*ALWAYS, "fuzz", "rust"}),
    "a-decoder-only-change": (
        ["contracts/src/pluralis/contracts/frame.py"],
        {*ALWAYS, "fuzz", "ring", "network", "gpu", "netns", "clis"},
    ),
    "a-module-only-the-decoder-imports": (
        ["contracts/src/pluralis/contracts/limits.py"],
        {*ALWAYS, "fuzz", "ring", "network", "gpu", "netns", "clis"},
    ),
    "the-test-registry": (["contracts/assertions.toml"], {*ALWAYS, "rust", "fuzz", "ring", "network"}),
    "a-golden-the-gpu-lane-never-reads": (
        ["contracts/goldens/corpus.json"],
        {*ALWAYS, "rust", "fuzz", "ring", "network"},
    ),
    "a-subcommand-only-the-unit-tests-import": (["cli/src/pluralis/cli/up.py"], ALWAYS),
    "the-ring-choice-and-the-box-ssh": (
        ["cli/src/pluralis/cli/placement/choice.py", "cli/src/pluralis/cli/box.py"],
        {*ALWAYS, "ring", "clis", "netns"},
    ),
}
EVERY_LANE_RULES = {
    "the-python-lock": (["uv.lock"], EVERY_LANE),
    "a-crate-manifest": (["node/transport/crates/frame/Cargo.toml"], EVERY_LANE),
    "a-script-of-the-lane-runner": (["tools/runner/gpu_facts.py"], EVERY_LANE),
    "a-module-the-runner-loads": (["tools/testing/src/pluralis/testing/registry.py"], EVERY_LANE),
    "an-unknown-executable": (["scripts/new-check.sh"], EVERY_LANE),
    "an-unknown-configuration": ([".gitattributes"], EVERY_LANE),
    "a-readme": (["README.md"], ALWAYS),
    "a-design-note": (["docs/server-integration.md"], ALWAYS),
    "a-figure-the-docs-show": (["docs/figures/placement-dark.svg"], ALWAYS),
    # why: the fuzz, clis and netns tests import the CLI's modules only below its package, so they run its
    # initializer's top level and never the command, whose test kit reaches the engine
    "an-engine-module": (
        ["node/engine/src/pluralis/engine/sampling/__init__.py"],
        {*ALWAYS, "ring", "network", "gpu"},
    ),
}


@pytest.fixture(scope="module")
def chosen() -> dict[str, set[str]]:
    """The runner's choice over the real repository for every change this module asks about, by its id."""
    cases = {**COUNTEREXAMPLES, **EVERY_LANE_RULES}
    queries = json.dumps([paths for paths, _ in cases.values()])
    done = subprocess.run(
        [sys.executable, "-c", CHOOSE], cwd=REPO, input=queries, capture_output=True, text=True, check=True
    )
    return {name: set(lanes) for name, lanes in zip(cases, json.loads(done.stdout), strict=True)}


@pytest.mark.assertion("SELECT-1")
@pytest.mark.parametrize("case", list(COUNTEREXAMPLES))
def test_each_counterexample_chooses_every_lane_that_reads_it(chosen, case):
    """A change the selection leaves a reading lane out of lands without that lane's tests: the vendored oracle the
    ring reference loads by path, the nextest profiles that pick each cargo lane's tests, the bridge's Rust and the
    transport module the gpu tests import, a corpus file the Python replay reads, the decoder the replay imports, a
    module only the decoder imports, which the graph reaches through it, and the registry and a golden, which every
    lane but gpu reads, so neither rents a box, nor does a subcommand only the unit lane's tests import, nor
    placement's choice of a ring or the ssh to a box, which the gpu lane's tests never run. Each chooses exactly the
    lanes that read it, over the real lane table and the real repository's imports."""
    assert chosen[case] == COUNTEREXAMPLES[case][1]


@pytest.mark.assertion("SELECT-2")
@pytest.mark.parametrize("case", list(EVERY_LANE_RULES))
def test_a_shared_input_or_an_unknown_path_chooses_every_lane_and_documentation_none_beyond_the_always_lanes(
    chosen, case
):
    """The lockfiles, the Cargo manifests, the lane runner and the modules it and the pytest plugin load decide what
    every lane does, and an executable or configuration file no lane's map names may be read by any of them, so each
    chooses every lane; documentation chooses only the lanes every change runs, and an engine module the lanes that
    read the engine."""
    assert chosen[case] == EVERY_LANE_RULES[case][1]


TABLE = """
[unit]
kind = "pytest"
summary = "the fast lane"

[alpha]
kind = "pytest"
summary = "the lane that imports the package"
paths = ["tests/alpha"]
inputs = ["data/alpha.txt"]

[beta]
kind = "pytest"
summary = "the lane that imports nothing of ours and reads the package's folder as data"
paths = ["tests/beta"]
inputs = ["demo"]

[select]
mode = "{mode}"
always = ["unit"]
every = ["uv.lock"]
machinery = []
docs = ["**/*.md"]
"""
REGISTRY = (
    '[[assertion]]\nid = "DEMO-1"\nclause = "a clause for the unit lane"\nlanes = ["unit"]\nplatforms = ["any"]\n'
)
FILES = {
    "pyproject.toml": '[tool.uv.workspace]\nmembers = ["demo"]\n',
    "pytest.ini": "[pytest]\ntestpaths = tests\n",
    "contracts/assertions.toml": REGISTRY,
    "demo/src/pluralis/demo/__init__.py": '"""The demo package."""\n',
    "demo/src/pluralis/demo/core.py": "def answer():\n    return 1\n",
    "data/alpha.txt": "alpha's data\n",
    "tests/alpha/test_alpha.py": "from pluralis.demo.core import answer\n",
    "tests/beta/test_beta.py": "import json\n",
    "tests/test_unit.py": "import os\n",
}


class Scratch:
    """A repository with a lane table, a package and tests of its own, its first commit on main."""

    def __init__(self, root: Path, mode: str) -> None:
        self.root = root
        self.env = {
            **os.environ,
            "GIT_AUTHOR_NAME": "t",
            "GIT_AUTHOR_EMAIL": "t@example.invalid",
            "GIT_COMMITTER_NAME": "t",
            "GIT_COMMITTER_EMAIL": "t@example.invalid",
        }
        for name, text in {**FILES, "tools/lanes.toml": TABLE.format(mode=mode)}.items():
            self.write(name, text)
        self.git("init", "-q", "-b", "main")
        self.git("add", "-A")
        self.git("commit", "-q", "-m", "base")
        self.base = self.git("rev-parse", "HEAD")

    def write(self, name: str, text: str) -> None:
        """Write one file, making its folders."""
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")

    def git(self, *args: str) -> str:
        """Run git in the repository and return its output, stripped."""
        done = subprocess.run(["git", *args], cwd=self.root, env=self.env, capture_output=True, text=True, check=True)
        return done.stdout.strip()

    def select(self, *flags: str) -> tuple[subprocess.CompletedProcess[str], dict]:
        """Run the real runner's select over the change from main and return its run and its schema-checked record."""
        command = [sys.executable, str(RUNNER), "select", "--base", "main", "--out-dir", "out", *flags]
        done = subprocess.run(command, cwd=self.root, env=self.env, capture_output=True, text=True, check=False)
        record = json.loads((self.root / "out" / "selection.json").read_text(encoding="utf-8"))
        VALIDATOR.validate(record)
        return done, record


@pytest.mark.assertion("SELECT-3")
def test_shadow_mode_runs_every_lane_and_records_the_ones_it_would_skip(tmp_path):
    """A selection that skips before it is trusted can hide a failure in the lane it left out, so in shadow mode every
    lane runs: the printed lanes to run are all of them, and the record names the lane the change wouldn't choose. A
    change to a data file one lane reads chooses that lane alone, beside the lane every change runs."""
    repo = Scratch(tmp_path / "repo", "shadow")
    repo.write("data/alpha.txt", "alpha's new data\n")
    done, record = repo.select()
    lines = done.stdout.splitlines()
    assert (done.returncode, lines[-2:]) == (0, ["selected: unit alpha", "lanes: unit alpha beta"])
    assert (record["mode"], record["selected"], record["run"]) == (
        "shadow",
        ["unit", "alpha"],
        ["unit", "alpha", "beta"],
    )
    assert (record["would_skip"], record["lanes"]["alpha"]["reason"]) == (
        ["beta"],
        '"data/alpha.txt" is among its inputs',
    )
    assert (record["dirty"], record["paths"]) == (True, ["data/alpha.txt"])


# why: the ways a lane's tests reach the module `pluralis.demo.core`, each as the alpha test's text and the files
# beside it the way needs, written before the change: the package's `__init__.py`, or a namespace package below it
EXPORTS = '"""The demo package."""\n\nfrom pluralis.demo.core import answer\n'
CONSTRUCTED = """import importlib

PACKAGE = "pluralis.demo"
NAME = "core"


def test_answer():
    assert importlib.import_module(f"{PACKAGE}.{NAME}").answer() == 1
"""
REACHES = {
    "an-import-from-the-module": ("from pluralis.demo.core import answer\n", {}),
    "a-from-import-of-the-module-from-its-package": ("from pluralis.demo import core\n", {}),
    "a-string-naming-the-module": ('import sys\n\nSERVE = [sys.executable, "-m", "pluralis.demo.core"]\n', {}),
    "its-package-importing-it": (
        "import pluralis.demo\n",
        {"__init__.py": '"""The demo package."""\n\nfrom pluralis.demo import core\n'},
    ),
    "a-namespace-package-below-the-package-importing-it": (
        "import pluralis.demo.ns\n",
        {"__init__.py": EXPORTS, "ns/thing.py": '"""A module of a namespace package."""\n'},
    ),
    "the-package-initializer-the-tests-call": (
        "import pluralis.demo\n\n\ndef test_answer():\n    assert pluralis.demo.answer() == 1\n",
        {"__init__.py": EXPORTS},
    ),
    "a-name-the-tests-construct": (
        CONSTRUCTED,
        {},
    ),
    "an-import-of-the-module-its-package-shadows": (
        "import pluralis.demo.core\n",
        {"__init__.py": '"""The demo package."""\n\ncore = None\n'},
    ),
}
DEMO = "demo/src/pluralis/demo"
VANISHED = "its tests reach pluralis.demo.core, which no file of the tree holds"
NONE_OF = (
    "none of the {} changed paths is under its paths, among its inputs, imported by its tests or data beside the"
    " Python they reach"
)
IMPORTED = '"demo/src/pluralis/demo/{}" is imported by its tests'


@pytest.mark.assertion("SELECT-4")
@pytest.mark.parametrize(
    ("reach", "change", "reason"),
    [
        pytest.param("an-import-from-the-module", "edit", IMPORTED.format("core.py"), id="an-imported-module-changes"),
        pytest.param("an-import-from-the-module", "delete", VANISHED, id="an-imported-module-is-deleted"),
        pytest.param("an-import-from-the-module", "move", VANISHED, id="an-imported-module-moves"),
        pytest.param(
            "a-from-import-of-the-module-from-its-package",
            "delete",
            VANISHED,
            id="a-submodule-imported-from-its-package",
        ),
        pytest.param(
            "a-string-naming-the-module", "delete", VANISHED, id="a-module-a-string-names-as-python-m-takes-it"
        ),
        pytest.param("its-package-importing-it", "delete", VANISHED, id="a-submodule-its-package-imports"),
        pytest.param(
            "a-namespace-package-below-the-package-importing-it",
            "edit",
            IMPORTED.format("core.py"),
            id="a-module-a-namespace-package-reaches-through-the-package-above-it",
        ),
        pytest.param(
            "the-package-initializer-the-tests-call",
            "delete-init",
            IMPORTED.format("__init__.py"),
            id="a-package-initializer-the-tests-reach-is-deleted",
        ),
        pytest.param(
            "a-name-the-tests-construct",
            "delete",
            IMPORTED.format("core.py"),
            id="a-module-a-constructed-name-reaches",
        ),
        pytest.param(
            "an-import-of-the-module-its-package-shadows",
            "delete",
            IMPORTED.format("core.py"),
            id="an-imported-module-a-package-attribute-shadows",
        ),
    ],
)
def test_a_lane_whose_tests_reach_a_changed_or_vanished_module_is_chosen(tmp_path, reach, change, reason):
    """A module one lane's tests reach and another lane reads as data: an edit chooses both, one through the import
    graph and one through its input. A delete or a move leaves the tests asking for a module no file holds, which
    fails their collection or the process they start, while the other lane's input keeps the path from counting as
    unknown; the lane is chosen all the same, whether its tests import the module, import it from its package, name it
    in a string as `python -m` takes it, or import the package that imports it. Where the tree after the change can't
    show the dependency (a namespace package's import of the regular package above it, a package initializer deleted
    so its folder still imports, a name the tests construct, a package attribute named like the module), the merge
    base's tree shows it."""
    repo = Scratch(tmp_path / "repo", "shadow")
    test, beside = REACHES[reach]
    repo.write("tests/alpha/test_alpha.py", test)
    for name, text in beside.items():
        repo.write(f"{DEMO}/{name}", text)
    repo.git("add", "-A")
    repo.git("commit", "-q", "--allow-empty", "-m", "the tests reach the module")
    module = repo.root / DEMO / "core.py"
    if change == "edit":
        module.write_text("def answer():\n    return 2\n", encoding="utf-8")
    elif change == "delete":
        module.unlink()
    elif change == "delete-init":
        (repo.root / DEMO / "__init__.py").unlink()
    else:
        repo.git("mv", f"{DEMO}/core.py", f"{DEMO}/kernel.py")
    done, record = repo.select()
    assert (done.returncode, record["selected"]) == (0, ["unit", "alpha", "beta"])
    assert record["lanes"]["alpha"]["reason"] == reason


# why: an initializer whose function imports `core`, as the CLI's `main` imports each subcommand; EXPORTS imports it
# as it loads
LAZY = '"""The demo package."""\n\n\ndef main():\n    from pluralis.demo import core\n\n    return core.answer()\n'
# why: each way the alpha test reaches the package, the initializer beside it, and whether a change to `core` chooses
# the lane
LOADS = {
    "a-module-below-the-package": ("from pluralis.demo import leaf\n", LAZY, False),
    "a-module-below-the-package-bound-alone": ("import pluralis.demo.leaf as leaf\n", LAZY, False),
    "a-module-below-the-package-by-its-dotted-name": ("import pluralis.demo.leaf\n", LAZY, True),
    "a-name-the-initializer-binds": ("from pluralis.demo import main\n", LAZY, True),
    "the-package-itself": ("import pluralis.demo\n", LAZY, True),
    "a-string-naming-the-package": ('PACKAGE = "pluralis.demo"\n', LAZY, True),
    "a-module-the-initializer-imports-as-it-loads": ("from pluralis.demo import leaf\n", EXPORTS, True),
}


@pytest.mark.assertion("SELECT-8")
@pytest.mark.parametrize("way", list(LOADS))
def test_an_initializer_above_an_imported_module_counts_for_what_its_load_runs(tmp_path, way):
    """Importing a module below a package runs the package's initializer as it loads, not the functions it defines,
    so a module only such a function imports doesn't choose the lane, while one the initializer imports as it loads
    does. Reading the CLI's initializer whole chose every lane for any CLI change, since its command imports every
    subcommand in a function. The initializer counts whole where the tests may call its functions: through a name it
    binds, `import package`, `import package.module`, which binds the package, or a string that names the package."""
    repo = Scratch(tmp_path / "repo", "shadow")
    test, initializer, whole = LOADS[way]
    repo.write("tests/alpha/test_alpha.py", test)
    repo.write(f"{DEMO}/__init__.py", initializer)
    repo.write(f"{DEMO}/leaf.py", '"""A module below the package."""\n')
    repo.git("add", "-A")
    repo.git("commit", "-q", "-m", "the tests reach the package")
    (repo.root / DEMO / "core.py").write_text("def answer():\n    return 2\n", encoding="utf-8")
    done, record = repo.select()
    assert (done.returncode, record["selected"]) == (0, ["unit", "alpha", "beta"] if whole else ["unit", "beta"])


GOLDEN = "demo/tests/goldens/core.json"
SHARED = "demo/tests/shared/fixture.json"
PACKAGE_DATA = f"{DEMO}/table.json"
SETTINGS = f"{DEMO}/tools/settings.toml"
MOVED = "demo/tests/goldens/table.json"
# why: a unit test inside the member with goldens in folders below it, one of which beta reads by path, a data file of
# the package the alpha test imports, and a tool folder in the package that no test runs or imports, with its settings
NEARBY = {
    "pytest.ini": "[pytest]\ntestpaths = tests demo\n",
    "demo/tests/test_core.py": "from pluralis.demo.core import answer\n",
    GOLDEN: "{}\n",
    SHARED: "{}\n",
    PACKAGE_DATA: "{}\n",
    f"{DEMO}/tools/tool.py": "import json\n",
    SETTINGS: "level = 1\n",
}
BESIDE_THE_PACKAGE = f'"{PACKAGE_DATA}" is data under {DEMO}, whose Python its tests run or import'
SETTINGS_UNREAD = f'"{SETTINGS}" is no lane\'s input and not documentation, so every lane runs'
SHARED_BY_PATH = f'"{SHARED}" is among its inputs'
EDIT = "changed\n"
# why: each change as the files it edits and the moves it makes, the lanes it chooses, and one lane's reason
DATA_CHANGES = {
    "a-golden-beside-a-unit-test": ({GOLDEN: EDIT}, (), ["unit"], ("alpha", NONE_OF.format(1))),
    "a-package-data-file": ({PACKAGE_DATA: EDIT}, (), ["unit", "alpha"], ("alpha", BESIDE_THE_PACKAGE)),
    "by-python-no-lane-reads": ({SETTINGS: EDIT}, (), ["unit", "alpha", "beta"], ("alpha", SETTINGS_UNREAD)),
    "a-moved-data-file": ({}, ((PACKAGE_DATA, MOVED),), ["unit", "alpha"], ("alpha", BESIDE_THE_PACKAGE)),
    "a-golden-another-lane-reads-by-path": ({SHARED: EDIT}, (), ["unit", "beta"], ("beta", SHARED_BY_PATH)),
    "a-moved-member": (
        {"pyproject.toml": '[tool.uv.workspace]\nmembers = ["pkg"]\n'},
        (("demo", "pkg"),),
        ["unit", "alpha", "beta"],
        ("beta", SETTINGS_UNREAD),
    ),
}


@pytest.mark.assertion("SELECT-9")
@pytest.mark.parametrize("case", list(DATA_CHANGES))
def test_a_data_file_counts_as_read_by_the_lanes_that_read_the_python_nearest_it(tmp_path, case):
    """A golden or a package's data names no module, so it chose every lane, the gpu lane's rented box among them. It
    counts as read by the lanes that run or import the Python in its folder or the nearest folder above it that holds
    Python, beside the lanes that read it otherwise: a golden below a unit test chooses the unit lane and any lane that
    reads it by path, a package's data the lanes that import the package, and a file whose nearest Python no lane reads
    every lane, though the package above it is imported. A moved data file counts under its old name, on the merge
    base's folders and members, so data moved with its whole member still credits its old folder's lanes."""
    edits, moves, selected, (lane, reason) = DATA_CHANGES[case]
    repo = Scratch(tmp_path / "repo", "shadow")
    table = TABLE.format(mode="shadow").replace('inputs = ["demo"]', 'inputs = ["demo/tests/shared"]')
    for name, text in {**NEARBY, "tools/lanes.toml": table}.items():
        repo.write(name, text)
    repo.git("add", "-A")
    repo.git("commit", "-q", "-m", "data beside the Python")
    for old, new in moves:
        repo.git("mv", old, new)
    for name, text in edits.items():
        repo.write(name, text)
    done, record = repo.select()
    assert (done.returncode, record["selected"], record["lanes"][lane]["reason"]) == (0, selected, reason)


@pytest.mark.assertion("SELECT-7")
def test_a_selection_reads_the_change_from_the_merge_base_not_head_or_the_base_refs_tip(tmp_path):
    """A clean feature branch carries its change in commits, and the base ref moves on after the branch leaves it; the
    change is every path between their merge base and the files on disk. A selection against HEAD would see no change
    and one against the base ref's tip would take main's later commits as the branch's own: the branch's commit to
    alpha's input chooses alpha, and main's later change to beta's test chooses nothing here."""
    repo = Scratch(tmp_path / "repo", "shadow")
    repo.git("switch", "-q", "-c", "feature")
    repo.write("data/alpha.txt", "the feature's data\n")
    repo.git("commit", "-q", "-am", "the feature changes alpha's input")
    repo.git("switch", "-q", "main")
    repo.write("tests/beta/test_beta.py", "import json\nimport os\n")
    repo.git("commit", "-q", "-am", "main moves on")
    repo.git("switch", "-q", "feature")
    done, record = repo.select()
    assert (done.returncode, record["dirty"], record["paths"]) == (0, False, ["data/alpha.txt"])
    assert (record["selected"], record["base"]) == (["unit", "alpha"], repo.base)


@pytest.mark.assertion("SELECT-2")
@pytest.mark.parametrize(
    ("deleted", "reason"),
    [
        pytest.param(
            "helper.py",
            "the lane runner or the pytest plugin loads pluralis.kit.helper, which no file holds",
            id="a-module-the-plugin-imports",
        ),
        pytest.param(
            "__init__.py",
            '"demo/src/pluralis/kit/__init__.py" is an input every lane reads',
            id="the-package-initializer-the-plugin-runs",
        ),
    ],
)
def test_a_module_the_machinery_loads_that_the_change_deletes_chooses_every_lane(tmp_path, deleted, reason):
    """Every lane's pytest loads the plugin, so a module the plugin loads that a change deletes fails or changes every
    lane's collection, though no lane's tests import it and a lane whose inputs hold every Python file keeps its path
    from counting as unknown. Every lane is chosen, for a module the plugin imports that no file holds, and for a
    package initializer the plugin ran before the change, which only the merge base's tree shows."""
    repo = Scratch(tmp_path / "repo", "shadow")
    table = TABLE.format(mode="shadow").replace('inputs = ["demo"]', 'inputs = ["**/*.py"]')
    repo.write("tools/lanes.toml", table.replace("machinery = []", 'machinery = ["demo/src/pluralis/kit/plugin.py"]'))
    repo.write("demo/src/pluralis/kit/__init__.py", '"""The kit the plugin comes from."""\n')
    repo.write("demo/src/pluralis/kit/plugin.py", "from pluralis.kit import helper\n")
    repo.write("demo/src/pluralis/kit/helper.py", "HELP = 1\n")
    repo.git("add", "-A")
    repo.git("commit", "-q", "-m", "a plugin")
    (repo.root / "demo/src/pluralis/kit" / deleted).unlink()
    done, record = repo.select()
    assert (done.returncode, record["selected"]) == (0, ["unit", "alpha", "beta"])
    assert record["lanes"]["alpha"]["reason"] == reason


@pytest.mark.assertion("SELECT-5")
@pytest.mark.parametrize(
    ("table", "message"),
    [
        pytest.param('inputs = ["../outside"]', "must be a list of repository paths", id="an-input-outside"),
        pytest.param('inputs = ["data/*.txt"]', "must be a list of repository paths", id="a-wildcard-in-a-folder"),
        pytest.param('inputs = ["**/a/b.txt"]', "must be a list of repository paths", id="a-folder-after-the-stars"),
    ],
)
def test_the_table_refuses_an_input_the_selection_cannot_read_as_written(tmp_path, table, message):
    """An input the selection would read otherwise than its author meant names files nobody intended, or none; the
    table refuses it by name, as it refuses a malformed path."""
    repo = Scratch(tmp_path / "repo", "shadow")
    repo.write("tools/lanes.toml", TABLE.format(mode="shadow").replace('inputs = ["data/alpha.txt"]', table))
    with pytest.raises(LaneTableError, match=message):
        load_lanes(repo.root)


@pytest.mark.assertion("SELECT-5")
@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        pytest.param('mode = "shadow"', 'mode = "fast"', "mode must be shadow", id="an-unknown-mode"),
        pytest.param('mode = "shadow"', 'mode = "live"', "is a change of its own", id="live-mode"),
        pytest.param('always = ["unit"]', 'always = ["gamma"]', "always must name lanes", id="an-unknown-lane"),
        pytest.param('docs = ["**/*.md"]\n', "", "needs a \\[select\\] table with", id="a-missing-key"),
        pytest.param('mode = "shadow"', 'mode = "shadow"\nfast = true', "has keys outside", id="an-unknown-key"),
    ],
)
def test_the_select_table_refuses_a_setting_it_cannot_read(tmp_path, old, new, message):
    """A mode, an always lane or a key the selection doesn't know would leave it guessing which lanes to run; the
    table refuses each by name, and select reports it as a usage error."""
    repo = Scratch(tmp_path / "repo", "shadow")
    repo.write("tools/lanes.toml", TABLE.format(mode="shadow").replace(old, new))
    with pytest.raises(LaneTableError, match=message):
        load_selection(repo.root, load_lanes(repo.root))
    command = [sys.executable, str(RUNNER), "select", "--base", "main"]
    assert subprocess.run(command, cwd=repo.root, capture_output=True, check=False).returncode == 64


@pytest.mark.assertion("SELECT-5")
@pytest.mark.parametrize(
    "flag",
    [
        pytest.param(("--seed", "0"), id="a-seed-of-0"),
        pytest.param(("--only", "pytest"), id="a-step"),
        pytest.param(("--coverage",), id="coverage"),
    ],
)
def test_select_refuses_a_lane_flag_one_given_as_0_among_them(tmp_path, flag):
    """A lane flag given to select would read as obeyed while select ignores it, so each is a usage error, one given
    as 0 as much as any other."""
    repo = Scratch(tmp_path / "repo", "shadow")
    command = [sys.executable, str(RUNNER), "select", "--base", "main", *flag]
    done = subprocess.run(command, cwd=repo.root, capture_output=True, text=True, check=False)
    assert (done.returncode, "select takes --base and --out-dir only" in done.stderr) == (64, True)


@pytest.mark.assertion("SELECT-6")
def test_every_path_the_real_table_names_is_a_file_or_folder_of_the_repository():
    """A misspelt input names nothing, so the lane that reads the misspelt file is never chosen for it; every plain
    path among the lanes' inputs and the select table's patterns names a tracked file or folder. A `**/` name pattern
    may name none today, as a configuration file rustfmt would read wherever one appears."""
    lanes = load_lanes(REPO)
    table = load_selection(REPO, lanes)
    listed = subprocess.run(["git", "ls-files"], cwd=REPO, capture_output=True, text=True, check=True).stdout
    tracked = {PurePosixPath(name) for name in listed.splitlines()}
    known = tracked | {folder for path in tracked for folder in path.parents}
    patterns = [
        *(i for lane in lanes.values() for i in lane.inputs),
        *table.every,
        *table.docs,
        *map(str, table.machinery),
    ]
    assert sorted(p for p in patterns if not p.startswith("**/") and PurePosixPath(p) not in known) == []
