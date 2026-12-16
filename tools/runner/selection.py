"""Which lanes a change runs: `tools/check select --base REF`.

A lane reads every file below its paths, its inputs (tools/lanes.toml), every repository module its tests import,
transitively, which `import_graph` computes from the tests at selection time, so no copy of it in the table can go
stale, and every data file beside the Python it runs or imports, as the next paragraph bounds it. It computes them
twice, over the files on disk and over the merge base's tree, and a module or a folder of Python either reaches counts,
so a change that deletes or moves a module or a data file still chooses the lanes that read it before. A change
chooses every lane that reads one of the paths it touches; every lane, when it touches a path the table's `every` names
or a module the `machinery` files import as they load (the lane runner and the pytest plugin, which every lane runs
through); every lane, too, for a path no lane reads that the table's `docs` doesn't name, an unknown executable or
configuration file; every lane whose tests reach a repository module, by an import or a string that names it, that no
file of the tree holds, as after the change deleted or moved it, and every lane when the machinery loads one; and the
lanes `always` names, whatever it touches. The change is every path that differs between the merge base of REF and
HEAD and the files on disk, untracked files included and a rename under both its names, since the lanes test the files
on disk.

A data file is one that is neither Python nor documentation. It counts as read by each lane that runs or imports a
Python file in the data file's folder, or in the nearest folder above it that holds one, below the folder of the
workspace member that holds the data file. A package loads its data from its own folder and a test opens the goldens
beside it, so the member's folder bounds the walk: it ends inside the package for a package's data and inside the
member's tests for a test's goldens, while a file above the members, a script or a configuration file, may be read by
any lane. A data file outside every member, or whose nearest Python no lane runs or imports, isn't read this way, and
a file a lane opens by path from elsewhere is left to the lane's `inputs`.

The selection runs in shadow mode, the table's one mode for now: every lane runs, and the record names the lanes the
change wouldn't choose. Skipping them is live mode, a reviewed change of its own once the shadow week shows no skipped
lane that failed, with the gate the plan sets on it: a green full run within 26 hours on an ancestor of the base.
Operator lanes run on request and take no part. The record goes to `<out-dir>/selection.json`
(`selection.schema.json`); the selection prints `selected: <the chosen lanes>` and, last, `lanes: <the lanes to run>`.
"""

import configparser
import fnmatch
import io
import json
import subprocess
import tarfile
import tempfile
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path, PurePosixPath

from import_graph import ImportGraph, UnreadableSourceError
from pluralis.testing.lanes import Lane, SelectionTable, lane_of, matches

SCHEMA_VERSION = 1
RECORD = "selection.json"
# why: pytest's default python_files, which pytest.ini keeps, and the conftest files pytest loads above a test
TEST_FILES = ("test_*.py", "*_test.py", "conftest.py")


class BaseNotFoundError(LookupError):
    """The base the change is measured from names no commit."""

    def __init__(self, ref: str) -> None:
        super().__init__(f"--base {ref!r} names no commit")


@dataclass(frozen=True, slots=True, kw_only=True)
class Choice:
    """Whether a change chooses one lane, and why."""

    selected: bool
    reason: str


@dataclass(frozen=True, slots=True, kw_only=True)
class Change:
    """The paths that differ between the merge base of the base ref and HEAD and the files on disk."""

    base_ref: str
    base: str
    head: str
    dirty: bool
    paths: tuple[str, ...]


@dataclass(frozen=True, slots=True, kw_only=True)
class Readers:
    """The repository files each CI lane's tests import and the repository modules they reach that no file holds; each
    folder that holds a Python file, with the CI lanes that run or import one there, and the workspace members'
    folders; and the files the lane runner and the plugin load, with the modules those import that no file holds."""

    imports: Mapping[str, frozenset[PurePosixPath]]
    missing: Mapping[str, frozenset[str]]
    folders: Mapping[PurePosixPath, frozenset[str]]
    members: frozenset[PurePosixPath]
    machinery: frozenset[PurePosixPath]
    machinery_missing: frozenset[str]


def _git(root: Path, *args: str) -> bytes:
    return subprocess.run(["git", *args], cwd=root, capture_output=True, check=True).stdout


def _names(listed: bytes) -> list[str]:
    """Git's NUL-separated names, decoded with surrogateescape, so a name that isn't UTF-8 survives."""
    return [name.decode("utf-8", "surrogateescape") for name in listed.split(b"\0") if name]


def change(root: Path, base_ref: str) -> Change:
    """The change from the merge base of `base_ref` and HEAD to the files on disk."""
    command = ["git", "rev-parse", "--verify", "--quiet", "--end-of-options", f"{base_ref}^{{commit}}"]
    resolved = subprocess.run(command, cwd=root, capture_output=True, text=True, check=False)
    if resolved.returncode != 0:
        raise BaseNotFoundError(base_ref)
    base = _git(root, "merge-base", resolved.stdout.strip(), "HEAD").decode().strip()
    tracked = _names(_git(root, "diff", "--name-only", "--no-renames", "-z", "--end-of-options", base, "--"))
    untracked = _names(_git(root, "ls-files", "--others", "--exclude-standard", "-z"))
    return Change(
        base_ref=base_ref,
        base=base,
        head=_git(root, "rev-parse", "HEAD").decode().strip(),
        dirty=bool(_git(root, "status", "--porcelain")),
        paths=tuple(sorted({*tracked, *untracked})),
    )


def test_files(root: Path, lanes: Mapping[str, Lane], listed: Sequence[str]) -> dict[str, list[Path]]:
    """Each lane's test files among `listed`, the names of the files under `root`, by pytest's rule: the files of
    pytest's name patterns under its testpaths, each in the lane whose paths hold it, else the unit lane, with every
    conftest.py pytest loads above them."""
    ini = configparser.ConfigParser()
    ini.read(root / "pytest.ini", encoding="utf-8")
    testpaths = [PurePosixPath(path) for path in ini.get("pytest", "testpaths", fallback="").split()]
    owned: dict[str, set[Path]] = {name: set() for name in lanes}
    for name in listed:
        path = PurePosixPath(name)
        tested = any(path == top or top in path.parents for top in testpaths)
        if tested and any(fnmatch.fnmatchcase(path.name, pattern) for pattern in TEST_FILES):
            owned[lane_of(lanes, path)].add(root / path)
    for files in owned.values():
        above = {folder / "conftest.py" for file in files for folder in file.parents if folder.is_relative_to(root)}
        files.update(conftest for conftest in above if conftest.is_file())
    return {name: sorted(files) for name, files in owned.items()}


def readers(root: Path, lanes: Mapping[str, Lane], table: SelectionTable, base: str) -> Readers:
    """What each CI lane's tests import and what the machinery loads, as repository-relative paths, in the files on
    disk and in the tree of `base`, the merge base. A path either tree's tests reach counts, so a module the change
    deletes or moves, a package initializer it removes or a module a constructed name reached still counts for the
    lanes that read it before the change; the modules no file holds are the files on disk's."""
    now = _readers(
        root, lanes, table, _names(_git(root, "ls-files", "--cached", "--others", "--exclude-standard", "-z"))
    )
    with tempfile.TemporaryDirectory(prefix="select-base-") as folder:
        before = Path(folder).resolve()
        with tarfile.open(fileobj=io.BytesIO(_git(root, "archive", "--format=tar", base))) as archive:
            archive.extractall(before, filter="data")
        listed = _names(_git(root, "ls-tree", "-r", "--name-only", "-z", base))
        try:  # boundary: a file of the base that doesn't parse is named as git names a file of a commit
            then = _readers(before, lanes, table, listed)
        except UnreadableSourceError as error:
            raise UnreadableSourceError(Path(f"{base}:{error.file.relative_to(before).as_posix()}")) from error
    empty = frozenset[str]()
    return Readers(
        imports={name: paths | then.imports[name] for name, paths in now.imports.items()},
        missing=now.missing,
        folders={
            folder: now.folders.get(folder, empty) | then.folders.get(folder, empty)
            for folder in now.folders.keys() | then.folders.keys()
        },
        members=now.members | then.members,
        machinery=now.machinery | then.machinery,
        machinery_missing=now.machinery_missing,
    )


def _readers(root: Path, lanes: Mapping[str, Lane], table: SelectionTable, listed: Sequence[str]) -> Readers:
    """What each CI lane's tests import and what the machinery loads in one tree, the files `listed` under `root`."""
    graph = ImportGraph(root)
    tests = test_files(root, lanes, listed)
    reached = {name: graph.reached(tests[name]) for name in ci_lanes(lanes)}
    imports = {name: _relative(root, reach.files) for name, reach in reached.items()}
    missing = {name: reach.missing for name, reach in reached.items()}
    folders: dict[PurePosixPath, set[str]] = {
        PurePosixPath(name).parent: set() for name in listed if PurePosixPath(name).suffix == ".py"
    }
    for name, files in imports.items():
        for file in files:
            folders.setdefault(file.parent, set()).add(name)
    loaded = graph.reached((root / path for path in table.machinery), eager=True)
    return Readers(
        imports=imports,
        missing=missing,
        folders={folder: frozenset(names) for folder, names in folders.items()},
        members=_relative(root, (source.parent for source in graph.sources)),
        machinery=_relative(root, loaded.files),
        machinery_missing=loaded.missing,
    )


def _relative(root: Path, files: Iterable[Path]) -> frozenset[PurePosixPath]:
    top = root.resolve()
    return frozenset(PurePosixPath(file.relative_to(top).as_posix()) for file in files if file.is_relative_to(top))


def ci_lanes(lanes: Mapping[str, Lane]) -> list[str]:
    """The lanes a landing can run, in the table's order: every lane but an operator's or one not built yet."""
    return [name for name, lane in lanes.items() if lane.kind != "operator" and lane.unsupported is None]


def choose(paths: Sequence[str], lanes: Mapping[str, Lane], table: SelectionTable, read: Readers) -> dict[str, Choice]:
    """Each CI lane with whether a change of `paths` chooses it and why, the first path that does giving the reason."""
    names = ci_lanes(lanes)
    reasons: dict[str, str] = {name: "every change runs it" for name in table.always if name in names}
    if read.machinery_missing:
        loaded = min(read.machinery_missing)
        reasons.update(
            dict.fromkeys(names, f"the lane runner or the pytest plugin loads {loaded}, which no file holds")
        )
    for name in names:
        if read.missing[name]:
            reasons.setdefault(name, f"its tests reach {min(read.missing[name])}, which no file of the tree holds")
    for path in paths:
        for name, why in _readings(PurePosixPath(path), names, lanes, table, read).items():
            reasons.setdefault(name, f"{json.dumps(path)} {why}")
    none_of = (
        f"none of the {len(paths)} changed paths is under its paths, among its inputs, imported by its tests or data"
        " beside the Python they reach"
    )
    return {name: Choice(selected=name in reasons, reason=reasons.get(name, none_of)) for name in names}


def _readings(
    relative: PurePosixPath, names: Sequence[str], lanes: Mapping[str, Lane], table: SelectionTable, read: Readers
) -> dict[str, str]:
    """Each CI lane that reads one changed path, with how it reads it."""
    if any(matches(pattern, relative) for pattern in table.every) or relative in read.machinery:
        return dict.fromkeys(names, "is an input every lane reads")
    reading = {name: why for name in names if (why := _reads(lanes[name], read.imports[name], relative))}
    if any(matches(pattern, relative) for pattern in table.docs):
        return reading
    if relative.suffix != ".py" and (folder := _python_folder(read, relative)) is not None:
        beside = [name for name in names if name in read.folders[folder]]
        reading = {**dict.fromkeys(beside, f"is data under {folder}, whose Python its tests run or import"), **reading}
    return reading or dict.fromkeys(names, "is no lane's input and not documentation, so every lane runs")


def _python_folder(read: Readers, relative: PurePosixPath) -> PurePosixPath | None:
    """The folder nearest a file that holds a Python file, the file's own or one above it, below the workspace
    member's folder that holds the file; None when no member holds it or no folder below the member holds Python."""
    member = next((folder for folder in relative.parents if folder in read.members), None)
    if member is None:
        return None
    return next((folder for folder in relative.parents if member in folder.parents and folder in read.folders), None)


def _reads(lane: Lane, imports: frozenset[PurePosixPath], relative: PurePosixPath) -> str | None:
    """How a lane reads a path, or None when it doesn't."""
    if lane.contains(relative):
        return "is under its paths"
    if any(matches(pattern, relative) for pattern in lane.inputs):
        return "is among its inputs"
    return "is imported by its tests" if relative in imports else None


def select_main(root: Path, base_ref: str, out_dir: Path, *, lanes: Mapping[str, Lane], table: SelectionTable) -> int:
    """Choose the lanes, write the record and print it; exit 0."""
    measured = change(root, base_ref)
    names = ci_lanes(lanes)
    try:  # boundary: a test file that doesn't parse leaves its imports unknown, so every lane runs and names it
        choices = choose(measured.paths, lanes, table, readers(root, lanes, table, measured.base))
    except UnreadableSourceError as error:
        choices = {name: Choice(selected=True, reason=f"{error}, so every lane runs") for name in names}
    chosen = [name for name, choice in choices.items() if choice.selected]
    record = {
        "schema_version": SCHEMA_VERSION,
        "mode": table.mode,
        **asdict(measured),
        "lanes": {name: asdict(choice) for name, choice in choices.items()},
        "selected": chosen,
        "run": names,
        "would_skip": [name for name in names if name not in chosen],
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / RECORD
    path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(f"tools/check select: {table.mode} mode, every lane runs; the lanes it would skip are recorded")
    print(f"  {len(measured.paths)} changed paths from {measured.base[:12]}, the merge base of {base_ref} and HEAD")
    for name, choice in choices.items():
        print(f"  {'chosen' if choice.selected else 'would skip':<10} {name:<10} {choice.reason}")
    print(f"  result: {path}")
    print(f"selected: {' '.join(chosen)}")
    print(f"lanes: {' '.join(names)}")
    return 0
