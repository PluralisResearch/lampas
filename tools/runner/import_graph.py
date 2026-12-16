"""The repository modules a set of Python files imports, transitively, read from their source without running it.

The lane selection (`selection.py`) asks which repository files a lane's tests reach. A name resolves to a repository
file when it lies under a workspace member's `src/` folder (the `pluralis.*` packages), or, for a file outside a
package (a test, a script of `tools/runner`), beside the importing file, as Python resolves a script's sibling.
Importing a module runs every package's `__init__.py` above it, so those count too, and a relative import resolves
from the importing file's package. An exact string that names a repository module counts as an import of it, since
tests and the test kit start processes with `python -m <module>` and load kernels with `importlib.import_module(name)`;
a string that names a package reaches every module in it, since the name may be the head of a submodule built at run
time. A name that resolves outside the repository, the standard library or a locked package, ends there: the lockfile
is every lane's input. A name under one of the repository's own packages, imported or named by a string, that no file
of the tree holds, a module the change deleted or moved, is kept as missing, so the lanes whose tests still reach it
can be chosen. A name below a module is an attribute of it, and a name below a package is one when the package's
`__init__.py` defines it, or may (a star import, a module `__getattr__`); otherwise it names a submodule that is gone.

An `__init__.py` above an imported module counts for what its load runs. Importing `pluralis.cli.nsight`, or `nsight`
from `pluralis.cli`, runs the initializer's top level, so from it, and from each file reached only through it, the walk
follows what `eager` follows: imports outside function bodies and no string. Like `eager`, it leaves out a function the
top level calls as it loads. It counts in full when the code may use its names: `from pluralis.cli import name` of a
name it binds, `import pluralis.cli`, `import pluralis.cli.nsight`, which binds `pluralis`, and a string that names the
package.

`eager` keeps only what loading a module runs: imports outside function bodies, and no string. It serves the modules
every lane loads, the lane runner and the test kit's pytest plugin, whose imports inside functions run only for one
option. The graph takes the shape of grimp, import-linter's graph builder: modules as nodes and imports as edges read
from each file's syntax tree. It is written here because the tests are no package grimp can load, and grimp reads no
string.
"""

import ast
import re
import tomllib
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

DOTTED = re.compile(r"^[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)+$")
INIT = "__init__.py"


class UnreadableSourceError(ValueError):
    """A file the graph reaches doesn't parse as Python, so its imports are unknown."""

    def __init__(self, file: Path) -> None:
        self.file = file
        super().__init__(f"{file} doesn't parse as Python")


@dataclass(frozen=True, slots=True)
class _Edges:
    """What one file imports: the repository files whose code it may run, the package initializers it only loads, and
    the repository names no file holds."""

    runs: frozenset[Path] = field(default_factory=frozenset[Path])
    loads: frozenset[Path] = field(default_factory=frozenset[Path])
    missing: frozenset[str] = field(default_factory=frozenset[str])


@dataclass(frozen=True, slots=True)
class Reach:
    """What a set of files imports, transitively: the repository files, and the repository names no file holds."""

    files: frozenset[Path]
    missing: frozenset[str]


class ImportGraph:
    """The import edges among one repository's Python files, each file read and parsed at most once per kind."""

    def __init__(self, root: Path) -> None:
        self.root = root
        workspace = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["tool"]["uv"]["workspace"]
        self.sources = [(root / str(member) / "src").resolve() for member in workspace["members"]]
        # invariant: the top-level package names the members' sources hold, `pluralis` alone today; an import under
        # one of them is the repository's own, so one that resolves to no file is missing rather than a library's
        self.packages = frozenset(
            child.name for source in self.sources if source.is_dir() for child in source.iterdir() if child.is_dir()
        )
        self._edges: dict[tuple[Path, bool], _Edges] = {}
        self._defined: dict[Path, frozenset[str] | None] = {}

    def reached(self, files: Iterable[Path], *, eager: bool = False) -> Reach:
        """Every repository file that `files` import, transitively, `files` included, and the repository names they
        import that no file of the tree holds. A file reached only as a loaded initializer, or only through one, is
        read as `eager` reads every file."""
        runs: set[Path] = set()
        loads: set[Path] = set()
        todo = [(file.resolve(), True) for file in files]
        while todo:
            file, whole = todo.pop()
            if file in runs or (not whole and file in loads) or not file.is_file():
                continue
            (runs if whole else loads).add(file)
            edges = self._parsed(file, eager=eager or not whole)
            todo += [(path, whole) for path in edges.runs]
            todo += [(path, False) for path in edges.loads]
        missing = {name for file in runs for name in self._parsed(file, eager=eager).missing}
        missing |= {name for file in loads - runs for name in self._parsed(file, eager=True).missing}
        return Reach(files=frozenset(runs | loads), missing=frozenset(missing))

    def _parsed(self, file: Path, *, eager: bool) -> _Edges:
        key = (file, eager)
        if key not in self._edges:
            try:  # boundary: a file that doesn't parse can't show its imports; the caller decides what that means
                tree = ast.parse(file.read_bytes(), filename=str(file))
            except (SyntaxError, ValueError) as error:
                raise UnreadableSourceError(file) from error
            runs: set[Path] = set()
            loads: set[Path] = set()
            missing: set[str] = set()
            for node in _nodes(tree, eager=eager):
                ran, loaded, absent = self._resolve(node, file)
                runs.update(ran)
                loads.update(loaded)
                missing.update(absent)
            self._edges[key] = _Edges(runs=frozenset(runs), loads=frozenset(loads), missing=frozenset(missing))
        return self._edges[key]

    def _resolve(self, node: ast.AST, file: Path) -> tuple[list[Path], list[Path], list[str]]:
        """The repository files whose code one import, or one string naming a module, may run from `file`, the package
        initializers it only loads, and the repository names it imports or names that no file holds."""
        runs: list[Path] = []
        loads: list[Path] = []
        names: list[str] = []
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
            for alias in node.names:
                above, module = self._module(alias.name, file)
                # why: `import a.b` binds `a`, through which the code may reach a's names; `import a.b as m` binds b
                (loads if alias.asname else runs).extend(above)
                runs += module
        elif isinstance(node, ast.ImportFrom):
            base = self._base(node, file)
            # why: `from package import name` names a submodule or an attribute, and only a submodule is a file
            names = [base, *(f"{base}.{alias.name}" for alias in node.names if alias.name != "*")]
            above, package = self._module(base, file)
            used = any(not self._submodule(base, alias.name, file) for alias in node.names)
            loads += above
            (runs if used else loads).extend(package)
            for name in names[1:]:
                below, module = self._module(name, file)
                loads += below
                runs += module
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and DOTTED.match(node.value):
            above, target = self._find(node.value, file)
            folder = target.parent if target is not None and target.name == INIT else target
            runs += folder.rglob("*.py") if folder is not None and folder.is_dir() else []
            runs += [target] if target is not None and target.is_file() else []
            loads += above
            names = [node.value]
        return runs, loads, [name for name in names if self._vanished(name, file)]

    def _submodule(self, base: str, name: str, file: Path) -> bool:
        """Whether `from base import name` imports a module below the package `base` whose initializer can't bind
        `name` first, so the import only loads the initializer."""
        package = self._target(base, file)
        if name == "*" or package is None or package.name != INIT or self._target(f"{base}.{name}", file) is None:
            return False
        defined = self._defines(package)
        return defined is not None and name not in defined

    def _vanished(self, name: str, file: Path) -> bool:
        """Whether `name`, under one of the repository's own packages, names a module that no file holds: no prefix of
        it resolves, or its longest prefix that does is a package whose `__init__.py` doesn't define the next part."""
        parts = name.split(".")
        if parts[0] not in self.packages:
            return False
        depth, target = next(
            (
                (depth, found)
                for depth in range(len(parts), 0, -1)
                if (found := self._target(".".join(parts[:depth]), file)) is not None
            ),
            (0, None),
        )
        if depth == len(parts):
            return False
        if target is None or target.is_dir():
            return True
        if target.name != INIT:
            return False  # why: a name below a module is an attribute of it, never a file
        defined = self._defines(target)
        return defined is not None and parts[depth] not in defined

    def _target(self, name: str, file: Path) -> Path | None:
        """The file a module name resolves to, a namespace package's folder, or None when it resolves to neither."""
        return self._find(name, file)[1]

    def _defines(self, init: Path) -> frozenset[str] | None:
        """The names a package's `__init__.py` binds as it loads, outside function and class bodies, or None when it
        may bind any (a star import, a module `__getattr__`). A name it imports from the package itself, as
        `from . import name` does, is a submodule, which only a file holds, so that import binds nothing here."""
        if init not in self._defined:
            try:  # boundary: a package whose __init__.py doesn't parse can't show its names; the caller decides
                tree = ast.parse(init.read_bytes(), filename=str(init))
            except (SyntaxError, ValueError) as error:
                raise UnreadableSourceError(init) from error
            own = self._package(init.parent)
            names: set[str] = set()
            unknown = False
            todo: list[ast.AST] = list(tree.body)
            while todo:
                node = todo.pop()
                if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
                    names.add(node.name)
                    unknown = unknown or node.name == "__getattr__"
                elif isinstance(node, ast.Import | ast.ImportFrom):
                    unknown = unknown or any(alias.name == "*" for alias in node.names)
                    if not (isinstance(node, ast.ImportFrom) and self._base(node, init) == own):
                        names.update((alias.asname or alias.name).split(".")[0] for alias in node.names)
                elif isinstance(node, ast.Assign | ast.AnnAssign | ast.AugAssign):
                    targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                    names.update(
                        name.id for target in targets for name in ast.walk(target) if isinstance(name, ast.Name)
                    )
                else:
                    # why: an `if`, `try` or `with` at the top level binds its body's names as the module loads
                    kinds = ast.stmt | ast.excepthandler | ast.match_case
                    todo.extend(child for child in ast.iter_child_nodes(node) if isinstance(child, kinds))
            self._defined[init] = None if unknown else frozenset(names)
        return self._defined[init]

    def _base(self, node: ast.ImportFrom, file: Path) -> str:
        """The absolute name a from-import in `file` imports from."""
        return self._relative(node, file) if node.level else node.module or ""

    def _relative(self, node: ast.ImportFrom, file: Path) -> str:
        """The absolute name of a relative import's base, from the source folder that holds `file`."""
        package = file.parent
        for _ in range(node.level - 1):
            package = package.parent
        name = self._package(package)
        if name is None:
            return node.module or ""
        return ".".join(part for part in (name, node.module) if part)

    def _package(self, folder: Path) -> str | None:
        """The dotted name of a package's folder, from the source folder that holds it; None outside every source."""
        source = next((root for root in self.sources if folder.is_relative_to(root)), None)
        return None if source is None else ".".join(folder.relative_to(source).parts)

    def _module(self, name: str, file: Path) -> tuple[list[Path], list[Path]]:
        """The files importing `name` loads: each package's `__init__.py` on the way down, and the module itself, from
        a member's sources, or beside `file` for a script's sibling. A compiled module stands as its type stub, the
        `.pyi` beside it, as the transport's bridge does, since the binary is built, not tracked. A namespace package
        has no file of its own, but importing it runs the `__init__.py` of each regular package above it. A name that
        is no repository module, a library's or an attribute's, yields no module."""
        above, target = self._find(name, file)
        return above, [target] if target is not None and target.is_file() else []

    def _find(self, name: str, file: Path) -> tuple[list[Path], Path | None]:
        """The `__init__.py` files of the regular packages above `name`, and what `name` resolves to: a module's file,
        a regular package's `__init__.py` or a compiled module's stub, else a namespace package's folder, else None.
        A module or a regular package in any source wins over a namespace folder in an earlier one, as in Python."""
        parts = [part for part in name.split(".") if part]
        bases = [*self.sources, file.parent] if parts else []
        for base in bases:
            module = base.joinpath(*parts)
            candidates = (module / INIT, module.with_suffix(".py"), module.with_suffix(".pyi"))
            target = next((candidate for candidate in candidates if candidate.is_file()), None)
            if target is not None:
                return _above(base, parts), target
        folder = next((base for base in bases if base.joinpath(*parts).is_dir()), None)
        return ([], None) if folder is None else (_above(folder, parts), folder.joinpath(*parts))


def _above(base: Path, parts: list[str]) -> list[Path]:
    """The `__init__.py` of each regular package above the module `parts` names, from the source folder `base`."""
    return [init for depth in range(1, len(parts)) if (init := base.joinpath(*parts[:depth], INIT)).is_file()]


def _nodes(tree: ast.Module, *, eager: bool) -> Iterator[ast.AST]:
    """The import nodes of a module, and its string constants unless `eager`; `eager` leaves out function bodies."""
    todo: list[ast.AST] = [tree]
    while todo:
        node = todo.pop()
        if isinstance(node, ast.Import | ast.ImportFrom) or (isinstance(node, ast.Constant) and not eager):
            yield node
        if not (eager and isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda)):
            todo.extend(ast.iter_child_nodes(node))
