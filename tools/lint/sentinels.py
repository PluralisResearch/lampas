"""Five repository sentinels, all but the fourth read from the syntax tree of every Python file.

1. `env-read`: no environment read anywhere under `node/engine/`. The engine has no settings model; the epoch
   manifest, the execution profile and the signed policy reach it through its ports, so an environment variable would
   be a lever outside them. `os.environ`, `os.getenv` and their kin, and the `dotenv` and `pydantic_settings`
   imports, are refused.
2. `patched-own-module`: no monkeypatching of our own code anywhere. `monkeypatch.setattr` and `delattr`,
   `unittest.mock.patch` and `patch.object`, and `mocker.patch`, aimed at a `pluralis` module or at a name imported
   from one, are refused. Setting or deleting an underscore attribute, with those or with the `setattr` and `delattr`
   builtins, is refused on any target that no import of another package binds, since a variable, a parameter or a
   call can hold our own object; another package's private attribute is patched through its import
   (`subprocess.Popen` after `import subprocess`). A test that needs a fake of our own code has found a wrong
   boundary. Only ports are faked.
3. `get-event-loop`: `asyncio.get_event_loop` nowhere, the telemetry sink included, whose per-file ruff exemption
   would otherwise lift the ban.
4. `test-ring-option`: `--test-ring`, the stage option that lets a greedy test ring's manifest serve, in no file under
   `node/` outside the engine that defines it, read as text in any language. That covers the daemon's tree
   (`node/nodelet/`), so the daemon's own command line never starts a stage as a test ring's; the test kit, the tests
   and the ring tools, which start test rings, sit outside `node/`.
5. `unstoppable-wait`: no `ThreadPoolExecutor` and no `time.sleep`, imported from the pool's own module or with a
   star too, and the module under any name its import binds, in the CLI's code (`cli/src/pluralis/cli/`) outside
   `stops.py`, which defines what replaces them, and the scripts the CLI copies to a box and runs there on their own
   (BOX_SCRIPTS), which read no stop of the laptop's. The operator's stop
   raises in the main thread alone, so a pool's worker reads it only through `stops.Threads` and the waits that look
   at it (`stops.pause`); a bare pool's block would wait on its workers' calls to their own bounds, an hour for the
   probe's listeners, with every box billing.
"""

import ast
import sys
from pathlib import PurePosixPath
from typing import Final, TypeGuard

from repo_files import Finding, arguments, read_text, report, repository_files

ENGINE = PurePosixPath("node/engine")
NODE = PurePosixPath("node")
CLI = PurePosixPath("cli/src/pluralis/cli")
STOPS = CLI / "stops.py"
# why: the box's halves of placement, copied to each box and run there by python3 alone, outside this process
BOX_SCRIPTS = frozenset({CLI / "placement" / name for name in ("probe.py", "route.py", "survey_box.py")})
TEST_RING_OPTION = "--test-ring"
OWN_ROOT = "pluralis"
ENV_ATTRIBUTES = frozenset({"environ", "environb", "getenv", "getenvb", "putenv", "unsetenv"})
ENV_MODULES = frozenset({"dotenv", "pydantic_settings"})
ATTRIBUTE_PATCHES = frozenset({"setattr", "delattr"})


def own_names(tree: ast.Module) -> set[str]:
    """The local names that a module binds to our own code.

    These are the roots of `import pluralis...` statements and the names imported from `pluralis`.
    """
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names |= {alias.asname or alias.name.split(".")[0] for alias in node.names if _is_own(alias.name)}
        elif isinstance(node, ast.ImportFrom) and node.module and _is_own(node.module):
            names |= {alias.asname or alias.name for alias in node.names}
    return names


def other_names(tree: ast.Module) -> set[str]:
    """The local names that a module binds to another package's code by an absolute import outside `pluralis`."""
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names |= {alias.asname or alias.name.split(".")[0] for alias in node.names if not _is_own(alias.name)}
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level and not _is_own(node.module):
            names |= {alias.asname or alias.name for alias in node.names}
    return names


def _is_own(module: str) -> bool:
    return module == OWN_ROOT or module.startswith(f"{OWN_ROOT}.")


def _root_name(node: ast.expr) -> str | None:
    while isinstance(node, ast.Attribute):
        node = node.value
    return node.id if isinstance(node, ast.Name) else None


def env_reads(tree: ast.Module) -> list[int]:
    """The lines that read or change the environment."""
    return sorted(node.lineno for node in ast.walk(tree) if _reads_environment(node))


def _reads_environment(node: ast.AST) -> TypeGuard[ast.Attribute | ast.Import | ast.ImportFrom]:
    if isinstance(node, ast.Attribute):
        return node.attr in ENV_ATTRIBUTES and _root_name(node.value) == "os"
    if isinstance(node, ast.ImportFrom) and node.module == "os":
        return any(alias.name in ENV_ATTRIBUTES for alias in node.names)
    return isinstance(node, ast.Import | ast.ImportFrom) and _imports_any(node, ENV_MODULES)


def _imports_any(node: ast.Import | ast.ImportFrom, modules: frozenset[str]) -> bool:
    if isinstance(node, ast.ImportFrom):
        return (node.module or "").split(".")[0] in modules
    return any(alias.name.split(".")[0] in modules for alias in node.names)


def own_patches(tree: ast.Module) -> list[int]:
    """The lines that monkeypatch or mock-patch our own code.

    A patch is of our own code when its target is a `pluralis` module or a name imported from one, and also when it
    sets or deletes an underscore attribute of a target whose root no import of another package binds: a variable, a
    parameter, an index or a call can hold one of our objects, and the private attribute says it does.
    """
    own, other = own_names(tree), other_names(tree)
    return sorted(
        node.lineno
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and (_patches_own_target(node, own) or _patches_private_attribute(node, other))
    )


def _patches_own_target(call: ast.Call, own: set[str]) -> bool:
    return _is_patch_call(call.func) and bool(call.args) and _is_own_target(call.args[0], own)


def _patches_private_attribute(call: ast.Call, other: set[str]) -> bool:
    match call.args:
        # why: the dotted form's first argument is a path, which `_is_own_target` reads, and its second the new value
        case [target, ast.Constant(value=str(name)), *_] if not isinstance(target, ast.Constant):
            return _names_an_attribute(call.func) and name.startswith("_") and _root_name(target) not in other
    return False


def _is_own_target(target: ast.expr, names: set[str]) -> bool:
    if isinstance(target, ast.Constant):
        return isinstance(target.value, str) and _is_own(target.value.split(":")[0])
    return _root_name(target) in names


def _is_patch_call(func: ast.expr) -> bool:
    if isinstance(func, ast.Name):
        return func.id == "patch"
    if isinstance(func, ast.Attribute) and func.attr in ATTRIBUTE_PATCHES:
        return _root_name(func.value) == "monkeypatch"
    return isinstance(func, ast.Attribute) and func.attr in {"patch", "object"}


def _names_an_attribute(func: ast.expr) -> bool:
    """Whether the call takes a target and an attribute's name: `setattr` and `delattr`, the builtins and the
    monkeypatch fixture's, and mock's `patch.object`."""
    if isinstance(func, ast.Name):
        return func.id in ATTRIBUTE_PATCHES
    if isinstance(func, ast.Attribute) and func.attr in ATTRIBUTE_PATCHES:
        return _root_name(func.value) == "monkeypatch"
    return isinstance(func, ast.Attribute) and func.attr == "object"


def get_event_loop_uses(tree: ast.Module) -> list[int]:
    """The lines that name `asyncio.get_event_loop`."""
    return sorted(node.lineno for node in ast.walk(tree) if _names_get_event_loop(node))


def _names_get_event_loop(node: ast.AST) -> TypeGuard[ast.Attribute | ast.ImportFrom]:
    if isinstance(node, ast.Attribute):
        return node.attr == "get_event_loop" and _root_name(node.value) == "asyncio"
    return (
        isinstance(node, ast.ImportFrom)
        and node.module == "asyncio"
        and any(a.name == "get_event_loop" for a in node.names)
    )


# why: each module a bare pool or sleep is imported from, the pool's own module among them, and the names that import
# it, a star among them
UNSTOPPABLE_IMPORTS: Final = {
    "concurrent.futures": frozenset({"ThreadPoolExecutor", "*"}),
    "concurrent.futures.thread": frozenset({"ThreadPoolExecutor", "*"}),
    "time": frozenset({"sleep", "*"}),
}


def unstoppable_waits(tree: ast.Module) -> list[int]:
    """The lines that name `ThreadPoolExecutor` or `time.sleep`, by an import, from the pool's own module or with a
    star among them, or by an attribute, `time` under any name an `import time` binds."""
    clocks = {"time"} | {
        alias.asname or alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for alias in node.names
        if alias.name == "time"
    }
    return sorted(node.lineno for node in ast.walk(tree) if _names_an_unstoppable_wait(node, clocks))


def _names_an_unstoppable_wait(node: ast.AST, clocks: set[str]) -> TypeGuard[ast.Attribute | ast.ImportFrom]:
    if isinstance(node, ast.ImportFrom):
        return bool(UNSTOPPABLE_IMPORTS.get(node.module or "", frozenset()) & {alias.name for alias in node.names})
    if isinstance(node, ast.Attribute):
        return node.attr == "ThreadPoolExecutor" or (node.attr == "sleep" and _root_name(node.value) in clocks)
    return False


def test_ring_options(text: str) -> list[int]:
    """The lines that name the stage option `--test-ring`."""
    return [number for number, line in enumerate(text.splitlines(), start=1) if TEST_RING_OPTION in line]


def main() -> int:
    """Check the given files, or every file in the repository: the syntax tree of each Python file, and the text of
    each file under `node/` outside the engine."""
    args = arguments(__doc__)
    findings: list[Finding] = []
    for path in repository_files(args.root, args.files):
        if NODE in path.parents and ENGINE not in path.parents and (node_text := read_text(args.root, path)):
            message = "only a test ring's launcher starts a stage with --test-ring; the daemon and the node never do"
            findings += [
                Finding(path=path, line=line, rule="test-ring-option", message=message)
                for line in test_ring_options(node_text)
            ]
        text = read_text(args.root, path) if path.suffix == ".py" else None
        if text is None:
            continue
        tree = ast.parse(text, filename=str(path))
        if ENGINE in path.parents:
            message = (
                "the engine reads no environment; its levers come through the manifest, the profile and its ports"
            )
            findings += [Finding(path=path, line=line, rule="env-read", message=message) for line in env_reads(tree)]
        message = (
            "a test fakes ports, never our own code, and patches another package's private attribute through its"
            " import; if it needs this, the boundary is wrong"
        )
        findings += [
            Finding(path=path, line=line, rule="patched-own-module", message=message) for line in own_patches(tree)
        ]
        message = "use asyncio.get_running_loop() inside a coroutine, or asyncio.run() at the entry point"
        findings += [
            Finding(path=path, line=line, rule="get-event-loop", message=message) for line in get_event_loop_uses(tree)
        ]
        if CLI in path.parents and path != STOPS and path not in BOX_SCRIPTS:
            message = (
                "the CLI's pools are stops.Threads and its sleeps stops.pause, which the operator's stop ends in a"
                " pool's worker"
            )
            findings += [
                Finding(path=path, line=line, rule="unstoppable-wait", message=message)
                for line in unstoppable_waits(tree)
            ]
    return report(findings, "sentinels")


if __name__ == "__main__":
    sys.exit(main())
