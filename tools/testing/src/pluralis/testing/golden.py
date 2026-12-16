"""A golden is committed bytes that a test compares with what the code produces. One explicit command rewrites them.

`golden(path, actual, render=...)` passes when the file holds exactly `actual` and fails with a unified diff of the two
renderings otherwise, so a reviewer reads the change as fields, not as bytes. `pytest --update-goldens` rewrites the
file instead and reports the test as skipped, never passed; the plugin refuses the flag when `CI` is set, so a golden
changes only in a reviewed commit. A missing golden fails and names the command.
"""

import difflib
from collections.abc import Callable
from pathlib import Path
from typing import Protocol

import pytest

UPDATE_FLAG = "--update-goldens"


class GoldenCheck(Protocol):
    """Compare `actual` with the golden at `path`, or rewrite it under `--update-goldens`."""

    def __call__(self, path: Path, actual: bytes, *, render: Callable[[bytes], str]) -> None: ...


def compare(path: Path, actual: bytes, *, render: Callable[[bytes], str], update: bool) -> None:
    """Rewrite the golden and skip when `update`; otherwise fail unless the file holds exactly `actual`."""
    if update:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(actual)
        pytest.skip(f"golden {path.name} rewritten; review the diff before committing it")
    if not path.is_file():
        pytest.fail(f"{path}: no golden; run the lane's pytest command with {UPDATE_FLAG} and review the file")
    expected = path.read_bytes()
    if expected != actual:
        diff = difflib.unified_diff(
            render(expected).splitlines(), render(actual).splitlines(), "golden", "produced", lineterm=""
        )
        pytest.fail(f"{path}: the produced bytes differ from the golden\n" + "\n".join(diff))


@pytest.fixture
def golden(request: pytest.FixtureRequest) -> GoldenCheck:
    """The golden check bound to this run's update flag."""
    update = bool(request.config.getoption(UPDATE_FLAG))

    def check(path: Path, actual: bytes, *, render: Callable[[bytes], str]) -> None:
        compare(path, actual, render=render, update=update)

    return check
