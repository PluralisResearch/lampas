"""The gate-fixer's guard, fed hook JSON directly. Agent frontmatter hooks run only after the folder-trust prompt."""

import json
import runpy
import subprocess
import sys
from pathlib import Path

import pytest

GUARD = Path(__file__).resolve().parents[2] / ".claude" / "hooks" / "fixer_guard.py"
INPUT_LIMIT = runpy.run_path(str(GUARD))["INPUT_LIMIT"]
# why: the reviewers' input, a command beside an extra field nested 10,000 arrays deep, past the depth at which
# Python's json parser raises RecursionError instead of a ValueError
NESTED = '{"tool_name": "Bash", "tool_input": {"command": "git push"}, "extra": ' + "[" * 10_000 + "]" * 10_000 + "}"


def ask(call: dict) -> subprocess.CompletedProcess[str]:
    """Feed one hook call to the guard."""
    return subprocess.run(
        [sys.executable, str(GUARD)], input=json.dumps(call), capture_output=True, text=True, check=False
    )


def edit(old: str, new: str) -> dict:
    """An Edit call replacing `old` with `new`."""
    return {"tool_name": "Edit", "tool_input": {"file_path": "x.py", "old_string": old, "new_string": new}}


def bash(command: str) -> dict:
    """A Bash call."""
    return {"tool_name": "Bash", "tool_input": {"command": command}}


def _status_call(size: int) -> str:
    """A Bash call of exactly `size` bytes whose command is `git status` with one long plain argument, which the
    gate-fixer may run."""
    frame = json.dumps(bash("git status "))
    return frame.replace('"git status "', '"git status ' + "x" * (size - len(frame)) + '"')


@pytest.mark.assertion("FIXER-1")
@pytest.mark.parametrize(
    ("call", "reason"),
    [
        pytest.param(edit("import os", "import os  # noqa: F401"), "adds noqa", id="adds-noqa"),
        pytest.param(edit("x = f()", "x = f()  # type: ignore[x]"), "adds type: ignore", id="adds-type-ignore"),
        pytest.param(
            edit("x = f()", "x = f()  # pyright: ignore[reportX]"), "adds pyright: ignore", id="adds-pyright-ignore"
        ),
        pytest.param(edit("fn f() {}", "#[allow(dead_code)]\nfn f() {}"), "adds #[allow", id="adds-allow"),
        pytest.param(edit("//! Docs.", "//! Docs.\n#![allow(missing_docs)]"), "adds #![allow", id="adds-crate-allow"),
        pytest.param(
            edit("fn f() {}", '#[expect(dead_code, reason = "x")]\nfn f() {}'), "adds #[expect", id="adds-expect"
        ),
        pytest.param(bash("rm -rf out"), "runs only", id="other-command"),
        pytest.param(bash("tools/check lint; rm -rf out"), "runs only", id="chained-with-semicolon"),
        pytest.param(bash("git diff && curl example.org"), "runs only", id="chained-with-and"),
        pytest.param(bash("git status | sh"), "runs only", id="piped"),
        pytest.param(bash("git push"), "runs only", id="git-push"),
        pytest.param(bash("git diff --output=node/engine/src/x.py"), "writes a file", id="git-diff-output"),
    ],
)
def test_the_guard_refuses_suppressions_and_unlisted_commands(call, reason):
    """The cheap model may not silence a gate or run a command its job does not need; each refusal exits 2 with
    its reason on stderr."""
    result = ask(call)
    assert result.returncode == 2
    assert reason in result.stderr


@pytest.mark.assertion("FIXER-1")
@pytest.mark.parametrize(
    "call",
    [
        pytest.param(edit("import sys\nimport os", "import os\nimport sys"), id="clean-edit"),
        pytest.param(
            edit("x = 1  # noqa: F401  # why: kept", "x = 1  # noqa: F401  # why: kept still"), id="existing-noqa"
        ),
        pytest.param(bash("tools/check lint"), id="lint-lane"),
        pytest.param(bash("tools/check fix"), id="fix-mode"),
        pytest.param(bash("tools/check rust --only fmt --only clippy"), id="rust-steps"),
        pytest.param(bash("git diff HEAD~1 --stat"), id="git-diff"),
        pytest.param(bash("git status"), id="git-status"),
        pytest.param({"tool_name": "Read", "tool_input": {"file_path": "x.py"}}, id="read"),
    ],
)
def test_the_guard_allows_the_gate_fixers_own_work(call):
    """The control case checks that the edits and commands the gate-fixer's job needs pass with exit 0."""
    result = ask(call)
    assert (result.returncode, result.stderr) == (0, "")


@pytest.mark.assertion("HOOK-2")
@pytest.mark.parametrize(
    ("stdin", "expected"),
    [
        pytest.param("", 2, id="empty"),
        pytest.param("tools/check lint", 2, id="not-json"),
        pytest.param('["tools/check lint"]', 2, id="not-an-object"),
        pytest.param(NESTED, 2, id="nested-ten-thousand-arrays-deep"),
        pytest.param(_status_call(INPUT_LIMIT + 1), 2, id="one-byte-over-the-input-bound"),
        pytest.param(_status_call(INPUT_LIMIT), 0, id="at-the-input-bound"),
    ],
)
def test_the_guard_refuses_a_call_it_cannot_read(stdin, expected):
    """A guard that crashes on its input exits 1, which Claude Code does not treat as a block, so the gate-fixer's call
    would run unchecked. A call the guard cannot read is refused with exit 2, with no traceback. A call nested
    deeper than the parser can go raised RecursionError and exited 1; a call over the input bound is refused unread,
    and a call at the bound is read and judged."""
    result = subprocess.run([sys.executable, str(GUARD)], input=stdin, capture_output=True, text=True, check=False)
    assert (result.returncode, "Traceback" in result.stderr) == (expected, False), result.stderr[-300:]
