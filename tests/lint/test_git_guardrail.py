"""The git guardrail hook as Claude Code runs it. It is the command `.claude/settings.json` registers, fed hook JSON,
on a PATH that holds the Python interpreter and no other tool, as a bare box does. No git operation runs."""

import json
import runpy
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
SETTINGS = json.loads((REPO / ".claude" / "settings.json").read_text(encoding="utf-8"))
[HOOK] = [
    hook["command"]
    for entry in SETTINGS["hooks"]["PreToolUse"]
    if entry["matcher"] == "Bash"
    for hook in entry["hooks"]
]
BLOCKED, ALLOWED = 2, 0
INPUT_LIMIT = runpy.run_path(str(REPO / ".claude" / "hooks" / "git_guardrail.py"))["INPUT_LIMIT"]
# why: the reviewers' input, a dangerous command beside an extra field nested 10,000 arrays deep, past the depth at
# which Python's json parser raises RecursionError instead of a ValueError
NESTED = '{"tool_name": "Bash", "tool_input": {"command": "git push"}, "extra": ' + "[" * 10_000 + "]" * 10_000 + "}"


def _echo_call(size: int) -> str:
    """A Bash call of exactly `size` bytes whose command is a harmless echo."""
    frame = json.dumps({"tool_name": "Bash", "tool_input": {"command": "echo "}})
    return frame.replace('"echo "', '"echo ' + "x" * (size - len(frame)) + '"')


@pytest.fixture(scope="module")
def bare_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A PATH folder holds the Python interpreter as `python3` and nothing else, with no jq and no grep."""
    folder = tmp_path_factory.mktemp("bare-path")
    (folder / "python3").symlink_to(sys.executable)
    return folder


@pytest.mark.assertion("HOOK-1")
@pytest.mark.parametrize(
    ("command", "expected"),
    [
        pytest.param("git push origin main", BLOCKED, id="push"),
        pytest.param("git -C . push origin main", BLOCKED, id="push-after-a-global-option"),
        pytest.param("git --git-dir=.git push", BLOCKED, id="push-after-an-equals-option"),
        pytest.param("git push --force-with-lease origin x", BLOCKED, id="push-with-reordered-flags"),
        pytest.param("git commit --no-verify -m test", BLOCKED, id="no-verify"),
        pytest.param("git checkout -- .", BLOCKED, id="checkout-everything"),
        pytest.param("git restore .", BLOCKED, id="restore-everything"),
        pytest.param("git clean -fdx", BLOCKED, id="forced-clean"),
        pytest.param("git branch -D topic", BLOCKED, id="force-delete-branch"),
        pytest.param("git reset --hard HEAD~1", BLOCKED, id="hard-reset"),
        pytest.param("git reset --keep HEAD~1", ALLOWED, id="keep-reset"),
        pytest.param("git log --grep push", ALLOWED, id="push-as-a-search-word"),
        pytest.param("git branch -d topic", ALLOWED, id="safe-branch-delete"),
        pytest.param("echo done", ALLOWED, id="not-git"),
    ],
)
def test_the_guardrail_blocks_only_the_dangerous_git_commands(command, expected, bare_path):
    """An agent must never push or discard work on its own; each dangerous form exits 2, naming the rule and not the
    command, and the near misses pass so the hook does not train agents to work around it. The hook runs as its
    settings entry runs it, with no tool on PATH but Python. Without jq, the shell hook read no command and let
    every command through."""
    stdin = json.dumps({"tool_name": "Bash", "tool_input": {"command": command}})
    env = {"PATH": str(bare_path), "CLAUDE_PROJECT_DIR": str(REPO)}
    result = subprocess.run(["/bin/sh", "-c", HOOK], input=stdin, env=env, capture_output=True, text=True, check=False)
    assert result.returncode == expected, result.stderr
    assert command not in result.stderr


@pytest.mark.assertion("HOOK-2")
@pytest.mark.parametrize(
    ("stdin", "expected"),
    [
        pytest.param("", BLOCKED, id="empty"),
        pytest.param("git push", BLOCKED, id="not-json"),
        pytest.param('["git push"]', BLOCKED, id="not-an-object"),
        pytest.param(NESTED, BLOCKED, id="nested-ten-thousand-arrays-deep"),
        pytest.param(_echo_call(INPUT_LIMIT + 1), BLOCKED, id="one-byte-over-the-input-bound"),
        pytest.param(_echo_call(INPUT_LIMIT), ALLOWED, id="at-the-input-bound"),
    ],
)
def test_the_guardrail_refuses_a_call_it_cannot_read(stdin, expected, bare_path):
    """A guard that crashes on its input exits 1, which Claude Code does not treat as a block, so the call would run
    unchecked. A call the guardrail cannot read is refused with exit 2, as a dangerous command is, with no
    traceback. A call nested deeper than the parser can go raised RecursionError and exited 1; a call over the input
    bound is refused unread, and a call at the bound is read and judged by its rules."""
    env = {"PATH": str(bare_path), "CLAUDE_PROJECT_DIR": str(REPO)}
    result = subprocess.run(["/bin/sh", "-c", HOOK], input=stdin, env=env, capture_output=True, text=True, check=False)
    assert (result.returncode, "Traceback" in result.stderr) == (expected, False), result.stderr[-300:]
