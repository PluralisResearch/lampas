#!/usr/bin/env python3
"""The gate-fixer agent's guard, run before each of its tool calls (`.claude/agents/gate-fixer.md`).

It reads the hook's JSON on stdin and exits 2, with the reason on stderr, for an Edit whose new text adds a
suppression (`noqa`, `type: ignore`, `pyright: ignore`, `#[allow`, `#![allow`, `#[expect`), and for any Bash command
other than `tools/check ...`, `git diff` or `git status` with plain arguments, so a command chained with `;`, `&&`,
a pipe or a redirection is refused too, as is `--output`, which would write a file past the Edit check. A call it
cannot read (over 1 MiB, not JSON, nested past the parser's depth, or not an object) exits 2 as well, since a crash
would exit 1, which Claude Code does not treat as a block. Every other call exits 0. Standard library only: it must
run before any environment is synced.
"""

import json
import re
import sys

SUPPRESSIONS = ("noqa", "type: ignore", "pyright: ignore", "#[allow", "#![allow", "#[expect")
ALLOWED_COMMAND = re.compile(r"^(?:(?:uv run --no-sync )?tools/check|git diff|git status)(?: [\w./=:@+,~^-]+)*$")
# why: 1 MiB, eight times a whole test file at the file-size limit (1,000 lines of at most 119 characters, about
# 120 KB), the most an Edit's text or a Bash heredoc carries, and four times an Edit that carries it twice, JSON
# escapes included; a larger input is refused unread, so no call can make the parser run long
INPUT_LIMIT = 1 << 20


def refusal(call: dict[str, object]) -> str | None:
    """Why the call is refused, or None when the gate-fixer may make it."""
    tool, raw = call.get("tool_name"), call.get("tool_input")
    tool_input: dict[str, object] = raw if isinstance(raw, dict) else {}
    if tool in {"Edit", "MultiEdit"}:
        edits = tool_input.get("edits") if tool == "MultiEdit" else [tool_input]
        for edit in edits if isinstance(edits, list) else []:
            pair: dict[str, object] = edit if isinstance(edit, dict) else {}
            old, new = str(pair.get("old_string", "")), str(pair.get("new_string", ""))
            added = [marker for marker in SUPPRESSIONS if new.count(marker) > old.count(marker)]
            if added:
                return f"the edit adds {', '.join(added)}; the gate-fixer never suppresses a finding, it hands it back"
    if tool == "Bash":
        command = str(tool_input.get("command", "")).strip()
        if any(argument.startswith("--output") for argument in command.split()):
            return "`--output` writes a file, and the gate-fixer changes files only through Edit"
        if not ALLOWED_COMMAND.match(command):
            return "the gate-fixer runs only `tools/check ...`, `git diff` and `git status`, with plain arguments"
    return None


def read_call(data: bytes) -> dict[str, object] | None:
    """The hook call Claude Code sent, or None when the input is over `INPUT_LIMIT` bytes or is not one JSON object.

    Python's parser raises RecursionError, not a ValueError, on arrays or objects nested past its depth."""
    if len(data) > INPUT_LIMIT:
        return None
    try:
        call = json.loads(data)
    except (ValueError, RecursionError):  # boundary: the hook's stdin; a call the guard cannot read is refused
        return None
    return call if isinstance(call, dict) else None


def main() -> int:
    """Read one hook call from stdin and answer with the exit code."""
    call = read_call(sys.stdin.buffer.read(INPUT_LIMIT + 1))
    reason = refusal(call) if call is not None else "the guard could not read the tool call"
    if reason is None:
        return 0
    sys.stderr.write(f"BLOCKED by .claude/hooks/fixer_guard.py: {reason}.\n")
    return 2


if __name__ == "__main__":
    sys.exit(main())
