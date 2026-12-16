#!/usr/bin/env python3
"""The git guardrail, run before every Bash call Claude Code makes (`.claude/settings.json`).

It refuses the git commands an agent must never run on its own: a push, a hard reset, a forced clean, a forced branch
delete, a checkout or restore of everything, and `--no-verify`, after any of git's global options. A best-effort
warning, not an authorization boundary: a subshell, an alias or a script that pushes can pass it, so tool permissions
for these operations are configured and verified separately. It reads the hook's JSON on stdin and exits 2 with the
rule the command broke on stderr, never the command, so a credential inside it is not echoed. A call it cannot read
(over 1 MiB, not JSON, nested past the parser's depth, or not an object) exits 2 as well, since a crash would exit 1,
which Claude Code does not treat as a block. Every other call exits 0.
Each line of the command is matched on its own, as `grep -E` matched it in the shell hook this replaces. Standard
library only, like `fixer_guard.py`, so it needs no tool on PATH but Python and runs before any environment is synced.
"""

import json
import re
import sys

# why: git's global options may come before the subcommand (`git -C . push`, `git --git-dir=.git push`), and a git
# command may follow a separator or open a subshell
GIT = (
    r"(?:^|[;&|(]\s*)git"
    r"(?:\s+(?:-C\s+\S+|--git-dir(?:=\S+|\s+\S+)|--work-tree(?:=\S+|\s+\S+)|-c\s+\S+|--no-pager|-[pP]))*\s+"
)
RULES = {
    "a push": GIT + r"push(?:\s|$)",
    "a hard reset": GIT + r"reset(?:\s+\S+)*\s+--hard",
    "a forced clean": GIT + r"clean(?:\s+\S+)*\s+(?:-[a-zA-Z]*f|--force)",
    "a forced branch delete": GIT + r"branch(?:\s+\S+)*\s+-D(?:\s|$)",
    "a checkout or restore of everything": GIT + r"(?:checkout|restore)(?:\s+--?\S+)*\s+(?:--\s+)?\.(?:\s|$)",
    "a hook bypass with --no-verify": r"(?:^|\s)--no-verify(?:\s|$)",
}
# why: ASCII, so \s is POSIX [[:space:]] as the shell hook's patterns read it
MATCHERS = {name: re.compile(pattern, re.ASCII) for name, pattern in RULES.items()}
# why: 1 MiB, eight times a whole test file at the file-size limit (1,000 lines of at most 119 characters, about
# 120 KB), the most an Edit's text or a Bash heredoc carries, and four times an Edit that carries it twice, JSON
# escapes included; a larger input is refused unread, so no call can make the parser run long
INPUT_LIMIT = 1 << 20


def refusal(call: dict[str, object]) -> str | None:
    """The rule a Bash call's command breaks, or None when an agent may run it."""
    raw = call.get("tool_input")
    tool_input: dict[str, object] = raw if isinstance(raw, dict) else {}
    lines = str(tool_input.get("command", "")).split("\n")
    return next((name for name, matcher in MATCHERS.items() if any(matcher.search(line) for line in lines)), None)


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
    if call is None:
        sys.stderr.write("BLOCKED by .claude/hooks/git_guardrail.py: the hook could not read the tool call.\n")
        return 2
    rule = refusal(call)
    if rule is None:
        return 0
    sys.stderr.write(
        f"BLOCKED by .claude/hooks/git_guardrail.py: the command is {rule}. Ask the maintainer to run it.\n"
    )
    return 2


if __name__ == "__main__":
    sys.exit(main())
