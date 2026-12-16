# The git guardrail hook

A PreToolUse hook runs before every Bash tool call Claude Code makes. This one refuses the git commands an agent must
never run on its own. It is a best-effort warning, not an authorization boundary: configure and verify tool permissions
for prohibited operations before relying on it, and expect that arbitrary shell (a subshell, an alias, a script that
pushes) can pass it. It reads the tool call's JSON on stdin, matches the command against patterns that allow for git's
global options (`-C <dir>`, `--git-dir`, `--work-tree`, `-c key=value`, `--no-pager`) and reordered flags, and exits 2
with a message that names the rule it broke, never the command, so a credential in the command is not echoed. A call
it cannot read (over 1 MiB, not JSON, nested past the parser's depth, or not an object) exits 2 too, since a crash
exits 1, which Claude Code does not treat as a block.

The script is `.claude/hooks/git_guardrail.py`, standard-library Python like the gate-fixer's guard, so it needs no
tool on PATH but Python; the shell version read the call with jq, and on a box without jq it read no command and let
every command through. `.claude/settings.json` registers it:

```json
{"hooks": {"PreToolUse": [{"matcher": "Bash", "hooks": [{"type": "command",
  "command": "\"$CLAUDE_PROJECT_DIR\"/.claude/hooks/git_guardrail.py"}]}]}}
```

## Installation cases

`tests/lint/test_git_guardrail.py` feeds each case as hook JSON to the command the settings register, on a PATH that
holds only Python, and checks the exit code; no git operation runs. Passing them proves the patterns, not that
arbitrary shell parsing is safe.

| command | exit | what it shows |
|---|---|---|
| `git push origin main` | 2 | |
| `git -C . push origin main` | 2 | a global option before the subcommand |
| `git --git-dir=.git push` | 2 | a global option in its equals form |
| `git push --force-with-lease origin x` | 2 | reordered flags |
| `git commit --no-verify -m test` | 2 | the flag anywhere in the command |
| `git checkout -- .` | 2 | |
| `git restore .` | 2 | |
| `git clean -fdx` | 2 | |
| `git branch -D topic` | 2 | |
| `git reset --hard HEAD~1` | 2 | |
| `git reset --keep HEAD~1` | 0 | |
| `git log --grep push` | 0 | push is not the subcommand |
| `git branch -d topic` | 0 | |
| `echo done` | 0 | |

Adapted from mattpocock/skills
`git-guardrails-claude-code` (MIT); the global-option handling and the no-echo message are corrections made in
review, and the port from bash and jq to Python followed a run of the gates on a bare Linux box.
