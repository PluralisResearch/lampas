# Adaptation record for the skills

What each skill took from a public source, at which revision, under which licence, and how the material is treated when
this collection is distributed (this repository is Apache-2.0 with DCO sign-off, `LICENSE` and `CONTRIBUTING.md`).
Most of it is ideas rewritten in our words. Some sentences and phrases from the MIT sources remain, under the licence at
the end of this file, and the phrases kept as leading words are listed under "expression kept". Revisions are the
default-branch heads read through the GitHub API on 2026-09-17.

| source | URL and revision | licence, notice | lands in | expression kept | treatment |
|---|---|---|---|---|---|
| obra/superpowers: `skills/test-driven-development/writing-good-tests.md`, `skills/systematic-debugging/SKILL.md`, `root-cause-tracing.md`, `skills/verification-before-completion/SKILL.md`, `skills/writing-plans/SKILL.md` | https://github.com/obra/superpowers at `b36e0829c6d0140e93cfef2ca599b1b07d4a7797` (2026-08-12) | MIT; `LICENSE`: "Copyright (c) 2025 Jesse Vincent" | testing (Gate 0, rules 2, 8, 16, 17, finish checklist), debugging (phases 3, 6, the table), coding-practices (finish gate), planning (plan file, no placeholders, self-review) | the phrases "name the break", "the mock earns no assertions", "your code, not the framework"; the claim-to-evidence table shape | ideas rewritten; the MIT notice above is retained here so any fragment judged a copy carries it |
| mattpocock/skills: `skills/engineering/diagnosing-bugs/SKILL.md`, `skills/engineering/code-review/SKILL.md`, `skills/productivity/writing-for-agents/SKILL.md`, `skills/in-progress/setup-ts-deep-modules/SKILL.md`, `skills/misc/git-guardrails-claude-code/` | https://github.com/mattpocock/skills at `74ca5fe077456a0b3b2f5310cf9430999fd0b5fd` (2026-09-17) | MIT; `LICENSE`: "Copyright (c) 2026 Matt Pocock" | debugging (phases 0 to 6), review (pre-flight, two axes, smells), coding-practices `references/git-guardrail-hook.md` | "tight", "red" as leading words for the loop; the `[DEBUG-xxxx]` tag convention; the hook's blocked-command list and settings shape (the script is rewritten with corrected patterns) | ideas rewritten; MIT notice retained here |
| anthropics/claude-plugins-official: `plugins/pr-review-toolkit/agents/silent-failure-hunter.md`, `plugins/code-review/commands/code-review.md`, `plugins/ralph-loop/README.md` | https://github.com/anthropics/claude-plugins-official at `1aa8f02ec8327f513686934f458a620f83db91ed` (2026-09-17) | Apache-2.0 (repository `LICENSE`; `plugins/ralph-loop/LICENSE` also Apache-2.0; no NOTICE file); the survey's "MIT" label for ralph-loop is wrong and is corrected here | review (check 18 catch audit, confidence per finding), planning (completion phrase) | the catch-audit question list shape; the completion-promise idea | ideas rewritten; Apache-2.0 attribution retained here; no NOTICE to carry |
| trailofbits/skills: `plugins/property-based-testing/skills/property-based-testing/SKILL.md`, `plugins/second-opinion/.../SKILL.md`, `plugins/sharp-edges/.../SKILL.md`, `plugins/differential-review/.../SKILL.md` | https://github.com/trailofbits/skills at `123037ec8aed26f0d86327cc39137ee5043e5deb` (2026-09-16) | CC-BY-SA-4.0 (`LICENSE`); no NOTICE file | review (check 12 blast radius, check 27 sharp edges, the runner's structure), debugging (invocation structure), security-review (S5 sharp edges, the rationalisation-table form) | none | ideas only, text written here and the source credited in each skill. No section keeps the source's wording, so share-alike doesn't apply. The testing skill's "Property tests" section is written from this repository's own tests |
| github/awesome-copilot: `skills/test-gap-audit/SKILL.md`, `skills/github-actions-hardening/SKILL.md` | https://github.com/github/awesome-copilot at `0a66795706fffe0a2fb99a7eb1af5f9b67c6db8d` (2026-09-17) | MIT; `LICENSE`: "Copyright GitHub, Inc." | review (evidence standards, output), the CI sections of the two toolchain skills, security-review S8 | "the cited line must contain the thing you name" as a rule; the trigger trust matrix as facts about GitHub Actions | ideas rewritten; MIT notice retained here |
| humanlayer/humanlayer: `.claude/commands/create_plan.md`, `implement_plan.md`, `validate_plan.md`, `create_handoff.md`, `commit.md` | https://github.com/humanlayer/humanlayer at `99abe673498cf8bdcd5f989aebe9406a27185b3b` (2026-06-19) | Apache-2.0; `LICENSE`: "Copyright (c) 2024, humanlayer Authors" (the GitHub API reports NOASSERTION; the file text is Apache-2.0) | planning (plan file, execution, handoff frontmatter and sections) | the handoff section names (Tasks, Critical references, Recent changes, Learnings, Artifacts, Next steps, Other notes); the four-line mismatch report | ideas rewritten; Apache-2.0 attribution retained here |
| openai/skills: `skills/.curated/define-goal/SKILL.md`, `skills/.curated/security-threat-model/SKILL.md` | https://github.com/openai/skills at `49f948faa9258a0c61caceaf225e179651397431` (2026-06-24) | Apache-2.0 per skill (`LICENSE.txt` in each skill directory; the repository root has no LICENSE) | planning (the goal bar), security-review (the threat-model shape) | the goal quality-bar questions as a list; the boundary, asset, capability, abuse-path ordering | ideas rewritten; Apache-2.0 attribution retained here |
| karpathy/autoresearch: `program.md`, `README.md` | https://github.com/karpathy/autoresearch at `228791fb499afffb54b46200aca536f79142f117` (2026-03-26) | MIT declared in `README.md` ("## License MIT"); no LICENSE file at this revision | planning (long runs: fixed budget, one metric, one editable file, keep or discard, the TSV ledger, the simplicity criterion, baseline first) | the TSV column idea (commit, metric, status, description) | ideas rewritten; MIT attribution retained here; the absent LICENSE file is noted |
| addyosmani/agent-skills: `skills/observability-and-instrumentation/SKILL.md` | https://github.com/addyosmani/agent-skills at `be4e44a9fbc5e8df0beaefadbb28bd22ee61cc39` (2026-09-12) | MIT; `LICENSE`: "Copyright (c) 2025 Addy Osmani" | observability (questions-first preface) | "metrics say that, traces say where, logs say why" as a rule of thumb | ideas rewritten; MIT notice retained here |
| wshobson/agents: `plugins/agent-teams/skills/parallel-debugging/SKILL.md` | https://github.com/wshobson/agents at `4236bb91f8395b0435f1d8b8baf9e8e4c69a8620` (2026-09-13) | MIT; `LICENSE`: "Copyright (c) 2024 Seth Hobson" | debugging (the second investigation's report: confirmed, plausible, falsified, inconclusive; evidence strength; confidence bands), `references/investigation.schema.json` | the four statuses and four evidence strengths as enums | ideas rewritten; MIT notice retained here |

## Distribution

The skills ship in this repository under its Apache-2.0 licence; `no-ai-slop` is the one skill installed verbatim, and
it keeps its own MIT licence in `no-ai-slop/LICENSE`, with one section of ours at its end. The `verify` skill is written
here from no source. This file carries the MIT and Apache-2.0 sources' copyright lines and the MIT licence's text. A
future adaptation adds a row here in the same commit.

## The MIT License

The sources marked MIT above are used under this licence, each with its own copyright line from the table:

> Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
> documentation files (the "Software"), to deal in the Software without restriction, including without limitation the
> rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit
> persons to whom the Software is furnished to do so, subject to the following conditions:
>
> The above copyright notice and this permission notice shall be included in all copies or substantial portions of the
> Software.
>
> THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE
> WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
> COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
> OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
