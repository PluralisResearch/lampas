---
name: coding-practices
description: 'Load before writing or reviewing any Python or Rust in this repository: the coding canon, the precedents rule, the finish gate, suppressions and the commit rule.'
---

# coding-practices

The canon for code in this repository. Every rule names its enforcer; a rule with neither a gate nor an owner is not
law. The neighbours: the language mechanics are toolchain-python and toolchain-rust; tests are testing; reviews are
review; error handling and logging are observability; a bug is debugging; a multi-step build, a handoff or an
unattended run is planning; signing, keys, secrets, parsers and CI workflows are security-review; checking that a
feature works the way a user would see it is verify.

Write to the rubric you will be judged by: checks 16 to 28 of the review skill score names, depth, error handling,
types, docstrings, dependencies, the hot path, concurrency, security, tests, language features, knobs and diff hygiene
from 0 to 10, and an independent review applies the same list. Before writing, load this canon, the language skill
and checks 16 to 28; load the full review orchestration only when reviewing.

## Precedents first

Before designing or writing a component, read what the field already built and take the shape that worked: SGLang and
vLLM for scheduling, the KV block pool and speculative decoding (vLLM v1's request counters, its SchedulerOutput and
its block pool; SGLang's DSpark verify path and its accept-to-commit rule); Petals, hivemind, Parallax, Helix, HexGen
and SWARM for pipelines and placement over the wide-area network. Name the source you took the shape from in the
module docstring, with what you left out and why. A component built without reading its precedent is a review finding
under check 15.

## Design

1. **Deep modules, small public surface.** A port exposes a handful of verbs that hide real machinery (the transport
   port: open, acquire_buffer, send, receive, cancel, credit, events). If a vendor or storage detail appears in a port
   signature, the module has gone shallow. The verb count is a signal for the reviewer's judgement, never a gate.
   Enforcer: review.
2. **Whole-formula functions within the limits.** Numerics and protocol state machines stay in one reading frame (the
   memory equation, the acceptance recipe, the lease state machine); extract only when a fragment earns a caller-level
   name. The gates hold every function to ruff's pylint limits (at most 50 statements, 12 branches, 6 returns, 7
   arguments, nesting 4) and complexity 12, and every Rust function to clippy pedantic's `too_many_lines` (100 lines).
   A function exceeds one only with a written reason at the site, for a formula that must stay in one reading frame:
   `# noqa: PLR0915  # why: <reason>` in Python, `#[expect(clippy::too_many_lines, reason = "...")]` in Rust.
   Enforcer: ruff PLR0911, PLR0912, PLR0913, PLR0915, PLR1702, C901; clippy pedantic; `tools/lint/comment_prefixes.py`
   refuses the `noqa` without its reason.
3. **Define errors out of existence, crash on invariant violation.** Duplicate delivery is an idempotent insert; a dead
   stage is a lease timeout; a stale frame is a counted drop. Invariant violations raise and crash; the fleet is
   crash-only and restart is the cheap correct response. Never `assert` for a production invariant (stripped under
   `-O`; ruff S101). A catch needs one of three reasons (an enumerated boundary condition with a designed handler,
   resource cleanup, the process supervisor); everything else is a defect, and agents overuse try/except, so the try
   budget fails any catch outside an allowlisted boundary module. Retries only through the one policy object at a
   boundary, never on the frame path. See observability. Enforcer: ruff BLE001, TRY, S101, S110, S112,
   `tools/lint/try_budget.py`, review.
4. **Explicit named bounds on everything.** Every queue, retry, pool, loop and remote wait has a justified named bound
   with tested overflow behaviour. No `while True` without a supervision-loop justification. Enforcer: review.
5. **Structured concurrency.** Every task is owned by a TaskGroup or a supervised registry; cancellation is never
   swallowed; no fire-and-forget. Enforcer: ruff RUF006 and ASYNC, pyright `reportUnusedCoroutine`; in Rust, clippy's
   disallowed `tokio::spawn` and the cancellation tests.
6. **Derive, never hardcode.** Coupled values come from one source; every operational value is a knob with a home (the
   epoch manifest, the execution profile, the request), a default source and a range. A literal in code that a profile
   or a manifest could change is a defect. A bug fix follows the same rule and removes the bug's general phenomenon,
   not one instance of it (the debugging skill, "Before the fix: the general phenomenon"). Enforcer: review; the knob
   registry check from phase 1. The one-knob transaction, decision to schema to test, is
   `references/knob-transaction.md`.
7. **Ports pay rent.** No abstraction seam without a named second implementation or a trust requirement; rule of three
   before a shared helper; duplicating two lines twice is cheaper than the wrong abstraction. Enforcer: review.
8. **Nesting depth capped at four.** Past the cap, decompose into a private method of the owning class; promote only on
   real reuse; never a helper so shallow its name outweighs its body. Enforcer: ruff PLR1702, C901 at 12.
9. **Plane boundaries are law.** The server is never on the data path; the daemon imports no engine code; the engine
   reaches the wire only through the transport port; the coordinator reaches the ring only through `ExecutorPort`;
   no role imports a model plugin or an execution backend; only the process entry point and the test kit's ring
   launcher import the composition root; the test kit never reaches production. Enforcer: `.importlinter`, each
   contract proven by a planted violation in `tests/lint/test_import_contracts.py`; the Rust workspace layering; review.
10. **Use the current language, deliberately.** Code uses the features of the pinned version (Python 3.12: PEP 695
    generics, `typing.override`, TaskGroups and exception groups, `itertools.batched`; Rust 1.99.1 on edition 2024:
    async fn in traits, precise capturing, `LazyLock`, `#[expect]`) and none of the idioms they replaced. The language
    skills carry the "use these, not those" lists. Enforcer: ruff UP and FURB, clippy, review.
11. **One concept per module.** Each class of the object model gets its own module inside its subpackage
    (`stage/run_queue.py`, `stage/fence.py`, never everything in `stage/__init__.py`), and a port moves into its own
    module once it has more than one adapter. Enforcer: review; the file-size limit below catches the module that grew
    a second concept.
12. **File size.** A Python or Rust source module fails above 600 physical lines, a test file above 1,000; generated
    files are excluded. The basis: pylint's default `max-module-lines` is 1,000, ESLint's documentation puts the usual
    recommendations at 100 to 500 lines with a default of 300, and agent tools read files in chunks of roughly 250 to
    500 lines, so 600 keeps a module readable in one or two reads. An exemption (a long Triton kernel is the expected
    kind) lives in `tools/lint/file-size.toml` with its ceiling and its written reason. Enforcer:
    `tools/lint/file_size.py`.

**The fewest copies on every data path** (Erfan, 2026-10-24: "speed and efficiency is super important"). A frame is
written straight into the transport's send buffer (`frame_head`, then `FrameCodec.write`) and read straight from its
receive buffer, with no intermediate `bytes`; the payload's one copy out of the receive buffer is the worker's
(`Work.take_rows`). A pooled buffer goes to the stream without a copy where the transport's API allows it and the
buffer still returns exactly once, when its send ticket resolves. On QUIC the egress keeps its copy until Erfan decides
what a send ticket means, since noq 1.4 holds a buffer it takes without a copy until the peer acknowledges it. On the
GPU the transport's buffers are pinned once, and the device-to-host copy lands in the send buffer and the
host-to-device copy starts from the receive buffer, on copy streams with events that overlap compute; no host tensor
sits in between. Over the WAN there is no GPUDirect RDMA, so one host copy each way is the floor. A loop that runs per
round keeps its files open and flushes each line, as the round recorder and the event sink do. Every change to a data
path states its copies per hop and its µs per hop before and after; bytes on the wire (activation compression) and
latency hiding (asynchronous pipelining) usually outweigh memcpy at WAN link rates, so the change says which one it
moves. Enforcer: review checks 12 and 22.

## Contracts and knobs

13. **Frozen, versioned DTOs.** Every type crossing a port or the wire lives in a contract package under `contracts/`,
    is immutable and versioned, and its fields carry their units in their names. Stage 1 writes a contract when a part
    reads it: frame v1, the epoch manifest with the execution profile, and the round record. Golden bytes pin each,
    and Python and Rust decode the same bytes. Enforcer: the contracts lane.
14. **Idempotent mutations by deterministic key.** Every mutation carries an operation id or an idempotency key and is
    safe to replay; fencing tokens persist across incarnations; no commit spans two stores. Enforcer: review checks 4
    and 5.
15. **Claim check.** Control messages carry pointers and hashes, never payloads; weights and session state move node to
    store and node to node. Enforcer: schema size limits, review.
16. **Observability is a contract.** Components never call a logger directly; one sink per language; print is banned
    in production code; event timestamps are timezone-aware; events come from the closed catalog; correlation ids are
    bound by contextvars; severity is impact. See observability. Enforcer: ruff TID251, T20, DTZ; clippy's disallowed
    `log` and `tracing` macros.

## Documentation and naming

17. **Standard names from the literature** (lease, epoch, fencing token, admission control, prefill, decode,
    speculative decoding, composition root). Never coin a synonym for an existing concept. Enforcer: review.
18. **Normative docstrings, written first.** A port docstring states units, dtypes, idempotency keys, ordering and
    staleness guarantees; every guarantee maps to a test or carries an `Unverified:` prefix. A comment states why,
    a unit or an invariant, never what the code says, and never project history, a date or a run name; every comment
    starts with `why:`, `units:`, `invariant:`, `SAFETY:` or `boundary:`, or is a tool pragma. Enforcer:
    `tools/lint/comment_prefixes.py`, review.
19. **Decisions are recorded.** A design decision is recorded with its options, tradeoffs and reasons where the
    maintainers keep the design record; a pull request that implements one names it, and a change that takes a
    decision in code without one is a finding under review check 10. Enforcer: review.
20. **Writing voice.** Plain technical prose, contractions allowed, no em-dashes, no hype, no maxims, every term
    defined at first use, the metric named behind every metric word. After writing, run the no-ai-slop skill's detect
    pass and fix what it names without removing defined terms or units. Enforcer: `tools/lint/em_dash.py`, review, the
    no-ai-slop pass.
21. **User-facing messages.** A line a user reads (a CLI step, a refusal, a drop, an error the server sends a machine's
    owner) is one line, `<outcome>: <reason>; <action>`, as in `dropped: traffic leaves through a VPN (wg0); exclude
    this machine from the tunnel`. The outcome is one verb used the same way everywhere (`dropped`, `refused`,
    `failed`) and said once. The reason names the object (the machine, the hop, the address) in the user's words, with
    any contract id in parentheses after it. The action is something the user can do, and when nothing can be done the
    line says what happens next. A second line comes only for a command to copy (`fix <command>`) or a page to read
    (`see <page>`). Lowercase first word, no closing period, no blame, no secret and no stack trace without `-v`. The
    same cause always gets the same words, so a search finds it. The checklist behind it is clig.dev's. Erfan, 10 Nov:
    "proper info given to the user so it can fix things ... just a one liner most of the time is enough", "use the
    best practices for messaging". Enforcer: review.

## Finish gate: run the proof, then make the claim

No claim of "done", "passing", "fixed" or "clean" without fresh evidence in the same message. The gate, in order: name
the command that proves the claim; run it whole and fresh (not a remembered run, not a subset); read the whole output
and the exit code and count the failures; if the output contradicts the claim, state the actual state with the
evidence; if it confirms the claim, state the claim with the evidence beside it. "Should", "probably" and "seems to"
are the words that mark a skipped gate. A delegated agent's report of success is a claim, not evidence: read its diff.

| claim | the proof | not the proof |
|---|---|---|
| tests pass | the lane's `tools/check` output from this run, 0 failures | an earlier run, "should pass" |
| lint and types clean | `tools/check lint` or `tools/check rust` over the whole scope, 0 errors | one file, extrapolation |
| build succeeds | the build command's exit 0 | the linter passing |
| bug fixed | the debugging loop green on the original symptom | code changed, symptom assumed gone |
| regression test works | red on the revert and green on the fix, both shown | it passed once |
| a delegated agent finished | its diff on disk, read | its report |
| a plan phase is complete | every criterion in the plan ticked one by one | the tests passing |

Check 28 of the review skill demands this evidence for the diff-hygiene score, so the proving command and its result go
into the pull request body.

**Suppressions.** A lint or type finding gets the proper fix by default. A suppression (`# noqa`, `# pyright: ignore`,
`# type: ignore`, `#[expect]`) is right only when the rule is wrong for that case or the proper fix costs more than it
gains, and its `why:` (in Rust, `reason = "..."`) says which. The implementing agent writes it; the `gate-fixer` agent never does. When
the same rule collects the same reason several times, change that rule's configuration (a per-file ignore with its
reason, a different threshold, or dropping the rule) instead of adding another suppression. Enforcer: the comment
check refuses a suppression without `why:`; clippy's `allow_attributes` and `allow_attributes_without_reason`; the
gate-fixer's guard hook; review.

## Commits and pull requests

22. Conventional Commits (`feat`, `fix`, `chore`, `docs`, `test`, `refactor`, `perf`, `ci`, `build`, `revert`) with a
    concise imperative subject that says in plain words what changes for the user of the code, so someone who hasn't
    seen the diff understands it (AGENTS.md holds a good and a bad example), and a body that says what was wrong, what
    changes and how it was checked, in at most five short bullets; commit or push only when asked. **Never credit an AI, a model or Anthropic** in a
    commit, pull request, issue or document: no Co-Authored-By trailer for one, no "Generated with" line. Every pull
    request is behaviour or structure, never both; a structure pull request shows its characterisation goldens
    unchanged. Enforcer: `tools/lint/commit_message.py` at commit-msg and on the pull-request title, review. The
    complete pull request flow is `../review/references/pull-request-flow.md`.
23. Secrets come from the environment at run time and never enter the repository, a fixture or a log; gitleaks runs at
    commit and in CI.

### The guardrail hook

`.claude/settings.json` installs a PreToolUse hook (Claude Code runs it before every Bash tool call) that refuses the
git commands an agent must never run on its own: push, `reset --hard`, `clean -f`, `branch -D`, `checkout .`,
`restore .` and `--no-verify`. The hook is a best-effort warning, not an authorization boundary; configure and verify
tool permissions for prohibited operations before relying on it. It recognises git's global options (`git -C . push`,
`--git-dir`) and reports the pattern without echoing the command. The script and its installation cases are
`references/git-guardrail-hook.md`, proven by `tests/lint/test_git_guardrail.py`.

## Rejected on purpose

Comments-are-failures; textual DRY; TDD as doctrine (test-first where it pays: state machines, protocol steps and bug
regressions); a second type checker; any test rerun plugin; wholesale lint excludes; validation at every layer (validate
once at the boundary, trust inside).

## References

The finish gate adapts obra/superpowers `verification-before-completion` (MIT); the guardrail hook adapts
mattpocock/skills `git-guardrails-claude-code` (MIT). Both are rewritten here. The adaptation record with source
revisions, licences and retained notices is `../ADAPTATIONS.md`.
