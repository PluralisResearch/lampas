---
name: planning
description: Load before starting a multi-step build, writing or executing a plan, handing work to another session, or running anything unattended.
---

# planning

The agent plans at maximum effort and implements phase by phase at extra-high effort (`xhigh`), and may consult an
independent reviewer while planning; a two-axis review of a phase (the review skill) runs when the maintainer asks for
it or approves a proposal for one. The maintainer decides, and approves each phase before the next starts. A plan's anchors are fixed:
the decisions it implements (a decision without a landed diff is flagged as undone, review check 10), the parts of the
design it realises, the knobs it introduces, and the lane or end-to-end rung it feeds, where the operator pauses before
the next. A plan lives where the maintainers keep design records and is named in the task; a public contributor puts
the same shape in the pull request.

Scope: the goal statement, the research before the plan, the plan file shape, execution and its mismatches, the
handoff, and long runs (a soak, a bench, a knob sweep, any unattended session) with the checkpointing discipline.

## First the goal, as an outcome with evidence

A usable goal names the outcome that will be true, the artifact or system it concerns, the evidence that proves it (an
exact command, a threshold, a number of runs), what is in scope, what is out of scope where the ambiguity would matter,
and the condition under which the agent stops and asks instead of grinding. Activity goals are rejected until sharpened:
"make progress on the scheduler" names no outcome. Quantify where the domain allows: pass or fail validators
(`tools/check unit`, the strict type gate, a conformance case), thresholds with their method (tokens per second per
sequence at the median over a named prompt set; bytes per round within 1% of the model), artifact constraints (paths,
the packages touched, the allowed commands), evidence counts (reproductions, reruns). For a bug: reproduce, then fix,
then a validator that failed and now passes (debugging). For a rate: the metric, the threshold, the measurement rule and
the number of runs. A rate from a smoke run is never reported as performance.

## Research before the plan

Read fully, never partially: the decisions, the design, the precedents named in coding-practices, and the code the
plan touches. Fan out subagents for a large surface and read what they return. When the maintainer corrects an
understanding, verify the correction in the code rather than accepting it. Resolve questions blocking the current phase;
record later questions with an owner and a resolution point. A blocking question stops the writing and gets researched
or asked, one short question at a time.

## The plan file

```markdown
# <component>: implementation plan

Goal: <one sentence, the outcome with its evidence>
Implements: <the decisions, the design sections, the lane or rung it feeds>
Global constraints: <the constraints this component depends on, copied verbatim; the toolchain skills hold the pins>
Current state: <what exists, with path:line>
Not doing: <the out-of-scope list, so scope creep has a line to fail against>

## Phase 1: <name>
Overview: <what it accomplishes>
Files: create <exact path>; modify <exact path:lines>; test <exact path>
Interfaces: consumes <exact signatures from earlier phases>; produces <names and types later phases rely on>
Tests: <the parametrize table, each row naming the failure it catches, per the testing skill>
Automated criteria:
- [ ] `tools/check unit` green
- [ ] `tools/check contracts` green; goldens unchanged, or the golden change with its digest
- [ ] `tools/check lint` green
Manual criteria (ticked only by the person):
- [ ] <the operator watched the rung; the measured rate sits in its band>
Pause: after the automated criteria pass, stop for the operator before the step that depends on this phase.
```

The Interfaces block is how a fresh worker, or a subagent that sees only its phase, learns its neighbours' names; the
types and signatures a later phase uses match the ones defined earlier. No placeholders anywhere: "TBD", "add error
handling", "write tests" without the table, "similar to phase N" (repeat it; phases are read out of order), a step that
says what without how, a function or type no phase defines. A phase is as small as a change that can be tested and
judged on its own, and ends committable as one behaviour or one structure change. Self-review before the plan is called
done: every requirement has a phase; a placeholder scan; type and name consistency across phases.

## Executing the plan

Implement each phase fully before the next; tick the automated boxes as the proving command passes (the finish gate of
coding-practices, evidence in the same message); never tick a manual box. Propose the two-axis review of a phase when
the reason is clear (security-sensitive code, a concurrency or exactness invariant, a contract that is hard to change
later), and run it once the maintainer agrees or asks. When reality disagrees with the plan, stop and present it in four
lines (expected, found, why it matters, how to proceed) rather than improvising past it. Record each tick's command,
evidence path and revision; on resume, reuse evidence only when those inputs still match.

## The handoff

Written when a session ends with work in flight, concise but losing nothing a fresh session needs:

```markdown
---
date: <ISO 8601 with timezone>
git_commit: <hash>
branch: <name>
plan: <the plan's path>
status: <in progress | blocked | complete>
---
## Tasks: each marked done, in progress or planned, with the phase it belongs to
## Critical references: the two or three documents that must be followed
## Recent changes: path:line per change
## Learnings: root causes, patterns, gotchas, with paths
## Artifacts: every file produced or updated, as paths
## Next steps: ordered, the first one runnable as written
## Other notes
```

Secrets redacted; `path:line` references over code blocks. Resuming: read the handoff, the plan and the decisions it
names, then continue from the first next step.

## Long runs: a soak, a bench, a knob sweep, anything unattended

- **The completion statement is written before the run**, as the goal above, and its completion phrase is emitted only
  when the statement is true. A maximum iteration count or time budget is set before the run starts; newly requested
  spending (renting, extending or upgrading a box) and any destructive command are stop-and-ask conditions, never a
  judgement call made alone.
- **Baseline and frozen evaluator.** Run and record the baseline first. Freeze the validator, prompts, workload,
  hardware and network profile before experiments. Declare the metric's direction, the paired comparison and the
  uncertainty rule; an inconclusive result isn't an improvement.
- **The loop shape**, for a bench or a knob sweep: a fixed budget per iteration, one metric, one knob per iteration with
  its old and new value, keep or discard by the metric, and a TSV ledger in the run folder (`commit`, `metric`,
  `status`, `description`) appended before the next iteration starts.
- **Checkpoint to disk, incrementally.** Findings are written at every milestone, not at the end; the test is whether a
  fresh agent could read the run folder now and continue without redoing anything. A live `RESUME.md` lists every item
  in flight with its resume command and where its output lands, plus the state that is not in git (rented boxes by
  label, patches not yet on a branch). Evidence on a rented box is copied off as it is cited.
- **The decision log** in the run folder is append-only: one entry per decision at the moment it is made (what, why,
  the evidence, the alternatives rejected), a reversal as a new entry pointing at the old one. Every rented box is
  labelled with its owner and purpose at creation, its labels are verified before any stop or destroy, and its results
  are copied off and their digests checked before it is destroyed.

## References

Adapted from humanlayer/humanlayer `create_plan`, `implement_plan`, `validate_plan` and `create_handoff` (Apache-2.0),
obra/superpowers `writing-plans` (MIT), openai/skills `define-goal` (Apache-2.0), the anthropics/claude-plugins-official
`ralph-loop` completion promise (Apache-2.0) and karpathy/autoresearch `program.md` (MIT). Rewritten here; the
adaptation record is `../ADAPTATIONS.md`.
