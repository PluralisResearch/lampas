---
name: debugging
description: 'Load when anything is broken, failing, flaky or slow, before proposing any fix: the feedback loop, the ranked hypotheses and the parallel second investigation.'
---

# debugging

The agent at maximum effort builds the feedback loop and drives the fix. A second, independent investigation of the
same evidence, at its highest reasoning setting, runs when the maintainer asks for it or approves a proposal for
one (propose it when the root cause is not clear after the first ranked hypotheses fail, or when the bug touches
exactness, money or keys); the maintainer adjudicates when the two disagree on anything that changes a decision. The
law: no fix without a root cause stated as its general phenomenon, one change per fix, and the regression test before
the fix. A fix for a symptom, or for one instance of the phenomenon, is a defect ("Before the fix: the general
phenomenon" below).

Scope: any test failure, production defect, flaky lane, wrong number, slow round or build break. Use it hardest when
the fix "is obvious", when the last fix didn't work, and when the pressure is on. Phases 1 and 3 run together from the
first minute: the evidence builds the loop and the loop sharpens the evidence; phase 4 waits for the loop.

## Phase 0: redact, then show

Every command, output and captured artifact you show has its secrets replaced with `<REDACTED>` first: node keys,
bearer tokens, presigned URLs, nonces, `.env` values. Loops read credentials from the environment, never from a
command line you paste. Quote only the JSONL lines that carry the signal. If the redacted output is not enough to
diagnose, say so and ask.

## Phase 1: build the feedback loop before any theory

A tight loop (deterministic, seconds, agent-runnable) that goes red on this exact bug is what bisection, hypotheses and
probes consume; without it, reading code produces a theory and nothing tests it. In rough order of preference:

1. A failing test at the seam the bug reaches: a unit test, a contracts golden, a Hypothesis model, the ring lane's
   three CPU stage processes.
2. A recorded input replayed through the component: a frame trace, a round record, a manifest.
3. A bisection harness over commits or lock files, so `git bisect run` does the walk.
4. A differential run: the same input through the old and the new code, or through the ring and the one-process
   reference, outputs diffed.
5. A property loop: a thousand generated inputs when the symptom is "sometimes wrong".
6. The network lane on localhost, when the symptom lives only under loss, reordering or a path change.
7. One rented GPU, then a rented ring watched by an operator, last, and only for what no cheaper tier reproduces; a bug
   found on a rented ring that the CPU ring could have found is filed against the CPU ring.

Then tighten it: faster (skip unrelated setup), sharper (assert the exact symptom, never "didn't crash"), deterministic
(the fake clock, fixed seeds, paused tokio time, an isolated filesystem, no network). For a non-deterministic bug the
goal is a higher reproduction rate: run the trigger a hundred times, in parallel, under pytest-randomly seeds, until the
rate is high enough to debug against. Phase 1 is complete when you can name one command you have already run, show its
invocation and redacted output, and it drives the real code path and asserts the reported symptom, either
deterministically or at a recorded reproduction rate (attempts, failures, seeds). When no loop can be built, say so, list
what you tried, and ask. No loop, no phase 4.

## Phase 2: reproduce and minimise

Run the loop and watch it go red. Confirm it fails the way the reporter described, not a nearby way, that the failure
repeats, and that the exact symptom is captured. Then shrink: remove inputs, callers, configuration and steps one at a
time, rerunning after each cut, until every remaining element is load-bearing. The minimal repro becomes the
regression test.

## Phase 3, from the first minute: gather the evidence

- Read the whole error, the whole stack and the exit code. Then the JSONL events, filtered by the correlation id in
  scope (`session_id`, `ring_id`, `epoch`, `request_id`); the envelope's `reason` field usually names the boundary that
  gave up. A healthy ring has zero ERROR lines, so any ERROR is a lead.
- What changed: `git log` over the window, the lock diff, the manifest and the profile, the platform and driver.
- Instrument the smallest boundary that separates the live hypotheses (engine to transport, coordinator to stage,
  stage to stage); keep frame-path probes out of production telemetry.
- Trace the first bad value backwards to its origin, and fix at the source, never where it blew up.

## Phase 4: three to five ranked, falsifiable hypotheses

Write them all down before testing any; each states its prediction ("if X is the cause, changing Y makes the bug
disappear and changing Z makes it worse"). No prediction, no hypothesis. Cover the failure classes so the list isn't
five variants of one idea: logic, data, state (a race, a stale cache, an ordering the epoch or the fencing token should
have refused), integration, resource, environment. Show the ranked list to the maintainer before testing when he is
present.

### The second investigation, when it is on

The investigation starts from the first useful evidence packet, not after the fix. The brief, written to a temporary
file outside the checkout, carries in order: the symptom as reported; the loop command with its redacted output; the
minimised repro; the raw evidence; the failure classes. It does not carry your ranking: the second investigator forms
and ranks its own first, and your list goes in a second message to the same session, which asks it to attack yours. It
reports each hypothesis as confirmed, plausible, falsified or inconclusive, with evidence of named strength (direct,
correlational, testimonial, absence) and a confidence. Agreement is not proof; the top hypothesis is still tested
through the loop, and a hypothesis it confirms that you ranked low is tested first. When its service can't run, another
independent agent with a non-overlapping mandate takes the lane. The invocation, the schema and the failure distinctions
are in `references/second-investigation.md`.

## Phase 5: probe one variable at a time

Each probe maps to one prediction. A debugger breakpoint beats ten logs; targeted logs at the boundaries that separate
two hypotheses beat "log everything and grep". Tag each temporary probe `[DEBUG-xxxx]` (four hex characters, one tag per
investigation) so cleanup is a single grep, and rely on the lint (ruff T20, clippy `print_stdout`) to refuse a commit
that still carries one. For a slow path, measure a baseline first, then bisect.

## Before the fix: the general phenomenon

Root-cause analysis isn't finished until the cause is stated as a general phenomenon. In the maintainer's words: "when
we do root cause analysis, we should find the general phenomena behind that bug and write a general fix for that that
consequently fix this bug as well rather than hardcoding things just for this bug."

1. **State the phenomenon.** Name the class of events, inputs or states that produces the bug, as "X fails whenever Y"
   in the code's own terms.
2. **Find every path it reaches.** Beyond the reported one, check the faulty code's other callers, the other providers,
   commands and phases, and the ordinary events in the review skill's trigger table (a dropped connection, a preempted
   box, a changed address) that reach the phenomenon another way. A path counts when the same faulty code or assumption
   is on it.
3. **Remove it at its source.** The reported bug goes with it. The law's "one change per fix" means one mechanism, which
   may touch every path the phenomenon reaches and nothing else.
4. **Record it.** The commit body names the phenomenon and the paths the fix covers.

A fix for one instance is a defect even when its test passes: a branch on one value, a guard at one call site, a
hardcoded address, port, name or count, a retry around one call. So is bending a rule, a table or a record to get one
finding through. When the general fix would change a design or a recorded decision, it goes to the maintainer with the
phenomenon and its paths, never a narrow patch in its place.

For example, the laptop's public address was measured once and then inferred from the AWS security group's existing
rules. When a ring member shared that address, the inference found no single answer and removed the laptop's ssh rule.
The general fix measures and admits the current address before every command that opens ssh to the run's cloud boxes,
which also fixes a teardown run from another network.

## Phase 6: the regression test, then the fix

Write the test before the fix, at the seam where the bug pattern occurs at its call site; a seam too shallow for the
pattern gives false confidence, and the absence of a correct seam is itself a finding. Turn the minimised repro into the
test, watch it fail, apply one fix that removes the general phenomenon at its source (no bundled refactor), watch it
pass, then rerun the phase 1 loop on the original scenario. At three failed fixes, stop: that is a wrong structure, not
a failed hypothesis; write it up and discuss it with the maintainer before a fourth attempt. A retry, a timeout or a
defensive check added because the cause wasn't found is forbidden.

## Phase 7: clean up and prove it

The original loop is green and shown; the regression test is red on the revert and green on the fix, both shown (the
finish gate of coding-practices); the investigation's tag is searched with `rg -n --fixed-strings` and every probe
removed; throwaway harnesses are deleted or promoted into the test kit as fixtures; the commit body names the
hypothesis that held and the ones that didn't.

## Rationalisations, pre-refuted

| excuse | reality |
|---|---|
| "quick fix now, investigate later" | the first fix sets the pattern; later never comes |
| "just try X and see" | a change without a prediction teaches nothing when it fails and hides the cause when it passes |
| "several changes at once saves time" | nothing can be isolated; new bugs ride along |
| "it's flaky, add a retry" | a flake is a bug in the test or the code; retries are forbidden (testing rule 9) |
| "one more attempt" after two failures | three failures is a structure problem; stop and discuss |
| "a guard for this one case is quicker" | it leaves the phenomenon's other paths open |
| "I'm confident it's fixed" | confidence is not the loop going green |

## References

Adapted from obra/superpowers `systematic-debugging` and `root-cause-tracing` (MIT; its "add a retry when no cause is
found" line is left out on purpose), mattpocock/skills `diagnosing-bugs` (MIT) and wshobson/agents `parallel-debugging`
(MIT); the second investigation's invocation shape follows the structure of Trail of Bits `second-opinion` (CC-BY-SA-4.0; structure
only, the text is written here). The adaptation record is `../ADAPTATIONS.md`.
