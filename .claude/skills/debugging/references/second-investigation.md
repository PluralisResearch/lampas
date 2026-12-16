# The second investigation: brief, invocation, second message, reconciliation

The evidence packet goes first and alone; your ranking goes in a second message to the same session after the second
investigator has replied, so the two rankings are independent. The second investigator is an independent agent in a
fresh context at its highest reasoning setting. It runs read-only; it investigates, it does not fix. The lane runs when
the maintainer asks for it or approves a proposal for one.

## The brief (`$run/brief.md`, written outside the checkout)

```markdown
# Investigation brief: <one-line symptom as reported>

## Symptom, as reported
<the reporter's words; the exact message, wrong value or timing; redacted>
## The loop
command: <the one command>; state: red-capable | reproduction rate 7/20 (seeds ...)
<the invocation and its redacted output>
## Minimised repro
<every element load-bearing; what was cut and stayed green>
## Raw evidence
<path:line with the code; the JSONL slice by session_id/ring_id/epoch; measured numbers; git log over the window; lock diff>
## Failure classes to cover
logic, data, state, integration, resource, environment
## Ask
Form and rank three to five falsifiable hypotheses, each with its prediction; mark each confirmed, plausible, falsified
or inconclusive against the evidence; cite evidence with its strength; list what you could not check; name the one
probe that separates your top two. Return JSON conforming to the output schema. Do not change any file.
```

## Invocation

```bash
run=$(mktemp -d "${TMPDIR:-/tmp}/debug.XXXXXX")
skill=.claude/skills/debugging
```

Start the investigator in a fresh session, read-only, at the checkout's top level, with `$run/brief.md` as its only
input and `$skill/references/investigation.schema.json` as its output schema, writing its report to
`$run/hypotheses.json` and its events and errors beside it. Load no user configuration, plugin, MCP server or hook:
read-only does not stop an MCP tool. Keep the session, since the second message resumes it.

Validate before reading: a report with no hypotheses or no checks run is not an investigation; say so and rerun with the
missing evidence added. Distinguish the failures: a nonzero exit with no event logged is a launcher failure (a missing
binary, a sandbox refusal, a bad flag), and a quota or credits refusal in the events or errors is the service's limit,
recorded in the run's log, after which another independent agent with a non-overlapping mandate takes the lane. Never
cycle through retries on either failure.

## The second message: your ranking

Only after `hypotheses.json` exists and has been read. Resume the same session with `$run/ranking.md` as the message,
writing the reply to `$run/reconciliation.json`.

`ranking.md` carries your three to five hypotheses with predictions and asks the investigator to attack them: which does
the evidence already falsify, which prediction is cheapest to test, where the two lists agree and why that agreement is
not proof.

## Reconciliation, against the original loop

You write the reconciliation in the run folder: the merged list with each hypothesis's status from both lanes, the one
probe chosen next with its prediction, and the adjudication of every disagreement in one sentence each. The top
hypothesis is tested through the phase 1 loop, never accepted on agreement. The commit body of the eventual fix names the
hypothesis that held and the ones that didn't.
