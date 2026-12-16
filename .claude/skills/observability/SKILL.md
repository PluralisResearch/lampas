---
name: observability
description: Load before writing any try/except, retry, fallback or defensive check, before emitting a log line or adding an event, and before touching the telemetry path to the server.
---

# observability

Defensive code only where it is necessary, everything well logged, logs easy to send to the server through proper
libraries. Built on an injected sink, render-only logging, a closed event catalog, severity as impact and one scrubber.

Scope: when a catch is allowed and how that holds against agents, retries at boundaries, the questions before the
signals, the telemetry sink and the event catalog, correlation ids, severity as impact, sampling, secrets, and how
events reach the server.

## Error handling: a catch needs one of three reasons

1. **An enumerated recoverable condition at a boundary** (the transport, a vendor library, the filesystem, the server's
   control API, the local engine process) with a designed handler: a bounded retry on an idempotent operation from the
   boundary's enumerated list, a counted outcome (`outcome=failure`, `reason=<enum>`), or a conversion to a typed error
   from the contracts' error taxonomy.
2. **Resource cleanup.** Prefer `with` and context managers; `try/finally` where none exists.
3. **The process supervisor**, which turns an invariant violation into one logged event and a process exit. The fleet is
   crash-only; restart is the cheap correct response.

Everything else is a defect: a blanket `except Exception` in a component (ruff BLE001), `except: pass` or `continue`
(S110, S112, E722), catch-log-rethrow (TRY201, TRY400), `contextlib.suppress` outside a boundary module, a defensive
`if x is None` for a condition the type or the contract already excludes (validate once at the boundary, trust inside),
a fallback that fabricates data (refusal over fabrication), a retry outside the enumerated list, a swallowed
`CancelledError`. Invariant violations raise a typed error and crash; never `assert` in production. Rust: no `unwrap` or
`expect` outside tests, typed errors with `thiserror` in libraries and `anyhow` only at a binary's edge, no `let _ =` on
a `Result`, `?` everywhere else. Every catch that keeps running logs exactly one typed event with the exception
attached; the code that gives up logs once, where propagation stops; lower layers add context to the error, never a
second line.

## Making the catch rule hold against agents

Coding agents sprinkle try/except where nothing needs it, so the rule never depends on memory. Three enforcers.

1. **Lint.** ruff `BLE` (blanket except), `TRY` (TRY002 raise a typed error, TRY003 the message inside the exception
   class, TRY201 re-raise plainly, TRY300 else instead of return in try, TRY301 raise inside try, TRY400 `exception` not
   `error` in a handler, TRY401 no redundant exception in the message), `S110` and `S112`, `E722`, `PERF203` (try inside
   a loop). Outside tests these rules follow the suppression rule of the coding-practices skill: the proper fix by
   default, and where a catch must exist, its suppression's `why:` names which of the three reasons above it has; the
   gate-fixer never adds one.
2. **The try budget.** `tools/lint/try_budget.py` walks the syntax tree of every production module (each workspace
   member's `src/`). A catch (a try with an `except` or `except*` handler, or a `contextlib.suppress` call) is allowed
   only in a module that `tools/lint/try-budget.toml` lists for its package with the boundary it guards, and each
   package's count stays within its budget. A cleanup-only try/finally is not a catch. A missing package has a budget of
   zero. In Rust, `tools/lint/catches.py` runs the ast-grep rules of `tools/lint/catches.yml` (`Err(_) =>`, `.ok();`,
   `unwrap_or_default()`) with boundary folders, `// boundary: <name>` comments and per-crate budgets in
   `tools/lint/catch-budget.toml`.
3. **Review.** Checks 15 and 18 of the review skill: the catch audit lists every handler in the diff with its reason and
   the errors it would also swallow, and rejects a catch that passes under both the bug and the fix.

## Retries at unreliable boundaries

Networks fail, and the design says what to do about each failure rather than retrying blindly.

- **Classification first.** Every boundary (the server's control API, the peer QUIC path, the local engine process)
  declares its retryable errors in a table in the contracts: named typed conditions and status codes with their
  rationale (connection refused, reset or timed out on an idempotent read; 429 and 503 with Retry-After). Everything
  unnamed fails fast with a typed error. Only idempotent operations retry; a mutation retries only with the same
  operation id or idempotency key and a fresh nonce.
- **One library, one policy object.** Python retries go through stamina (exponential backoff with full jitter, a cap on
  attempts and on total time, retry only on the named exceptions, async aware, a testing mode that disables backoff);
  a `RetryPolicy` value in the contracts (exception classes, maximum attempts, base and cap delay, total deadline) is the
  only way to configure it, and no hand-written `while True: try:` loop exists anywhere. Rust uses backon inside the
  boundary modules under the same policy shape (toolchain-rust).
- **Bounded and budgeted.** Full jitter (`sleep = random(0, min(cap, base * 2**attempt))`), at most three attempts, a
  deadline that propagates (`asyncio.timeout` around the whole operation, never per attempt only), and a per-client
  retry budget that keeps retries under about 10% of requests; when the budget is spent the call fails fast. Retry at
  one layer only: the adapter retries and the callers above it never do.
- **Circuit breaker per remote.** A breaker opens after a run of failures, fails fast while open, and probes half-open on
  a timer. State changes are typed events.
- **Server-directed backoff.** `Retry-After` is honoured exactly; the heartbeat cadence and the shipped log level come
  from the server, so a struggling server can slow the fleet down.
- **Never on the frame path.** Frames are not retried at the application layer: QUIC recovers packet loss, a path event
  moves the link, and a stage that stays silent is a heal. An application retry of a frame would reorder the ring. The
  same holds for anything inside the round budget.
- **Observed.** Every retry emits one INFO event with the attempt number and reason; the give-up emits once at the
  impact level; breakers and budgets are metrics.

## First the questions, then the signals

Before adding an event, a metric or a span, write the two to four questions the person on call will ask about the
feature ("what share of renewals were rejected, and for which reason?", "how long did the heal take, detection to
resume?"). Every signal answers one of them; a signal that answers none is noise and is not added. The question is
recorded with the catalog entry. Metrics say that something is wrong, the round and boundary events say where, and the
typed reason says why.

## Logging: one sink, typed events, render only

- **Library.** structlog, exact-pinned. Components never import `logging`, `structlog`, `loguru` or print (ruff
  TID251, T20); they receive a bound logger from the one sink, `pluralis.telemetry`, whose sink module is the only
  module exempt from TID251 (`ruff.toml`). Third-party stdlib logging is captured at the sink through
  `structlog.stdlib.ProcessorFormatter`, never elsewhere. Rust emits no events yet; its telemetry
  crate (phase 2) will be the only crate that names `tracing`, feeding the same envelope.
- **Events, not strings.** `event_name` is a closed `subsystem.object.verb` catalog declared in the contracts with its
  level, phase, required fields, a fixed past-tense message and the reason enum (`ring.epoch.fenced`,
  `lease.renewal.rejected` with `reason=stale_epoch`). Adding an event is a contracts change with a fixture; the
  one-event transaction is `references/event-transaction.md`. Variables are typed fields, never interpolated into the
  message.
- **The envelope.** `schema_version`, UTC `ts`, `event_name`, `level`, `outcome` (`success`, `failure`, `unknown`),
  `subsystem`, `phase`, `evidence_kind`, a monotonic `offset`, then the correlation ids in scope. Payload fields are flat
  scalars, `*_ms` on the monotonic clock, `*_count`, digests as 12-hex prefixes. No nested objects, and never prompts,
  tokens or user text.
- **Correlation by contextvars.** `trace_id`, `session_id`, `request_id`, `ring_id`, `epoch`, `machine_id` and
  `node_run_id` are bound at task entry with `bind_contextvars` and cleared at task start, `merge_contextvars` first in
  the processor chain. A field is present when in scope and absent otherwise, never an empty string.
- **Severity is impact, outcome is a field.** DEBUG: tracing detail, off by default. INFO: the factual record and every
  handled condition, however unpleasant (a rejected renewal, an evicted session, a fenced epoch). WARNING: a fail-closed
  guard engaged or a typed mismatch, visible through its rate. ERROR: no designed handler, someone debugs today; a
  healthy ring has zero ERROR lines. Alerts key on metrics the sink increments from the typed event, never on log text.
- **Sampling and volume.** Deterministic hash sampling on the causal id (`session_id` on the request path, `epoch` on
  the ring path), so a stream survives whole or not at all; per-window unsampled summaries carry every denominator; on
  any ERROR the sampler escalates the bound context to 100%. Nothing is emitted inside the frame hot path: emit at round
  and boundary events through a bounded buffer, oldest dropped, drops counted (`telemetry.buffer.dropped`).
- **Secrets never, the scrubber as a backstop.** No node keys, bearer tokens, presigned URLs, nonces or digests of
  secret material; exception messages are treated as sensitive. One regex scrubbing processor sits last in the chain.

## Shipping to the server

Each node keeps one local JSONL record in the envelope, rotated at 7 days or 200 MB, so an agent debugging on the box
parses the same shape the server stores. The daemon (`node/nodelet/`, reserved) keeps an append-only outbox with a
cursor and ships batches to the server's event ingest at least once, deduplicated by the envelope's offsets, bounded in
bytes with the oldest dropped and the drops counted, store-and-forward through a server outage. The shipped level is
policy the heartbeat reply carries. Until the daemon exists, the engine's sink writes the local record only.

## Finish checklist for a change that catches or logs

1. Name the reason for each catch (boundary, cleanup, supervisor); delete the rest.
2. The exception is logged once, at the impact level, where it stops propagating, with `exc_info`.
3. Every event name exists in the catalog with its fields and fixture; correlation ids are bound, not interpolated.
4. Nothing new emits on the frame path; hot events are sampled and summarised.
5. The scrubber test passes on the new fields; no secret-shaped value appears in a fixture.

## References

The questions-first preface follows addyosmani/agent-skills `observability-and-instrumentation` (MIT), rewritten here.
The adaptation record is `../ADAPTATIONS.md`.
