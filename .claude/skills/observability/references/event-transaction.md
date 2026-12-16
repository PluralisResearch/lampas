# One event transaction, catalog entry to emission

Events come from a closed `subsystem.object.verb` catalog in the contracts, each with its level, phase, required fields,
a fixed past-tense message and the reason enum. Adding one is a contracts change with a fixture, and it starts with the
on-call question it answers. The catalog and the sink land in phase 3; this is the transaction they follow.

1. **The question.** "How many renewals were rejected in the last hour, and for which reasons?" One event answers it:
   `lease.renewal.rejected`.
2. **The catalog entry**, one JSON Schema 2020-12 file per subsystem under the contracts' events catalog:

   ```json
   {
     "event_name": "lease.renewal.rejected",
     "question": "how many renewals were rejected in the last hour, and for which reasons",
     "level": "INFO",
     "phase": "renewal",
     "message": "Lease renewal rejected",
     "required_fields": ["ring_id", "epoch", "renewal_id", "reason"],
     "reason": ["stale_epoch", "replayed_nonce", "expired", "unknown_ring", "signature_invalid"],
     "privacy": "ids and enums only; no nonce value, no key material, no signature bytes"
   }
   ```

   INFO because a rejected renewal is a handled condition (severity is impact); a fail-closed guard would be WARNING.
   The privacy line is the decision the scrubber backstops, not the plan.
3. **Generate**, never hand-edit: the contracts' codegen writes the Python `EventName` and `Reason` enums and the Rust
   `EventName` enum that the Rust telemetry crate's `event!` macro will accept (phase 2), so a name outside the
   catalog does not compile.
4. **Fixture and golden.** The fixture is one rendered envelope (`schema_version`, UTC `ts`, `event_name`, `level`,
   `outcome: failure`, `subsystem: lease`, `phase`, `evidence_kind`, `offset`, the correlation ids in scope, then the
   flat payload). The golden's update command is a visible skip locally and refused under CI.
5. **Compatibility.** An added event is additive; the events contract version bumps; a consumer older than the entry
   preserves unknown fields and counts the event under its name.
6. **Check.** `tools/check contracts`: the schema, the fixture against it, generated-code drift, the canonical-bytes
   golden. Green before the emission is written.
7. **Emit through the sink**, never a logger. Python, with the bound logger the sink handed out and the correlation ids
   already bound:

   ```python
   log.event(
       EventName.LEASE_RENEWAL_REJECTED,
       outcome=Outcome.FAILURE,
       reason=Reason.REPLAYED_NONCE,
       renewal_id=request.renewal_id,
   )
   ```

   Rust, once its telemetry crate lands (phase 2): `event!(EventName::LeaseRenewalRejected, outcome =
   Outcome::Failure, reason = Reason::ReplayedNonce, renewal_id = id)`. The scrubber test runs over the new fields;
   nothing emits on the frame path.
