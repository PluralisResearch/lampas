# One knob transaction

A knob is any value the engine reads that an epoch manifest, an execution profile or a request could change. "Derive,
never hardcode" (rule 6) makes a literal that a profile could change a defect, so a new value lands as one transaction
across its decision, its schema field and its test. The registry is `contracts/knobs.toml`, and the contracts lane checks
it: KNOBS-1 (the registry names exactly the profile's fields, with their types' ranges and values) and KNOBS-2 (the
decoder accepts each knob at its bounds and refuses it one step past them, naming the field). Review check 27 covers the
rest of this checklist.

1. **The decision.** The value has a recorded decision that names it, its scope and who owns it. Without one, stop and
   raise it; a knob without a decision is a decision taken in code (review check 10).
2. **Its home.** The contract that carries it: the epoch manifest (the ordered stages, their layer ranges, the epoch),
   the execution profile (sampling defaults, drafting rule, draft length, prefill chunk size, engine build) or the
   request. The scope (ring, model, request) follows from the home.
3. **The schema field**, in the contract package that owns the home: the unit in the field name
   (`lease_length_min`), `minimum` and `maximum` from the range, a `default` only when the default is a fleet constant,
   and a description that states the unit and when a change applies (next epoch, next round, next request).
4. **Its registry entry** in `contracts/knobs.toml` (path, unit, range or values, default source, when it lands, the
   decision), then the schemas and goldens regenerated with `--update-goldens`, never hand-edited: the contracts lane
   fails on drift between the types, the generated schemas and the goldens.
5. **The parser is the range check.** The contracts parser refuses a value outside the range and any value that
   switches a safety mechanism off (a zero lease, an empty key, a negative timeout); nothing downstream defaults a
   refused value. State what 0, empty, None, a negative value and the maximum do (security-review S5).
6. **The reader takes the value from its home**, never from a module constant: the coordinator reads the manifest, the
   stage reads the profile, the endpoint reads the request. A fallback literal in the reader is the defect the rule
   exists for.
7. **The test** shows the range and the effect: one parametrize table with the minimum, the maximum, one value below and
   one above (refused by name), and one case showing the effect (a 15-minute lease lapses at 15, not at 60). Each row's
   docstring names the failure it catches (the testing skill).
