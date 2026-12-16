# One test contribution, registry entry to replay command

The example is the lease renewal's freshness rule: a replayed renewal is refused.

1. **The registry entry**, in `contracts/assertions.toml`, before any test code:

   ```toml
   [[assertion]]
   id        = "LEASE-3"
   clause    = "a renewal whose nonce was already consumed is refused with reason replayed_nonce and leaves the deadline unchanged"
   source    = "node/engine/src/pluralis/engine/ports.py, the lease source"
   tier      = 0
   lanes     = ["unit"]
   platforms = ["any"]
   faults    = []
   evidence  = "the deadline before and after the replay, compared exactly"
   owner     = "engine"
   ```

   `platforms` says where the clause must have a passing test: an entry that names operating systems (`linux`,
   `macos`, `windows`) is expected only on those, so a test that exists on Linux alone names `["linux"]`; `any` and
   `cuda` limit no operating system, and the schema refuses `any` beside an operating system. CI runs on Linux, so an
   entry limited to `macos` or `windows` is checked only on a machine of that system.

2. **The design review**, when the maintainer asks for one or approves a proposal for one: the parametrize table, each
   case with the failure it names, goes to an independent reviewer before the test body is written.
3. **The independent expectation**, derived by hand from the clause, never from the code: the deadline after a replayed
   renewal equals the deadline before it, and the reason is the literal `replayed_nonce`.
4. **The test**:

   ```python
   @pytest.mark.unit
   @pytest.mark.assertion("LEASE-3")
   @pytest.mark.parametrize(
       ("first", "second", "reason"),
       [
           pytest.param(("n1", 100), ("n1", 100), "replayed_nonce", id="same-nonce-same-id"),
           pytest.param(("n1", 100), ("n1", 101), "replayed_nonce", id="same-nonce-new-id"),
       ],
   )
   def test_replayed_renewal_is_refused_and_extends_nothing(first, second, reason):
       """A renewal carrying a consumed nonce is refused by name and the deadline stays where the first renewal put it;
       accepting it would let one signed renewal extend validity forever."""
       lease = Lease(clock=FakeClock(start_wall=START))
       lease.renew(nonce=first[0], renewal_id=first[1])
       deadline_before = lease.deadline
       with pytest.raises(RenewalRejected, match=reason):
           lease.renew(nonce=second[0], renewal_id=second[1])
       assert lease.deadline == deadline_before
   ```

   Rust form: `lease_3__replayed_renewal_is_refused_and_extends_nothing` under nextest, a `proptest` sequence over
   renewal orders with `proptest-regressions/` committed.
5. **Red, then green.** Run it against the code with the nonce check removed: it must fail for the named reason; restore;
   it passes. For an existing behaviour, the mutation check instead: each of the five mutations that applies turns at
   least one row red.
6. **Lane and replay.** `tools/check unit` runs it; a failure prints its replay command,
   `uv run --no-sync pytest --randomly-seed=<n> -n 0 node/engine/tests/test_lease.py::test_replayed_renewal_is_refused_and_extends_nothing[same-nonce-new-id]`.
7. **The metadata travels**: the plugin reads the id's lanes from the registry and refuses an unknown id or a lane the
   id isn't registered for at collection, so the entry in step 1 is the gate, not a comment.
