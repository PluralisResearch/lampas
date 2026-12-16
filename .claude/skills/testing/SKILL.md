---
name: testing
description: Load before writing, changing, deleting or reviewing any test, fixture, property test or test dependency in this repository.
---

# testing

The governing metric is count discipline. Fewer, sharper tests beat many echoes; a test that cannot fail for a reason a
user would notice is maintenance cost with no detection payoff, and deleting it is a positive contribution.

**The test budget (the maintainer, 2026-11-02, after the R2 download reached 4,666 lines of tests for 3,155 of code).**
One test per behaviour a user would notice. A new case goes into an existing parametrized table where one fits. A review
finding or a fixed bug earns a new test when two things hold: the bug has a real chance of coming back (the code changes
often, the logic is easy to get wrong again, or the failure would be silent), and the test is a good one (it checks the
behaviour, runs fast and deterministically, and names the break when it fails). Otherwise the fix lands without a new
test. In tooling, test lines stay at or under the lines of code they cover. The mutation check confirms the behaviours
that matter are guarded; it is not a target to raise until every mutant dies. A pull request whose tests far outnumber
its behaviours is a review finding.

Scope: the name-the-break gate, integration first, the mirror-assertion and change-detector bans, parametrize and
fixture form, properties, the lanes and their flags, the registry, no auto-retry, deliberate defects and the mutation
check. How to run a lane is `references/lane-recipe.md`; one complete contribution is `references/test-contribution.md`.

## Cadence: tests land with the feature, never after everything

For a state machine, a protocol step or a bug regression, write the acceptance check first as a failing test (the
Hypothesis model, the conformance case, the regression test); every other feature's tests land with the feature. Every
lane runs in CI on each push, with the merge queue as the gate, and while you work you run the tests you change through
`~/.local/bin/safe-test`; a pull request without tests for the behaviour it adds is a finding under review check 25;
after each phase the lane that exercises it runs at the cheapest tier that can (the CPU ring before a rented GPU, one
GPU before a rented ring).

## Gate 0: name the break

Before writing a test, write its one-line docstring: the distinct production failure it catches. Three questions: what
production change makes it fail; which existing test already catches that (then stop); can an existing test be
extended with one parametrize row instead. Then draft the cases as a parametrize table. A design review of the table by
an independent reviewer runs when the maintainer asks for it or approves a proposal for one; when it runs, write
the tests after it. Derive every expected value by hand: a literal or a hand-checked fixture in the table. An
expectation computed by the code under test, or by its helpers, passes whatever the code does (a mirror assertion) and
is rewritten.

## The rules

| # | rule | enforcer |
|---|---|---|
| 1 | One functionality per test, named for the behaviour: `test_lease_expiry_fences_stale_writer`, never `test_lease_works`. Never an attribute, a type or a private detail | review |
| 2 | The docstring names the failure, and the failure is a bug, not a decision. A test that only an intentional decision can fail (a constant's value, exact message wording, private structure) is a change detector: it fires on redesign and sleeps through bugs. Test the behaviour that depends on the decision: not `MAX_ATTEMPTS == 3` but "the fourth attempt never happens" | review |
| 3 | Arrange, act, assert; no logic in tests; one scenario per test, co-occurring invariants of that scenario welcome and each named in the docstring | ruff PT, review |
| 4 | Parametrize with ids wherever cases share a skeleton; ids are `[a-z0-9-]` and read as the case | ruff PT006, PT007; pytest's strict parametrization ids |
| 5 | `pytest.raises(match=...)` always; floats through `pytest.approx` with a declared tolerance | ruff PT011 with `raises-require-match-for = ["*"]`, review |
| 6 | Fixtures for shared setup, narrowest scope, chains no deeper than two; `tmp_path`, `monkeypatch` (on the environment, never on our modules) and `caplog` over hand-rolled equivalents | ruff PT, `tools/lint/sentinels.py`, review |
| 7 | Properties (Hypothesis, proptest) for state machines and large input spaces: the lease lifecycle, epoch transitions, the credit machine, the codec. Assert the strongest property the code supports (the catalogue below); never a property that echoes an example test of a plain function | review |
| 8 | Realistic inputs, real collaborators: feed the component the shape production produces (a recorded frame trace, a round record, a manifest) and run the real neighbour. Nothing of our own code is faked; the only doubles are the clock (`pluralis.testing.clock.FakeClock`) and the rented box. A mock earns no assertions: an assertion on a mock passes when the mock is present and says nothing about the component | `tools/lint/sentinels.py` refuses monkeypatching our modules, review |
| 9 | No auto-retry, ever. A flaky test is a bug in the test or the code; fix it or delete it. No rerun plugin enters the lock | the lock diff |
| 10 | Integration first. Most tests drive real processes and real sockets: the ring lane runs three stage processes from a manifest against a one-process reference, the network lane runs the transport over localhost, the gpu lane runs single stages on a rented GPU, and the lint lane runs each gate on a planted violation. A unit test exists only where a pure function's logic is the risk (the sampler, the memory rule, the draw address). "An end-to-end run would catch it" never counts as coverage of a lane that exists | review |
| 11 | Every test carries `@pytest.mark.assertion("ID")`, the id registered in `contracts/assertions.toml` for the test's lane; a unit-lane test also carries exactly one size marker, `unit` (100 ms) or `model` (2 s). The test kit refuses anything else at collection; a Rust test carries the id lowercased as its name's prefix (`codec_1__every_bf16_pattern_round_trips`) | the test kit's plugin |
| 12 | A test's lane is its location: the lane in `tools/lanes.toml` whose paths contain the file, else the unit lane. A lane's folder is collected only under its `--run-<lane>` flag, and a lane run collects only its own paths | the test kit's plugin |
| 13 | Every failure prints its id, its seed and a replay command; structured results are mandatory and a missing result never means pass | `tools/check` |
| 14 | Goldens have an explicit update command (`--update-goldens`, refused under CI) and a diff of their rendered fields; the suite keeps deliberate defects that must fail their assertions | the contracts lane, GOLDENFIX-1 to 3 |
| 15 | `pytest-randomly` and `pytest-xdist` are on by default; an order-dependent test is fixed, never pinned | `pytest.ini` |
| 16 | Your code, not the framework: test the contract at your boundary (the event emitted, the frame produced, the record written), never a library's documented mechanics; when a library surprised you, one narrow characterisation test names the assumption. A constructor, getter, constant or pass-through earns a test only when it validates, normalises, defaults, derives or causes a side effect | review |
| 17 | Production classes carry production methods only: cleanup that only tests need lives in the test kit | review |

## Realistic inputs, not mocked neighbours

Most modules take a well-defined input from a neighbour, and testing them against that input with the real neighbour
running is cheaper and more honest than mocking it: a scheduler test replays a recorded round trace; a coordinator test
drives real stage processes on the CPU with the tiny configuration of the model; a codec test decodes the committed
golden bytes. The test kit ships the corpora (frame traces, round records, manifests) as fixtures. Mock nothing of ours;
at a vendor boundary you cannot make real, pin exactly the vendor behaviour you rely on in one characterisation test.

## Property tests

Hypothesis generates the inputs, so a property test needs a check that works without a hand-written answer. These parts
of the repository have one:

| code under test | what the test checks for each generated input |
|---|---|
| the frame codec, canonical bytes, every wire DTO | encoding then decoding returns the same value; the committed goldens are fixed cases of this check |
| suspend and resume | a resumed session carries on exactly where it stopped |
| the Rust codec, the ring, the exact sampler | it agrees with a slower implementation we trust: the Python codec, the one-process reference, an enumeration |
| canonicalisation, the idempotent insert, a replayed command | running it a second time changes nothing |
| credits, epochs, committed tokens | credits stay between zero and the window, an epoch keeps one writer and no committed token is withdrawn, whatever the order of steps |
| per-window summaries | the merged summary doesn't depend on the order or the grouping of the merges |

Everything else gets a table of examples. When several checks fit, write the one that would catch the most bugs; "it
didn't raise" catches the fewest. Get the expected value from somewhere other than the code under test. Build valid
inputs in the strategy rather than discarding bad ones with `assume()`, and leave Hypothesis's health checks on. When a
test fails, look at the shrunk input and work out whether the check or the code is wrong before editing either. An input
the nightly finds becomes a regression test with a name. Don't put `@settings` on a test, except `suppress_health_check`
with a reason, because it silently overrides the nightly profile.

## Forms

```python
@pytest.mark.unit
@pytest.mark.assertion("SAMPLER-4")
@pytest.mark.parametrize(
    ("drafted", "accepted", "committed"),
    [(5, 5, 6), (5, 3, 4), (5, 0, 1)],
    ids=["all-accepted-plus-bonus", "partial", "first-rejected"],
)
def test_round_commits_accepted_prefix_plus_bonus(drafted, accepted, committed):
    """A round commits exactly the accepted prefix plus the bonus token; a wrong cut would double-commit or drop."""
    assert commit_count(drafted=drafted, accepted=accepted) == committed
```

## Lanes

`tools/check <lane>` runs a lane and writes `out/<lane>.json`; the lanes are defined once, in `tools/lanes.toml`:
unit and contracts (each push, 30 s each), lint (every static gate and the proofs that each gate fails on a planted
violation), rust (the cargo gates), fuzz (the saved corpora, in Python and through the `cargo fuzz` target's property in Rust), network (the transport over localhost), ring (phase 3), gpu (phase 4), bench and
e2e (phase 5, run by an operator on rented rings, never by CI). A bare `pytest` runs the unit lane and must stay green on
any machine.

## Finish checklist

1. The mutation check: mutate the code each new test guards and watch it go red for the expected reason, then restore.
   Five mutations, at least one test red for each that applies: a wrong constant or argument; the wrong branch taken; a
   missing state change or side effect; an empty or default return; missing validation for zero, empty, None,
   unauthorised or malformed input. A mutation nothing catches means the behaviour is unprotected or the test is a
   tautology.
2. Every test carries its failure line and its registry id; `raises` has `match=`; floats use `approx`; families have
   ids.
3. No fixture chain deeper than two; output clean; no new test dependency in the lock without its pull request.
4. Two runs in random order pass.

## Pre-refuted excuses

"Coverage is low here" (coverage is not a reason; a named failure is). "It's flaky, add a retry" (never). "The e2e
covers this" (never counts). "I'll adjust the assertion" (establish whether the contract, the implementation or the
expectation is wrong; change an expectation only with independent evidence, and show the corrected assertion still
catches its named defect). "A fake of the stage would be faster" (run the real stage on the CPU; a fake of our own code
proves the fake).

## References

Adapted from obra/superpowers `writing-good-tests.md` (MIT): the mirror-assertion and change-detector bans, "your code,
not the framework", "the mock earns no assertions" and the mutation check. The adaptation record is `../ADAPTATIONS.md`.
