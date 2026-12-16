# How to run a lane

Every lane runs under one runner, `tools/check <lane>`, with one versioned JSON result format
(`tools/runner/result.schema.json`). The lanes are defined once, in `tools/lanes.toml`.

| item | rule |
|---|---|
| cwd | the repository root; the runner refuses to start elsewhere |
| command | `tools/check <lane>` after `uv sync --frozen`; the shim runs `uv run --no-sync python tools/runner/check.py`. `--only <step>` (repeatable, a step name or group) runs part of a lane, which is how each CI job runs one gate |
| the lanes | unit, contracts, lint, rust, fuzz, network and ring today (fuzz replays the frame decoder's corpus in Python and through the `cargo fuzz` target's property in Rust; network runs the transport over localhost sockets and a peer process; ring runs the CPU ring in two steps, `pytest` for the quick tests and `slow` for the tests that serve whole sessions, and `tools/check ring --nightly` gives the slow step its nightly sizes, which the nightly workflow runs); gpu (phase 4), bench and e2e (phase 5, an operator on rented rings, never CI) report `unsupported` with the phase that adds them |
| goldens | `uv run --no-sync pytest --run-contracts --update-goldens -n 0` rewrites the contracts' goldens, schemas and corpus manifest, and `--run-fuzz` the fuzz seeds; each rewritten file is a visible skip, the flag is refused when `CI` is set, and a fresh `tools/check contracts` and `tools/check rust` follow the review of the diff |
| services | unit, contracts, lint, rust, fuzz and network need none and run offline once the environment is synced (network binds sockets on localhost only); the ring lane starts its stage processes itself; gpu, bench and e2e run on rented boxes the operator's tooling provides, never with provider credentials in the checkout |
| opt-in flags | a bare `pytest` is the unit lane; every other pytest lane runs only under its `--run-<lane>` flag, one lane per run, and its folder is not collected without it |
| seeds | the runner passes `--randomly-seed=<n>` and records it; `--seed <n>` replays an order. Hypothesis prints `@reproduce_failure(...)`; proptest writes `proptest-regressions/` |
| case selection | `pytest path::test[case-id]` for a parametrized case, or the `replay` command a failure carries in `out/<lane>.json`. A registry id is the marker's argument, which neither `-k` nor `-m` matches, so find an id's Python tests with `grep -rn 'assertion("<ASSERTION-ID>")'` and run their node ids. A Rust test carries the id in its name, so `cargo nextest run --manifest-path node/transport/Cargo.toml <id>__` (for example `golden_4__`) selects it |
| result path | `out/<lane>.json` (pass, fail, inconclusive, infrastructure_error or unsupported, each failure with its node id, assertion ids, message and replay command) and the JUnit files beside it, which the budget check and the registry join read |
| exit semantics | 0 pass; 1 fail; 2 inconclusive (a statistical rule crossed its threshold; never rerun until green); 3 infrastructure error (a tool, service or box failed; the lane did not judge the code); 4 unsupported (the lane is not built yet, its phase named); 64 a usage error, with no result written. A missing result file is never a pass |
| fixing | `tools/check fix` runs the safe fixers and prints every finding left as `rule path:line message`; it is not a lane, since it changes files |
| selection | `tools/check select --base origin/main` prints the lanes a change from the base's merge base runs (`lanes: ...`, the last line) and writes `out/selection.json`; a lane is chosen by a change under its paths, to one of its inputs in `tools/lanes.toml`, to a module its tests reach by an import or a string naming it, which the runner computes from the tests, or to a data file it reads beside its Python, and whenever its tests reach a module no file holds, as after a delete or a move. A data file is one that is neither Python nor documentation, and it counts as read by each lane that runs or imports a Python file in the data file's folder, or in the nearest folder above it that holds one, below the folder of the workspace member that holds the data file; one outside every member, or whose nearest Python no lane runs or imports, chooses every lane. So a golden beside a test or a package's JSON needs no input; an input is needed only for data a lane opens by path from elsewhere. The table's `[select]` mode is `shadow`, its one mode until live mode lands with its full-run gate, so every lane runs and the record names the ones it would skip. |

`tools/check unit` in order: `pytest -m "not serial"` under xdist, then `pytest -m serial -n 0`, then the budget check
(a `unit` test over 100 ms or a `model` test over 2 s fails the lane, each named, its time being its duration less the
cyclic garbage collector's pauses inside it, which cost in proportion to the whole worker's objects; under
`--coverage`, CI's run, and
`--report-budgets`, the manual `lanes` hook's run on the laptop when no hook box is set, the overruns are reported and
judge nothing, since the budgets hold only on an idle machine without coverage; the hook box enforces them), then the
registry join (an id registered for the lane with no passing test fails the lane). Nothing enforces the budgets at
merge. A `lanes` run while the box is down runs its lanes on the laptop with the budgets reported, and the next run
on the box runs the whole unit lane and fails on any test still over its budget when timed again alone, naming the test
and both its times. `-q` is not used: the agent reading the output needs to
see which test ran.
