---
name: verify
description: Load before claiming a feature works. The feature map, how to check each feature the way its user would, from the gates and lanes today to the CPU ring and the GPU stage.
---

# verify

A passing unit test proves its clause; it does not prove the feature a person or an agent uses. Before saying a feature
works, drive it the way its user would, read what the user would read, and show that output in the same message (the
finish gate of coding-practices). Each row names the user, the command, what to read, and what a pass looks like.

## The gates and lanes (phase 0)

| feature | its user | how to verify it | a pass |
|---|---|---|---|
| the environment | anyone cloning the repository | `uv sync --frozen`, then `tools/check unit` | exit 0 twice; the lock was not rewritten (`git diff uv.lock` is empty) |
| a lane | an agent proving a change | `tools/check <lane>`, then read `out/<lane>.json` | `status` is `pass` and the exit code is 0; a lane not built yet says `unsupported` with its phase and exits 4 |
| one gate in CI | a CI job | `tools/check lint --only <step>` or `tools/check rust --only <step>` | the step's line reads `pass` in the summary and in the JSON |
| the registry hook | a test author | write a test without `@pytest.mark.assertion("ID")` and run `pytest <file>` | collection fails and names the test; `tests/lint/test_registry_plugin.py` holds every case |
| the lane flags | a test author | `pytest --collect-only -q` and `pytest --run-<lane> --collect-only -q` | the bare run lists no file from a lane folder; the flagged run lists only that lane's |
| the import law | a code author | `tools/check lint --only imports` | `Contracts: 7 kept, 0 broken.`; a planted violation breaks exactly its contract (`tests/lint/test_import_contracts.py`) |
| the hard checks | a code author | `uv run --no-sync python tools/lint/<check>.py <file>` on the file you changed | exit 0, or one `path:line: rule: message` line per finding |
| the fixers | the gate-fixer agent, or anyone after a rule change | `tools/check fix` | it rewrites only what the tools fix safely and prints every finding left as `rule path:line message`; exit 0 when none are left |
| the commit hooks | a committer | `uv run --no-sync pre-commit run --all-files`; `uv run --no-sync pre-commit run --hook-stage commit-msg --commit-msg-filename <file>` | every hook passes on the tree; a message crediting an AI fails and a Conventional one passes |
| the git guardrail | an agent | feed hook JSON to `.claude/hooks/git_guardrail.py` (`tests/lint/test_git_guardrail.py`) | each dangerous command exits 2 and names its rule, never the command |
| the gate-fixer's guard | the gate-fixer agent | feed hook JSON to `.claude/hooks/fixer_guard.py` (`tests/lint/test_fixer_guard.py`) | an edit adding a suppression and any command beyond `tools/check`, `git diff` and `git status` exit 2 |
| the Rust gates | a Rust author | `tools/check rust` | all eight steps pass; `cargo clippy ... -- -D warnings` prints no warning |
| the contracts | an author changing a contract | `tools/check contracts`, then `tools/check rust` | both pass; a changed type fails GOLDEN-3 with a diff of the rendered fields until `uv run --no-sync pytest --run-contracts --update-goldens -n 0` rewrites the goldens, and the Rust replay (GOLDEN-4) then decodes the new bytes |
| the fuzz corpus | an author changing a decoder | `tools/check fuzz` | every saved input decodes or is refused with a `ContractError`, and the seed mutations raise nothing else |
| the transport | an author changing a link or an adapter | `tools/check network` | the lifetime suite passes on memory, TCP and QUIC, and the bridge's held-view cases pass with a peer in its own process |
| the bridge from Python | the engine (phase 3) or an operator | `uv run --no-sync python -c` with `pluralis.transport.Transport`, `open`, `acquire_buffer`, a `memoryview`, `send`, `receive` | a held view of a received frame reads its bytes after the frame object is gone, and `send` refuses a buffer while a view of it is held |
| the generators | a contributor adding a package or a lane | run `tools/new package <name> --summary "..."` in a scratch copy first (`tests/lint/test_generators.py` does) | the copy passes `tools/check lint` with the new package in it |
| CI | a reviewer | read the workflow file and `grep -nE 'uses: .*@' .github/workflows/*.yml` | every `uses:` is pinned to a 40-character SHA with its version in a comment; every job has `contents: read` at most |

## The CPU ring (phase 3, reserved)

The ring's user is a client of the coordinator. Verification will start three stage processes on the CPU from a
manifest with the tiny DeepSeek V4 configuration, send requests through the coordinator's endpoint, and compare the
streamed tokens with the one-process reference on the same draw addresses, through a rejection, a stale frame and a
cancel (`tools/check ring`). What to read: the round records, the JSONL events filtered by `ring_id` and `session_id`,
and the delivered offsets. This section gets its commands when phase 3 lands them.

## The GPU stage (phase 4, reserved)

The user is the operator qualifying an engine candidate on one rented GPU (`tools/check gpu`). Verification will
compare the stage's outputs with the pinned goldens at every served width, check that verify rows equal decode rows bit
for bit and that a row's logits do not change with the drafts after it, and profile a decode round: `nsys profile -t
cuda,nvtx,osrt` over one round to show the asyncio loop never waits on the GPU and that decode and prefill run on their
own streams, and the torch profiler's trace for the kernel time per layer against the round budget. CUDA-event timings
alone are not enough evidence; the profiler's timeline is. This section gets its recipes when phase 4 lands them.
