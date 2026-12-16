---
name: toolchain-python
description: Load before writing, building, testing or reviewing Python, adding a Python dependency, or changing a Python gate.
---

# toolchain-python

The environment has every gate wired before any feature code lands, so an agent gets the most feedback from the first
line it writes. Scope: bootstrap, the gate files, the lint and type policy, the dependency law, the lanes, pre-commit
and the CI shape with its workflow hardening. Rust has its own skill (toolchain-rust).

## Python 3.12: use the current language, deliberately

The floor is 3.12 and code uses what 3.12 gives. Use: the `type` statement and PEP 695 generics (`def first[T](xs:
Sequence[T]) -> T`, `class Ring[S: Stage]`) instead of `TypeVar` boilerplate; `typing.override` on every overriding
method, so a renamed base method fails the type gate; `typing.Unpack` with a `TypedDict` for typed keyword arguments;
`Self` for fluent returns; `dataclass(slots=True, frozen=True, kw_only=True)` for value objects and `msgspec.Struct`
for wire DTOs; `enum.StrEnum` for reasons; structural pattern matching for message dispatch; `asyncio.TaskGroup`,
`asyncio.timeout()` and `except*` for structured concurrency; `itertools.batched` for chunk loops; `tomllib` for
configuration; `pathlib.Path.walk`; nested quotes in f-strings (PEP 701). Do not use: `typing_extensions` in the
contract packages, the `Optional[X]` and `Union` spellings (write `X | None`), `datetime.utcnow()` (naive; use
`datetime.now(UTC)`), `asyncio.get_event_loop()` (refused by ruff TID251 and `tools/lint/sentinels.py`), `os.path`
string juggling where `pathlib` fits, `setup.py`, `requirements.txt` as a source of truth (the lock is).

## The layout

A uv workspace with a virtual root: the members are `contracts` (`pluralis-contracts`), `node/engine`
(`pluralis-engine`), `node/telemetry` (`pluralis-telemetry`), `node/transport` (`pluralis-transport`) and
`tools/testing` (`pluralis-testing`), each a PEP 420 namespace package `pluralis.<name>` in a src layout built by
`uv_build`, except `pluralis-transport`, which maturin 1.15.0 builds around the PyO3 extension
`pluralis.transport._bridge`, so `uv sync` needs the Rust toolchain; there is no `pluralis/__init__.py`. The root
`dev` dependency group holds the members and every gate tool at an exact pin. `tools/new package <name>` creates a
member already registered in the workspace, `.importlinter`, `ruff.toml`, `.coveragerc`, the try budget and, with
`--strict`, pyright's strict zone.

## Laws

- **Config reality.** Every tool configured in the repository runs in pre-commit or CI, or its configuration is
  deleted.
- **Exact pins from one lock.** Every gate tool is `==` pinned in the `dev` group (ruff 0.17.1, pyright 1.1.414,
  import-linter 2.15, pytest 9.1.1, pytest-xdist 3.8.0, pytest-randomly 5.0.0, pytest-timeout 2.4.0, pytest-cov 7.1.0,
  hypothesis 6.170.5, coverage 7.16.2, diff-cover 10.6.0, deptry 0.25.1, pip-audit 2.10.1, pre-commit 4.7.0,
  pre-commit-hooks 6.0.0, jsonschema 4.26.0, ast-grep-cli 0.51.0); `uv sync --frozen` everywhere, `uv run --no-sync`
  after it; `[tool.uv] required-version` pins uv itself. A bump is its own pull request citing the release notes.
- **One dedicated file per gate:** `ruff.toml`, `pyrightconfig.json`, `.importlinter`, `pytest.ini`, `.coveragerc`,
  `.pre-commit-config.yaml`. Nothing rides inside `pyproject.toml` except deptry's table.
- **Never red by construction.** A blocking gate is at zero; anything else is a report-only burn-down.
- **Zones, never awkward files.** Code is never excluded wholesale; only artifact folders are. A per-file ignore
  carries a written reason in `ruff.toml`.
- **No new tool without its decision.** `--no-verify` is never used.

## Bootstrap

```bash
uv sync --frozen
uv run --no-sync pre-commit install --hook-type pre-commit --hook-type commit-msg
uv run --no-sync pre-commit run --all-files
tools/check unit
```

## ruff: the sole formatter and linter

Explicit `select` with `preview = true` and `explicit-preview-rules = true`, so the rule set never grows with a release.
`line-length = 119`; docstrings and comments wrap at the same width (W505); 4-space indents; implicit continuation
inside parentheses, never a backslash. Families: E, W, F, I, B, C4, UP, ASYNC, T20, TID, PT, PL, SIM, PERF, FURB, RUF,
S, DTZ, ERA, A, G, LOG, C90, ICN, BLE, TRY, ISC004, PGH, and PLR1702 by code. Limits: complexity 12, 7 arguments, 50
statements, 12 branches, 6 returns, nesting 4; a function past one carries `# noqa: <code>  # why: <reason>` at its
definition. Banned imports (TID251): `logging`, `structlog` and `loguru` everywhere but the telemetry sink module, and
`asyncio.get_event_loop` everywhere. Tests relax S101, PLR2004, T201, TID251, G, LOG and BLE001, plus S603 and S607
because they drive real processes; the operational scripts under `tools/` relax T201, S603 and S607.

## pyright: the type gate

`typeCheckingMode: standard` everywhere, `strict` on the zone: `contracts/src`, `tools/testing/src`, and the
coordinator's `admission.py` and `scheduler.py` from their first line. `reportUnusedCoroutine`,
`reportUnnecessaryTypeIgnoreComment` and `reportImplicitOverride` are errors. The strict zone is the blocking gate
(`tools/check lint --only typecheck` passes pyright the zone's paths read from `pyrightconfig.json`, so the hook, CI and
the configuration never drift apart); the full run is report-only. No mypy.

## import-linter: the dependency law

`.importlinter` holds seven contracts, each proven able to fail by `tests/lint/test_import_contracts.py`, which plants
one violating import per contract in a copy of the sources: the object model's layers (the process entry point above the
composition root above the roles above the adapters, the model plugins and the execution backends, above the ports above
the base); no role importing an adapter; the coordinator reaching the ring only through `ExecutorPort`; the engine role
never depending on the coordinator; the engine and the future daemon (`pluralis.nodelet`, an optional layer) never
importing each other, both above telemetry and the contracts; production code never importing the test kit; and the
composition root imported only by the process entry point and the test kit's ring launcher. deptry checks third-party
declarations per member (run from inside the member, so its default `tests` exclude applies); because every package of
ours shares the top-level name `pluralis`, `tools/lint/package_deps.py` checks the declarations between our own
packages.

## pytest: the lanes

`strict = true`, `--timeout=120` as a hang guard, `-n auto` and pytest-randomly on, `--durations=15`,
`--import-mode=importlib`, `filterwarnings = error`, and the plugin `pluralis.testing.plugin`, which defines the
`--run-<lane>` flags from `tools/lanes.toml`, takes each test's lane from its location, and refuses at collection a
test without a registered clause for its lane (testing). A bare `pytest` is fast, CPU-only and offline. No rerun plugin,
ever. Coverage runs in CI: `tools/check unit --coverage` starts the data, `tools/check contracts --coverage` and
`tools/check network --coverage` add to it, then `diff-cover --fail-under=80` reads the one report on the changed lines
of a pull request; the global figure is report-only.

## pre-commit: the fast checks, and the lanes by hand

Every hook is local and runs the tool from the lock. Commit: ruff format and check, gitleaks over the staged changes,
the hygiene hooks of pre-commit-hooks (YAML, TOML and JSON syntax, merge conflicts, private keys, large files, end of
file, trailing whitespace, case conflicts), the hard checks under `tools/lint/` and `cargo fmt --check`. Commit-msg:
`tools/lint/commit_message.py`. No hook runs a lane at commit or push: CI runs every lane on each push, and the merge
queue is the gate. The manual stage keeps two hooks for a run by hand, `lanes` (`tools/check unit` and `tools/check
contracts`) and `push-lanes` (the strict pyright zone, lint-imports, clippy with `-D warnings`, nextest and cargo
deny), each through `uv run --no-sync pre-commit run --hook-stage manual <id>`; while you work, run the tests you change
through `~/.local/bin/safe-test`. Plain `pre-commit install` installs only the commit stage, so the bootstrap names
commit-msg too.

## CI: gates grouped by toolchain

Workflows under `.github/workflows/`, each gate run through `tools/check <lane> --only <step>`, and the gates that
share a toolchain in one job, so a pull request pays each job's setup fewer times: static (ruff, the import contracts,
deptry and pyright), test (the unit, contracts, network and fuzz lanes in one job, with coverage, the ring lane in four
parts, diff-cover on pull requests), the hard checks with their proofs and the secret scan (gitleaks over the full
history), audit (pip-audit over the exported lock), the Rust gates in four jobs, and the pull-request title. `ci.yml`
runs every job on a merge group; on a pull request it runs the Python jobs and the checks always, and rust, audit and
gpu-setup only when the change touches a path they read (`tools/runner/gate.py`); a gate job passes only when every job
that ran passed, recording why each other job didn't run; a draft runs nothing, and a push to main runs only the
checks. `nightly.yml`, which a maintainer dispatches after a major change, runs every job in full on main but
python.yml's and gpu-setup.yml's. Each job bootstraps with setup-uv and `uv sync --frozen`, with
`Swatinem/rust-cache` keeping the transport bridge's build, and a job that never imports the bridge syncs without it;
`ci.yml`'s concurrency group cancels superseded runs. The Windows leg arrives with the daemon.

Workflow hardening, reviewed under security-review: `permissions: {}` at the top of every workflow and `contents: read`
per job; every `uses:` pinned to a full 40-character commit SHA with the version in a trailing comment; no
`${{ github.event.* }}`, `github.head_ref`, commit message or branch name inside `run:` (pass the value through `env:`
and quote the variable); no `pull_request_target` or `workflow_run` job that checks out and runs fork code;
`persist-credentials: false` on every checkout; no secret in any job.

## References

The workflow hardening lines follow github/awesome-copilot `github-actions-hardening` (MIT), rewritten here. The
adaptation record is `../ADAPTATIONS.md`.
