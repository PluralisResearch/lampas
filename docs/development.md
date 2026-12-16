# Development

## Layout

- `cli/`: the `lampas` command (`pluralis.cli`), which rents machines, places a ring on them, runs a workload and shuts
  the ring down.
- `contracts/`: the message formats (`pluralis.contracts`), their golden bytes and schemas, and `assertions.toml`, the
  clauses the tests check.
- `node/engine/`: the stage engine (`pluralis.engine`), with its GPU tests under `tests/gpu/`.
- `node/telemetry/`: the event sink (`pluralis.telemetry`).
- `node/transport/`: the Rust transport and `pluralis.transport`, the Python package maturin builds around it.
- `tests/`: the lanes that span packages (`ring`, `fuzz`, `lint`) and the review bar's tests (`review`).
- `tools/`: the lane runner (`tools/check`), the hard checks (`tools/lint/`) and the test kit (`tools/testing/`).

## Setup

You need uv 0.12.3, rustup (it installs Rust 1.99.1 from `rust-toolchain.toml`), gitleaks 8.30.1, actionlint 1.7.12,
curl and jq 1.7 or later. Then run:

```bash
cargo install --locked cargo-nextest@0.9.148 cargo-deny@0.20.2 cargo-machete@0.9.2 cargo-vet@0.10.2
uv sync --frozen
uv run --no-sync pre-commit install --hook-type pre-commit --hook-type commit-msg
```

## Tests

The commit hook runs the fast checks, and CI runs the lanes a change needs.

```bash
tools/check unit                  # or contracts, lint, rust, ring, network, fuzz, clis, netns, gpu
tools/check fix                   # apply the safe fixes and list what's left
uv run --no-sync pytest <file>    # one file; add --run-<lane> for a file outside the unit lane
```

`tools/check gpu` needs a CUDA device, and `tools/gpu-setup` prepares a machine for it.
