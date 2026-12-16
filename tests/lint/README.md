# The lint lane's proofs

`tools/check lint` runs every static gate (ruff, the hard checks under `tools/lint/`, lint-imports, deptry, pyright),
then these tests, which prove that each gate fails. Each test plants a violation in a scratch repository or a copy
of the tree, runs the real gate on it, and checks that the gate refuses it while the unmodified control passes. They
cover the import contracts, the test kit's registry hook and lane flags, the lane runner, `tools/check fix`, every hard
check, the commit message check, the git guardrail, the gate-fixer's guard and the generators.

`pytest --run-lint` collects this folder and nothing else. Each test names its clause in `contracts/assertions.toml`
for the lint lane.
