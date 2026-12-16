---
name: toolchain-rust
description: Load before writing, building, testing or reviewing any Rust, before adding a crate, and before touching a Rust gate (rustfmt, clippy, nextest, deny, vet, machete, fuzz, CI).
---

# toolchain-rust

Rust code follows coding-practices, testing and observability; this skill is the Rust mechanics. Line width: rustfmt's
default `max_width` of 100, no override (Python is 119).

Scope: the transport and its frame codec in `node/transport/crates/` (`pluralis-frame`, `pluralis-transport`),
the PyO3 bridge crate `pluralis-bridge`, the pinned toolchain and edition, the use-and-not list,
the lint and error policy, the logging rule, retries, the lanes and the CI shape.

## Rust 1.99.1, edition 2024: use these, not those

- Ports are traits with `async fn` or `-> impl Future<Output = T> + Send`; `dyn` only at the FFI boundary with a boxed
  future.
- `+ use<'a, T>` to opt out of edition 2024's capture-everything rule on `impl Trait` returns.
- `let ... else`, let chains and if-let guards in parsers; `cfg_select!` instead of `cfg-if`; `assert_matches!`.
- `LazyLock`/`LazyCell` instead of `once_cell` or `lazy_static`; atomics or `LazyLock` instead of `static mut`.
- `#[expect(lint, reason = "...")]`, never `#[allow]`; `core::error::Error` in the contracts crate.
- `&raw const`/`&raw mut` and strict provenance (`addr`, `with_addr`, `without_provenance`) in byte views; never
  `ptr as usize`.
- `Option::is_none_or`, `Result::flatten`, `<[T]>::as_chunks` for fixed-width fields, `cast_signed`/`cast_unsigned`,
  `is_multiple_of`, `midpoint`; `checked_*` where overflow is an error, `strict_*` where it must panic.
- Async closures with `AsyncFn` bounds; `#[diagnostic::on_unimplemented]` on port traits.
- Edition 2024 facts to respect: `unsafe_op_in_unsafe_fn` is denied, `unsafe extern` and `#[unsafe(no_mangle)]`,
  `std::env::set_var` is unsafe, tail-expression and `if let` temporaries drop earlier.
- Not: `async-trait` (except one boxed `dyn` port at FFI), `addr_of!`, `as` on wire integers (`u32::from`, `try_from`),
  `std::sync::Mutex` across `.await`, `f32::algebraic_*` in the codec, any nightly feature gate.

## Laws

- **One pinned stable.** `rust-toolchain.toml` says `channel = "1.99.1"`; `rust-version = "1.98"` (N-1) in
  `[workspace.package]`; `edition = "2024"`, `resolver = "3"`. `Cargo.lock` is committed and every cargo command in the
  hooks and CI passes `--locked`. A bump is its own pull request citing the release post. Every gate tool is
  exact-pinned: cargo-nextest 0.9.148, cargo-deny 0.20.2, cargo-machete 0.9.2, cargo-vet 0.10.2 (CI installs them with
  `taiki-e/install-action`, `tool: name@version`).
- **One file per gate:** `rustfmt.toml`, `[workspace.lints]` in `Cargo.toml` plus `clippy.toml`,
  `.config/nextest.toml`, `deny.toml` and `supply-chain/`, all in the workspace's folder, `node/transport/`, and
  `tools/lint/catches.yml` with `tools/lint/catch-budget.toml`. Every cargo command the runner makes passes
  `--manifest-path node/transport/Cargo.toml` (cargo machete, which takes folders, gets ones under it), so it runs as
  printed from the repository's root.
  Members set `[lints] workspace = true`.
- **Never red by construction.** Blocking gates are at zero; `bans.multiple-versions` is a report-only burn-down.
- **A new crate** passes `cargo deny check` (licence allow-list, advisories, bans, sources) and `cargo vet` (an audit,
  an import, or an exemption with its reason) before it enters the lock. PyO3 lives in the bridge crate only; `anyhow`
  in binaries only (its `deny.toml` entry lists the wrappers allowed to use it).
- **CI denies warnings** through `CARGO_BUILD_WARNINGS=deny` and clippy's `-D warnings`; locally warnings stay
  warnings. Never `--no-verify`.

## The gates, locally

```bash
tools/check rust                       # fmt, clippy, nextest, doctest, doc, deny, machete, vet; out/rust.json
tools/check rust --only clippy         # one step; the step names are the CI jobs
tools/check fix                        # cargo fmt and cargo clippy --fix, then every finding left
```

## Lint policy

`clippy::all` and `pedantic` on wholesale (`priority = -1`); `restriction` lints by name only; `nursery` is
`future_not_send` only; the `cargo` group is off (cargo-deny owns duplicates and wildcards). Denied: `unwrap_used`,
`expect_used`, `panic`, `todo`, `unimplemented`, `unwrap_in_result`, `panic_in_result_fn`, `let_underscore_must_use`,
`let_underscore_future`, `map_err_ignore`, `wildcard_enum_match_arm`, `indexing_slicing`, `arithmetic_side_effects`,
`float_cmp`, `as_conversions` and the `cast_*` lints, `undocumented_unsafe_blocks`, `multiple_unsafe_ops_per_block`,
`missing_safety_doc`, `await_holding_lock`, `await_holding_refcell_ref`, `dbg_macro`, `print_stdout`, `print_stderr`,
`allow_attributes`, `allow_attributes_without_reason`, `disallowed_methods`, `disallowed_macros`; rustc `unsafe_code`,
`unsafe_op_in_unsafe_fn`, `unused_must_use`, and `missing_docs` as a warning; rustdoc `broken_intra_doc_links`. So the
one accepted suppression is `#[expect(..., reason = "...")]`, and an `#[expect]` fails `-D warnings` once its lint stops
firing. Tests get unwrap, expect, panic and indexing back (`clippy.toml`). `too-many-lines-threshold = 100`; a function
past it carries `#[expect(clippy::too_many_lines, reason = "...")]` for a formula that stays in one reading frame.
`clippy.toml` disallows `log::*` and the raw `tracing` macros (Rust calls no logger), `std::thread::sleep`,
`std::time::Instant::now` and `SystemTime::now` (use the Clock port), `tokio::spawn` (use a `JoinSet`; a composition
root `#[expect]`s it) and `Handle::block_on` (the PyO3 boundary only). `unsafe` is denied workspace-wide; one module
holds it, the bridge's `ffi` (the buffer protocol hands Python a pointer into a Rust buffer), under
`#![expect(unsafe_code, reason = "...")]`, one operation per block and a `// SAFETY:` comment on each. The frame codec
and the buffer pool need none, so they carry no expectation; a module that comes to need `unsafe` joins this list
with its reason.

## Errors: defensive code only where necessary

- Library crates define one `thiserror` enum per crate, a variant per condition in the contracts' error taxonomy,
  `#[source]` for the cause. `anyhow` only at a binary's edge. `?` everywhere else. No `unwrap`, `expect`, `panic!` or
  `todo!` outside tests.
- No discarded `Result` (`let _ =`, `.ok();`, `unwrap_or_default()` on a `Result`), no `map_err(|_| ...)`, no `_ =>` or
  `Err(_) =>` arm that swallows a variant. A catch needs a reason from observability. Propagation is not handling: `?`
  and a `.map_err` that only adds a variant need no catch reason; the rule applies where a `Result` is consumed.
- The place that stops propagation logs the error once with its context chain; lower layers add context, never a
  second log line.
- Enforcement: the clippy set above, plus `tools/lint/catches.py` running the ast-grep rules of
  `tools/lint/catches.yml` over `Err(_) =>`, `.ok();` and `unwrap_or_default()`; a match is allowed only under a
  `boundary/` or `bin/` folder, in a `boundary.rs` file, or on the line after a `// boundary: <name>` comment, and each
  crate's count stays within `tools/lint/catch-budget.toml`.

## Logging: never call a logger

No Rust code emits events yet, and no crate names `tracing` or `tracing-subscriber`. Rust telemetry is planned, and
none of what follows exists yet. It will be one crate, the only one that names `tracing`, whose `event!` macro takes a
name from a generated `EventName` enum, so a name outside the catalog doesn't compile. It will render the same envelope
as the Python sink (observability), with spans only at the round and the frame, the frame span hash-sampled, and
nothing on the codec or per-position path. Events will go to a bounded ring (oldest dropped, drops counted) drained by
one forwarder thread that hands batches to the host's sink. A release build will read no `RUST_LOG`.

## Retries: one library, one layer, never on frames

backon in `boundary` modules only. Policy per boundary: retry only the boundary's enumerated retryable variants and
only idempotent operations, a mutation only with the same operation id and a fresh nonce; exponential backoff with
jitter, at most three attempts, a total deadline inside `tokio::time::timeout_at`; a retry budget and a breaker per
remote; `Retry-After` honoured. Frames on the QUIC path are never retried at the application layer.

## Tests and lanes

- `cargo-nextest` with `retries = 0`, `slow-timeout = { period = "30s", terminate-after = 2 }`, `leak-timeout =
  "100ms"`, a `serial` test group for tests whose names end in `_serial`; the `ci` profile writes JUnit. The assertion
  id leads the test name (`codec_1__every_bf16_pattern_round_trips`), so each test module carries
  `#[expect(non_snake_case, reason = "...")]` for the double underscore. Phase 1's golden replay is the first Rust
  test, so nextest runs with its default `--no-tests=fail`. The lane runner joins nextest's JUnit against the
  registry: a test whose name carries no id registered for the lane fails the lane, and so does an id registered for
  the lane with no passing test.
- `proptest` for generated inputs with `proptest-regressions/` committed; `insta` for codec goldens with `INSTA_UPDATE=no`
  in CI; `loom` for the buffer pool and the frame ring. Time is a Clock port; async tests use `#[tokio::test(start_paused
  = true)]`; cancellation tests drop the future after `k` pending polls for every `k` and assert credits and ownership
  return. These enter with phase 2.
- The network lane runs the adapters over localhost (nextest's `network` profile) and the bridge's Python suite; the
  fuzz lane replays the frame corpus (`tests/fuzz/corpus/frame/`) through the property of the `cargo fuzz` target
  under `node/transport/fuzz/` on the pinned stable compiler (nextest's `fuzz` profile), so no lane needs nightly;
  the nightly workflow runs the target under AddressSanitizer for ten minutes and miri over the pure tests.

## CI shape

Each gate through the runner, the gates grouped by what they build into four jobs: `tools/check rust --only fmt --only
deny --only machete --only vet`, which build nothing; `--only clippy --only nextest --only doc`, nextest with the
doctests; `--only loom`, under its own cfg and target folder; and the MSRV job (`cargo +1.98.0 check --manifest-path
node/transport/Cargo.toml --workspace --locked`). They run on hosted Linux runners with `Swatinem/rust-cache` at the
workspace's folder, keyed on the toolchain and the lock, the
workspace's own crates cached too, and every action pinned to a SHA; the network lane runs in python.yml's unit job. A
pull request runs them when its change touches a Rust input (`tools/runner/gate.py`), a merge group always, and the
nightly runs them in full. cargo-semver-checks needs a released version to compare against, so it arrives with the
first published crate. Workflow hardening follows toolchain-python's CI section and check S8 of security-review.

## Forbidden

`#[allow]`; `unwrap`, `expect`, `panic!`, indexing or `as` casts on wire data outside tests; `unsafe` outside the
modules named above; `log`, `println!`, `env_logger`, `RUST_LOG` in release; `tokio::spawn` outside a composition root;
`std::thread::sleep` or blocking `std::fs` in async code; `Instant::now()` outside the clock adapter; a retry outside a
`boundary` module or on a frame; `anyhow` in a library; `openssl`, `async-std`; a nightly toolchain outside the miri,
sanitizer and fuzz jobs; a test retry; a `.snap` accepted without review; `cargo update` outside a bump pull request;
`--no-verify`.

## References

The workflow hardening lines follow github/awesome-copilot `github-actions-hardening` (MIT), rewritten here. The
adaptation record is `../ADAPTATIONS.md`.
