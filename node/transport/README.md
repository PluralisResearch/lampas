# The transport

The Rust crates of the data plane, one Cargo workspace rooted at this folder's `Cargo.toml`, beside its lock and its
gates' files:

- `crates/contracts` (`pluralis-contracts`): the contracts in Rust (the epoch manifest with its execution profile,
  the plan, the round record), their canonical JSON and the refusal codes the Python package shares.
- `crates/frame` (`pluralis-frame`): the frame v1 codec, the 14-byte prefix and the header.
- `crates/transport` (`pluralis-transport`): the transport port and its adapters. A link carries frames one way in two
  priorities of one traffic class, decode and prefill, each on its own ordered byte stream; the hello, the credits,
  the egress owner and the buffer lifetime are written once in `link.rs`, `egress.rs` and `ingress.rs`, and an
  adapter only opens the two streams: `memory.rs` (in-process pipes, for tests), `tcp.rs` (two connections, the
  benchmark's transport) and `quic.rs` (Iroh 1.4.0 over noq 1.4.0, one connection with two prioritised streams, the
  production transport). Every setting is in `config.rs` beside the source that fixes it, the QUIC endpoint's in
  `QUIC_PRODUCTION`. A link side allocates its buffers when the link is established, one per frame of each
  priority's window at that priority's frame bound, each on a 64 KiB boundary, and keeps them in place until it is
  dropped (`buffers.rs`), so an engine can page-lock the regions `buffer_regions` reports once and copy frames between
  the GPU and the buffers directly. A buffer no frame has used usually costs address space alone, since its zero
  pages are committed when first written or locked.
- `crates/bridge` (`pluralis-bridge`): the PyO3 bridge, built by maturin as `pluralis.transport._bridge`. A received
  frame and a send buffer export their bytes through the buffer protocol without a copy; a held view keeps a received
  frame's buffer and its credit, and a send buffer is refused while a view of it is held. A send buffer is lent
  zeroed, or with `zeroed=False` as an earlier frame left it, for a caller that writes every byte. Each link side
  reports its buffer regions (`buffer_regions()`) and each buffer its address (`buffer_address`). `src/pluralis/transport/` is the
  Python package around it, a uv workspace member, so `uv sync --frozen` builds the extension.

`vendor/noq-proto` is noq-proto's crates.io package, version 1.4.0, the QUIC state machine under Iroh, which the
workspace builds in place of the registry's copy (`[patch.crates-io]` in this folder's `Cargo.toml`), so the transport
can carry a fix upstream has merged but not released as upstream's own file, and one change of ours: a BBRv3 setting,
off by default, for the fix upstream has open as noq #852, which only the `AppLimited` and `Burst` pacing modes turn
on. Its `PROVENANCE.md` records the change line for line, every file's digest, which VENDOR-1 checks, and when to
remove the folder.

The buffer-lifetime suite runs in the network lane (`tools/check network`). `crates/transport/tests/network/` runs
every case on every adapter under nextest's `network` profile. Its settings, QUIC and TCP cases sit in their own
modules, and `tests/test_buffer_lifetime.py` runs the held-view cases through the bridge, a peer in its own process
included. The other nextest profiles leave the network binary out, so `tools/check rust` stays offline. The buffer
pool's core also runs under loom (`RUSTFLAGS="--cfg transport_loom"`, the rust lane's `loom` step).

The other test files: `crates/transport/tests/credit.rs` (the credit machine's invariants under proptest),
`tests/goldens.rs` with `tests/goldens/` (the committed bytes of the hello and the credit grant), and
`tests/settings.rs` (each setting refused outside its range); on the Python side `tests/test_settings.py`,
`test_threads.py` (cancel and export from several threads), `test_listener.py` (a listener out of file
descriptors) and `test_buffer_regions.py` (every buffer a link lends starts one of its reported regions, and a send
buffer is lent zeroed). `crates/transport/benches/frame_overhead.rs` times the transport's cost per frame on the
memory and TCP adapters. Run it from the repository's root with `cargo bench --manifest-path
node/transport/Cargo.toml -p pluralis-transport --bench frame_overhead`.
