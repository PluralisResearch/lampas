//! The named bounds every decoder enforces, the same numbers as `pluralis.contracts.limits` in Python.
//!
//! Each is a fleet constant of the contract, a finite limit that a decoder needs before it
//! allocates or parses. The model plugin and the execution profile narrow it for one ring.

/// RFC 8785 writes numbers as IEEE 754 doubles, which hold every integer exactly only up to 2^53 - 1.
pub const SAFE_INTEGER_MAX: u64 = (1 << 53) - 1;
/// The low 32 bits of a microsecond clock; a difference on one clock is valid below 71.6 minutes.
pub const CLOCK32_MAX: u64 = 0xFFFF_FFFF;
/// The largest ring a manifest or a frame's stamps may name.
pub const MAX_STAGES: u64 = 64;
/// The most rows a frame or a round record may carry.
pub const MAX_ROWS: u64 = 64;
/// The largest prefill chunk; a decode row is K + 1 positions, far below it.
pub const MAX_POSITIONS_PER_ROW: u64 = 1024;
/// Token ids index a vocabulary that fits a signed 32-bit index.
pub const MAX_TOKEN_ID: u64 = (1 << 31) - 1;
/// The most tensors one frame's payload may hold.
pub const MAX_TENSORS: u64 = 16;
/// The highest tensor rank.
pub const MAX_TENSOR_RANK: u64 = 8;
/// The largest single dimension of a tensor.
pub const MAX_DIMENSION: u64 = (1 << 31) - 1;
/// A one-row decode header is about 500 B, and 64 rows of 1,024 token ids stay below 1 MiB.
pub const MAX_HEADER_BYTES: u64 = 1 << 20;
/// V4 Pro's 1,024-position bf16 chunk is 58.7 MB, so 256 MiB keeps a 4.5x margin.
pub const MAX_PAYLOAD_BYTES: u64 = 1 << 28;
/// A 64-stage manifest is about 20 KB.
pub const MAX_DOCUMENT_BYTES: u64 = 1 << 20;
/// The largest model in the catalogue has 78 layers (GLM-5.3); no layer index lies above this.
pub const MAX_LAYERS: u64 = 1024;
/// The longest draft any drafter proposes is the prompt-lookup proposer's, which reaches 31 tokens
/// a round.
pub const MAX_DRAFT_LENGTH: u64 = 32;
/// The most direct socket addresses an Iroh address may list.
pub const MAX_DIRECT_ADDRESSES: u64 = 8;
/// Traceroute's default maximum TTL, so the most first hops a probe report holds.
pub const MAX_FIRST_HOPS: u64 = 30;
/// Two responders at once, and two again when the probe's retry replaces a silent one.
pub const MAX_OBSERVATIONS: u64 = 4;
/// The largest valid probe report, every address IPv6 and every list full, is 2,412 B.
pub const MAX_PROBE_REPORT_BYTES: u64 = 1 << 12;
