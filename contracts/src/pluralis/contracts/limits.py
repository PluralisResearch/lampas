"""The named bounds every decoder enforces before it trusts a length, a count or a value.

Each bound is a fleet constant of the contract. A decoder needs a finite limit before it allocates or parses, and
the Rust crate `pluralis-contracts` holds the same numbers, except `MAX_DOCUMENT_DEPTH`, which serde_json's own
recursion limit covers. A bound here is an upper limit on what any ring may send, never a tuning value. The model
plugin and the execution profile narrow it for one ring.
"""

from typing import Final

# why: RFC 8785 serialises numbers as IEEE 754 doubles, which represent every integer exactly only up to 2^53 - 1
SAFE_INTEGER_MAX: Final = 2**53 - 1
# units: the low 32 bits of a microsecond clock; a difference on one clock is valid below 71.6 minutes
CLOCK32_MAX: Final = 2**32 - 1

# why: the largest ring the planner considers is 26 stages (GLM-5.3 on 32 GB cards); 64 leaves headroom without letting
# a peer make a stage parse an unbounded stamp list
MAX_STAGES: Final = 64
# why: g sessions share a frame; g = 1 is the default and 64 bounds the rows any frame or round record may name
MAX_ROWS: Final = 64
# why: the largest prefill chunk the profile admits; a decode row is K + 1 positions, far below it
MAX_POSITIONS_PER_ROW: Final = 1024
# why: token ids index a vocabulary; every catalogue tokenizer fits a signed 32-bit index
MAX_TOKEN_ID: Final = 2**31 - 1
MAX_TENSORS: Final = 16
MAX_TENSOR_RANK: Final = 8
MAX_DIMENSION: Final = 2**31 - 1
# units: bytes. why: a one-row decode header is about 500 B; 64 rows of 1,024 token ids each stay below 1 MiB
MAX_HEADER_BYTES: Final = 2**20
# units: bytes. why: V4 Pro carries 57,344 B per position at bf16, so a 1,024-position chunk is 58.7 MB; 256 MiB keeps
# a 4.5x margin and stays far below a stage's memory
MAX_PAYLOAD_BYTES: Final = 2**28
# units: bytes. why: a 64-stage manifest is about 20 KB; the bound caps a hostile document before it is parsed
MAX_DOCUMENT_BYTES: Final = 2**20
# units: array and object levels. why: a manifest nests 5 deep (itself, its stages, a stage, its address, the direct
# addresses) and a probe report 3 (itself, its class, the class's refusal), and msgspec recurses once per level with no
# limit of its own when it skips a value; 16 leaves room. Only Python needs this bound. serde_json stops at 128 levels,
# and a document past 5 levels fails the schema in both languages anyway.
MAX_DOCUMENT_DEPTH: Final = 16
# why: DeepSeek V4 Pro has 61 layers and GLM-5.3 78; 1,024 bounds any layer index a manifest may name
MAX_LAYERS: Final = 1024
# why: DSpark drafts 5, DFlash up to 15 and the prompt-lookup proposer up to 31 tokens a round
MAX_DRAFT_LENGTH: Final = 32
MAX_DIRECT_ADDRESSES: Final = 8
# why: traceroute's default maximum TTL is 30, so the first hops a probe passes stop there
MAX_FIRST_HOPS: Final = 30
# why: the probe asks two responders at once, and two again when its retry replaces a silent one
MAX_OBSERVATIONS: Final = 4
# units: bytes. why: the largest valid report (30 IPv6 hops, four IPv6 observations, every other address IPv6 and an
# interface name of 15 escaped characters) is 2,412 B; the bound caps a hostile report before it is parsed
MAX_PROBE_REPORT_BYTES: Final = 2**12
