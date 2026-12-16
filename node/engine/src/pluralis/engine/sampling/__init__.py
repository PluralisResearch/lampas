"""The exact sampler's pure functions and the versioned draw address.

Decoding samples at the request's temperature. The verifier applies the request's temperature and top-p to the target
distribution p, keeps a draft with probability min(1, p/q), samples the normalised residual on a rejection and samples
the bonus token from p when every draft passes, so the output has the target model's distribution. Every random draw
has an address (version, seed, namespace, position, branch, role, index), counter-based, so a retry, a rollback or a
resume reuses the address instead of drawing again (`address`). A round's committed tokens stop after a stop token or
at the token limit (`stop`), one rule for the tail and the coordinator. At temperature 0, greedy decoding, the target's
row is the point mass at its argmax, so every committed token is that argmax (`rows`).
"""
