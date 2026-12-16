"""The Qwen3.5 plugin serves Qwen3.8-27B's hybrid of Gated DeltaNet and attention layers, at a tiny configuration
for the CPU ring, and then with its checkpoint.

One layer code serves every configuration, ported from transformers' Qwen3.5 layers and checked against them bit for
bit in the ring lane: `config` (the configurations), `weights` (seeded weights by the checkpoint's tensor names),
`norm` (the two RMS norms), `state` (a session's recurrent slots, convolution window and key-value cache),
`linear_attention` (the Gated DeltaNet), `attention` (the gated attention and its rotary embedding), `layer` (one
decoder layer), `model` (a stage's layer range), `mtp` (the MTP drafter) and `plugin` (the port). The MTP layer reads
the tail's own output, so no frame carries taps.
"""
