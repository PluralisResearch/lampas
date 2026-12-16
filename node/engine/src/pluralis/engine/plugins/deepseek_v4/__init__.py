"""The DeepSeek V4 plugin covers the tiny configurations for the CPU ring and V4 Flash 0731 with its checkpoint.

One layer code serves every configuration, ported from DeepSeek's reference and checked against it bit for bit in the
ring lane: `config` (the configurations and their constraints), `weights` (seeded weights by DeepSeek's tensor names),
`checkpoints` (the pinned checkpoints), `checkpoint_weights` (a stage's weights from its checkpoint), `state` (a
session's rollback-free rings), `norm`, `hyper` (the hyper-connections), `attention`, `compressor` (the compressors and
the indexer), `moe`, `block`, `variants` (each layer's decode keys), `slots` (the state slots and each layer's two
decode steps), `model` (a stage's layer range) and `plugin` (the port). DSpark reads only the tail's own
layers, so no frame carries taps.
"""
