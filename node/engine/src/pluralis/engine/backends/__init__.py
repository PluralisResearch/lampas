"""The adapters a stage computes and runs on: the CPU and CUDA backends of `ExecutionBackendPort`, the system clock of
`ClockPort` and the file adapter of `ManifestSource`.

Only the composition root and the process entry point import them; the roles receive them as ports. The CUDA backend
runs on its stage's one GPU, a frame's work on its decode or prefill stream, and when asked for graphs it captures
each graph step once and replays it after, up to its bound on live graphs (`cuda_graphs`); the CPU backend runs every
forward eagerly.
"""
