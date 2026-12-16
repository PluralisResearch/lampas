"""The stage engine runs one process per GPU. Each process runs a consecutive range of a model's layers.

Every stage runs the Engine role and the ring's tail also runs the coordinator role. The object model's layers, top to
bottom: the process entry point (`__main__`); the composition root (`composition_root`); the roles (`coordinator`,
`engine`, `stage`, `state`, `frames`); the model and its adapters (`plugins`, `backends`); the ports (`ports`,
`executor`); the base (`sampling`, `kernels`, `config`, `pluralis.telemetry`, `pluralis.transport`,
`pluralis.contracts`). A layer imports only the layers below it, and no role imports a plugin or a backend.
`.importlinter` enforces both.
"""
