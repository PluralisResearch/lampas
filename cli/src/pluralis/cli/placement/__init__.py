"""Ring placement: the stages of a ring placed on rented vast.ai boxes for the lowest lap over the public internet,
never on one machine or a private network, as the CLI's `place` group runs it step by step.

The precedent is the placement procedure of our earlier research harness, about 2,000 lines (the exact choice, the
host check, the matrix, the bursts, the ring's traffic on one edge, the lap and its judgement, and the gate before a
measured pass), with the lessons of the V4 Pro and V4 Flash rings. The modules:
`fleet` rents and releases the candidates, `probe` is the half that runs on each box, `network` drives it from the
operator's machine, `choice` picks the ring and its spare and judges laps and hops, `frame` sizes the frames from the
model, `records` keeps each step's record, and `command` is the operator command. Each module's docstring says what
it kept from the precedent, what it changed and what it left out.
"""
