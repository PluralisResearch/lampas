"""The coordinator role, on the ring's tail only.

It reaches the ring only through `ExecutorPort`; `.importlinter` forbids it the engine role's modules. One concept per
module: `session.py` (each request's committed tokens, prompt progress, policy and draw seed, from admission to its
release, and the plans in flight), `scheduler.py` (the next plan: one active session, its prompt chunks in flight
together up to the ring's stage count plus one, then one decode row at a time, and the release of an ended session once
none of its plans flies), `delivery.py` (offsets; a delivered token is never withdrawn), `records.py` (one round record
per result that carries rows), `endpoint.py` (client requests; a sampling option the engine does not support, such as
top-k, penalties or a grammar constraint, is refused by name before anything is issued, and temperature 0 is served as
greedy decoding) and `role.py`
(results checked by ring epoch, fencing token and plan id, then applied, delivered and recorded). Left out: admission
control, which several sessions at once would need and which would reserve on every stage first. The coordinator's
modules are in pyright's strict zone.
"""
