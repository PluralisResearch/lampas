# Rolling back a rejected draft

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/rollback-dark.svg">
  <img alt="Two rounds of one request at K = 5. Round r computes the committed token x_n and drafts d1 to d5. The verifier keeps d1 and d2, rejects d3 and samples t in its place. Round r + 1 starts at n + 3 and writes t and its new drafts over the slots of d3 to d5." src="figures/rollback-light.svg">
</picture>

***The next round writes over a rejected draft.*** *The verifier keeps d1 and d2, rejects d3 and samples t in its place.
Round r + 1 starts at n + 3 and reuses the same slots. Gold marks committed tokens.*

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/floor-dark.svg">
  <img alt="Where the next round may start at K = 5 after a round wrote positions n to n + 5. The floor sits K + 1 positions before the end, and a round may start anywhere from the floor to the end. A start before the floor is refused as rewind_too_deep and one past the end as position_gap." src="figures/floor-light.svg">
</picture>

***A round can start anywhere from the floor to the end.*** *Each stage keeps K + 1 spare slots past the attention
window and rejects any other start before changing its state.*

Each frame names the first position it computes, and each stage writes its state again from there, so the next round
overwrites a rejected draft instead of undoing it. The sampler keeps no state either. Each random draw is a pure
function of its address, whose fields include the request's seed, the token's position, the branch (the newest
committed position) and the draw's role. A rejection costs no message, no copy and no restore.

The rewind is `start_position` in [`plan.py`](../contracts/src/pluralis/contracts/plan.py), the floor and the refusals
are in [`state/pool.py`](../node/engine/src/pluralis/engine/state/pool.py), and the draw address is
[`sampling/address.py`](../node/engine/src/pluralis/engine/sampling/address.py).
