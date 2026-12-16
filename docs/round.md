# One round of the ring

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/round-dark.svg">
  <img alt="One decoding round on a ring of six stages, a schematic. Activations for the current token and K drafted tokens go from stage to stage, the head first. The tail's verifier keeps or rejects each draft, its drafter proposes the next K, and only token IDs go back to the head." src="figures/round-light.svg">
</picture>

***Each round sends one frame around the ring.*** *Every forward hop carries one row of activations for the current
token and one for each of the K drafts. Only the next round's token IDs go back to the head.*

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/frame-dark.svg">
  <img alt="A frame reaching DeepSeek V4 Pro's tail, not to scale. A 14 B prefix and a header of about 1.2 KB, with the plan and 10 stage stamps, come before 344 KB of activations, one row for the current token and five for the drafts. Each stamp records arrival, start and departure on one stage's clock." src="figures/frame-light.svg">
</picture>

***Each stage stamps the frame on its own clock.*** *V4 Pro's frame reaches the tail with 10 stamps. They give each
stage's queue wait and its combined compute and send time, without synchronising clocks. The frame is about 345 KB on V4
Pro, 197 KB on V4 Flash and 198 KB on MiMo, which drafts seven tokens instead of five.*

The tail holds the coordinator, the verifier and the drafter, so each round is decided beside the logits and a
request's sampling settings never cross the ring. `lampas` runs every hop as TCP inside TLS 1.3, each end pinned to
the other's key. With one plan in flight, tokens per second per sequence is E[C], the expected number of tokens a round
commits, over the round time.

The plan and the stamps are [`plan.py`](../contracts/src/pluralis/contracts/plan.py) and
[`stamps.py`](../contracts/src/pluralis/contracts/stamps.py), and the coordinator is
[`coordinator/`](../node/engine/src/pluralis/engine/coordinator/).
