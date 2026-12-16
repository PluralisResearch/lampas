# Placing a ring

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/steps-dark.svg">
  <img alt="The steps that place a ring of n stages. Rent 2n + 1 machines, 7 for V4 Flash, and check each one. Measure every pair's round trip, then the usable links' speeds. Choose the ring of n with the shortest lap. Trace every hop and time messages around the ring, choosing again from those readings. Release the machines left over." src="figures/steps-light.svg">
</picture>

***`lampas reproduce` rents more machines than the ring needs and keeps the ones that make the fastest ring.***

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/placement-dark.svg">
  <img alt="The search behind our DeepSeek V4 Flash ring. Five machines were measured, in France, the UK and three Czech networks. Every pair with the French machine, and one with the British one, is over 25 ms and dropped. The ring runs through the three Czech machines, with round trips of 11.7, 9.7 and 1.9 ms. Its hops cost 7.4, 5.1 and 1.0 ms, a lap of 13.5 ms." src="figures/placement-light.svg">
</picture>

***Three Czech machines formed our V4 Flash ring, with a 13.5 ms lap.*** *We rented six machines and measured the five
that passed the checks. A pair over 25 ms can't be a hop, and a ring through the UK would average 16 ms per hop, over
the 15 ms limit. That left the three Czech machines, in the order with the shortest lap.*

A ring serves one request at a time, so each round waits on every hop in turn, and placement minimises the lap, the
sum of the hops' costs. A forward hop costs half its round-trip time (RTT) plus the slowest delivery of the verify frame
measured on it. The closing hop carries only token IDs and costs half its RTT.

One mixed-integer program, solved exactly, finds the ring with the shortest lap that meets four rules:

- no hop over 25 ms of RTT, and a mean hop RTT of at most 15 ms
- one stage per cluster, so no two stages share a vast host, a public /24 network or a cloud zone
- no network with more than half the stages
- a modelled p95 time to first token (TTFT) at 1,024 tokens within the model's budget

A hop that loses packets or takes over 1 s to deliver a frame isn't used. The rules are in
[`placement/choice.py`](../cli/src/pluralis/cli/placement/choice.py) and the search is in
[`placement/walk.py`](../cli/src/pluralis/cli/placement/walk.py).
