"""The production frame path on one GPU, a backend with graphs against its eager twin, and its cost (GRAPH-6).

`pluralis.testing.profiling.production` runs the ring lane's three stages of the tiny V4 in V4 Flash's weight formats
through `Stage.execute`, frames decoded from and written into page-locked memory links, once without graphs and once
with them, session A through a prompt, decode frames and verify frames, then session B's first frame while A holds its
slot, so each stage makes, warms and, with graphs, captures a second slot inside that frame. The test holds the graphed
path to the eager one byte for byte over every stage's output of every frame, and records the measurement, each
stage's times by frame kind, the stream handoff, the row copies at V4 Flash's position and the shares of the round and
copy budgets, as the JUnit record's property `production-path`, beside the commit the lane prints.
"""

import dataclasses
import json
from typing import Final

import pytest

from pluralis.testing.profiling import production

# why: 34 frames (a prompt, 16 decode frames, 8 verify frames, session B's prompt and 8 decode frames) through three
# stages
OUTPUTS: Final = 34 * 3
# why: every step of the first slot on the head, the body and the tail, which each stage's load captures, then the
# second slot's decode steps and its prompt chunk on each stage, derived by hand from the tiny V4's configuration in
# the test's docstring
LIVE_GRAPHS: Final = (4 + 11 + 3) + 2 * (6 + 19 + 3) + (4 + 6 + 6) + (1 + 1 + 1)


@pytest.mark.assertion("GRAPH-6")
def test_frames_through_stage_execute_on_graphs_equal_the_eager_twins_byte_for_byte(record_testsuite_property):
    """Every stage's output of every frame through `Stage.execute`, rows into the next send buffer and the tail's
    logits, is the same bytes on graphs as on the eager twin, the frame that captures a second slot while serving
    included, and every graph the schedule captures still live afterwards. A capture made inside a frame that read the
    frame's stream out of order, a replay that skipped the frame's priority context, or a slot captured over another
    slot's tensors would change a frame's bytes; a capture refused mid-serve would end the stage; and a step captured
    twice, a graph dropped or a chunk keyed wrongly moves the count.

    The count, by hand from the tiny V4 (256 positions, `index_topk` 8, compress ratios 0, 0, 4, 8, 4, 8, 4, 8 on
    layers 0 to 7, cut at [0, 3), [3, 5) and [5, 8)). A slot holds one decode step a stage key over the context. The
    head's one compressing plan is the indexer at ratio 4: it reads 16 entries through position 66 and 64 (256 / 4)
    after it, each with and without the compress flag, so 4 keys. The body and the tail each pair the plain compressor
    at ratio 8, one width of 32 entries, with that indexer; ratio 8's flag falls only where ratio 4's does, so 3 flag
    pairs at 2 widths, 6 keys. Each stage's load also captures every chunk its first slot, session A's, can meet: one
    verify chunk of 4 positions for each distinct sequence of keys from any start, which holds ratio 4's flag at one
    of its 4 positions, so 4 on each rung and 3 across positions 66 and 67 on the head, 11, and on the body and the
    tail, where ratio 8's flag joins every second one of ratio 4's, 8 on each rung and 3 across, 19 each; and one
    prompt chunk of the ring lane profile's 16 positions from each multiple of 16, one on each rung and one across, 3
    on each stage. So session A's slot holds (4 + 11 + 3) + 2 x (6 + 19 + 3) = 74. Session B's slot, made while A
    holds its own, warms its decode steps, 4 + 6 + 6 = 16, and captures its 16-position prompt's one chunk on each
    stage, 3: 93 in all."""
    result = production.measure()
    record_testsuite_property("production-path", json.dumps(dataclasses.asdict(result)))
    assert (result.frames_compared, result.frames_differing) == (OUTPUTS, [])
    assert (result.eager.live_graphs_after, result.graphed.live_graphs_after) == (0, LIVE_GRAPHS)
