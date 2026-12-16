"""A ring whose stage stops answering for longer than the stall notice (STALL-1). Three stage processes of the tiny
DeepSeek V4 run over TLS, the production adapter: the head and the body as `python -m pluralis.engine` processes, and
the tail with the coordinator in this process (`pluralis.testing.ring.three_stage_ring`). Once the ring has served a
first request, so every link is open, the body is suspended with SIGSTOP while a second request's first plan flies,
so its neighbours' connections stay open while the coordinator's plans age, as they do behind a hop that collapses
under loss, and is resumed past the notice's 30 s, the bound that used to end the ring. The case therefore takes over
half a minute. Nothing of ours is faked.
"""

import asyncio
from typing import cast

import pytest

from pluralis.engine.coordinator.endpoint import FinishReason, Request
from pluralis.telemetry.catalog import EventName
from pluralis.testing.manifests import profile
from pluralis.testing.ring import Outcome, outcome, three_stage_ring
from pluralis.testing.stage_process import StageProcess

# units: seconds; the body's suspension, 3 s past the coordinator's 30 s stall notice (`STALL_NOTICE_S`)
SUSPENDED_S = 33.0
# why: a request whose plans fly through the whole suspension and go on decoding after it
PROMPT = tuple(range(1, 9))
NEW_TOKENS = 24
SEED = 80
REQUEST = Request(prompt=PROMPT, max_new_tokens=NEW_TOKENS, seed=SEED)
STALLED = EventName.ENGINE_RING_STALLED.value
RESUMED = EventName.ENGINE_RING_RESUMED.value
_MS_PER_S = 1000


@pytest.mark.slow
@pytest.mark.assertion("STALL-1")
def test_a_ring_whose_stage_stops_answering_for_33_s_records_its_stall_and_serves_on(tmp_path):
    """With the body suspended for 33 s while a request's first plan flies, after a first request has opened
    every link, the coordinator records `engine.ring.stalled` once, when that plan is 30 s old, with the 300 s it
    waits before it ends the ring, then `engine.ring.resumed` once results flow again, the stall counted from that
    plan's issue, at least 32 s of the 33. The request then finishes with all 24 of its tokens. A ring that ends at
    30 s, a stage's send wait or a link's user timeout that ends a link first, a role that records the notice for each
    plan or never records the resume, and one that counts the stall from the notice would show here. The first request
    comes first because a body suspended while its links still open fails its head's dial at the 3 s hello timeout,
    which bounds a ring's forming, not its serving."""

    async def scenario() -> tuple[Outcome, list[dict[str, object]]]:
        ring = three_stage_ring("tls", profile(), tmp_path)
        async with ring:
            await outcome(ring.endpoint.submit(REQUEST))
            handle = ring.endpoint.submit(REQUEST)
            body = cast("StageProcess", ring.processes[1])
            body.suspend()
            await asyncio.sleep(SUSPENDED_S)
            body.resume()
            served = await outcome(handle)
        return served, ring.events()

    served, events = asyncio.run(scenario())
    notices = [event for event in events if event["event_name"] in {STALLED, RESUMED}]

    assert (served.reason, len(served.tokens)) == (FinishReason.MAX_TOKENS, NEW_TOKENS)
    assert [event["event_name"] for event in notices] == [STALLED, RESUMED]
    stalled, resumed = notices
    assert stalled["deadline_ms"] == 300_000
    assert cast("int", stalled["waited_ms"]) >= 30 * _MS_PER_S
    assert cast("int", resumed["stalled_ms"]) >= (SUSPENDED_S - 1) * _MS_PER_S
