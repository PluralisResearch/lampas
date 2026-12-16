"""A held stage (HOLD-1) in the ring lane. On the CPU one-process ring it reports `stage.ready` before the launcher's
go, opens no link, serves no OpenAI endpoint and issues no plan until the go, and then serves the request it queued,
or ends that request's stream when it is stopped first, and either way its frame digest and payload records end with
their end line. As its own process it ends with its cause named when its launcher stops it, writes a go of another
epoch, or writes none within the hold."""

import asyncio
import time
from pathlib import Path
from typing import Final

import pytest

from pluralis.engine.control import CONTROL_VERSION, write_go
from pluralis.engine.coordinator.endpoint import CoordinatorStoppedError, Request
from pluralis.engine.frames.digests import FRAME_DIGESTS_FILE, LOST
from pluralis.engine.frames.payloads import INDEX_FILE, PAYLOADS_DIR
from pluralis.telemetry.catalog import EventName
from pluralis.testing.manifests import RingStage, manifest, profile, write_manifest
from pluralis.testing.ring import Outcome, one_process_ring, outcome
from pluralis.testing.stage_process import LOCALHOST, StageProcess, record_lines
from pluralis.transport import Transport

# why: the ring epoch `one_process_ring` and `manifest` write, which the ready event and the go name
EPOCH: Final = 1
# units: seconds; the held stage's wait for its go, and how long the test watches it hold before writing the go
GO_WAIT_S: Final = 30.0
HELD_S: Final = 1.0
# units: seconds; a hold that outlasts the test's every wait, and one that runs out soon after the stage is built
LONG_HOLD_S: Final = 600.0
SHORT_HOLD_S: Final = 1.0
# units: seconds; how long a stage process may take to build the tiny V4's body, polled every POLL_S
READY_WITHIN_S: Final = 60.0
POLL_S: Final = 0.1
# units: seconds; how long the one-process scenario may take from entering the ring to its request's end, so a request
# that never gets a plan or a ring that never ends fails here and not at pytest's timeout
SCENARIO_WITHIN_S: Final = 20.0
REQUEST: Final = Request(prompt=(3, 4, 5), max_new_tokens=4, seed=1)


def named(events: list[dict[str, object]], name: EventName, *fields: str) -> list[tuple[object, ...]]:
    return [tuple(event[field] for field in fields) for event in events if event["event_name"] == name.value]


async def the_go(record_dir: Path, reading: asyncio.Task[Outcome]) -> None:
    """The launcher writes the go, and the client reads its answer while the ring serves."""
    write_go(record_dir, EPOCH)
    await asyncio.wait([reading])


async def no_go(record_dir: Path, reading: asyncio.Task[Outcome]) -> None:
    """The launcher stops the ring while it holds, with no go written."""
    del record_dir, reading


def answered(result: Outcome | BaseException) -> object:
    """The count of tokens a served stream delivered, or the type of the error a stream never served ended with."""
    return len(result.tokens) if isinstance(result, Outcome) else type(result)


@pytest.mark.assertion("HOLD-1")
@pytest.mark.parametrize(
    ("act", "answer", "listened"),
    [
        pytest.param(the_go, 4, 1, id="served-after-the-go"),
        pytest.param(no_go, CoordinatorStoppedError, 0, id="stopped-while-held"),
    ],
)
def test_a_held_coordinator_opens_nothing_and_issues_no_plan_until_the_go(tmp_path, act, answer, listened):
    """A coordinator's stage built with a hold and the OpenAI endpoint emits one `stage.ready`, with this control
    version and its ring epoch, before the launcher's go; while it waits for the go, with a request submitted, it opens
    no link, its endpoint doesn't listen and no plan is in flight. Once the go is written it opens its link, its
    endpoint listens and it serves the request; stopped while it holds, the request's stream ends with
    `CoordinatorStoppedError` and the endpoint never listens. Either way its frame digest and payload records end with
    their end line, no frame lost. A stage that reported ready only after its go would leave its launcher waiting for a
    ready that never comes; one that opened its link before the go would start its link-open wait while a neighbour
    still builds; one that served the endpoint or issued the plan during the hold would run the plan's result deadline
    against the hold, or leave its client's stream open after the stop; and one that closed its records only once its
    link opened would leave a record the fidelity and replay readers refuse."""
    ring = one_process_ring(
        profile(), tmp_path, api=True, frame_digests=True, frame_payloads=True, hold_for_go_s=GO_WAIT_S
    )

    async def scenario() -> tuple[list[dict[str, object]], int, Outcome | BaseException]:
        async with asyncio.timeout(SCENARIO_WITHIN_S):
            async with ring:
                reading = asyncio.create_task(outcome(ring.endpoint.submit(REQUEST)))
                await asyncio.sleep(HELD_S)
                held, flying = ring.events(), len(ring.coordinator.in_flight)
                await act(tmp_path, reading)
            (result,) = await asyncio.gather(reading, return_exceptions=True)
        return held, flying, result

    held, flying, result = asyncio.run(scenario())
    ready = named(held, EventName.STAGE_READY, "control_version", "ring_epoch")
    unopened = (named(held, EventName.TRANSPORT_LINK_OPENED), named(held, EventName.API_SERVER_LISTENING), flying)
    assert (ready, unopened, answered(result)) == ([(CONTROL_VERSION, EPOCH)], ([], [], 0), answer)
    events = ring.events()
    counts = (len(named(events, EventName.STAGE_READY)), len(named(events, EventName.API_SERVER_LISTENING)))
    assert counts == (1, listened)
    ends = (record_lines(tmp_path / FRAME_DIGESTS_FILE)[-1:], record_lines(tmp_path / PAYLOADS_DIR / INDEX_FILE)[-1:])
    assert ends == ([{LOST: 0}], [{LOST: 0}])


def reported(stage: StageProcess) -> None:
    """Return once the stage's record holds its `stage.ready`; fail the test past READY_WITHIN_S."""
    for _ in range(round(READY_WITHIN_S / POLL_S)):
        if named(stage.events(), EventName.STAGE_READY):
            return
        time.sleep(POLL_S)
    pytest.fail(f"no stage.ready within {READY_WITHIN_S} s")


def close_its_input(stage: StageProcess, record_dir: Path) -> None:
    """The launcher stops the held stage: once the stage reports ready, it closes the stage's stdin."""
    del record_dir
    reported(stage)
    stage.stop()


def write_another_epochs_go(stage: StageProcess, record_dir: Path) -> None:
    """The launcher writes a go for the ring's next epoch."""
    del stage
    write_go(record_dir, EPOCH + 1)


def write_no_go(stage: StageProcess, record_dir: Path) -> None:
    """The launcher writes no go."""
    del stage, record_dir


@pytest.mark.assertion("HOLD-1")
@pytest.mark.parametrize(
    ("hold_s", "act", "ending", "reason", "status"),
    [
        pytest.param(
            LONG_HOLD_S, close_its_input, EventName.ENGINE_PROCESS_STOPPED, "input_closed", 0, id="stopped-while-held"
        ),
        pytest.param(
            LONG_HOLD_S,
            write_another_epochs_go,
            EventName.ENGINE_PROCESS_FAILED,
            "go_mismatch",
            1,
            id="a-go-of-another-epoch",
        ),
        pytest.param(
            SHORT_HOLD_S, write_no_go, EventName.ENGINE_PROCESS_FAILED, "go_timeout", 1, id="no-go-within-the-hold"
        ),
    ],
)
def test_a_held_stage_process_ends_with_its_cause_named_and_no_link_opened(
    tmp_path, hold_s, act, ending, reason, status
):
    """A held stage whose launcher closes its stdin ends as `engine.process.stopped`, `input_closed`, with status 0,
    long before its hold runs out; one given a go of another epoch, or none within its hold, ends as
    `engine.process.failed`, `go_mismatch` or `go_timeout`, with status 1; and none opens a link. A stage that held
    through its stop would be killed by its launcher with no end in its record, or record a timeout for what was a
    stop, and a refused go named only by its type would hide which fault ended the stage."""
    head, tail = Transport("tcp", LOCALHOST), Transport("tcp", LOCALHOST)
    record = tmp_path / "body"
    with StageProcess.start("body", "tcp", record, hold_for_go_s=hold_s) as stage:
        stages = [
            RingStage(node_id="head", address=head.address, layer_start=0, layer_end=3),
            RingStage(node_id="body", address=stage.address, layer_start=3, layer_end=5),
            RingStage(node_id="tail", address=tail.address, layer_start=5, layer_end=8),
        ]
        stage.deliver(write_manifest(manifest(stages), tmp_path / "manifest.json"))
        act(stage, record)
        ended = stage.wait()
    events = stage.events()
    assert (ended, named(events, ending, "reason")) == (status, [(reason,)])
    assert named(events, EventName.TRANSPORT_LINK_OPENED) == []
