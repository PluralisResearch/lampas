"""The frame digest record's cost measurement (DIGEST-3), run at a few calls a time so it stays a unit test: the frames
are V4 Flash's as the codec sizes them, every time comes back with the record off and on, and a call allocates far
under its frame's bytes, so the record copies no payload."""

import json
import time

import msgspec
import pytest

from pluralis.cli.placement.frame import frame_sizes
from pluralis.engine.plugins.deepseek_v4.config import FLASH_0731_ID
from pluralis.testing.profiling import digest_cost
from pluralis.testing.profiling.frame_hops import POSITIONS
from pluralis.testing.profiling.production import COPY_BUDGET_MS, HOPS, ROUND_MS

# why: a few calls at each of the plan's two frames, so the measurement runs in a fraction of a second
FEW = dict.fromkeys(POSITIONS, 20)


@pytest.mark.model
@pytest.mark.assertion("DIGEST-3")
def test_the_digest_cost_is_measured_at_flashs_frames_with_the_record_off_and_on(tmp_path):
    """`main` at twenty calls a time writes one object that decodes as the measurement: a 6-position verify frame and
    a 256-position chunk at the codec's bytes, each call's time with the record off under its time on, a hop's cost
    and shares made from the medians and production's budgets, and the writer's time a line. A measurement of other
    frames, or shares against other budgets, would claim a cost no stage of the ring pays."""
    out = tmp_path / "digest-cost.json"
    assert digest_cost.main([str(out), "--calls", "20"]) == 0
    result = msgspec.json.decode(out.read_bytes(), type=digest_cost.DigestCost)
    hop_budget_us = COPY_BUDGET_MS / HOPS * 1_000

    assert [(frame.positions, frame.frame_bytes) for frame in result.frames] == [
        (positions, frame_sizes(FLASH_0731_ID, positions - 1, 3).verify_bytes) for positions in POSITIONS
    ]
    for frame in result.frames:
        assert 0 <= frame.off.median_us < frame.received.median_us
        assert frame.hop_us == frame.received.median_us + frame.sent.median_us
        assert frame.hop_share_of_round == frame.hop_us / (ROUND_MS * 1_000)
        assert frame.hop_share_of_copy_budget == frame.hop_us / hop_budget_us
    assert result.writer_us_per_line > 0


@pytest.mark.model
@pytest.mark.assertion("DIGEST-3")
def test_a_digest_call_allocates_far_under_its_frames_bytes():
    """At both frames a `received` call holds under a hundredth of the frame's bytes allocated at once, so it hashes
    the frame where it lies. A record that copied the frame to hash or keep it would hold the frame's bytes again."""
    result = digest_cost.measure(FEW, writer_lines=64)

    assert [frame.allocated_bytes < frame.frame_bytes // 100 for frame in result.frames] == [True, True]


@pytest.mark.model
@pytest.mark.assertion("DIGEST-3")
def test_the_writers_time_a_line_holds_every_write_however_the_writer_is_scheduled(tmp_path):
    """200,000 one-byte lines take longer to queue than the 0.1 s the writer waits between its looks, so the writer
    writes while they are queued: the writer's time a line, times the lines, still holds most of the call's own time,
    since every write, and the queueing beside it, falls inside it. A clock started only once the lines were queued
    would leave out every line the writer took meanwhile and count the close's last few as the writer's whole time."""
    lines = 200_000
    started = time.perf_counter_ns()

    per_line_us = digest_cost.writer_us_per_line(tmp_path, lines)
    call_us = (time.perf_counter_ns() - started) / 1_000

    assert per_line_us * lines >= call_us / 2


@pytest.mark.model
@pytest.mark.assertion("DIGEST-3")
def test_the_writers_time_a_line_divides_by_the_lines_it_wrote_not_the_lines_it_lost(tmp_path):
    """40,000 one-byte lines queued within the 0.1 s the writer first waits overfill its queue of DIGEST_QUEUE_LINES,
    so the record loses lines, its end line counting them: the writer's time a line, times the lines the record holds,
    is still at least four fifths of the call's own time, the lost lines left out of the denominator. A time divided
    by every line queued, the lost among them, would understate the writer's cost by the share lost."""
    started = time.perf_counter_ns()

    per_line_us = digest_cost.writer_us_per_line(tmp_path, 40_000)
    call_us = (time.perf_counter_ns() - started) / 1_000
    *written, end = (tmp_path / "writer.jsonl").read_text(encoding="utf-8").splitlines()

    assert (json.loads(end)["lost"] > 0, per_line_us * len(written) >= call_us * 4 / 5) == (True, True)
