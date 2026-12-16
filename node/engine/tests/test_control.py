"""A held stage's go and its hold (HOLD-1), in the unit lane: the go the launcher writes lets the stage open its links;
a go of another version or epoch, a file that is no go record and none in time are refused by name; and a hold that
never ends or never starts is a usage error. The ring lane holds a real stage to the order, ready before its link
opens, and ends a held stage process with its cause named (`tests/ring/test_hold_for_go.py`)."""

import threading

import pytest

from pluralis.engine.__main__ import main
from pluralis.engine.control import CONTROL_VERSION, GO_FILE, Go, GoFault, GoRefusedError, wait_for_go, write_go
from pluralis.telemetry.sink import EVENTS_FILE

EPOCH = 7
# units: seconds; long enough that a written go is read, short enough that a missing one times out at once
WAIT_S = 0.5
# why: a valid go padded with whitespace to a mebibyte, which a reader that decodes before it bounds would accept
PADDED_GO = b'{"version":1,"ring_epoch":7}' + b" " * 2**20
STAGE_ARGUMENTS = ["--node-id", "body", "--adapter", "tcp", "--bind", "127.0.0.1:0"]


@pytest.mark.unit
@pytest.mark.assertion("HOLD-1")
def test_the_launchers_go_lets_the_held_stage_open_its_links(tmp_path):
    """A go written with `write_go` for the stage's epoch is read back as this control version's go. A reader that
    took another file, or a writer that left a partial file in place, would hold the stage until its wait ran out."""
    write_go(tmp_path, EPOCH)
    go = wait_for_go(tmp_path, EPOCH, threading.Event(), wait_s=WAIT_S)
    assert go == Go(version=CONTROL_VERSION, ring_epoch=EPOCH)


# why: the no-go case waits out its WAIT_S, past the unit lane's 100 ms
@pytest.mark.model
@pytest.mark.assertion("HOLD-1")
@pytest.mark.parametrize(
    ("written", "fault", "match"),
    [
        pytest.param(
            b'{"version":1,"ring_epoch":6}', GoFault.MISMATCH, "epoch 6; this stage 1, 7", id="another-epoch"
        ),
        pytest.param(b'{"version":2,"ring_epoch":7}', GoFault.MISMATCH, "version 2, epoch 7", id="another-version"),
        pytest.param(b"go", GoFault.MISMATCH, "is not a go record", id="not-a-go-record"),
        pytest.param(b'{"\xff":1}', GoFault.MISMATCH, "is not a go record", id="a-key-that-is-not-utf-8"),
        pytest.param(PADDED_GO, GoFault.MISMATCH, "is not a go record", id="a-go-padded-to-a-mebibyte"),
        pytest.param(None, GoFault.TIMEOUT, "no go.json in .* within 0.5 s", id="no-go-in-time"),
    ],
)
def test_a_go_for_another_ring_or_none_in_time_is_refused_by_name(tmp_path, written, fault, match):
    """A go naming another epoch or control version, a file that is no go record (bytes that aren't JSON, a key that
    isn't UTF-8, or a valid go padded to a mebibyte, refused before it is read whole), and no go within the wait each
    end the held stage with the fault named. A stage that opened its links on another ring's go, ended on an error
    named only by its type, read a hostile file whole or waited forever would join a ring its launcher never started,
    hide its fault, or never time out."""
    if written is not None:
        (tmp_path / GO_FILE).write_bytes(written)
    with pytest.raises(GoRefusedError, match=match) as refused:
        wait_for_go(tmp_path, EPOCH, threading.Event(), wait_s=WAIT_S)
    assert refused.value.fault is fault


@pytest.mark.unit
@pytest.mark.assertion("HOLD-1")
@pytest.mark.parametrize(
    "hold", ["0", "-1", "nan", "inf", "1e9"], ids=["zero", "negative", "nan", "infinite", "a-billion-seconds"]
)
def test_a_hold_that_never_ends_or_never_starts_is_a_usage_error(tmp_path, capsys, hold):
    """--hold-for-go 0, -1, nan, inf or a billion seconds is a usage error, exit status 2 with the flag named, before
    the stage records anything. An infinite or billion-second hold would switch off the go's timeout, the hold's only
    liveness bound, and a hold of zero or less would time out before any launcher could write a go."""
    with pytest.raises(SystemExit, match="2"):
        main([*STAGE_ARGUMENTS, "--record-dir", str(tmp_path), "--hold-for-go", hold])
    assert "--hold-for-go" in capsys.readouterr().err
    assert not (tmp_path / EVENTS_FILE).exists()
