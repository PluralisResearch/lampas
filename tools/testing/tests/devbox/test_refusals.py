"""What exec and destroy refuse before they touch the box: exec's run folder whose record isn't a kept box's, whose
deadline is closer than the copy back's margin or whose box carries another label (DEVBOX-4), and a kept box's record
whose exec history is malformed (DEVBOX-14). The kept box is `conftest.py`'s. Every expected value is written by hand.
"""

import json
import time
from pathlib import Path

import pytest

from pluralis.cli.vast import Vast
from pluralis.testing import gpu_run

INSTANCE_ID = 58020251


COMMIT = "63d61b8a3e21327c94e79d3a9c80c49682c58660"


GUARD_LABEL = "erfan-gpu-dev-1a2b3c4d"


# why: the record the provider shows for a kept box that runs, with a direct ssh port
KEPT_RUNNING: dict[str, object] = {
    "id": INSTANCE_ID,
    "label": GUARD_LABEL,
    "actual_status": "running",
    "intended_status": "running",
    "status_msg": "Successfully loaded nvidia/cuda:13.0.3-devel-ubuntu24.04",
    "public_ipaddr": "127.0.0.1",
    "ports": {"22/tcp": [{"HostPort": "2222"}]},
}


def kept_record(run_dir: Path, cli: Vast, *, deadline_in_s: int, execs: list[dict[str, object]]) -> None:
    """The record of a kept box whose deadline is `deadline_in_s` from now, as keep and the execs write it."""
    record = {"label": GUARD_LABEL, "commit": COMMIT, "instance": INSTANCE_ID, "state": "kept", "vastai": cli.cli}
    record |= {"kind": "kept", "deadline": int(time.time()) + deadline_in_s, "profile": False, "execs": execs}
    run_dir.mkdir(exist_ok=True)
    (run_dir / "rental.json").write_text(json.dumps(record), encoding="utf-8")


RAN_ONCE: list[dict[str, object]] = [{"exec": 1, "commit": COMMIT, "command": ["true"], "state": "whole", "status": 0}]


@pytest.mark.model
@pytest.mark.assertion("DEVBOX-4")
@pytest.mark.usefixtures("repository", "no_vast_cli_on_path")
@pytest.mark.parametrize(
    ("kind", "deadline_in_s", "execs", "flags", "refused"),
    [
        pytest.param(None, 7200, [], [], 2, id="a-lane-runs-record"),
        pytest.param("kept", 300, [], [], 2, id="deadline-closer-than-the-margin"),
        pytest.param("kept", 7200, [], [], 3, id="the-box-carries-another-label"),
        pytest.param("kept", 7200, RAN_ONCE, ["--no-results"], 3, id="another-label-past-the-operators-word"),
    ],
)
def test_exec_refuses_before_it_touches_the_box(tmp_path, stand_in, kind, deadline_in_s, execs, flags, refused):
    """exec refuses, with exit 2 and no exec folder, a run folder whose record is not a kept box's and a deadline
    closer than the margin the copy back needs; past those it reads the box back and leaves a box under another label
    alone, exit 3, with or without the operator's word on earlier out/s. An exec past any of these would run against
    a box about to go or another rental's box. An earlier out/ the box holds is DEVBOX-11's."""
    cli = stand_in(tmp_path / "cli", [KEPT_RUNNING | {"label": "erfan-gpu-dev-0badc0de"}])
    run_dir = tmp_path / "run"
    kept_record(run_dir, cli.vast, deadline_in_s=deadline_in_s, execs=execs)
    record = json.loads((run_dir / "rental.json").read_text(encoding="utf-8"))
    (run_dir / "rental.json").write_text(json.dumps(record | {"kind": kind}), encoding="utf-8")
    (run_dir / "exec-1").mkdir()

    exit_status = gpu_run.main(["exec", "--run-dir", str(run_dir), *flags, "--", "true"])

    assert exit_status == refused
    assert sorted(path.name for path in run_dir.iterdir()) == [".lock", "exec-1", "rental.json"]


def with_execs(kept, execs: object) -> bytes:
    """The kept box's record with `execs` in place of its exec history, as written to its file."""
    path = kept.run_dir / "rental.json"
    path.write_text(json.dumps(json.loads(path.read_text(encoding="utf-8")) | {"execs": execs}), encoding="utf-8")
    return path.read_bytes()


@pytest.mark.model
@pytest.mark.assertion("DEVBOX-14")
@pytest.mark.usefixtures("no_vast_cli_on_path")
@pytest.mark.parametrize(
    "execs",
    [
        pytest.param({"exec": 1, "state": "pending"}, id="an-object-for-the-list"),
        pytest.param(None, id="null-for-the-list"),
        pytest.param(["unreadable"], id="an-entry-that-is-not-an-object"),
        pytest.param([{"state": "pending"}], id="an-entry-without-its-number"),
        pytest.param([{"exec": "1", "state": "pending"}], id="a-number-in-a-string"),
        pytest.param([{"exec": 0, "state": "pending"}], id="a-number-below-one"),
        pytest.param([{"exec": True, "state": "pending"}], id="a-number-that-is-a-boolean"),
        pytest.param([{"exec": 1, "state": "sent"}], id="a-state-exec-never-writes"),
        pytest.param([{"exec": 1, "state": []}], id="a-state-that-is-a-list"),
        pytest.param([{"exec": 1, "state": {}}], id="a-state-that-is-an-object"),
        pytest.param([RAN_ONCE[0], RAN_ONCE[0] | {"state": "pending"}], id="one-number-twice"),
    ],
)
def test_destroy_refuses_a_kept_box_whose_exec_history_is_malformed(kept, execs):
    """destroy of a kept box whose record holds an exec history that is not a list of objects, each with a positive
    integer exec number of its own and a state exec writes, refuses with exit 2, leaves the box listed and the record
    as it was. It skipped what it could not read, so a damaged history read as nothing pending and destroy ended a box
    that may hold the only copy of an exec's out/; a state that is a list or an object raised a TypeError, a traceback
    with exit 1."""
    written = with_execs(kept, execs)

    refused = gpu_run.main(["destroy", "--run-dir", str(kept.run_dir)])

    assert (refused, kept.listed(), (kept.run_dir / "rental.json").read_bytes()) == (2, [INSTANCE_ID], written)


@pytest.mark.model
@pytest.mark.assertion("DEVBOX-14")
@pytest.mark.usefixtures("no_vast_cli_on_path")
@pytest.mark.parametrize(
    "words",
    [
        pytest.param(["exec", "--", "true"], id="exec"),
        pytest.param(["exec", "--no-results", "--", "true"], id="exec-with-the-operators-word"),
        pytest.param(["destroy", "--no-results"], id="destroy-with-the-operators-word"),
    ],
)
@pytest.mark.parametrize(
    "execs",
    [
        pytest.param(["unreadable"], id="an-entry-that-is-not-an-object"),
        pytest.param([{"exec": 1, "state": []}], id="a-state-that-is-a-list"),
        pytest.param([{"exec": 1, "state": {}}], id="a-state-that-is-an-object"),
    ],
)
def test_a_malformed_exec_history_is_refused_before_the_box_is_touched(tmp_path, kept, words, execs):
    """exec, and exec or destroy with the operator's --no-results, refuse a kept box whose exec history holds an entry
    that is not an object, or one whose state is a list or an object, with exit 2, before they read the provider's
    record of the box or reach the box, here one the provider cannot show, so no exec folder is made, the box stays
    listed and the record stays as it was. exec read past the entry, ran its command on the box and appended to the
    damaged list; the operator's word drops what the history names, which a damaged history cannot say; and a state
    that is a list or an object raised a TypeError, a traceback with exit 1."""
    written = with_execs(kept, execs)
    (tmp_path / "cli" / "instances.json").write_text(
        json.dumps([KEPT_RUNNING | {"show_fails": True}]), encoding="utf-8"
    )

    refused = gpu_run.main([words[0], "--run-dir", str(kept.run_dir), *words[1:]])

    assert (refused, kept.listed(), (kept.run_dir / "rental.json").read_bytes()) == (2, [INSTANCE_ID], written)
    assert sorted(path.name for path in kept.run_dir.glob("exec-*")) == []
