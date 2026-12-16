"""A ring's step on this machine whose call on a box, or whose read of a box's owner, fails for a moment (RINGRUN-1,
RINGRUN-3): a send whose every try drops is sent again, a call that gets no answer is asked again, a part's pack, its
copy home and its folders, the weights' fetch record and `up`'s serving folder among them, and an owner its provider
couldn't show is read again, within the step's bound, so the step goes on as if nothing had failed; and the owner
reads of every box at once share vast's listing, so they never send vast a call for each box. Placement's fake boxes
and stand-in vast CLI (`conftest.py`, `stand_in.py`) with short scripts for the boxes' work; the steps are the
launcher's own code."""

import dataclasses
import io
import json
from pathlib import Path

import pytest

from pluralis.cli import ring_part, ring_run, ring_session, ring_teardown, serve_loop, up, up_inputs
from pluralis.cli.box import SEND_TRIES
from pluralis.cli.console import Lines
from pluralis.cli.gpu_stage import FETCH_RECORDS, script_file
from pluralis.cli.provision import BUNDLE_FILE
from pluralis.cli.ring_part import EXPORTS, PARTS, WORKLOAD, Part, Session
from pluralis.cli.ring_session import Setup
from pluralis.cli.ring_setup import OUT
from pluralis.cli.run_steps import Reach
from pluralis.cli.vast import Vast
from pluralis.engine.plugins.deepseek_v4.config import FLASH_0731_ID
from pluralis.telemetry.sink import EVENTS_FILE

NAMES = ("b1", "b2", "b3")
SETUP = "mkdir -p ring/mailbox ring/out"
# why: a driver that serves one request, as its request line on the tail shows
DRIVER = 'mkdir -p ring/out/main; echo \'{"id": "r1"}\' > ring/out/main/requests.jsonl'
SESSION = Setup(script=SETUP, stages={}, session=Session(draft_length=3, commit="c0ffee"))
# units: seconds a step waits before it asks a failed call or owner read again, where a real step waits 5 s first
AGAIN_S = 0.05
SERVING = f"{OUT}/{serve_loop.SERVE}.sh"


def served(homes: dict[str, Path], placed: ring_run.Placed, run_dir: Path) -> bool:
    """A run's steps up to its driver's end: whether the driver served on the tail."""
    workload = run_dir.parent / "workload.jsonl"
    workload.write_text('{"id": "r1"}\n', encoding="utf-8")
    ring_run.serve(
        placed, run_dir, ring_run.Work(setup=SETUP, driver=DRIVER, workload=workload), "vastai", gate_connects=1
    )
    return (homes["b3"] / "ring/out/main/requests.jsonl").is_file()


def set_up(homes: dict[str, Path], placed: ring_run.Placed, run_dir: Path) -> bool:
    """A session's setup, up to the plan's send to the tail: whether it passed with the plan there."""
    status = ring_session.session_set_up(placed, run_dir, SESSION, vastai="vastai", pause_s=0.0, connects=1)
    return status == 0 and (homes["b3"] / ring_run.PLAN_FILE).is_file()


def staged(homes: dict[str, Path], placed: ring_run.Placed, run_dir: Path) -> bool:
    """A session's setup with a stage to prepare on every box, as a GPU model's: whether it passed with the plan
    there."""
    setup = dataclasses.replace(SESSION, stages=dict.fromkeys(placed.boxes, "exit 0"))
    status = ring_session.session_set_up(placed, run_dir, setup, vastai="vastai", pause_s=0.0, connects=1)
    return status == 0 and (homes["b3"] / ring_run.PLAN_FILE).is_file()


def brought(homes: dict[str, Path], placed: ring_run.Placed, run_dir: Path) -> bool:
    """A part's end, its request line on the tail packed and copied home: whether its records came home proven."""
    (homes["b3"] / OUT / "t1").mkdir(parents=True)
    (homes["b3"] / OUT / "t1" / "requests.jsonl").write_text('{"id": "r1"}\n', encoding="utf-8")
    left = ring_part.brought_home(placed, run_dir, "t1", 2**20)
    return left is None and (run_dir / "parts" / "t1" / "records").is_dir()


def sent(homes: dict[str, Path], placed: ring_run.Placed, run_dir: Path) -> bool:
    """A part sent to the tail on a session set up: whether the setup passed and the part's script reached the tail."""
    workload = run_dir.parent / "workload.jsonl"
    workload.write_text('{"id": "r1"}\n', encoding="utf-8")
    ready = set_up(homes, placed, run_dir)
    part = Part(name="t1", script="exit 0\n", inputs={WORKLOAD: workload})
    status = ring_part.sent_part(placed, run_dir, part, ring_part.read_session(run_dir), connects=1)
    return ready and status == 0 and (homes["b3"] / OUT / "t1.sh").is_file()


def weighed(homes: dict[str, Path], placed: ring_run.Placed, run_dir: Path) -> bool:
    """The fetch record each box of a ring whose model fetches weights holds, pulled home: whether every box's came
    home, so the cap can price what each fetch downloaded."""
    for home in homes.values():
        (home / OUT / FETCH_RECORDS).mkdir(parents=True)
        (home / OUT / FETCH_RECORDS / EVENTS_FILE).write_text("{}\n", encoding="utf-8")
    fetching = dataclasses.replace(placed, model=dataclasses.replace(placed.model, model_id=FLASH_0731_ID))
    return isinstance(serve_loop.weights_fetched(fetching, run_dir, 2**20), dict)


def serving(homes: dict[str, Path], placed: ring_run.Placed, run_dir: Path) -> bool:
    """`up`'s serving on a session set up, until its driver ends on the tail, which serves nothing here: whether the
    setup passed and the serving script reached the tail."""
    ready = set_up(homes, placed, run_dir)
    lines = Lines(run_dir / "lines.log", err=io.StringIO(), out=io.StringIO(), rich=False)
    asked = up_inputs.Asked(model=FLASH_0731_ID, hours=1.0)
    up._serve(lines, placed, run_dir, asked, 0.0, reach=Reach(), terminal=None)
    lines.close()
    return ready and (homes["b3"] / SERVING).is_file()


@pytest.mark.model
@pytest.mark.assertion("RINGRUN-1")
@pytest.mark.assertion("RINGRUN-3")
@pytest.mark.parametrize(
    ("step", "where", "fault"),
    [
        (served, "vast", ("show-instances-fails", "1")),
        (served, "b2", ("drop", f"{BUNDLE_FILE} {SEND_TRIES}")),
        (served, "b3", ("drop", f"{ring_run.DRIVER_FILE} {SEND_TRIES}")),
        (set_up, "vast", ("show-instances-fails", "1")),
        (set_up, "b3", ("drop", f"plan.json {SEND_TRIES}")),
        (brought, "b3", ("drop", "python3 1")),
        (brought, "b3", ("drop", f"{EXPORTS} 1")),
        (brought, "b3", ("fetch-fails", "1")),
        (sent, "b3", ("drop", f"{PARTS}/t1 1")),
        (weighed, "b3", ("fetch-fails", "1")),
        (serving, "b3", ("drop", "mkdir 1")),
        (staged, "b2", ("drop", f"{script_file('body-1')} {SEND_TRIES}")),
        (sent, "b3", ("drop", f"t1.sh {SEND_TRIES}")),
        (serving, "b3", ("drop", f"{SERVING} {SEND_TRIES}")),
    ],
    ids=[
        "a-runs-first-read-of-an-owner",
        "every-try-of-the-bodys-bundle-send",
        "every-try-of-the-drivers-send",
        "a-sessions-first-read-of-an-owner",
        "every-try-of-a-sessions-plan-send",
        "a-parts-pack",
        "a-parts-copy-home",
        "a-parts-copy-home-failing-with-exit-1",
        "a-parts-folders-on-the-tail",
        "the-copy-home-of-the-tails-fetch-record",
        "ups-folder-for-its-serving-script",
        "every-try-of-a-stages-script-send",
        "every-try-of-a-parts-script-send",
        "every-try-of-ups-serving-script-send",
    ],
)
def test_a_ring_step_whose_call_or_owner_read_fails_for_a_moment_goes_on_as_if_it_never_had(
    fake_net, tmp_path, step, where, fault
):
    """One call fails, as the laptop's network or the provider's API failing for a second fails it: the provider's
    first read of a box's owner before a run's or a session's gate, every try of one send (ssh's 255), the body's
    bundle at its setup, the body's stage script at a session's setup, or the driver, a session's plan, a part's script
    or `up`'s serving script to the tail, or a part's pack or copy home from the tail, with ssh's 255 or scp's 1, a
    part's folders or `up`'s folder for its serving script there (255), or the copy home of the tail's fetch record
    (scp's 1). The step asks again a moment later, so the run's driver serves on the tail, the session's setup passes
    with the plan there, the part's records come home, the part or the serving script reaches the tail, or every box's
    fetch record comes home. A step that took one failed call for the step's end would refuse the run before its gate,
    end it after every box was set up, with nothing served, end a measured part short, the run with it, or end the run
    before its first part or `up` before it serves."""
    net = fake_net(list(NAMES))
    vast = tmp_path / "vast"
    placed = ring_run.placed_ring(net.placed(vast))
    quick = {
        role: dataclasses.replace(ring_box, box=dataclasses.replace(ring_box.box, backoff_s=lambda _: AGAIN_S))
        for role, ring_box in placed.boxes.items()
    }
    run_dir = tmp_path / "ring"
    run_dir.mkdir()
    (run_dir / BUNDLE_FILE).write_bytes(b"bundle")
    name, held = fault
    failing = (vast if where == "vast" else net.homes[where]) / name
    failing.write_text(held)

    went_on = step(net.homes, dataclasses.replace(placed, boxes=quick), run_dir)

    assert (went_on, failing.read_text().split()[-1]) == (True, "0")


@pytest.mark.model
@pytest.mark.assertion("RENTAL-29")
def test_every_boxs_owner_read_at_once_costs_vast_two_listings_at_most(fake_net, tmp_path):
    """Each box's owner read at once before the gate, vast 0.3 s slow to list, with a teammate's box on the account
    and the body relabelled to the teammate's label: the body alone is refused, by the label it carries, through two
    listings at most and no read of a box by its id. Reads that each called vast for one box sent a ring's boxes all at
    once, past vast's rate limit (Pro's run a719 drew nine HTTP 429s in one second); reads that each listed would send
    as many listings; a listing handed to the wrong read would refuse the wrong box."""
    net = fake_net(list(NAMES))
    vast = tmp_path / "vast"
    placed = ring_run.placed_ring(net.placed(vast))
    rows = json.loads((vast / "instances.json").read_text())
    relabelled = [row | {"label": net.other["label"]} if row["id"] == 7002 else row for row in rows]
    (vast / "instances.json").write_text(json.dumps(relabelled))
    (vast / "show-instances-delay-s").write_text("0.3")
    providers = ring_teardown.ring_providers(placed.seed, Vast(cli="vastai", deadline=placed.deadline))

    refused = ring_run.disowned(placed, providers)
    calls = [json.loads(line)[:2] for line in (vast / "calls.jsonl").read_text().splitlines()]

    body = net.candidates["b2"].label
    assert refused == [f"instance 7002 carries the label {net.other['label']!r}, not {body!r}"]
    assert (calls.count(["show", "instance"]), calls.count(["show", "instances"]) <= 2) == (0, True)
