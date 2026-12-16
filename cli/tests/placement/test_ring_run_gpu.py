"""`tools/ring-run` on a model whose stages need a GPU (RINGRUN-6), and the K its ring serves (RINGRUN-4):
placement's fake boxes and stand-in vast CLI (`conftest.py`, `stand_in.py`), the stage scripts replaced by short ones,
so no box installs or fetches anything.
"""

import json
import tarfile
from pathlib import Path

import pytest

from pluralis.cli import gpu_stage, ring_run, ring_session
from pluralis.cli.rental import PreconditionError
from pluralis.cli.ring_args import parse_arguments, parse_session_arguments
from pluralis.cli.ring_cut import even_cut, ring_model
from pluralis.engine.plugins.deepseek_v4.config import FLASH_0731_ID, PRO_0813_ID
from pluralis.engine.plugins.mimo_v2.config import MIMO_V26_PRO_RL_ID
from pluralis.engine.plugins.qwen3_5.config import QWEN35_4B_ID, QWEN38_27B_ID

NAMES = ("b1", "b2", "b3")
ROLES = ("head", "body-1", "tail")
SETUP = "mkdir -p ring/mailbox ring/out"
DRIVER = "touch ring/out/driver-ran"
STORE = "https://store.example"


def members(run_dir: Path, role: str) -> set[str]:
    """The names in the records archive copied back from the box of `role`."""
    with tarfile.open(run_dir / "results" / role / "records.tar.gz") as archive:
        return set(archive.getnames())


@pytest.mark.model
@pytest.mark.assertion("RINGRUN-6")
@pytest.mark.parametrize(
    ("model", "chunk"),
    [(FLASH_0731_ID, 32), (QWEN38_27B_ID, 64)],
    ids=["flash", "qwen"],
)
def test_a_failed_stage_setup_starts_no_driver_and_every_boxs_records_come_back(fake_net, tmp_path, model, chunk):
    """Each box runs its own stage's script once the boxes are set up. The body's fails, so no driver starts, every
    box's records come back and every box is released, and the plan the driver would have read puts each stage on the
    GPU with the fetched checkpoint, at the prefill chunk the model's plugin takes, 32 positions on V4 Flash and 64 on
    Qwen. A launcher that started the driver past a failed fetch would fail at the link-open wait with no cause named,
    one that kept the plan's CPU would refuse V4 Flash at its first stage, a V4 Flash plan at the lane's 16-position
    chunk serves prompts in chunks half the width its stages' memory and graphs are measured at, and a Qwen plan at 16
    is refused by every Qwen stage."""
    net = fake_net(list(NAMES))
    vast = tmp_path / "vast"
    place_dir = net.placed(vast, model_id=model)
    workload = tmp_path / "workload.jsonl"
    workload.write_text('{"id": "r1"}\n', encoding="utf-8")
    scripts = {role: f"touch ring/out/prepared-{role}; exit {7 if role == 'body-1' else 0}" for role in ROLES}
    work = ring_run.Work(setup=SETUP, driver=DRIVER, workload=workload, stages=scripts)
    run_dir = tmp_path / "ring"
    run_dir.mkdir()
    (run_dir / "commit.bundle").write_bytes(b"bundle")

    got = ring_run.serve_and_release(
        ring_run.placed_ring(place_dir), run_dir, work, "vastai", gate_connects=1, pause_s=0.0
    )
    plan = json.loads((run_dir / "plan.json").read_text())

    assert got == ring_run.EXIT_FAIL
    assert {f"out/prepared-{role}" in members(run_dir, role) for role in ROLES} == {True}
    assert "out/driver-ran" not in members(run_dir, "tail")
    assert [(stage["device"], stage["checkpoint_folder"]) for stage in (*plan["stages"], plan["tail"])] == [
        ("cuda", "/root/ring/checkpoint")
    ] * 3
    assert plan["prefill_chunk_positions"] == chunk


@pytest.mark.unit
@pytest.mark.assertion("RINGRUN-6")
@pytest.mark.parametrize(
    ("model", "role", "words", "warms"),
    [
        (FLASH_0731_ID, "body-1", ("--layers 14 28", "--stage 1", "--store https://store.example"), True),
        (FLASH_0731_ID, "tail", ("--layers 28 43", "--stage 2", "--draft-length 5", "--deadline-s 4200"), True),
        (QWEN38_27B_ID, "tail", ("--layers 46 64", "--store https://store.example", "--deadline-s 4200"), False),
    ],
    ids=["flash-body", "flash-tail", "qwen-tail"],
)
def test_each_boxs_script_fetches_its_own_stage_and_warms_it_where_its_start_compiles(model, role, words, warms):
    """Each box's script fetches its own stage's layers from the store named within the rental's seconds left, by the
    hand-derived cuts: V4 Flash 0731's body 14 to 28 and tail 28 to 43, Qwen3.8-27B's tail 46 to 64. V4 Flash's then
    warms its stage, whose start captures graphs; Qwen's, whose start compiles nothing, doesn't, since the warm-up
    refuses a Qwen model and would fail the box's setup."""
    script = gpu_stage.scripts_of(ring_model(model, 3), "https://store.example", 5, 4200)[role]

    assert (all(word in script for word in words), "pluralis.testing.warm_up" in script) == (True, warms)


@pytest.mark.unit
@pytest.mark.assertion("RINGRUN-6")
def test_a_gpu_ring_that_names_no_store_is_refused_before_any_box():
    """A run of a GPU model that names no store is refused before any box, since its boxes fetch from one, saying
    `refused:` once and then why."""
    refusal = r"^refused: \S+'s boxes fetch its checkpoint from a store, so --store must name one$"
    with pytest.raises(PreconditionError, match=refusal):
        gpu_stage.scripts_of(ring_model(FLASH_0731_ID, 3), None, 5, 4200)


@pytest.mark.model
@pytest.mark.assertion("RINGRUN-6")
def test_a_setup_of_mimos_ring_fetches_and_warms_each_stage_of_its_plugins_cut(fake_net, tmp_path):
    """A session set up on MiMo-V2.6-Pro-RL's eight-box ring with no --draft-length records MiMo's own K, 7, and each
    box's script fetches and warms its own stage of the eight-stage cut MiMo's plugin records, by hand the head's
    layers 0 to 8 at stage 0 and the tail's 62 to 70 at stage 7. A launcher that held a warmed model's ring to the
    memory test's cuts, which hold no MiMo cut, refused every MiMo ring before any box."""
    names = [f"b{index}" for index in range(1, 9)]
    place_dir = fake_net(names).placed(tmp_path / "vast", model_id=MIMO_V26_PRO_RL_ID, ring=names)
    args = parse_session_arguments(["setup", "--place-dir", str(place_dir), "--run-dir", "s", "--store", STORE])

    _, setup = ring_session.setup_of(args, "c0ffee")

    head, tail = setup.stages["head"], setup.stages["tail"]
    assert setup.session.draft_length == 7
    assert [word in head for word in ("--layers 0 8", "--stage-count 8 --stage 0")] == [True] * 2
    assert [word in tail for word in ("--layers 62 70", "--stage-count 8 --stage 7", "--draft-length 7")] == [True] * 3


@pytest.mark.model
@pytest.mark.assertion("RINGRUN-6")
@pytest.mark.parametrize(
    ("main", "words"),
    [(ring_run.main, ["run", "--workload", "w.jsonl"]), (ring_session.main, ["setup"])],
    ids=["run", "session-setup"],
)
def test_a_warmed_ring_its_plugin_cuts_no_ring_at_is_refused_in_one_line_before_any_step(
    fake_net, tmp_path, capsys, main, words
):
    """A run, or a session's setup, on a four-box ring of V4 Flash 0731, whose plugin cuts its rings at three stages
    alone: exit 2 with one line naming the model, the counts and what to do, no bundle made and nothing sent to any
    box. A launcher that set it up would warm no stage of the cut the ring starts, so every stage would start with its
    kernels cold and miss the link-open wait."""
    names = ["b1", "b2", "b3", "b4"]
    net = fake_net(names)
    place_dir = net.placed(tmp_path / "vast", model_id=FLASH_0731_ID, ring=names)
    run_dir = tmp_path / "ring"

    status = main([*words, "--place-dir", str(place_dir), "--run-dir", str(run_dir), "--store", STORE], pause_s=0.0)

    refused = (
        f"refused: {FLASH_0731_ID}'s warm-up starts its plugin's ring cuts of 3 stages, not 4; "
        "place the ring at a stage count its plugin cuts"
    )
    out = capsys.readouterr().out
    assert (status, (run_dir / "commit.bundle").exists()) == (2, False)
    assert (out.count("\n"), out.endswith(f" {refused}\n")) == (1, True)
    assert [name for name, home in net.homes.items() if (home / "ring").exists()] == []


@pytest.mark.unit
@pytest.mark.assertion("RINGRUN-6")
@pytest.mark.parametrize(
    ("layers", "stages", "cut"),
    [
        (32, 3, [(0, 11), (11, 22), (22, 32)]),
        (32, 11, [*((start, start + 3) for start in range(0, 30, 3)), (30, 32)]),
        (8, 8, [(layer, layer + 1) for layer in range(8)]),
    ],
    ids=["32-layers-at-3", "32-layers-at-11", "one-layer-each"],
)
def test_a_model_with_no_recorded_cut_is_cut_evenly_the_tail_never_longest(layers, stages, cut):
    """A model whose plugin records no cut for the stage count takes the even cut, by hand: 32 layers at three stages
    are 11, 11 and 10, at eleven ten stages of 3 then the tail's 2, and eight at eight one each. A cut that gave the
    tail the extra layers would put the most layers beside the output head and the drafter, and one that dropped or
    repeated a layer would give a ring the plan refuses."""
    assert [(held.start, held.stop) for held in even_cut(layers, stages)] == cut


@pytest.mark.unit
@pytest.mark.assertion("RINGRUN-4")
@pytest.mark.parametrize(
    ("model_id", "given", "served"),
    [(PRO_0813_ID, None, 5), (MIMO_V26_PRO_RL_ID, None, 7), (FLASH_0731_ID, 3, 3)],
    ids=["pro-own", "mimo-own", "a-k-named"],
)
def test_a_ring_serves_its_models_own_k_unless_the_command_names_one(model_id, given, served):
    """With no --draft-length, a ring serves its model's own K, by hand from each drafter: DSpark's block of 5 on V4
    Pro 0813 and DFlash's block of 8 less its anchor, 7, on MiMo-V2.6-Pro-RL; a K the command names wins. A fixed K of
    3 would time each rate at a K neither ring serves, and MiMo at 8 would be refused by every stage."""
    assert ring_run.served_draft_length(model_id, given) == served


@pytest.mark.model
@pytest.mark.assertion("RINGRUN-4")
def test_a_setup_that_names_no_k_starts_each_stage_at_its_models_own(fake_net, tmp_path):
    """A session set up on V4 Flash 0731's ring with no --draft-length records Flash's own K, DSpark's block of 5, and
    its tail's script starts the stage at it. A setup that kept a fixed K would warm every stage and time every part at
    a K Flash's ring never serves."""
    place_dir = fake_net(list(NAMES)).placed(tmp_path / "vast", model_id=FLASH_0731_ID)
    args = parse_session_arguments(["setup", "--place-dir", str(place_dir), "--run-dir", "s", "--store", STORE])

    _, setup = ring_session.setup_of(args, "c0ffee")

    assert (setup.session.draft_length, "--draft-length 5" in setup.stages["tail"]) == (5, True)


@pytest.mark.model
@pytest.mark.assertion("RINGRUN-4")
def test_a_run_that_names_no_k_starts_its_driver_and_every_stage_at_its_models_own(fake_net, tmp_path):
    """A run on V4 Flash 0731's ring with no --draft-length gives its driver and each stage's script Flash's own K,
    DSpark's block of 5. A run that resolved the K and then gave the scripts the command's K, or a fixed one, would
    warm its stages and time its rate at a K Flash's ring never serves."""
    place_dir = fake_net(list(NAMES)).placed(tmp_path / "vast", model_id=FLASH_0731_ID)
    args = parse_arguments(
        ["run", "--place-dir", str(place_dir), "--run-dir", "r", "--workload", "w", "--store", STORE]
    )

    work = ring_run.work_of(args, ring_run.placed_ring(place_dir), "c0ffee")

    assert ["--draft-length 5" in script for script in (work.driver, *work.stages.values())] == [True] * 4


@pytest.mark.model
@pytest.mark.assertion("RINGRUN-4")
@pytest.mark.parametrize(
    ("main", "words"),
    [(ring_run.main, ["run", "--workload", "w.jsonl"]), (ring_session.main, ["setup"])],
    ids=["run", "session-setup"],
)
def test_a_ring_of_a_model_with_no_k_of_its_own_is_refused_before_any_step_unless_named(
    fake_net, tmp_path, capsys, main, words
):
    """A run, or a session's setup, on Qwen3.5-4B's ring with no --draft-length, a model whose plugin names no K for
    its rings: exit 2 with the line naming the model and the option, no bundle made and nothing sent to any box. A
    launcher that picked a K for it would set every box up to time a rate at a K nobody chose."""
    net = fake_net(list(NAMES))
    place_dir = net.placed(tmp_path / "vast", model_id=QWEN35_4B_ID)
    run_dir = tmp_path / "ring"

    status = main([*words, "--place-dir", str(place_dir), "--run-dir", str(run_dir)], pause_s=0.0)

    assert (status, (run_dir / "commit.bundle").exists()) == (2, False)
    assert f"refused: {QWEN35_4B_ID}'s plugin names no draft length for its rings; give --draft-length K" in (
        capsys.readouterr().out
    )
    assert [name for name, home in net.homes.items() if (home / "ring").exists()] == []
