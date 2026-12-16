"""The kernel warm-up command's refusals (WARM-2, unit lane): `tools/warm-kernels` starts no stage for a run it cannot
warm as a ring would start it. The starts themselves are WARM-2's ring-lane half on the CPU and WARM-1 on a GPU."""

import os
from pathlib import Path

import pytest

from pluralis.engine.plugins.deepseek_v4.config import FLASH_0731_ID
from pluralis.engine.plugins.mimo_v2.config import MIMO_V26_PRO_RL_ID
from pluralis.engine.plugins.qwen3_5.config import QWEN38_27B_ID
from pluralis.testing import warm_up


@pytest.mark.unit
@pytest.mark.assertion("WARM-2")
@pytest.mark.parametrize(
    ("model", "count", "stages", "named"),
    [
        pytest.param(QWEN38_27B_ID, "3", ["0"], "has no warm-up cut", id="qwen-whose-chunk-kernels-wait-for-a-ring"),
        pytest.param("deepseek-v4-tiny", "3", ["0"], "has no warm-up cut", id="a-model-without-a-checkpoint"),
        pytest.param(FLASH_0731_ID, "4", ["0"], "cuts its rings at [3] stages, not 4", id="a-count-with-no-cut"),
        pytest.param(FLASH_0731_ID, "3", ["3"], "has stages 0 to 2, not [3]", id="a-stage-past-the-tail"),
        pytest.param(FLASH_0731_ID, "3", ["-1"], "has stages 0 to 2, not [-1]", id="a-stage-before-the-head"),
        pytest.param(FLASH_0731_ID, "3", ["2", "2"], "name a stage twice", id="a-stage-named-twice"),
    ],
)
def test_a_warm_up_outside_its_cuts_is_refused_before_any_stage_starts(tmp_path, capsys, model, count, stages, named):
    """A model without a warm-up cut (Qwen3.8-27B, whose chunk kernels compile for its ring's prefill chunk, and the
    tiny V4, which pins no checkpoint), V4 Flash at four stages, which its plugin cuts no ring at, a stage outside V4
    Flash's three and a stage named twice each exit 2 naming why, and no stage's record folder is made, so no stage
    started. A warm-up that started a stage of another cut would fill the cache with kernels no ring's stage runs, and
    one that took a negative index for the tail would warm a stage the box does not serve."""
    words = [word for stage in stages for word in ("--stage", stage)]
    place = [str(tmp_path / "checkpoint"), "--record-dir", str(tmp_path / "records"), "--stage-count", count]
    status = warm_up.main([model, *place, *words])
    assert (status, named in capsys.readouterr().out) == (warm_up.EXIT_REFUSED, True)
    assert not (tmp_path / "records").exists()


@pytest.mark.unit
@pytest.mark.assertion("WARM-2")
def test_a_warm_up_of_mimos_tail_is_refused_by_nothing(tmp_path):
    """The tail of MiMo-V2.6-Pro-RL's eight-stage ring, stage 7, a model of another plugin than DeepSeek V4's, is
    refused by nothing, so the command goes on to claim the stage's record folder and start it. A warm-up that held to
    DeepSeek V4's models alone refused every MiMo box's warm-up and failed its ring's setup."""
    place = [str(tmp_path / "checkpoint"), "--record-dir", str(tmp_path / "records"), "--stage-count", "8"]
    assert warm_up.refusal(warm_up.parse_arguments([MIMO_V26_PRO_RL_ID, *place, "--stage", "7"])) is None


@pytest.mark.unit
@pytest.mark.assertion("WARM-2")
@pytest.mark.parametrize(
    "stages", [pytest.param(["2"], id="the-one-stage-named"), pytest.param(["0", "2"], id="the-second-of-two")]
)
def test_a_warm_up_into_a_record_folder_that_exists_is_refused_and_leaves_no_folder_of_its_own(
    tmp_path, capsys, stages
):
    """A stage whose record folder already exists, named alone or after a stage whose folder is new, is refused with
    exit 2 naming that folder, which keeps what it held, and the command leaves no folder of its own. A start into it
    would append to the earlier start's record, whose engine.process.started the warm-up would read as this start's,
    and report a time to ready of nothing; a refusal that kept the first stage's new folder would refuse every later
    run into this record folder."""
    used = tmp_path / "records" / "stage-2"
    used.mkdir(parents=True)
    (used / "events.jsonl").write_text("{}\n", encoding="utf-8")
    words = [word for stage in stages for word in ("--stage", stage)]
    place = [str(tmp_path / "checkpoint"), "--record-dir", str(tmp_path / "records"), "--stage-count", "3"]
    status = warm_up.main([FLASH_0731_ID, *place, *words])
    assert (status, f"{used} already exists" in capsys.readouterr().out) == (warm_up.EXIT_REFUSED, True)
    assert sorted(path.relative_to(tmp_path).as_posix() for path in tmp_path.rglob("*")) == [
        "records",
        "records/stage-2",
        "records/stage-2/events.jsonl",
    ]
    assert (used / "events.jsonl").read_text(encoding="utf-8") == "{}\n"


@pytest.mark.unit
@pytest.mark.assertion("WARM-2")
def test_a_record_folder_another_command_makes_as_this_one_claims_it_refuses_this_one(tmp_path, capsys, monkeypatch):
    """Another command that makes stage 2's record folder and writes its first record line there at the last moment
    before this command makes it, as two commands started at once on one record folder can, refuses this command with
    exit 2, and that record stays as it was. A command that checked the folder was missing and then took it whether it
    existed or not would start a second stage on the other's record, truncating its stderr and mixing two starts'
    events in one file."""
    used = tmp_path / "records" / "stage-2"
    make = Path.mkdir

    def the_other_command_first(
        folder: Path, mode: int = 0o777, parents: bool = False, exist_ok: bool = False
    ) -> None:
        # why: the other command makes its folder with os.makedirs, which this stand-in for Path.mkdir leaves alone
        if folder == used and not used.exists():
            os.makedirs(used)
            (used / "events.jsonl").write_text("{}\n", encoding="utf-8")
        make(folder, mode, parents, exist_ok)

    monkeypatch.setattr(Path, "mkdir", the_other_command_first)
    words = [FLASH_0731_ID, str(tmp_path / "checkpoint"), "--record-dir", str(tmp_path / "records")]
    status = warm_up.main([*words, "--stage-count", "3", "--stage", "2"])
    assert (status, f"{used} already exists" in capsys.readouterr().out) == (warm_up.EXIT_REFUSED, True)
    assert (used / "events.jsonl").read_text(encoding="utf-8") == "{}\n"
