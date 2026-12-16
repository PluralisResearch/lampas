"""The gpu lane's operator command holds a checkpoint run's GPU to the largest stage and the headroom measured for its
card and the model, or rents for a measuring run that names the headroom its stages are capped at, of a model whose
checkpoint step measures, on a commit whose registry holds that test, and passes a measuring run only when its
checkpoint record holds every stage's excess (HEADROOM-2). The runs go against the stand-in for vast CLI 1.5.1 that
`conftest.py` makes. Every expected value is written by hand.
"""

import json
import subprocess
import time
from pathlib import Path

import pytest

from pluralis.cli.box import Box
from pluralis.cli.provision import Rental
from pluralis.cli.rental import PreconditionError
from pluralis.engine.plugins.deepseek_v4.config import FLASH_0731_ID
from pluralis.engine.plugins.qwen3_5.config import QWEN38_27B_ID
from pluralis.testing import checkpoint_run, gpu_run

# why: these tests rent on vast, since GCP is the default provider
ERFAN_ON_VAST = ("--provider", "vast", "--owner", "erfan")

LABEL = "erfan-gpu-lane-a9c54f0e"
COMMIT = "63d61b8a3e21327c94e79d3a9c80c49682c58660"
PRO_6000 = "RTX PRO 6000 S"
# why: a measuring run, which caps each stage at the headroom it names, here 2 GiB beyond its weights and state
MEASURING = ("--measure-headroom-gib", "2")
FLASH_RUN = ("--checkpoint", FLASH_0731_ID, "--disk-gb", "235", "--gpu", PRO_6000)
# why: the record the provider shows for a box whose image loaded and whose container never started; its failed
# destroy stops a run that rents there
NEVER_STARTED: dict[str, object] = {
    "id": 58020251,
    "label": LABEL,
    "actual_status": "created",
    "intended_status": "stopped",
    "status_msg": "Successfully loaded nvidia/cuda:13.0.3-devel-ubuntu24.04",
    "destroy_fails": 1,
}
# why: the registry of a commit whose checkpoint step measures V4 Flash's headroom, as gpu-run reads it from the commit
MEASURING_REGISTRY = '[[assertion]]\nid = "MEM-1"\nclause = "V4 Flash\'s real stages run capped"\nlanes = ["gpu"]\n'


@pytest.fixture
def pro_6000_offer(offer: dict[str, object]) -> dict[str, object]:
    """An RTX PRO 6000 host at the prices of the V4 Flash run's box, 1.4694 USD an hour with 250 GB of disk and 0.0026
    USD a downloaded GB, whose 97,887 MiB hold V4 Flash's largest stage."""
    return offer | {
        "id": 55977084,
        "machine_id": 144965,
        "host_id": 638374,
        "gpu_name": PRO_6000,
        "gpu_ram": 97887,
        "dph_total": 1.4694444444444446,
        "inet_down_cost": 0.0026041666666666665,
    }


@pytest.fixture
def measuring_commit(repository: Path) -> Path:
    """The repository's one commit, which holds no registry, and at HEAD a second whose registry holds V4 Flash's
    memory test for the gpu lane."""
    (repository / "contracts").mkdir()
    (repository / "contracts" / "assertions.toml").write_text(MEASURING_REGISTRY, encoding="utf-8")
    git = ("git", "-C", str(repository), "-c", "user.name=Test", "-c", "user.email=test@example.invalid")
    for step in (("add", "contracts"), ("commit", "-q", "-m", "measure")):
        subprocess.run((*git, *step), capture_output=True, check=True)
    return repository


def run_line(cli: Path, run_dir: Path, *flags: str) -> list[str]:
    """A run's command line under a 2 USD ceiling for one hour, with the stand-in in `cli` and `flags` added."""
    run = ["run", *ERFAN_ON_VAST, "--max-usd", "2.0", "--hours", "1.0", "--run-dir", str(run_dir)]
    return [*run, "--vastai", str(cli / "vastai"), *flags]


def calls(cli: Path, *command: str) -> list[list[str]]:
    """The words of each call the stand-in in `cli` served that start with `command`, in order."""
    log = cli / "calls.jsonl"
    served = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()] if log.is_file() else []
    return [words for words in served if words[: len(command)] == list(command)]


def recorded_measurement(run_dir: Path) -> object:
    """The model and the measuring headroom a run's record keeps, which attach reads back, or None when the run wrote
    no record."""
    path = run_dir / "rental.json"
    if not path.is_file():
        return None
    record = json.loads(path.read_text(encoding="utf-8"))
    return record.get("checkpoint"), record.get("measure_headroom_bytes")


def flash_rental(run_dir: Path, measuring: int | None, *, left_s: float = 60.0) -> Rental:
    """A created rental of a V4 Flash checkpoint run in `run_dir`, a measuring one of `measuring` bytes unless that is
    None, whose deadline is `left_s` from now."""
    run_dir.mkdir()
    now = time.monotonic()
    return Rental(
        instance_id=58020251,
        label=LABEL,
        commit=COMMIT,
        run_dir=run_dir,
        usd_per_hour=1.4694,
        usd_per_download_gb=0.0026,
        download_gb=170.0,
        max_usd=2.0,
        created=now,
        deadline=now + left_s,
        public_key=f"ssh-ed25519 AAAAC3NzaC1lZDI1NTE5 {LABEL}",
        checkpoint=FLASH_0731_ID,
        measure_headroom_bytes=measuring,
    )


@pytest.mark.model
@pytest.mark.assertion("HEADROOM-2")
@pytest.mark.usefixtures("measuring_commit", "no_vast_cli_on_path")
@pytest.mark.parametrize(
    ("flags", "named"),
    [
        pytest.param(
            (*FLASH_RUN[:-1], "RTX 4090"),
            f"{FLASH_0731_ID} on NVIDIA GeForce RTX 4090",
            id="a-card-no-run-measured-for-v4-flash",
        ),
        pytest.param((*FLASH_RUN[:-1], "RTX 5090"), "'RTX 5090'", id="a-gpu-of-no-known-card"),
        pytest.param(MEASURING, "--checkpoint", id="a-measuring-run-of-no-checkpoint"),
    ],
)
def test_a_run_whose_gpu_has_no_measured_headroom_is_refused_before_the_provider_is_asked(
    tmp_path, capsys, stand_in, offer, pro_6000_offer, flags, named
):
    """A V4 Flash checkpoint run on the RTX 4090, a card a run measured for Qwen3.8-27B and none for V4 Flash, and one
    on the RTX 5090, a GPU name gpu-run knows no card for, are refused with exit 2 before any call reaches the
    provider, naming what has no measurement; so is a measuring run that names no checkpoint, whose stages there are
    none to cap. A run that sized the box from a default headroom, or from another model's on the same card, would
    rent a card no run showed holds the stage, and pay for the box and the download before finding out."""
    cli = stand_in(tmp_path / "cli", [], offers=[offer, pro_6000_offer], created=NEVER_STARTED).folder

    exit_status = gpu_run.main(run_line(cli, tmp_path / "run", *flags))

    assert (exit_status, calls(cli)) == (2, [])
    assert named in capsys.readouterr().out


@pytest.mark.model
@pytest.mark.assertion("HEADROOM-2")
@pytest.mark.usefixtures("measuring_commit", "no_vast_cli_on_path")
@pytest.mark.parametrize(
    ("gib", "created", "recorded"),
    [
        pytest.param("30.5", True, (FLASH_0731_ID, 32_749_125_632), id="30-5-gib-within-the-97887-mib"),
        pytest.param("30.75", False, None, id="30-75-gib-past-it-by-the-state-and-the-margin"),
    ],
)
def test_a_measuring_run_rents_a_gpu_that_holds_the_largest_stage_its_headroom_and_the_margin(
    tmp_path, stand_in, pro_6000_offer, gib, created, recorded
):
    """A V4 Flash measuring run rents the RTX PRO 6000 offer of 97,887 MiB (102,641,958,912 bytes) only while it holds
    the tail with the two sessions its step's turn holds, 68,409,813,080 bytes of weights by the plugin's declaration
    with each `wo_a` in bf16, 67,108,864 of vLLM's rotary table, 12,075,008 of its layers' scales in DeepGEMM's layout
    and 997,459,472 of state, each session's slot 498,729,736 at the served 262,144 positions with the attention state
    in fp8 and its rings and buffers at the 32-row prompt chunk, the run's headroom and the 300,000,000-byte drift
    margin: at 30.5 GiB (32,749,125,632 bytes) they come to 102,535,582,056 and the box is created, its record keeping
    the model and the headroom the lane caps each stage at, which attach reads back; at 30.75 GiB (33,017,561,088) they
    come to 102,804,017,512 and nothing is, though without the state (101,806,558,040) or without the margin
    (102,504,017,512) they would fit. A floor
    without the state or the margin rents a card the run's own check then holds the stage past; one without the run's
    headroom rents a card that leaves the stages no room to be capped in."""
    cli = stand_in(tmp_path / "cli", [], offers=[pro_6000_offer], created=NEVER_STARTED).folder
    run_dir = tmp_path / "run"

    gpu_run.main(run_line(cli, run_dir, *FLASH_RUN, "--measure-headroom-gib", gib))

    assert (bool(calls(cli, "create", "instance")), recorded_measurement(run_dir)) == (created, recorded)


@pytest.mark.model
@pytest.mark.assertion("HEADROOM-2")
@pytest.mark.parametrize(
    ("headroom", "addopts"),
    [
        pytest.param(33_554_432_000, "PYTEST_ADDOPTS=--measure-headroom-bytes=33554432000 ", id="a-measuring-run"),
        pytest.param(None, "", id="a-run-held-to-the-measured-headroom"),
    ],
)
def test_the_lane_of_a_measuring_run_caps_its_stages_at_the_runs_headroom(tmp_path, headroom, addopts):
    """The script written for the box runs the lane with the measuring run's headroom in bytes for its pytest steps,
    through PYTEST_ADDOPTS, so the checkpoint step's memory tests cap each stage at it; a run held to the measured
    headroom passes none, so they read its card's row. The rental's deadline has passed, so the script is written and
    nothing is sent. A lane without it would refuse every stage of a card no run measured, after the box and the
    download were paid for."""
    rental = flash_rental(tmp_path / "run", headroom, left_s=-1.0)

    gpu_run.run_on_box(Box(host="127.0.0.1", port=22, run_dir=rental.run_dir), rental)

    script = (rental.run_dir / "box.sh").read_text(encoding="utf-8")
    (lane_line,) = [line.strip() for line in script.splitlines() if "tools/check gpu" in line]
    assert lane_line.startswith(f"{addopts}tools/check gpu ")


@pytest.mark.model
@pytest.mark.assertion("HEADROOM-2")
@pytest.mark.usefixtures("measuring_commit", "no_vast_cli_on_path")
def test_a_measuring_run_of_a_commit_whose_step_measures_nothing_is_refused_before_the_provider_is_asked(
    tmp_path, capsys, stand_in, pro_6000_offer
):
    """A V4 Flash measuring run that ships a commit whose registry holds no MEM-1, V4 Flash's memory test, as the
    commits did before its step measured, is refused with exit 2 before any call reaches the provider, naming the
    commit and the clause. gpu-run reads the commit's registry as data and runs none of its code; a run that rented
    would have paid for a box whose step caps and records nothing."""
    cli = stand_in(tmp_path / "cli", [], offers=[pro_6000_offer], created=NEVER_STARTED).folder

    exit_status = gpu_run.main(run_line(cli, tmp_path / "run", "--commit", "HEAD~1", *FLASH_RUN, *MEASURING))

    assert (exit_status, calls(cli)) == (2, [])
    assert "registers no MEM-1" in capsys.readouterr().out


@pytest.mark.model
@pytest.mark.assertion("HEADROOM-2")
@pytest.mark.usefixtures("repository", "no_vast_cli_on_path")
def test_a_qwen_run_rents_an_rtx_4090_that_holds_its_tail_session_and_the_cards_headroom(tmp_path, stand_in, offer):
    """A Qwen3.8-27B checkpoint run on the RTX 4090, the card a run measured for it, passes over a cheaper RTX 4090
    offer of 21,511 MiB and rents the one of 21,512 MiB, the least memory that holds the default cut's tail with its
    session and the card's measured headroom, 22,556,561,408 bytes by hand (and stops at the stand-in's failed
    destroy). A floor of the tail's weights and the headroom alone, 22,149,165,056 bytes, rents the cheaper card, whose
    stage QMEM-1 then holds past its budget."""
    # why: two RTX 4090 hosts priced as the recorded RTX 5090 host's offer, the cheaper one 643,072 bytes short of
    # what the run needs on the card: its tail with one session, 20,030,054,080 bytes, and the RTX 4090's headroom,
    # 2,526,507,328, 22,556,561,408 in all, which 21,512 MiB (22,556,966,912 bytes) holds and 21,511 MiB does not
    short = offer | {"id": 52190820, "host_id": 406327, "gpu_name": "RTX 4090", "gpu_ram": 21511, "dph_total": 0.40}
    enough = offer | {"id": 52190821, "host_id": 406328, "gpu_name": "RTX 4090", "gpu_ram": 21512, "dph_total": 0.47}
    cli = stand_in(tmp_path / "cli", [], offers=[short, enough], created=NEVER_STARTED).folder
    run_dir = tmp_path / "run"

    gpu_run.main(run_line(cli, run_dir, "--checkpoint", QWEN38_27B_ID, "--disk-gb", "124", "--gpu", "RTX 4090"))

    assert json.loads((run_dir / "rental.json").read_text(encoding="utf-8"))["offer"] == enough["id"]


def checkpoint_record(*stages: str) -> str:
    """A V4 Flash run's checkpoint record holding a MEM-1 record with an excess for each of `stages`."""
    excess = "{&quot;excess&quot;: 3300249152}"
    listed = "".join(f'<property name="mem-1[{stage}]" value="{excess}" />' for stage in stages)
    return f"<testsuites><testsuite><properties>{listed}</properties></testsuite></testsuites>"


# why: a V4 Flash run's checkpoint record with each stage's MEM-1 record, or without any
MEASURED_RECORD = checkpoint_record("stage-0", "stage-1", "stage-2")
UNMEASURED_RECORD = checkpoint_record()


@pytest.mark.model
@pytest.mark.assertion("HEADROOM-2")
@pytest.mark.parametrize(
    ("measure", "record", "verdict"),
    [
        pytest.param(2 * 2**30, MEASURED_RECORD, [], id="a-measuring-run-that-measured-every-stage"),
        pytest.param(
            2 * 2**30, UNMEASURED_RECORD, ["MEM-1's excess for 0 of"], id="a-measuring-run-that-measured-none"
        ),
        pytest.param(
            2 * 2**30,
            checkpoint_record("stage-0", "stage-1", "stage-99"),
            ["MEM-1's excess for 2 of", "no stage of the run's cut"],
            id="a-stage-outside-the-cut-in-the-tails-place",
        ),
        pytest.param(
            2 * 2**30,
            checkpoint_record("stage-0", "stage-1", "stage-2", "stage-3"),
            ["no stage of the run's cut"],
            id="every-stage-and-one-outside-the-cut",
        ),
        pytest.param(None, UNMEASURED_RECORD, [], id="a-run-held-to-the-measured-headroom"),
    ],
)
def test_a_measuring_run_passes_only_when_its_results_record_every_stages_excess(tmp_path, measure, record, verdict):
    """A V4 Flash measuring run whose lane passed on its commit passes only when its checkpoint step recorded MEM-1's
    excess for each of the three stages, and none of a stage outside V4 Flash's cut; one that recorded none, as a
    commit whose step does not measure records, does not pass, whatever its tests reported, nor does one with a fourth
    stage's record or another stage's in the tail's place, and a run held to the measured headroom needs no such
    record. A verdict that counted the records passed three of them whichever stages they named, and one that read the
    lane's pass alone would report a run that measured nothing as the measurement a card's row takes."""
    rental = flash_rental(tmp_path / "run", measure)
    results = rental.run_dir / "results"
    results.mkdir()
    lane = {"status": "pass", "reason": "", "git": {"head": COMMIT, "dirty": False}}
    (results / "gpu.json").write_text(json.dumps(lane), encoding="utf-8")
    (results / "gpu-lane.log").write_text(f"GPU COMMIT {COMMIT}\n", encoding="utf-8")
    (results / "gpu-checkpoint.xml").write_text(record, encoding="utf-8")

    problems = gpu_run.result_problems(rental)

    assert len(problems) == len(verdict)
    assert all(words in problem for words, problem in zip(verdict, problems, strict=True))


@pytest.mark.unit
@pytest.mark.assertion("HEADROOM-2")
def test_a_measuring_run_of_a_model_whose_step_measures_nothing_is_refused_by_name():
    """A measuring run of a model whose checkpoint step has no memory test, the tiny V4 here, is refused before
    anything is rented, naming the model and the models a measuring run serves. One that rented would run a step
    that caps and records nothing, and its exit status would pass for a measurement."""
    with pytest.raises(PreconditionError, match="deepseek-v4-tiny's checkpoint step has no memory test"):
        checkpoint_run.checked_headroom("deepseek-v4-tiny", 2 * 2**30, COMMIT)


@pytest.mark.model
@pytest.mark.assertion("HEADROOM-2")
@pytest.mark.usefixtures("measuring_commit", "no_vast_cli_on_path")
@pytest.mark.parametrize("value", ["0", "-1", "nan", "inf", "1e308"])
def test_a_measuring_headroom_that_is_not_a_finite_size_above_zero_is_refused_at_parse(
    tmp_path, stand_in, pro_6000_offer, value
):
    """A measuring run whose --measure-headroom-gib is zero, below zero, NaN, infinite, or finite but of more bytes
    than a float holds (1e308 GiB is about 1.07e317 bytes, past the largest float, 1.8e308) is refused at its command
    line with exit 2, before any call reaches the provider and before a record is written. At zero the cap leaves no
    room for the CUDA context, so every stage is refused on a box already paid for; below zero the cap falls under the
    stage's own weights; at 1e308 the conversion to bytes overflowed and the command crashed instead of refusing."""
    cli = stand_in(tmp_path / "cli", [], offers=[pro_6000_offer], created=NEVER_STARTED).folder
    run_dir = tmp_path / "run"

    with pytest.raises(SystemExit, match=r"^2$"):
        gpu_run.main(run_line(cli, run_dir, *FLASH_RUN, "--measure-headroom-gib", value))

    assert calls(cli) == []
    assert not (run_dir / "rental.json").exists()
