"""A box that runs the gpu lane gets a CPU with avx512_bf16: the table of CPU families the offer rule reads and the
rule itself (RENTAL-25), and the box's own /proc/cpuinfo, whose box is destroyed and replaced by the next offer when it
lacks the flag (RENTAL-26).

The CPU names are vast's own `cpu_name` values from our search records, written as vast writes them, with its
registered and trade mark signs and trailing spaces, and one model name as a box's /proc/cpuinfo writes it. Each
expected answer comes from Intel's and AMD's documentation as `cpu_families.toml` cites it, and six of them, with the
two CPUs of `data/cpuinfo/`, also from a recorded `lscpu` on our own vast boxes, all seventeen of which the table
answers as their flags do. `data/cpuinfo/` holds two such recorded CPUs, an AMD EPYC 9354P and an Intel Core
i5-13600KF, as /proc/cpuinfo writes them, two stanzas of the recorded model name and flags each. The boxes run against
the stand-in vast CLI of `conftest.py`; the box over ssh is a stand-in too, since a rented box can't run here, but it
runs the check's own command with bash, sed and grep against the recorded /proc/cpuinfo of each box in turn. Every
expected value is written by hand.
"""

import json
import os
import shutil
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Final

import pytest

from pluralis.cli.box import Box
from pluralis.cli.cpu_families import has_bf16
from pluralis.cli.deadline import Deadline
from pluralis.cli.provision import Order, Rental, commit_of, offer_rule
from pluralis.cli.rental import OfferRefusal, choose
from pluralis.testing import devbox, gpu_run
from pluralis.testing.lane_cpu import BoxCpu, Unfit, box_cpu
from pluralis.testing.renters import VastRenter
from pluralis.testing.renting import rented_exit

CPUINFO: Final = Path(__file__).with_name("data") / "cpuinfo"
EPYC_9354P: Final = "AMD EPYC 9354P 32-Core Processor"
CORE_13600KF: Final = "13th Gen Intel(R) Core(TM) i5-13600KF"
INSTANCE_ID: Final = 58020251
# why: the welcome vast's sshd writes on every call, which the box's output holds before the check's own line
VAST_BANNER: Final = "Welcome to vast.ai. If authentication fails, try again after a few seconds.\nHave fun!\n"
# why: the record the provider shows for a box that runs, with a direct ssh port, whatever offer made it
RUNNING: Final[dict[str, object]] = {
    "id": INSTANCE_ID,
    "actual_status": "running",
    "intended_status": "running",
    "status_msg": "Successfully loaded nvidia/cuda:13.0.3-devel-ubuntu24.04",
    "public_ipaddr": "127.0.0.1",
    "ports": {"22/tcp": [{"HostPort": "2222"}]},
}
# why: offers of the recorded RTX 5090 on hosts of their own: the cheapest on a Zen 3 EPYC, which the rule refuses by
# name, then three AMD engineering samples, which no family covers, so only their boxes can say
OFFERS: Final[tuple[dict[str, object], ...]] = (
    {"id": 61000001, "host_id": 511001, "dph_total": 0.30, "cpu_name": "AMD EPYC 7663 56-Core Processor"},
    {"id": 61000002, "host_id": 511002, "dph_total": 0.40, "cpu_name": "AMD Eng Sample: 100-000000894-04"},
    {"id": 61000003, "host_id": 511003, "dph_total": 0.41, "cpu_name": "AMD Eng Sample: 100-000000897-03"},
    {"id": 61000004, "host_id": 511004, "dph_total": 0.42, "cpu_name": "AMD Eng Sample: 100-000001535-05"},
)
# why: the labels each command gives its box, `keep` a dev box's and `run` a lane run's
LABELS: Final = {"keep": "erfan-gpu-dev-1a2b3c4d", "run": "erfan-gpu-lane-1a2b3c4d"}
THREE_UNFIT: Final = [(61000002, CORE_13600KF), (61000003, CORE_13600KF), (61000004, CORE_13600KF)]


@pytest.mark.unit
@pytest.mark.assertion("RENTAL-25")
@pytest.mark.parametrize(
    ("cpu_name", "bf16"),
    [
        pytest.param("AMD EPYC 7663 56-Core Processor", False, id="epyc-7663-zen-3"),
        pytest.param("AMD EPYC 7B13 64-Core Processor", False, id="epyc-7b13-zen-3-custom"),
        pytest.param("AMD EPYC 7742 64-Core Processor", False, id="epyc-7742-zen-2"),
        pytest.param("AMD EPYC 9654 96-Core Processor", True, id="epyc-9654-zen-4"),
        pytest.param("AMD EPYC 9V33X 96-Core Processor", True, id="epyc-9v33x-zen-4-custom"),
        pytest.param("AMD EPYC 9B45", True, id="epyc-9b45-zen-5"),
        pytest.param("AMD EPYC 4564P 16-Core Processor", True, id="epyc-4564p-zen-4"),
        pytest.param("AMD Ryzen 9 9950X 16-Core Processor", True, id="ryzen-9950x-zen-5"),
        pytest.param("AMD Ryzen 7 7800X3D 8-Core Processor", True, id="ryzen-7800x3d-zen-4"),
        pytest.param("AMD Ryzen 9 7945HX with Radeon Graphics", True, id="ryzen-7945hx-zen-4"),
        pytest.param("AMD Ryzen 9 5950X 16-Core Processor", False, id="ryzen-5950x-zen-3"),
        pytest.param("AMD Ryzen Threadripper 7960X 24-Cores", True, id="threadripper-7960x-zen-4"),
        pytest.param("AMD Ryzen Threadripper PRO 5975WX 32-Cores", False, id="threadripper-5975wx-zen-3"),
        pytest.param("Xeon® Platinum 8480+", True, id="xeon-8480-sapphire-rapids"),
        pytest.param("XEON® PLATINUM 8568Y+", True, id="xeon-8568y-emerald-rapids-in-capitals"),
        pytest.param("Xeon® Gold 5418Y", True, id="xeon-5418y-sapphire-rapids"),
        pytest.param("Xeon® w7-3565X", True, id="xeon-w7-3565x-sapphire-rapids"),
        pytest.param("Xeon® 6767P", True, id="xeon-6767p-granite-rapids"),
        pytest.param("Xeon® 6710E", False, id="xeon-6710e-sierra-forest"),
        pytest.param("Xeon® Gold 6342 ", False, id="xeon-6342-ice-lake"),
        pytest.param("Xeon® Platinum 8273CL ", False, id="xeon-8273cl-cascade-lake"),
        pytest.param("Xeon® W-2275 ", False, id="xeon-w-2275-cascade-lake"),
        pytest.param("Xeon® E5-2686 v4 ", False, id="xeon-e5-broadwell"),
        pytest.param("13th Gen Core™ i9-13900KF", False, id="core-13900kf"),
        pytest.param("Core™ Ultra 9 285K", False, id="core-ultra-285k"),
        pytest.param("Intel(R) Xeon(R) Platinum 8559C", True, id="box-model-name-emerald-rapids"),
        pytest.param("AMD Eng Sample: 100-000000894-04", None, id="engineering-sample"),
        pytest.param("QEMU Virtual version 2.5+", None, id="virtual-cpu"),
        pytest.param("", None, id="no-name"),
    ],
)
def test_a_cpu_name_says_whether_its_family_has_avx512_bf16(cpu_name, bf16):
    """A CPU name maps to whether its family's cores have avx512_bf16, or to None for a name no family covers. Zen 3
    and earlier and Intel's parts before Cooper Lake and Sapphire Rapids lack it, Ice Lake included, and Zen 4, Zen 5,
    Sapphire, Emerald and Granite Rapids have it. A table that took Ice Lake for a Sapphire Rapids, or an EPYC 7xx3 for
    a 9xx4, would rent a box whose lane runs out its time; one that refused a 9B45 would turn away the fastest box."""
    assert has_bf16(cpu_name) is bf16


@pytest.mark.unit
@pytest.mark.assertion("RENTAL-25")
@pytest.mark.parametrize(
    ("cpu_bf16", "offers", "chosen", "refused"),
    [
        pytest.param(
            True,
            [
                (1, 0.30, "AMD EPYC 7663 56-Core Processor"),
                (2, 0.40, ""),
                (3, 0.45, "AMD EPYC 9654 96-Core Processor"),
            ],
            3,
            {OfferRefusal.CPU: 1},
            id="lane-takes-a-known-bf16-family-over-a-cheaper-unknown",
        ),
        pytest.param(
            True,
            [(1, 0.30, "AMD EPYC 7663 56-Core Processor"), (2, 0.40, "AMD Eng Sample: 100-000000894-04")],
            2,
            {OfferRefusal.CPU: 1},
            id="lane-takes-an-unknown-name-when-no-known-family-passes",
        ),
        pytest.param(
            False,
            [(1, 0.30, "AMD EPYC 7663 56-Core Processor"), (3, 0.45, "AMD EPYC 9654 96-Core Processor")],
            1,
            {},
            id="kernel-box-takes-the-cheapest-whatever-its-cpu",
        ),
    ],
)
def test_a_lane_rule_refuses_a_cpu_without_bf16_and_ranks_one_with_it_first(offer, cpu_bf16, offers, chosen, refused):
    """A lane's rule passes over an offer whose CPU family lacks avx512_bf16 and rents one whose family has it before
    a cheaper offer whose name no family covers; with nothing known to have it, the unknown name is rented, since its
    box can still prove it. A kernel box's rule rents the cheapest, as before. A rule that ranked by price alone
    rented the Zen 3 EPYC whose CPU arm took 151.7 s for one case."""
    rule = offer_rule(
        ["RTX 5090"],
        1.0,
        Deadline.after(1.0),
        disk_gb=64,
        download_gb=10.0,
        min_gpu_bytes={},
        cpu_bf16=cpu_bf16,
    )
    records = [offer | {"id": n, "host_id": 500000 + n, "dph_total": usd, "cpu_name": cpu} for n, usd, cpu in offers]

    choice = choose(records, rule)

    assert (choice.offer and choice.offer.offer_id, dict(choice.refused)) == (chosen, refused)


@pytest.mark.model
@pytest.mark.assertion("RENTAL-26")
@pytest.mark.parametrize(
    ("recorded", "banner", "expected"),
    [
        pytest.param("epyc-9354p.txt", False, BoxCpu(model=EPYC_9354P, bf16=True, status=0), id="zen-4-has-it"),
        pytest.param(
            "core-i5-13600kf.txt", True, BoxCpu(model=CORE_13600KF, bf16=False, status=1), id="raptor-lake-lacks-it"
        ),
        pytest.param("missing.txt", False, BoxCpu(model="", bf16=None, status=2), id="no-cpuinfo-no-answer"),
    ],
)
def test_the_box_says_its_cpu_and_whether_its_flags_list_avx512_bf16(tmp_path, box_home, recorded, banner, expected):
    """The box's check reads its own /proc/cpuinfo, here a recorded one: its first model name, past vast's welcome,
    and whether the flags list avx512_bf16 as a whole word, which a Zen 4 EPYC's do and a Raptor Lake Core's don't
    (it lists avx_vnni, a near name); a file it cannot read is no answer. A check that took the offer's name on trust,
    or matched a flag by its prefix, would set up a box whose lane runs out its time."""
    if banner:
        (box_home / "banner").write_text(VAST_BANNER, encoding="utf-8")
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    box = Box(host="127.0.0.1", port=2222, run_dir=run_dir)

    seen = box_cpu(box, run_dir / "cpu.txt", timeout_s=30.0, cpuinfo=str(CPUINFO / recorded))

    assert seen == expected


@pytest.mark.model
@pytest.mark.assertion("RENTAL-26")
def test_a_boxs_model_name_reaches_no_line_as_a_terminal_control(tmp_path, box_home):
    """The box writes its own /proc/cpuinfo, so the model name it gives reaches the operator's terminal and the record
    only as printable text and at most 96 characters: an escape that would clear the screen shows as ?, and a name past
    the limit is cut. A box's text taken raw could rewrite the lines the operator reads before a destroy."""
    cpuinfo = tmp_path / "cpuinfo"
    cpuinfo.write_text(
        "model name\t: AMD EPYC \x1b[2J" + "x" * 200 + "\nflags\t\t: fpu avx512_bf16\n", encoding="utf-8"
    )
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    box = Box(host="127.0.0.1", port=2222, run_dir=run_dir)

    seen = box_cpu(box, run_dir / "cpu.txt", timeout_s=30.0, cpuinfo=str(cpuinfo))

    assert seen == BoxCpu(model="AMD EPYC ?[2J" + "x" * 83, bf16=True, status=0)


# why: the rented box over ssh and scp, which can't run here. ssh prints the guard's log to a command that reads it,
# runs the CPU check's own command with bash against the next recorded /proc/cpuinfo that `cpus` names, one a box,
# finds a polled script ended with status 0, and answers anything else with status 0; scp copies nothing
CPU_BOX_SSH = """#!@PYTHON@
import subprocess
import sys
from pathlib import Path

here = Path(__file__).parent
command = sys.argv[-1]
if "deadline-guard.log" in command:
    print((here / "guard.log").read_text(), end="")
elif "/proc/cpuinfo" in command:
    names = (here / "cpus").read_text().split()
    (here / "cpus").write_text(" ".join(names[1:]))
    sys.exit(subprocess.run(["bash", "-c", command.replace("/proc/cpuinfo", str(here / names[0]))]).returncode)
elif ".status" in command:
    print("poll: 0 0")
"""
CPU_BOX_SCP = "#!@PYTHON@\n"


@pytest.fixture
def cpu_box(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The box stand-in's folder, first on PATH, holding the recorded /proc/cpuinfo files; the test writes the
    guard's log into `guard.log` and the files its boxes show, one a box in turn, into `cpus`."""
    folder = tmp_path / "box"
    folder.mkdir()
    for name, text in (("ssh", CPU_BOX_SSH), ("scp", CPU_BOX_SCP)):
        (folder / name).write_text(text.replace("@PYTHON@", sys.executable), encoding="utf-8")
        (folder / name).chmod(0o755)
    for recorded in CPUINFO.iterdir():
        shutil.copy(recorded, folder / recorded.name)
    monkeypatch.setenv("PATH", os.pathsep.join((str(folder), os.environ.get("PATH", ""))))
    return folder


def boxes_used(command: str, renter: VastRenter, deadline: Deadline) -> Callable[[Rental], int | Unfit]:
    """What `command` does with each box the renter creates, as the command composes it, with the waits cut short."""
    if command == "keep":
        return lambda rental: devbox.settle(
            renter, rental, deadline.utc, ssh_wait_s=30.0, guard_wait_s=0.2, pause_s=0.0
        )
    return lambda rental: gpu_run.teardown_after_run(renter, rental, pause_s=0.0, guard_wait_s=0.2)


@pytest.mark.model
@pytest.mark.assertion("RENTAL-26")
@pytest.mark.usefixtures("repository", "no_vast_cli_on_path")
@pytest.mark.parametrize(
    ("boxes", "outcome"),
    [
        pytest.param(
            ("keep", "core-i5-13600kf.txt epyc-9354p.txt", {}),
            (
                0,
                [61000002, 61000003],
                [INSTANCE_ID],
                [(61000002, CORE_13600KF)],
                (
                    f"refused: box erfan-gpu-dev-1a2b3c4d has no avx512_bf16 ({CORE_13600KF}); "
                    "trying offer 61000003 on host 511003, try 2 of 3"
                ),
            ),
            id="keep-replaces-a-box-without-it-and-keeps-the-next",
        ),
        pytest.param(
            ("keep", "core-i5-13600kf.txt core-i5-13600kf.txt core-i5-13600kf.txt", {}),
            (1, [61000002, 61000003, 61000004], [], THREE_UNFIT, "failed: 3 offers (61000002, 61000003, 61000004)"),
            id="keep-stops-after-three-boxes-without-it",
        ),
        pytest.param(
            ("run", "core-i5-13600kf.txt core-i5-13600kf.txt core-i5-13600kf.txt", {}),
            (1, [61000002, 61000003, 61000004], [], THREE_UNFIT, "failed: 3 offers (61000002, 61000003, 61000004)"),
            id="run-stops-after-three-boxes-without-it",
        ),
        pytest.param(
            ("keep", "core-i5-13600kf.txt missing.txt", {}),
            (1, [61000002, 61000003], [], [(61000002, CORE_13600KF)], "did not say whether its CPU"),
            id="a-box-that-gives-no-answer-ends-the-tries",
        ),
        pytest.param(
            ("keep", "core-i5-13600kf.txt epyc-9354p.txt", {"destroy_fails": 99}),
            (3, [61000002], [INSTANCE_ID], [], f"left: box {LABELS['keep']}"),
            id="keep-rents-no-other-box-beside-an-unfit-one-it-could-not-destroy",
        ),
        pytest.param(
            ("run", "core-i5-13600kf.txt epyc-9354p.txt", {"destroy_fails": 99}),
            (3, [61000002], [INSTANCE_ID], [], f"left: box {LABELS['run']}"),
            id="run-rents-no-other-box-beside-an-unfit-one-it-could-not-destroy",
        ),
        pytest.param(
            ("keep", "core-i5-13600kf.txt epyc-9354p.txt", {"destroy_stops": True}),
            (1, [61000002], [], [(61000002, CORE_13600KF)], f"failed: a stop came while box {LABELS['keep']} was"),
            id="keep-ends-on-a-stop-during-an-unfit-boxs-destroy",
        ),
        pytest.param(
            ("run", "core-i5-13600kf.txt epyc-9354p.txt", {"destroy_stops": True}),
            (1, [61000002], [], [(61000002, CORE_13600KF)], f"failed: a stop came while box {LABELS['run']} was"),
            id="run-ends-on-a-stop-during-an-unfit-boxs-destroy",
        ),
    ],
)
def test_a_box_without_avx512_bf16_is_destroyed_and_the_next_offer_rented(
    tmp_path, capsys, stand_in, offer, cpu_box, boxes, outcome
):
    """A lane rental's box whose own /proc/cpuinfo lacks avx512_bf16 is destroyed after its label is read back and the
    next offer on another host is rented, in the tries a refused create counts against, so the third box is the last; a
    box that has it goes on to its setup, and one that gives no answer is destroyed and ends the tries, since its fault
    is not its CPU's. An unfit box whose destroy fails is left with exit 3 and no other is rented beside it, and an
    operator's stop that lands during an unfit box's destroy ends the tries there. The Zen 3 offer, the cheapest, is
    never created. The outcome is the exit status, the offers created in order, the instances still listed, the unfit
    boxes the record keeps with the CPU each gave, and a line said, by the command, the recorded /proc/cpuinfo of each
    box in turn and the stand-in's faults. A box that lacked the flag ran the lane's CPU arm at 151.7 s a case, past
    the lane's limits; a replacement that ran past three tries, kept a box it could not read, rented beside a box that
    may still bill, or went on past an operator's stop would bill for boxes no one used."""
    command, cpus, faults = boxes
    cli = stand_in(tmp_path / "cli", [], offers=[offer | each for each in OFFERS], created=RUNNING | faults)
    deadline = Deadline.at(time.time() + 3600.0, 1.0)
    label = LABELS[command]
    armed = f"2026-11-13T04:00:00Z armed: instance {INSTANCE_ID} labelled {label} destroys itself at {deadline.utc}"
    (cpu_box / "guard.log").write_text(armed + "\n", encoding="utf-8")
    (cpu_box / "cpus").write_text(cpus, encoding="utf-8")
    rule = offer_rule(["RTX 5090"], 1.0, deadline, disk_gb=64, download_gb=10.0, min_gpu_bytes={}, cpu_bf16=True)
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    order = Order(label=label, commit=commit_of("HEAD"), run_dir=run_dir, rule=rule, deadline=deadline, max_usd=1.0)

    renter = VastRenter(cli.vast)
    status = rented_exit(renter.rent(order, boxes_used(command, renter, deadline)))

    record = json.loads((run_dir / "rental.json").read_text(encoding="utf-8"))
    unfit = [(box["offer"], box["cpu"]) for box in record.get("unfit_boxes", [])]
    served = [json.loads(line) for line in (cli.folder / "calls.jsonl").read_text(encoding="utf-8").splitlines()]
    created = [int(words[2]) for words in served if words[:2] == ["create", "instance"]]
    assert (status, created, cli.listed(), unfit, outcome[4] in capsys.readouterr().out) == (*outcome[:4], True)
