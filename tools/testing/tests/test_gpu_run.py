"""The gpu lane's operator command runs against a stand-in for the vast CLI. The tests cover the destroy, which proves
a box gone from the provider's listings whatever the CLI prints and never touches an instance under another rental's
label (RENTAL-5), the teardown, which destroys a box that never received the commit and leaves another rental's
instance alone (RENTAL-6), the destroy command a stopped run prints, which finds the CLI the run used (RENTAL-7), the
disk a run asks for, which reaches the offer search and the create (RENTAL-8), a run's checkpoint, which the box
fetches before the lane runs its checkpoint step on it and whose download counts against the spend ceiling (RENTAL-9),
vast's invoice, kept beside the estimate after the destroy (RENTAL-10), the bound on a rental's hours (RENTAL-13), and
the host's own rental end date, which must outlast the run's deadline (RENTAL-14). A V4 Flash checkpoint run here is a
measuring one, which holds every offer's GPU to the largest stage and the headroom it names whatever the card;
`test_measuring_run.py` holds the measuring run's own tests.

The stand-in answers as vast CLI 1.5.1 does at these calls, over a file of instance records with the fields of `vastai
show instance`: `show instance ID` prints one, or `{"instances": null}` for an id it doesn't hold, `show instances
--limit N` prints them as the API's one page, and `destroy instance ID -y` removes one and prints nothing, since
1.5.1's destroy drops the API's reply (`vastai/cli/commands/instances.py`, `destroy__instance`). `search offers` prints
the offers in its `offers.json`, `create instance` adds the record in its `created.json` under the label the call gives
and prints the new contract, and `show invoices` prints the charges in its `invoices.json`, or fails as an unavailable
API does when that file holds `"fail"`; a `create_delay` in `created.json` makes the create take that many seconds. A
record's `lag` makes that many listings omit it while it still exists, as a lagging listing does, its `show_fails`
makes `show instance` fail as an unavailable API does, and its `destroy_fails` fails that many destroy calls. The
stand-in writes each call's words to `calls.jsonl` as the provider's API would receive them. A box whose ssh never
comes up is a closed localhost port, where the real ssh client exits 255 at once, as it does on a box whose sshd
refuses the rental's key. A box that answers is `Box` itself over the stand-ins for ssh and scp (`box_home`), which
run its commands and take its copies in a folder here, with the rental's clock the one double. Every expected value
is written by hand.
"""

import json
import math
import os
import shlex
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import pytest

from pluralis.cli.box import Box
from pluralis.cli.deadline import Deadline
from pluralis.cli.detached import Pacing
from pluralis.cli.guard import GUARD_LOG, ready
from pluralis.cli.provision import (
    NotStarted,
    Order,
    Rental,
    bring_up,
    commit_of,
    filled,
    offer_rule,
    run_script,
)
from pluralis.cli.vast import Vast, destroy
from pluralis.engine.plugins.deepseek_v4.checkpoints import FLASH_0731
from pluralis.testing import gpu_run, renters
from pluralis.testing.gpu_run_args import parse_arguments
from pluralis.testing.renting import rent

ERFAN_ON_VAST = ("--provider", "vast", "--owner", "erfan")
INSTANCE_ID = 58020251
LABEL = "erfan-gpu-lane-a9c54f0e"
PUBLIC_KEY = f"ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIGdwdS1sYW5lLXJlbnRhbC1rZXk {LABEL}"
OTHER_LABEL = "erfan-gpu-lane-0badc0de"
COMMIT = "63d61b8a3e21327c94e79d3a9c80c49682c58660"
# why: the record the provider shows for a box whose image loaded and whose container never started
NEVER_STARTED: dict[str, object] = {
    "id": INSTANCE_ID,
    "label": LABEL,
    "actual_status": "created",
    "intended_status": "stopped",
    "status_msg": "Successfully loaded nvidia/cuda:13.0.3-devel-ubuntu24.04",
}
STAND_IN = """#!@PYTHON@
import json
import sys
import time
from pathlib import Path
from pluralis.testing.vast_parser import refusal as vast_refusal
state = Path(__file__).with_name("instances.json")
instances = json.loads(state.read_text())
words = [word for word in sys.argv[1:] if word != "--raw"]
with Path(__file__).with_name("calls.jsonl").open("a") as calls:
    calls.write(json.dumps(words) + "\\n")
FAULTS = ("lag", "show_fails", "destroy_fails", "attach_refused")


def public(row):
    return {key: value for key, value in row.items() if key not in FAULTS}


if (refused := vast_refusal(words)) is not None:
    print(f"vastai: error: {refused}", file=sys.stderr)
    sys.exit(2)
match words:
    case ["search", "offers", *_]:
        print(Path(__file__).with_name("offers.json").read_text())
    case ["show", "invoices", *_]:
        invoices = json.loads(Path(__file__).with_name("invoices.json").read_text())
        if invoices == "fail":
            sys.exit("the provider's API is unavailable")
        print(json.dumps(invoices))
    case ["create", "instance", _, *options]:
        created = json.loads(Path(__file__).with_name("created.json").read_text())
        time.sleep(created.pop("create_delay", 0))
        row = created | {"label": options[options.index("--label") + 1]}
        state.write_text(json.dumps([*instances, row]))
        print(json.dumps({"success": True, "new_contract": row["id"]}))
    case ["show", "instance", number]:
        row = next((row for row in instances if row["id"] == int(number)), {"instances": None})
        if row.get("show_fails"):
            sys.exit("the provider's API is unavailable")
        print(json.dumps(public(row)))
    case ["show", "instances", "--limit", limit]:
        shown = [public(row) for row in instances if not row.get("lag")]
        print(json.dumps({"instances": shown[: int(limit)], "next_token": None, "total_instances": len(shown)}))
        state.write_text(json.dumps([row | {"lag": max(row.get("lag", 0) - 1, 0)} for row in instances]))
    case ["attach", "ssh", number, _]:
        row = next(row for row in instances if row["id"] == int(number))
        print({"success": not row.get("attach_refused"), "msg": "SSH key attached successfully"})
    case ["destroy", "instance", number, "-y"]:
        row = next(row for row in instances if row["id"] == int(number))
        if row.get("destroy_fails"):
            row["destroy_fails"] -= 1
            state.write_text(json.dumps(instances))
            sys.exit("the provider's API is unavailable")
        state.write_text(json.dumps([row for row in instances if row["id"] != int(number)]))
    case _:
        sys.exit(f"the stand-in has no answer for {words}")
"""


def stand_in(
    folder: Path,
    instances: list[dict[str, object]],
    *,
    offers: list[dict[str, object]] | None = None,
    created: dict[str, object] | None = None,
    invoices: list[dict[str, object]] | str | None = None,
) -> Vast:
    """The stand-in CLI in `folder`, holding `instances`, finding `offers`, creating `created` and invoicing
    `invoices`, or failing the invoice call when `invoices` is "fail"."""
    folder.mkdir(exist_ok=True)
    (folder / "instances.json").write_text(json.dumps(instances), encoding="utf-8")
    (folder / "offers.json").write_text(json.dumps(offers or []), encoding="utf-8")
    (folder / "created.json").write_text(json.dumps(created or {}), encoding="utf-8")
    (folder / "invoices.json").write_text(json.dumps([] if invoices is None else invoices), encoding="utf-8")
    cli = folder / "vastai"
    cli.write_text(STAND_IN.replace("@PYTHON@", sys.executable), encoding="utf-8")
    cli.chmod(0o755)
    return Vast(cli=str(cli))


def listed_ids(folder: Path) -> list[int]:
    """The ids the stand-in still lists."""
    return [row["id"] for row in json.loads((folder / "instances.json").read_text(encoding="utf-8"))]


def calls(folder: Path, *command: str) -> list[list[str]]:
    """The words of each call the stand-in in `folder` served that start with `command`, in order."""
    log = folder / "calls.jsonl"
    served = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()] if log.is_file() else []
    return [words for words in served if words[: len(command)] == list(command)]


def rental_in(folder: Path, *, wait_s: float) -> Rental:
    """A created rental of INSTANCE_ID whose run ends `wait_s` from now, with its record as the run writes it."""
    run_dir = folder / "run"
    run_dir.mkdir()
    record = {"label": LABEL, "commit": COMMIT, "instance": INSTANCE_ID, "state": "created"}
    record |= {"deadline": math.floor(time.time() + wait_s)}
    (run_dir / "rental.json").write_text(json.dumps(record), encoding="utf-8")
    now = time.monotonic()
    return Rental(
        instance_id=INSTANCE_ID,
        label=LABEL,
        commit=COMMIT,
        run_dir=run_dir,
        usd_per_hour=0.523,
        usd_per_download_gb=0.005,
        download_gb=10.0,
        max_usd=2.0,
        created=now,
        deadline=now + wait_s,
        public_key=PUBLIC_KEY,
    )


def recorded_state(rental: Rental) -> str:
    """The state the rental's record ends in."""
    return json.loads((rental.run_dir / "rental.json").read_text(encoding="utf-8"))["state"]


@pytest.mark.model
@pytest.mark.assertion("RENTAL-5")
@pytest.mark.parametrize(
    ("listed_label", "lag", "expected_ids", "left_alone"),
    [
        pytest.param(LABEL, 0, [], False, id="own-box-destroy-prints-nothing"),
        pytest.param(LABEL, 1, [], False, id="own-box-missing-from-one-lagging-listing"),
        pytest.param(OTHER_LABEL, 0, [INSTANCE_ID], True, id="another-rentals-label-on-the-id"),
    ],
)
def test_destroy_proves_the_box_gone_from_listings_and_spares_another_rental(
    tmp_path, listed_label, lag, expected_ids, left_alone
):
    """The destroy proves its own box gone from consecutive listings although vast CLI 1.5.1 prints nothing for it (the
    command took the empty reply for a failed call and reported a destroyed box as possibly alive, exit 3); one
    listing that misses the live box does not count it gone, or it would keep billing; and an instance whose label is
    not this rental's whole label stays listed, with the reason it was left."""
    vast = stand_in(tmp_path, [{"id": INSTANCE_ID, "label": listed_label, "actual_status": "running", "lag": lag}])

    left = destroy(vast, INSTANCE_ID, LABEL, pause_s=0.0)

    assert listed_ids(tmp_path) == expected_ids
    assert (left is not None) == left_alone


@pytest.mark.model
@pytest.mark.assertion("RENTAL-6")
@pytest.mark.parametrize(
    ("record", "wait_s", "expected_in_log"),
    [
        pytest.param(
            NEVER_STARTED,
            60.0,
            "Successfully loaded nvidia/cuda:13.0.3-devel-ubuntu24.04",
            id="provider-stopped-the-box",
        ),
        pytest.param(
            NEVER_STARTED | {"actual_status": "loading", "intended_status": "running"},
            0.3,
            "Successfully loaded nvidia/cuda:13.0.3-devel-ubuntu24.04",
            id="still-loading-when-the-wait-ends",
        ),
        pytest.param(
            NEVER_STARTED | {"actual_status": "loading", "intended_status": "running"},
            0.0,
            "Successfully loaded nvidia/cuda:13.0.3-devel-ubuntu24.04",
            id="wait-over-before-its-first-look",
        ),
        pytest.param(NEVER_STARTED | {"show_fails": True}, 60.0, "show instance", id="provider-fails-during-the-wait"),
    ],
)
def test_teardown_destroys_a_box_that_never_received_the_commit(tmp_path, capsys, record, wait_s, expected_in_log):
    """A box the provider never shows running, or whose state the provider fails to report, never received the commit
    or the script, so the teardown destroys it after reading its label back and reports the lane not run (it was left
    billing for the operator with exit 3 instead), and the log says why the box never ran. A box the provider has
    stopped never starts, so the teardown gives up at that look, well inside a 60 s wait, instead of waiting it out (it
    waited 30 minutes). The wait looks once at least, so a wait the key's attach used up still logs the box's state."""
    vast = stand_in(tmp_path, [record])
    rental = rental_in(tmp_path, wait_s=wait_s)
    started = time.monotonic()

    exit_status = gpu_run.teardown_after_run(renters.VastRenter(vast), rental, pause_s=0.0)

    assert time.monotonic() - started < 10.0
    assert exit_status == 1
    assert listed_ids(tmp_path) == []
    assert recorded_state(rental) == "destroyed"
    assert expected_in_log in capsys.readouterr().out


@pytest.fixture
def closed_port(unused_port: Callable[[], int]) -> int:
    """A TCP port nothing binds (`unused_port`), so a connection to it is refused at once on Linux and macOS. A port
    held bound without listening is refused on Linux but drops the connection on macOS."""
    return unused_port()


@pytest.mark.model
@pytest.mark.assertion("RENTAL-6")
def test_teardown_destroys_a_box_whose_ssh_never_answers(tmp_path, capsys, closed_port):
    """A box the provider shows running whose ssh never answers, as when the rental's key never reaches it, has
    received nothing, so the teardown gives up at the ssh bound, well inside a 60 s run, destroys the box after
    reading its label back and reports the lane not run. It waited for ssh until the run's deadline and then left the
    box billing for the operator with exit 3."""
    running = NEVER_STARTED | {
        "actual_status": "running",
        "intended_status": "running",
        "public_ipaddr": "127.0.0.1",
        "ports": {"22/tcp": [{"HostPort": str(closed_port)}]},
    }
    vast = stand_in(tmp_path, [running])
    rental = rental_in(tmp_path, wait_s=60.0)
    started = time.monotonic()

    exit_status = gpu_run.teardown_after_run(renters.VastRenter(vast), rental, pause_s=0.0, ssh_wait_s=0.2)

    assert time.monotonic() - started < 10.0
    assert exit_status == 1
    assert listed_ids(tmp_path) == []
    assert recorded_state(rental) == "destroyed"
    assert "ssh" in capsys.readouterr().out


@pytest.mark.model
@pytest.mark.assertion("RENTAL-6")
def test_teardown_leaves_another_rentals_instance_alone(tmp_path):
    """When the provider's record of the rental's instance id carries another rental's label, the teardown neither
    gives it the rental's key, runs the lane on it nor destroys it, and leaves it for the operator with exit 3."""
    vast = stand_in(tmp_path, [NEVER_STARTED | {"label": OTHER_LABEL, "actual_status": "running"}])
    rental = rental_in(tmp_path, wait_s=0.3)

    exit_status = gpu_run.teardown_after_run(renters.VastRenter(vast), rental, pause_s=0.0)

    assert exit_status == 3
    assert listed_ids(tmp_path) == [INSTANCE_ID]
    assert recorded_state(rental) == "left"
    assert calls(tmp_path, "attach") == []


# why: the recorded RTX 5090 search record the rental rule reads (test_rental.py), with a documentation address
# and its host's rental ending a month after the tests load, so it outlasts any deadline a test gives
OFFER: dict[str, object] = {
    "id": 52190818,
    "machine_id": 144963,
    "host_id": 406325,
    "gpu_name": "RTX 5090",
    "num_gpus": 1,
    "gpu_ram": 32607,
    "cuda_max_good": 13.0,
    "dph_total": 0.46898148148148144,
    "disk_space": 434.0,
    "reliability2": 0.9978408,
    "inet_down": 601.4,
    "inet_down_cost": 0.005208333333333333,
    "verification": "verified",
    "rentable": True,
    "rented": False,
    "direct_port_count": 98,
    "geolocation": "South Korea, KR",
    "public_ipaddr": "203.0.113.7",
    "end_date": time.time() + 30 * 86400.0,
}


# why: the registry of a commit whose checkpoint step measures V4 Flash's headroom, as gpu-run reads it from the commit
MEASURING_REGISTRY = '[[assertion]]\nid = "MEM-1"\nclause = "V4 Flash\'s real stages run capped"\nlanes = ["gpu"]\n'


@pytest.fixture
def repository(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A git repository, made the working directory, as the checkout a run ships from: a first commit holding no
    registry and, at HEAD, a second whose registry holds V4 Flash's memory test for the gpu lane."""
    # why: the commit hook runs this lane with GIT_DIR and GIT_INDEX_FILE naming the repository being committed, and a
    # git call that inherits them acts on that repository instead of this one
    for name in [name for name in os.environ if name.startswith("GIT_")]:
        monkeypatch.delenv(name)
    repo = tmp_path / "repo"
    (repo / "contracts").mkdir(parents=True)
    (repo / "README").write_text("one commit\n", encoding="utf-8")
    git = ("git", "-C", str(repo), "-c", "user.name=Test", "-c", "user.email=test@example.invalid")
    for step in (("init", "-q"), ("add", "README"), ("commit", "-q", "-m", "one commit")):
        subprocess.run((*git, *step), capture_output=True, check=True)
    (repo / "contracts" / "assertions.toml").write_text(MEASURING_REGISTRY, encoding="utf-8")
    for step in (("add", "contracts"), ("commit", "-q", "-m", "measure")):
        subprocess.run((*git, *step), capture_output=True, check=True)
    monkeypatch.chdir(repo)
    return repo


@pytest.mark.model
@pytest.mark.assertion("RENTAL-7")
@pytest.mark.usefixtures("repository", "no_vast_cli_on_path")
def test_the_destroy_a_stopped_run_prints_finds_the_cli_the_run_used(tmp_path, monkeypatch, capsys, cli_name):
    """A run that found its vast CLI by name on its PATH, and whose provider failed at its destroy, stops with exit 3
    and the box still listed. The destroy command it printed, run with the operator's word that nothing needs keeping
    where no vast CLI is on PATH, finds the CLI the run used in the rental's record and destroys the box. It looked for
    vastai on PATH and died with a PermissionError, so the box kept billing until the operator found the CLI's path."""
    stand_in(tmp_path / "cli", [], offers=[OFFER], created=NEVER_STARTED | {"destroy_fails": 1})
    path = os.environ["PATH"]
    monkeypatch.setenv("PATH", os.pathsep.join((str(tmp_path / "cli"), path)))
    run = ["run", *ERFAN_ON_VAST, "--max-usd", "1.0", "--hours", "1.0", "--run-dir", str(tmp_path / "run")]

    stopped = gpu_run.main(run)
    monkeypatch.setenv("PATH", path)
    printed = capsys.readouterr().out.split(f"run: {cli_name} box ", 1)[1].splitlines()[0]
    destroyed = gpu_run.destroy_left(parse_arguments([*shlex.split(printed), "--no-results"]), pause_s=0.0)

    assert (stopped, destroyed) == (3, 0)
    assert listed_ids(tmp_path / "cli") == []


@pytest.mark.model
@pytest.mark.assertion("RENTAL-7")
@pytest.mark.usefixtures("repository", "no_vast_cli_on_path")
def test_a_run_whose_vast_cli_is_not_found_rents_nothing(tmp_path):
    """A run whose vast CLI is neither a file nor a command on PATH is refused with exit 2 before it writes a record.
    It died with a traceback and exit 1, which the exit table reads as a lane that failed on a box that is gone."""
    run_dir = tmp_path / "run"
    run = ["run", *ERFAN_ON_VAST, "--max-usd", "1.0", "--hours", "1.0", "--run-dir", str(run_dir)]

    refused = gpu_run.main(run)

    assert refused == 2
    assert not (run_dir / "rental.json").exists()


# why: a host cheaper than OFFER's whose 120 GB of disk hold the setup but not a 167 GB checkpoint
SMALL_DISK_OFFER: dict[str, object] = OFFER | {
    "id": 52190819,
    "machine_id": 144964,
    "host_id": 406326,
    "dph_total": 0.40,
    "disk_space": 120.0,
}


def disk_run(cli: Path, run_dir: Path, *flags: str, max_usd: str = "1.0") -> list[str]:
    """A run's command line under a `max_usd` ceiling, one dollar by default, for one hour with the stand-in at `cli`
    and `flags` added."""
    run = ["run", *ERFAN_ON_VAST, "--max-usd", max_usd, "--hours", "1.0", "--run-dir", str(run_dir)]
    return [*run, "--vastai", str(cli / "vastai"), *flags]


@pytest.mark.model
@pytest.mark.assertion("RENTAL-8")
@pytest.mark.usefixtures("repository", "no_vast_cli_on_path")
@pytest.mark.parametrize(
    ("flags", "disk", "rented"),
    [
        pytest.param((), "64", SMALL_DISK_OFFER["id"], id="64-gb-by-default"),
        pytest.param(("--disk-gb", "64"), "64", SMALL_DISK_OFFER["id"], id="64-gb-asked"),
        pytest.param(("--disk-gb", "250"), "250", OFFER["id"], id="250-gb-for-a-checkpoint"),
    ],
)
def test_the_disk_a_run_asks_for_reaches_the_offer_search_and_the_create(tmp_path, flags, disk, rented):
    """The disk a run asks for, 64 GB by default, reaches every place an offer and a box are chosen. The search asks
    the provider for offers with that disk and prices them with it, the rule passes over a cheaper host with too
    little, and the create asks for it. A run that kept the 64 GB it was written with would rent a box that cannot
    hold a 167 GB checkpoint, or price the offers without the disk's cost. The provider fails the destroy, so each run
    stops with exit 3 once the box exists, as RENTAL-7's run does."""
    cli, run_dir = tmp_path / "cli", tmp_path / "run"
    stand_in(cli, [], offers=[SMALL_DISK_OFFER, OFFER], created=NEVER_STARTED | {"destroy_fails": 1})

    stopped = gpu_run.main(disk_run(cli, run_dir, *flags))

    (search,) = calls(cli, "search", "offers")
    (create,) = calls(cli, "create", "instance")
    assert stopped == 3
    assert search[2].split()[-1] == f"disk_space>={disk}"
    assert search[search.index("--storage") + 1] == disk
    assert create[create.index("--disk") + 1] == disk
    assert json.loads((run_dir / "rental.json").read_text(encoding="utf-8"))["offer"] == rented


@pytest.mark.model
@pytest.mark.assertion("RENTAL-8")
@pytest.mark.usefixtures("repository", "no_vast_cli_on_path")
def test_a_disk_under_the_setups_need_is_refused_before_the_provider_is_asked(tmp_path):
    """A run asking for 63 GB, one under the 64 GB a box's setup needs, is refused at its command line with exit 2,
    before any call reaches the provider and before a record is written, so no box too small to set up is rented."""
    cli, run_dir = tmp_path / "cli", tmp_path / "run"
    stand_in(cli, [], offers=[OFFER], created=NEVER_STARTED)

    with pytest.raises(SystemExit, match=r"^2$"):
        gpu_run.main(disk_run(cli, run_dir, "--disk-gb", "63"))

    assert calls(cli) == []
    assert not (run_dir / "rental.json").exists()


FLASH = "deepseek-ai/DeepSeek-V4-Flash-0731"
PRO_6000 = "RTX PRO 6000 S"
# why: a measuring run, which holds every offer's GPU to the largest stage and the headroom it names whatever the
# card, here 2 GiB beyond each stage's weights and state
MEASURING = ("--measure-headroom-gib", "2")
# why: an RTX PRO 6000 host at the prices of the V4 Flash run's box, 1.4694 USD an hour with 250 GB of disk and
# 0.0026 USD a downloaded GB, whose 97,887 MiB hold V4 Flash's largest stage
PRO_6000_OFFER: dict[str, object] = OFFER | {
    "id": 55977084,
    "machine_id": 144965,
    "host_id": 638374,
    "gpu_name": PRO_6000,
    "gpu_ram": 97887,
    "dph_total": 1.4694444444444446,
    "inet_down_cost": 0.0026041666666666665,
}
# why: the box's checkout as its lane script sees it. Its tools/ hands each command, with the script's own arguments,
# to this repository's command run from the repository's root, as on the box, with CUDA hidden so the gpu lane answers
# as on any machine without a GPU, and the lane's results kept in the scratch checkout's out/
FORWARD = """#!/bin/sh
out="$PWD/out"
cd '@REPO@'
exec env CUDA_VISIBLE_DEVICES= ./tools/@NAME@ "$@" @OUT@
"""
REPOSITORY = Path(__file__).resolve().parents[3]


def box_checkout(folder: Path) -> Path:
    """A scratch checkout in `folder` whose tools/fetch-checkpoint and tools/check are the repository's own."""
    (folder / "tools").mkdir(parents=True)
    for name, out in (("fetch-checkpoint", ""), ("check", '--out-dir "$out"')):
        forward = FORWARD.replace("@REPO@", str(REPOSITORY)).replace("@NAME@", name).replace("@OUT@", out)
        (folder / "tools" / name).write_text(forward, encoding="utf-8")
        (folder / "tools" / name).chmod(0o755)
    return folder


def run_on_checkout(checkout: Path, script: str, hub_url: str, hf_home: Path) -> subprocess.CompletedProcess[str]:
    """`script` run with bash in `checkout` after the setup's shell options, the Hub at `hub_url`, and no variable of
    huggingface_hub's or git's from this process, which a commit hook sets."""
    environment = {key: value for key, value in os.environ.items() if not key.startswith(("HF_", "GIT_"))}
    environment |= {"HF_ENDPOINT": hub_url, "HF_HOME": str(hf_home)}
    command = ("bash", "-c", "set -euo pipefail\n" + script)
    return subprocess.run(command, cwd=checkout, env=environment, capture_output=True, text=True, check=False)


def manifest_names(checkout: Path) -> list[str]:
    """The files the box's manifest in `checkout` lists."""
    lines = (checkout / "out" / "MANIFEST.sha256").read_text(encoding="utf-8").splitlines()
    return sorted(line.split("  ", 1)[1] for line in lines)


def flash_script(folder: Path) -> str:
    """The box's lane script for a V4 Flash run whose checkpoint folder is `folder`."""
    return filled(gpu_run.lane_script(FLASH, str(folder)), commit=COMMIT, profile=False)


@pytest.mark.model
@pytest.mark.assertion("RENTAL-9")
def test_the_box_fetches_into_its_checkpoint_folder_with_the_real_fetch(tmp_path, start_hub):
    """The lane script of a V4 Flash run, run with bash on a scratch checkout whose fetch and lane are the repository's
    own commands, asks a stand-in Hub for exactly V4 Flash's 49 pinned files, under its repository at its pinned
    revision, into the script's checkpoint folder. Served 64 bytes for each, the fetch keeps none and fails, so the
    lane does not run, the script exits 1 and its manifest lists the fetch's log alone. A script whose fetch the real
    command refuses, or that fills another folder, would fail on the box after the rental was paid for."""
    folder = tmp_path / "checkpoint"
    names = [FLASH_0731.index.name, *(shard.name for shard in FLASH_0731.shards)]
    hub = start_hub(dict.fromkeys(names, b"\x00" * 64), repo=FLASH_0731.repo, revision=FLASH_0731.revision)
    checkout = box_checkout(tmp_path / "work")

    done = run_on_checkout(checkout, flash_script(folder), hub.url, tmp_path / "hf-home")

    assert (done.returncode, manifest_names(checkout)) == (1, ["fetch.log"])
    assert sorted(hub.gets()) == sorted(names)
    assert folder.is_dir()
    assert [name for name in names if (folder / name).exists()] == []


@pytest.mark.model
@pytest.mark.assertion("RENTAL-9")
def test_the_box_hands_the_real_lane_the_folder_its_fetch_fills(tmp_path, start_hub):
    """The lane command of a V4 Flash run's script, run as the box runs it once the fetch has passed, holds the
    script's checkpoint folder, the one its fetch fills, and the repository's own gpu lane accepts it, reporting
    unsupported (exit 4) where CUDA is hidden. A lane command the real runner refuses, or one naming another folder
    than the fetch filled, would fail every stage on the box after the download was paid for."""
    folder = tmp_path / "checkpoint"
    hub = start_hub({}, repo=FLASH_0731.repo, revision=FLASH_0731.revision)
    checkout = box_checkout(tmp_path / "work")
    (lane_line,) = [
        line.strip() for line in flash_script(folder).splitlines() if line.strip().startswith("tools/check")
    ]

    done = run_on_checkout(
        checkout, f"mkdir -p out\n{lane_line}\nexit ${{PIPESTATUS[0]}}", hub.url, tmp_path / "hf-home"
    )

    assert f"--checkpoint-folder={folder}" in shlex.split(lane_line)
    assert done.returncode == 4
    assert json.loads((checkout / "out" / "gpu.json").read_text(encoding="utf-8"))["status"] == "unsupported"


@pytest.mark.model
@pytest.mark.assertion("RENTAL-9")
def test_a_box_without_a_checkpoint_runs_the_real_lane_alone(tmp_path, start_hub):
    """The lane script of a run without a checkpoint asks the Hub for nothing and runs the repository's own gpu lane
    without a checkpoint folder, which reports unsupported where CUDA is hidden; its manifest lists the lane's log and
    result and no fetch log. A script that fetched for every run would download a checkpoint no step loads."""
    hub = start_hub({}, repo=FLASH_0731.repo, revision=FLASH_0731.revision)
    checkout = box_checkout(tmp_path / "work")
    script = filled(gpu_run.lane_script(None), commit=COMMIT, profile=False)

    done = run_on_checkout(checkout, script, hub.url, tmp_path / "hf-home")

    assert (done.returncode, manifest_names(checkout), hub.requests) == (4, ["gpu-lane.log", "gpu.json"], [])


# units: seconds. A copy over a slow link that outlasts the 60 s a rental here has left before its deadline
SLOW_COPY_S = 61.0


def on_a_slow_link(rental: Rental, home: Path, *, left_s: float, slow: str = "") -> Rental:
    """`rental` with `left_s` left before its deadline on a fake monotonic clock in seconds, which reads 0 until the
    copy of `slow` has reached the box's home `home` and SLOW_COPY_S from then on, as a copy over a slow link ends
    that long after it starts; with no `slow` it never moves."""
    return replace(rental, clock=lambda: SLOW_COPY_S if slow and (home / slow).is_file() else 0.0, deadline=left_s)


@pytest.mark.model
@pytest.mark.assertion("RENTAL-9")
@pytest.mark.parametrize(
    ("checkpoint", "fetched"),
    [pytest.param(FLASH, True, id="with-a-checkpoint"), pytest.param(None, False, id="without-one")],
)
def test_the_script_a_box_receives_carries_the_rentals_checkpoint(tmp_path, box_home, checkpoint, fetched):
    """The script that reaches the box holds the fetch of the rental's checkpoint and the lane's checkpoint folder
    exactly when the rental names a checkpoint, so the checkpoint step runs on the box the operator asked for it on.
    The rental's deadline passes during the script's copy, so the script reaches the box and never runs there."""
    rental = on_a_slow_link(rental_in(tmp_path, wait_s=0.0), box_home, left_s=60.0, slow="box.sh")
    (rental.run_dir / "commit.bundle").write_bytes(b"")
    box = Box(host="127.0.0.1", port=2222, run_dir=rental.run_dir)

    gpu_run.run_on_box(box, replace(rental, checkpoint=checkpoint))

    script = (box_home / "box.sh").read_text(encoding="utf-8")
    assert (f"tools/fetch-checkpoint {FLASH} /root/checkpoint" in script) is fetched
    assert ("--checkpoint-folder=/root/checkpoint" in script) is fetched


@pytest.mark.model
@pytest.mark.assertion("RENTAL-9")
@pytest.mark.usefixtures("repository", "no_vast_cli_on_path")
@pytest.mark.parametrize(
    ("flags", "status", "asked"),
    [
        pytest.param(("--checkpoint", "test/unpinned", "--disk-gb", "300"), 2, False, id="a-model-with-no-pin"),
        pytest.param(("--checkpoint", FLASH), 2, False, id="the-default-64-gb"),
        pytest.param(("--checkpoint", FLASH, "--disk-gb", "234"), 2, False, id="one-gb-short-of-235"),
        pytest.param(
            ("--checkpoint", FLASH, "--disk-gb", "235", "--gpu", PRO_6000, *MEASURING),
            3,
            True,
            id="the-235-gb-it-needs",
        ),
    ],
)
def test_a_checkpoint_run_needs_a_pinned_model_and_disk_for_its_files(tmp_path, flags, status, asked):
    """A run's checkpoint must be a model the engine pins, and its box must hold the setup's 64 GB, V4 Flash 0731's
    167 GB of files and the oracle's 4 GB converted copy of its largest file, 235 GB in all by hand from the pins.
    Anything less is refused with exit 2 before any call reaches the provider; at 235 GB the measuring run rents, under
    a ceiling that holds the checkpoint's download, and stops at the stand-in's failed destroy. A box sized only for
    the setup would fill its disk partway through the fetch, after the rental was paid for."""
    cli, run_dir = tmp_path / "cli", tmp_path / "run"
    stand_in(cli, [], offers=[PRO_6000_OFFER], created=NEVER_STARTED | {"destroy_fails": 1})

    exit_status = gpu_run.main(disk_run(cli, run_dir, *flags, max_usd="2.0"))

    assert exit_status == status
    assert bool(calls(cli)) is asked


FLASH_RUN = ("--checkpoint", FLASH, "--disk-gb", "235", "--gpu", PRO_6000, *MEASURING)


@pytest.mark.model
@pytest.mark.assertion("RENTAL-9")
@pytest.mark.usefixtures("repository", "no_vast_cli_on_path")
@pytest.mark.parametrize(
    ("flags", "max_usd", "status", "created"),
    [
        pytest.param(FLASH_RUN, "1.9", 2, False, id="flash-download-past-1-9-usd"),
        pytest.param(FLASH_RUN, "2.0", 3, True, id="flash-download-within-2-usd"),
        pytest.param((), "0.5", 2, False, id="setup-download-past-0-5-usd"),
    ],
)
def test_the_download_a_run_makes_counts_against_its_spend_ceiling(tmp_path, flags, max_usd, status, created):
    """On an RTX PRO 6000 offer at 1.4694 USD an hour and 0.0026 USD a downloaded GB, a one-hour V4 Flash measuring
    run downloads the setup's 10 GB and the checkpoint's 166.892 GB, 0.4607 USD, so it costs 1.9301 USD: under a 1.9
    USD ceiling nothing is created, under 2.0 the box is (and stops at the stand-in's failed destroy). A run without a
    checkpoint on the recorded RTX 5090 offer, 0.469 USD an hour and 0.0052 a GB, still downloads the setup's 10 GB,
    0.521 USD in all, past a 0.5 USD ceiling. A ceiling on the hours alone rents all three, and the Flash run's
    invoice came to 2.815 USD against an estimate of 2.38."""
    cli, run_dir = tmp_path / "cli", tmp_path / "run"
    stand_in(cli, [], offers=[PRO_6000_OFFER, OFFER], created=NEVER_STARTED | {"destroy_fails": 1})

    exit_status = gpu_run.main(disk_run(cli, run_dir, *flags, max_usd=max_usd))

    assert exit_status == status
    assert len(calls(cli, "search", "offers")) == 1
    assert bool(calls(cli, "create", "instance")) is created


# why: a two-line invoice for the rental's instance in the shape of vast's reply, 0.104 + 0.052 = 0.156 USD
INVOICE: list[dict[str, object]] = [
    {
        "amount": "0.104",
        "description": f"Instance {INSTANCE_ID} GPU  charge:    hours * $/hr",
        "instance_id": INSTANCE_ID,
        "type": "charge",
    },
    {
        "amount": "0.052",
        "description": f"Instance {INSTANCE_ID} download charge",
        "instance_id": INSTANCE_ID,
        "type": "charge",
    },
]


@pytest.mark.model
@pytest.mark.assertion("RENTAL-10")
@pytest.mark.parametrize(
    ("invoices", "invoice_usd"),
    [pytest.param(INVOICE, 0.156, id="invoice-listed"), pytest.param("fail", None, id="invoice-call-fails")],
)
def test_the_teardown_keeps_vasts_invoice_beside_its_estimate(tmp_path, invoices, invoice_usd):
    """After the teardown destroys a box, the rental's record keeps vast's invoice for its instance, 0.156 USD, beside
    the estimate, so the spend of record is vast's and not the estimate that missed the download; an invoice call
    that fails records no total, and the box is still destroyed and the run still reports exit 1, the lane not run.
    Either way the record keeps the command that reads the invoice again, so recovering it does not depend on the
    terminal's output, which a stopped run loses."""
    vast = stand_in(tmp_path, [NEVER_STARTED], invoices=invoices)
    rental = rental_in(tmp_path, wait_s=60.0)

    exit_status = gpu_run.teardown_after_run(renters.VastRenter(vast), rental, pause_s=0.0)

    record = json.loads((rental.run_dir / "rental.json").read_text(encoding="utf-8"))
    assert (exit_status, record["state"], record["invoice_usd"]) == (1, "destroyed", invoice_usd)
    assert record["spend_usd"] > 0.0
    assert record["invoice_command"] == f"vastai show invoices --only_charges --instance_label {LABEL} --raw"


@pytest.mark.model
@pytest.mark.assertion("RENTAL-9")
@pytest.mark.usefixtures("repository", "no_vast_cli_on_path")
@pytest.mark.parametrize(
    ("gpu", "searched", "created"),
    [
        pytest.param((), False, False, id="no-gpu-named"),
        pytest.param(("--gpu", "RTX 5090"), True, False, id="a-32-gib-rtx-5090"),
        pytest.param(("--gpu", PRO_6000), True, True, id="a-96-gib-rtx-pro-6000"),
    ],
)
def test_a_checkpoint_run_rents_only_a_gpu_that_holds_its_largest_stage(tmp_path, capsys, gpu, searched, created):
    """A V4 Flash measuring run that names no GPU is refused before any call reaches the provider, naming the GPU
    memory its largest stage needs, since the ordinary lane's RTX 5090 cannot hold a stage that held 64 GiB after its
    load. Named, an RTX 5090 offer with 32,607 MiB is passed over for its memory, so nothing is created, and an RTX PRO
    6000 offer with 97,887 MiB is rented (and stops at the stand-in's failed destroy). A run that kept the 5090 by
    default would pay for the box and the download and fail at the tail's load."""
    cli, run_dir = tmp_path / "cli", tmp_path / "run"
    stand_in(cli, [], offers=[OFFER, PRO_6000_OFFER], created=NEVER_STARTED | {"destroy_fails": 1})

    gpu_run.main(disk_run(cli, run_dir, "--checkpoint", FLASH, "--disk-gb", "235", *gpu, *MEASURING, max_usd="2.0"))

    assert bool(calls(cli, "search", "offers")) is searched
    assert bool(calls(cli, "create", "instance")) is created
    assert ("GiB" in capsys.readouterr().out) is True


@pytest.mark.model
@pytest.mark.assertion("RENTAL-12")
@pytest.mark.usefixtures("repository", "no_vast_cli_on_path")
@pytest.mark.parametrize("flag", ["--hours", "--max-usd"])
@pytest.mark.parametrize("value", ["0", "-1", "nan", "inf"])
def test_a_money_or_time_argument_that_would_switch_its_bound_off_is_refused_at_parse(tmp_path, flag, value):
    """A run whose --hours or --max-usd is zero, below zero, NaN or infinite is refused at its command line with exit
    2, before any call reaches the provider and before a record is written. With --hours 0 the hourly price dropped
    out of the ceiling and the box was created with its deadline already gone; a negative value let a dearer offer
    pass."""
    cli, run_dir = tmp_path / "cli", tmp_path / "run"
    stand_in(cli, [], offers=[OFFER], created=NEVER_STARTED | {"destroy_fails": 1})
    run = ["run", *ERFAN_ON_VAST, "--max-usd", "1.0", "--hours", "1.0", "--run-dir", str(run_dir)]
    run[run.index(flag) + 1] = value

    with pytest.raises(SystemExit, match=r"^2$"):
        gpu_run.main([*run, "--vastai", str(cli / "vastai")])

    assert calls(cli) == []
    assert not (run_dir / "rental.json").exists()


@pytest.mark.model
@pytest.mark.assertion("RENTAL-13")
@pytest.mark.usefixtures("repository", "no_vast_cli_on_path")
@pytest.mark.parametrize("command", ["run", "keep"])
@pytest.mark.parametrize(
    "hours",
    [
        pytest.param("1e16", id="past-the-boxs-integer-arithmetic"),
        pytest.param("24.5", id="past-the-longest-rental"),
    ],
)
def test_a_rental_longer_than_the_longest_is_refused_before_it_rents(tmp_path, command, hours):
    """run and keep refuse a --hours above MAX_HOURS, 24, as a usage error, exit 2, before they make the run folder or
    call the provider, here with a spend ceiling that passes any hourly price; RENTAL-12 covers a value that is not a
    finite number above zero. 1e16 hours rented a box whose guard said it armed for a deadline its shell cannot
    subtract from, then died, so keep kept a box nothing would end."""
    vast = stand_in(tmp_path / "cli", [], offers=[OFFER], created=NEVER_STARTED)
    run_dir = tmp_path / "run"
    argv = [command, *ERFAN_ON_VAST, "--max-usd", "1e16", "--hours", hours, "--run-dir", str(run_dir)]

    with pytest.raises(SystemExit, match=r"^2$"):
        gpu_run.main([*argv, "--vastai", vast.cli])

    assert (run_dir.exists(), listed_ids(tmp_path / "cli")) == (False, [])


@pytest.mark.model
@pytest.mark.assertion("RENTAL-14")
@pytest.mark.usefixtures("repository", "no_vast_cli_on_path")
@pytest.mark.parametrize("command", ["run", "keep"])
@pytest.mark.parametrize(
    ("ends_in_s", "outcome"),
    [
        pytest.param(1800.0, (2, False, []), id="ends-half-an-hour-before-the-deadline"),
        pytest.param(7200.0, (3, True, [INSTANCE_ID]), id="outlasts-the-deadline"),
    ],
)
def test_a_rental_never_takes_an_offer_whose_host_rental_ends_before_its_deadline(
    tmp_path, command, ends_in_s, outcome
):
    """run and keep, given an hour, refuse the one offer whose host's rental of the machine ends half an hour from
    now, exit 2 with no record and nothing created, and rent it when that rental ends two hours from now (here a box
    the provider stops before it runs and then fails to destroy, left listed, exit 3). A rental took such an offer, so
    the host stopped the box before its deadline, where its guard cannot run, and its storage billed until someone
    destroyed it."""
    ends = OFFER | {"end_date": time.time() + ends_in_s}
    vast = stand_in(tmp_path / "cli", [], offers=[ends], created=NEVER_STARTED | {"destroy_fails": 1})
    run_dir = tmp_path / "run"
    argv = [command, *ERFAN_ON_VAST, "--max-usd", "1.0", "--hours", "1.0", "--run-dir", str(run_dir)]

    status = gpu_run.main([*argv, "--vastai", vast.cli])

    assert (status, (run_dir / "rental.json").is_file(), listed_ids(tmp_path / "cli")) == outcome


@pytest.mark.model
@pytest.mark.assertion("RENTAL-15")
@pytest.mark.usefixtures("repository", "no_vast_cli_on_path")
@pytest.mark.parametrize("command", ["run", "keep"])
@pytest.mark.parametrize(
    ("fault", "waited", "said"),
    [
        pytest.param({}, True, "is attached to instance", id="attached"),
        pytest.param({"attach_refused": True}, False, "did not attach the key", id="refused"),
    ],
)
def test_a_rentals_key_is_attached_through_the_providers_api_at_once_after_the_create(
    tmp_path, capsys, command, fault, waited, said
):
    """run and keep attach the rental's own public key to the instance they created through the provider's API at once
    after the create, once its record shows the rental's label, since vast's ssh setup writes authorized_keys from its
    own key list and dropped a key only the on-start had installed after about 1.5 hours; and the box's on-start
    installs that same key and repairs its owner and modes, since a host that leaves them wrong never lets sshd take
    the attached key.
    A reply that is not success ends the rental before the box is waited for and goes to the teardown's destroy; here
    the box the provider stops before it runs and then fails to destroy is left listed, exit 3, either way, after the
    one destroy call."""
    vast = stand_in(tmp_path / "cli", [], offers=[OFFER], created=NEVER_STARTED | {"destroy_fails": 1} | fault)
    run_dir = tmp_path / "run"
    argv = [command, *ERFAN_ON_VAST, "--max-usd", "1.0", "--hours", "1.0", "--run-dir", str(run_dir)]

    status = gpu_run.main([*argv, "--vastai", vast.cli])

    public = (run_dir / "id_ed25519.pub").read_text(encoding="utf-8").strip()
    served = calls(tmp_path / "cli")
    create = next(index for index, words in enumerate(served) if words[:2] == ["create", "instance"])
    assert served[create + 1 : create + 3] == [
        ["show", "instance", str(INSTANCE_ID)],
        ["attach", "ssh", str(INSTANCE_ID), public],
    ]
    onstart = served[create][served[create].index("--onstart-cmd") + 1]
    assert (onstart.count(f"'{public}'"), 'chown "$(id -u):$(id -g)" /root /root/.ssh' in onstart) == (2, True)
    assert (status, len(calls(tmp_path / "cli", "show", "instance")) > 1, said in capsys.readouterr().out) == (
        3,
        waited,
        True,
    )
    assert calls(tmp_path / "cli", "destroy") == [["destroy", "instance", str(INSTANCE_ID), "-y"]]


# why: the record of an instance the provider shows running at a direct ssh address
RUNNING: dict[str, object] = NEVER_STARTED | {
    "actual_status": "running",
    "intended_status": "running",
    "public_ipaddr": "127.0.0.1",
    "ports": {"22/tcp": [{"HostPort": "2222"}]},
}


@pytest.mark.model
@pytest.mark.assertion("RENTAL-14")
@pytest.mark.parametrize(("wait_s", "handed_on"), [(60.0, True), (0.0, False)], ids=["in-time", "deadline-passed"])
def test_a_box_shown_running_after_its_rentals_deadline_is_never_handed_on(tmp_path, wait_s, handed_on):
    """The box the provider shows running is handed on for work only while the rental's deadline has not passed; a
    rental whose create and key attach used up its time gets None, so its run sends nothing and starts no script.
    The first look handed the box on after the deadline, and the run then sent the bundle and started its script."""
    vast = stand_in(tmp_path, [RUNNING])
    rental = rental_in(tmp_path, wait_s=wait_s)

    started = bring_up(vast, rental)

    assert isinstance(started, Box) == handed_on


# why: a box script that leaves a mark on the box once it runs and ends 0
MARKS_THE_BOX = "touch ran\n"
# why: polls 50 ms apart and a failed call asked again after 50 ms, doubled up to 200 ms, so a script's wait ends fast
FAST = Pacing(poll_s=0.05, call_s=10.0, retry_s=0.05, retry_cap_s=0.2)


@pytest.mark.model
@pytest.mark.assertion("RENTAL-14")
@pytest.mark.parametrize(
    ("left_s", "slow", "on_box", "ran"),
    [
        pytest.param(60.0, "", ["commit.bundle", "job.sh"], True, id="in-time"),
        pytest.param(0.0, "", [], False, id="deadline-passed"),
        pytest.param(60.0, "commit.bundle", ["commit.bundle"], False, id="passes-during-the-bundle"),
        pytest.param(60.0, "job.sh", ["commit.bundle", "job.sh"], False, id="passes-during-the-script-copy"),
    ],
)
def test_no_copy_or_script_starts_on_a_box_once_its_rentals_deadline_has_passed(
    tmp_path, box_home, left_s, slow, on_box, ran
):
    """The run's copies and its script each start only while the rental's deadline, read on its clock (a fake one
    here, moved only by a copy that outlasts the deadline), has not passed, and past it the run says no script
    started: nothing reaches the box once the deadline has passed, a copy that outlasts it is the last step, and a
    script whose copy outlasts it never starts. In time, the script runs on the box to its end, 0, and its log comes
    back to the run folder. Both copies were sent past the deadline and the script started bounded at 1 s."""
    rental = on_a_slow_link(rental_in(tmp_path, wait_s=0.0), box_home, left_s=left_s, slow=slow)
    (rental.run_dir / "commit.bundle").write_bytes(b"")
    (rental.run_dir / "job.sh").write_text(MARKS_THE_BOX, encoding="utf-8")
    box = Box(host="127.0.0.1", port=2222, run_dir=rental.run_dir)

    ended = run_script(box, rental, "job.sh", pacing=FAST)

    reached = [name for name in ("commit.bundle", "job.sh") if (box_home / name).is_file()]
    marked, logged = (box_home / "ran").is_file(), (rental.run_dir / "box.log").is_file()
    assert (ended == 0, isinstance(ended, NotStarted), reached, marked, logged) == (ran, not ran, on_box, ran, ran)


@pytest.mark.model
@pytest.mark.assertion("RENTAL-14")
@pytest.mark.parametrize("read_in_time", [False, True], ids=["deadline-passed", "passes-while-the-box-holds-the-read"])
def test_ready_refuses_a_box_whose_guard_says_it_armed_only_past_the_rentals_deadline(
    tmp_path, box_home, read_in_time
):
    """`ready` refuses a box whose guard says it armed only once the rental's deadline, read on its clock (a fake one
    here, which leaves 0.25 s until the box holds the guard's read and is past the deadline from then on), has passed:
    no read of the guard starts past it, and a word that comes back after it counts as unread, though the guard's
    armed line still comes home. A read asked with no time left still made an ssh call of up to 60 s and took the
    armed word it read, so run and keep were handed a box past its deadline; a read cut at the deadline ended before
    its `cat`, and the refused box took the only copy of its guard's log with it."""
    deadline = 1_793_250_000
    armed = f"2026-10-29T04:00:00Z armed: instance {INSTANCE_ID} labelled {LABEL} destroys itself at {deadline}\n"
    (box_home / GUARD_LOG).write_text(armed, encoding="utf-8")
    # why: the box answers the guard's read 0.5 s after it takes it, past the 0.25 s the clock leaves until then
    (box_home / "hold").write_text(GUARD_LOG, encoding="utf-8")
    (box_home / "hold-s").write_text("0.5", encoding="utf-8")
    rental = rental_in(tmp_path, wait_s=0.0)
    kept, held, ends = rental.run_dir / GUARD_LOG, box_home / "held", time.monotonic() + 60.0
    rental = replace(
        rental, deadline=ends, clock=lambda: ends - 0.25 if read_in_time and not held.exists() else ends + 1.0
    )
    box = Box(host="127.0.0.1", port=2222, run_dir=rental.run_dir)

    refused = ready(box, rental, deadline, ssh_wait_s=30.0, guard_wait_s=30.0)

    came_home = kept.is_file() and armed in kept.read_text(encoding="utf-8")
    assert (refused is not None, "the rental's deadline" in str(refused), came_home) == (True, True, read_in_time)


@pytest.mark.model
@pytest.mark.assertion("RENTAL-14")
@pytest.mark.usefixtures("repository", "no_vast_cli_on_path")
def test_a_rental_ends_at_the_deadline_its_offer_was_admitted_against(tmp_path):
    """The box rent creates is bounded by the deadline its order fixed when the command started, the one the offer's
    host was admitted against, however long the search, the bundle and the create took, here a create of 0.5 s, and
    its record keeps that deadline. rent started a fresh full-length timer after the create, so a host whose rental
    ended between the two deadlines could stop the box while its run was still allowed to go on."""
    vast = stand_in(tmp_path / "cli", [], offers=[OFFER], created=NEVER_STARTED | {"create_delay": 0.5})
    deadline = Deadline.after(1.0)
    rule = offer_rule(["RTX 5090"], 1.0, deadline, disk_gb=64, download_gb=10.0, min_gpu_bytes={})
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    order = Order(label=LABEL, commit=commit_of("HEAD"), run_dir=run_dir, rule=rule, deadline=deadline, max_usd=1.0)

    rental = rent(vast, order, lambda rental: rental)

    recorded = json.loads((run_dir / "rental.json").read_text(encoding="utf-8"))["deadline"]
    assert (rental is not None and rental.deadline, recorded) == (deadline.monotonic, deadline.utc)
