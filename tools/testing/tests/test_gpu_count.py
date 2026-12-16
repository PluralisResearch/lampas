"""The GPU count a rental asks for with --gpus (RENTAL-19), run and keep against the stand-in for the vast CLI that
`conftest.py` makes of `stand_in.py`: the count reaches the offer search, the rule and the rental's record, and a count
that is no whole number above zero is refused at parse. The rule's own cases are `test_rental.py`'s. The offers are
`conftest.py`'s recorded RTX 5090 offer and the same host as a box of two RTX 5090s; every expected value is written by
hand.
"""

import json
from pathlib import Path
from typing import Final

import pytest

from pluralis.testing import gpu_run

# why: these tests rent on vast, since GCP is the default provider
ERFAN_ON_VAST = ("--provider", "vast", "--owner", "erfan")

INSTANCE_ID: Final = 58020251
# why: the record the provider shows for a box whose image loaded and whose container never started, its first destroy
# failing, so a rental stops with exit 3 once the box exists, as RENTAL-8's run does
NEVER_STARTED: Final[dict[str, object]] = {
    "id": INSTANCE_ID,
    "actual_status": "created",
    "intended_status": "stopped",
    "status_msg": "Successfully loaded nvidia/cuda:13.0.3-devel-ubuntu24.04",
    "destroy_fails": 1,
}
# why: the recorded offer's host as a box of two RTX 5090s, dearer an hour than the one-GPU host but within a
# one-dollar hour with its download
TWO_GPUS: Final[dict[str, object]] = {
    "id": 52190820,
    "machine_id": 144965,
    "host_id": 406327,
    "num_gpus": 2,
    "dph_total": 0.90,
}


def calls(folder: Path, *command: str) -> list[list[str]]:
    """The words of each call the stand-in in `folder` served that start with `command`, in order."""
    log = folder / "calls.jsonl"
    served = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()] if log.is_file() else []
    return [words for words in served if words[: len(command)] == list(command)]


def rental(command: str, run_dir: Path, cli: Path, *flags: str) -> list[str]:
    """`command`'s line for a one-hour rental under a one-dollar ceiling with the stand-in in `cli`, `flags` added."""
    argv = [command, *ERFAN_ON_VAST, "--max-usd", "1.0", "--hours", "1.0", "--run-dir", str(run_dir)]
    return [*argv, "--vastai", str(cli / "vastai"), *flags]


@pytest.mark.model
@pytest.mark.assertion("RENTAL-19")
@pytest.mark.usefixtures("repository", "no_vast_cli_on_path")
@pytest.mark.parametrize("command", ["run", "keep"])
@pytest.mark.parametrize(
    ("flags", "count", "rented"),
    [
        pytest.param((), 1, 52190818, id="one-gpu-by-default"),
        pytest.param(("--gpus", "2"), 2, TWO_GPUS["id"], id="two-gpus-asked"),
    ],
)
def test_the_gpu_count_a_rental_asks_for_reaches_the_search_the_rule_and_the_record(
    tmp_path, stand_in, offer, command, flags, count, rented
):
    """run and keep ask the provider for offers of the GPU count --gpus names, one by default, pass over an offer of
    another count and keep the count in the rental's record. Offered a one-GPU host at 0.47 USD an hour and a two-GPU
    host at 0.90, a rental asking for two rents the dearer two-GPU host. A search that kept asking for one GPU finds no
    box of two, and a rule that let the one-GPU host through rents a box with one GPU."""
    cli, run_dir = tmp_path / "cli", tmp_path / "run"
    stand_in(cli, [], offers=[offer, offer | TWO_GPUS], created=NEVER_STARTED)

    stopped = gpu_run.main(rental(command, run_dir, cli, *flags))

    (search,) = calls(cli, "search", "offers")
    record = json.loads((run_dir / "rental.json").read_text(encoding="utf-8"))
    asked = f"num_gpus={count}" in search[2].split()
    assert (stopped, asked, record["offer"], record["gpus"]) == (3, True, rented, count)


@pytest.mark.model
@pytest.mark.assertion("RENTAL-19")
@pytest.mark.usefixtures("repository", "no_vast_cli_on_path")
@pytest.mark.parametrize("command", ["run", "keep"])
@pytest.mark.parametrize("value", ["0", "-1", "1.5", "two"], ids=["zero", "negative", "fractional", "nonnumeric"])
def test_a_gpu_count_that_is_no_whole_number_above_zero_is_refused_at_parse(tmp_path, stand_in, offer, command, value):
    """run and keep refuse a --gpus of 0, -1, 1.5 or two as a usage error, exit 2, before the run folder is made or
    any call reaches the provider, since the search would ask for a box with no GPU or for a count no box has."""
    cli, run_dir = tmp_path / "cli", tmp_path / "run"
    stand_in(cli, [], offers=[offer], created=NEVER_STARTED)

    with pytest.raises(SystemExit, match=r"^2$"):
        gpu_run.main(rental(command, run_dir, cli, "--gpus", value))

    assert (calls(cli), run_dir.exists()) == ([], False)
