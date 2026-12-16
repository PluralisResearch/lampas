"""The checks and terms of a gpu-run run given `--checkpoint` (`pluralis.testing.gpu_run`): the model must be one the
engine pins, the box's disk must hold its files, and every GPU of the offer must hold its largest stage and the
headroom measured for its card and the model, or a measuring run's own headroom and the drift margin; a measuring run
must be of a model whose checkpoint step measures, on a commit whose registry holds that test. The box downloads the
setup's and the checkpoint's files. A measuring run passes only when its checkpoint record holds the excess of every
stage of its model's cut (`measurement_verdict`), an attached one too, whose model and headroom its record keeps. They
read the engine's checkpoint tables, which load torch, so `gpu_run` imports this module only for such a run.
"""

import math
import subprocess
import tomllib
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import MappingProxyType
from typing import Final, cast

from pluralis.cli.lines import say
from pluralis.cli.provision import DEFAULT_DISK_GB, SETUP_DOWNLOAD_GB
from pluralis.cli.quantities import GIB
from pluralis.cli.rental import PreconditionError, measurement_problems
from pluralis.engine.plugins.checkpoint import Checkpoint
from pluralis.engine.plugins.memory import HEADROOMS, headroom_bytes
from pluralis.testing.fetch import PINNED, pinned_bytes
from pluralis.testing.lanes import REGISTRY_FILE
from pluralis.testing.stage_memory import HEADROOM_TESTS, gpu_bytes, largest_stage_bytes, record_names

# why: the card behind each GPU name of vast's offers, by its CUDA name as the gpu-facts.json of a run rented under
# that GPU name recorded it; a card's measured headroom is kept under its CUDA name (`pluralis.engine.plugins.memory`)
CARDS: Final[Mapping[str, str]] = MappingProxyType(
    {"RTX 4090": "NVIDIA GeForce RTX 4090", "RTX PRO 6000 S": "NVIDIA RTX PRO 6000 Blackwell Server Edition"}
)


def checkpoint_disk_gb(checkpoint: Checkpoint) -> int:
    """The disk in GB a box needs to run the checkpoint step on `checkpoint`: the setup's, the checkpoint's files',
    and the oracle's converted copy of its largest file, each rounded up."""
    largest = max(pinned.size_bytes for pinned in (checkpoint.index, *checkpoint.shards))
    return DEFAULT_DISK_GB + math.ceil(pinned_bytes(checkpoint) / 1e9) + math.ceil(largest / 1e9)


def run_download_gb(checkpoint: Checkpoint | None) -> float:
    """The GB a run's box downloads, the one source of the rule's and the estimate's download: the setup's, and the
    files of the checkpoint it fetches, if any."""
    return SETUP_DOWNLOAD_GB + (pinned_bytes(checkpoint) / 1e9 if checkpoint is not None else 0.0)


def checked_disk(model: str, disk_gb: int) -> Checkpoint:
    """The checkpoint the engine pins for `model`. Refuse a run whose checkpoint the engine does not pin, and one whose
    box would be too small to hold it."""
    checkpoint = PINNED.get(model)
    if checkpoint is None:
        reason = f"{model!r} has no pinned checkpoint; the pinned models are {sorted(PINNED)}"
        raise PreconditionError(reason)
    need = checkpoint_disk_gb(checkpoint)
    if disk_gb < need:
        reason = (
            f"--checkpoint {model} needs --disk-gb {need} at least, for the setup, the checkpoint's files and the "
            f"oracle's converted copy of its largest file"
        )
        raise PreconditionError(reason)
    return checkpoint


def gpu_clauses(commit: str) -> frozenset[str]:
    """The ids of the clauses the registry at `commit` holds for the gpu lane, read from that commit's
    `contracts/assertions.toml` as data, so a run is judged by the commit it ships while none of that commit's code
    runs here; a commit without the registry holds none."""
    shown = subprocess.run(("git", "show", f"{commit}:{REGISTRY_FILE}"), capture_output=True, text=True, check=False)
    if shown.returncode != 0:
        return frozenset()
    entries: object = tomllib.loads(shown.stdout).get("assertion", [])
    listed = cast("list[object]", entries) if isinstance(entries, list) else []
    tables = [cast("dict[str, object]", entry) for entry in listed if isinstance(entry, dict)]
    return frozenset(
        str(table["id"])
        for table in tables
        if isinstance(table.get("lanes"), list) and "gpu" in cast("list[object]", table["lanes"])
    )


def checked_headroom(model: str, measuring: int | None, commit: str) -> int | None:
    """A measuring run's headroom in bytes, `measuring` from its `--measure-headroom-gib`, or None for a run held to
    the measured headroom. A measuring run of a model whose checkpoint step has no memory test
    (`stage_memory.HEADROOM_TESTS`) is refused, and so is one whose `commit`, the one the box runs, registers none for
    the gpu lane, since it would cap and record nothing."""
    if measuring is None:
        return None
    if model not in HEADROOM_TESTS:
        reason = (
            f"{model}'s checkpoint step has no memory test, so a measuring run would measure nothing; the models it "
            f"measures are {sorted(HEADROOM_TESTS)}"
        )
        raise PreconditionError(reason)
    clause = HEADROOM_TESTS[model].clause
    if clause not in gpu_clauses(commit):
        reason = (
            f"{commit[:12]} registers no {clause}, {model}'s memory test, for the gpu lane, so its checkpoint step "
            "would measure nothing"
        )
        raise PreconditionError(reason)
    return measuring


def checked_gpu(model: str, gpus: Sequence[str] | None, measuring: int | None) -> dict[str, int]:
    """The GPU memory in bytes a checkpoint run of `model` needs on each GPU named, the floor the rule holds an offer
    of that GPU to: the largest stage and the headroom measured for the GPU's card and the model, or in a measuring
    run the headroom it names, `measuring` bytes, and the drift margin. A run that names no GPU is refused with the
    largest stage, since no default GPU is assumed to hold a stage, and a GPU of no known card, or whose card no run
    measured for the model, is refused by name."""
    largest = largest_stage_bytes(model)
    if not gpus:
        reason = (
            f"--checkpoint {model} takes no default GPU; name one with --gpu whose memory holds its largest stage's "
            f"{largest / GIB:.1f} GiB and the headroom measured for its card"
        )
        raise PreconditionError(reason)
    if measuring is not None:
        need = largest + headroom_bytes(measuring)
        say(
            f"a measuring run: every GPU of an offer must hold {need / GIB:.1f} GiB for {model}'s largest stage, the "
            f"{measuring / GIB:.2f} GiB headroom and the drift margin"
        )
        return dict.fromkeys(gpus, need)
    unknown = sorted(set(gpus) - CARDS.keys())
    if unknown:
        reason = (
            f"no card is known for the GPU names {unknown}, so no measured headroom applies; the known are "
            f"{sorted(CARDS)}, and a measuring run (--measure-headroom-gib) can rent any GPU"
        )
        raise PreconditionError(reason)
    unmeasured = sorted({CARDS[gpu] for gpu in gpus if (CARDS[gpu], model) not in HEADROOMS})
    if unmeasured:
        reason = f"no run measured the headroom of {model} on {', '.join(unmeasured)}; a measuring run rents for it"
        raise PreconditionError(reason)
    floors = {gpu: gpu_bytes(model, CARDS[gpu]) for gpu in gpus}
    for gpu, need in floors.items():
        say(f"every GPU of an {gpu} offer must hold {need / GIB:.1f} GiB for {model}'s largest stage and its headroom")
    return floors


def measurement_verdict(results: Path, model: str) -> list[str]:
    """Why a measuring run of `model` whose results are copied to `results` shows no measurement, or nothing when it
    shows one: its checkpoint record holds its memory test's (`stage_memory.HEADROOM_TESTS`) record of exactly the
    stages of the model's cut, by the names the test gives them (`stage_memory.record_names`), each with its excess."""
    return measurement_problems(results, HEADROOM_TESTS[model].clause, record_names(model))
