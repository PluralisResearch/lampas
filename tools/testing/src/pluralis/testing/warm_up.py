"""The kernel warm-up of a GPU box's setup, `tools/warm-kernels`, starts each stage the box will serve once before a
ring starts it, so every kernel the stage's start compiles, at the real stage's shapes, is in the box's kernel cache,
and the ring's own start of the stage loads each one instead of compiling it.

The command's caller is the ring launcher's GPU-stage setup (`pluralis.cli.gpu_stage`), which runs it after the
stage's files land on the box and before the stage starts, once per setting its driver serves. `tools/gpu-setup` cannot
be the caller, since it runs before any checkpoint is on the box.

Usage, from the repository root once the stage's checkpoint files are on the box:

    tools/warm-kernels MODEL_ID FOLDER --record-dir DIR --stage-count N --stage INDEX [--stage INDEX]...
        [--draft-length K] [--greedy]

MODEL_ID names a model whose checkpoint the engine pins and whose plugin runs a stage through graph steps, which its
start captures (`ArchitectureSpec.graph_steps`), FOLDER the folder holding that checkpoint's files
(`tools/fetch-checkpoint`, or a ring box's fetch of its own stage's files), N the stage count of a ring whose cut the
model's plugin records (`registry.RING_CUTS`, the cut a ring of N stages takes), and each INDEX a stage of that cut, 0
for the head, each started once in the order given with its record in `DIR/stage-<INDEX>`, a folder no start has used.
A stage starts as a ring starts it: `python -m pluralis.engine` on the box's GPU through the test kit's launcher
(`pluralis.testing.stage_process`), bound to loopback TCP, under a manifest of the model's cut whose other stages are
endpoints this process binds. Its start reads its checkpoint files, warms its first slot, which captures the slot's
CUDA graphs, and on the tail warms the drafter, so every kernel the stage runs has compiled once it writes
`engine.process.started`; it then opens its link to its successor, takes its predecessor's, and stops when that link
closes. The command waits for each of those steps in the stage's own record, `engine.process.started` and then
`transport.link.opened` to its successor, and looks at the process before each read, so a stage that exits at any step
is named at once, with the reasons its whole record gives. tilelang keeps each kernel it compiles in its cache folder,
`TILELANG_CACHE_DIR` as given or else `~/.tilelang/cache` under the HOME of the process that compiles it
(`/root/.tilelang/cache` on a rented box), under a key of the kernel's code and arguments, the GPU's target and the
tilelang and torch versions, so a later start of the same stage finds every kernel there when it runs as the same user,
with the same `TILELANG_CACHE_DIR` and HOME, from the same environment. DeepGEMM keeps its kernels in its own folder,
`DG_JIT_CACHE_DIR` as given or else the folder its build named, which on a box `tools/gpu-setup` set up with one
checkout is that checkout's `.venv/deep_gemm-jit`, and a V4 stage that keeps `wo_a` in fp8 builds its einsum there, and
one that runs DeepGEMM's dense GEMM builds that GEMM at each served shape, at every row count its frames take as its
kernels bind (`attention.bind_output_latent`, `deep_gemm_fp8.bind`); the files counted below are tilelang's alone. The
command starts each stage with the gpu lane's environment (`tools/lanes.toml`) beside its own, as the gpu lane starts a
stage, since the CUDA backend's deterministic algorithms refuse a stage's first matrix product without cuBLAS's fixed
workspace (`pluralis.engine.backends.cuda`). Each stage gets one line: the seconds from its manifest's delivery to its
`engine.process.started`, the seconds of them its checkpoint's load took by its own record (`engine.weights.loaded`),
and the files its start added to the cache folder of the stage's own environment.

Exit 0 when every stage named started, reported ready and stopped; 1 when one did not, named with what failed, its exit
status and the failure reasons its record gives, and no stage after it started; 2 when the command was refused before
any stage started: a model without a warm-up cut, a stage count its plugin cuts no ring at, a stage outside the cut or
named twice, or a stage's record folder that exists. Before the first start the command makes each stage's record
folder, only where none exists, so two commands never write one record; a refused command removes the empty folders it
made.

Precedent: SGLang's `sglang.compile_deep_gemm`, which runs the server's warm-up once before serving so DeepGEMM's JIT
kernels are in their disk cache before the first request, and SGLang's fast-recovery roadmap, which counts DeepGEMM's
warm-up, 23 s, among a cold start's costs and gives kernel cache persistence as its cure (the wiki's
`raw/research/scheduling/blogs/lmsys-2026-08-21-sglang-fast-recovery.txt`). Changed: the warm-up is the stage's own
start, so the kernels it compiles are exactly those the ring's start of the stage needs, with no list of shapes to keep
in step with the layer code. Left out: Qwen3.8-27B, whose chunk kernels compile for the prefill chunk a ring's profile
gives, so its warm-up waits for its ring's profile; and the check that a start after the warm-up compiles nothing,
which WARM-1 holds on a rented box.
"""

import argparse
import json
import os
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from types import MappingProxyType
from typing import Final, cast

import torch

from pluralis.cli.lines import say
from pluralis.cli.ring_cut import MANIFEST_FILE, prefill_chunk
from pluralis.cli.stage_records import StageStartError
from pluralis.contracts.manifest import EpochManifest, Stage
from pluralis.engine.config import LINK_CLOSE_TIMEOUT_S, LINK_OPEN_TIMEOUT_S
from pluralis.engine.plugins.registry import CHECKPOINTS, RING_CUTS, model_plugin
from pluralis.telemetry.catalog import EventName
from pluralis.telemetry.sink import EVENTS_FILE
from pluralis.testing.lanes import find_root, load_lanes
from pluralis.testing.manifests import profile, stage_address, write_manifest
from pluralis.testing.stage_process import LOCALHOST, StageProcess, stage_process_environment
from pluralis.transport import Transport, TransportError

# why: the variable tilelang reads its cache folder from, as given, and the folder it takes when the variable is unset,
# its ~ expanded in the process that compiles (tilelang 0.1.15's env.py), read here so the command counts the files of
# the folder a stage it starts uses without importing tilelang
CACHE_VARIABLE: Final = "TILELANG_CACHE_DIR"
DEFAULT_CACHE: Final = "~/.tilelang/cache"
# why: by model id and stage count, the cuts of the test rings of each model whose stage start compiles its kernels, a
# pinned checkpoint's whose plugin runs graph steps, since a box serves a stage of its ring's cut
CUTS: Final[Mapping[str, Mapping[int, tuple[range, ...]]]] = MappingProxyType(
    {
        model: cuts
        for model, cuts in RING_CUTS.items()
        if model in CHECKPOINTS and model_plugin(model).spec(model).graph_steps
    }
)
DEVICE: Final = torch.device("cuda")
# why: the lane whose environment every GPU stage process needs, as the gpu lane's tests and the stages they start have
GPU_LANE: Final = "gpu"
# units: seconds. A start that has not reported ready within BUILD_BOUND_S has hung: a V4 Flash 0731 stage's first
# start on an empty kernel cache reported ready 162 to 194 s after its manifest on an RTX PRO 6000 with 16 cores, 48 to
# 64 s of it its checkpoint's load and 114 to 131 s its kernels' first compiles, so the bound leaves room for a box
# with half the cores and half the disk's speed, and a start on a warm cache, 58 to 74 s, is far inside it
BUILD_BOUND_S: Final = 900.0
# units: seconds between two looks at a starting stage's record
POLL_S: Final = 0.25
# why: the events of a stage's record the warm-up waits for, by the fields that name them: the stage's report that its
# build is over, then its report that its link to its successor is open
READY_REPORT: Final[Mapping[str, str]] = MappingProxyType({"event_name": EventName.ENGINE_PROCESS_STARTED.value})
SUCCESSOR_LINK: Final[Mapping[str, str]] = MappingProxyType(
    {"event_name": EventName.TRANSPORT_LINK_OPENED.value, "direction": "outbound"}
)
RING_ID: Final = "warm-up"
EXIT_WARMED, EXIT_FAILED, EXIT_REFUSED = 0, 1, 2
_MS_PER_S: Final = 1000


@dataclass(frozen=True, slots=True, kw_only=True)
class Start:
    """One start of a stage process: when its manifest was delivered, when its record says it wrote
    `engine.process.started`, once its build was over, the seconds its checkpoint's load took by that record, none for
    a stage that draws its weights, the kernel cache folder of the stage's own environment, and each file the start
    added to that folder, by its path in it."""

    delivered: datetime
    reported: datetime
    load_s: float
    cache: Path
    added: frozenset[str]

    @property
    def ready_s(self) -> float:
        """The seconds from the manifest's delivery to the stage's report that it is ready."""
        return (self.reported - self.delivered).total_seconds()

    @property
    def past_load_s(self) -> float:
        """The seconds the stage's build took past its checkpoint's load: its kernels' first loads, its first slot's
        warm-up and captures and, on the tail, the drafter's warm-up."""
        return self.ready_s - self.load_s


def node_id(index: int) -> str:
    """The node id of stage `index` in a warm-up's manifest, which also names its record folder."""
    return f"stage-{index}"


def kernel_cache(environment: Mapping[str, str]) -> Path:
    """The folder tilelang keeps its kernels in for a process with `environment`, which holds this process's variables
    as a stage's does: TILELANG_CACHE_DIR as given, or else DEFAULT_CACHE with its ~ that environment's HOME, joined
    as the process's own `os.path.expanduser` joins them, or the user's home when no HOME is set."""
    if CACHE_VARIABLE in environment:
        return Path(environment[CACHE_VARIABLE])
    home = environment.get("HOME")
    if home is None:
        return Path(DEFAULT_CACHE).expanduser()
    return Path(home.rstrip("/") + DEFAULT_CACHE.removeprefix("~"))


def cache_files(folder: Path) -> frozenset[str]:
    """Every file under `folder`, by its path relative to it; none when the folder does not exist yet. A folder under
    it that cannot be listed raises its OSError, which names it, so no count comes from part of the cache."""
    if not folder.is_dir():
        return frozenset()
    walked = folder.walk(on_error=_raised)
    return frozenset(str((root / name).relative_to(folder)) for root, _, names in walked for name in names)


def _raised(error: OSError) -> None:
    """Path.walk's handler for a folder it cannot list: raise the error, where the walk would skip the folder."""
    raise error


def cut_manifest(
    model_id: str,
    cut: Sequence[range],
    addresses: Sequence[str],
    *,
    draft_length: int | None = None,
    greedy: bool = False,
) -> EpochManifest:
    """The manifest of `model_id`'s ring over `cut`, each stage at the transport address of `addresses` in its place,
    the coordinator on the tail, under the model's profile (`manifests.profile`) at `draft_length` as K, by default
    the most drafts the model's plugin takes (`ArchitectureSpec.draft_block_size`), and the prefill chunk the model's
    test rings serve (`ring_cut.prefill_chunk`), a greedy test ring's with `greedy`, so a stage warms at the shapes the
    ring's own start of it takes."""
    spec = model_plugin(model_id).spec(model_id)
    drafts = spec.draft_block_size if draft_length is None else draft_length
    stages = tuple(
        Stage(node_id=node_id(index), layer_start=layers.start, layer_end=layers.stop, address=stage_address(address))
        for index, (layers, address) in enumerate(zip(cut, addresses, strict=True))
    )
    return EpochManifest(
        version=1,
        ring_id=RING_ID,
        ring_epoch=1,
        model_id=model_id,
        model_layer_count=spec.layer_count,
        stages=stages,
        coordinator_stage=len(stages) - 1,
        profile=profile(
            model_id=model_id,
            draft_length=drafts,
            prefill_chunk_positions=prefill_chunk(model_id),
            test_ring_greedy=greedy,
        ),
    )


def start_once(  # noqa: PLR0913  # why: the stage, where it reads and records, and the setting's two terms
    model_id: str,
    cut: Sequence[range],
    stage: int,
    record_dir: Path,
    *,
    device: torch.device,
    folder: Path | None,
    environment: Mapping[str, str] | None = None,
    draft_length: int | None = None,
    greedy: bool = False,
) -> Start:
    """Start stage `stage` of `model_id`'s `cut`, two stages or more, once as a stage process on `device`, with this
    process's environment and `environment` over it, at the setting `draft_length` and `greedy` give
    (`cut_manifest`), its record in `record_dir`, a folder no start has used, reading
    its checkpoint from `folder`, None for a model without one; the other stages are endpoints bound here. Once the
    stage reports ready it opens its link to its successor, and its predecessor's link opens and closes, so it stops
    by itself. The start's figures count the files it added to the kernel cache folder that the stage's own
    environment names. A start that fails raises `StageStartError` once the stage process has ended, with its exit
    status and the failure reasons its whole record gives: a stage that exits before it reports ready or before it
    then opens its link to its successor, one that takes longer than BUILD_BOUND_S to report ready or
    LINK_OPEN_TIMEOUT_S more to open that link, which is stopped there, one whose manifest's delivery, links or stop
    fail on it, and one that stops with a nonzero exit status."""
    cache = kernel_cache(stage_process_environment(environment))
    before = cache_files(cache)
    peers = {index: Transport("tcp", LOCALHOST) for index in range(len(cut)) if index != stage}
    successor, predecessor = peers[(stage + 1) % len(cut)], peers[(stage - 1) % len(cut)]
    with StageProcess.start(
        node_id(stage), "tcp", record_dir, device=device, checkpoint_folder=folder, environment=environment
    ) as process:
        addresses = [process.address if index == stage else peers[index].address for index in range(len(cut))]
        ring = cut_manifest(model_id, cut, addresses, draft_length=draft_length, greedy=greedy)
        path = write_manifest(ring, record_dir / MANIFEST_FILE)
        delivered = datetime.now(UTC)
        try:  # boundary: a stage that ends or hangs mid-start fails its stdin, a link or the stop's wait
            process.deliver(path)
            ready = _awaited(process, record_dir, READY_REPORT, BUILD_BOUND_S, "report ready")
            _awaited(process, record_dir, SUCCESSOR_LINK, LINK_OPEN_TIMEOUT_S.value, "open its link to its successor")
            from_stage = successor.accept(LINK_OPEN_TIMEOUT_S.value)
            to_stage = predecessor.open(process.address, LINK_OPEN_TIMEOUT_S.value)
            to_stage.close(LINK_CLOSE_TIMEOUT_S.value)
            from_stage.close(LINK_CLOSE_TIMEOUT_S.value)
            # why: a stage whose predecessor's link closes stops by itself, which closing its input first would race
            status = process.wait()
        except (BrokenPipeError, TimeoutError, TransportError, subprocess.TimeoutExpired) as error:
            raise _failure(
                process, record_dir, f"failed the warm-up's call with {type(error).__name__}: {error}"
            ) from error
    if status != 0:
        raise _failure(process, record_dir, "stopped after it reported ready")
    loads = [event for event in _record(record_dir) if event["event_name"] == EventName.ENGINE_WEIGHTS_LOADED.value]
    load_ms = sum(int(cast("int", event["load_ms"])) for event in loads)
    reported = datetime.fromisoformat(str(ready["ts"]))
    added = cache_files(cache) - before
    return Start(delivered=delivered, reported=reported, load_s=load_ms / _MS_PER_S, cache=cache, added=added)


def _awaited(
    process: StageProcess, record_dir: Path, fields: Mapping[str, str], bound_s: float, step: str
) -> dict[str, object]:
    """The first event of the stage's record with `fields`, once it is written; `StageStartError`, naming the `step`
    that event marks, when the process exits first or when `bound_s` passes first. Each look reads the record after it
    polls the process, so a record read once the process is seen to have exited holds every event it wrote."""
    deadline = time.monotonic() + bound_s
    while time.monotonic() < deadline:
        status = process.poll()
        for event in _record(record_dir):
            if all(event.get(name) == value for name, value in fields.items()):
                return event
        if status is not None:
            raise _failure(process, record_dir, f"exited before it could {step}")
        time.sleep(POLL_S)
    raise _failure(process, record_dir, f"did not {step} within {bound_s:.0f} s and was stopped")


def _failure(process: StageProcess, record_dir: Path, why: str) -> StageStartError:
    """The error naming a stage process whose start failed for `why`, with its exit status and every failure reason
    its record gives, both read once the process has ended; one still running is stopped first, and killed past the
    stop bound (`StageProcess.close`)."""
    process.close()
    failed = EventName.ENGINE_PROCESS_FAILED.value
    reasons = [event["reason"] for event in _record(record_dir) if event["event_name"] == failed]
    status = process.poll()
    return StageStartError(
        record_dir, f"{why}, with exit status {status} and the failure reasons {reasons} in its record"
    )


def _record(record_dir: Path) -> list[dict[str, object]]:
    """Each whole line of the stage's event record, parsed; a line the stage is still writing waits for the next look,
    and a record not made yet has none."""
    path = record_dir / EVENTS_FILE
    if not path.exists():
        return []
    *whole, _ = path.read_text(encoding="utf-8").split("\n")
    return [cast("dict[str, object]", json.loads(line)) for line in whole]


def stage_environment() -> dict[str, str]:
    """The variables of the gpu lane's environment that this process does not set, which a GPU stage it starts gets
    beside its own, as the lane's plugin sets them for each test."""
    lane = load_lanes(find_root(Path(__file__).resolve().parent))[GPU_LANE]
    return {name: value for name, value in lane.env.items() if name not in os.environ}


def warm_up(
    model_id: str,
    cut: Sequence[range],
    folder: Path,
    stages: Sequence[int],
    record_dir: Path,
    *,
    draft_length: int | None = None,
    greedy: bool = False,
) -> list[Start]:
    """Start each of `stages` of `model_id`'s `cut` once on the GPU with the gpu lane's environment, in order, at the
    setting `draft_length` and `greedy` give, reading its checkpoint from `folder`, each record in `record_dir`, and
    say each start's figures; the starts. A stage whose start fails raises `StageStartError`, and no later one does."""
    environment = stage_environment()
    starts: list[Start] = []
    for index in stages:
        layers, place = cut[index], record_dir / node_id(index)
        start = start_once(
            model_id,
            cut,
            index,
            place,
            device=DEVICE,
            folder=folder,
            environment=environment,
            draft_length=draft_length,
            greedy=greedy,
        )
        took = f"ready {start.ready_s:.1f} s after its manifest, {start.load_s:.1f} s of it its checkpoint's load"
        added = f"its start added {len(start.added)} files to {start.cache}"
        say(f"stage {index}, layers {layers.start} to {layers.stop - 1} of {model_id}: {took}; {added}")
        starts.append(start)
    return starts


def parse_arguments(argv: Sequence[str]) -> argparse.Namespace:
    """The command line: the model, the checkpoint's folder, the record folder and each stage to warm."""
    parser = argparse.ArgumentParser(
        prog="tools/warm-kernels", description="Start each stage a box will serve once, so its kernels compile."
    )
    parser.add_argument("model", help="a pinned model whose stages run graph steps, with a warm-up cut")
    parser.add_argument("folder", type=Path, help="the folder holding the model's checkpoint files")
    parser.add_argument("--record-dir", type=Path, required=True, help="where each stage's record goes, stage-<i>/")
    parser.add_argument(
        "--stage-count", type=int, required=True, help="the ring's stage count, whose cut the model's plugin records"
    )
    parser.add_argument(
        "--stage", type=int, action="append", required=True, help="a stage of the ring's cut, 0 for the head"
    )
    parser.add_argument(
        "--draft-length", type=int, help="K of the ring this warms for; by default the most drafts its plugin takes"
    )
    parser.add_argument("--greedy", action="store_true", help="warm for a greedy test ring's start")
    return parser.parse_args(argv)


def refusal(args: argparse.Namespace) -> str | None:
    """Why the command must start no stage, or None: a model without a warm-up cut, a stage count its plugin cuts no
    ring at, or a stage outside the cut or named twice."""
    cuts = CUTS.get(args.model)
    if cuts is None:
        return f"{args.model!r} has no warm-up cut; the models with one are {sorted(CUTS)}"
    cut = cuts.get(args.stage_count)
    if cut is None:
        return f"{args.model}'s plugin cuts its rings at {sorted(cuts)} stages, not {args.stage_count}"
    stages: list[int] = args.stage
    outside = sorted({index for index in stages if not 0 <= index < len(cut)})
    if outside:
        return f"{args.model}'s cut has stages 0 to {len(cut) - 1}, not {outside}"
    if len(set(stages)) != len(stages):
        return f"the stages {stages} name a stage twice"
    return None


def claim(record_dir: Path, stages: Sequence[int]) -> str | None:
    """Make the record folder of each of `stages` in `record_dir`, each only where none exists, so the folders are
    this command's alone and no other command's start, earlier or at the same moment, writes into one; or, at the first
    that exists, remove the folders this call made, still empty, and say why the command must start no stage."""
    made: list[Path] = []
    for index in stages:
        place = record_dir / node_id(index)
        if not _made(place):
            for folder in reversed(made):
                folder.rmdir()
            return f"{place} already exists; a start's record goes in a folder no other command has made"
        made.append(place)
    return None


def _made(folder: Path) -> bool:
    """Whether `folder` was made here, now, with any parent it lacks; False when it exists, made by another command
    before or at the same moment, since one folder is made once."""
    try:  # boundary: a record folder that exists refuses the command, which makes each folder only where none is
        folder.mkdir(parents=True)
    except FileExistsError:
        return False
    return True


def main(argv: Sequence[str]) -> int:
    """Warm each stage named, in order, and report each; refuse before any start a run that `refusal` names or whose
    record folders `claim` cannot make."""
    args = parse_arguments(argv)
    refused = refusal(args)
    if refused is None:
        refused = claim(args.record_dir, args.stage)
    if refused is not None:
        say(f"refused: {refused}")
        return EXIT_REFUSED
    try:  # boundary: a stage whose start fails is named with its reason in one line, and no later stage starts
        warm_up(
            args.model,
            CUTS[args.model][args.stage_count],
            args.folder.resolve(),
            args.stage,
            args.record_dir.resolve(),
            draft_length=args.draft_length,
            greedy=args.greedy,
        )
    except StageStartError as error:
        say(str(error))
        return EXIT_FAILED
    return EXIT_WARMED


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
