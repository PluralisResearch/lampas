"""Schedules of frames through a real checkpoint's stages, one stage at a time on one GPU, each stage loaded as a stage
process loads it, for the gpu lane's checkpoint step (VERIFY-1, DRAFTS-1 and MEM-1's served state on V4 Flash,
QVERIFY-1, QDRAFTS-1 and QROLLBACK-1 on Qwen3.8-27B).

A schedule is the calls one session makes on a stage, in order, each a prompt chunk (`StageModelPort.prefill`) or a
decode or verify frame (`StageModelPort.run`) with its first position and its tokens. `chained_rows` runs every
schedule on each stage of a ring's manifest in ring order, each schedule on a fresh state that it releases, the head
on the schedule's tokens and every later stage on the rows the stage before computed for the same call, as a ring's
stages pass a frame on, and keeps each call's rows on the host: a stage's hidden rows, or the tail's logits. A
caller's `on_load` sees each stage once it's loaded and before its schedules run, to read what the load built. Each
stage is built as the composition root builds a stage process's (`pluralis.engine.composition_root`, which only the
process entry point and the ring launcher import): a plugin of the model on the checkpoint folder, made fresh per stage
as each stage process makes its own, the CUDA backend of the device asked for graphs when the plugin's steps run
through them, up to the plugin's `graph_count` for the stage, and `ModelPlugin.load_stage`, so the stage computes on
the served recipe, its kernels, levers and verify path as the defaults choose them. A stage is freed before the next
loads, since no two of a real model's stages fit one card.

Precedent: the checkpoint step's stage turns (`node/engine/tests/gpu/test_v4_stages.py`, `plugin_frames`, and
`test_qwen_stages.py`, `plugin_side`), which run one stage at a time on the GPU, each on the stage before's rows of
the same frame. Kept: the turn order and the rows kept on the host. Left out: their allocator caps, kernel gates and
oracle cuts, which MEM-1, QMEM-1, KERNEL-1, QKERNEL-1, MODEL-1 and QMODEL-1 hold.
"""

import gc
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor

from pluralis.contracts.manifest import EpochManifest
from pluralis.engine.backends.cuda import CudaBackend
from pluralis.engine.ports import ModelPlugin, StageModelPort
from pluralis.telemetry.sink import EVENTS_FILE, Sink, open_sink


@dataclass(frozen=True, slots=True, kw_only=True)
class Call:
    """One call a session makes on a stage: a prompt chunk, or a decode or verify frame, from `start` on `tokens`."""

    start: int
    tokens: tuple[int, ...]
    prefill: bool = False


type Schedule = tuple[Call, ...]
# why: rows[name][stage][call], each call's rows on the host as the stage computed them
type Rows = dict[str, list[list[Tensor]]]
# why: a plugin of the model on the checkpoint folder, its loads reported to the sink, as the composition root makes it
type PluginOf = Callable[[Path, Sink], ModelPlugin]
# why: what a caller reads from a stage once it's loaded, before its schedules run, given the stage's index
type OnLoad = Callable[[int, StageModelPort], None]


class NoRowsError(RuntimeError):
    """A stage call that returned neither hidden rows nor logits, which every stage's call returns one of."""

    def __init__(self, stage: int, call: Call) -> None:
        super().__init__(f"stage {stage} returned no rows for the call from {call.start}")


def stage_rows(
    model: StageModelPort,
    index: int,
    schedules: Mapping[str, Schedule],
    inputs: Rows | None,
    *,
    draft_length: int,
    device: torch.device,
) -> dict[str, list[Tensor]]:
    """Each schedule's rows of every call on `model`, the stage at `index`, each schedule on a fresh state at K =
    `draft_length`; a stage after the head takes the stage before's rows of the same call from `inputs`."""
    produced: dict[str, list[Tensor]] = {}
    for name, schedule in schedules.items():
        state = model.new_state(draft_length)
        rows: list[Tensor] = []
        for number, call in enumerate(schedule):
            hidden = None if inputs is None else inputs[name][-1][number].to(device)
            compute = model.prefill if call.prefill else model.run
            output = compute(state, call.start, list(call.tokens), hidden)
            computed = output.hidden if output.logits is None else output.logits
            if computed is None:
                raise NoRowsError(index, call)
            rows.append(computed.cpu())
        model.release_state(state)
        produced[name] = rows
    return produced


def chained_rows(
    ring: EpochManifest,
    plugin_of: PluginOf,
    checkpoint_folder: Path,
    schedules: Mapping[str, Schedule],
    record_dir: Path,
    device: torch.device,
    *,
    on_load: OnLoad | None = None,
) -> Rows:
    """Every schedule through every stage of `ring` in turn on `device`, each stage built as a stage process builds it,
    by a plugin `plugin_of` makes on `checkpoint_folder`, its loads reported under `record_dir / stage-<i>`, handed to
    `on_load` with its index once it's loaded, and freed before the next."""
    rows: Rows = {name: [] for name in schedules}
    for index in range(len(ring.stages)):
        plugin = plugin_of(checkpoint_folder, open_sink(record_dir / f"stage-{index}" / EVENTS_FILE))
        graphs, bound = plugin.spec(ring.model_id).graph_steps, plugin.graph_count(ring, index)
        backend = CudaBackend(device, graphs=graphs, graph_bound=bound)
        model = plugin.load_stage(ring, index, backend)
        if on_load is not None:
            on_load(index, model)
        produced = stage_rows(
            model, index, schedules, rows if index else None, draft_length=ring.profile.draft_length, device=device
        )
        for name, computed in produced.items():
            rows[name].append(computed)
        del model, backend, plugin
        gc.collect()
        torch.cuda.empty_cache()
    return rows
