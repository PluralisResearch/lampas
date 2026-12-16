"""A DeepSeek V4 stage loaded on a CUDA device builds every kernel its frames launch and captures every step its first
slot can meet before it's returned (V4WARM-2), in the gpu lane.

The tiny V4 in V4 Flash's weight formats, its eight layers as one stage at K = 3 and prompt chunks of 32 positions,
the width at which its experts run on MegaMoE, loads on the GPU with graphs as a stage process loads it. Then a prompt
of 44 positions (one chunk of 32, then the last 12 in verify-width pieces), a decode position and a verify frame run
on the slot the load warmed and handed back, and again on a second session's slot made while the first is held.
Meanwhile Triton's post-compile hook, tilelang's `JITImpl.compile` and CuTe DSL's `cute.compile`, MegaMoE's build,
which each run once a kernel at each miss of the process's own cache, name every kernel built, and the backend's
report names its live graphs. The gpu lane runs its tests in one process, where an earlier test may have built a
kernel at a shape the stage shares, which this test then doesn't see; run alone, it sees every build.
"""

import dataclasses
import importlib
from collections import Counter
from collections.abc import Callable
from typing import Final

import pytest
import torch

from pluralis.cli.ring_cut import DEEPSEEK_V4_TINY
from pluralis.engine.backends.cuda import CudaBackend
from pluralis.engine.plugins.deepseek_v4.plugin import DeepSeekV4Plugin
from pluralis.engine.ports import StageModelPort
from pluralis.testing.manifests import RingStage, manifest, profile

CUDA: Final = torch.device("cuda", 0)
K: Final = 3
# why: the prompt chunk at which the tiny quantised V4's experts run on MegaMoE (`megamoe.MIN_ROWS`)
CHUNK: Final = 32
# why: tokens 1 onwards, where the load's warm-up runs token 0 alone; a prompt of a chunk and 12 more positions, then
# a decode position and a verify frame of K + 1
PROMPT: Final = tuple(range(1, CHUNK + 13))
DRAFTS: Final = tuple(range(CHUNK + 14, CHUNK + 15 + K))
RING: Final = manifest(
    [RingStage(node_id="node-0", address="127.0.0.1:9", layer_start=0, layer_end=8)],
    execution=profile(draft_length=K, prefill_chunk_positions=CHUNK),
    model=dataclasses.replace(DEEPSEEK_V4_TINY, model_id="deepseek-v4-tiny-quantised"),
)


@pytest.fixture(scope="module")
def backend() -> CudaBackend:
    """The CUDA backend with graphs, as the composition root makes it for a V4 stage, at the plugin's bound."""
    return CudaBackend(CUDA, graphs=True, graph_bound=DeepSeekV4Plugin().graph_count(RING, 0))


@pytest.fixture(scope="module")
def stage(backend: CudaBackend) -> StageModelPort:
    """The tiny quantised V4's eight layers as the one stage of a ring, loaded on the GPU."""
    return DeepSeekV4Plugin().load_stage(RING, 0, backend)


@pytest.fixture
def builds(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Each kernel Triton, tilelang or CuTe DSL builds in the process from here on, by name."""
    built: list[str] = []
    triton = importlib.import_module("triton")
    monkeypatch.setattr(triton.knobs.runtime, "jit_post_compile_hook", lambda **hook: built.append(hook["repr"]))
    jit = importlib.import_module("tilelang.jit")
    compile_tilelang: Callable[..., object] = jit.JITImpl.compile

    def tilelang(impl: object, *args: object, **kwargs: object) -> object:
        built.append(f"tilelang {impl!r}")
        return compile_tilelang(impl, *args, **kwargs)

    cute = importlib.import_module("cutlass.cute")
    compile_cute: Callable[..., object] = cute.compile

    def cute_dsl(kernel: object, *args: object, **kwargs: object) -> object:
        built.append(f"cute {kernel!r}")
        return compile_cute(kernel, *args, **kwargs)

    monkeypatch.setattr(jit.JITImpl, "compile", tilelang)
    monkeypatch.setattr(cute, "compile", cute_dsl)
    return built


def serve(stage: StageModelPort, state: object) -> None:
    """The prompt, a decode position and a verify frame on `state`, a session the stage holds."""
    stage.prefill(state, 0, PROMPT, None)
    stage.run(state, len(PROMPT), [len(PROMPT) + 1], None)
    stage.run(state, len(PROMPT) + 1, DRAFTS, None)


@pytest.mark.assertion("V4WARM-2")
def test_a_loaded_v4_stage_builds_no_kernel_and_captures_nothing_on_its_first_slot(stage, backend, builds):
    """A prompt's chunk of 32 positions and its last 12, a decode position and a verify frame build no kernel, on slot
    0, which the load warmed at its 6 decode keys, 19 verify chunks and 3 prompt chunks (`variants.slot_keys`) before
    any frame, and so captures nothing, or on a second session's slot 1, which captures its steps there. A stage loaded
    without the chunks' warm-up builds MegaMoE's split kernel and Triton's kernels at the chunk's rows in the first
    request, inside its plan's deadline, as V4 Flash's stages did in run fa1c, and captures slot 0's chunks there."""
    before = {(graph.family, graph.key) for graph in backend.report().graphs}
    first = stage.new_state(K)
    serve(stage, first)
    second = stage.new_state(K)
    serve(stage, second)
    stage.release_state(first)
    stage.release_state(second)
    added = {(graph.family, graph.key) for graph in backend.report().graphs} - before
    warmed = Counter(family for family, key in before if key[0] == 0)
    assert (builds, len(before), warmed) == ([], 28, {"decode": 6, "verify-chunk": 19, "prefill-chunk": 3})
    assert sorted({key[0] for _, key in added}) == [1]
