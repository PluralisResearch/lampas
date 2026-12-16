"""A MiMo-V2 stage loaded on a CUDA device builds every kernel its frames launch and captures the graph of every width
before it's returned (MWARM-1), in the gpu lane.

The tiny MiMo's whole model, layers 0 to 7 with its dense first layer, loads as one stage on the GPU with graphs as a
stage process loads it, and then runs one frame of each width a session takes, 1 to 32 positions, on the slot the
load warmed and handed back and on a second session's slot, whose graph of the width is captured at that frame, so the
step's kernels run there on the frame's own tokens. Meanwhile Triton's post-compile hook and tilelang's
`JITImpl.compile`, which each run once a kernel at each miss of the process's own cache, name every kernel built, and
the backend's report names its live graphs. The frames' tokens differ from the load's warm-up, so their routing does
too. The gpu lane runs its tests in one process, where an earlier test may have built a kernel at a shape the stage
shares, which this test then doesn't see; run alone, it sees every build.
"""

import importlib
from collections.abc import Callable
from typing import Final

import pytest
import torch

from pluralis.contracts.manifest import EpochManifest, Stage, TcpAddress
from pluralis.engine.backends.cuda import CudaBackend
from pluralis.engine.plugins.mimo_v2.config import MIMO_V2_TINY_ID, TINY
from pluralis.engine.plugins.mimo_v2.plugin import MiMoV2Plugin
from pluralis.engine.plugins.mimo_v2.state import PROMPT_CHUNK
from pluralis.engine.ports import StageModelPort
from pluralis.testing.manifests import profile

CUDA: Final = torch.device("cuda", 0)
K: Final = 3
WIDTHS: Final = tuple(range(1, PROMPT_CHUNK + 1))
# why: tokens 1 onwards, where the warm-up's frames hold token 0 alone
TOKENS: Final = tuple(range(1, PROMPT_CHUNK + 1))


# why: the tiny MiMo's eight layers as the one stage of a ring
RING: Final = EpochManifest(
    version=1,
    ring_id="ring-1",
    ring_epoch=1,
    model_id=MIMO_V2_TINY_ID,
    model_layer_count=TINY.num_hidden_layers,
    stages=(
        Stage(
            node_id="node-0",
            layer_start=0,
            layer_end=TINY.num_hidden_layers,
            address=TcpAddress(host="127.0.0.1", port=29_700),
        ),
    ),
    coordinator_stage=0,
    profile=profile(draft_length=K, prefill_chunk_positions=PROMPT_CHUNK),
)


@pytest.fixture(scope="module")
def backend() -> CudaBackend:
    """The CUDA backend with graphs, as the composition root makes it for a MiMo stage, at the plugin's bound."""
    return CudaBackend(CUDA, graphs=True, graph_bound=MiMoV2Plugin().graph_count(RING, 0))


@pytest.fixture(scope="module")
def stage(backend: CudaBackend) -> StageModelPort:
    """The tiny MiMo's eight layers as the one stage of a ring, loaded on the GPU."""
    return MiMoV2Plugin().load_stage(RING, 0, backend)


@pytest.fixture
def builds(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Each kernel Triton or tilelang builds in the process from here on, by name."""
    built: list[str] = []
    triton = importlib.import_module("triton")
    monkeypatch.setattr(triton.knobs.runtime, "jit_post_compile_hook", lambda **hook: built.append(hook["repr"]))
    jit = importlib.import_module("tilelang.jit")
    compile_kernel: Callable[..., object] = jit.JITImpl.compile

    def recorded(impl: object, *args: object, **kwargs: object) -> object:
        built.append(f"tilelang {impl!r}{args}")
        return compile_kernel(impl, *args, **kwargs)

    monkeypatch.setattr(jit.JITImpl, "compile", recorded)
    return built


@pytest.mark.assertion("MWARM-1")
@pytest.mark.parametrize("rows", WIDTHS, ids=[f"rows-{rows}" for rows in WIDTHS])
def test_a_loaded_mimo_stage_builds_no_kernel_on_a_frame_of_either_slot(stage, backend, builds, rows):
    """A frame of `rows` positions builds no kernel, on slot 0, which the load warmed and captured at every width, 1
    to 32, before any frame, and so captures nothing, or on a second session's slot 1, which captures its width there
    and so runs the step's kernels on the frame's own tokens. A stage loaded without its warm-up, or with one that
    skips a width or a layer kind, builds its Triton kernels or the dense block's quantiser on a request's first
    frame of that width, or leaves slot 0's graph of it to be captured there; and a kernel whose build follows the
    frame's values builds on slot 1, where the tokens route otherwise than the warm-up's."""
    before = {graph.key for graph in backend.report().graphs}
    warmed = sorted(key for key in before if key[0] == 0)
    first, second = stage.new_state(K), stage.new_state(K)
    stage.run(first, 0, TOKENS[:rows], None)
    stage.run(second, 0, TOKENS[:rows], None)
    stage.release_state(first)
    stage.release_state(second)
    added = sorted({graph.key for graph in backend.report().graphs} - before)
    assert (builds, warmed, added) == ([], [(0, width) for width in WIDTHS], [(1, rows)])
