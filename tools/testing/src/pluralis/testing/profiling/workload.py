"""The GPU work the profile's tools watch. Nsight Compute watches each engine kernel at its served shapes, and Nsight
Systems a short served sequence of the tiny model through the plugin with the same kernels after it.

`python -m pluralis.testing.profiling.workload kernels|sequence` runs on the first CUDA device with the CUDA backend's
settings (deterministic algorithms, IEEE float32), as the gpu lane's tests do. Profiling is off until the workload
calls `cudaProfilerStart`, so neither tool sees tilelang's compiles, the model's load or the warm-up, and every
measured piece runs inside an NVTX range named for it.

The kernel cases are KERNEL-1's (`pluralis.testing.kernel_cases`) at each of its rows, then QKERNEL-1's Qwen3.5 cases
(`pluralis.testing.qwen_kernel_cases`), each named `qwen-<case>`, drawn from QKERNEL-1's seed and placed as QKERNEL-1
places them, the recurrent slots in the kernel's layout before the range opens. Each case runs once to warm up, since
tilelang and Triton compile at the first call, and once more inside its range under the profiler.

The sequence is the tiny V4 with V4 Flash's weight formats, one stage holding every layer. A prompt of PROMPT positions
runs in one prefill frame, then DECODE positions one frame each, every range ending once its frame's logits reach the
host, as the tail's sampler needs them each round. The tiny Qwen3.5 follows, one stage holding every layer
(`pluralis.testing.qwen_rows`), with a prompt of QWEN_PROMPT positions in 64-position chunks through the chunk kernels,
then QWEN_ROWS decode rows of K + 1 positions each through the recurrent kernel and the row-invariant GEMM, the shape
of a verify frame, in ranges named `qwen-prefill:<first>-<last>` and `qwen-verify:<first>-<last>`. The kernel cases
follow, KERNEL-1's and QKERNEL-1's, each called CALLS times back to back in its range, so the trace shows each kernel's
launch cost beside its GPU time, and each kernel's time where Nsight Compute is refused. Both sequences and every case
run once before the capture, as a warm-up.
"""

import argparse
import functools
import importlib
import json
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from types import ModuleType
from typing import Final

import torch
from torch import Tensor

from pluralis.contracts.manifest import EpochManifest, Stage, TcpAddress
from pluralis.contracts.profile import DraftingRule, ExecutionProfile, SamplingDefaults
from pluralis.engine.backends.cuda import CudaBackend
from pluralis.engine.config import ENGINE_BUILD
from pluralis.engine.plugins.deepseek_v4.config import CONFIGS
from pluralis.engine.plugins.deepseek_v4.plugin import DeepSeekV4Plugin
from pluralis.engine.plugins.qwen3_5.config import CHUNK_TILE
from pluralis.engine.plugins.qwen3_5.config import TINY as QWEN_TINY
from pluralis.engine.plugins.qwen3_5.plugin import Qwen35Plugin
from pluralis.engine.ports import StageModelPort
from pluralis.testing import qwen_rows
from pluralis.testing.kernel_cases import KERNELS, Draw
from pluralis.testing.profiling import frame_hops
from pluralis.testing.qwen_kernel_cases import CASES as QWEN_CASES
from pluralis.testing.qwen_kernel_cases import QwenKernelCase

CUDA: Final = torch.device("cuda", 0)
NVTX: Final = "torch.cuda.nvtx"
MODEL_ID: Final = "deepseek-v4-tiny-quantised"
# why: one prefill frame of the tiny model's 32-position chunk or less, then enough decode positions to cross its
# compression boundaries at ratios 4 and 8 several times
PROMPT = 16
DECODE = 32
DRAFT_LENGTH = 3
CALLS = 10
TOKEN_SEED = 7
# why: two chunks of the chunk form's 64-position tile, then eight decode rows of K + 1 positions, the verify frame
QWEN_PROMPT = 2 * CHUNK_TILE
QWEN_ROWS = 8


def moved(tensors: Sequence[Tensor], device: torch.device) -> tuple[Tensor, ...]:
    """Each tensor moved to `device` as it is."""
    return tuple(tensor.to(device) for tensor in tensors)


@dataclass(frozen=True, slots=True, kw_only=True)
class Case:
    """One profiled call, with its name, the rows its operands are drawn for, how they are drawn on the CPU, how they
    are placed on the GPU before any call, and the call."""

    name: str
    rows: int
    operands: Callable[[Draw, torch.Generator, int], tuple[Tensor, ...]]
    call: Callable[[Sequence[Tensor]], object]
    place: Callable[[Sequence[Tensor], torch.device], tuple[Tensor, ...]] = moved


@functools.cache
def _nvtx() -> ModuleType:
    """torch's NVTX bindings, which name the ranges both tools read."""
    return importlib.import_module(NVTX)


def kernel1_cases() -> list[Case]:
    """KERNEL-1's cases at each of its rows, named `<kernel>-rows-<rows>`."""
    return [
        Case(name=f"{kernel}-rows-{rows}", rows=rows, operands=case.operands, call=case.call)
        for kernel, case in KERNELS.items()
        for rows in case.rows
    ]


def _qwen_operands(case: QwenKernelCase) -> Callable[[Draw, torch.Generator, int], tuple[Tensor, ...]]:
    """A QKERNEL-1 case's draw in this module's form, whose rows argument it ignores, since its shapes are fixed."""

    def operands(draw: Draw, generator: torch.Generator, rows: int) -> tuple[Tensor, ...]:
        del rows
        return case.operands(draw, generator)

    return operands


def qwen_cases() -> list[Case]:
    """QKERNEL-1's Qwen3.5 cases, named `qwen-<case>`; a case's `rows` is QKERNEL-1's seed for it, its index."""
    return [
        Case(name=f"qwen-{name}", rows=index, operands=_qwen_operands(case), call=case.call, place=case.place)
        for index, (name, case) in enumerate(QWEN_CASES.items())
    ]


def on_device(case: Case) -> tuple[Tensor, ...]:
    """A case's operands drawn on the CPU from the seed KERNEL-1 uses for its rows, then placed on the GPU."""
    generator = torch.Generator().manual_seed(case.rows)
    drawn = case.operands(lambda *shape: torch.randn(*shape, generator=generator), generator, case.rows)
    return case.place(drawn, CUDA)


def profile_kernels() -> None:
    """Each case once to warm up, then once inside its NVTX range with the profiler on."""
    CudaBackend(CUDA, graphs=False, graph_bound=0)
    for case in [*kernel1_cases(), *qwen_cases()]:
        tensors = on_device(case)
        case.call(tensors)
        torch.cuda.synchronize()
        with _nvtx().range(case.name):
            torch.cuda.profiler.start()
            case.call(tensors)
            torch.cuda.synchronize()
            torch.cuda.profiler.stop()


def tiny_stage(backend: CudaBackend) -> StageModelPort:
    """The tiny V4 with V4 Flash's weight formats as one stage holding every layer; no address is ever dialled."""
    config = CONFIGS[MODEL_ID]
    execution = ExecutionProfile(
        sampling=SamplingDefaults(temperature_milli=1000, top_p_milli=1000, agentic_top_p_milli=950),
        drafting_rule=DraftingRule.SAMPLED,
        draft_length=DRAFT_LENGTH,
        prefill_chunk_positions=PROMPT,
        engine_build=ENGINE_BUILD.value,
        test_ring_greedy=False,
        code_prefill_frames=False,
        code_decode_frames=False,
    )
    stage = Stage(
        node_id="node-0", layer_start=0, layer_end=config.n_layers, address=TcpAddress(host="127.0.0.1", port=29_600)
    )
    manifest = EpochManifest(
        version=1,
        ring_id="profile",
        ring_epoch=1,
        model_id=MODEL_ID,
        model_layer_count=config.n_layers,
        stages=(stage,),
        coordinator_stage=0,
        profile=execution,
    )
    return DeepSeekV4Plugin().load_stage(manifest, 0, backend)


class NoLogitsError(RuntimeError):
    """The stage holding every layer, the tail, returned no logits, so the plugin broke its port's contract."""


def _to_host(logits: Tensor | None) -> Tensor:
    """The frame's logits on the host, as the tail's sampler reads them; the tail always computes them."""
    if logits is None:
        raise NoLogitsError
    return logits.cpu()


def serve(stage: StageModelPort, tokens: Sequence[int], *, marked: bool) -> None:
    """The prompt in one frame, then one frame per decode position, each in its NVTX range when `marked`. The session's
    state goes back to the stage at the end, as the state pool hands it back, so the next session gets the same slot
    and the stage warms no new one under the profiler."""
    state = stage.new_state(DRAFT_LENGTH)
    frames = [(0, list(tokens[:PROMPT]), f"prefill:0-{PROMPT - 1}")]
    frames += [(position, [tokens[position]], f"decode:{position}") for position in range(PROMPT, PROMPT + DECODE)]
    for start, frame, name in frames:
        if marked:
            _nvtx().range_push(name)
        _to_host(stage.run(state, start, frame, None).logits)
        if marked:
            _nvtx().range_pop()
    stage.release_state(state)


def serve_qwen(stage: StageModelPort, tokens: Sequence[int], *, marked: bool) -> None:
    """The prompt in 64-position chunks, then one decode row of K + 1 positions per frame, each in its NVTX range
    when `marked`."""
    state = stage.new_state(DRAFT_LENGTH)
    width = DRAFT_LENGTH + 1
    chunks = [(start, CHUNK_TILE, "qwen-prefill") for start in range(0, QWEN_PROMPT, CHUNK_TILE)]
    decode_rows = [(QWEN_PROMPT + row * width, width, "qwen-verify") for row in range(QWEN_ROWS)]
    for start, count, kind in [*chunks, *decode_rows]:
        frame = list(tokens[start : start + count])
        if marked:
            _nvtx().range_push(f"{kind}:{start}-{start + count - 1}")
        forward = stage.prefill if kind == "qwen-prefill" else stage.run
        _to_host(forward(state, start, frame, None).logits)
        if marked:
            _nvtx().range_pop()


def profile_sequence() -> None:
    """The served sequences, the kernel cases and the frame path's hops once as a warm-up, then all of them inside the
    capture. Then one line, `frame-path` and a JSON object, with the frame path's measurements the capture misses."""
    backend = CudaBackend(CUDA, graphs=False, graph_bound=0)
    stage = tiny_stage(backend)
    qwen = Qwen35Plugin().load_stage(qwen_rows.manifest(), 0, backend)
    vocab = CONFIGS[MODEL_ID].vocab_size
    drawn = torch.randint(0, vocab, (PROMPT + DECODE,), generator=torch.Generator().manual_seed(TOKEN_SEED))
    tokens = [int(token) for token in drawn]
    qwen_length = QWEN_PROMPT + QWEN_ROWS * (DRAFT_LENGTH + 1)
    qwen_drawn = torch.randint(0, QWEN_TINY.vocab_size, (qwen_length,), generator=torch.Generator().manual_seed(0))
    qwen_tokens = [int(token) for token in qwen_drawn]
    serve(stage, tokens, marked=False)
    serve_qwen(qwen, qwen_tokens, marked=False)
    prepared = [(case, on_device(case)) for case in [*kernel1_cases(), *qwen_cases()]]
    for case, tensors in prepared:
        case.call(tensors)
    with frame_hops.hops(backend) as hops:
        frame_hops.run_hops(hops, marked=False)
        frame_hops.rowless_sends(hops, marked=False)
        torch.cuda.synchronize()
        torch.cuda.profiler.start()
        serve(stage, tokens, marked=True)
        serve_qwen(qwen, qwen_tokens, marked=True)
        for case, tensors in prepared:
            with _nvtx().range(case.name):
                for _ in range(CALLS):
                    case.call(tensors)
                torch.cuda.synchronize()
        captured = frame_hops.run_hops(hops, marked=True)
        frame_hops.rowless_sends(hops, marked=True)
        torch.cuda.profiler.stop()
        sys.stdout.write(f"frame-path {json.dumps(frame_hops.measure(backend, hops, captured))}\n")
    sys.stdout.flush()


def main(argv: Sequence[str]) -> int:
    """Run one workload."""
    parser = argparse.ArgumentParser(description="The GPU work the gpu lane's profile watches.")
    parser.add_argument("workload", choices=("kernels", "sequence"))
    args = parser.parse_args(argv)
    if args.workload == "kernels":
        profile_kernels()
    else:
        profile_sequence()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
