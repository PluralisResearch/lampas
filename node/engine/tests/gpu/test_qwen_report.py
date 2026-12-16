"""What a Qwen3.5 stage on a CUDA device reports about its kernels before it serves (QREPORT-1), in the gpu lane.

A stage process reports its GPU's capability, torch's architectures and the image that runs on it, then each vendored
kernel it loads with the configuration the kernel runs, and refuses to start when a kernel would run otherwise, so no
measurement credits a kernel that didn't run. The expected kernels and configurations are the pins of
`triton_gated_delta.PINNED`, copied by hand, which are the picks of Triton's autotune on an RTX 4090 at 48 value heads,
with the chunk state kernel's value tile 32 wide. Triton's settings that change a kernel's arithmetic reach every
model's kernels, so their refusal runs on the tiny V4, which loads none of Qwen3.5's.
"""

import importlib
import uuid
from typing import Final

import pytest
import torch

from pluralis.cli.ring_cut import DEEPSEEK_V4_TINY, QWEN_TINY, RingModel
from pluralis.contracts.manifest import EpochManifest
from pluralis.contracts.transports import dial_address
from pluralis.engine import kernels
from pluralis.engine.backends.cuda import CudaBackend
from pluralis.engine.backends.system_clock import SystemClock
from pluralis.engine.composition_root import CompositionRoot
from pluralis.engine.kernels import triton_gated_delta
from pluralis.engine.kernels.binding import KernelMismatchError
from pluralis.telemetry.catalog import EventName
from pluralis.testing.manifests import RingStage, manifest, profile, write_manifest
from pluralis.testing.qwen_kernel_cases import CASES
from pluralis.testing.stage_process import LOCALHOST, StageProcess
from pluralis.transport import Transport

CUDA: Final = torch.device("cuda", 0)
# why: a stage on the GPU imports Triton and the vendored kernels and builds its layers before it opens its links
PATIENCE_S = 60.0
# why: the image the lock's torch build runs on each GPU the gpu lane rents, by capability. The RTX 4090 (8.9) runs
# sm_86, since the build carries no sm_89, and the RTX PRO 6000 (12.0) its own
IMAGES: Final = {(8, 9): "sm_86", (12, 0): "sm_120"}
DEVICE_FIELDS: Final = ("device", "capability", "arch_list", "kernel_image")
KERNEL_FIELDS: Final = ("operator", "kernel", "config")
CHUNK = "chunk_gated_delta_rule"
REPORT: Final = [
    ("linear", "batch_invariant_ops.matmul_persistent", ""),
    ("recurrent_gated_delta_rule_in_slots", "fused_recurrent.fused_recurrent_gated_delta_rule", ""),
    (CHUNK, "chunk.chunk_gated_delta_rule", ""),
    (CHUNK, "chunk_delta_h.chunk_gated_delta_rule_fwd_kernel_h_blockdim64", "BV=32 num_warps=4 num_stages=2"),
    (CHUNK, "chunk_o.chunk_fwd_kernel_o", "BK=32 BV=32 num_warps=4 num_stages=4"),
    (CHUNK, "chunk_scaled_dot_kkt.chunk_scaled_dot_kkt_fwd_kernel", "BK=64 num_warps=8 num_stages=4"),
    (CHUNK, "cumsum.chunk_local_cumsum_scalar_kernel", "num_warps=2 num_stages=3"),
    (CHUNK, "cumsum.chunk_local_cumsum_vector_kernel", "BS=32 num_warps=4 num_stages=3"),
    (CHUNK, "l2norm.l2norm_fwd_kernel", "BT=16 num_warps=4 num_stages=3"),
    (CHUNK, "l2norm.l2norm_fwd_kernel1", "num_warps=4 num_stages=3"),
    (CHUNK, "solve_tril.merge_16x16_to_32x32_inverse_kernel", "num_warps=4 num_stages=2"),
    (CHUNK, "solve_tril.merge_16x16_to_64x64_inverse_kernel", "num_warps=4 num_stages=3"),
    (CHUNK, "solve_tril.solve_tril_16x16_kernel", "num_warps=4 num_stages=2"),
    (CHUNK, "wy_fast.recompute_w_u_fwd_kernel", "num_warps=4 num_stages=3"),
]
# why: the autotuned kernels the chunk form launches for one sequence in 64-position tiles with a per-head decay; the
# other five are pinned so that no change of path can start an autotune
LAUNCHED: Final = [
    "chunk_delta_h.chunk_gated_delta_rule_fwd_kernel_h_blockdim64",
    "chunk_o.chunk_fwd_kernel_o",
    "chunk_scaled_dot_kkt.chunk_scaled_dot_kkt_fwd_kernel",
    "cumsum.chunk_local_cumsum_scalar_kernel",
    "solve_tril.merge_16x16_to_64x64_inverse_kernel",
    "wy_fast.recompute_w_u_fwd_kernel",
]
CHUNK_CASE = "chunk-h48-rows-130-after-a-state"


def ring_manifest(head: str, body: str, tail: str, model: RingModel = QWEN_TINY) -> EpochManifest:
    """The tiny model's three-stage ring, the tiny Qwen3.5's by default, with its stages at these addresses,
    prefilling in 64-position chunks."""
    cuts = [(head, *model.partition[0]), (body, *model.partition[1]), (tail, *model.partition[2])]
    stages = [
        RingStage(node_id=node_id, address=address, layer_start=start, layer_end=end)
        for address, node_id, start, end in cuts
    ]
    return manifest(stages, execution=profile(prefill_chunk_positions=64), model=model)


def fields(event: dict[str, object], keys: tuple[str, ...]) -> tuple[object, ...]:
    """An event's name, then the given fields."""
    return (event["event_name"], *(event[key] for key in keys))


@pytest.fixture(scope="module")
def backend() -> CudaBackend:
    """The CUDA backend on the first GPU, with deterministic algorithms and IEEE float32 for the whole process."""
    return CudaBackend(CUDA, graphs=False, graph_bound=0)


@pytest.mark.assertion("QREPORT-1")
def test_a_qwen_stage_on_the_gpu_reports_its_gpu_and_each_kernel_before_it_serves(tmp_path):
    """A Qwen3.5 body stage process on the GPU writes, before engine.process.started, one engine.device.bound with the
    GPU, its capability, torch's architectures and the image that runs on it, then one engine.kernel.bound per vendored
    kernel, for the GEMM, the two delta rule functions and every autotuned chunk kernel at its pin. A stage that loaded
    its kernels at its first frame, reported them after it began to serve, or named a configuration its autotuner does
    not hold alone, fails."""
    head, tail = Transport("tcp", LOCALHOST), Transport("tcp", LOCALHOST)
    with StageProcess.start("body", "tcp", tmp_path / "body", device=CUDA) as stage:
        ring = ring_manifest(head.address, stage.address, tail.address)
        stage.deliver(write_manifest(ring, tmp_path / "manifest.json"))
        to_stage = head.open(stage.address, PATIENCE_S)
        from_stage = tail.accept(PATIENCE_S)
        to_stage.close(PATIENCE_S)
        from_stage.close(PATIENCE_S)
    events = stage.events()
    names = [event["event_name"] for event in events]
    report = events[: names.index(EventName.ENGINE_PROCESS_STARTED.value)]
    capability = torch.cuda.get_device_capability(CUDA)
    device = ("cuda:0", f"{capability[0]}.{capability[1]}", " ".join(torch.cuda.get_arch_list()), IMAGES[capability])
    kernels = [event for event in report[1:] if event["event_name"] == EventName.ENGINE_KERNEL_BOUND.value]
    assert fields(report[0], DEVICE_FIELDS) == (EventName.ENGINE_DEVICE_BOUND.value, *device)
    assert [fields(event, KERNEL_FIELDS) for event in kernels] == [
        (EventName.ENGINE_KERNEL_BOUND.value, *row) for row in REPORT
    ]


@pytest.mark.assertion("QREPORT-1")
@pytest.mark.parametrize(
    ("model", "variable", "value"),
    [
        pytest.param(QWEN_TINY, "FLA_TRIL_PRECISION", "tf32", id="a-tf32-triangular-solve"),
        pytest.param(QWEN_TINY, "FLA_USE_FAST_OPS", "1", id="fast-exponentials"),
        pytest.param(DEEPSEEK_V4_TINY, "TRITON_F32_DEFAULT", "ieee", id="any-triton-f32-default-on-v4"),
        pytest.param(DEEPSEEK_V4_TINY, "TRITON_F32_DEFAULT", "", id="an-empty-triton-f32-default"),
        pytest.param(DEEPSEEK_V4_TINY, "TRITON_DEFAULT_FP_FUSION", "0", id="no-multiply-add-fusion"),
        pytest.param(DEEPSEEK_V4_TINY, "PTXAS_OPTIONS", "--fmad=false", id="assembler-options"),
        pytest.param(DEEPSEEK_V4_TINY, "DISABLE_PTXAS_OPT", "1", id="unoptimised-assembler"),
        pytest.param(DEEPSEEK_V4_TINY, "LLVM_EXTRACT_DI_LOCAL_VARIABLES", "1", id="a-debug-target"),
        pytest.param(DEEPSEEK_V4_TINY, "DISABLE_LLVM_OPT", "1", id="unoptimised-llvm"),
        pytest.param(DEEPSEEK_V4_TINY, "LLVM_PASS_PLUGIN_PATH", "/opt/pass-plugin.so", id="an-llvm-pass-plugin"),
        pytest.param(DEEPSEEK_V4_TINY, "TRITON_LIBDEVICE_PATH", "/opt/libdevice.10.bc", id="another-math-library"),
        pytest.param(DEEPSEEK_V4_TINY, "TRITON_OVERRIDE_ARCH", "sm80", id="another-architecture"),
        pytest.param(DEEPSEEK_V4_TINY, "TRITON_INTERPRET", "1", id="the-interpreter"),
        pytest.param(DEEPSEEK_V4_TINY, "TRITON_KERNEL_OVERRIDE", "1", id="an-ir-override"),
        pytest.param(DEEPSEEK_V4_TINY, "TRITON_INSTRUMENTATION_MODE", "fpsan", id="the-fp-sanitizer"),
    ],
)
def test_a_stage_whose_environment_can_change_a_kernel_refuses_to_start(tmp_path, model, variable, value):
    """A stage process on the GPU started with a variable that can change its kernels' arithmetic, an FLA variable on
    a Qwen3.5 stage or, on any model's, one of Triton's settings at any value other than an unset variable's, writes
    its device, then engine.process.failed with reason kernel_mismatch, and exits with status 1 before it reports any
    kernel or opens any link. A stage that served anyway would compute rows the oracle never checked, under a report
    that names the pinned kernels: with TRITON_DEFAULT_FP_FUSION=0, for one, every Triton kernel compiles without
    fused multiply-adds, so each multiply and add rounds apart. Each Triton row fails when its setting leaves the
    refused list, and the empty TRITON_F32_DEFAULT fails a check that refuses only a value that reads as true."""
    head, tail = Transport("tcp", LOCALHOST), Transport("tcp", LOCALHOST)
    environment = {variable: value}
    with StageProcess.start("body", "tcp", tmp_path / "body", device=CUDA, environment=environment) as stage:
        ring = ring_manifest(head.address, stage.address, tail.address, model)
        stage.deliver(write_manifest(ring, tmp_path / "m.json"))
        status = stage.wait()
    assert status == 1
    assert [(event["event_name"], event.get("reason")) for event in stage.events()] == [
        (EventName.ENGINE_DEVICE_BOUND.value, None),
        (EventName.ENGINE_PROCESS_FAILED.value, "kernel_mismatch"),
    ]


@pytest.mark.assertion("QREPORT-1")
def test_triton_settings_made_in_code_and_a_cpp_variable_refuse_a_stage_together(tmp_path, monkeypatch):
    """A stage built in this process on the GPU while Triton holds two settings made in code alone, their variables
    unset, and reports TRITON_PLUGIN_PATHS set after its plugins loaded, refuses with a KernelMismatchError that names
    all three. A check that read the variables in place of what Triton holds would let a library that sets a knob in
    code change the arithmetic unrefused, and one that named only the first setting it found would leave the others
    for the next start to find. Both settings are ones Triton keys its compile cache on, so a kernel compiled under
    them by a check moved past the kernels' binding never reaches a later test's cache."""
    knobs = importlib.import_module("triton.knobs")
    monkeypatch.setattr(knobs, "propagate_env", False)
    monkeypatch.setenv("TRITON_PLUGIN_PATHS", "/opt/triton-plugin.so")
    address = f"memory-{uuid.uuid4().hex}:1"
    ring = manifest([RingStage(node_id="node-0", address=address, layer_start=0, layer_end=8)])
    transport = Transport("memory", dial_address(ring.stages[0].address), decode_window=2, prefill_window=2)
    root = CompositionRoot(ring, "node-0", transport, SystemClock(), tmp_path, device=CUDA)
    named = (
        r"(?=.*TRITON_DEFAULT_FP_FUSION as False)(?=.*TRITON_OVERRIDE_ARCH as 'sm80')"
        r"(?=.*TRITON_PLUGIN_PATHS as '/opt/triton-plugin.so')"
    )
    with knobs.language.scope(), knobs.runtime.scope():
        knobs.language.default_fp_fusion = False
        knobs.runtime.override_arch = "sm80"
        with pytest.raises(KernelMismatchError, match=named):
            root.build()


@pytest.mark.assertion("QREPORT-1")
@pytest.mark.usefixtures("backend")
def test_each_chunk_kernel_runs_the_configuration_its_binding_names():
    """After a prompt chunk, each autotuned kernel the chunk form launched ran the one configuration its binding
    names, and only the six kernels the pins' comment says it launches ran. A Triton that took its candidates from
    somewhere other than the list the engine pins would tune anyway and report one configuration while running
    another."""
    bound = {binding.kernel: binding.config for binding in kernels.bind_gated_delta_rule(CUDA)}
    case, generator = CASES[CHUNK_CASE], torch.Generator().manual_seed(0)
    operands = case.operands(lambda *shape: torch.randn(*shape, generator=generator), generator)
    case.call([operand.to(CUDA) for operand in operands])
    torch.cuda.synchronize()
    ran = {
        name: triton_gated_delta.config_text(tuner.best_config)
        for name, tuner in triton_gated_delta.autotuners().items()
        if getattr(tuner, "best_config", None) is not None
    }
    assert sorted(ran) == LAUNCHED
    assert ran == {name: bound[name] for name in LAUNCHED}
