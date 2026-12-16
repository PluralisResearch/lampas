"""The Qwen3.5 operators on a CUDA device against their CPU reference (QKERNEL-1, QKERNEL-2), in the gpu lane.

QKERNEL-1 qualifies the Qwen kernels on the GPU the Qwen rings run on, an RTX 4090 (sm_89): vLLM's recurrent kernel
writing its slots, vLLM's chunk kernels at their pinned configurations, torch's short convolutions and the
row-invariant GEMM, each on random operands at the tiny model's and Qwen3.8-27B's shapes
(`pluralis.testing.qwen_kernel_cases`), against the same operator on the CPU, transformers' pure-torch bodies in fp32
and torch's CPU product. Each case records exactness, the largest relative error, the cosine and the GPU call's median
time, holds them to KERNEL-1's bar, a relative error of at most 0.02 and a cosine of at least 0.9999, and its record
names the device and, for a chunk case, the configuration each autotuned kernel ran. FLA's CI runs these kernels on
H100s only, and a 4090 user saw the Triton path garble text past 64 chunks (sglang#22087), so this run is the Ada
coverage. QMODEL-1 to QMODEL-3 cannot catch a kernel the plugin and the GPU oracle share; this comparison can. A case's
call is timed over operands it placed beforehand, the recurrent slots in the kernel's own layout as served decode holds
them, and QKERNEL-2 holds a recurrent case's call to writing the bank it was handed, which the unit lane checks for the
CPU's arm (`tools/testing/tests/test_qwen_kernel_cases.py`). The measures and the bar are the test kit's
(`pluralis.testing.reference.gate_measures`), and the timing helper repeats KERNEL-1's (`test_kernels.py`), since a
test module is not importable here.
"""

import json
import statistics
from collections.abc import Callable, Sequence
from typing import Final

import pytest
import torch
from torch import Tensor

from pluralis.engine.backends.cuda import CudaBackend
from pluralis.engine.kernels import triton_gated_delta
from pluralis.testing.qwen_kernel_cases import CASES
from pluralis.testing.reference import COSINE_MIN, REL_ERR_MAX, gate_measures

CPU: Final = torch.device("cpu")
CUDA: Final = torch.device("cuda", 0)
RECURRENT_CASES: Final = [name for name in CASES if name.startswith("fused_recurrent")]
# why: a recurrent case's operands are the rule's query, key, value, decay and write strength, then the slot bank,
# then the row's slot indices
BANK: Final = 5
# units: kernel calls timed after the warm-up calls, the first of which compiles the kernel
TIMED_CALLS = 20
WARMUP_CALLS = 3


def worst(actual: Sequence[Tensor], expected: Sequence[Tensor]) -> tuple[bool, float, float]:
    """Over a call's outputs, whether every one is exact, then the largest relative error and the smallest cosine."""
    compared = [gate_measures(got, want) for got, want in zip(actual, expected, strict=True)]
    return all(each[0] for each in compared), max(each[1] for each in compared), min(each[2] for each in compared)


def median_us(call: Callable[[], object]) -> float:
    """The median time of one call in microseconds, by CUDA events around each of TIMED_CALLS calls after the
    warm-up."""
    for _ in range(WARMUP_CALLS):
        call()
    times: list[float] = []
    for _ in range(TIMED_CALLS):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        call()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end) * 1000.0)
    return statistics.median(times)


@pytest.fixture(scope="module")
def backend() -> CudaBackend:
    """The CUDA backend on the first GPU, with deterministic algorithms and IEEE float32 for the whole process."""
    return CudaBackend(CUDA, graphs=False, graph_bound=0)


@pytest.mark.assertion("QKERNEL-1")
@pytest.mark.assertion("REPEAT-1")
@pytest.mark.usefixtures("backend")
@pytest.mark.parametrize("name", list(CASES), ids=list(CASES))
def test_each_qwen_operator_on_the_gpu_matches_its_cpu_reference(record_testsuite_property, name):
    """Each Qwen3.5 operator on the GPU agrees with its CPU reference on the same random operands, within a relative
    error of 0.02 and a cosine of 0.9999, the recurrent kernel's output and every slot it wrote or left. A Triton
    kernel that the compiler builds wrongly for Ada, a chunk kernel that drifts past 64 tiles, a slot written at the
    wrong index or in the wrong layout, or a GEMM that reads its weight with the wrong stride, fails; each record
    (exactness, error, cosine, median time, device, the chunk kernels' configurations) is the calibration the
    kernels' levers are held to. A second call over a fresh placement of the same operands gives the same bits
    (REPEAT-1)."""
    case, generator = CASES[name], torch.Generator().manual_seed(list(CASES).index(name))
    operands = case.operands(lambda *shape: torch.randn(*shape, generator=generator), generator)
    expected = case.call(case.place(operands, CPU))
    actual, repeated = (tuple(output.cpu() for output in case.call(case.place(operands, CUDA))) for _ in range(2))
    exact, error, cosine = worst(actual, expected)
    same_bits = worst(repeated, actual)[0]
    placed = case.place(operands, CUDA)
    timing = median_us(lambda: case.call(placed))
    record: dict[str, object] = {
        "case": name,
        "exact": exact,
        "rel_err": error,
        "cosine": cosine,
        "same_bits": same_bits,
        "median_us": timing,
        "device": torch.cuda.get_device_name(CUDA),
        "capability": list(torch.cuda.get_device_capability(CUDA)),
    }
    if name.startswith("chunk"):
        record["configs"] = {kernel: str(config) for kernel, config in triton_gated_delta.load(CUDA).configs.items()}
    # why: a test case's own properties are refused under the JUnit family the lanes write (xunit2), and the lane
    # turns that warning into an error; a property of the test suite, one per case, is not
    record_testsuite_property(f"qkernel-1[{name}]", json.dumps(record))
    assert error <= REL_ERR_MAX, record
    assert cosine >= COSINE_MIN, record
    assert same_bits, record


@pytest.mark.assertion("QKERNEL-2")
@pytest.mark.usefixtures("backend")
@pytest.mark.parametrize("name", RECURRENT_CASES, ids=RECURRENT_CASES)
def test_a_recurrent_case_on_the_gpu_writes_the_slot_bank_it_is_handed_and_copies_none_of_it(name):
    """On the GPU a recurrent case's call over placed operands returns as its slots a view of the value-major bank it
    was handed, written in place, so QKERNEL-1's timed call and the profile's range hold the kernel alone. A call
    that lays the bank out or copies it before the kernel returns another tensor's storage."""
    case, generator = CASES[name], torch.Generator().manual_seed(0)
    placed = case.place(case.operands(lambda *shape: torch.randn(*shape, generator=generator), generator), CUDA)
    _, slots = case.call(placed)
    assert slots.untyped_storage().data_ptr() == placed[BANK].untyped_storage().data_ptr()
