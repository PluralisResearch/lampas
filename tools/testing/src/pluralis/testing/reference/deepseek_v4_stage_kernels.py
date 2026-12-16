"""KERNEL-1 on a DeepSeek V4 stage's real weights: the fp8 and fp4 GEMMs on the weights a stage loaded, each against
its CPU reference, every fp8 projection of every block and three routed experts of each at one, six and 128 rows,
under `config.FP8_WO_A` each `wo_a` as the stage runs it, SGLang's quantiser and DeepGEMM's einsum with its scales in
the load's layout, against each group's fp8 GEMM, and under `config.DEEP_GEMM_FP8_GEMM` each projection of the
stage's layers DeepGEMM serves as the stage runs it, a pair joined, DeepGEMM's GEMM with its scales in the load's
layout at each of one, six, 32 and 128 rows it serves; and the summary of the records the JUnit record keeps. The
gpu lane's checkpoint step (`node/engine/tests/gpu/test_v4_stages.py`) runs them while a stage's weights are loaded
and holds each record to KERNEL-1's bar (`reference.REL_ERR_MAX`, `reference.COSINE_MIN`).
"""

from dataclasses import asdict, dataclass
from typing import Final

import torch
from torch import Tensor

from pluralis.engine import kernels
from pluralis.engine.kernels import deep_gemm_fp8, fp8_wo_a
from pluralis.engine.kernels.reference import unpack_e8m0
from pluralis.engine.plugins.deepseek_v4.checkpoint_weights import CheckpointWeights
from pluralis.engine.plugins.deepseek_v4.config import V4Config
from pluralis.engine.plugins.deepseek_v4.linear import load_joined, load_linear
from pluralis.engine.plugins.deepseek_v4.weights import GEMM_PAIRS, layer_fp8_gemms
from pluralis.testing.kernel_cases import E8M0, FP8_BLOCK, ROWS

# why: the row counts KERNEL-1 runs DeepGEMM's GEMM at on a stage's projections where it serves them: one position,
# V4 Flash's verify frame of K + 1 at K = 5, its rings' 32-position prompt chunk, the widest `wo_b` serves at a Flash
# frame, and a 128-position chunk, the only one `wq_b` and the indexer's `wq_b` serve at
DEEP_GEMM_ROWS: Final = (1, 6, 32, 128)
# why: the output latent projection, which an fp8 stage runs as an einsum of each group's rows, not as one GEMM
WO_A_WEIGHT: Final = ".attn.wo_a.weight"


class MissingScalesError(RuntimeError):
    """A projection DeepGEMM serves on this device loaded without its block scales or without their copy in DeepGEMM's
    layout, so the stage's load broke its own contract."""

    def __init__(self, weight: str) -> None:
        super().__init__(f"{weight} loaded without its block scales in both layouts on a device DeepGEMM serves")


@dataclass(frozen=True, slots=True, kw_only=True)
class KernelRecord:
    """One GEMM of KERNEL-1 on a stage's real weight: the weight, the GEMM, the rows, and its relative error and cosine
    against the CPU reference."""

    weight: str
    gemm: str
    rows: int
    rel_err: float
    cosine: float


def host_copy(tensor: Tensor) -> Tensor:
    """A one-byte tensor on the GPU, fp8, e8m0 or packed fp4, copied to the CPU by its bytes, since under deterministic
    algorithms torch fills a copy's new tensor and has no fill for some of those dtypes."""
    return tensor.view(torch.uint8).cpu().view(tensor.dtype)


def measure(actual: Tensor, expected: Tensor) -> tuple[float, float]:
    """The largest |actual - expected| over the largest |expected|, and the cosine of the two, both in float64, as
    KERNEL-1 measures them (test_kernels.py); a non-finite value on either side adds a whole unit to the error."""
    a, b = actual.double().flatten(), expected.double().flatten()
    finite = torch.isfinite(a) & torch.isfinite(b)
    scale = float(b[finite].abs().max()) if bool(finite.any()) else 0.0
    gap = float((a[finite] - b[finite]).abs().max()) if bool(finite.any()) else 0.0
    error = (gap / scale if scale > 0 else float(gap > 0)) + float(not bool(finite.all()))
    cosine = float(torch.nn.functional.cosine_similarity(a[finite], b[finite], dim=0)) if scale > 0 else 1.0
    return error, cosine


def gemm_weights(weights: CheckpointWeights, experts: frozenset[int]) -> list[str]:
    """The names of the weights KERNEL-1 runs on a stage: every fp8 projection and the fp4 projections of the routed
    experts in `experts`, of each block the stage loaded, DSpark's among them."""
    chosen: list[str] = []
    for name in sorted(weights.names()):
        dtype = weights.tensor(name).dtype if name.endswith(".weight") else None
        expert = name.split(".experts.")[1].split(".")[0] if ".experts." in name else None
        if dtype == torch.float8_e4m3fn or (dtype == torch.float4_e2m1fn_x2 and int(str(expert)) in experts):
            chosen.append(name)
    return chosen


def kernel_records(
    config: V4Config, weights: CheckpointWeights, experts: frozenset[int], *, deep_gemm: bool
) -> list[KernelRecord]:
    """Each GEMM of `gemm_weights` on the GPU against its CPU reference, on random activations at each of ROWS rows
    quantised on the CPU as a GEMM's input, with its relative error and cosine; an fp8 `wo_a` as `wo_a_records`; and
    under `deep_gemm` each projection DeepGEMM serves as `deep_gemm_records`."""
    generator = torch.Generator().manual_seed(1)
    records: list[KernelRecord] = []
    for name in gemm_weights(weights, experts):
        weight, scale = weights.tensor(name), weights.tensor(name.removesuffix(".weight") + ".scale")
        if name.endswith(WO_A_WEIGHT):
            records.extend(wo_a_records(config, name, weight, scale, generator))
            continue
        packed = weight.dtype == torch.float4_e2m1fn_x2
        gemm, width = (kernels.fp4_gemm, 2 * weight.size(1)) if packed else (kernels.fp8_gemm, weight.size(1))
        on_host = host_copy(weight), host_copy(scale)
        for rows in ROWS:
            values = torch.randn(rows, width, generator=generator).bfloat16()
            activation, activation_scale = kernels.fp8_quant(values, FP8_BLOCK, round_scale=True, scale_dtype=E8M0)
            expected = gemm(activation, activation_scale, *on_host)
            actual = gemm(activation.to(weight.device), activation_scale.to(weight.device), weight, scale).cpu()
            error, cosine = measure(actual, expected)
            records.append(KernelRecord(weight=name, gemm=gemm.__name__, rows=rows, rel_err=error, cosine=cosine))
    return records + (deep_gemm_records(config, weights, generator) if deep_gemm else [])


def deep_gemm_records(config: V4Config, weights: CheckpointWeights, generator: torch.Generator) -> list[KernelRecord]:
    """Each dense fp8 projection of the stage's layers whose shape DeepGEMM serves on the GPU, loaded as the stage
    loads it, a pair that runs as one GEMM joined (`linear.load_joined`), with its block scales in DeepGEMM's layout
    (`deep_gemm_fp8.weight_scales`), through the stage's dispatch at each row count of DEEP_GEMM_ROWS DeepGEMM serves
    it at, against DeepSeek's GEMM on the CPU over the same quantised rows and the stored block scales. A layout that
    gives a row another block's scale, on a real weight whose blocks hold scales of several powers of two, moves the
    output past the bar."""
    held = set(weights.names())
    records: list[KernelRecord] = []
    for name, (n, k) in sorted(layer_fp8_gemms(config).items()):
        module, _, kind = name.removesuffix(".weight").rpartition(".")
        pair = next((pair for suffix, pair in GEMM_PAIRS if kind in pair and f"{module}.".endswith(suffix)), (kind,))
        served = [rows for rows in DEEP_GEMM_ROWS if deep_gemm_fp8.serves(n, k, rows)]
        # why: a pair's first projection loads the pair, as the stage's load does
        if name not in held or kind != pair[0] or not served:
            continue
        device = weights.tensor(name).device
        if not deep_gemm_fp8.measured(n, k, device):
            continue
        if len(pair) > 1:
            linear = load_joined(config, weights, tuple(f"{module}.{part}" for part in pair), deep_gemm=True).linear
        else:
            linear = load_linear(config, weights, name.removesuffix(".weight"), deep_gemm=True)
        if linear.scale is None or linear.deep_gemm_scale is None:
            raise MissingScalesError(f"{module}.{'+'.join(pair)}")
        on_host = host_copy(linear.weight), host_copy(linear.scale)
        for rows in served:
            values = torch.randn(rows, k, generator=generator).bfloat16()
            activation, activation_scale = kernels.fp8_quant(values, FP8_BLOCK, round_scale=True, scale_dtype=E8M0)
            expected = kernels.fp8_gemm(activation, activation_scale, *on_host)
            on_gpu = activation.to(device), activation_scale.to(device)
            actual = kernels.fp8_gemm(*on_gpu, linear.weight, linear.scale, deep_gemm_scale=linear.deep_gemm_scale)
            error, cosine = measure(actual.cpu(), expected)
            weight = f"{module}.{'+'.join(pair)}"
            records.append(
                KernelRecord(weight=weight, gemm=deep_gemm_fp8.KERNEL, rows=rows, rel_err=error, cosine=cosine)
            )
    return records


def wo_a_records(
    config: V4Config, name: str, weight: Tensor, scale: Tensor, generator: torch.Generator
) -> list[KernelRecord]:
    """An fp8 `wo_a` as the stage runs it on the GPU, o quantised by SGLang's quantiser and DeepGEMM's einsum over the
    weight with its block scales put into DeepGEMM's layout as the load puts them (`attention.OutputLatent`), against
    each group's fp8 GEMM on the CPU over the same fp8 rows and the stored block scales, at each of ROWS rows. A scale
    the layout gives the wrong rows or blocks of a real weight, whose blocks hold scales of several powers of two,
    moves a group's output past the bar."""
    groups, rank, width = config.o_groups, config.o_lora_rank, weight.size(1)
    blocks = rank // FP8_BLOCK
    einsum_scales = fp8_wo_a.weight_scales(scale, groups, rank)
    host_weight, host_scale = host_copy(weight), host_copy(scale)
    records: list[KernelRecord] = []
    for rows in ROWS:
        o = torch.randn(rows, groups, width, generator=generator).bfloat16().to(weight.device)
        values, scales = fp8_wo_a.quantise(o)
        actual = fp8_wo_a.einsum(values, scales, weight.view(groups, rank, width), einsum_scales).cpu()
        host_values, host_scales = host_copy(values), unpack_e8m0(scales.cpu(), width // FP8_BLOCK)
        expected = torch.stack(
            [
                kernels.fp8_gemm(
                    host_values[:, group],
                    host_scales[:, group],
                    host_weight[group * rank : (group + 1) * rank],
                    host_scale[group * blocks : (group + 1) * blocks],
                )
                for group in range(groups)
            ],
            dim=1,
        )
        error, cosine = measure(actual, expected)
        records.append(KernelRecord(weight=name, gemm="fp8_einsum", rows=rows, rel_err=error, cosine=cosine))
    return records


def kernel_summary(records: list[KernelRecord]) -> dict[str, object]:
    """KERNEL-1's records on a stage, as the JUnit record keeps them: how many, and each GEMM's worst case."""
    worst = {
        gemm: asdict(max((record for record in records if record.gemm == gemm), key=lambda record: record.rel_err))
        for gemm in sorted({record.gemm for record in records})
    }
    return {"cases": len(records), "worst": worst}
