"""The Gated DeltaNet's rule on a CUDA device, through vLLM's copy of flash-linear-attention's Triton kernels, in the
recurrent form that writes the state after each position into its slot and in the chunk form for a prompt chunk, both
behind typed wrappers.

Precedent: vLLM v0.31.0's `third_party/flash_linear_attention/ops` (Apache-2.0 over flash-linear-attention's MIT),
vendored byte for byte in `vendor/flash_linear_attention/` (VENDOR-1), and vLLM's Qwen3.5 layer
(`model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py`), which verifies a speculative row through
`fused_recurrent_gated_delta_rule` with `inplace_final_state`, `ssm_state_indices` and `num_accepted_tokens` (its
Triton path) and prefills through `chunk_gated_delta_rule`. The recurrent wrapper calls the kernel the same way. One
tensor holds a layer's slots, and the kernel reads the state a row starts from at the row's last index, vLLM's
`num_accepted_tokens - 1` with all K + 1 indices counted, and writes the state after the row's t-th position at its
t-th index, in fp32, so no copy follows the kernel. The kernel skips slot index 0, vLLM's null block, so slot 0 of the
caller's tensor is never read or written. Both kernels keep a state value-major, [value dim, key dim] per head; the
chunk wrapper takes and returns transformers' key-major layout as a transposed view, which copies nothing when the slot
is stored value-major.

The files import five names from vLLM, which is not a dependency, so `load` supplies them while the files import, as
modules registered under vLLM's names and removed afterwards, and refuses to load beside a module that already holds
one of those names. The files read eight environment variables when they import and set module flags from them, two of
which change the kernels' arithmetic (fast exponentials, a TF32 triangular solve); the engine reads no environment, so
`load` checks the flags themselves and refuses any that differs from the value an unset variable gives. Every autotuned
kernel the files define runs one configuration, pinned in `PINNED` from its own candidates, so two processes compute a
prompt with the same tiles and the same bits (QDETERMINISM-1); the chunk state kernel's value tile is 32 wide, as vLLM
and SGLang run it on Ada. The files also build some candidates from the GPU when they import. `check_shared_mem`
picks the output kernel's and the vector cumsum's tiles by a block's shared memory, and `is_nvidia_hopper` picks the
output kernel's warp counts. vLLM's callers ask both of device 0, so `load` asks them of the GPU it loads for, through
`check_shared_mem`'s own device index and the Hopper test put to that GPU, before the files that read them import. A
stage behind another GPU then builds its own GPU's candidates (QDEVICE-1), and since the import fixes them, a process
loads the kernels for one GPU. `bindings` loads the kernels for the stage's GPU when the stage starts rather than at
its first frame, and names each with the configuration its autotuner holds, which a stage reports before it serves
(QREPORT-1); each refusal is a `KernelMismatchError`, which the stage reports as `kernel_mismatch`. Left out: the
variable-length entry points (`cu_seqlens`), since a call holds one sequence, so the two vLLM helpers only that path
uses refuse to run; and vLLM's fused CUDA decode kernel (`csrc/gdn/fused_gdn_decode_kernel.cu`), which folds in the
gates and the gated norm that transformers computes apart, so the GPU oracle could not run it without a transcription.
"""

import contextlib
import functools
import importlib
import sys
from collections.abc import Callable, Generator, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType, ModuleType
from typing import Any, Final

import torch
from torch import Tensor

from pluralis.engine.kernels.binding import KernelBinding, KernelMismatchError

PACKAGE: Final = "pluralis.engine.kernels.vendor.flash_linear_attention"
# why: the vendored modules whose import loads every file of the folder, since the chunk form imports the other ten
ENTRY_MODULES: Final = ("chunk", "fused_recurrent")
# why: the names the vendored files import from vLLM; each must be absent from sys.modules while they import
VLLM_MODULES: Final = (
    "vllm",
    "vllm.triton_utils",
    "vllm.platforms",
    "vllm.utils",
    "vllm.utils.gpu_sync_debug",
    "vllm.utils.torch_utils",
)
# why: the flags the vendored files set when they import, `<module>.<name>`, each with the value it takes when its
# variable (FLA_COMPILER_MODE, FLA_CI_ENV, GDN_RECOMPUTE_SUPPRESS_LEVEL, FLA_USE_CUDA_GRAPH, FLA_USE_TMA,
# USE_DEFAULT_FLA_NORM, FLA_TRIL_PRECISION) is unset; FLA_USE_FAST_OPS swaps op's exponentials and logarithms for
# libdevice's fast ones, which `_check_flags` compares with Triton's own
FLAGS: Final[Mapping[str, object]] = MappingProxyType(
    {
        "utils.COMPILER_MODE": False,
        "utils.FLA_CI_ENV": False,
        "utils.SUPPRESS_LEVEL": 0,
        "utils.use_cuda_graph": False,
        "utils.is_tma_supported": False,
        "l2norm.USE_DEFAULT_FLA_NORM": 0,
        "solve_tril.FLA_TRIL_PRECISION": "ieee",
    }
)
# why: op's functions FLA_USE_FAST_OPS swaps, each Triton's own when the variable is unset
TRITON_MATH: Final = ("exp", "exp2", "log", "log2")
# why: the vendored files' Hopper test (utils.py's `is_nvidia_hopper`), a name in NVIDIA's H line or a major version of
# at least 9, which they put to device 0's name and to the current device's capability
HOPPER_NAME: Final = "NVIDIA H"
HOPPER_MAJOR: Final = 9
# why: the chunk kernels tile a prompt chunk in vLLM's FLA_CHUNK_SIZE positions, the plugin's CHUNK_TILE
FLA_CHUNK: Final = 64
INDEX_DTYPE: Final = torch.int32
# why: the operators of `pluralis.engine.kernels` these kernels compute, and the vendored function each wrapper calls
RECURRENT: Final = "recurrent_gated_delta_rule_in_slots"
CHUNK: Final = "chunk_gated_delta_rule"
RECURRENT_FUNCTION: Final = "fused_recurrent.fused_recurrent_gated_delta_rule"
CHUNK_FUNCTION: Final = "chunk.chunk_gated_delta_rule"
# why: the decorators between a module's name and its autotuner. Triton's heuristics wrap the autotuner, which wraps
# the jitted function, so two unwraps reach every autotuner the files define, and the bound leaves room for one more
WRAPPERS: Final = 3


@dataclass(frozen=True, slots=True, kw_only=True)
class Pin:
    """One autotuned kernel's configuration, its meta-parameters, its warps and its pipeline stages, which must be
    one of the kernel's own candidates."""

    meta: Mapping[str, int]
    warps: int
    stages: int


def _pin(warps: int, stages: int, **meta: int) -> Pin:
    return Pin(meta=MappingProxyType(meta), warps=warps, stages=stages)


# why: one configuration per autotuned kernel of the vendored files, `<module>.<kernel>`, so no process tunes its own.
# Each kernel the chunk form launches takes the pick of Triton's own autotune on an RTX 4090 at Qwen3.8-27B's 48 value
# heads, its chunk state kernel BV 32, the tile vLLM and SGLang run on Ada; the cumsum vector kernel, the 16- and
# 32-row solves and the two l2norm kernels never run on this engine's path (a per-head decay, 64-position tiles, the
# l2norm's fixed kernel) and are pinned so that no change of path can start an autotune
PINNED: Final[Mapping[str, Pin]] = MappingProxyType(
    {
        "cumsum.chunk_local_cumsum_scalar_kernel": _pin(2, 3),
        "cumsum.chunk_local_cumsum_vector_kernel": _pin(4, 3, BS=32),
        "chunk_scaled_dot_kkt.chunk_scaled_dot_kkt_fwd_kernel": _pin(8, 4, BK=64),
        "solve_tril.solve_tril_16x16_kernel": _pin(4, 2),
        "solve_tril.merge_16x16_to_32x32_inverse_kernel": _pin(4, 2),
        "solve_tril.merge_16x16_to_64x64_inverse_kernel": _pin(4, 3),
        "wy_fast.recompute_w_u_fwd_kernel": _pin(4, 3),
        "chunk_delta_h.chunk_gated_delta_rule_fwd_kernel_h_blockdim64": _pin(4, 2, BV=32),
        "chunk_o.chunk_fwd_kernel_o": _pin(4, 4, BK=32, BV=32),
        "l2norm.l2norm_fwd_kernel1": _pin(4, 3),
        "l2norm.l2norm_fwd_kernel": _pin(4, 3, BT=16),
    }
)


class FlaFlagError(KernelMismatchError):
    """A flag the vendored files set from an FLA environment variable holds another value than an unset variable
    gives, so the kernels could run another arithmetic."""

    def __init__(self, flag: str, bound: object, expected: object) -> None:
        super().__init__(
            f"the vendored kernels set {flag} to {bound!r} at import, not {expected!r}, so an FLA variable is set"
        )


class VllmNameTakenError(KernelMismatchError):
    """A module already holds one of vLLM's names, so the vendored files would import it instead of the engine's."""

    def __init__(self, names: Sequence[str]) -> None:
        super().__init__(f"{', '.join(names)} already in this process, where the vendored kernels import vLLM's names")


class UnpinnedKernelError(KernelMismatchError):
    """An autotuned kernel of the vendored files without a pin, or a pin without its kernel."""

    def __init__(self, unpinned: Sequence[str], stale: Sequence[str]) -> None:
        super().__init__(f"autotuned kernels without a pin {list(unpinned)}, pins without a kernel {list(stale)}")


class PinNotACandidateError(KernelMismatchError):
    """A pin that is not one of its kernel's own candidates on this device."""

    def __init__(self, kernel: str, pin: "Pin") -> None:
        super().__init__(f"{kernel}'s pin {pin} is not one of its candidates on this device")


class PinNotHeldError(KernelMismatchError):
    """An autotuner that holds another set of configurations than its kernel's pin, so Triton would tune or run
    another."""

    def __init__(self, kernel: str, held: Sequence[str]) -> None:
        super().__init__(f"{kernel}'s autotuner holds {list(held)}, not its pin alone")


class LoadedBeforeError(KernelMismatchError):
    """A load in a process whose vendored files imported before, building their candidates for that load's GPU, so
    they can't serve another."""

    def __init__(self, index: int) -> None:
        super().__init__(
            f"the vendored kernels imported in this process before, with the candidates of that load's GPU, so they "
            f"can't load for cuda:{index}; a process loads them for one GPU"
        )


class VariableLengthPathError(RuntimeError):
    """A vendored kernel called a vLLM helper that only its variable-length path uses; this engine never takes it."""

    def __init__(self, helper: str) -> None:
        super().__init__(f"the vendored kernels called vLLM's {helper}, which only their variable-length path uses")


class ChunkTileError(ValueError):
    """A chunk form asked for at another tile than the vendored kernels' 64 positions."""

    def __init__(self, chunk: int) -> None:
        super().__init__(f"the vendored chunk kernels tile by {FLA_CHUNK} positions, not {chunk}")


class _CudaPlatform:
    """vLLM's `current_platform` as the vendored files ask it, a CUDA device and not ROCm."""

    @staticmethod
    def is_rocm() -> bool:
        return False

    @staticmethod
    def is_cuda_alike() -> bool:
        return True


def _gpu_sync_allowed() -> contextlib.AbstractContextManager[None]:
    raise VariableLengthPathError("gpu_sync_allowed")


def _async_tensor_h2d(*args: object, **kwargs: object) -> Tensor:
    del args, kwargs
    raise VariableLengthPathError("async_tensor_h2d")


def _module(name: str, *, package: bool = False, **names: object) -> ModuleType:
    module = ModuleType(name)
    if package:
        module.__path__ = []
    vars(module).update(names)
    return module


def _vllm_names() -> dict[str, ModuleType]:
    """The five vLLM names the vendored files import, as modules under vLLM's names that hold Triton's own modules
    for `vllm.triton_utils` (vLLM's when Triton is present), the CUDA platform and the two variable-length helpers."""
    triton = importlib.import_module("triton")
    return {
        "vllm": _module("vllm", package=True),
        "vllm.triton_utils": _module(
            "vllm.triton_utils",
            triton=triton,
            tl=importlib.import_module("triton.language"),
            tldevice=importlib.import_module("triton.language.extra.libdevice"),
        ),
        "vllm.platforms": _module("vllm.platforms", current_platform=_CudaPlatform()),
        "vllm.utils": _module("vllm.utils", package=True),
        "vllm.utils.gpu_sync_debug": _module("vllm.utils.gpu_sync_debug", gpu_sync_allowed=_gpu_sync_allowed),
        "vllm.utils.torch_utils": _module("vllm.utils.torch_utils", async_tensor_h2d=_async_tensor_h2d),
    }


@contextlib.contextmanager
def _supplied(modules: dict[str, ModuleType]) -> Generator[None]:
    """`modules` in sys.modules for the block, refusing a name another module already holds."""
    taken = sorted(name for name in VLLM_MODULES if name in sys.modules)
    if taken:
        raise VllmNameTakenError(taken)
    sys.modules.update(modules)
    try:
        yield
    finally:
        for name in modules:
            del sys.modules[name]


def autotuners() -> dict[str, Any]:
    """Every autotuned kernel the vendored modules define, by `<module>.<kernel>` of the module that defines it, so a
    kernel another module imports counts once."""
    autotuner = importlib.import_module("triton.runtime.autotuner").Autotuner
    found: dict[str, Any] = {}
    modules = [module for name, module in sys.modules.items() if name.startswith(f"{PACKAGE}.")]
    for value in (value for module in modules for value in vars(module).values()):
        kernel = value
        for _ in range(WRAPPERS):
            if isinstance(kernel, autotuner) or not hasattr(kernel, "fn"):
                break
            kernel = kernel.fn
        if isinstance(kernel, autotuner) and kernel.base_fn.__module__.startswith(f"{PACKAGE}."):
            defined_in = kernel.base_fn.__module__.removeprefix(f"{PACKAGE}.")
            found[f"{defined_in}.{kernel.base_fn.__name__}"] = kernel
    return found


def _is_pin(config: Any, pin: Pin) -> bool:
    """Whether a Triton configuration is `pin`, with the same meta-parameters, warps and pipeline stages."""
    return dict(config.kwargs) == dict(pin.meta) and config.num_warps == pin.warps and config.num_stages == pin.stages


def _pin_autotuners() -> dict[str, Any]:
    """Each autotuned kernel left with its one pinned candidate; a kernel without a pin, a pin without a kernel and a
    pin that is not one of its kernel's candidates are refused by name."""
    found = autotuners()
    unpinned, stale = sorted(found.keys() - PINNED.keys()), sorted(PINNED.keys() - found.keys())
    if unpinned or stale:
        raise UnpinnedKernelError(unpinned, stale)
    chosen: dict[str, Any] = {}
    for name, kernel in found.items():
        pin = PINNED[name]
        matches = [config for config in kernel.configs if _is_pin(config, pin)]
        if not matches:
            raise PinNotACandidateError(name, pin)
        kernel.configs = matches[:1]
        chosen[name] = matches[0]
    return chosen


def _check_flags() -> None:
    """Refuse a vendored module whose import-time flag, or whose exponential or logarithm, is not the one the kernels
    run with no FLA variable set."""
    language = importlib.import_module("triton.language")
    expected = dict(FLAGS) | {f"op.{name}": getattr(language, name) for name in TRITON_MATH}
    for flag, value in expected.items():
        module, name = flag.split(".")
        bound: object = getattr(sys.modules[f"{PACKAGE}.{module}"], name)
        if bound != value:
            raise FlaFlagError(flag, bound, value)


@dataclass(frozen=True, slots=True, kw_only=True)
class GatedDeltaKernels:
    """The vendored kernels as loaded, with the chunk form's and the recurrent form's public functions and the one
    configuration each autotuned kernel runs, by `<module>.<kernel>`."""

    chunk_rule: Callable[..., tuple[Tensor, Tensor]]
    recurrent_rule: Callable[..., tuple[Tensor, Tensor]]
    configs: Mapping[str, Any]


def _ask_of_gpu(utils: ModuleType, index: int) -> None:
    """Point the vendored files' two questions about the GPU at cuda:`index`, before the files that ask them import.
    `check_shared_mem` then reads that GPU's entry of its own device list, and the Hopper test reads that GPU's name
    and capability."""
    properties = torch.cuda.get_device_properties(index)
    hopper = HOPPER_NAME in properties.name or properties.major >= HOPPER_MAJOR
    vars(utils).update(
        check_shared_mem=functools.partial(utils.check_shared_mem, tensor_idx=index),
        is_nvidia_hopper=utils.is_nvidia and hopper,
    )


def load(device: torch.device) -> GatedDeltaKernels:
    """The vendored kernels for the CUDA device `device`, `cuda` alone naming the current one, imported at the first
    call with vLLM's names supplied, their candidates built for that GPU and every autotuned kernel pinned. A flag an
    FLA variable changed, a module already named like vLLM's, and a later load for another GPU are refused."""
    return _load(torch.cuda.current_device() if device.index is None else device.index)


@functools.cache
def _load(index: int) -> GatedDeltaKernels:
    """The vendored kernels with the candidates of cuda:`index`, which their import fixes for the process."""
    if f"{PACKAGE}.utils" in sys.modules:
        raise LoadedBeforeError(index)
    with _supplied(_vllm_names()):
        _ask_of_gpu(importlib.import_module(f"{PACKAGE}.utils"), index)
        chunk, recurrent = (importlib.import_module(f"{PACKAGE}.{name}") for name in ENTRY_MODULES)
    _check_flags()
    configs = _pin_autotuners()
    return GatedDeltaKernels(
        chunk_rule=chunk.chunk_gated_delta_rule,
        recurrent_rule=recurrent.fused_recurrent_gated_delta_rule,
        configs=MappingProxyType(configs),
    )


def config_text(config: Any) -> str:
    """A Triton configuration as `name=value` pairs, its meta-parameters in their order, then its warps and stages."""
    meta = [f"{name}={value}" for name, value in config.kwargs.items()]
    return " ".join([*meta, f"num_warps={config.num_warps}", f"num_stages={config.num_stages}"])


def bindings(device: torch.device) -> tuple[KernelBinding, ...]:
    """The kernels for the stage's GPU `device`, loaded now as a stage loads them before it serves. They are the
    vendored function each wrapper calls, with no configuration of its own, then each autotuned kernel with the
    configuration its autotuner holds, which must be its pin alone; an autotuner holding anything else is refused."""
    load(device)
    rows = [
        KernelBinding(operator=RECURRENT, kernel=RECURRENT_FUNCTION, config=""),
        KernelBinding(operator=CHUNK, kernel=CHUNK_FUNCTION, config=""),
    ]
    for name, kernel in sorted(autotuners().items()):
        pin = PINNED.get(name)
        if pin is None or len(kernel.configs) != 1 or not _is_pin(kernel.configs[0], pin):
            raise PinNotHeldError(name, [config_text(config) for config in kernel.configs])
        rows.append(KernelBinding(operator=CHUNK, kernel=name, config=config_text(kernel.configs[0])))
    return tuple(rows)


def recurrent_in_slots(
    query: Tensor, key: Tensor, value: Tensor, g: Tensor, beta: Tensor, slots: Tensor, indices: Tensor
) -> Tensor:
    """The rule over a decode row's n positions, with query and key [1, n, h, dk], value [1, n, h, dv], g and beta
    [1, n, h]; `slots` [S, 1, h, dv, dk] in fp32, value-major, and `indices` [K + 1] in int32 on the slots' device, the
    slots of the row's positions in order and last the slot of the state the row starts from, every index at least 1.
    Each position's state is written into its slot; returns the output [1, n, h, dv] in the query's dtype."""
    slot_states = slots.view(slots.size(0), *slots.shape[2:])
    accepted = torch.full((1,), indices.numel(), dtype=INDEX_DTYPE, device=indices.device)
    out, _ = load(query.device).recurrent_rule(
        query,
        key,
        value,
        g,
        beta,
        initial_state=slot_states,
        inplace_final_state=True,
        ssm_state_indices=indices.view(1, -1),
        num_accepted_tokens=accepted,
        use_qk_l2norm_in_kernel=True,
    )
    return out


def chunk(
    query: Tensor, key: Tensor, value: Tensor, g: Tensor, beta: Tensor, initial_state: Tensor | None, tile: int
) -> tuple[Tensor, Tensor]:
    """The rule over a prompt chunk in 64-position tiles, after `initial_state` [1, h, dk, dv] in fp32, key-major, or
    from zeros. It returns the output [1, n, h, dv] in the query's dtype and the state after the last position,
    key-major, as a transposed view of the kernel's value-major state."""
    if tile != FLA_CHUNK:
        raise ChunkTileError(tile)
    initial = None if initial_state is None else initial_state.transpose(-1, -2)
    out, final = load(query.device).chunk_rule(
        query,
        key,
        value,
        g,
        beta,
        initial_state=initial,
        output_final_state=True,
        use_qk_l2norm_in_kernel=True,
    )
    return out, final.transpose(-1, -2)
