"""The driver of DeepSeek's own V4 reference model, the oracle the ring lane grades the DeepSeek V4 plugin against.

It loads `tools/testing/vendor/deepseek_v4/model.py`, byte for byte as DeepSeek published it (VENDOR-1), over the
kernels of the device it computes on: the test kit's `deepseek_v4_kernels`, plain torch, on the CPU, and DeepSeek's own
tilelang kernels, the vendored `inference/kernel.py`, with fast_hadamard_transform on a CUDA device, the GPU oracle of
the phase-4 plan's decision row 1. The kernels are registered under the module name the reference imports them from,
`kernel`, only while `model.py` executes, so a CPU and a CUDA reference load into one process as two modules.
The driver builds the model from a plugin configuration, copies the plugin's seeded weights in by name, refusing a name
either side lacks, and feeds it one token at a time, as DeepSeek's own decode loop does, recording each routed layer's
input and chosen experts at every position (`RouteRecord`), which the batch-variance check reads
(`pluralis.testing.reference.jump_without_flip`). The two top-k sites of the reference, the MoE gate and the indexer,
are aligned to one total order, score descending then index ascending, by subclasses whose `forward` repeats DeepSeek's
(MIT) with that one call changed. The reason is that `Tensor.topk` leaves tied scores in an undefined order, and the
indexer's bf16 scores, floored at 0 by a ReLU, tie often. At decode the indexer also reads the plugin's width. It
scores its entries up to the smallest of the plugin's read widths (`variants.RUNGS`) at or above the visible count,
floored at `index_topk` and clamped to its entries, masks the entries past the visible count, takes a fixed
`index_topk` picks and sends a pick of a masked entry to -1. cuBLAS gives a visible entry's score other bits when the
read's width changes. On an RTX 5090 at V4 Flash's indexer shape (64 heads of 128, 2,048 entries), 153 of 1,353 reads
differed from the narrow read, while the tiny shapes and the CPU showed none. Reading the plugin's width keeps the
oracle and the plugin bit for bit equal on the real stages, and the oracle shares this one choice with the plugin.
`rotate_activation` takes the Hadamard transform of the reference's own device, where DeepSeek's imports
`fast_hadamard_transform` at call time, a name the two references would share, and its dtype assertion is left out. The
order and the rungs are written here again rather than imported from the plugin, so the oracle never runs the code it
grades. On a CUDA device the reference's `sparse_attn` is DeepSeek's kernel wherever the shared memory it declares fits
the GPU's per block, by the engine's own test (`tilelang_v4.deepseek_fits`), and elsewhere this kit's plain-torch
transcription of it (`deepseek_v4_kernels.sparse_attn`), run on the GPU: at V4 Flash's 64 heads of 512 and V4 Pro's 128
DeepSeek's kernel declares more than sm_120's 101,376 B a block, so it can't start there, and the plugin's stages
attend over an fp8 state with FlashInfer's kernel instead. There the oracle never runs the plugin's attention kernel,
so MODEL-1 checks the stage's attention; where DeepSeek's kernel fits, as at the tiny model's heads, both run it, and
KERNEL-1 holds it against the CPU reference.

The reference runs on the device it is given, and that device is the CPU by default. It builds DeepSeek's model and
feeds it under that device as torch's default, as DeepSeek's own `generate.py` sets CUDA as the default device, and it
feeds the model with bf16 as torch's default dtype, as `generate.py` sets it, since the GEMMs return their products in
the default dtype. The configuration names the weight formats: bf16, or V4 Flash's fp8 projections and fp4 experts.
Every run sets the backend's settings before it computes, one thread and deterministic algorithms, and on a CUDA device
float32 products in IEEE float32 rather than TF32 and bf16 products summed in float32, so the oracle and the plugin
reduce in the same order in one process. The model is built with deterministic algorithms off, because under them torch
fills each new tensor and has no fill for the fp4 dtype of a quantised expert's weight, and every parameter is
overwritten by the plugin's weights before any is read. It clears the reference's cache of rotary tables, whose key
holds no device, so a model built on one device never takes the table another device computed. The CUDA reference needs
tilelang and fast_hadamard_transform, which only a CUDA machine installs (the engine's `cuda` extra and
`tools/gpu-setup`).

The driver also runs the same code in float64 on the CPU, the oracle of its declared algorithm that MARGIN-1 holds the
plugin to, as the MiMo-V2 driver runs Xiaomi's model at two precisions (`mimo_v2`). After the weights are copied, each
bf16 parameter and buffer is widened to float64, which holds its values exactly, and the model is fed with float64 as
torch's default dtype, so every activation DeepSeek's code keeps in the default dtype stays in float64. The steps that
code fixes in fp32 stay in fp32: the norms, the gate's scores, the experts' SwiGLU and their sum, the hyper-connection
mixes, the compressors and the output head, with the kernels' fp32 products. Their rounding is at most 2^-24 of a
value, fp32's unit roundoff, far under the bf16 run's 2^-8. The sparse attention rounds its probabilities to bf16, up
to 2^-8 of each, and that rounding is the kernel's declared algorithm, so it stays too, as do the fp8 and fp4 weights
with their scales and the fp8 and fp4 simulation of activations. `drafts_from` feeds DSpark given taps in place of the
target's, so a drafter, the bf16 run and the float64 run draft from the same taps and anchor token, each later slot
adding the Markov bias of its own path's previous draft.
"""

import contextlib
import functools
import importlib
import importlib.util
import sys
from collections.abc import Callable, Generator, Sequence
from dataclasses import dataclass, fields
from pathlib import Path
from types import ModuleType
from typing import Any, Final, Self, cast

import torch
from torch import Tensor

from pluralis.engine.kernels import tilelang_v4
from pluralis.engine.plugins.deepseek_v4.config import V4Config
from pluralis.engine.plugins.deepseek_v4.weights import COMPRESSOR_PAIRS, WeightSource
from pluralis.testing.reference import Routes, deepseek_v4_kernels

VENDOR: Final = Path(__file__).resolve().parents[4] / "vendor" / "deepseek_v4"
MODEL_MODULE: Final = "pluralis_testing_vendor_deepseek_v4_model"
GPU_MODEL_MODULE: Final = "pluralis_testing_vendor_deepseek_v4_model_on_cuda"
GPU_KERNEL_MODULE: Final = "pluralis_testing_vendor_deepseek_v4_kernel"
CONVERT_MODULE: Final = "pluralis_testing_vendor_deepseek_v4_convert"
HADAMARD: Final = "fast_hadamard_transform"
CPU: Final = torch.device("cpu")
# why: the dtype DeepSeek's generate.py feeds the model in, which the reference holds its activations in
BF16: Final = torch.bfloat16
# why: torch's name for float32 arithmetic in IEEE single precision, the CUDA backend's setting that turns TF32 off
IEEE: Final = "ieee"
# why: the module name DeepSeek's model.py imports its kernels from at module scope
IMPORTED_AS: Final = "kernel"
# why: the plugin's fields that are not DeepSeek's ModelArgs
NOT_MODEL_ARGS: Final = frozenset({"weight_seed", "max_positions", "eos_token_ids"})
# why: the read widths of the plugin's indexer at decode (`variants.RUNGS`), written here again so the oracle never
# runs the plugin's code
INDEXER_RUNGS: Final = (16, 64, 256, 1024, 4096, 16384, 65536)
# why: DeepSeek's model holds the compressors' projections in fp32 and its loader widens the checkpoint's bf16 into
# them, while the plugin keeps that bf16; a bf16 tensor copies into an fp32 parameter without loss, and every other
# tensor keeps its parameter's dtype
WIDENS: Final = (torch.bfloat16, torch.float32)
# why: the name a compressor's projection ends with (`layers.2.attn.compressor.wkv.weight`), where the attention's own
# `wkv` (`layers.2.attn.wkv.weight`) ends with none
COMPRESSOR_WEIGHTS: Final = tuple(f"{module}{kind}.weight" for module, pair in COMPRESSOR_PAIRS for kind in pair)


class VendorLoadError(ImportError):
    """A vendored file that cannot be loaded as a module."""

    def __init__(self, path: Path) -> None:
        super().__init__(f"the vendored file {path} cannot be loaded as a module")


class ModuleNameTakenError(ImportError):
    """The module name the reference imports its kernels from holds another module in this process."""

    def __init__(self, name: str, present: ModuleType) -> None:
        super().__init__(f"the module name {name!r} the reference imports holds {present!r}, not the vendored kernels")


class WeightCopyError(ValueError):
    """A tensor of the plugin whose shape or dtype differs from the reference parameter of the same name, but for a
    compressor's bf16 projection the reference holds in fp32, which it widens without loss as DeepSeek's loader
    does."""

    def __init__(self, name: str, tensor: Tensor, parameter: Tensor) -> None:
        ours, theirs = f"{tuple(tensor.shape)} {tensor.dtype}", f"{tuple(parameter.shape)} {parameter.dtype}"
        super().__init__(f"the plugin's {name} is {ours}; the reference's parameter is {theirs}")


class UnusedWeightsError(ValueError):
    """Tensors of the plugin that no parameter of the reference model takes."""

    def __init__(self, names: Sequence[str]) -> None:
        super().__init__(f"the reference model has no parameter for {len(names)} plugin tensors, first {names[0]!r}")


def _ordered_topk(scores: Tensor, k: int) -> Tensor:
    """The indices of the k largest scores along the last dim, by score descending, then index ascending."""
    return scores.sort(dim=-1, descending=True, stable=True).indices[..., :k]


def _load(path: Path, name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise VendorLoadError(path)
    module = importlib.util.module_from_spec(spec)
    # why: the reference's dataclass looks its module up in sys.modules while the module executes
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _gate_forward(reference: ModuleType) -> Callable[..., tuple[Tensor, Tensor]]:
    """`Gate.forward` of DeepSeek's model.py (MIT), its top-k by `_ordered_topk`."""

    def forward(self: Any, x: Tensor, input_ids: Tensor | None = None) -> tuple[Tensor, Tensor]:
        scores = reference.linear(x.float(), self.weight.float())
        if self.score_func == "softmax":
            scores = scores.softmax(dim=-1)
        elif self.score_func == "sigmoid":
            scores = scores.sigmoid()
        else:
            scores = reference.F.softplus(scores).sqrt()
        original_scores = scores
        if self.bias is not None:
            scores = scores + self.bias
        indices = self.tid2eid[input_ids] if self.hash else _ordered_topk(scores, self.topk)
        weights = original_scores.gather(1, indices)
        if self.score_func != "softmax":
            weights /= weights.sum(dim=-1, keepdim=True)
        weights *= self.route_scale
        return weights, indices

    return forward


def _read_width(visible: int, widest: int, floor: int) -> int:
    """The decode read of an indexer with `visible` entries is the smallest rung at or above `max(visible, floor)`,
    clamped to `widest`, or `widest` when no rung reaches that far."""
    need = max(visible, floor)
    return next((min(rung, widest) for rung in INDEXER_RUNGS if rung >= need), widest)


def _indexer_forward(reference: ModuleType) -> Callable[..., Tensor]:
    """`Indexer.forward` of DeepSeek's model.py (MIT), its top-k by `_ordered_topk`. At decode it reads the plugin's
    width, the entries up to the rung of the visible ones, masks the rest, takes a fixed `index_topk` picks and sends a
    pick of a masked entry to -1."""

    def forward(self: Any, x: Tensor, qr: Tensor, start_pos: int, offset: int) -> Tensor:
        bsz, seqlen, _ = x.size()
        freqs_cis = self.freqs_cis[start_pos : start_pos + seqlen]
        ratio = self.compress_ratio
        rd = self.rope_head_dim
        end_pos = start_pos + seqlen
        if self.compressor.kv_cache is None:
            self.compressor.kv_cache = self.kv_cache
            self.compressor.freqs_cis = self.freqs_cis
        q = self.wq_b(qr)
        q = q.unflatten(-1, (self.n_local_heads, self.head_dim))
        reference.apply_rotary_emb(q[..., -rd:], freqs_cis)
        q = reference.rotate_activation(q)
        reference.fp4_act_quant(q, reference.fp4_block_size, True)
        self.compressor(x, start_pos)
        weights = self.weights_proj(x) * (self.softmax_scale * self.n_heads**-0.5)
        visible = end_pos // ratio
        width = _read_width(visible, self.kv_cache.size(1), self.index_topk) if start_pos > 0 else visible
        index_score = torch.einsum("bshd,btd->bsht", q, self.kv_cache[:bsz, :width])
        index_score = (index_score.relu_() * weights.unsqueeze(-1)).sum(dim=2)
        if reference.world_size > 1:
            reference.dist.all_reduce(index_score)
        if start_pos == 0:
            mask = torch.arange(seqlen // ratio).repeat(seqlen, 1) >= torch.arange(1, seqlen + 1).unsqueeze(1) // ratio
            index_score += torch.where(mask, float("-inf"), 0)
            topk_idxs = _ordered_topk(index_score, min(self.index_topk, visible))
            mask = topk_idxs >= torch.arange(1, seqlen + 1).unsqueeze(1) // ratio
            return torch.where(mask, -1, topk_idxs + offset)
        columns = torch.arange(width) < visible
        topk_idxs = _ordered_topk(index_score.masked_fill(~columns, float("-inf")), self.index_topk)
        return torch.where(columns[topk_idxs], topk_idxs + offset, -1)

    return forward


def cpu_kernels() -> ModuleType:
    """The test kit's CPU transcription of DeepSeek's kernels, `deepseek_v4_kernels`."""
    return deepseek_v4_kernels


@functools.cache
def gpu_kernels() -> ModuleType:
    """DeepSeek's tilelang kernels, the vendored `inference/kernel.py`, loaded once per process under a name of its
    own; the CUDA reference model imports it as `kernel` while it executes."""
    return _load(VENDOR / "kernel.py", GPU_KERNEL_MODULE)


def _rotate_activation(hadamard_transform: Callable[..., Tensor]) -> Callable[[Tensor], Tensor]:
    """`rotate_activation` of DeepSeek's model.py (MIT) on the given Hadamard transform."""

    def rotate_activation(x: Tensor) -> Tensor:
        return hadamard_transform(x, scale=x.size(-1) ** -0.5)

    return rotate_activation


@contextlib.contextmanager
def _imported_as(name: str, module: ModuleType) -> Generator[None]:
    """`module` under `name` in `sys.modules` for the block, refusing a name that holds another module."""
    present = sys.modules.get(name)
    if present is not None:
        raise ModuleNameTakenError(name, present)
    sys.modules[name] = module
    try:
        yield
    finally:
        del sys.modules[name]


@functools.cache
def load_reference(device_type: str) -> ModuleType:
    """DeepSeek's model.py over the kernels of a device type, with its gate and indexer aligned to the total top-k
    order. The kernels are the test kit's CPU transcriptions on "cpu", and DeepSeek's tilelang kernels and
    fast_hadamard_transform on a CUDA device, which a machine without them refuses at the import."""
    if device_type == CPU.type:
        kernels, name = cpu_kernels(), MODEL_MODULE
        hadamard_transform = kernels.hadamard_transform
    else:
        kernels, name = gpu_kernels(), GPU_MODEL_MODULE
        hadamard_transform = importlib.import_module(HADAMARD).hadamard_transform
    # why: model.py binds its six kernel names from `kernel` while it executes, so the name is needed only then
    with _imported_as(IMPORTED_AS, kernels):
        reference = _load(VENDOR / "model.py", name)
    # why: MoE and Attention look Gate and Indexer up in the module's globals when they build, and the compressor and
    # the indexer call rotate_activation through them, so rebinding the three names there makes every model built
    # afterwards use the aligned subclasses and its device's Hadamard transform
    vars(reference).update(
        Gate=type("OrderedGate", (reference.Gate,), {"forward": _gate_forward(reference)}),
        Indexer=type("OrderedIndexer", (reference.Indexer,), {"forward": _indexer_forward(reference)}),
        rotate_activation=_rotate_activation(hadamard_transform),
    )
    if device_type != CPU.type:
        # why: Attention calls sparse_attn through the module's globals, so rebinding it there makes the attention of
        # every model built afterwards run on a GPU whose shared memory DeepSeek's kernel outgrows
        vars(reference).update(sparse_attn=_sparse_attn(kernels.sparse_attn))
    return reference


def _sparse_attn(deepseek: Callable[..., Tensor]) -> Callable[..., Tensor]:
    """DeepSeek's `sparse_attn` where the shared memory it declares fits the GPU's per block
    (`tilelang_v4.deepseek_fits`), and elsewhere this kit's plain-torch transcription of it on the GPU
    (`deepseek_v4_kernels.sparse_attn`), so the oracle's attention runs on every GPU and, at heads DeepSeek's kernel
    doesn't fit, never on the plugin's kernel."""

    def sparse_attn(q: Tensor, kv: Tensor, attn_sink: Tensor, topk_idxs: Tensor, softmax_scale: float) -> Tensor:
        if tilelang_v4.deepseek_fits(q.size(2), q.size(3), q.device):
            return deepseek(q, kv, attn_sink, topk_idxs, softmax_scale)
        return deepseek_v4_kernels.sparse_attn(q, kv, attn_sink, topk_idxs, softmax_scale)

    return sparse_attn


def model_args(config: V4Config, *, batch: int = 1, temperature: float = 0.0) -> dict[str, object]:
    """DeepSeek's `ModelArgs` for a plugin configuration: its fields by name, its weight formats among them, the
    context as `max_seq_len`, `batch` sequences, one by default, and the temperature of the reference's own sampling,
    0 by default, which is argmax."""
    values = {field.name: getattr(config, field.name) for field in fields(config) if field.name not in NOT_MODEL_ARGS}
    fixed = {"max_batch_size": batch, "temperature": temperature, "max_seq_len": config.max_positions}
    return {**values, **fixed}


def empty_model(config: V4Config, *, device: torch.device = CPU, batch: int = 1, temperature: float = 0.0) -> Any:
    """DeepSeek's model for a plugin configuration on `device`, its caches sized for `batch` sequences and its own
    sampling at `temperature`, its parameters not yet set, with the backend's settings in force: one thread,
    deterministic algorithms, and on a CUDA device float32 products in IEEE float32 and bf16 products summed in
    float32."""
    torch.set_num_threads(1)
    if device.type == "cuda":
        torch.backends.cuda.matmul.fp32_precision = IEEE
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    reference = load_reference(device.type)
    reference.precompute_freqs_cis.cache_clear()
    # why: under deterministic algorithms torch fills each new tensor, and it has no fill for fp4, the dtype the
    # reference gives a quantised expert's weight; every parameter is overwritten before any is read
    torch.use_deterministic_algorithms(False)
    try:
        with torch.device(device), reference.set_dtype(torch.bfloat16):
            args = model_args(config, batch=batch, temperature=temperature)
            return reference.Transformer(reference.ModelArgs(**args))
    finally:
        torch.use_deterministic_algorithms(True)


def converted_file(target: Path, rank: int, ranks: int) -> Path:
    """The file convert.py writes for rank `rank` of `ranks` ranks of model parallelism in `target`."""
    return target / f"model{rank}-mp{ranks}.safetensors"


def convert_checkpoint(source: Path, target: Path, config: V4Config, *, ranks: int = 1) -> Path:
    """The checkpoint in `source` run through DeepSeek's own `convert.py`, as DeepSeek's README runs it, into `target`
    for `ranks` ranks of model parallelism, one by default; the path of rank 0's file, the only one at one rank. The
    converter sets torch's thread count, which is set back, so whatever runs after it reduces in the order it did
    before."""
    threads = torch.get_num_threads()
    try:
        _converter().main(str(source), str(target), config.n_routed_experts, ranks, config.expert_dtype)
    finally:
        torch.set_num_threads(threads)
    return converted_file(target, 0, ranks)


@functools.cache
def _converter() -> ModuleType:
    return _load(VENDOR / "convert.py", CONVERT_MODULE)


class RouteRecord:
    """The routed layers' choices while DeepSeek's `model`, built for `batch` sequences, runs inside the record: each
    forward's router inputs and chosen experts, sequence by sequence, at each position it fed. Forward hooks read each
    router's input and output and change nothing. The hash-routed first layers choose by token id, so they're left out.
    A router sees the forward's [batch, positions] rows flattened, so a forward of several positions reads as well as a
    forward of one."""

    def __init__(self, model: Any, *, batch: int) -> None:
        self._gates: list[Any] = [layer.ffn.gate for layer in model.layers if not layer.ffn.gate.hash]
        self._batch = batch
        self._calls: list[list[tuple[Tensor, Tensor]]] = [[] for _ in self._gates]
        self._handles: list[Any] = []

    def __enter__(self) -> Self:
        self._handles = [
            gate.register_forward_hook(functools.partial(self._keep, calls))
            for gate, calls in zip(self._gates, self._calls, strict=True)
        ]
        return self

    def __exit__(self, *_: object) -> None:
        for handle in self._handles:
            handle.remove()

    def routes(self) -> list[Routes]:
        """Each sequence's routes over every position the recorded forwards fed, in order."""
        experts = torch.stack([torch.cat([chosen for _, chosen in calls], dim=1) for calls in self._calls], dim=2)
        inputs = torch.stack([torch.cat([seen for seen, _ in calls], dim=1) for calls in self._calls], dim=2)
        return [Routes(experts=experts[slot].cpu(), inputs=inputs[slot].cpu()) for slot in range(self._batch)]

    def _keep(self, calls: list[tuple[Tensor, Tensor]], _gate: Any, args: tuple[Tensor, ...], output: Any) -> None:
        seen, chosen = args[0].float(), cast("Tensor", output[1]).sort(dim=-1).values
        calls.append((seen.view(self._batch, -1, seen.size(-1)), chosen.view(self._batch, -1, chosen.size(-1))))


@dataclass(frozen=True, slots=True, kw_only=True)
class _Run:
    rows: Tensor
    taps: Tensor
    drafts: dict[int, Tensor]
    routes: Routes


class ReferenceV4:
    """DeepSeek's reference model on a plugin configuration and the plugin's seeded weights, computing on `device` in
    `dtype`: bf16, the reference implementation, or float64 on the CPU, the oracle of its declared algorithm.

    One run feeds a sequence one token at a time from position 0, as DeepSeek's decode loop does. After the target
    forward at position p it calls `forward_spec` with the token at p + 1, which writes p's taps into DSpark's
    windows and, from p = 1 on, drafts the block anchored at p + 1, while that block's positions fit the context.
    Past that, no block is drafted and no window written, and the target rows and taps still cover every position of
    the sequence. The run also records its routers' choices (`RouteRecord`). Each sequence's run is computed once.
    """

    def __init__(
        self, config: V4Config, weights: WeightSource, *, device: torch.device = CPU, dtype: torch.dtype = BF16
    ) -> None:
        self._config = config
        self._weights = weights
        self._device = device
        self._dtype = dtype
        self._runs: dict[tuple[int, ...], _Run] = {}

    def rows(self, token_ids: Sequence[int]) -> Tensor:
        """The logits of every position, [n, vocab] in fp32, the tokens fed one at a time from position 0."""
        return self._run(tuple(token_ids)).rows

    def taps(self, token_ids: Sequence[int]) -> Tensor:
        """DSpark's input at every position, [n, taps * dim] in the reference's dtype. It is the mean of the four
        streams after each target layer, concatenated in layer order."""
        return self._run(tuple(token_ids)).taps

    def routes(self, token_ids: Sequence[int]) -> Routes:
        """The routed layers' inputs and chosen experts at every position, the tokens fed one at a time from
        position 0."""
        return self._run(tuple(token_ids)).routes

    def forward_spec(self, token_ids: Sequence[int], anchor_position: int) -> Tensor:
        """The logits that DeepSeek's `forward_spec` drafts the block anchored at `anchor_position` from, [block,
        vocab] in fp32. Each slot's logits have the Markov bias of the token before it added, and each draft is the
        argmax (temperature 0), taken after the taps of every earlier position were written once each. An anchor
        runs from 2 up to the sequence's last position, and no further than the last anchor whose block ends inside
        the context. At position 0, `forward_spec` only prefills the windows."""
        return self._run(tuple(token_ids)).drafts[anchor_position]

    def build(self, *, batch: int = 1) -> Any:
        """A fresh reference model on this reference's device holding the plugin's weights, its caches sized for
        `batch` sequences; each sequence needs its own, since the caches and the compressors' open windows are state
        that a new sequence would otherwise start from."""
        model = empty_model(self._config, device=self._device, batch=batch)
        names = set[str]()
        with torch.no_grad():
            for name, parameter in model.named_parameters():
                tensor = self._weights.tensor(name)
                widens = (tensor.dtype, parameter.dtype) == WIDENS and _compressor_projection(name)
                if tensor.shape != parameter.shape or (tensor.dtype != parameter.dtype and not widens):
                    raise WeightCopyError(name, tensor, parameter)
                parameter.copy_(tensor)
                names.add(name)
        unused = sorted(set(self._weights.names()) - names)
        if unused:
            raise UnusedWeightsError(unused)
        if self._dtype != BF16:
            _widen(model, self._dtype)
        return model.eval()

    def drafts_from(self, token_ids: Sequence[int], taps: Tensor) -> dict[int, Tensor]:
        """The logits `forward_spec` drafts each block from, as `forward_spec` gives them, by anchor, with DSpark fed
        `taps` [n, taps * dim] for the n positions of `token_ids` in place of the model's own, one position at a time;
        the target layers never run. The taps are cast to the reference's dtype, which holds bf16 taps exactly."""
        model = self.build()
        drafts: dict[int, Tensor] = {}
        with torch.device(self._device), load_reference(self._device.type).set_dtype(self._dtype):
            for position in range(len(token_ids)):
                main_hidden = taps[position].reshape(1, 1, -1).to(self._dtype)
                self._draft(model, tuple(token_ids), position, main_hidden, drafts)
        return drafts

    def _run(self, token_ids: tuple[int, ...]) -> _Run:
        if token_ids not in self._runs:
            with torch.device(self._device):
                self._runs[token_ids] = self._feed(token_ids)
        return self._runs[token_ids]

    def _feed(self, token_ids: tuple[int, ...]) -> _Run:
        """The sequence fed one token at a time to a fresh model, under the reference's device as the default device
        and its dtype as the default dtype."""
        model = self.build()
        with load_reference(self._device.type).set_dtype(self._dtype):
            return self._decode(model, token_ids)

    def _decode(self, model: Any, token_ids: tuple[int, ...]) -> _Run:
        logits: list[Tensor] = []
        taps: list[Tensor] = []
        drafts: dict[int, Tensor] = {}
        with RouteRecord(model, batch=1) as record:
            for position, token in enumerate(token_ids):
                _, row, main_hidden = model(torch.tensor([[token]]), position)
                logits.append(row.clone())
                taps.append(main_hidden.reshape(1, -1).clone())
                self._draft(model, token_ids, position, main_hidden, drafts)
        return _Run(rows=torch.cat(logits), taps=torch.cat(taps), drafts=drafts, routes=record.routes()[0])

    def _draft(
        self, model: Any, token_ids: tuple[int, ...], position: int, main_hidden: Tensor, drafts: dict[int, Tensor]
    ) -> None:
        """`forward_spec` after `position`, the taps `main_hidden` [1, 1, taps * dim] its own: it writes them into
        DSpark's windows and, from position 1 on, puts the logits of the block anchored at position + 1 in `drafts`,
        while that block's positions fit the context."""
        # why: a block anchored at p + 1 rotates positions p + 1 to p + block, which the rotary table holds only
        # inside the context; the plugin's drafter refuses such a block too, and also one whose verify row would end
        # past the context
        last_anchor = self._config.max_positions - self._config.dspark_block_size
        if position + 1 < len(token_ids) and position + 1 <= last_anchor:
            spec = model.forward_spec(torch.tensor([token_ids[position + 1]]), main_hidden, position)
            if spec is not None:
                drafts[position + 1] = spec[1][0].clone()


def _widen(model: Any, dtype: torch.dtype) -> None:
    """Each bf16 parameter and buffer of `model` held in `dtype` in place, its values exactly; the fp32 ones, which
    DeepSeek's code fixes in fp32, and the fp8 and fp4 weights with their scales keep their dtypes."""
    for module in model.modules():
        for parameter in module.parameters(recurse=False):
            if parameter.dtype == BF16:
                parameter.data = parameter.data.to(dtype)
        for name, buffer in module.named_buffers(recurse=False):
            if buffer.dtype == BF16:
                setattr(module, name, buffer.to(dtype))


def _compressor_projection(name: str) -> bool:
    """Whether `name` is a compressor's `wkv` or `wgate` (`layers.3.attn.indexer.compressor.wkv.weight`), not the
    attention's own `wkv`."""
    return name.endswith(COMPRESSOR_WEIGHTS)
