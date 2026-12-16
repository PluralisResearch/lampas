"""The driver of transformers' Qwen3.5 text model, the oracle the ring lane grades the Qwen3.5 plugin against, with the
MTP layer's forward transcribed from vLLM.

The phase-4 plan's row 15 uses transformers 5.10.1 (`transformers==5.10.1` in the root `tools` group, Apache-2.0) as
the reference itself. Its `Qwen3_5TextModel` drives its `Qwen3_5DecoderLayer`s, with a weight source's tensors, the
plugin's own seeded weights or a checkpoint's as a test reads them, copied in by name, each name, shape and dtype
checked, and nothing of the plugin run here. The model is built in bf16, the checkpoint's dtype, by making bf16 torch's
default dtype while it builds, as transformers' loader does, so the rotary frequencies stay fp32; its attention is
transformers' eager attention. With neither flash-linear-attention nor causal-conv1d installed, the layers run
transformers' pure-torch convolution and delta rules on the CPU, which the driver checks before it runs. It feeds a
prompt in the chunks it is told, one call per chunk, as a ring prefills it, so each chunk takes the reference's
multi-token path, and every later token alone, so each takes its one-token path. A chunk of one position after the
first takes the one-token path too, since transformers sends every one-position call with a cached state to
`causal_conv1d_update` and the recurrent rule, while the plugin's prefill takes the chunk form for every chunk. The
calls go through transformers' own cache with one change. Its Gated DeltaNet layers keep the recurrent state in the
dtype the rule returns, fp32, as the checkpoint's `mamba_ssm_dtype` asks and the plugin does (row 14), where
transformers' cache stores it in its convolution state's dtype, bf16 here. It records each position's logits (the
output head over the final norm, in bf16, then fp32), its normalised last rows (the taps the MTP reads), the rows after
the layers where the ring lane cuts its stages, and the recurrent and convolution states after the prompt. The MTP
layer, which transformers drops at load, runs by the forward of vLLM's `Qwen3_5MultiTokenPredictor`
(`model_executor/models/qwen3_5_mtp.py` at a94c4481, Apache-2.0), transcribed here over transformers' modules. The
token's embedding and the hidden row are each normalised, joined embedding first, projected by `fc`, and passed through
one full-attention `Qwen3_5DecoderLayer`, then `mtp.norm` and the model's output head. Its row at position p reads the
tap at p with the token at p + 1, vLLM's input shift, one position at a time; a block drafts each token by argmax from
its own previous output, and its rows past the anchor leave the cache after it.

On a CUDA device the oracle runs the kernels the plugin runs there, as DeepSeek V4's GPU oracle does (the phase-4
plan's row 1). The vendored delta rule kernels of vLLM (`pluralis.engine.kernels.triton_gated_delta.load`, with the
same pinned configurations) are bound where transformers binds flash-linear-attention's, as the module globals its
Gated DeltaNet reads when it builds, set only while the model builds, and every `nn.Linear` of the model, the head and
the MTP multiplies through the same row-invariant GEMM (`matmul_persistent`), called from here. transformers' calls go
through small adapters, since vLLM's recurrent function names its final-state flag `inplace_final_state` and returns a
state per position, and both kernels keep a state value-major, so the adapters keep transformers' key-major state in
the cache. The convolutions and the attention are transformers' own torch on either device. Each operator's body is
recorded when it runs, and a run's `kernels` names the bodies that ran, so a test can hold the oracle to the device's
kernels; the build refuses a layer bound to anything else, such as flash-linear-attention's kernels or norm, which
transformers binds at import when that package is installed. The precedent is `pluralis.testing.reference.deepseek_v4`,
the driver of DeepSeek's reference. Left out: the vision encoder.

The driver also runs the same code in float64 on the CPU, the oracle of its declared algorithm that MARGIN-1 holds the
plugin to, as the V4 and MiMo-V2 drivers do (`deepseek_v4`, `mimo_v2`). After the weights are copied, each bf16
parameter and buffer is widened to float64, which holds its values exactly, so every activation transformers keeps in
its input's dtype is float64, the logits included. The steps transformers fixes in fp32 stay in fp32: the norms, the
gated norm's variance and gate, the decay's `A_log` and `a`, the attention's softmax, the rotary table and the whole
delta rule, both of whose torch bodies cast their operands to fp32 after the l2 norm and return the state in fp32.
Their error is near 2^-24 of a value, far under the bf16 run's 2^-9. `drafts_from` feeds the MTP given taps in place of
the text model's, so a drafter, the bf16 run and the float64 run draft from the same inputs.
"""

import contextlib
import importlib
from collections.abc import Callable, Generator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Final, override

import torch
from torch import Tensor, nn
from transformers import cache_utils, masking_utils
from transformers.models.qwen3_5 import modeling_qwen3_5 as modeling
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig

from pluralis.engine.kernels import batch_invariant, triton_gated_delta
from pluralis.engine.plugins.qwen3_5.config import FULL, LINEAR, Qwen35Config
from pluralis.engine.plugins.qwen3_5.weights import EMBEDDING, LAYERS, MTP, OUTPUT_HEAD, WeightSource

CPU: Final = torch.device("cpu")
# why: the checkpoint's dtype, which the reference implementation computes in
BF16: Final = torch.bfloat16
EAGER: Final = "eager"
# why: torch's name for float32 arithmetic in IEEE single precision, the CUDA backend's setting that turns TF32 off
IEEE: Final = "ieee"
# why: the checkpoint's names of the text model's tensors begin with this, the MTP layer's with `mtp.`
TEXT_MODEL: Final = LAYERS.removesuffix("layers.")
# why: the reference's three rotary position axes, which a text position fills with one value
AXES: Final = 3
# why: transformers leaves its delta rules, its convolution update and its mask function partly unannotated; read
# through the modules' namespaces they are Any to the strict type gate, as DeepSeek's model.py is to the V4 driver
MODELING: Final = vars(modeling)
MASKING: Final = vars(masking_utils)
# why: each module global a Gated DeltaNet layer reads when it builds, the attribute it binds it to, and
# transformers' pure-torch body, which the CPU oracle runs; on CUDA the delta rules are vLLM's vendored kernels
GLOBALS: Final = {
    "chunk_gated_delta_rule": ("chunk_gated_delta_rule", "torch_chunk_gated_delta_rule"),
    "fused_recurrent_gated_delta_rule": ("recurrent_gated_delta_rule", "torch_recurrent_gated_delta_rule"),
    "causal_conv1d_update": ("causal_conv1d_update", "torch_causal_conv1d_update"),
}
# why: the globals that must hold None, so the layer convolves a chunk with its own nn.Conv1d and normalises with
# transformers' gated norm rather than causal-conv1d's or flash-linear-attention's
UNBOUND: Final = ("causal_conv1d_fn", "FusedRMSNormGated")
VLLM_CHUNK: Final = "vllm.chunk_gated_delta_rule"
VLLM_RECURRENT: Final = "vllm.fused_recurrent_gated_delta_rule"
ROW_INVARIANT_GEMM: Final = "batch_invariant_ops.matmul_persistent"


class WeightCopyError(ValueError):
    """A tensor of the plugin whose shape or dtype differs from the reference parameter of the same name."""

    def __init__(self, name: str, tensor: Tensor, parameter: Tensor) -> None:
        ours, theirs = f"{tuple(tensor.shape)} {tensor.dtype}", f"{tuple(parameter.shape)} {parameter.dtype}"
        super().__init__(f"the plugin's {name} is {ours}; the reference's parameter is {theirs}")


class UnusedWeightsError(ValueError):
    """Tensors of the plugin that no parameter of the reference takes."""

    def __init__(self, names: Sequence[str]) -> None:
        super().__init__(f"the reference has no parameter for {len(names)} plugin tensors, first {names[0]!r}")


class ReferenceKernelError(RuntimeError):
    """A reference layer bound to another kernel than its device's, so the oracle would grade the plugin against
    that kernel."""

    def __init__(self, operator: str, bound: object) -> None:
        super().__init__(f"the reference's {operator} is {bound!r}, not the kernel its device runs")


@dataclass(frozen=True, slots=True)
class RecordedBody:
    """A kernel body bound into the reference under transformers' name, adding its own name to `ran` at each call."""

    name: str
    body: Callable[..., Any]
    ran: set[str] = field(compare=False)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        self.ran.add(self.name)
        return self.body(*args, **kwargs)


class Fp32RecurrentLayer(cache_utils.LinearAttentionLayer):
    """transformers' cache of a Gated DeltaNet layer, the recurrent state kept in the dtype the delta rule returns."""

    @override
    def lazy_initialization(self, conv_states: Tensor | None = None, recurrent_states: Tensor | None = None) -> None:
        """transformers' own, but the recurrent state takes its own dtype, not the convolution state's."""
        super().lazy_initialization(conv_states=conv_states)
        if recurrent_states is not None:
            self.recurrent_states = torch.zeros_like(recurrent_states)
            self.is_recurrent_states_initialized = True


@dataclass(frozen=True, slots=True, kw_only=True)
class LinearLayerState:
    """One Gated DeltaNet layer's state in the reference's cache is a recurrent state [1, heads, key dim, value dim] in
    fp32 and a convolution state [1, packed, kernel] in bf16, which holds the inputs of the kernel's positions before
    the next one, oldest first."""

    recurrent: Tensor
    conv: Tensor


@dataclass(frozen=True, slots=True, kw_only=True)
class QwenRun:
    """A sequence through the reference: each position's logits [n, vocab] in fp32 and taps [n, hidden] in bf16; the
    rows after each cut layer c (the output of layer c - 1) [n, hidden] in bf16; each Gated DeltaNet layer's state
    after the prompt, by layer; at each anchor the logits [K, vocab] in fp32 of the K drafts the MTP made there; and
    the name of every kernel body that ran. In the float64 run each tensor is float64 but the recurrent states, fp32.
    """

    logits: Tensor
    taps: Tensor
    rows_at: dict[int, Tensor]
    prompt_state: dict[int, LinearLayerState]
    drafts: dict[int, Tensor]
    kernels: frozenset[str] = frozenset()


@dataclass(frozen=True, slots=True, kw_only=True)
class QwenModules:
    """transformers' modules holding a weight source's tensors: the text model, the output head and the MTP's."""

    model: Any
    head: nn.Linear
    mtp: Any


def text_config(config: Qwen35Config, layer_types: Sequence[str]) -> Qwen3_5TextConfig:
    """transformers' configuration of the plugin's, with `layer_types` (the MTP layer is one full-attention layer
    of the same shapes), eager attention and the context as `max_position_embeddings`."""
    # why: the base configuration takes the attention implementation as a keyword its dataclass does not declare
    eager: dict[str, Any] = {"attn_implementation": EAGER}
    rope = {
        "rope_type": "default",
        "rope_theta": config.rope_theta,
        "partial_rotary_factor": config.partial_rotary_factor,
        "mrope_section": list(config.mrope_section),
        "mrope_interleaved": True,
    }
    return Qwen3_5TextConfig(
        vocab_size=config.vocab_size,
        hidden_size=config.hidden_size,
        intermediate_size=config.intermediate_size,
        num_hidden_layers=len(layer_types),
        layer_types=list(layer_types),
        num_attention_heads=config.num_attention_heads,
        num_key_value_heads=config.num_key_value_heads,
        head_dim=config.head_dim,
        rms_norm_eps=config.rms_norm_eps,
        linear_conv_kernel_dim=config.linear_conv_kernel_dim,
        linear_key_head_dim=config.linear_key_head_dim,
        linear_value_head_dim=config.linear_value_head_dim,
        linear_num_key_heads=config.linear_num_key_heads,
        linear_num_value_heads=config.linear_num_value_heads,
        rope_parameters=rope,
        max_position_embeddings=config.max_positions,
        tie_word_embeddings=config.tie_word_embeddings,
        **eager,
    )


def _vllm_chunk(kernels: triton_gated_delta.GatedDeltaKernels) -> Callable[..., tuple[Tensor, Tensor]]:
    """vLLM's chunk function under transformers' call, the state key-major on the way in and out."""

    def chunk(
        query: Tensor, key: Tensor, value: Tensor, *, initial_state: Tensor | None = None, **rest: Any
    ) -> tuple[Tensor, Tensor]:
        initial = None if initial_state is None else initial_state.transpose(-1, -2).contiguous()
        out, final = kernels.chunk_rule(query, key, value, initial_state=initial, **rest)
        return out, final.transpose(-1, -2)

    return chunk


def _vllm_recurrent(kernels: triton_gated_delta.GatedDeltaKernels) -> Callable[..., tuple[Tensor, Tensor]]:
    """vLLM's recurrent function under transformers' call, which writes the state out of place, one per position, and
    returns the last one key-major, as flash-linear-attention's `output_final_state` returns it."""

    def recurrent(
        query: Tensor, key: Tensor, value: Tensor, *, initial_state: Tensor, output_final_state: bool, **rest: Any
    ) -> tuple[Tensor, Tensor]:
        del output_final_state
        first = initial_state.transpose(-1, -2).contiguous()
        out, states = kernels.recurrent_rule(query, key, value, initial_state=first, inplace_final_state=False, **rest)
        return out, states[-1:].transpose(-1, -2)

    return recurrent


def kernel_bodies(device: torch.device, ran: set[str]) -> dict[str, RecordedBody]:
    """Each module global's recorded body on `device`, transformers' pure-torch bodies on the CPU, and vLLM's vendored
    delta rules with transformers' convolution update on CUDA."""
    torch_bodies = {name: RecordedBody(body, MODELING[body], ran) for name, (_, body) in GLOBALS.items()}
    if device.type != "cuda":
        return torch_bodies
    kernels = triton_gated_delta.load(device)
    return torch_bodies | {
        "chunk_gated_delta_rule": RecordedBody(VLLM_CHUNK, _vllm_chunk(kernels), ran),
        "fused_recurrent_gated_delta_rule": RecordedBody(VLLM_RECURRENT, _vllm_recurrent(kernels), ran),
    }


@contextlib.contextmanager
def bound_bodies(bodies: Mapping[str, RecordedBody]) -> Generator[None]:
    """`bodies` as transformers' module globals for the block, refusing a global another package already bound."""
    present = [name for name in (*GLOBALS, *UNBOUND) if MODELING[name] is not None]
    if present:
        raise ReferenceKernelError(present[0], MODELING[present[0]])
    for name, body in bodies.items():
        setattr(modeling, name, body)
    try:
        yield
    finally:
        for name in GLOBALS:
            setattr(modeling, name, None)


def check_kernels(model: Any, bodies: Mapping[str, RecordedBody]) -> None:
    """Refuse a model whose Gated DeltaNet layers bound other bodies than `bodies`, a chunk convolution other than
    their own nn.Conv1d, or a gated norm other than transformers'."""
    for layer in model.layers:
        if layer.layer_type != LINEAR:
            continue
        mixer = layer.linear_attn
        for name, (attribute, _) in GLOBALS.items():
            if getattr(mixer, attribute) is not bodies[name]:
                raise ReferenceKernelError(attribute, getattr(mixer, attribute))
        if mixer.causal_conv1d_fn is not None:
            raise ReferenceKernelError("causal_conv1d_fn", mixer.causal_conv1d_fn)
        if type(mixer.norm) is not modeling.Qwen3_5RMSNormGated:
            raise ReferenceKernelError("norm", mixer.norm)


def row_invariant_linears(modules: Sequence[nn.Module], ran: set[str]) -> None:
    """Every nn.Linear of `modules` multiplying through the row-invariant GEMM the plugin runs on CUDA, x times the
    weight transposed with its leading dims as rows."""
    matmul = RecordedBody(
        ROW_INVARIANT_GEMM, importlib.import_module(batch_invariant.BATCH_INVARIANT_OPS).matmul_persistent, ran
    )
    for linear in (module for root in modules for module in root.modules() if isinstance(module, nn.Linear)):

        def forward(x: Tensor, weight: Tensor = linear.weight) -> Tensor:
            return matmul(x.reshape(-1, x.size(-1)), weight.t()).view(*x.shape[:-1], weight.size(0))

        # why: nn.Module calls the forward it finds on the instance first, so this shadows nn.Linear's own
        vars(linear)["forward"] = forward


def _copy_weights(module: nn.Module, prefix: str, weights: WeightSource, used: set[str]) -> None:
    """Copy the plugin's tensor `prefix + name` into each parameter `name` of `module`, refusing a mismatch."""
    with torch.no_grad():
        for name, parameter in module.named_parameters():
            tensor = weights.tensor(f"{prefix}{name}")
            if tensor.shape != parameter.shape or tensor.dtype != parameter.dtype:
                raise WeightCopyError(f"{prefix}{name}", tensor, parameter)
            parameter.copy_(tensor)
            used.add(f"{prefix}{name}")


class ReferenceQwen35:
    """transformers' Qwen3.5 text model and vLLM's MTP forward on a plugin configuration and the plugin's seeded
    weights, computing on `device` in `dtype`: bf16, the reference implementation, or float64 on the CPU, the oracle of
    its declared algorithm; each run is computed once."""

    def __init__(
        self, config: Qwen35Config, weights: WeightSource, *, device: torch.device = CPU, dtype: torch.dtype = BF16
    ) -> None:
        self._config = config
        self._weights = weights
        self._device = device
        self._dtype = dtype
        self._runs: dict[tuple[object, ...], QwenRun] = {}

    def run(
        self,
        token_ids: Sequence[int],
        *,
        prompt_chunks: Sequence[int],
        anchors: Sequence[int] = (),
        draft_length: int = 0,
        cuts: Sequence[int] = (),
    ) -> QwenRun:
        """The sequence `token_ids` with its first `sum(prompt_chunks)` tokens fed in chunks of those lengths and every
        later token alone; the MTP drafts `draft_length` tokens at each anchor, a position from 1 to the last, whose
        token is the newest committed one; `cuts` are the layers after which the ring lane's stages end."""
        key = (tuple(token_ids), tuple(prompt_chunks), tuple(anchors), draft_length, tuple(cuts))
        if key not in self._runs:
            self._set_backends()
            ran = set[str]()
            with torch.device(self._device), torch.no_grad():
                modules = self._build(ran)
                run = self._feed(modules, tuple(token_ids), tuple(prompt_chunks), tuple(cuts))
                drafts = mtp_drafts(modules, tuple(token_ids), run.taps, frozenset(anchors), draft_length)
            self._runs[key] = QwenRun(
                logits=run.logits,
                taps=run.taps,
                rows_at=run.rows_at,
                prompt_state=run.prompt_state,
                drafts=drafts,
                kernels=frozenset(ran),
            )
        return self._runs[key]

    def drafts_from(
        self, token_ids: Sequence[int], taps: Tensor, *, anchors: Sequence[int], draft_length: int
    ) -> dict[int, Tensor]:
        """The logits [K, vocab] of the K drafts the MTP makes at each anchor, as `run` gives them, from `taps` [n,
        hidden] for the n positions of `token_ids` in place of the text model's own; the text model never runs. The
        taps are cast to the reference's dtype, which holds bf16 taps exactly."""
        self._set_backends()
        with torch.device(self._device), torch.no_grad():
            modules = self._build(set[str]())
            return mtp_drafts(
                modules, tuple(token_ids), taps.to(self._device, self._dtype), frozenset(anchors), draft_length
            )

    def _set_backends(self) -> None:
        """The backends' settings, one thread and deterministic algorithms, and on CUDA float32 products in IEEE
        float32 rather than TF32 and bf16 products summed in float32, so the oracle and the plugin reduce in the same
        order in one process."""
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        if self._device.type == "cuda":
            torch.backends.cuda.matmul.fp32_precision = IEEE
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False

    def _build(self, ran: set[str]) -> QwenModules:
        """The text model, the output head and the MTP modules, built in bf16 on the device's kernels, holding the
        plugin's weights and then widened to the reference's dtype; the bodies that run are added to `ran`."""
        config = self._config
        bodies = kernel_bodies(self._device, ran)
        default = torch.get_default_dtype()
        torch.set_default_dtype(torch.bfloat16)
        try:
            with bound_bodies(bodies):
                model = modeling.Qwen3_5TextModel(text_config(config, config.layer_types))
            head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
            mtp: Any = nn.ModuleDict(
                {
                    "fc": nn.Linear(2 * config.hidden_size, config.hidden_size, bias=False),
                    "pre_fc_norm_embedding": modeling.Qwen3_5RMSNorm(config.hidden_size, eps=config.rms_norm_eps),
                    "pre_fc_norm_hidden": modeling.Qwen3_5RMSNorm(config.hidden_size, eps=config.rms_norm_eps),
                    "layers": nn.ModuleList([modeling.Qwen3_5DecoderLayer(text_config(config, (FULL,)), 0)]),
                    "norm": modeling.Qwen3_5RMSNorm(config.hidden_size, eps=config.rms_norm_eps),
                }
            )
        finally:
            torch.set_default_dtype(default)
        check_kernels(model, bodies)
        used = set[str]()
        _copy_weights(model, TEXT_MODEL, self._weights, used)
        # why: bound by the configuration's own flag, apart from the plugin's `output_head`, so an oracle that shared a
        # wrong head with the plugin cannot match it
        head_weight = EMBEDDING if config.tie_word_embeddings else OUTPUT_HEAD
        _copy_weights(head, head_weight.removesuffix("weight"), self._weights, used)
        _copy_weights(mtp, MTP, self._weights, used)
        unused = sorted(set(self._weights.names()) - used)
        if unused:
            raise UnusedWeightsError(unused)
        if self._dtype != BF16:
            for module in (model, head, mtp):
                _widen(module, self._dtype)
        if self._device.type == "cuda":
            row_invariant_linears((model, head, mtp), ran)
        return QwenModules(model=model.eval(), head=head.eval(), mtp=mtp.eval())

    def _feed(
        self, modules: QwenModules, token_ids: tuple[int, ...], prompt_chunks: tuple[int, ...], cuts: tuple[int, ...]
    ) -> QwenRun:
        """The target runs the prompt in its chunks, then every token alone, and returns what each call gives, along
        with the Gated DeltaNet states after the prompt's last chunk. It makes no drafts."""
        cache = qwen_cache(self._config.layer_types)
        logits: list[Tensor] = []
        taps: list[Tensor] = []
        rows: dict[int, list[Tensor]] = {cut: [] for cut in cuts}
        prompt_state: dict[int, LinearLayerState] = {}
        start = 0
        calls = [*prompt_chunks, *([1] * (len(token_ids) - sum(prompt_chunks)))]
        for index, count in enumerate(calls):
            ids = torch.tensor([token_ids[start : start + count]])
            out = modules.model(input_ids=ids, past_key_values=cache, use_cache=True, output_hidden_states=True)
            taps.append(out.last_hidden_state[0])
            logits.append(_logits(modules.head(out.last_hidden_state)[0]))
            for cut in cuts:
                rows[cut].append(out.hidden_states[cut][0])
            if index == len(prompt_chunks) - 1:
                prompt_state = self._linear_states(cache)
            start += count
        return QwenRun(
            logits=torch.cat(logits),
            taps=torch.cat(taps),
            rows_at={cut: torch.cat(parts) for cut, parts in rows.items()},
            prompt_state=prompt_state,
            drafts={},
        )

    def _linear_states(self, cache: cache_utils.Cache) -> dict[int, LinearLayerState]:
        """A copy of each Gated DeltaNet layer's state in the cache, by layer."""
        states: dict[int, LinearLayerState] = {}
        for layer, kind in enumerate(self._config.layer_types):
            if kind == LINEAR:
                held: Any = cache.layers[layer]
                states[layer] = LinearLayerState(
                    recurrent=held.recurrent_states.clone(), conv=held.conv_states.clone()
                )
        return states


def _widen(module: nn.Module, dtype: torch.dtype) -> None:
    """Each bf16 parameter and buffer of `module` held in `dtype` in place, its values exactly; the fp32 rotary table,
    which transformers fixes in fp32, keeps its dtype."""
    for held in module.modules():
        for parameter in held.parameters(recurse=False):
            if parameter.dtype == BF16:
                parameter.data = parameter.data.to(dtype)
        for name, buffer in held.named_buffers(recurse=False):
            if buffer.dtype == BF16:
                setattr(held, name, buffer.to(dtype))


def _logits(head_rows: Tensor) -> Tensor:
    """The output head's rows as logits: a bf16 head's widened to fp32, as the plugin returns them, and a float64
    head's kept in float64."""
    return head_rows.to(torch.promote_types(head_rows.dtype, torch.float32))


def qwen_cache(layer_types: Sequence[str]) -> cache_utils.Cache:
    """transformers' cache for these layers, its Gated DeltaNet layers keeping an fp32 recurrent state."""
    layers: list[Any] = [
        Fp32RecurrentLayer() if kind == LINEAR else cache_utils.DynamicLayer() for kind in layer_types
    ]
    return cache_utils.Cache(layers=layers)


def mtp_drafts(
    modules: QwenModules, token_ids: tuple[int, ...], taps: Tensor, anchors: frozenset[int], draft_length: int
) -> dict[int, Tensor]:
    """The MTP's rows over the sequence in order, row p from the tap at p and the token at p + 1, and at each anchor
    the block drafted from the row before it, whose rows past the anchor then leave the cache."""
    cache = qwen_cache((FULL,))
    drafts: dict[int, Tensor] = {}
    for position in range(len(token_ids) - 1):
        token, hidden = token_ids[position + 1], taps[position].view(1, 1, -1)
        if position + 1 not in anchors or draft_length == 0:
            mtp_row(modules, cache, position, token, hidden)
            continue
        block: list[Tensor] = []
        for slot in range(draft_length):
            hidden = mtp_row(modules, cache, position + slot, token, hidden)
            block.append(_logits(modules.head(hidden)).view(-1))
            token = int(block[-1].argmax())
        cache.crop(position + 1)
        drafts[position + 1] = torch.stack(block)
    return drafts


def mtp_row(modules: QwenModules, cache: cache_utils.Cache, position: int, token: int, hidden: Tensor) -> Tensor:
    """vLLM's `Qwen3_5MultiTokenPredictor.forward` for one position, which gives the MTP layer's normalised output
    [1, 1, hidden] at `position` for `token`, the one after it, and `hidden`, the row at it."""
    mtp, layer = modules.mtp, modules.mtp["layers"][0]
    embedded = mtp["pre_fc_norm_embedding"](modules.model.embed_tokens(torch.tensor([[token]])))
    x = mtp["fc"](torch.cat([embedded, mtp["pre_fc_norm_hidden"](hidden)], dim=-1))
    position_ids = torch.tensor([[[position]]]).expand(AXES, 1, 1)
    mask = MASKING["create_causal_mask"](
        config=layer.self_attn.config,
        inputs_embeds=x,
        attention_mask=None,
        past_key_values=cache,
        position_ids=position_ids[0],
    )
    x = layer(
        x,
        position_embeddings=modules.model.rotary_emb(x, position_ids),
        attention_mask=mask,
        position_ids=position_ids[0],
        past_key_values=cache,
        use_cache=True,
    )
    return mtp["norm"](x)
