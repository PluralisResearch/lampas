"""The driver of transformers' Qwen3.5 text model cut at one stage's layers, the oracle a real stage is graded against
on a GPU that holds one stage of Qwen3.8-27B and no more.

Precedent: `pluralis.testing.reference.qwen3_5`, the whole model's driver, whose kernel bodies, cache and MTP forward
this one shares, and the phase-4 plan's GPU oracle, which for a real stage builds only the reference's blocks for the
stage's layer range, with the head's embedding or the tail's output head where the stage holds them. transformers'
`Qwen3_5TextModel` is built for the stage's layer
types alone, its layer i the model's layer `layers.start + i`, on the meta device, so building it allocates nothing.
Each parameter then becomes the weight source's own tensor, never a copy, since a Qwen3.8-27B stage's 18.3 to 20.4 GB
fit a 24 GB card once and not twice. The rotary table is a buffer, so it is built again on the stage's device, as the
whole model's driver builds it there. The head embeds its tokens, and a later stage takes the rows the stage before it
sent as `inputs_embeds`, its positions counted from its own cache. A stage that is not the tail ends at its last layer,
so its final norm is the identity and its last hidden state is the row it sends; transformers writes the normed last
hidden state over the last layer's recorded output, so the rows are not read from there. The tail's taps are its last
hidden state after the final norm and its logits the output head over them in bf16, then fp32, and its MTP drafts as
the whole model's driver drafts. Left out: the vision encoder, and the prompt state the whole model's driver records,
which no real-stage check reads.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Final

import torch
from torch import Tensor, nn
from transformers.models.qwen3_5 import modeling_qwen3_5 as modeling

from pluralis.engine.plugins.qwen3_5.config import FULL, LINEAR, Qwen35Config
from pluralis.engine.plugins.qwen3_5.weights import EMBEDDING, FINAL_NORM, LAYERS, MTP, OUTPUT_HEAD, WeightSource
from pluralis.testing.reference.qwen3_5 import (
    CPU,
    IEEE,
    QwenModules,
    RecordedBody,
    UnusedWeightsError,
    WeightCopyError,
    bound_bodies,
    check_kernels,
    kernel_bodies,
    mtp_drafts,
    qwen_cache,
    row_invariant_linears,
    text_config,
)


class StageWithoutAttentionError(ValueError):
    """A stage the oracle cannot run, since transformers' text model counts a call's positions from its cache's
    attention layers and the stage holds none."""

    def __init__(self, layers: range) -> None:
        super().__init__(f"the stage of layers {layers.start} to {layers.stop - 1} holds no attention layer")


# why: the module globals of transformers' Gated DeltaNet that hold the two delta rule bodies (the driver's `GLOBALS`)
CHUNK_RULE: Final = "chunk_gated_delta_rule"
RECURRENT_RULE: Final = "fused_recurrent_gated_delta_rule"


@dataclass(frozen=True, slots=True, kw_only=True)
class RuleCall:
    """The operands transformers handed a delta rule body on the stage, on the CPU: query and key [1, n, value heads,
    key dim] in bf16, repeated to the value heads and not yet normalised, value [1, n, value heads, value dim] in bf16,
    the decay g [1, n, value heads] in fp32, the write strength beta [1, n, value heads] in bf16, and the state the
    call starts from [1, value heads, key dim, value dim] in fp32, key-major, or None from zeros."""

    query: Tensor
    key: Tensor
    value: Tensor
    g: Tensor
    beta: Tensor
    initial: Tensor | None


@dataclass(frozen=True, slots=True, kw_only=True)
class StageRun:
    """A sequence through one stage of the reference: the rows after its last layer [n, hidden] in bf16, which a stage
    before the tail sends; on the tail each position's logits [n, vocab] in fp32 and taps [n, hidden] in bf16, None
    elsewhere; at each anchor the logits [K, vocab] in fp32 of the K drafts the tail's MTP made there; and the name of
    every kernel body that ran. With `capture`, `rule_calls` holds the first call of each delta rule body by its
    rows and whether it started from zeros, keyed as `chunk-<rows>-from-zeros`, `chunk-<rows>-after-a-state` and
    `recurrent-<rows>`."""

    rows: Tensor
    logits: Tensor | None
    taps: Tensor | None
    drafts: dict[int, Tensor] = field(default_factory=dict[int, Tensor])
    kernels: frozenset[str] = frozenset()
    rule_calls: dict[str, RuleCall] = field(default_factory=dict[str, RuleCall])


def _capturing(rule: str, body: Callable[..., Any], calls: dict[str, RuleCall]) -> Callable[..., Any]:
    """`body` under transformers' call of the delta rule `rule`, keeping the operands of its first call of each key in
    `calls`."""

    def call(query: Tensor, key: Tensor, value: Tensor, *, initial_state: Tensor | None = None, **rest: Any) -> Any:
        start = "from-zeros" if initial_state is None else "after-a-state"
        rows = query.shape[1]
        name = f"recurrent-{rows}" if rule == RECURRENT_RULE else f"chunk-{rows}-{start}"
        if name not in calls:
            calls[name] = RuleCall(
                query=query.cpu(),
                key=key.cpu(),
                value=value.cpu(),
                g=rest["g"].cpu(),
                beta=rest["beta"].cpu(),
                # why: on the CPU `cpu()` hands back the cache tensor itself, which transformers writes the layer's
                # later states into in place, so the state the call started from is kept as a copy
                initial=None if initial_state is None else initial_state.to(CPU, copy=True),
            )
        return body(query, key, value, initial_state=initial_state, **rest)

    return call


def _alias(module: nn.Module, prefix: str, weights: WeightSource, used: set[str]) -> None:
    """Make each parameter `name` of `module` the source's own tensor `prefix + name`, no copy, refusing a tensor
    whose shape or dtype is not the parameter's."""
    for name, parameter in list(module.named_parameters()):
        tensor = weights.tensor(f"{prefix}{name}")
        if tensor.shape != parameter.shape or tensor.dtype != parameter.dtype:
            raise WeightCopyError(f"{prefix}{name}", tensor, parameter)
        owner, _, attribute = name.rpartition(".")
        setattr(module.get_submodule(owner), attribute, nn.Parameter(tensor, requires_grad=False))
        used.add(f"{prefix}{name}")


class ReferenceQwen35Stage:
    """transformers' Qwen3.5 text model cut at `layers` of a plugin configuration, with vLLM's MTP forward on the
    tail, holding a weight source's tensors as its parameters, computing on `device`. The source holds exactly the
    stage's tensors, and the MTP layer's and the embedding on the tail. A stage of Gated DeltaNet layers alone is
    refused, since transformers' model counts its positions from an attention layer's cache; every stage of
    Qwen3.8-27B's three-stage cut holds five or six attention layers."""

    def __init__(
        self, config: Qwen35Config, weights: WeightSource, layers: range, *, device: torch.device = CPU
    ) -> None:
        self._config = config
        self._weights = weights
        self._layers = layers
        self._device = device
        self._types = config.layer_types[layers.start : layers.stop]
        if all(kind == LINEAR for kind in self._types):
            raise StageWithoutAttentionError(layers)
        self._tail = layers.stop == config.num_hidden_layers

    def run(
        self,
        token_ids: Sequence[int],
        *,
        hidden: Tensor | None,
        prompt_chunks: Sequence[int],
        anchors: Sequence[int] = (),
        draft_length: int = 0,
        capture: bool = False,
    ) -> StageRun:
        """The sequence `token_ids` through the stage, its first `sum(prompt_chunks)` positions in chunks of those
        lengths and every later one alone. The head embeds the tokens, and a later stage takes `hidden` [n, hidden] in
        bf16, every position's row from the stage before it. On the tail the MTP drafts `draft_length` tokens at each
        anchor, a position whose token is the newest committed one. With `capture` the run keeps the operands of each
        delta rule body's first call of each kind, the real operands a kernel gate replays."""
        # why: the backends' settings, one thread and deterministic algorithms, and on CUDA float32 products in IEEE
        # float32 rather than TF32 and bf16 products summed in float32, as the whole model's driver and the plugin run
        # them
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        if self._device.type == "cuda":
            torch.backends.cuda.matmul.fp32_precision = IEEE
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
        ran = set[str]()
        calls: dict[str, RuleCall] | None = {} if capture else None
        with torch.device(self._device), torch.no_grad():
            modules = self._build(ran, calls)
            run = self._feed(modules, tuple(token_ids), hidden, tuple(prompt_chunks))
            drafts = (
                {}
                if run.taps is None
                else mtp_drafts(modules, tuple(token_ids), run.taps, frozenset(anchors), draft_length)
            )
        return StageRun(
            rows=run.rows,
            logits=run.logits,
            taps=run.taps,
            drafts=drafts,
            kernels=frozenset(ran),
            rule_calls=calls or {},
        )

    def _build(self, ran: set[str], calls: dict[str, RuleCall] | None) -> QwenModules:
        """The stage's text model, and on the tail the output head and the MTP modules, built on the meta device in
        bf16 over the device's kernel bodies, then holding the source's tensors; the bodies that run are added to
        `ran`, and with `calls` the delta rules' first operands to it."""
        config = self._config
        bodies = kernel_bodies(self._device, ran)
        if calls is not None:
            for rule in (CHUNK_RULE, RECURRENT_RULE):
                recorded = bodies[rule]
                bodies[rule] = RecordedBody(recorded.name, _capturing(rule, recorded.body, calls), ran)
        text = text_config(config, self._types)
        default = torch.get_default_dtype()
        torch.set_default_dtype(torch.bfloat16)
        try:
            with torch.device("meta"):
                with bound_bodies(bodies):
                    # why: the driver takes a non-tail stage's final norm away, which transformers' types refuse
                    model: Any = modeling.Qwen3_5TextModel(text)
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
            model.rotary_emb = modeling.Qwen3_5TextRotaryEmbedding(config=text)
        finally:
            torch.set_default_dtype(default)
        check_kernels(model, bodies)
        used = set[str]()
        for index, layer in enumerate(model.layers):
            _alias(layer, f"{LAYERS}{self._layers.start + index}.", self._weights, used)
        if self._layers.start == 0 or self._tail:
            _alias(model.embed_tokens, EMBEDDING.removesuffix("weight"), self._weights, used)
        held: tuple[nn.Module, ...] = (model,)
        if self._tail:
            _alias(model.norm, FINAL_NORM.removesuffix("weight"), self._weights, used)
            # why: bound by the configuration's own flag, apart from the plugin's `output_head`
            head_weight = EMBEDDING if self._config.tie_word_embeddings else OUTPUT_HEAD
            _alias(head, head_weight.removesuffix("weight"), self._weights, used)
            _alias(mtp, MTP, self._weights, used)
            held = (model, head, mtp)
        else:
            model.norm = nn.Identity()
        unused = sorted(set(self._weights.names()) - used)
        if unused:
            raise UnusedWeightsError(unused)
        if self._device.type == "cuda":
            row_invariant_linears(held, ran)
        return QwenModules(model=model.eval(), head=head.eval(), mtp=mtp.eval())

    def _feed(
        self, modules: QwenModules, token_ids: tuple[int, ...], hidden: Tensor | None, prompt_chunks: tuple[int, ...]
    ) -> StageRun:
        """The stage runs the prompt in its chunks, then every position alone, and returns what each call gives."""
        cache = qwen_cache(self._types)
        rows: list[Tensor] = []
        logits: list[Tensor] = []
        taps: list[Tensor] = []
        start = 0
        calls = [*prompt_chunks, *([1] * (len(token_ids) - sum(prompt_chunks)))]
        for count in calls:
            if hidden is None:
                inputs = {"input_ids": torch.tensor([token_ids[start : start + count]])}
            else:
                inputs = {"inputs_embeds": hidden[start : start + count].to(self._device).view(1, count, -1)}
            out = modules.model(**inputs, past_key_values=cache, use_cache=True)
            rows.append(out.last_hidden_state[0])
            if self._tail:
                taps.append(out.last_hidden_state[0])
                logits.append(modules.head(out.last_hidden_state)[0].float())
            start += count
        return StageRun(
            rows=torch.cat(rows),
            logits=torch.cat(logits) if self._tail else None,
            taps=torch.cat(taps) if self._tail else None,
        )
