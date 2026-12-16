"""The operator functions of the layer code, each dispatching on its input's device.

The CPU implementations are `reference`, DeepSeek's kernels in plain torch with their sources in its docstring, and
`gated_delta`, Qwen3.5's short convolution and gated delta rule as transformers writes them in plain torch. On a CUDA
device, the nine operators DeepSeek ships a kernel for run DeepSeek's tilelang kernels and fast_hadamard_transform
through `tilelang_v4`, as the reference kernels, with the sparse attention refused where DeepSeek's kernel doesn't fit
the GPU's shared memory per block; a V4 stage there attends over an fp8 state (`fp8_ds_mla`). Each is held to its CPU
reference by KERNEL-1, bit for bit where the kernel is exact. The rotary embedding and the ordered top-k, which
DeepSeek computes in plain torch, run the same plain-torch function on either device. A state write, `scatter_rows`, is
torch's `index_copy_` on the CPU and one Triton launch on a CUDA device (`scatter_rows_kernel`), where `index_copy_`
under deterministic algorithms takes about 15 launches. On a CUDA device Qwen3.5's matrix products run
`batch_invariant`, a GEMM whose rows keep their bits at any row count, its delta rule runs vLLM's Triton kernels
through `triton_gated_delta`, and its short convolutions run torch's own kernels, as on the CPU. QKERNEL-1 holds each
to its CPU reference. A device's recurrent kernels keep the delta rule's state in their own layout, which
`value_major_state` names, so the plugin allocates the slots the device's kernel reads. A stage loads the vendored
kernels its model runs when it starts, through the `bind_` functions, which name each kernel with its configuration
(`binding.KernelBinding`), so the stage reports them before it serves and refuses one that would run otherwise
(QREPORT-1). Faster kernels join behind these same functions, each held to its reference by KERNEL-1 and MARGIN-1. A
frame's hyper-connection mixes run vLLM's and SGLang's released tilelang kernels on a CUDA device
(`hyper_connections`), each mix's post, product, Sinkhorn split and norm in two launches. A mixture of experts' routed
experts run on a CUDA device in two fused launches from the layer's bank (`fused_experts`), which each plugin binds and
calls itself with its model's recipe, and on the CPU DeepSeek's GEMM (`reference.routed_fp4_gemm`, `fp4_gemm`). The
quantisation of a GEMM's input with power-of-two scales stored as e8m0 runs SGLang's per-token group quantiser
(`group_quant`), byte for byte DeepSeek's kernel's values and scales, for a caller whose input widths its bake-off ran
(`sglang=True`) at every width a multiple of 512 on the architecture the bake-off measured, and a stage names the
kernel each of its widths runs (`bind_fp8_quant`). A learned layer's expert gate of V4 Flash or V4 Pro runs SGLang's
tiny GEMM and fused router (`expert_gate`) on the architecture its bake-off measured, from the gate weight kept in bf16
(`router_gate_serves`), and a stage names what its learned gates run (`bind_router_gate`). A V4 attention of V4 Flash's
or V4 Pro's shape normalises its two latents and then scales, rotates and writes its rows into the window ring by
vLLM's kernels (`norm_rope_insert`) on the architecture their bake-off measured (`norm_rope_insert_serves`), and a
stage names what its attention runs (`bind_norm_rope_insert`). V4's output latent projection `wo_a` in fp8, behind its
switch, runs SGLang's `wo_a` quantiser and DeepGEMM's `fp8_einsum` through `fp8_wo_a`. V4's dense fp8 projections,
behind their switch, run DeepGEMM's `fp8_gemm_nt` at the shapes and row counts its bake-off served (`deep_gemm_fp8`),
given the weight's scales in DeepGEMM's layout, and DeepSeek's GEMM elsewhere. A device with no implementation is
refused by name rather than computed elsewhere.
"""

from collections.abc import Iterable

import torch
import torch.nn.functional as F
from torch import Tensor

from pluralis.engine.kernels import (
    batch_invariant,
    deep_gemm_fp8,
    expert_gate,
    gated_delta,
    group_quant,
    hyper_connections,
    norm_rope_insert,
    reference,
    scatter_rows_kernel,
    tilelang_v4,
    triton_gated_delta,
)
from pluralis.engine.kernels.binding import KernelBinding
from pluralis.engine.kernels.reference import HyperMix


class UnsupportedDeviceError(RuntimeError):
    """An operator was called on a device it has no implementation for."""

    def __init__(self, operator: str, device: torch.device) -> None:
        self.operator = operator
        self.device = device
        super().__init__(f"{operator} has no implementation on the {device.type} device")


def act_quant(x: Tensor, block_size: int, *, round_scale: bool) -> None:
    """Simulate fp8 e4m3 in place, one scale per `block_size` elements of the last dim (`reference.act_quant`)."""
    match x.device.type:
        case "cpu":
            reference.act_quant(x, block_size, round_scale=round_scale)
        case "cuda":
            tilelang_v4.act_quant(x, block_size, round_scale=round_scale)
        case _:
            raise UnsupportedDeviceError("act_quant", x.device)


def fp8_quant(
    x: Tensor, block_size: int, *, round_scale: bool, scale_dtype: torch.dtype, sglang: bool = False
) -> tuple[Tensor, Tensor]:
    """Quantise to fp8 e4m3 as a GEMM's input: the values and one scale per `block_size` elements of the last dim, in
    `scale_dtype` (`reference.fp8_quant`); on a CUDA device SGLang's group quantiser where the caller asks for it
    (`sglang`) and it serves the call (`group_quant.serves`), and DeepSeek's kernel otherwise. A caller asks for it
    only at input widths SGLang's quantiser's bake-off ran, since a released kernel serves only where it was
    measured."""
    match x.device.type:
        case "cpu":
            return reference.fp8_quant(x, block_size, round_scale=round_scale, scale_dtype=scale_dtype)
        case "cuda" if sglang and group_quant.serves(x, block_size, round_scale=round_scale, scale_dtype=scale_dtype):
            return group_quant.quantise(x)
        case "cuda":
            return tilelang_v4.fp8_quant(x, block_size, round_scale=round_scale, scale_dtype=scale_dtype)
        case _:
            raise UnsupportedDeviceError("fp8_quant", x.device)


def bind_fp8_quant(widths: Iterable[int], device: torch.device) -> tuple[KernelBinding, ...]:
    """Build SGLang's group quantiser on `device` once a process where it serves the device and name the kernel each
    input width of the power-of-two e8m0 quantisation runs (`group_quant.bind`); none on the CPU, where every width
    runs the reference."""
    match device.type:
        case "cpu":
            return ()
        case "cuda":
            return group_quant.bind(widths, device)
        case _:
            raise UnsupportedDeviceError("bind_fp8_quant", device)


def fp4_simulate(x: Tensor, block_size: int) -> None:
    """Simulate fp4 e2m1 in place, one power-of-two scale per `block_size` elements (`reference.fp4_simulate`)."""
    match x.device.type:
        case "cpu":
            reference.fp4_simulate(x, block_size)
        case "cuda":
            tilelang_v4.fp4_simulate(x, block_size)
        case _:
            raise UnsupportedDeviceError("fp4_simulate", x.device)


def fp4_quant(x: Tensor, block_size: int) -> tuple[Tensor, Tensor]:
    """Quantise to packed fp4 e2m1, two codes a byte, with one e8m0 scale per `block_size` elements of the last dim
    (`reference.fp4_quant`)."""
    match x.device.type:
        case "cpu":
            return reference.fp4_quant(x, block_size)
        case "cuda":
            return tilelang_v4.fp4_quant(x, block_size)
        case _:
            raise UnsupportedDeviceError("fp4_quant", x.device)


def fp8_gemm(
    a: Tensor, a_scale: Tensor, b: Tensor, b_scale: Tensor, *, deep_gemm_scale: Tensor | None = None
) -> Tensor:
    """a [..., k] in fp8 times b [n, k] in fp8, transposed, each with its block scales, giving [..., n] in bf16
    (`reference.fp8_gemm`). Given b's scales in DeepGEMM's layout (`deep_gemm_fp8.weight_scales`), a CUDA device runs
    DeepGEMM's GEMM where it serves b's shape at a's rows (`deep_gemm_fp8.serves`), and DeepSeek's elsewhere."""
    rows = a.numel() // a.size(-1)
    match a.device.type:
        case "cpu":
            return reference.fp8_gemm(a, a_scale, b, b_scale)
        case "cuda" if deep_gemm_scale is not None and deep_gemm_fp8.serves(b.size(0), b.size(1), rows):
            return deep_gemm_fp8.gemm(a, a_scale, b, deep_gemm_scale)
        case "cuda":
            return tilelang_v4.fp8_gemm(a, a_scale, b, b_scale)
        case _:
            raise UnsupportedDeviceError("fp8_gemm", a.device)


def fp4_gemm(a: Tensor, a_scale: Tensor, b: Tensor, b_scale: Tensor) -> Tensor:
    """a [..., k] in fp8 times b [n, k / 2] in packed fp4, transposed, each with its block scales, giving [..., n] in
    bf16 (`reference.fp4_gemm`)."""
    match a.device.type:
        case "cpu":
            return reference.fp4_gemm(a, a_scale, b, b_scale)
        case "cuda":
            return tilelang_v4.fp4_gemm(a, a_scale, b, b_scale)
        case _:
            raise UnsupportedDeviceError("fp4_gemm", a.device)


def hadamard(x: Tensor) -> Tensor:
    """The orthonormal Hadamard rotation of the last dim, a power of two (`reference.hadamard`)."""
    match x.device.type:
        case "cpu":
            return reference.hadamard(x)
        case "cuda":
            return tilelang_v4.hadamard(x)
        case _:
            raise UnsupportedDeviceError("hadamard", x.device)


def rotary(x: Tensor, freqs: Tensor, *, inverse: bool = False) -> None:
    """Rotate the pairs of the last dim in place by each position's complex frequencies (`reference.rotary`)."""
    match x.device.type:
        case "cpu" | "cuda":
            reference.rotary(x, freqs, inverse=inverse)
        case _:
            raise UnsupportedDeviceError("rotary", x.device)


def sparse_attention(q: Tensor, kv: Tensor, sink: Tensor, indices: Tensor, softmax_scale: float) -> Tensor:
    """Attention over the kv rows each query's indices name, -1 for none, with a per-head sink
    (`reference.sparse_attention`)."""
    match q.device.type:
        case "cpu":
            return reference.sparse_attention(q, kv, sink, indices, softmax_scale)
        case "cuda":
            return tilelang_v4.sparse_attention(q, kv, sink, indices, softmax_scale)
        case _:
            raise UnsupportedDeviceError("sparse_attention", q.device)


def hc_split_sinkhorn(
    mixes: Tensor, hc_scale: Tensor, hc_base: Tensor, hc_mult: int, iterations: int, eps: float
) -> tuple[Tensor, Tensor, Tensor]:
    """The hyper-connection mixer split into (pre, post, comb), comb by Sinkhorn rounds
    (`reference.hc_split_sinkhorn`)."""
    match mixes.device.type:
        case "cpu":
            return reference.hc_split_sinkhorn(mixes, hc_scale, hc_base, hc_mult, iterations, eps)
        case "cuda":
            return tilelang_v4.hc_split_sinkhorn(mixes, hc_scale, hc_base, hc_mult, iterations, eps)
        case _:
            raise UnsupportedDeviceError("hc_split_sinkhorn", mixes.device)


def ordered_topk(scores: Tensor, k: int) -> Tensor:
    """The indices of the `k` largest scores, by score descending, then index ascending (`reference.ordered_topk`)."""
    match scores.device.type:
        case "cpu" | "cuda":
            return reference.ordered_topk(scores, k)
        case _:
            raise UnsupportedDeviceError("ordered_topk", scores.device)


def router_gate(x: Tensor, weight: Tensor, bias: Tensor, *, topk: int, route_scale: float) -> tuple[Tensor, Tensor]:
    """The routing weights [n, topk] in fp32 and expert indices [n, topk] in int32 of a learned gate on bf16 rows x
    [n, width] under its bf16 weight and fp32 bias, by SGLang's tiny GEMM or cuBLAS and its fused router
    (`expert_gate.route`), where `router_gate_serves` holds."""
    match x.device.type:
        case "cuda":
            return expert_gate.route(x, weight, bias, topk=topk, route_scale=route_scale)
        case _:
            raise UnsupportedDeviceError("router_gate", x.device)


def router_gate_serves(experts: int, width: int, topk: int, device: torch.device) -> bool:
    """Whether `router_gate` computes a learned gate of this shape on `device` (`expert_gate.serves`); never on the
    CPU, where every gate runs the fp32 product and `ordered_topk`."""
    match device.type:
        case "cuda":
            return expert_gate.serves(experts, width, topk, device)
        case _:
            return False


def bind_router_gate(experts: int, width: int, topk: int, device: torch.device) -> tuple[KernelBinding, ...]:
    """Build SGLang's tiny GEMM for a learned gate of this shape on `device` once a process where it serves and name
    what a learned gate runs (`expert_gate.bind`); none on the CPU, where every gate runs the fp32 product."""
    match device.type:
        case "cpu":
            return ()
        case "cuda":
            return expert_gate.bind(experts, width, topk, device)
        case _:
            raise UnsupportedDeviceError("bind_router_gate", device)


def scatter_rows(dst: Tensor, index: Tensor, src: Tensor) -> None:
    """Write src [1, s, w] into the rows `index` [s] int64 of dst [1, n, w] in place, as `dst.index_copy_(1, index,
    src)` does, with src and dst dense in their last dim and the index contiguous. The indices must be distinct and
    below n.

    Unverified: every state write's indices are, by construction. Each call writes at most K + 1 consecutive
    positions (`model.run` runs a chunk only at K + 1, and `prompt_pieces` cuts a prompt into pieces of K + 1 or 1),
    each at its position modulo the ring's slots or a compressor's rows, which hold K + 1 more than the window they
    keep (`state.window_slots`, `state.compressor_rows`); the drafter writes one slot of its window; and an entry is
    `end // ratio` for a window that closes before the context's end, since `FrameCodec.decode` refuses a row past it
    and the warm-up's positions stay below `config.max_positions` (`stage_keys`). On a CUDA device nothing checks
    that: one Triton launch writes the rows (`scatter_rows_kernel`), where `index_copy_` under deterministic
    algorithms takes about 15 launches and asserts each index."""
    match dst.device.type:
        case "cpu":
            dst.index_copy_(1, index, src)
        case "cuda":
            scatter_rows_kernel.launch(dst, index, src)
        case _:
            raise UnsupportedDeviceError("scatter_rows", dst.device)


def linear(x: Tensor, weight: Tensor) -> Tensor:
    """x [..., k] times weight [n, k] transposed, [..., n] in x's dtype. The CPU computes it with torch's product, as
    the reference does there, and a CUDA device with a GEMM whose rows keep their bits at any row count
    (`batch_invariant.linear`), so a verify frame's rows equal its decode rows."""
    match x.device.type:
        case "cpu":
            return F.linear(x, weight)
        case "cuda":
            return batch_invariant.linear(x, weight)
        case _:
            raise UnsupportedDeviceError("linear", x.device)


def causal_conv1d_update(x: Tensor, context: Tensor, weight: Tensor) -> Tensor:
    """One position's short convolution x [1, C, 1] after its context [1, C, w], then SiLU
    (`gated_delta.causal_conv1d_update`, torch's own kernels on either device)."""
    match x.device.type:
        case "cpu" | "cuda":
            return gated_delta.causal_conv1d_update(x, context, weight)
        case _:
            raise UnsupportedDeviceError("causal_conv1d_update", x.device)


def causal_conv1d(x: Tensor, context: Tensor | None, weight: Tensor) -> Tensor:
    """A chunk's causal short convolution x [1, C, n] after its context, or from the sequence's start, then SiLU
    (`gated_delta.causal_conv1d`, torch's own kernels on either device)."""
    match x.device.type:
        case "cpu" | "cuda":
            return gated_delta.causal_conv1d(x, context, weight)
        case _:
            raise UnsupportedDeviceError("causal_conv1d", x.device)


def value_major_state(device: torch.device) -> bool:
    """Whether the device's delta rule kernels keep a head's state value-major, [value dim, key dim], as vLLM's Triton
    kernels do on CUDA, rather than transformers' key-major [key dim, value dim], as the CPU's do."""
    match device.type:
        case "cpu":
            return False
        case "cuda":
            return True
        case _:
            raise UnsupportedDeviceError("value_major_state", device)


def recurrent_gated_delta_rule(
    query: Tensor, key: Tensor, value: Tensor, g: Tensor, beta: Tensor, initial_state: Tensor
) -> tuple[Tensor, Tensor]:
    """The gated delta rule one position after another from a state in fp32. It returns the output and the state
    after the last position (`gated_delta.recurrent_gated_delta_rule`); the CPU's decode rows, one position a call."""
    match query.device.type:
        case "cpu":
            return gated_delta.recurrent_gated_delta_rule(query, key, value, g, beta, initial_state)
        case _:
            raise UnsupportedDeviceError("recurrent_gated_delta_rule", query.device)


def recurrent_gated_delta_rule_in_slots(
    query: Tensor, key: Tensor, value: Tensor, g: Tensor, beta: Tensor, slots: Tensor, indices: Tensor
) -> Tensor:
    """The gated delta rule over a decode row's positions, the state read from slot `indices[-1]` and the state after
    the row's t-th position written into slot `indices[t]`, all in fp32; `slots` in the device's layout
    (`value_major_state`), `indices` [K + 1] integers on the slots' device. The output in the query's dtype
    (`gated_delta.recurrent_gated_delta_rule_in_slots`, `triton_gated_delta.recurrent_in_slots` on CUDA)."""
    match query.device.type:
        case "cpu":
            return gated_delta.recurrent_gated_delta_rule_in_slots(query, key, value, g, beta, slots, indices)
        case "cuda":
            return triton_gated_delta.recurrent_in_slots(query, key, value, g, beta, slots, indices)
        case _:
            raise UnsupportedDeviceError("recurrent_gated_delta_rule_in_slots", query.device)


def chunk_gated_delta_rule(
    query: Tensor, key: Tensor, value: Tensor, g: Tensor, beta: Tensor, initial_state: Tensor | None, chunk: int
) -> tuple[Tensor, Tensor]:
    """The gated delta rule over a prompt chunk in tiles of `chunk` positions, from `initial_state` in fp32 in
    transformers' key-major layout or from zeros. It returns the output and the state after the last position,
    key-major (`gated_delta.chunk_gated_delta_rule`, `triton_gated_delta.chunk` on CUDA)."""
    match query.device.type:
        case "cpu":
            return gated_delta.chunk_gated_delta_rule(query, key, value, g, beta, initial_state, chunk)
        case "cuda":
            return triton_gated_delta.chunk(query, key, value, g, beta, initial_state, chunk)
        case _:
            raise UnsupportedDeviceError("chunk_gated_delta_rule", query.device)


def q_kv_rms_norm(q: Tensor, kv: Tensor, q_weight: Tensor, kv_weight: Tensor, eps: float) -> tuple[Tensor, Tensor]:
    """The query latent q [s, q_width] and the key-value latent kv [s, head_dim] in bf16, each normalised with its
    fp32 weight, as new tensors (`reference.q_kv_rms_norm`; vLLM's fused norm in one launch on CUDA,
    `norm_rope_insert.norms`)."""
    match q.device.type:
        case "cpu":
            return reference.q_kv_rms_norm(q, kv, q_weight, kv_weight, eps)
        case "cuda":
            return norm_rope_insert.norms(q, kv, q_weight, kv_weight, eps)
        case _:
            raise UnsupportedDeviceError("q_kv_rms_norm", q.device)


def qnorm_rope_kv_insert(
    q: Tensor, kv: Tensor, ring: Tensor, slots: Tensor, positions: Tensor, cos_sin: Tensor, eps: float
) -> None:
    """Each head of q [s, heads, head_dim] scaled to unit RMS and rotated in place, and kv [s, head_dim] rotated into
    the rows `slots` of the ring [1, n, head_dim], by each position's row of the table `cos_sin` [max_positions,
    rope_dim] fp32, its cosines then its sines (`reference.qnorm_rope_kv_insert`; vLLM's op in one launch on CUDA,
    `norm_rope_insert.rope_insert`)."""
    match q.device.type:
        case "cpu":
            reference.qnorm_rope_kv_insert(q, kv, ring, slots, positions, cos_sin, eps)
        case "cuda":
            norm_rope_insert.rope_insert(q, kv, ring, slots, positions, cos_sin, eps)
        case _:
            raise UnsupportedDeviceError("qnorm_rope_kv_insert", q.device)


def norm_rope_insert_serves(q_width: int, heads: int, head_dim: int, rope_dim: int, device: torch.device) -> bool:
    """Whether a V4 attention of this shape runs vLLM's norms, rotations and ring write on `device`
    (`norm_rope_insert.serves`); never on the CPU, where the attention keeps the engine's path."""
    match device.type:
        case "cuda":
            return norm_rope_insert.serves(q_width, heads, head_dim, rope_dim, device)
        case _:
            return False


def bind_norm_rope_insert(
    q_width: int, heads: int, head_dim: int, rope_dim: int, device: torch.device, *, bf16_ring: bool, fp8_ring: bool
) -> tuple[KernelBinding, ...]:
    """Build vLLM's op for a V4 attention of this shape on `device` once a process where it serves and name what the
    attention runs, the bf16 insert where a layer of the model keeps a bf16 ring (`bf16_ring`) and the quantising
    insert where a layer of the model holds an fp8 attention state (`fp8_ring`) (`norm_rope_insert.bind`); none on the
    CPU, where the attention keeps the engine's path."""
    match device.type:
        case "cpu":
            return ()
        case "cuda":
            return norm_rope_insert.bind(
                q_width, heads, head_dim, rope_dim, device, bf16_ring=bf16_ring, fp8_ring=fp8_ring
            )
        case _:
            raise UnsupportedDeviceError("bind_norm_rope_insert", device)


def hc_pre_rows(streams: Tensor, mix: HyperMix) -> tuple[Tensor, Tensor, Tensor]:
    """A sub-layer's normalised input [1, s, dim] from a frame's streams [1, s, hc, dim], with the post weights
    [1, s, hc] and the combination [1, s, hc, hc] that mix its output back (`reference.hc_pre_rows`; vLLM's GEMM and
    big fuse on CUDA, `hyper_connections.pre`)."""
    match streams.device.type:
        case "cpu":
            return reference.hc_pre_rows(streams, mix)
        case "cuda":
            return hyper_connections.pre(streams, mix)
        case _:
            raise UnsupportedDeviceError("hc_pre_rows", streams.device)


def hc_post_pre_rows(
    x: Tensor, residual: Tensor, post: Tensor, comb: Tensor, out: Tensor, mix: HyperMix
) -> tuple[Tensor, Tensor, Tensor]:
    """A sub-layer's output x [1, s, dim] mixed back into the residual streams, written into `out` [1, s, hc, dim],
    then the next sub-layer's `hc_pre_rows` over them (`reference.hc_post_pre_rows`; on CUDA SGLang's fused post and
    product up to 32 rows and vLLM's post and GEMM above, then vLLM's big fuse, `hyper_connections.post_pre`)."""
    match x.device.type:
        case "cpu":
            return reference.hc_post_pre_rows(x, residual, post, comb, out, mix)
        case "cuda":
            return hyper_connections.post_pre(x, residual, post, comb, out, mix)
        case _:
            raise UnsupportedDeviceError("hc_post_pre_rows", x.device)


def hc_post_rows(x: Tensor, residual: Tensor, post: Tensor, comb: Tensor, out: Tensor) -> None:
    """A sub-layer's output x [1, s, dim] mixed back into the residual streams, written into `out` [1, s, hc, dim]
    (`reference.hc_post_rows`; vLLM's post on CUDA, `hyper_connections.post_rows`)."""
    match x.device.type:
        case "cpu":
            reference.hc_post_rows(x, residual, post, comb, out)
        case "cuda":
            hyper_connections.post_rows(x, residual, post, comb, out)
        case _:
            raise UnsupportedDeviceError("hc_post_rows", x.device)


def bind_hyper_connections(
    hc: int, dim: int, *, iterations: int, norm_eps: float, hc_eps: float, device: torch.device
) -> tuple[KernelBinding, ...]:
    """Compile the hyper-connection kernels for a frame of `hc` streams `dim` wide on `device` at every configuration
    its frames take and name each (`hyper_connections.bind`); none on the CPU, where the mixes run the reference."""
    match device.type:
        case "cpu":
            return ()
        case "cuda":
            return hyper_connections.bind(
                hc, dim, iterations=iterations, norm_eps=norm_eps, hc_eps=hc_eps, device=device
            )
        case _:
            raise UnsupportedDeviceError("bind_hyper_connections", device)


def bind_row_invariant_gemm(device: torch.device) -> tuple[KernelBinding, ...]:
    """Load the GEMM behind `linear` on `device` and name it (`batch_invariant.bindings`); none on the CPU, where
    `linear` is torch's own product."""
    match device.type:
        case "cpu":
            return ()
        case "cuda":
            return batch_invariant.bindings()
        case _:
            raise UnsupportedDeviceError("bind_row_invariant_gemm", device)


def bind_gated_delta_rule(device: torch.device) -> tuple[KernelBinding, ...]:
    """Load the kernels behind the two delta rule operators on `device`, every autotuned one pinned, and name each with
    its configuration (`triton_gated_delta.bindings`); none on the CPU, where both are transformers' torch bodies."""
    match device.type:
        case "cpu":
            return ()
        case "cuda":
            return triton_gated_delta.bindings(device)
        case _:
            raise UnsupportedDeviceError("bind_gated_delta_rule", device)
