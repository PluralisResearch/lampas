"""A session's state on one stage of Qwen3.5: recurrent-state slots and a convolution window for each Gated DeltaNet
layer, and a key-value cache for each attention layer and for the MTP layer.

Precedent: vLLM's Gated DeltaNet state under speculative decoding at a94c4481 (Apache-2.0) keeps K + 1 slots of the
recurrent state per layer for a round in flight, with the verify writing the state after each position into its own
slot, and the next round starting from the slot of the last accepted position (`spec_state_indices_tensor` and
`num_accepted_tokens` in `v1/attention/backends/gdn_attn.py`). It also keeps a convolution window of w - 1 + K columns
for a kernel of width w (`gated_delta_net_state_shape`, `model_executor/layers/mamba/mamba_utils.py`). Changed from
vLLM: both are rings indexed by position, as the DeepSeek V4 plugin's window is. The slot of the state after position p
is 1 + p mod (K + 1), and the column of position p's convolution input is p mod (w - 1 + K). So the next round finds
its slot and its columns from its own start, the frame's `start_pos`, with no index besides it, and a rejected
position's slot and column are written again before anything reads them. Slot 0 is never used, because vLLM's recurrent
kernel, which the CUDA path runs, skips slot index 0 as its null block, so a layer keeps K + 2 slots. Each slot holds a
head's state in the layout of the device's kernels (`kernels.value_major_state`), transformers' key-major
[key dim, value dim] on the CPU and the kernel's value-major [value dim, key dim] on CUDA, and `state_after` gives it
key-major on either. A decode row of n <= K + 1 positions from s leaves the states after s to s + n - 1 and the inputs
of the K + w - 1 positions before s + n; a prompt chunk ending at e leaves the state after e - 1 and the inputs of the
positions before e, its last ones; so the next row may start from s + 1 to s + n after a decode row and only at e after
a prompt chunk, the rule the state pool holds for a stage with a recurrent state (`state.pool`). The recurrent state
stays fp32, as the checkpoint's `mamba_ssm_dtype` asks. A decode row keeps it in fp32 from one position to the next, so
a one-position frame, which reads it back from its slot, and a frame of K + 1 positions agree only if the slot rounds
nothing. The key-value cache holds every position of the context, indexed by position as transformers' cache holds
them, so a rewind needs nothing there. Changed from transformers' own cache, which stores the recurrent state in its
convolution state's dtype, bf16 here. The oracle's cache keeps it in fp32 as well
(`pluralis.testing.reference.qwen3_5`). Left out: the slots of several rounds in flight (D x (K + 1)), one null slot
shared by every layer or session, paged state and the prefix cache.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Final

import torch
from torch import Tensor

from pluralis.engine.plugins.qwen3_5.config import LINEAR, Qwen35Config
from pluralis.engine.ports import StateDescriptor

RECURRENT: Final = torch.float32
ACTIVATION: Final = torch.bfloat16
# why: the leading slot index vLLM's recurrent kernel skips as its null block; the ring of K + 1 slots follows it
NULL_SLOTS: Final = 1
SLOT_INDEX: Final = torch.int32


class StateMismatchError(TypeError):
    """A layer was handed another layer kind's state, which breaks an invariant of the stage model and never comes
    from an input."""

    def __init__(self, expected: str, state: object) -> None:
        super().__init__(f"the layer needs a {expected}, not a {type(state).__name__}")


def row_slots(start: int, draft_length: int, device: torch.device) -> Tensor:
    """The slots of a decode row from `start`, [K + 1] in int32 on `device`, one for each of the K + 1 positions from
    `start`, the last of which is also the slot of `start - 1`, the state the row starts from, in the order the
    recurrent kernel reads and writes them."""
    positions = torch.arange(start, start + draft_length + 1, dtype=SLOT_INDEX, device=device)
    return positions % (draft_length + 1) + NULL_SLOTS


@dataclass(frozen=True, slots=True, kw_only=True)
class LinearState:
    """One Gated DeltaNet layer's state: `recurrent` [K + 2, 1, value heads, d, d'] in fp32, slot 1 + p mod
    (K + 1) holding the state after position p, value-major ([value dim, key dim]) when `value_major` and key-major
    otherwise, and `window` [1, packed channels, w - 1 + K] in bf16, column p mod (w - 1 + K) holding position p's
    convolution input, the packed query, key and value before the convolution."""

    recurrent: Tensor
    window: Tensor
    value_major: bool

    def state_after(self, position: int) -> Tensor:
        """The state after `position`, [1, value heads, key dim, value dim] in fp32. It is a view of its slot,
        transposed when the slot is value-major, which the delta rule reads without writing."""
        ring = self.recurrent.shape[0] - NULL_SLOTS
        stored = self.recurrent[NULL_SLOTS + position % ring]
        return stored.transpose(-1, -2) if self.value_major else stored

    def keep_state(self, position: int, state: Tensor) -> None:
        """Copy the state after `position`, [1, value heads, key dim, value dim], into its slot."""
        self.state_after(position).copy_(state)

    def context(self, position: int, kernel: int) -> Tensor:
        """The convolution's context before `position`, [1, packed channels, kernel] in bf16, in the layout of the
        reference's state, the columns of the kernel positions before `position`, oldest first, gathered in one copy.
        The first stands where the reference keeps the input of position `position - kernel`, which only the output
        the convolution drops reads, so it may hold a later position's input. At the sequence's start the columns of
        positions before 0 hold zeros, as the reference's padding does."""
        columns = self.window.shape[-1]
        return self.window[:, :, [(position - offset) % columns for offset in range(kernel, 0, -1)]]

    def keep_inputs(self, start: int, inputs: Tensor) -> None:
        """Copy the convolution inputs [1, packed channels, n] of positions `start` onwards into their columns; of a
        chunk longer than the window, only its last positions, which the later ones would overwrite anyway."""
        columns = self.window.shape[-1]
        count = inputs.shape[-1]
        for offset in range(max(0, count - columns), count):
            self.window[:, :, (start + offset) % columns] = inputs[:, :, offset]


@dataclass(frozen=True, slots=True, kw_only=True)
class AttentionState:
    """One attention layer's key-value cache. Its `key` and `value` are [1, key-value heads, context, head dim]
    in bf16, and row p holds position p after the query and key norms and the rotary embedding."""

    key: Tensor
    value: Tensor


type LayerState = LinearState | AttentionState


@dataclass(frozen=True, slots=True, kw_only=True)
class StageState:
    """A session's state on a stage: one `LinearState` or `AttentionState` per layer of the stage, in layer order."""

    layers: tuple[LayerState, ...]
    draft_length: int


def linear_state(state: object) -> LinearState:
    """`state` as a Gated DeltaNet layer's; another kind is an invariant violation."""
    if not isinstance(state, LinearState):
        raise StateMismatchError(LinearState.__name__, state)
    return state


def attention_state(state: object) -> AttentionState:
    """`state` as an attention layer's; another kind is an invariant violation."""
    if not isinstance(state, AttentionState):
        raise StateMismatchError(AttentionState.__name__, state)
    return state


def attention_descriptors(config: Qwen35Config, prefix: str) -> tuple[StateDescriptor, StateDescriptor]:
    """The key and value caches of an attention layer whose state is named `prefix`, every position of the context."""
    shape = (1, config.num_key_value_heads, config.max_positions, config.head_dim)
    return (
        StateDescriptor(name=f"{prefix}key", shape=shape, dtype=ACTIVATION, fill=0.0),
        StateDescriptor(name=f"{prefix}value", shape=shape, dtype=ACTIVATION, fill=0.0),
    )


def layer_descriptors(
    config: Qwen35Config, layer: int, draft_length: int, *, value_major: bool
) -> tuple[StateDescriptor, ...]:
    """Every tensor of one layer's state, by name: the null slot and the K + 1 recurrent slots, value-major or
    key-major, and the w - 1 + K columns of the convolution window of a Gated DeltaNet layer, or the key-value cache of
    an attention layer."""
    prefix = f"layers.{layer}."
    if config.layer_types[layer] != LINEAR:
        return attention_descriptors(config, f"{prefix}self_attn.")
    head = (config.linear_key_head_dim, config.linear_value_head_dim)
    slots = (NULL_SLOTS + draft_length + 1, 1, config.linear_num_value_heads, *(head[::-1] if value_major else head))
    packed = 2 * config.linear_num_key_heads * config.linear_key_head_dim
    packed += config.linear_num_value_heads * config.linear_value_head_dim
    window = (1, packed, config.linear_conv_kernel_dim - 1 + draft_length)
    return (
        StateDescriptor(name=f"{prefix}linear_attn.recurrent", shape=slots, dtype=RECURRENT, fill=0.0),
        StateDescriptor(name=f"{prefix}linear_attn.window", shape=window, dtype=ACTIVATION, fill=0.0),
    )


def allocate_layer(
    config: Qwen35Config,
    layer: int,
    draft_length: int,
    alloc: Callable[[StateDescriptor], Tensor],
    *,
    value_major: bool,
) -> LayerState:
    """One layer's state, each tensor from `alloc`, the backend's allocator, the recurrent slots in the layout the
    device's kernels read (`value_major`)."""
    descriptors = layer_descriptors(config, layer, draft_length, value_major=value_major)
    tensors = [alloc(descriptor) for descriptor in descriptors]
    if config.layer_types[layer] == LINEAR:
        recurrent, window = tensors
        return LinearState(recurrent=recurrent, window=window, value_major=value_major)
    key, value = tensors
    return AttentionState(key=key, value=value)
