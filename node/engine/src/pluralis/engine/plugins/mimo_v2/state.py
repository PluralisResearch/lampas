"""One session's state on a MiMo-V2 stage: each attention layer's key and value cache, and on the last stage DFlash's
context keys and values.

A global layer keeps a key and a value row for every position of the configuration's context. A window layer reads the
last `sliding_window` positions, so it keeps a ring of the window plus the widest frame a stage runs,
F = max(K + 1, P), a verify frame of K + 1 positions or a prompt chunk of P: a position's slot is its index modulo the
ring, a rewind of up to K + 1 positions never overwrites a slot the window still reads, and a chunk, which writes all
its keys before its first row reads, never overwrites a slot its first row reads. DFlash attends to the last
`sliding_window - 1` committed positions' context rows and to its block, so each of its layers keeps a ring of its
window. Keys and values are bf16, as the reference's cache.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Final

import torch
from torch import Tensor

from pluralis.engine.plugins.mimo_v2.config import GLOBAL, MiMoConfig
from pluralis.engine.plugins.mimo_v2.weights import DRAFTER, LAYERS
from pluralis.engine.ports import StateDescriptor

CACHE: Final = torch.bfloat16
# units: positions. why: the widest prompt chunk a MiMo stage runs, the corpus profile's 32 (`prefill_chunk_positions`
# in tools/testing's corpus_values.py), which sizes the window rings before any profile is read; the plugin's
# partition check refuses a profile whose chunk is wider
PROMPT_CHUNK: Final = 32


def widest_frame(draft_length: int) -> int:
    """The most positions one frame of a session at K = `draft_length` carries: a verify frame of K + 1 positions or a
    prompt chunk of `PROMPT_CHUNK`, whichever is wider."""
    return max(draft_length + 1, PROMPT_CHUNK)


def stage_widest_frame(config: MiMoConfig) -> int:
    """The widest frame a stage of `config` runs, a session's drafting DFlash's whole block after its anchor, at which
    its kernels bind and its routed experts' workspace is sized."""
    return widest_frame(config.drafter.block_size - 1)


def window_slots(config: MiMoConfig, draft_length: int) -> int:
    """A window layer's ring: the window plus the widest frame."""
    return config.sliding_window + widest_frame(draft_length)


def layer_descriptors(config: MiMoConfig, layer: int, draft_length: int) -> list[StateDescriptor]:
    """Target layer `layer`'s key and value cache: one row per position of the context on a global layer, a ring of
    `window_slots` rows on a window layer."""
    rows = config.max_positions if config.layer_types[layer] == GLOBAL else window_slots(config, draft_length)
    heads, prefix = config.num_key_value_heads, f"{LAYERS}{layer}.self_attn."
    return [
        StateDescriptor(name=f"{prefix}k", shape=(rows, heads, config.head_dim), dtype=CACHE, fill=0.0),
        StateDescriptor(name=f"{prefix}v", shape=(rows, heads, config.v_head_dim), dtype=CACHE, fill=0.0),
    ]


@dataclass(frozen=True, slots=True, kw_only=True)
class LayerCache:
    """One attention layer's keys [rows, key-value heads, head_dim] and values [rows, key-value heads, v_head_dim]
    in bf16. A global layer keeps a position's row at its index; a window layer at its index modulo `ring`."""

    keys: Tensor
    values: Tensor
    ring: int | None


def allocate_layer(
    config: MiMoConfig, layer: int, draft_length: int, alloc: Callable[[StateDescriptor], Tensor]
) -> LayerCache:
    """Target layer `layer`'s cache, each tensor from `alloc` (the backend's) at its descriptor's fill."""
    keys, values = (alloc(descriptor) for descriptor in layer_descriptors(config, layer, draft_length))
    ring = None if config.layer_types[layer] == GLOBAL else window_slots(config, draft_length)
    return LayerCache(keys=keys, values=values, ring=ring)


def drafter_descriptors(config: MiMoConfig) -> list[StateDescriptor]:
    """DFlash's context keys and values, a ring of its window per layer."""
    drafter = config.drafter
    shape = (drafter.sliding_window, drafter.num_key_value_heads, drafter.head_dim)
    return [
        StateDescriptor(name=f"{DRAFTER}layers.{layer}.self_attn.{part}", shape=shape, dtype=CACHE, fill=0.0)
        for layer in range(drafter.num_hidden_layers)
        for part in ("k", "v")
    ]
