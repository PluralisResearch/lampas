"""The bytes a Qwen3.5 stage keeps on its device, the plugin's memory declaration (`registry.stage_memory`).

A stage's weights are each tensor of the plugin's weight specs that the stage takes (`checkpoint_weights.
stage_tensors`), in the dtype it serves in, the tail with the MTP layer and the embedding it embeds through. One
session's state is each tensor of the plugin's state descriptors for the stage's layers (`state.layer_descriptors`): a
Gated DeltaNet layer's null slot and K + 1 recurrent slots and its convolution window, an attention layer's key and
value caches at the configuration's context, and on the tail the MTP layer's key and value caches
(`state.attention_descriptors`). The recurrent slots' layout, value-major or key-major, changes no byte. For
Qwen3.8-27B's default cut these equal the bytes worked out by hand from its checkpoint's headers (RENTAL-11).
"""

import math

from pluralis.engine.plugins.memory import StageMemory
from pluralis.engine.plugins.qwen3_5.checkpoint_weights import stage_tensors
from pluralis.engine.plugins.qwen3_5.config import Qwen35Config
from pluralis.engine.plugins.qwen3_5.state import attention_descriptors, layer_descriptors
from pluralis.engine.plugins.qwen3_5.weights import MTP, weight_specs
from pluralis.engine.ports import StateDescriptor


def stage_memory(config: Qwen35Config, layers: range, draft_length: int, prompt_chunk: int) -> StageMemory:
    """The bytes the stage of `config` holding `layers` keeps on its device, the tail with the MTP layer: its tensors
    in the dtypes they serve in and one session's state at K = `draft_length`, the MTP layer's caches on the tail. A
    Qwen3.5 stage's state doesn't grow with its prefill chunk, `prompt_chunk` positions, which its chunk form runs in
    tiles over the same state."""
    tail = layers.stop == config.num_hidden_layers
    specs = weight_specs(config)
    weight_bytes = sum(
        math.prod(specs[name].shape) * specs[name].dtype.itemsize
        for name in stage_tensors(config, layers, drafter=tail)
    )
    descriptors: list[StateDescriptor] = [
        descriptor
        for layer in layers
        for descriptor in layer_descriptors(config, layer, draft_length, value_major=False)
    ]
    if tail:
        descriptors += attention_descriptors(config, MTP)
    session_bytes = sum(math.prod(descriptor.shape) * descriptor.dtype.itemsize for descriptor in descriptors)
    return StageMemory(weight_bytes=weight_bytes, session_bytes=session_bytes)
