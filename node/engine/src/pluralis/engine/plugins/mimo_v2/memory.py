"""The bytes a MiMo-V2 stage keeps on its device, the plugin's memory declaration (`registry.stage_memory`).

A stage's weights are each tensor of its weight specs in the form it serves it (`weights.stage_specs`): the padded
fused QKV, the experts in the fused kernel's layout and their scales a byte each, and on each tapping stage its blocks
of DFlash's `fc`, not the whole. One session's state is each layer's key and value cache (`state.layer_descriptors`)
and on the last stage DFlash's context rings (`state.drafter_descriptors`). For the eight-stage cut these equal the
bytes worked out by hand from the checkpoint's headers (RENTAL-11). Left out, for the measured headroom (MMEM-1): a
slot's frame buffers at its widest frame of 32 positions (`slots.Slot`), the rows and the running sum of DFlash's taps
in and out, at most 1.6 MB on a stage before the tail and 20.7 MB on the tail, whose logits are fp32 rows of the
vocabulary, the graphs' private pool, and on the fused routed experts the workspace a stage's layers share at that
frame, 5,115,907 bytes, with each layer's fixup counters, 26,112 bytes a layer (`fused_experts.workspace`,
`megamoe_layout`).
"""

import math

from pluralis.engine.plugins.memory import StageMemory
from pluralis.engine.plugins.mimo_v2.config import MiMoConfig
from pluralis.engine.plugins.mimo_v2.state import drafter_descriptors, layer_descriptors
from pluralis.engine.plugins.mimo_v2.weights import stage_specs


def stage_memory(config: MiMoConfig, layers: range, draft_length: int) -> StageMemory:
    """The bytes the stage of `config` holding `layers` keeps on its device: its tensors as it serves them and one
    session's state at K = `draft_length`, DFlash's rings on the last stage."""
    weight_bytes = sum(spec.served_bytes for spec in stage_specs(config, layers).values())
    descriptors = [d for layer in layers for d in layer_descriptors(config, layer, draft_length)]
    if layers.stop == config.num_hidden_layers:
        descriptors += drafter_descriptors(config)
    session_bytes = sum(math.prod(d.shape) * d.dtype.itemsize for d in descriptors)
    return StageMemory(weight_bytes=weight_bytes, session_bytes=session_bytes)
