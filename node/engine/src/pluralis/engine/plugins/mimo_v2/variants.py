"""The graph steps of a MiMo-V2 stage, one for each frame width a session runs, from 1 to its widest frame.

A frame's rows run through every layer at once, and no kernel of a MiMo layer reads its position on the host: the
attention reads each row's position and its key range on the device and cuts the range into as many runs as the frame's
width sets (`kernels.mimo_attention`), and every other kernel's grid follows the frame's width alone. So one step of a
width, captured once as a CUDA graph, serves every position of the context, and a slot's steps are keyed by the slot
and the width, with no key length in the key, since the attention reads its keys' range on the device. A session at K
drafts sends frames of K + 1 and prompt chunks of up to `state.PROMPT_CHUNK`, so its slot holds `widest_frame(K)`
steps, 32 at MiMo's K of at most 7, and the stage's `config.MAX_SESSIONS` slots hold 64 graphs, the backend's bound
(`MiMoV2Plugin.graph_count`).
Left out: padding a frame to the next captured width, as vLLM and SGLang pad a batch, which would save graphs and run
every padded row through the routed experts.
"""

from typing import Final

from pluralis.engine.plugins.mimo_v2.state import widest_frame
from pluralis.engine.ports import GraphVariant

# why: the family of a stage's step, a frame of one width through every layer of the stage
FRAME: Final = "frame"


def widths(draft_length: int) -> range:
    """The frame widths a session at K = `draft_length` runs, 1 to its widest frame."""
    return range(1, widest_frame(draft_length) + 1)


def frame_variant(slot: int, width: int) -> GraphVariant:
    """The variant of slot `slot`'s step for a frame of `width` positions."""
    return GraphVariant(family=FRAME, key=(slot, width))
