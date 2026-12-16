"""The head shapes MiMo-V2's attention kernel serves (`kernels.mimo_attention.unserved`), which its binding refuses
otherwise, on the CPU (MHEADS-1).

The kernel packs each key-value head's query heads into tiles of a power of two rows and merges a split launch's
values 32 dims at a time (`triton_mimo_attention.MERGE_DIMS`), so another group of query heads, or fewer value dims,
would run without an error and give wrong rows.
"""

import pytest

from pluralis.engine.kernels.mimo_attention import Heads, unserved
from pluralis.engine.plugins.mimo_v2.attention import heads_of
from pluralis.engine.plugins.mimo_v2.config import MIMO_V26_PRO_RL, TINY

# why: the merge's step on the value dims, triton_mimo_attention.MERGE_DIMS, which the binding reads from the kernel
MERGE_DIMS = 32


@pytest.mark.unit
@pytest.mark.assertion("MHEADS-1")
@pytest.mark.parametrize("config", [MIMO_V26_PRO_RL, TINY], ids=["mimo-v2.6-pro-rl", "the-tiny-mimo"])
def test_mimo_v2s_heads_are_served(config):
    """MiMo-V2.6-Pro-RL's heads (16 query heads a key-value head, 128 value dims) and the tiny MiMo's (2, 128) are
    served."""
    assert unserved(heads_of(config), merge_dims=MERGE_DIMS) is None


@pytest.mark.unit
@pytest.mark.assertion("MHEADS-1")
@pytest.mark.parametrize(
    ("heads", "named"),
    [
        pytest.param(
            Heads(heads=96, kv_heads=8, head_dim=192, v_head_dim=128), "96 query heads over 8", id="group-12"
        ),
        pytest.param(Heads(heads=4, kv_heads=8, head_dim=192, v_head_dim=128), "4 query heads over 8", id="group-0"),
        pytest.param(Heads(heads=129, kv_heads=8, head_dim=192, v_head_dim=128), "129 query heads", id="uneven"),
        pytest.param(Heads(heads=128, kv_heads=8, head_dim=192, v_head_dim=16), "values of 16 dims", id="values-16"),
        pytest.param(Heads(heads=128, kv_heads=8, head_dim=192, v_head_dim=96), "values of 96 dims", id="values-96"),
    ],
)
def test_heads_the_kernel_cant_take_are_refused_by_their_shape(heads, named):
    """A key-value head of 12 query heads or none, query heads that don't divide among the key-value heads, and values
    of 16 or 96 dims are each refused in one line that names the shape."""
    assert named in (unserved(heads, merge_dims=MERGE_DIMS) or "")
