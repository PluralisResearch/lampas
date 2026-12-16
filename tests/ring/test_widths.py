"""The kernel width gate's counting run on the CPU: a tiny model's stage built as a node builds it, its experts counted
through its plugin's router (WIDTH-2)."""

import json
import subprocess
import sys

import msgspec
import pytest

from pluralis.testing.profiling.width_records import Experts

# why: positions 8 and 9 hold the same token, so a hash-routed layer sends both rows of the W = 2 frame from position 8
# to the same experts
TOKENS = [7] * 10 + list(range(10, 30))


@pytest.mark.assertion("WIDTH-2")
@pytest.mark.parametrize(
    ("model", "routed_layers", "picks", "new_at_two_rows"),
    [("deepseek-v4-tiny", 3, 6, 0), ("mimo-v2-tiny", 2, 2, 4)],
    ids=["v4-three-hash-layers", "mimo-one-dense-layer-and-two-routed"],
)
def test_the_counting_run_counts_each_routed_layers_distinct_experts(
    tmp_path, model, routed_layers, picks, new_at_two_rows
):
    """The head of each tiny model's three-stage cut, [0, 3): V4's layers 0, 1 and 2 route by token id; MiMo's layer 0
    is dense and layers 1 and 2 route. At one row the router is called once a routed layer and routes `picks` slots
    each, and a layer's one row never names an expert twice (a hash row is a prefix of a drawn permutation, a learned
    row a top-k), so the row counts `picks` distinct experts a layer. At two rows of the same token it routes twice the
    slots and every layer keeps its first row's experts; V4's hash layers send the second row to the first row's
    experts and add none, where MiMo's two layers may add 4. A router the wrapper missed counts no call, a count that
    pools the layers counts once an expert two layers pick (V4's three layers pick 18 slots of 16 experts, so two
    layers always share one), a count of slots rather than distinct experts gives V4 36 at two rows, and a count per
    call rather than per layer (V4 runs a CPU frame a position at a time) counts each hash layer's experts twice."""
    tokens = tmp_path / "tokens.json"
    tokens.write_text(json.dumps(TOKENS))
    record = tmp_path / "experts.json"
    stage = ["--model", model, "--stages", "3", "--stage", "0", "--draft-length", "3", "--tokens", str(tokens)]
    command = [sys.executable, "-m", "pluralis.testing.profiling.widths", "count", *stage, "--record", str(record)]
    subprocess.run([*command, "--contexts", "8", "--widths", "1", "2", "--device", "cpu"], check=True, timeout=300)
    one, two = msgspec.json.decode(record.read_bytes(), type=Experts).cells
    found = (
        one.calls,
        one.slots,
        one.distinct,
        two.slots,
        one.distinct <= two.distinct <= one.distinct + new_at_two_rows,
    )
    assert found == (routed_layers, routed_layers * picks, routed_layers * picks, 2 * routed_layers * picks, True)
