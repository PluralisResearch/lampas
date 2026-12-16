"""Each test ring's cut a plugin records against its model's layers (RINGCUT-1)."""

import pytest

from pluralis.engine.plugins.registry import RING_CUTS, model_plugin

CUTS = [
    pytest.param(model_id, count, id=f"{model_id.split('/')[-1]}-{count}-stages")
    for model_id, cuts in RING_CUTS.items()
    for count in cuts
]


@pytest.mark.unit
@pytest.mark.assertion("RINGCUT-1")
@pytest.mark.parametrize(("model_id", "count"), CUTS)
def test_a_test_rings_cut_covers_its_models_layers_once_in_order_and_ends_in_a_tail(model_id, count):
    """A test ring's cut holds `count` stages, the first from layer 0, each from where the one before it ended, and
    the last to the model's last layer by its plugin's architecture, so the tail holds the output head and the
    drafter. A cut written by hand that skips or repeats a layer, or stops short of the last (V4 Pro's 61 layers in
    [5, 6 x 9, 2]), would serve a model with missing layers or no tail."""
    cut = RING_CUTS[model_id][count]
    layers = model_plugin(model_id).spec(model_id).layer_count
    starts, stops = [stage.start for stage in cut], [stage.stop for stage in cut]
    assert (len(cut), starts, stops[-1]) == (count, [0, *stops[:-1]], layers)
