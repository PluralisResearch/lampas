"""Ring placement's first-token model against the analytical KPI model it ports, on three recorded rings, on V4 Flash's
and V4 Pro's benchmark rings and on MiMo's with its first wide hop slowed, and the floor and the bounds of the
placement search's prototype. Each recorded ring's latencies are half its hops' median connect round trips and its
streams each wide hop's one-stream rate under its site's uplink, as the prototype's cases read them from the runs'
records, and each benchmark ring's are its `first_token.json` hops', both rounded to 1 us and 0.1 Mbit/s. Each expected
p95 is the KPI model's on the rounded inputs, which the rounding moved under 10 us."""

import dataclasses

import pytest

from pluralis.cli.models import NAMES
from pluralis.cli.placement import first_token

FLASH, MIMO, PRO = (NAMES[name] for name in ("deepseek-v4-flash", "mimo-v2.6-pro-rl", "deepseek-v4-pro"))


@pytest.mark.unit
@pytest.mark.assertion("PLACE-45")
@pytest.mark.parametrize(
    ("model_id", "lat_ms", "stream_mbit_s", "p95_s", "held"),
    [
        pytest.param(
            MIMO,
            (7.269, 9.576, 0.955, 6.808, 9.067, 5.864, 7.277, 6.495),
            (26.3, 1102.4, 1571.1, 501.6, 701.9, 465.8, 1356.4),
            7.9511,
            False,
            id="mimo-ring-whose-26-mbit-first-hop-misses-the-budget",
        ),
        pytest.param(
            MIMO,
            (7.328, 5.929, 8.903, 6.709, 1.016, 9.6, 7.652, 6.495),
            (283.3, 2196.6, 489.9, 668.0, 940.9, 551.9, 336.9),
            1.3393,
            True,
            id="mimo-ring-within-the-budget",
        ),
        pytest.param(
            PRO,
            (9.309, 9.887, 8.49, 6.515, 7.441, 11.971, 8.953, 0.919, 1.29, 8.436, 11.722),
            (631.4, 278.7, 559.4, 694.4, 386.8, 940.9, 1556.5, 872.9, 943.8, 936.2),
            2.1733,
            False,
            id="pro-ring-seated-by-hand-over-pros-budget-though-within-mimos",
        ),
        pytest.param(
            PRO,
            (5.988, 5.274, 6.662, 4.414, 4.467, 9.124, 9.158, 0.595, 0.611, 10.949, 7.69),
            (567.7, 1152.2, 1709.3, 1018.4, 620.5, 1373.9, 443.3, 1373.9, 2680.5, 1373.9),
            1.4932,
            True,
            id="pro-benchmark-ring-within-its-budget",
        ),
        pytest.param(
            FLASH,
            (5.858, 4.825, 0.969),
            (1088.0, 5376.4),
            0.6799,
            True,
            id="flash-benchmark-ring-within-its-budget",
        ),
        pytest.param(
            MIMO,
            (8.4, 5.62, 6.895, 0.905, 1.285, 1.295, 8.435, 11.615),
            (90.0, 711.7, 386.7, 790.2, 712.0, 951.3, 935.6),
            2.5211,
            False,
            id="mimo-benchmark-ring-with-a-90-mbit-first-hop-would-measure-over-the-gate",
        ),
    ],
)
def test_a_rings_p95_first_token_is_the_kpi_models(model_id, lat_ms, stream_mbit_s, p95_s, held):
    """A ring's p95 TTFT at 1,024 tokens is kpi.py's to within 1 ms, and its model's budget holds it only when that
    p95 is within its model's benchmark ring's times 1.199, the 3.0 s gate over MiMo's measured 2.503 s. A port that
    issues a chunk before the window frees, queues a stage or a hop wrongly, drops a hop's own time or TLS or reads
    another prompt's rank, or data that drift from the stage-compute records, moves the p95 further; a budget without
    that headroom holds MiMo's benchmark ring with a 90 Mbit/s first hop, which would measure about 3.08 s; and MiMo's
    budget for every model holds the Pro ring seated by hand, 2.17 s against Pro's 1.79 s."""
    found = first_token.bounds(model_id)
    assert found is not None
    span_ms = [found.span_ms(rate) for rate in stream_mbit_s]
    p95 = first_token.ttft_s(model_id, lat_ms, span_ms)
    assert p95 == pytest.approx(p95_s, abs=1e-3)
    assert p95 is not None
    budget = first_token.budget_s(model_id)
    assert budget is not None
    assert (p95 <= budget) == held


@pytest.mark.unit
@pytest.mark.assertion("PLACE-45")
@pytest.mark.parametrize(
    ("model_id", "budget_s", "floor_mbit_s", "expected"),
    [
        pytest.param(FLASH, 0.814859, 358, (443.195309, 614.428409, 52.369709, 8, 32, 1_049_396), id="flash"),
        pytest.param(MIMO, 2.452514, 89, (687.454769, 816.705469, 150.858669, 4, 32, 787_734), id="mimo"),
        pytest.param(
            PRO,
            1.789594,
            299,
            (586.843720, 672.868020, 178.451320, 3, 32, 1_836_436),
            id="pro-at-its-fifth-to-tenth-wide-places",
        ),
    ],
)
def test_the_budget_the_floor_and_the_bounds_are_the_prototypes(model_id, budget_s, floor_mbit_s, expected):
    """Each model's budget is kpi.py's p95 of its benchmark ring times the 3.0 s gate over MiMo's measured 2.503 s,
    to within 10 us: 0.8149 s on Flash, 2.4525 on MiMo, its budget before budgets were per model, and 1.7896 on Pro. At
    it the one-hop floor is the prototype's, the lowest over its wide places, so Pro's is the 299 Mbit/s of its fifth
    to tenth places where its first four's is 300; and the window, stage and hop bounds in ms, their traversals, the
    chunks and a chunk's bytes are the prototype's, the bounds to within 10 ns, at the served 262,144 positions, whose
    six-digit start position lengthens each chunk by 2 B over the prototype's 8,192, the row's `tap_count` by 15 more
    and MiMo's two tensors' descriptors by 103 more, and each bound by its (stages - 1) x 2 crossings of those bytes at
    the 3.5 GB/s of TLS, 19.4 ns on Flash, 480.0 on MiMo and 97.1 on Pro; the budgets and p95s are kpi.py's with the
    CLI's chunk bytes. A budget on another model's ring or without the headroom, a floor read at the first place, a
    bound without a hop's own time, TLS or the sampler, or a window holding back the wrong chunks fails."""
    found = first_token.bounds(model_id)
    assert found is not None
    assert first_token.budget_s(model_id) == pytest.approx(budget_s, abs=1e-5)
    assert first_token.floor_mbit_s(model_id) == floor_mbit_s
    assert dataclasses.astuple(found) == pytest.approx(expected, abs=1e-5)


@pytest.mark.unit
@pytest.mark.assertion("PLACE-45")
def test_a_model_without_times_has_no_first_token_model():
    """A model the data doesn't time, such as a Qwen test ring's, gets no TTFT, budget, floor or bounds, where a lookup
    by id would raise and stop the choice on that ring."""
    assert first_token.ttft_s("qwen3.5-4b", [5.0], []) is None
    assert first_token.budget_s("qwen3.5-4b") is None
    assert first_token.floor_mbit_s("qwen3.5-4b") is None
    assert first_token.bounds("qwen3.5-4b") is None
