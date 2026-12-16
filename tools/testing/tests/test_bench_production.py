"""`bench run --production` (BENCH-14): a run whose stages start without test-ring consent refuses at parse each
option that only a test ring's stage takes."""

import pytest

from pluralis.testing import bench


@pytest.mark.unit
@pytest.mark.assertion("BENCH-14")
@pytest.mark.parametrize("option", ["--greedy", "--frame-payloads", "--profile"])
def test_a_production_run_refuses_an_option_only_a_test_ring_takes_before_it_reads_anything(tmp_path, capsys, option):
    """`--production` beside a greedy run, payload recording or profiling exits 2 naming the option, before the plan
    is read or a folder made. A run that went on would start production stages that refuse the manifest or the
    recording only after every stage had loaded its weights."""
    command = ["run", "--plan", str(tmp_path / "plan.json"), "--workload", str(tmp_path / "workload.jsonl")]

    with pytest.raises(SystemExit, match="2"):
        bench.main([*command, "--out", str(tmp_path / "run"), "--draft-length", "3", "--production", option])

    assert option in capsys.readouterr().err
    assert not (tmp_path / "run").exists()
