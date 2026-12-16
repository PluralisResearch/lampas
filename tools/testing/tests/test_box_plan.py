"""`python -m pluralis.testing.box_plan` (BOXPLAN-1): a one-box ring's plan on the box's own devices over loopback,
with a key of its own trusted by the box's root once."""

import pytest

from pluralis.cli.plan import read_plan
from pluralis.cli.ring_cut import DEEPSEEK_V4_TINY
from pluralis.testing.box_plan import main


@pytest.mark.model
@pytest.mark.assertion("BOXPLAN-1")
def test_a_box_plan_puts_each_stage_on_its_device_and_port_and_trusts_its_key_once(tmp_path, monkeypatch):
    """The tiny V4 on three devices, asked twice: the plan the driver reads binds the head, the body and the tail to
    127.0.0.1 at 7101, 7102 and 7103, keeps each stage's records apart, names its own key folder, and root's
    authorized_keys2 holds the key's public line once after both asks. A plan with two stages on one port would start
    a ring that can't link, and a key made anew on the second ask would lock the driver out of its stages."""
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    out = tmp_path / "ring"
    words = ["--model", DEEPSEEK_V4_TINY.model_id, "--device", "cpu", "--device", "cpu", "--device", "cpu"]

    statuses = [main([*words, "--out", str(out)]) for _ in range(2)]
    plan = read_plan(out / "plan.json")
    public = (out / "keys" / "id_ed25519.pub").read_text(encoding="utf-8").strip()
    trusted = (tmp_path / "home" / ".ssh" / "authorized_keys2").read_text(encoding="utf-8").splitlines()

    assert statuses == [0, 0]
    assert [stage.bind for stage in plan.stages] + [plan.tail.bind] == [
        "127.0.0.1:7101",
        "127.0.0.1:7102",
        "127.0.0.1:7103",
    ]
    assert [stage.record_dir for stage in plan.stages] == [
        str(out / "records" / "head"),
        str(out / "records" / "body-1"),
    ]
    assert (plan.key_dir, trusted) == (str(out / "keys"), [public])
