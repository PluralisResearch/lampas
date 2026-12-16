"""A one-box ring's plan: a model cut into a ring of stages on the GPUs of the box this runs on, each stage bound to
loopback, the stages before the tail started by the benchmark driver over ssh to the box itself with a key of the
plan's own. `box exec` runs it on a rented box, so the correctness checks that need no network (the identity check, the
teacher-forced passes, stage replay) serve the same stages a cross-box ring serves, from one box.

    python -m pluralis.testing.box_plan --model ID --device DEVICE [--device DEVICE ...] --out DIR
        [--checkpoint DIR] [--first-port PORT]

One `--device` per stage in ring order, the head first, as `python -m pluralis.engine --device` takes it (`cuda:0`,
`cpu`). The cut is the one a cross-box ring of that many stages serves (`ring_cut.ring_model`), so a warmed model's
stages start warm, and the prefill chunk is the test ring's (`ring_cut.prefill_chunk`). Stage i binds 127.0.0.1 at
`--first-port` + i, records under `DIR/records/<role>` and reads its checkpoint from `--checkpoint` (none for a model
without one), its checkout this command's folder. The plan's key is made in `DIR/keys` unless a key is there, and its
public line added once to root's `~/.ssh/authorized_keys2`, which a provider's ssh setup leaves alone where it rewrites
`authorized_keys` (vast). The plan is written to `DIR/plan.json` and read back by `plan.read_plan`, which refuses a
plan it can't serve. Exit 2 for a device count under the ring's least. Precedent: `ring_run.plan_of`, whose plan this
writes with every address the box's own loopback.
"""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Final

from pluralis.cli.box import KEY_FILE
from pluralis.cli.placement.choice import MIN_RING
from pluralis.cli.plan import RingPlan, StagePlan, TailPlan, read_plan, write_plan
from pluralis.cli.provision import keypair
from pluralis.cli.ring_cut import prefill_chunk, ring_model

LOOPBACK: Final = "127.0.0.1"
# why: the box's own sshd, which the driver reaches as it reaches a stage on another box
SSH_PORT: Final = 22
# why: the first stage's QUIC port, each later stage's one above it, clear of the ports a rented box maps
FIRST_PORT: Final = 7101


def keyed(keys: Path, home: Path) -> str:
    """The public line of the plan's key in `keys`, made unless it is there (`provision.keypair`), and in `home`'s
    `authorized_keys2` once."""
    keys.mkdir(parents=True, exist_ok=True)
    private = keys / KEY_FILE
    public = (
        private.with_suffix(".pub").read_text(encoding="utf-8").strip()
        if private.exists()
        else keypair(keys, "box-ring")
    )
    authorized = home / ".ssh" / "authorized_keys2"
    authorized.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    held = authorized.read_text(encoding="utf-8").splitlines() if authorized.exists() else []
    if public not in held:
        authorized.write_text("".join(f"{line}\n" for line in [*held, public]), encoding="utf-8")
    authorized.chmod(0o600)
    return public


def box_plan(
    model_id: str, devices: Sequence[str], out: Path, *, checkpoint: Path | None, first_port: int
) -> RingPlan:
    """The plan of `model_id` over one stage per device in `devices`, as the module says."""
    model = ring_model(model_id, len(devices))
    folder = str(checkpoint) if checkpoint is not None else None
    roles = [role for role, _, _ in model.partition]
    stages = tuple(
        StagePlan(
            host=LOOPBACK,
            ssh_port=SSH_PORT,
            checkout=str(Path.cwd()),
            record_dir=str(out / "records" / role),
            bind=f"{LOOPBACK}:{first_port + index}",
            device=device,
            checkpoint_folder=folder,
        )
        for index, (role, device) in enumerate(zip(roles[:-1], devices[:-1], strict=True))
    )
    tail = TailPlan(bind=f"{LOOPBACK}:{first_port + len(devices) - 1}", device=devices[-1], checkpoint_folder=folder)
    return RingPlan(
        model_id=model_id,
        layers=model.layers,
        partition=model.partition,
        prefill_chunk_positions=prefill_chunk(model_id),
        key_dir=str(out / "keys"),
        stages=stages,
        tail=tail,
    )


def main(argv: Sequence[str]) -> int:
    """Write the plan and its key, then read the plan back as the driver reads it."""
    parser = argparse.ArgumentParser(prog="python -m pluralis.testing.box_plan", description="Plan a one-box ring.")
    parser.add_argument("--model", required=True, help="the model's id")
    parser.add_argument("--device", action="append", required=True, help="a stage's device, in ring order")
    parser.add_argument("--out", type=Path, required=True, help="the folder of the plan, its key and its records")
    parser.add_argument("--checkpoint", type=Path, help="the folder of the model's pinned checkpoint on this box")
    parser.add_argument("--first-port", type=int, default=FIRST_PORT, help="the head's loopback port")
    args = parser.parse_args(argv)
    if len(args.device) < MIN_RING:
        parser.error(f"{len(args.device)} devices make no ring of at least {MIN_RING} stages")
    out = args.out.resolve()
    keyed(out / "keys", Path.home())
    plan = box_plan(args.model, args.device, out, checkpoint=args.checkpoint, first_port=args.first_port)
    read_plan(write_plan(plan, out / "plan.json"))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
