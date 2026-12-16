"""A paired comparison's plan: two or more arms served over the same prompts in time blocks, each block every arm once,
the order rotating from block to block, so drift on the network over the session lands on every arm alike.

The plan names its arms (each a name, its K and its drafting rule), which arm is the control, the blocks (the
workload's first occurrences in workload order, cut into contiguous blocks whose sizes differ by at most one, the
larger ones last) and each block's order (block b runs the arms rotated by b - 1, so two arms run AB, BA, AB, BA); the
operator's reason is kept with it. `bench run --blocks FILE --block B --arm A` serves one block under one arm, and
`tools/ring-run run --blocks FILE` runs every block's arms in the plan's order. Precedent: the previous harness's
`experiments/k_plan.py`, whose blocks and rotation this keeps, its K list generalised to arms.

    python -m pluralis.cli.blocks --workload FILE --arm NAME:K:RULE --arm NAME:K:RULE --control NAME
        --blocks N --why TEXT --out FILE
"""

import argparse
import re
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Annotated, Final

import msgspec

from pluralis.cli.workload import WorkloadRequest, read_workload
from pluralis.contracts.limits import MAX_DRAFT_LENGTH
from pluralis.contracts.profile import DraftingRule

# why: a comparison needs a control and a treatment
MIN_ARMS: Final = 2
# why: an arm's name is a folder's name on the tail's box, `b<block>-<arm>`
ARM_NAME: Final = r"\A[a-z0-9][a-z0-9-]{0,31}\Z"


class Arm(msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True):
    """One arm: its name, its K and its drafting rule."""

    name: Annotated[str, msgspec.Meta(pattern=ARM_NAME)]
    draft_length: Annotated[int, msgspec.Meta(ge=0, le=MAX_DRAFT_LENGTH)]
    drafting_rule: DraftingRule = DraftingRule.SAMPLED


class BlockPlan(msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True):
    """The arms, the control's name, each block's prompt ids and arm order, block 1 first, and the operator's
    reason."""

    arms: tuple[Arm, ...]
    control: str
    blocks: tuple[tuple[str, ...], ...]
    orders: tuple[tuple[str, ...], ...]
    why: str

    def arm(self, name: str) -> Arm:
        """The arm called `name`; `KeyError` for none."""
        return {arm.name: arm for arm in self.arms}[name]

    def unserved(self, block: int, arm: str) -> list[str]:
        """What the plan lacks to serve block `block`, from 1, under the arm called `arm`, each said with what the plan
        holds; empty when it holds both."""
        count, names = len(self.blocks), [each.name for each in self.arms]
        return [
            *([] if 1 <= block <= count else [f"no block {block} (its blocks are 1 to {count})"]),
            *([] if arm in names else [f"no arm {arm} (its arms are {', '.join(names)})"]),
        ]

    def position(self, block: int, arm: str) -> int:
        """Where block `block`, from 1, under the arm called `arm` comes in the plan's sequence, from 0: the blocks in
        order, each block's arms in the order it gives them, as `tools/ring-run run --blocks` runs them; for a block
        and an arm the plan holds (`unserved`)."""
        return (block - 1) * len(self.arms) + self.orders[block - 1].index(arm)


class BlockPlanError(ValueError):
    """A block plan that cannot pair its arms, where it is and why."""

    def __init__(self, where: str, problems: Sequence[str]) -> None:
        super().__init__(f"{where}: {'; '.join(problems)}")


class BlockCountError(BlockPlanError):
    """More blocks than prompts, or none."""

    def __init__(self, count: int, prompts: int) -> None:
        super().__init__(f"{prompts} prompts", [f"{count} blocks"])


def problems(plan: BlockPlan) -> list[str]:
    """Why a plan cannot pair its arms: too few arms or one named twice, a control that is no arm, a block or an order
    for one but not the other, a block with no prompt, an order that is not every arm once, a prompt in two blocks."""
    names = [arm.name for arm in plan.arms]
    prompts = Counter(prompt for block in plan.blocks for prompt in block)
    return [
        *([f"{len(names)} arms; a comparison needs {MIN_ARMS}"] if len(names) < MIN_ARMS else []),
        *([f"an arm named twice in {names}"] if len(set(names)) < len(names) else []),
        *([f"the control {plan.control} is no arm"] if plan.control not in names else []),
        *(
            [f"{len(plan.blocks)} blocks and {len(plan.orders)} orders"]
            if len(plan.blocks) != len(plan.orders)
            else []
        ),
        *(f"block {b} holds no prompt" for b, block in enumerate(plan.blocks, 1) if not block),
        *(
            f"block {b} runs {list(order)}, not every arm once"
            for b, order in enumerate(plan.orders, 1)
            if sorted(order) != sorted(names)
        ),
        *(f"{prompt} is in more than one block" for prompt, count in prompts.items() if count > 1),
    ]


def read_block_plan(path: Path) -> BlockPlan:
    """The plan in `path`; `BlockPlanError` naming every problem (`problems`)."""
    return block_plan_of(path.read_bytes(), str(path))


def block_plan_of(data: bytes, where: str) -> BlockPlan:
    """The plan `data` holds, read from `where`; `BlockPlanError` naming every problem (`problems`)."""
    plan = msgspec.json.decode(data, type=BlockPlan)
    if found := problems(plan):
        raise BlockPlanError(where, found)
    return plan


def plan_blocks(
    workload: Sequence[WorkloadRequest], arms: Sequence[Arm], *, control: str, count: int, why: str
) -> BlockPlan:
    """The plan over the workload's first occurrences in `count` blocks; `BlockPlanError` for more blocks than
    prompts or a plan `problems` refuses."""
    ids = [request.id for request in workload if request.occurrence == 0]
    if not 1 <= count <= len(ids):
        raise BlockCountError(count, len(ids))
    small, larger = divmod(len(ids), count)
    sizes = [small] * (count - larger) + [small + 1] * larger
    starts = [sum(sizes[:b]) for b in range(count)]
    names = [arm.name for arm in arms]
    plan = BlockPlan(
        arms=tuple(arms),
        control=control,
        blocks=tuple(tuple(ids[start : start + size]) for start, size in zip(starts, sizes, strict=True)),
        orders=tuple(tuple(names[b % len(names) :] + names[: b % len(names)]) for b in range(count)),
        why=why,
    )
    if found := problems(plan):
        raise BlockPlanError(why, found)
    return plan


def arm_of(text: str) -> Arm:
    """`NAME:K:RULE` as argparse's type, RULE `sampled` or `point-mass`; argparse turns the `ValueError` a name, a K or
    a rule out of bounds raises into a usage error."""
    name, k, rule = text.split(":")
    draft_length = int(k)
    if not re.fullmatch(ARM_NAME, name) or not 0 <= draft_length <= MAX_DRAFT_LENGTH:
        raise ValueError(text)
    return Arm(name=name, draft_length=draft_length, drafting_rule=DraftingRule(rule.replace("-", "_")))


def main(argv: Sequence[str]) -> int:
    """Write a block plan from a workload."""
    parser = argparse.ArgumentParser(prog="python -m pluralis.cli.blocks", description="Plan paired blocks.")
    parser.add_argument("--workload", type=Path, required=True, help="the workload whose first occurrences are cut")
    parser.add_argument("--arm", type=arm_of, action="append", required=True, help="NAME:K:RULE, in rotation order")
    parser.add_argument("--control", required=True, help="the control arm's name")
    parser.add_argument("--blocks", type=int, required=True, help="how many blocks")
    parser.add_argument("--why", required=True, help="the operator's reason, kept in the plan")
    parser.add_argument("--out", type=Path, required=True, help="the plan's file")
    args = parser.parse_args(argv)
    plan = plan_blocks(read_workload(args.workload), args.arm, control=args.control, count=args.blocks, why=args.why)
    args.out.write_bytes(msgspec.json.format(msgspec.json.encode(plan)) + b"\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
