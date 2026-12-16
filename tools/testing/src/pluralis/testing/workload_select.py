"""A workload selected from others: the first occurrences of one or more workload files in their order, of the classes
named (every class by default), at most the first N of each class, each line kept byte for byte. So a run that serves
fewer prompts than a workload holds, or two frozen workloads as one, serves lines the builder wrote in its seeded
order, never a sample picked by hand.

    python -m pluralis.testing.workload_select --workload FILE [--workload FILE ...] [--class NAME ...]
        [--per-class N] --out FILE

Each file is read by the workload's own reader (`workload.read_workload`), which refuses a malformed line or a request
named twice, and the selection is refused, exit 2 naming every problem, when two files name one request, when a named
class has no first occurrence, or when a class holds fewer than N, since a short class would quietly weigh less than
the plan says. The output is a new file. Precedent: the E2E-1 builder's seeded draw (`e2e_workload`), whose order
this keeps.
"""

import argparse
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from pluralis.cli.workload import read_workload


def selected(workloads: Sequence[Path], *, classes: Sequence[str], per_class: int | None) -> tuple[bytes, list[str]]:
    """The selected lines, each as its file holds it, and every problem that refuses the selection."""
    lines: list[tuple[str, str, bytes]] = []
    for path in workloads:
        requests = read_workload(path)
        raw = path.read_bytes().splitlines()
        lines += [(r.id, r.gates_label, line) for r, line in zip(requests, raw, strict=True) if r.occurrence == 0]
    named = Counter(identity for identity, _, _ in lines)
    wanted = set(classes) or {label for _, label, _ in lines}
    kept: Counter[str] = Counter()
    out: list[bytes] = []
    for _, label, line in lines:
        if label in wanted and (per_class is None or kept[label] < per_class):
            kept[label] += 1
            out.append(line + b"\n")
    problems = [
        *(f"{identity} is in more than one workload" for identity, count in sorted(named.items()) if count > 1),
        *(f"no first occurrence is of the class {label}" for label in sorted(wanted) if kept[label] == 0),
        *(
            f"the class {label} holds {kept[label]}, fewer than {per_class}"
            for label in sorted(wanted)
            if per_class is not None and 0 < kept[label] < per_class
        ),
    ]
    return b"".join(out), problems


def main(argv: Sequence[str]) -> int:
    """Write the selection; exit 2 with the reason for a selection refused."""
    parser = argparse.ArgumentParser(prog="python -m pluralis.testing.workload_select", description=__doc__)
    parser.add_argument("--workload", type=Path, action="append", required=True, help="a workload, in order")
    parser.add_argument("--class", dest="classes", action="append", default=[], help="a class kept; all by default")
    parser.add_argument("--per-class", type=int, help="at most the first N first occurrences of each class")
    parser.add_argument("--out", type=Path, required=True, help="the selection's file, not there yet")
    args = parser.parse_args(argv)
    text, problems = selected(args.workload, classes=args.classes, per_class=args.per_class)
    if problems:
        parser.error("; ".join(problems))
    with args.out.open("xb") as out:
        out.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
