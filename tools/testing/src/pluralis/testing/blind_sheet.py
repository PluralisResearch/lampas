"""The blind reading's sheet: outputs drawn from each arm's request records over one workload, shuffled with the arm
hidden, for a reader to mark each one fine or broken with a reason.

    python -m pluralis.testing.blind_sheet --model ID=FOLDER --workload FILE --arm NAME=REQUESTS --arm NAME=REQUESTS \
        --seed N --out DIR

The first launch's protocol has the operator, then Erfan or someone he names, read DRAWN outputs per set and class
from each arm, ours and the reference's, plus every output the automatic checks flag (`output_checks`), shuffled with
the arm hidden, and mark each fine or broken with a reason; a broken output of ours with no like case in the reference
stops the report. A set is the workload line's `set` (gate, calibration, diagnostic, long or ttft), the lines that
name none making one set, and a class is the line's `gates_label`.

Each arm's outputs of a set and class rank by the SHA-256 of the seed, the arm's name and the request, and the first
DRAWN are drawn; the sheet's rows are ordered by the SHA-256 of the seed and each row's arm and request. A hash, unlike
`random`'s shuffle, which Python doesn't hold fixed across versions, draws and orders the same sheet for a seed on any
machine. `sheet.md` shows each row's set and class, its finish and flags, its prompt and its output, then blank lines
for the verdict and the reason. `key.json` names each row's arm and request and whether the draw or a flag put it on
the sheet, and stays with the operator until the verdicts are in. A prompt is the workload line's messages after any
system message, the same for every request of an agentic set, with each tool call an assistant message made, or its
prompt text; an output is the text the model wrote, its special tokens included.
"""

import argparse
import hashlib
import json
import re
import sys
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Final, cast

import msgspec

from pluralis.testing.e2e_workload import model_folder
from pluralis.testing.output_checks import (
    Checked,
    Checks,
    Flag,
    Key,
    Output,
    check_session,
    read_offered,
    read_outputs,
    turn_of,
)

# why: the protocol's draw, outputs per set and class from each arm
DRAWN: Final = 5
FINISHED: Final = {
    "stop_token": "stopped on its stop token",
    "max_tokens": "cut at its token limit",
    "cancelled": "cancelled by its client",
}


class Prompted(msgspec.Struct, frozen=True):
    """The fields of a workload line the sheet shows: the request's set and its prompt."""

    id: str
    occurrence: int = 0
    set: str | None = None
    prompt_text: str | None = None
    messages: tuple[dict[str, Any], ...] | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class Row:
    """One output on the sheet: its number there, from 1, its arm and request, its set and class, its finish and
    committed count, whether the draw took it, and the automatic checks' flags."""

    row: int
    arm: str
    id: str
    occurrence: int
    set: str | None
    gates_label: str
    finish: str
    committed: int
    drawn: bool
    flags: tuple[Flag, ...]


def _rank(seed: int, *parts: object) -> bytes:
    """The sort key of `parts` under `seed`: the SHA-256 of their text joined by colons."""
    return hashlib.sha256(":".join(map(str, (seed, *parts))).encode()).digest()


def _drawn(arm: str, members: Sequence[Checked], seed: int) -> list[Checked]:
    """DRAWN of one arm's outputs of a set and class by `seed`, or every one when it has fewer."""
    return sorted(members, key=lambda c: _rank(seed, arm, c.id, c.occurrence))[:DRAWN]


def draw(arms: Mapping[str, Sequence[Checked]], sets: Mapping[Key, str | None], seed: int) -> list[Row]:
    """The sheet's rows: from each arm, DRAWN outputs per set and class by `seed`, and every flagged output once, in
    the order `seed` shuffles them; `sets` gives each request's set."""
    picked: list[tuple[str, Checked, bool]] = []
    for arm, checked in arms.items():
        groups: defaultdict[tuple[str | None, str], list[Checked]] = defaultdict(list)
        for c in checked:
            groups[sets[c.id, c.occurrence], c.gates_label].append(c)
        chosen = {(c.id, c.occurrence) for members in groups.values() for c in _drawn(arm, members, seed)}
        picked += [
            (arm, c, (c.id, c.occurrence) in chosen) for c in checked if c.flags or (c.id, c.occurrence) in chosen
        ]
    picked.sort(key=lambda pick: _rank(seed, "row", pick[0], pick[1].id, pick[1].occurrence))
    return [
        Row(
            row=number,
            arm=arm,
            id=c.id,
            occurrence=c.occurrence,
            set=sets[c.id, c.occurrence],
            gates_label=c.gates_label,
            finish=c.finish,
            committed=c.committed,
            drawn=drawn,
            flags=c.flags,
        )
        for number, (arm, c, drawn) in enumerate(picked, start=1)
    ]


def prompt_of(line: Prompted) -> str:
    """The request's prompt as the reader sees it: its messages after any system message, each tool call an
    assistant message made written `called name(arguments)`, or its prompt text."""
    if line.messages is None:
        return line.prompt_text or ""
    return "\n\n".join(
        "\n".join(
            [
                f"{message['role']}:",
                str(message.get("content") or ""),
                *(
                    f"called {call['function']['name']}({call['function']['arguments']})"
                    for call in message.get("tool_calls") or ()
                ),
            ]
        )
        for message in line.messages
        if message["role"] != "system"
    )


def _fenced(text: str) -> str:
    """`text` in a fenced block whose fence outruns every run of backticks in it, so it shows as written."""
    fence = "`" * max([3, *(len(run) + 1 for run in re.findall(r"`+", text))])
    return f"{fence}text\n{text}\n{fence}"


def sheet_text(rows: Sequence[Row], prompts: Mapping[Key, str], outputs: Mapping[tuple[str, str, int], str]) -> str:
    """The reader's sheet: each row's set and class, finish and flags, prompt and output, and blank lines for the
    verdict and the reason, its arm left out; `outputs` gives each arm's output text by request."""
    header = (
        f"# Blind reading, {len(rows)} outputs\n\nMark each output fine or broken and say why. The outputs' arms "
        "are hidden; the operator holds the key.\n"
    )
    parts = [header]
    for row in rows:
        where = f"{row.set} set, {row.gates_label}" if row.set else row.gates_label
        flags = "; ".join(f"{flag.fault.value} at token {flag.at}: {flag.detail}" for flag in row.flags) or "none"
        parts.append(
            f"## {row.row}. {where}\n\n{FINISHED[row.finish]}, {row.committed} tokens. Automatic flags: {flags}.\n\n"
            f"Prompt:\n\n{_fenced(prompts[row.id, row.occurrence])}\n\n"
            f"Output:\n\n{_fenced(outputs[row.arm, row.id, row.occurrence])}\n\n"
            "Verdict (fine or broken):\n\nReason:\n"
        )
    return "\n".join(parts)


def read_prompts(path: Path) -> dict[Key, Prompted]:
    """Each request's set and prompt from a workload file, by request."""
    lines = [line for line in path.read_bytes().splitlines() if line.strip()]
    prompted = msgspec.json.decode(b"[" + b",".join(lines) + b"]", type=list[Prompted])
    return {(line.id, line.occurrence): line for line in prompted}


def sheet(checks: Checks, workload: Path, arms: Mapping[str, Sequence[Output]], seed: int) -> tuple[list[Row], str]:
    """The rows and the reader's sheet of `arms`' outputs, each arm's records of `workload`; the output checks'
    refusals of a record or a workload stand."""
    offered = read_offered(workload)
    prompted = read_prompts(workload)
    checked = {arm: check_session(checks, outputs, offered, workload) for arm, outputs in arms.items()}
    rows = draw(checked, {key: line.set for key, line in prompted.items()}, seed)
    tokens = {(arm, o.id, o.occurrence): o.tokens for arm, outputs in arms.items() for o in outputs}
    texts = {(row.arm, row.id, row.occurrence): checks.text(tokens[row.arm, row.id, row.occurrence]) for row in rows}
    prompts = {(row.id, row.occurrence): prompt_of(prompted[row.id, row.occurrence]) for row in rows}
    return rows, sheet_text(rows, prompts, texts)


def write(
    out: Path, checks: Checks, model_id: str, workload: Path, records: Mapping[str, Path], seed: int
) -> list[Row]:
    """Draw the sheet of each arm's `records` of `workload` by `seed` and write the reader's `sheet.md` and the
    operator's `key.json` into `out`, a new folder; the sheet's rows. The key holds the seed, each row's arm and
    request, and the SHA-256 of the workload and of each arm's records."""
    rows, text = sheet(checks, workload, {arm: read_outputs(path) for arm, path in records.items()}, seed)
    key = {
        "model_id": model_id,
        "seed": seed,
        "drawn_per_set_and_class": DRAWN,
        "workload": str(workload),
        "workload_sha256": hashlib.sha256(workload.read_bytes()).hexdigest(),
        "arms": {
            arm: {"requests": str(path), "requests_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
            for arm, path in records.items()
        },
        "rows": [asdict(row) for row in rows],
    }
    out.mkdir(parents=True, exist_ok=False)
    (out / "sheet.md").write_text(text, encoding="utf-8")
    (out / "key.json").write_text(json.dumps(key, indent=2) + "\n", encoding="utf-8")
    return rows


def main(argv: Sequence[str]) -> int:
    """Draw the blind-reading sheet of a session's arms and write it beside its key."""
    parser = argparse.ArgumentParser(prog="blind_sheet", description="draw the blind-reading sheet of a session")
    parser.add_argument("--model", type=model_folder, required=True, help="ID=FOLDER, the folder its tokenizer is in")
    parser.add_argument("--workload", type=Path, required=True, help="the workload file every arm served")
    parser.add_argument(
        "--arm", type=model_folder, action="append", required=True, help="NAME=REQUESTS, an arm's records; per arm"
    )
    parser.add_argument("--seed", type=int, required=True, help="the draw's seed, which the key records")
    parser.add_argument("--out", type=Path, required=True, help="the folder for sheet.md and key.json; mustn't exist")
    args = parser.parse_args(argv)
    model_id, folder = cast("tuple[str, Path]", args.model)
    workload, seed, out = cast("Path", args.workload), cast("int", args.seed), cast("Path", args.out)
    records = dict(cast("list[tuple[str, Path]]", args.arm))
    if len(records) < len(args.arm):
        parser.error("refused: two arms share a name; name each arm once")
    rows = write(out, Checks(turn_of(model_id, folder)), model_id, workload, records, seed)
    drawn, flagged = sum(row.drawn for row in rows), sum(bool(row.flags) for row in rows)
    sys.stdout.write(f"{len(rows)} outputs on the sheet, {drawn} drawn, {flagged} flagged: {out / 'sheet.md'}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
