"""A teacher-forced pass: a reference run's continuations forced through a cross-box test ring, one request at a time,
so the ring's tail writes the row of every continuation position for the correctness check.

Usage, on the tail's box:

    python -m pluralis.testing.teacher_pass --plan PLAN --continuations FILE --out DIR --draft-length K
        [--path verify|prefill] [--limit N]

The continuations file is what a reference run wrote (`teacher.read_continuations`); each line is served as the
endpoint takes a forced request (`coordinator.endpoint`): its prompt and seed, its continuation on `--path` (`verify`,
the drafts of decode frames, K + 1 committed a round, by default; `prefill`, the prompt and the continuation but its
last token prefilled in chunks), its token limit the continuation's length and no stop token, at the profile's
sampling, which a forced session never runs. The ring is the benchmark driver's (`pluralis.testing.bench`): the plan's
stages, K in the ring's profile, the tail and the coordinator in this process, and every stage a test ring's, so the
tail keeps the rows file (`teacher-rows.bin` in its record folder). The folder `--out` gets the driver's records
(`requests.jsonl`, one line a served request, and the ring's records) and `result.json`, which names the rows file,
its rows and the rows the continuations ask for, L each. Exit 0 when every continuation was served and the file holds
all its rows; the ring's tail writes the rows, so a file short of them is a defect of the ring, named in the result.
The driver's precedent is the benchmark driver's own `run`, whose ring setup this repeats for the forced requests.
"""

import argparse
import asyncio
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Final

from pluralis.cli.bench_args import count, draft_length
from pluralis.cli.bench_results import REQUESTS_FILE, RESULT_FILE, RING_DIR
from pluralis.cli.mailbox import run_id_of
from pluralis.cli.plan import read_plan
from pluralis.cli.workload import WorkloadRequest
from pluralis.engine.coordinator.endpoint import Request, TeacherForcing
from pluralis.engine.executor import TeacherPath
from pluralis.engine.stage.teacher_rows import TEACHER_ROWS_FILE
from pluralis.testing.bench import EXIT_FAIL, EXIT_PASS, Settings, serve
from pluralis.testing.cross_box import cross_box_ring, launch_of
from pluralis.testing.manifests import profile
from pluralis.testing.teacher import Continuation, read_continuations, read_rows

# why: the top-p of a forced line's record; a forced session draws nothing, so no sampling value reaches its tokens
TOP_P: Final = 1.0


def line_of(continuation: Continuation) -> WorkloadRequest:
    """The workload line a continuation is served as: its identity, class, prompt and seed, its token limit the
    continuation's length, at the temperature it was drawn at."""
    return WorkloadRequest(
        id=continuation.id,
        occurrence=continuation.occurrence,
        gates_label=continuation.gates_label,
        prompt_ids=continuation.prompt_ids,
        seed=continuation.seed,
        max_new=len(continuation.continuation),
        temp=continuation.temperature,
        top_p=TOP_P,
    )


def forced_request(continuation: Continuation, path: TeacherPath) -> Request:
    """The endpoint's forced request for a continuation on `path`: its prompt and seed, its token limit the
    continuation's length and no stop token."""
    return Request(
        prompt=continuation.prompt_ids,
        max_new_tokens=len(continuation.continuation),
        seed=continuation.seed,
        forced=TeacherForcing(continuation=continuation.continuation, path=path),
    )


def rows_record(path: Path, continuations: Sequence[Continuation]) -> dict[str, object]:
    """The rows file at `path`, its rows, the rows the continuations ask for, L each, and whether the two agree."""
    held = len(read_rows(path).table) if path.exists() else 0
    wanted = sum(len(line.continuation) for line in continuations)
    return {"file": str(path), "rows": held, "expected": wanted, "whole": held == wanted}


def run(args: argparse.Namespace) -> int:
    """Serve every continuation forced on the plan's ring and write the records and the result."""
    plan = read_plan(args.plan)
    continuations = read_continuations(args.continuations)
    continuations = continuations[: args.limit] if args.limit else continuations
    path = TeacherPath(args.path)
    settings = Settings(draft_length=args.draft_length, temperature=None, top_p=None, max_new_tokens=None)
    out_dir: Path = args.out
    out_dir.mkdir(parents=True, exist_ok=False)
    # why: each run records into a folder of its own on every box, as the benchmark driver's runs do
    run_id = run_id_of(out_dir.name)
    model = plan.ring_model()
    ring = cross_box_ring(
        launch_of(plan, run_id),
        plan.tail_stage(),
        profile(
            model_id=model.model_id,
            draft_length=args.draft_length,
            prefill_chunk_positions=plan.prefill_chunk_positions,
        ),
        out_dir / RING_DIR,
        model=model,
    )
    tail_dir = out_dir / RING_DIR / ring.manifest.stages[-1].node_id
    asked = [line_of(line) for line in continuations]
    requests = [forced_request(line, path) for line in continuations]
    with (out_dir / REQUESTS_FILE).open("w", encoding="utf-8") as out:
        records = asyncio.run(serve(ring, asked, settings, out, tail_dir, requests=requests))
    ring.stage_events()
    rows = rows_record(tail_dir / TEACHER_ROWS_FILE, continuations)
    result = {
        "run_id": run_id,
        "continuations": str(args.continuations),
        "path": path.value,
        "draft_length": args.draft_length,
        "plan": str(args.plan),
        "manifest": {"ring_id": ring.manifest.ring_id, "model_id": ring.manifest.model_id},
        "requests": len(records),
        "teacher_rows": rows,
    }
    (out_dir / RESULT_FILE).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    sys.stdout.write(
        f"teacher pass: {len(records)} requests on the {path} path, rows {rows['rows']} of {rows['expected']}\n"
    )
    return EXIT_PASS if rows["whole"] and len(records) == len(continuations) else EXIT_FAIL


def parse_arguments(argv: Sequence[str]) -> argparse.Namespace:
    """The command line."""
    parser = argparse.ArgumentParser(
        prog="python -m pluralis.testing.teacher_pass", description="Force a reference's continuations through a ring."
    )
    parser.add_argument("--plan", type=Path, required=True, help="the ring's plan, JSON (pluralis.cli.plan)")
    parser.add_argument("--continuations", type=Path, required=True, help="a reference run's continuations file")
    parser.add_argument("--out", type=Path, required=True, help="a new folder for the run's records")
    parser.add_argument("--draft-length", type=draft_length, required=True, help="K, the drafts a round")
    parser.add_argument(
        "--path",
        choices=[path.value for path in TeacherPath],
        default=TeacherPath.VERIFY.value,
        help="the continuations' path: as drafts (verify) or as prompt chunks (prefill)",
    )
    parser.add_argument("--limit", type=count, default=0, help="serve only the first N continuations; 0 serves all")
    return parser.parse_args(argv)


def main(argv: Sequence[str]) -> int:
    """Run the pass and return its exit status."""
    return run(parse_arguments(argv))


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
