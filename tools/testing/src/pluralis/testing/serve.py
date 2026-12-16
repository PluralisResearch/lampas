"""A ring served for a user's own queries, the tail's half of the CLI's up command: the cross-box ring the plan names,
built as a production ring's stages with the coordinator's OpenAI endpoint on 127.0.0.1 (`cross_box.cross_box_ring`),
its address written to ENDPOINT_FILE once the coordinator serves, then served until `--until`, until the process is
told to stop (SIGTERM, which the launcher's stop and the teardown send a detached script), or until the coordinator
stops on its own, a lost stage's link among the causes.

Usage, on the tail's box:

    python -m pluralis.testing.serve --plan PLAN --out DIR --draft-length K --until UTC_SECONDS

The laptop reaches the endpoint only through its ssh tunnel to the tail (`pluralis.cli.tunnel`), since the endpoint
binds loopback and refuses a `Host` that isn't a loopback name and any request with an `Origin` header
(`coordinator.chat_api`). The ring records under `--out` as the benchmark driver's does (`bench_results.RING_DIR`), so
the launcher's minute pulls bring the tail's events and round records home (`pluralis.cli.part_pull`), from which it
prices the traffic (`pluralis.cli.costs`). Exit 0 when the serving ended at `--until` or at the stop; 1 when the
coordinator stopped first. The precedent is the benchmark driver's `run` (`pluralis.testing.bench`), which builds the
same ring and serves a workload on it instead.
"""

import argparse
import asyncio
import json
import signal
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Final

from pluralis.cli.durable import replaced
from pluralis.cli.mailbox import run_id_of
from pluralis.cli.plan import read_plan
from pluralis.cli.provision import EXIT_FAIL, EXIT_PASS
from pluralis.cli.stage_records import ENDPOINT_FILE
from pluralis.testing.cross_box import cross_box_ring, launch_of
from pluralis.testing.manifests import profile
from pluralis.testing.ring import Ring

RING_DIR: Final = "ring"
# units: seconds between the looks at the stop, the time and the coordinator, a small share of a minute's pull
LOOK_S: Final = 1.0


def parse_arguments(argv: Sequence[str]) -> argparse.Namespace:
    """The command line: the plan, the records' folder, K and the instant the serving ends."""
    parser = argparse.ArgumentParser(prog="python -m pluralis.testing.serve")
    parser.add_argument("--plan", type=Path, required=True, help="the ring's plan, as the launcher wrote it")
    parser.add_argument("--out", type=Path, required=True, help="the records' folder, made new")
    parser.add_argument("--draft-length", type=int, required=True, help="K, the drafts a round")
    parser.add_argument("--until", type=float, required=True, help="when the serving ends, in UTC epoch seconds")
    return parser.parse_args(argv)


async def served(ring: Ring, endpoint_file: Path, until_s: float) -> bool:
    """Serve `ring`, its endpoint's address written whole to `endpoint_file` once the coordinator serves, until
    `until_s` on the wall clock, a SIGTERM, or the coordinator's own stop; True unless the coordinator stopped
    first."""
    stop = asyncio.Event()
    asyncio.get_running_loop().add_signal_handler(signal.SIGTERM, stop.set)
    async with ring:
        host, port = ring.api_address
        replaced(endpoint_file, json.dumps({"host": host, "port": port}) + "\n")
        while not (stop.is_set() or ring.coordinator.stopped) and time.time() < until_s:  # noqa: ASYNC110  # why: the role signals no stop to wait on
            await asyncio.sleep(LOOK_S)
        return not ring.coordinator.stopped


def main(argv: Sequence[str]) -> int:
    """Build the plan's ring with its endpoint and serve it (`served`); the exit status."""
    args = parse_arguments(argv)
    plan = read_plan(args.plan)
    out: Path = args.out
    out.mkdir(parents=True, exist_ok=False)
    # why: each serving records into a folder of its own on every box, as each benchmark run does
    run_id = run_id_of(out.name)
    model = plan.ring_model()
    ring = cross_box_ring(
        launch_of(plan, run_id),
        plan.tail_stage(),
        profile(
            model_id=model.model_id,
            draft_length=args.draft_length,
            prefill_chunk_positions=plan.prefill_chunk_positions,
        ),
        out / RING_DIR,
        model=model,
        api=True,
        test_ring=False,
    )
    return EXIT_PASS if asyncio.run(served(ring, out / ENDPOINT_FILE, args.until)) else EXIT_FAIL


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
