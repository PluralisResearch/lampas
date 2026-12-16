"""The benchmark driver's command line (`pluralis.testing.bench`): `run`, `identity`, `compare` and `fit`, each option
within the driver's bounds, refused at parse with exit 2 otherwise.
"""

import argparse
from collections.abc import Sequence
from pathlib import Path
from typing import Final

from pluralis.contracts.limits import MAX_DRAFT_LENGTH

# why: the options of `run` that only a test ring's stages take (`python -m pluralis.engine --test-ring`): a greedy
# manifest, every frame's payload and each frame's six durations, so a production start refuses each
TEST_RING_ONLY: Final = {"greedy": "--greedy", "frame_payloads": "--frame-payloads", "profile": "--profile"}
# why: the entropy coders a stage's activation codec runs (`python -m pluralis.engine --activation-coder`), the table
# ANS of the int16 symbols with per-frame tables, and nvCOMP's ANS of their byte planes, for an ablation
ACTIVATION_CODERS: Final = ("table_ans", "nvcomp")


def count(text: str) -> int:
    """An option that counts, an integer of at least 0; argparse turns the `ValueError` into a usage error."""
    value = int(text)
    if value < 0:
        raise ValueError(text)
    return value


def positive(text: str) -> int:
    """An option of at least 1; argparse turns the `ValueError` into a usage error."""
    value = count(text)
    if value == 0:
        raise ValueError(text)
    return value


def seconds(text: str) -> float:
    """A duration above 0, in seconds, as argparse's type."""
    value = float(text)
    if not value > 0:
        raise ValueError(text)
    return value


def draft_length(text: str) -> int:
    """K, from 0 to the frame format's MAX_DRAFT_LENGTH; argparse turns the `ValueError` into a usage error."""
    value = count(text)
    if value > MAX_DRAFT_LENGTH:
        raise ValueError(text)
    return value


def parse_arguments(argv: Sequence[str]) -> argparse.Namespace:
    """The command line of `run`, `identity`, `compare` and `fit`; `run` takes K from `--draft-length` or from a
    paired plan's arm, never both."""
    parser = argparse.ArgumentParser(prog="python -m pluralis.testing.bench", description="Benchmark a ring.")
    commands = parser.add_subparsers(dest="command", required=True)
    serving = commands.add_parser("run", help="serve a workload on a plan's ring and record every request")
    serving.add_argument("--plan", type=Path, required=True, help="the ring's plan, JSON (pluralis.cli.plan)")
    serving.add_argument("--workload", type=Path, required=True, help="the workload, the previous harness's JSONL")
    serving.add_argument("--out", type=Path, required=True, help="a new folder for the run's records")
    serving.add_argument("--draft-length", type=draft_length, help="K, the drafts a round; 0 drafts nothing")
    serving.add_argument(
        "--prefill-chunk", type=positive, help="prompt positions a prefill chunk holds; the plan's by default"
    )
    serving.add_argument(
        "--drafting-rule", choices=("sampled", "point-mass"), default="sampled", help="how the drafter proposes"
    )
    serving.add_argument("--hops", type=Path, help="the gate record of the ring's hops, which labels the run")
    serving.add_argument("--blocks", type=Path, help="a paired plan (pluralis.cli.blocks); its arm sets K")
    serving.add_argument("--block", type=positive, help="the plan's block to serve, from 1")
    serving.add_argument("--arm", help="the plan's arm to serve it under")
    serving.add_argument("--temperature", type=float, help="every request's temperature; the workload's by default")
    serving.add_argument("--top-p", type=float, help="every request's top-p; the workload's by default")
    serving.add_argument(
        "--greedy", action="store_true", help="a greedy test ring, temperature 0, for the identity check"
    )
    serving.add_argument(
        "--max-new-tokens", type=positive, help="every request's token limit; the workload's by default"
    )
    serving.add_argument(
        "--code-frames",
        action="append",
        choices=("prefill", "decode"),
        default=[],
        help="code this operation's frames with the activation codec, lossy by design; repeat for both",
    )
    serving.add_argument(
        "--activation-coder",
        choices=ACTIVATION_CODERS,
        help="the activation codec's entropy coder on every stage; the model's own by default",
    )
    serving.add_argument("--panel", action="store_true", help="only the identity panel's prompts, first occurrence")
    serving.add_argument("--limit", type=count, default=0, help="serve only the first N requests; 0 serves all")
    serving.add_argument("--profile", action="store_true", help="every stage emits each frame's six durations")
    serving.add_argument("--frame-digests", action="store_true", help="record and compare each hop's frame digests")
    serving.add_argument(
        "--frame-payloads", action="store_true", help="keep every stage's frame payloads for stage replay"
    )
    serving.add_argument(
        "--endpoint", action="store_true", help="send every request through the coordinator's OpenAI endpoint"
    )
    serving.add_argument(
        "--nsys-node", action="append", default=[], help="a remote stage's node id to run under Nsight Systems"
    )
    serving.add_argument("--nsys-delay-s", type=seconds, default=60.0, help="the capture's start after the stage's")
    serving.add_argument("--nsys-duration-s", type=seconds, default=20.0, help="the capture's length")
    serving.add_argument(
        "--decode-keep-warm",
        action=argparse.BooleanOptionalAction,
        help="pad every TLS link's decode connection while it idles, or not; the transport's production switch by "
        "default",
    )
    serving.add_argument(
        "--production",
        action="store_true",
        help="start every stage as a production ring's, without --test-ring; refused with "
        + ", ".join(TEST_RING_ONLY.values()),
    )
    compare = commands.add_parser("identity", help="compare a drafting run with a plain run at the greedy setting")
    compare.add_argument("--on", type=Path, required=True, help="the run that drafted, K > 0, with --greedy")
    compare.add_argument("--off", type=Path, required=True, help="the run that did not, K = 0, with --greedy")
    comparing = commands.add_parser("compare", help="compare a paired plan's block runs, class by class")
    comparing.add_argument("--blocks", type=Path, required=True, help="the paired plan the runs served")
    comparing.add_argument("--runs", type=Path, required=True, help="the folder of the runs, b<block>-<arm> each")
    fitting = commands.add_parser("fit", help="write a workload a small model can serve, for mechanics only")
    fitting.add_argument("--workload", type=Path, required=True, help="the workload to fit")
    fitting.add_argument("--out", type=Path, required=True, help="the fitted workload's file")
    fitting.add_argument("--vocab-size", type=positive, required=True, help="the model's vocabulary; ids go modulo it")
    fitting.add_argument("--max-prompt-tokens", type=positive, required=True, help="each prompt's first tokens kept")
    args = parser.parse_args(argv)
    if args.command == "run" and (args.draft_length is None) == (args.blocks is None):
        parser.error("run takes --draft-length or --blocks, one of them")
    if args.command == "run" and args.blocks is not None and (args.block is None or args.arm is None):
        parser.error("--blocks takes --block and --arm")
    tested = [flag for name, flag in TEST_RING_ONLY.items() if args.command == "run" and vars(args)[name]]
    if args.command == "run" and args.production and tested:
        parser.error(f"--production starts no test ring, which {', '.join(tested)} need")
    return args
