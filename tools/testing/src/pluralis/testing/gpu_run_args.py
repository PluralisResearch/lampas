"""The command line of the gpu lane's operator command (`pluralis.testing.gpu_run`, the CLI's `box` group): `run`,
`keep`, `exec`, `extend`, `send`, `destroy` and `attach`, each bound refused at parse with exit 2, before anything is
rented.
"""

import argparse
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Final

from pluralis.cli.gcp import G4_GPU, MACHINE_TYPE, MACHINES
from pluralis.cli.lines import BOX_COMMAND
from pluralis.cli.names import owner_variable
from pluralis.cli.provider import VAST
from pluralis.cli.provision import DEFAULT_DISK_GB, DEFAULT_GPU, PROFILE_FLAG
from pluralis.cli.quantities import (
    MAX_CPU_HOURS,
    MAX_HOURS,
    any_rental_hours,
    at_least,
    gib_bytes,
    positive_finite,
    rental_hours,
)
from pluralis.testing import devbox

# why: the labels' purpose of a gpu lane run, `<owner>-gpu-lane-<nonce>`
PURPOSE: Final = "gpu-lane"
# why: the providers `run` and `keep` rent on, GCP's spot boxes first, the default
PROVIDERS: Final = ("gcp", VAST)
VASTAI_HELP: Final = "the vast CLI; the one the run recorded in rental.json by default, else vastai on PATH"
GCLOUD_HELP: Final = "gcloud; the one the run recorded in rental.json by default, else gcloud on PATH"
# why: what each provider can't do, refused at parse with the flag that asks it
GCP_REFUSALS: Final = {
    "skip_host": "--skip-host names vast hosts",
    "vastai": "--vastai is vast's CLI",
}


def disk_size(text: str) -> int:
    """The `--disk-gb` value, a whole number of GB at least DEFAULT_DISK_GB, the box's setup's need, refused at parse
    otherwise, so no box is rented too small to set up."""
    if not (text.isascii() and text.isdigit()) or int(text) < DEFAULT_DISK_GB:
        message = f"{text!r} is not a whole number of GB at least {DEFAULT_DISK_GB}, the least a box's setup needs"
        raise argparse.ArgumentTypeError(message)
    return int(text)


def rental_options(command: argparse.ArgumentParser, purpose: str) -> None:
    """The options of a command that rents a box whose label carries `purpose`. The owner is `--owner`, else the owner
    variable, the owner the box watch reads, and with neither the command is refused at parse, so a rental never takes
    its owner from the user name."""
    variable = owner_variable()
    given = os.environ.get(variable) or None
    command.add_argument(
        "--owner",
        default=given,
        required=given is None,
        help=f"the label's owner, lowercase, as in <owner>-{purpose}-<nonce>; {variable} by default",
    )
    command.add_argument(
        "--max-usd", type=positive_finite, required=True, help="the spend ceiling of the whole rental, in USD"
    )
    without = f"{MAX_CPU_HOURS:g} for keep --machine without a GPU"
    hours = f"the longest the box may run, in hours: at most {MAX_HOURS:g}, or {without}"
    command.add_argument("--hours", type=any_rental_hours, required=True, help=hours)
    command.add_argument("--run-dir", type=Path, required=True, help="a new or empty folder for the rental's record")
    command.add_argument("--commit", default="HEAD", help="the commit to run, HEAD by default")
    command.add_argument(
        "--gpu",
        action="append",
        help=f"a GPU name an offer may have; {DEFAULT_GPU} when none is given, but a --checkpoint run needs one named",
    )
    command.add_argument("--gpus", type=at_least(1), default=1, help="the box's GPUs, of one --gpu name; 1 by default")
    command.add_argument("--skip-host", type=int, action="append", default=[], help="a vast host id to pass over")
    command.add_argument(
        "--disk-gb",
        type=disk_size,
        default=DEFAULT_DISK_GB,
        help=f"the box's disk in GB, which its offer must have, at least and by default {DEFAULT_DISK_GB}",
    )
    command.add_argument("--vastai", help="the vast CLI, vastai on PATH by default; vast only")
    command.add_argument(
        "--provider",
        choices=PROVIDERS,
        default=PROVIDERS[0],
        help=f"where the box is rented: a GCP spot {G4_GPU} box by default, or vast",
    )
    command.add_argument(
        "--machine",
        choices=tuple(MACHINES),
        default=MACHINE_TYPE,
        help=f"the GCP machine: a {MACHINE_TYPE} with one {G4_GPU} by default, or one with no GPU set up without CUDA",
    )
    command.add_argument(
        "--zone",
        action="append",
        help="a GCP zone to rent in; every zone by GCP's capacity advice, then price, when none is",
    )
    command.add_argument("--gcloud", default="gcloud", help="gcloud, gcloud on PATH by default; GCP only")
    command.add_argument(
        PROFILE_FLAG,
        action="store_true",
        help="also profile the kernels and a served sequence (tools/gpu-setup and tools/check gpu with --profile)",
    )


def parse_arguments(argv: Sequence[str]) -> argparse.Namespace:
    """The command line of `run`, `keep`, `exec`, `extend`, `send`, `destroy` and `attach`."""
    parser = argparse.ArgumentParser(prog=BOX_COMMAND, description="Run the gpu lane on a rented GPU box.")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="rent a box, run tools/check gpu on a commit, copy back, destroy")
    rental_options(run, PURPOSE)
    run.add_argument(
        "--checkpoint",
        metavar="MODEL_ID",
        help="fetch this pinned model's checkpoint on the box and run the lane's checkpoint step; another is refused",
    )
    doc = "a measuring run: cap a --checkpoint model's stages at GIB past each one's weights and state"
    run.add_argument("--measure-headroom-gib", type=gib_bytes, dest="measure_headroom_bytes", metavar="GIB", help=doc)
    kept = commands.add_parser("keep", help="rent a box, set it up at a commit and keep it until its deadline")
    rental_options(kept, devbox.PURPOSE)
    kept.add_argument(
        "--cpu-bf16",
        action="store_true",
        help="for a box that runs the gpu lane: on vast, rent only a CPU with avx512_bf16, proven on the box, as run "
        "always does; a GCP G4's CPU has it",
    )
    work = commands.add_parser("exec", help="run a command on the kept box at a commit and copy its out/ back")
    work.add_argument("--run-dir", type=Path, required=True, help="the kept box's folder, with its rental.json")
    work.add_argument("--commit", default="HEAD", help="the commit to run the command on, HEAD by default")
    work.add_argument("--no-results", action="store_true", help="the operator's word that no earlier out/ matters")
    work.add_argument("--vastai", help=VASTAI_HELP)
    work.add_argument("--gcloud", help=GCLOUD_HELP)
    work.add_argument("words", nargs="+", metavar="COMMAND", help="the command and its arguments, after --")
    later = commands.add_parser("extend", help="move the kept box's deadline later, on its guard, then its record")
    later.add_argument("--hours", type=rental_hours, required=True, help="the hours the deadline moves later")
    later.add_argument("--max-usd", type=positive_finite, required=True, help="the box's new ceiling over its life")
    give = commands.add_parser("send", help="copy files of the run folder to the kept box, each proven by its SHA-256")
    give.add_argument("files", nargs="+", type=Path, metavar="FILE", help="a file inside the run folder")
    for kept in (later, give):
        kept.add_argument("--run-dir", type=Path, required=True, help="the kept box's folder, with its rental.json")
        kept.add_argument("--vastai", help=VASTAI_HELP)
        kept.add_argument("--gcloud", help=GCLOUD_HELP)
    down = commands.add_parser(
        "destroy", help="destroy the box a run left, or a kept box, after its label is read back"
    )
    down.add_argument("--run-dir", type=Path, required=True, help="the run's folder, with its rental.json")
    down.add_argument("--no-results", action="store_true", help="the operator's word that nothing needs keeping")
    down.add_argument("--vastai", help=VASTAI_HELP)
    down.add_argument("--gcloud", help=GCLOUD_HELP)
    over = commands.add_parser("attach", help="take over a started run whose operator process died, to its teardown")
    over.add_argument("--run-dir", type=Path, required=True, help="the run's folder, with its rental.json")
    over.add_argument("--vastai", help=VASTAI_HELP)
    over.add_argument("--gcloud", help=GCLOUD_HELP)
    args = parser.parse_args(argv)
    if (refused := provider_refusal(args)) is not None:
        parser.error(refused)
    if getattr(args, "provider", None) == "vast" and args.vastai is None:
        args.vastai = "vastai"
    return args


def provider_refusal(args: argparse.Namespace) -> str | None:
    """Why `run` or `keep` can't rent as asked on its provider: on vast, a --zone, a --machine or more than MAX_HOURS
    (`long_refusal`); on GCP, a vast-only flag, or what its machine can't give (`card_refusal`, `no_card_refusal`);
    None otherwise."""
    if getattr(args, "provider", None) is None:
        return None
    if args.provider == "vast":
        named = "--zone names GCP zones" if args.zone else "--machine names GCP machines"
        asked = bool(args.zone) or args.machine != MACHINE_TYPE
        return f"{named}; drop it or rent with --provider gcp" if asked else long_refusal(args)
    for name, why in GCP_REFUSALS.items():
        if getattr(args, name):
            return f"{why}; drop it or rent with --provider vast"
    return (card_refusal if MACHINES[args.machine].gpu is not None else no_card_refusal)(args)


def card_refusal(args: argparse.Namespace) -> str | None:
    """Why a G4 box can't serve as asked: more than one GPU, a GPU other than its card, or more than MAX_HOURS
    (`long_refusal`); None otherwise."""
    if args.gpus != 1:
        return f"a GCP box holds one {G4_GPU}; rent {args.gpus} GPUs with --provider vast"
    if args.gpu and set(args.gpu) != {G4_GPU}:
        return f"a GCP box's GPU is the {G4_GPU}, not {', '.join(args.gpu)}; rent it with --provider vast"
    return long_refusal(args)


def long_refusal(args: argparse.Namespace) -> str | None:
    """Why a box with a GPU can't run as long as asked: more than MAX_HOURS, which only a GCP machine with no GPU may
    exceed, up to MAX_CPU_HOURS (`any_rental_hours`); None otherwise."""
    if args.hours <= MAX_HOURS:
        return None
    longest = f"{MAX_HOURS:g}, the longest a box with a GPU runs"
    return f"--hours {args.hours:g} is more than {longest}; ask for {MAX_HOURS:g} or less"


def no_card_refusal(args: argparse.Namespace) -> str | None:
    """Why a GCP machine without a GPU can't serve as asked: the gpu lane, a GPU named or counted, or a profile, which
    runs NVIDIA's profilers; None otherwise."""
    machine = args.machine
    if args.command == "run":
        return f"the gpu lane needs a GPU and a {machine} has none; rent it with keep, or drop --machine"
    if args.gpu or args.gpus != 1:
        return f"a {machine} has no GPU; drop --gpu and --gpus, or drop --machine"
    if args.profile:
        return f"--profile runs NVIDIA's profilers and a {machine} has no GPU; drop --profile or --machine"
    return None
