"""The vendored delta rule kernels loaded in a fresh process for the box's GPU, alone at cuda:0 or at cuda:1 behind
another GPU, for QDEVICE-1, which writes what the kernels were built with to a file so a test can hold the two hosts to
the same candidates and pins.

Usage: python -m pluralis.testing.qwen_host --out FILE [--before a100|h100] [--again N]

The vendored files build some candidates from what a GPU reports when they import, and a rental holds one GPU, so
`--before` shows this process a host of two GPUs at the narrowest boundary the files and the loader read, which is
torch's device count and device properties and Triton's device properties. cuda:0 then reports a recorded A100's or
H100's name, capability and shared memory per block, and cuda:1 reports the box's own GPU. The process loads the
kernels for cuda:1, or for cuda:0 alone, and writes the shared memory per GPU the vendored files saw, the candidate
lists they built (the output kernel's tiles and warp counts, the vector cumsum's tiles) and each autotuned kernel's
configuration. Nothing launches, so no kernel runs on a GPU that isn't there. `--again N` then loads the kernels for
cuda:N in the same process, which refuses. Precedent: `pluralis.testing.qwen_rows`, QDETERMINISM-1's fresh process.
Left out: a stage process behind another GPU, since a stage computes on its GPU and the box has only the one it shows
at cuda:1.
"""

import argparse
import importlib
import json
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Final

import torch

from pluralis.engine.kernels import triton_gated_delta

# why: the vendored files' lists that hold the candidates they build from the GPU, `<module>.<name>`
CANDIDATE_LISTS: Final = ("chunk_o.BKV_LIST", "chunk_o.NUM_WARPS", "cumsum.BS_LIST")
SHOWN_GPUS: Final = 2


@dataclass(frozen=True, slots=True, kw_only=True)
class OtherGpu:
    """A GPU shown at cuda:0, with its name, its capability and the shared memory a block may opt into, in bytes."""

    name: str
    capability: tuple[int, int]
    shared_memory: int


# units: bytes of shared memory a block may opt into, NVIDIA's figures of 163 KiB for the A100 and 227 KiB for the
# H100, the values the vendored files' own table records for them
OTHER_GPUS: Final = {
    "a100": OtherGpu(name="NVIDIA A100-SXM4-80GB", capability=(8, 0), shared_memory=166_912),
    "h100": OtherGpu(name="NVIDIA H100 80GB HBM3", capability=(9, 0), shared_memory=232_448),
}


class NotShownError(LookupError):
    """A device query the shown host cannot answer, for a GPU it doesn't have or by a device it doesn't name."""

    def __init__(self, device: object) -> None:
        super().__init__(f"the shown host answers for cuda:0 and cuda:1 by index, not for {device!r}")


def show_behind(other: OtherGpu) -> None:
    """Show this process a host of two GPUs, `other` at cuda:0 and the box's own GPU at cuda:1, through torch's device
    count and properties and Triton's device properties, the queries the vendored files and the loader make."""
    cuda: Any = importlib.import_module("torch.cuda")
    triton_utils: Any = importlib.import_module("triton.runtime").driver.active.utils
    own = cuda.get_device_properties(0)
    own_triton: dict[str, Any] = dict(triton_utils.get_device_properties(0))
    shown = SimpleNamespace(name=other.name, major=other.capability[0], minor=other.capability[1])

    def index_of(device: object) -> int:
        match device:
            case None:
                return torch.cuda.current_device()
            case int() if device < SHOWN_GPUS:
                return device
            case _:
                raise NotShownError(device)

    def torch_properties(device: object = None) -> object:
        return own if index_of(device) else shown

    def triton_properties(device: object) -> dict[str, Any]:
        return own_triton if index_of(device) else own_triton | {"max_shared_mem": other.shared_memory}

    cuda.device_count = lambda: SHOWN_GPUS
    cuda.get_device_properties = torch_properties
    triton_utils.get_device_properties = triton_properties


def built(index: int) -> dict[str, object]:
    """The kernels loaded for cuda:`index`, with the shared memory per GPU the vendored files saw, the candidate lists
    they built and each autotuned kernel's configuration."""
    kernels = triton_gated_delta.load(torch.device("cuda", index))
    modules = {name: sys.modules[f"{triton_gated_delta.PACKAGE}.{name}"] for name in ("utils", "chunk_o", "cumsum")}
    candidates: dict[str, list[int]] = {}
    for listed in CANDIDATE_LISTS:
        module, name = listed.split(".")
        candidates[listed] = list(getattr(modules[module], name))
    shared_memory: list[int] = list(modules["utils"].get_all_max_shared_mem())
    return {
        "shared_memory": shared_memory,
        "candidates": candidates,
        "configs": {kernel: str(config) for kernel, config in kernels.configs.items()},
    }


def main(argv: Sequence[str]) -> int:
    """Load the kernels once on the host asked for and write what they were built with."""
    parser = argparse.ArgumentParser(description="The vendored delta rule kernels loaded behind another GPU or alone.")
    parser.add_argument("--out", type=Path, required=True, help="where the JSON record is written")
    parser.add_argument("--before", choices=sorted(OTHER_GPUS), help="the GPU shown at cuda:0 before the box's own")
    parser.add_argument("--again", type=int, help="a second GPU index to load for in the same process")
    args = parser.parse_args(argv)
    if args.before is not None:
        show_behind(OTHER_GPUS[args.before])
    args.out.write_text(json.dumps(built(0 if args.before is None else 1)), encoding="utf-8")
    if args.again is not None:
        triton_gated_delta.load(torch.device("cuda", args.again))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
