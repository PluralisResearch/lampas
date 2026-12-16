"""The gpu lane's facts step, which prints the commit under test and records the device and toolchain.

Usage: python tools/runner/gpu_facts.py --out out/gpu-facts.json

Run from the repository root by `tools/check gpu`. It prints `GPU COMMIT <hash>` for the commit that
`git rev-parse HEAD` names, but only when the working tree is that commit, which means `git status --porcelain` prints
nothing. Gitignored files such as `out/` and the environment do not count, so the line always names code that ran. A
tree with changes, or no git, prints no such line and exits 1, which fails the lane. Either way it writes the facts as
JSON to `--out`: the commit and whether the tree was clean, torch and the CUDA version it was built for, the
architectures it carries, each device's name, capability and memory, the driver's version from nvidia-smi, the versions
of the CUDA toolchain's packages (tilelang, apache-tvm-ffi, triton, fast_hadamard_transform; null where one is not
installed). The operator command copies the file off the rented box with the lane's result.
"""

import argparse
import json
import platform
import shutil
import subprocess
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import torch

COMMIT_LINE = "GPU COMMIT"
TOOLCHAIN = ("tilelang", "apache-tvm-ffi", "triton", "fast_hadamard_transform")
NVIDIA_SMI_QUERY = ("--query-gpu=name,driver_version,memory.total", "--format=csv,noheader")


def git_state(root: Path) -> tuple[str | None, bool]:
    """The commit at HEAD and whether the working tree is exactly that commit; (None, False) without git or commit."""
    git = shutil.which("git")
    if git is None:
        return None, False
    head = subprocess.run((git, "rev-parse", "HEAD"), cwd=root, capture_output=True, text=True, check=False)
    status = subprocess.run((git, "status", "--porcelain"), cwd=root, capture_output=True, text=True, check=False)
    if head.returncode != 0 or status.returncode != 0:
        return None, False
    return head.stdout.strip(), not status.stdout.strip()


def package_version(name: str) -> str | None:
    """The installed version of a distribution, or None when it is not installed."""
    try:  # boundary: a distribution that is not installed is an enumerated fact here, recorded as null
        return version(name)
    except PackageNotFoundError:
        return None


def devices() -> list[dict[str, object]]:
    """Each CUDA device that torch sees, with its name, capability and memory in bytes."""
    if not torch.cuda.is_available():
        return []
    found: list[dict[str, object]] = []
    for index in range(torch.cuda.device_count()):
        properties = torch.cuda.get_device_properties(index)
        found.append(
            {
                "index": index,
                "name": properties.name,
                "capability": list(torch.cuda.get_device_capability(index)),
                "memory_bytes": properties.total_memory,
            }
        )
    return found


def driver() -> list[str]:
    """nvidia-smi's line for each GPU (name, driver version, memory), or nothing where nvidia-smi is not installed."""
    smi = shutil.which("nvidia-smi")
    if smi is None:
        return []
    completed = subprocess.run((smi, *NVIDIA_SMI_QUERY), capture_output=True, text=True, check=False)
    return completed.stdout.strip().splitlines() if completed.returncode == 0 else []


def main(argv: list[str]) -> int:
    """Print the commit line when the tree is a commit, write the facts, and return 0 only for a clean tree."""
    parser = argparse.ArgumentParser(description="Print GPU COMMIT and record the gpu lane's facts.")
    parser.add_argument("--out", type=Path, required=True, help="where the facts are written as JSON")
    args = parser.parse_args(argv)
    commit, clean = git_state(Path.cwd())
    facts = {
        "commit": commit,
        "clean": clean,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "arch_list": torch.cuda.get_arch_list() if torch.cuda.is_available() else [],
        "devices": devices(),
        "nvidia_smi": driver(),
        "packages": {name: package_version(name) for name in TOOLCHAIN},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(facts, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(facts, indent=2))
    if commit is None or not clean:
        print(f"the tree is not a commit (HEAD {commit}, clean {clean}), so no {COMMIT_LINE} line names it")
        return 1
    print(f"{COMMIT_LINE} {commit}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
