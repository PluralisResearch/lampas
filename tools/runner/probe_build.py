"""The static probe's build, which the netns lane runs, and its key, the name of the artifact main's nightly keeps.

The build is one cargo command, the release probe for the target CARGO_BUILD_TARGET names; the netns job sets it to
x86_64-unknown-linux-musl, so a fresh box runs the binary as it is, and the lane's build step runs the command with
the job's environment and nothing added. The key is the SHA-256 of what git lists for every file the build reads at
HEAD, each file's mode, blob id and path: the transport's build inputs (`gate.BRIDGE`: its sources, every Cargo
manifest and lock, the toolchain pin and cargo's configuration), this file, which holds the command, and the workflow
that runs it, which sets the target and installs musl's C compiler. Two checkouts share a key only when every file
their builds read is the same, so the key follows content, not the commit. Placement computes the key from its own
checkout and runs only the artifact of that name that a nightly run on main kept.

Usage: probe_build.py key
Run from the repository root. Prints the key, 64 hex digits. Exit 0, or 64 on a usage error.
"""

import hashlib
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

from gate import BRIDGE, MANIFEST

USAGE_ERROR = 64
BUILD = ("cargo", "build", *MANIFEST, "--release", "--locked", "--package", "pluralis-transport", "--bin", "probe")
# why: every file the build reads, as git pathspecs: the transport's build inputs, the command's file and the workflow
INPUTS = (*BRIDGE, "tools/runner/probe_build.py", ".github/workflows/rust.yml")


def key(root: Path) -> str:
    """The build key of HEAD in the repository at `root`: the SHA-256 of `git diff-tree`'s raw listing of every file of
    INPUTS against the empty tree, which gives each file's mode, full blob id and path; `git ls-tree` would list the
    same but refuses the glob pathspecs BRIDGE uses."""
    empty = _git(root, ["hash-object", "-t", "tree", "--stdin"]).decode().strip()
    listed = ["diff-tree", "-r", "-z", "--no-renames", "--raw", "--no-abbrev", empty, "HEAD", "--", *INPUTS]
    return hashlib.sha256(_git(root, listed)).hexdigest()


def _git(root: Path, arguments: Sequence[str]) -> bytes:
    return subprocess.run(["git", *arguments], cwd=root, input=b"", capture_output=True, check=True).stdout


def main(argv: Sequence[str]) -> int:
    """Print the build key of the repository in the current folder."""
    if list(argv) != ["key"]:
        print("usage: probe_build.py key", file=sys.stderr)
        return USAGE_ERROR
    print(key(Path.cwd()))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
