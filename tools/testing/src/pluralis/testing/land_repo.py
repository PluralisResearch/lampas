"""The local repository's side of `tools/land` (`pluralis.testing.land`): bounded child processes, the fetch, a
detached checkout of the pull request's head, the changed paths, the proof that the squash on the base branch is the
pull request's diff and nothing else, and the removal of the pull request's worktree and branch.

Every git call runs in the repository's top folder with `git -C`, so the operator's other checkouts are never touched;
nothing here forces a removal: a worktree goes with `git worktree remove`, which refuses one holding changes, only
when it holds no ignored file outside the folders the build and the gates regenerate, since git deletes ignored files
without a word; and a branch goes with `git branch -d`, run from the checkout of the pull request's head, so git itself
proves the branch's every commit sits inside the head that landed.
"""

import subprocess
import tempfile
import time
from collections.abc import Generator, Sequence
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from fnmatch import fnmatchcase
from pathlib import Path
from typing import Final

# units: seconds. A git call past GIT_BOUND_S has hung (a fetch over a stalled network is the slowest call it makes)
GIT_BOUND_S: Final = 300.0
# units: seconds. A bounded child is first looked at FIRST_LOOK_S after it starts, then at twice the last wait, at
# most every LAST_LOOK_S, so a git call of a few milliseconds is seen ending within about one millisecond
FIRST_LOOK_S: Final = 0.001
LAST_LOOK_S: Final = 0.05
# units: seconds. A child asked to stop gets STOP_GRACE_S before it is killed
STOP_GRACE_S: Final = 5.0
# why: the characters of a child's last words a line carries, so a refusal stays one line
WORDS: Final = 200
# why: the ignored folders and files of `.gitignore` that a build, a venv sync or a gate writes again, so a worktree
# holding only these loses nothing; any other ignored file (`out/` records, a `.env`) keeps the worktree
REGENERABLE: Final = (
    ".venv",
    "target",
    "dist",
    "*.egg-info",
    "__pycache__",
    ".pytest_cache",
    ".ruff_cache",
    ".hypothesis",
    ".import_linter_cache",
    ".coverage",
    ".coverage.*",
    "coverage.xml",
    "*.so",
    "*.pyd",
    ".DS_Store",
)
# why: the ignored paths a `kept:` line names before it says how many more
SHOWN: Final = 3


@dataclass(frozen=True, slots=True, kw_only=True)
class Ran:
    """A child's exit status, None when it ran past its bound and was killed, with its output and errors."""

    status: int | None
    out: str
    err: str

    @property
    def ok(self) -> bool:
        """Whether the child exited 0 within its bound."""
        return self.status == 0

    def words(self) -> str:
        """The child's last non-empty line of errors, else of output, cut to WORDS, as one line of a refusal, a byte
        that isn't UTF-8 written `\\xNN` so the line prints."""
        if self.status is None:
            return "it ran past its bound and was stopped"
        lines = [line.strip() for line in (self.err or self.out).splitlines() if line.strip()]
        last = (lines[-1] if lines else f"it exited {self.status} without a word")[:WORDS]
        return last.encode("utf-8", "backslashreplace").decode("utf-8")


def run(
    argv: Sequence[str],
    *,
    cwd: Path,
    bound_s: float,
    stdin: Path | None = None,
    log: Path | None = None,
    grace_s: float = STOP_GRACE_S,
) -> Ran:
    """Run `argv` in `cwd`, its input from `stdin` when given. Past `bound_s` it is asked to stop (SIGTERM) and
    killed `grace_s` later, so a command with a teardown gets to run it. Its output goes to `log` when given, and is
    then not kept in memory, since a lane's output runs to megabytes. Output is read as UTF-8 with each other byte
    kept as a lone surrogate, so a path git names comes back to git byte for byte."""
    with (
        tempfile.TemporaryFile() as out,
        tempfile.TemporaryFile() as err,
        (stdin or Path("/dev/null")).open("rb") as source,
        log.open("wb") if log else nullcontext(out) as sink,
    ):
        with subprocess.Popen(  # noqa: S603  # why: argv is this package's own list of git's, gh's and the box group's words
            argv, cwd=cwd, stdin=source, stdout=sink, stderr=err
        ) as child:
            if not _ended(child, bound_s):
                child.terminate()
                if not _ended(child, grace_s):
                    child.kill()
                child.wait()
                return Ran(status=None, out="", err="")
        out.seek(0)
        err.seek(0)
        return Ran(
            status=child.returncode,
            out=out.read().decode(errors="surrogateescape"),
            err=err.read().decode(errors="surrogateescape"),
        )


def _ended(child: subprocess.Popen[bytes], within_s: float) -> bool:
    """Whether `child` exits within `within_s`, looked at after waits doubling from FIRST_LOOK_S to LAST_LOOK_S."""
    end, wait = time.monotonic() + within_s, FIRST_LOOK_S
    while child.poll() is None and time.monotonic() < end:
        time.sleep(wait)
        wait = min(wait * 2, LAST_LOOK_S)
    return child.poll() is not None


def git(repo: Path, *args: str, bound_s: float = GIT_BOUND_S) -> Ran:
    """One git call in `repo`."""
    return run(["git", "-C", str(repo), *args], cwd=repo, bound_s=bound_s)


def fetch(repo: Path, base: str, number: int, head: str) -> str | None:
    """Fetch the base branch and the pull request's head from origin; None when `head` is then a commit here, else why
    not. The head comes by GitHub's `pull/N/head`, which outlives the branch's deletion after the merge."""
    for ref in (base, f"refs/pull/{number}/head"):
        fetched = git(repo, "fetch", "--quiet", "origin", ref)
        if not fetched.ok:
            return f"git fetch origin {ref} failed: {fetched.words()}"
    if not git(repo, "cat-file", "-e", f"{head}^{{commit}}").ok:
        return f"the head {head[:12]} is not in origin's pull/{number}/head"
    return None


@contextmanager
def head_tree(repo: Path, head: str) -> Generator[Path | str]:
    """A detached checkout of `head` in a new temporary folder, removed after, or why it couldn't be made. The lane
    selection reads its files, and `git branch -d` runs from it. It is this command's own, so its removal needs no
    proof; a removal git refuses still loses the folder with the temporary directory."""
    with tempfile.TemporaryDirectory(prefix="land-") as folder:
        tree = Path(folder) / "head"
        added = git(repo, "worktree", "add", "--quiet", "--detach", str(tree), head)
        if not added.ok:
            yield f"git worktree add failed: {added.words()}"
            return
        yield tree
        git(repo, "worktree", "remove", str(tree))


def merge_base(repo: Path, one: str, other: str) -> str:
    """The merge base of two commits, empty when they share none."""
    return git(repo, "merge-base", one, other).out.strip()


def changed_paths(repo: Path, base: str, head: str) -> list[str] | str:
    """The paths the merge-base diff of `head` against `base` changes, as git names them (`-z`), renames as a delete
    and an add, so a path moved out of a watched folder still counts; or why git couldn't list them, since an empty
    list would read as a change outside the review class."""
    since = merge_base(repo, base, head)
    if not since:
        return f"git finds no merge base of {base} and {head[:12]} here; fetch its whole history"
    listed = git(repo, "diff", "--name-only", "--no-renames", "-z", since, head)
    if not listed.ok:
        return f"git diff {since[:12]} {head[:12]} failed: {listed.words()}"
    return [path for path in listed.out.split("\0") if path]


def squash_differs(repo: Path, merged: str, head: str) -> str | None:
    """None when `merged` is one commit whose tree is exactly `head` merged onto its parent, the pull request's diff
    and nothing else; else why not."""
    parents = git(repo, "rev-list", "--parents", "-n", "1", merged).out.split()[1:]
    if len(parents) != 1:
        return f"{merged[:12]} has {len(parents)} parents, where a squash has one"
    parent = parents[0]
    merge = git(repo, "merge-tree", "--write-tree", f"--merge-base={merge_base(repo, parent, head)}", parent, head)
    if not merge.ok:
        return f"the head {head[:12]} doesn't merge cleanly onto {parent[:12]}"
    tree = merge.out.split("\n", 1)[0].strip()
    if tree != git(repo, "rev-parse", f"{merged}^{{tree}}").out.strip():
        return f"{merged[:12]}'s tree is not the head {head[:12]} merged onto {parent[:12]}"
    return None


def worktrees_on(repo: Path, branch: str) -> list[Path]:
    """The worktrees that have `branch` checked out, from `git worktree list --porcelain`."""
    listed = git(repo, "worktree", "list", "--porcelain", "-z").out.split("\0")
    found: list[Path] = []
    path: Path | None = None
    for field in listed:
        if field.startswith("worktree "):
            path = Path(field.removeprefix("worktree "))
        elif field == f"branch refs/heads/{branch}" and path is not None:
            found.append(path)
    return found


def _ignored_kept(worktree: Path) -> list[str] | str:
    """The ignored files and folders in `worktree` that `git worktree remove` would delete and nothing regenerates, as
    git lists them (a wholly ignored folder as `name/`); or why git couldn't list them."""
    listed = git(worktree, "ls-files", "--others", "--ignored", "--exclude-standard", "--directory", "-z")
    if not listed.ok:
        return f"git ls-files failed: {listed.words()}"
    return [
        path
        for path in listed.out.split("\0")
        if path and not any(fnmatchcase(part, name) for part in path.split("/") for name in REGENERABLE)
    ]


def _remove_worktree(repo: Path, worktree: Path) -> str:
    """Remove `worktree` unless it holds an ignored file nothing regenerates or git refuses; its line either way."""
    ignored = _ignored_kept(worktree)
    if isinstance(ignored, str) or ignored:
        held = ignored if isinstance(ignored, str) else ", ".join(ignored[:SHOWN])
        more = f" and {len(ignored) - SHOWN} more" if not isinstance(ignored, str) and len(ignored) > SHOWN else ""
        return (
            f"kept: worktree {worktree} holds ignored files git would delete ({held}{more}); move them, then remove it"
        )
    removed = git(repo, "worktree", "remove", str(worktree))
    if removed.ok:
        return f"cleanup: removed worktree {worktree}"
    return f"kept: worktree {worktree}: {removed.words()}; commit or move its changes, then remove it"


def clean_up(repo: Path, tree: Path, branch: str, head: str, *, here: Path) -> list[str]:
    """Remove the worktrees on `branch` and then the branch, when the branch's tip sits inside `head`, the head that
    landed; one line for each step taken or left, `kept: ...` for each left. A worktree that holds `here`, the folder
    this command runs in, holding changes or ignored files nothing regenerates, or locked, is left, and so is the
    branch while any worktree holds it."""
    tip = git(repo, "rev-parse", "--verify", "--quiet", f"refs/heads/{branch}").out.strip()
    if not tip:
        return [f"cleanup: no local branch {branch}"]
    if not git(repo, "merge-base", "--is-ancestor", tip, head).ok:
        return [f"kept: branch {branch} holds {tip[:12]}, which didn't land; compare it with {head[:12]} by hand"]
    lines: list[str] = []
    for worktree in worktrees_on(repo, branch):
        if here.resolve().is_relative_to(worktree.resolve()):
            lines.append(f"kept: worktree {worktree} is where tools/land runs; remove it with git worktree remove")
            continue
        lines.append(_remove_worktree(repo, worktree))
    if any(line.startswith("kept:") for line in lines):
        return [*lines, f"kept: branch {branch}, since a worktree still holds it"]
    deleted = git(tree, "branch", "-d", branch)
    lines.append(f"cleanup: deleted branch {branch}" if deleted.ok else f"kept: branch {branch}: {deleted.words()}")
    return lines
