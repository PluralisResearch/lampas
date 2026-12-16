"""A checkpoint folder's `.partial`, the folder of each file's locks, opened only through descriptors: `.partial`
through the checkpoint folder's descriptor, never through a symlink, and a lock through `.partial`'s, never through a
symlink either, and used only as a file of one link. A link anyone planted there, symbolic or hard, makes the lock
unusable rather than written through, and a link that takes `.partial`'s name, or the folder's, after a fetch opened it
changes no file the fetch reads or writes, since every open after goes through the descriptor it holds.

Two locks guard a file, and the Hub's fetch (`pluralis.testing.fetch_worker`) holds both while it writes the file's
name: the lock of its bytes, `.partial/<SHA-256>.lock` (`file_lock`), and then the lock of its name,
`.partial/name-<SHA-256 of the name>.lock` (`name_lock`), which two pins that give one name other bytes share, as two
checkpoints' indexes do, and which the node's stage fetch takes too. So two writers of one name take turns, whatever
their bytes. Every holder takes the bytes' lock first, and holds the name's only to write the name, waiting on nothing
else meanwhile, so no two holders wait on each other. No fetch renames or removes a lock file.
"""

import contextlib
import errno
import fcntl
import hashlib
import os
from collections.abc import Generator
from contextlib import contextmanager
from typing import Final

PARTIAL: Final = ".partial"
LOCK_SUFFIX: Final = ".lock"


@contextmanager
def file_lock(sha256: str, folder: int) -> Generator[int]:
    """The lock of the file whose bytes have SHA-256 `sha256`, `.partial/<SHA-256>.lock` in the folder whose descriptor
    is `folder`, held exclusively until the block ends, which waits while another holder has it; the block gets
    `.partial`'s descriptor. The lock is freed when its descriptor closes, at the block's end or with the process."""
    with partial_folder(folder) as partial, partial_file(f"{sha256}{LOCK_SUFFIX}", partial) as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield partial


@contextmanager
def name_lock(name: str, partial: int) -> Generator[None]:
    """The lock of the name `name` in the checkpoint folder, `.partial/name-<SHA-256 of the name>.lock` in the
    `.partial` whose descriptor is `partial`, held exclusively until the block ends, which waits while another holder
    has it; the name is hashed, so any name makes one file name of fixed length in `.partial`. The lock is freed when
    its descriptor closes, at the block's end or with the process."""
    with partial_file(f"name-{hashlib.sha256(name.encode()).hexdigest()}{LOCK_SUFFIX}", partial) as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


@contextmanager
def partial_folder(folder: int) -> Generator[int]:
    """A descriptor of `.partial` in the folder whose descriptor is `folder`, made with mode 0700 when missing, so only
    the fetch's user may write into it, and closed when the block ends; a `.partial` that is a symlink is refused,
    since every file in it would then lie wherever the link points."""
    # boundary: the folder's disk; a .partial another task or fetch made first is opened as it is
    with contextlib.suppress(FileExistsError):
        os.mkdir(PARTIAL, 0o700, dir_fd=folder)
    fd = os.open(PARTIAL, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=folder)
    try:
        yield fd
    finally:
        os.close(fd)


@contextmanager
def partial_file(name: str, partial: int) -> Generator[int]:
    """A descriptor of the file `name` in the `.partial` whose descriptor is `partial`, open to read and write, made
    when missing, and closed, with any lock it holds, when the block ends. The file is opened through `partial`, so it
    is in the folder the fetch opened even when a link has since taken `.partial`'s name; a symlink in its place is
    refused, and so is a file of more than one link, a hard link to a file elsewhere (ELOOP), so no write reaches a
    file outside the folder through either."""
    fd = _created_or_opened(name, partial)
    try:
        if os.fstat(fd).st_nlink != 1:
            raise OSError(errno.ELOOP, os.strerror(errno.ELOOP))
        yield fd
    finally:
        os.close(fd)


def _created_or_opened(name: str, partial: int) -> int:
    """The file `name` in the directory whose descriptor is `partial`, made with O_EXCL, or opened as it is when
    another opener made it first, never through a symlink. A plain O_CREAT would not do: macOS fails one of two O_CREAT
    opens that make one name through a directory's descriptor at once with ENOENT, where it makes one of two O_EXCL
    opens and refuses the other with EEXIST."""
    flags = os.O_RDWR | os.O_NOFOLLOW
    try:  # boundary: the folder's disk; a file another task or fetch made first is opened as it is
        return os.open(name, flags | os.O_CREAT | os.O_EXCL, 0o644, dir_fd=partial)
    except FileExistsError:
        return os.open(name, flags, dir_fd=partial)
