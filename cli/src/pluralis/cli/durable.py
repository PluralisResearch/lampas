"""Flushing a file or a folder to the disk itself, so what the operator command wrote survives a crash or a power
loss: a record replaced whole (`replaced`), a rental's (`pluralis.cli.provision.write_record`) and a ring run's
among them, a new rental's folder, a new folder with every new folder above it (`made`), and a copy of a box's results
it proved whole (`pluralis.cli.rental.copy_problems`), before anything acts on them, a destroy above all.
"""

import fcntl
import os
import sys
from pathlib import Path


def synced(descriptor: int) -> None:
    """Flush the file or folder open at `descriptor` to the disk itself. macOS's fsync leaves the data in the drive's
    cache, so there it is F_FULLFSYNC, which flushes that cache too, and elsewhere fsync."""
    if sys.platform == "darwin":
        fcntl.fcntl(descriptor, fcntl.F_FULLFSYNC)
    else:
        os.fsync(descriptor)


def flushed(*paths: Path) -> None:
    """Flush each file or folder in `paths` to the disk itself, in order."""
    for path in paths:
        descriptor = os.open(path, os.O_RDONLY)
        try:
            synced(descriptor)
        finally:
            os.close(descriptor)


def made(folder: Path) -> Path:
    """`folder`, absolute, made with every folder above it that is missing, and the entry of each folder on its path
    flushed to the disk itself in the folder that holds it, from the root down, whether or not this call made it, so a
    power loss once this returns loses none of them. A folder that was there is flushed all the same, since a crash
    between an earlier command's mkdir and its flush leaves folders made, possibly several deep, whose entries the disk
    may not hold, and nothing on the disk says which. One flush a level, once for each folder a command makes."""
    folder.mkdir(parents=True, exist_ok=True)
    flushed(*reversed(folder.parents))
    return folder


def replaced(path: Path, text: str) -> None:
    """The file at `path` replaced whole by `text` and on the disk itself when this returns: the new bytes are written
    beside it and flushed before the rename that puts them in place, and the folder after it, so a crash or a power
    loss at any point leaves either the previous file or this one, never a file cut short."""
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        handle.write(text)
        handle.flush()
        synced(handle.fileno())
    temporary.replace(path)
    flushed(path.parent)
