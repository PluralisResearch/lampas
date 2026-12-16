"""The CPUs a process may use, which a container's quota can hold below the cores its affinity allows.

Precedent: Go's runtime (from 1.25) and the JDK's container support, which both cap a process's CPU count by the CPU
quota of its cgroup and of each cgroup above it, rounded up to whole CPUs, and find the process's cgroup folder by
translating its cgroup path (`/proc/self/cgroup`) through the root and mount point of the cgroup2 mount
(`/proc/self/mountinfo`), so a container that mounts only its own subtree still shows its quota. Python's
`os.process_cpu_count` (3.13) reads the affinity alone. Left out: cgroup v1's `cpu.cfs_quota_us`, and a mount point
with an escaped space in it, either of which leaves the affinity uncapped.
"""

import os
import sys
from collections.abc import Iterator
from pathlib import Path, PurePosixPath
from typing import Final

_PROC_SELF: Final = Path("/proc/self")
# why: cgroup v2's line in /proc/self/cgroup is `0::<path>`, and its mount's type in mountinfo is `cgroup2`
_CGROUP_V2_LINE: Final = "0::"
_CGROUP_V2_TYPE: Final = "cgroup2"
# why: mountinfo's fields are the mount id, parent id, device, root, mount point, options, optional fields ended by
# `-`, then the type
_ROOT_FIELD: Final = 3
_MOUNT_FIELD: Final = 4
_OPTIONAL_END: Final = "-"
# why: `cpu.max` holds a cgroup's quota and period in microseconds, or `max` for none
_NO_QUOTA: Final = "max"


def usable_cpus(proc: Path = _PROC_SELF) -> int:
    """The CPUs this process may use: those its affinity allows (its CPU count off Linux), capped by the CPU quota of
    its cgroup v2 and of each cgroup above it the mount shows, a quota rounded up to whole CPUs, and at least 1. `proc`
    is the process's own folder of /proc."""
    cpus = len(os.sched_getaffinity(0)) if sys.platform == "linux" else os.cpu_count() or 1
    return max(1, min((cpus, *_cpu_quotas(proc))))


def _cpu_quotas(proc: Path) -> Iterator[int]:
    """The quota, in whole CPUs rounded up, of each cgroup from this process's own up to a mount's root that sets one,
    through every cgroup2 mount whose root holds the process's cgroup, since one mount can show only the leaf and
    another the cgroups above it; none when no mount holds it or there is no cgroup v2."""
    lines = _lines(proc / "cgroup")
    membership = next((line.removeprefix(_CGROUP_V2_LINE) for line in lines if line.startswith(_CGROUP_V2_LINE)), None)
    if membership is None:
        return
    path = PurePosixPath(membership)
    for mount in (fields for fields in map(str.split, _lines(proc / "mountinfo")) if _is_cgroup2(fields)):
        if path.is_relative_to(mount[_ROOT_FIELD]):
            yield from _quotas_under(Path(mount[_MOUNT_FIELD]), path.relative_to(mount[_ROOT_FIELD]))


def _quotas_under(point: Path, relative: PurePosixPath) -> Iterator[int]:
    """The quotas of the cgroup at `relative` under the mount at `point` and of each cgroup above it up to `point`."""
    folder = point / relative
    for level in (folder, *folder.parents):
        if not level.is_relative_to(point):
            return
        limit = level / "cpu.max"
        if limit.is_file():
            quota, period = limit.read_text().split()
            if quota != _NO_QUOTA:
                yield -(-int(quota) // int(period))


def _is_cgroup2(fields: list[str]) -> bool:
    return _OPTIONAL_END in fields and fields[fields.index(_OPTIONAL_END) + 1 :][:1] == [_CGROUP_V2_TYPE]


def _lines(path: Path) -> list[str]:
    return path.read_text().splitlines() if path.is_file() else []
