"""The fused routed experts' CUDA extension (`fused_experts`) builds only in a folder no other local user can write
(LEVER-2). torch reads the sources it compiles and loads the library it built from its build folder,
`TORCH_EXTENSIONS_DIR`'s when the process has one, so an entry there another account can write is code that account can
run in the engine."""

import contextlib
import os
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Final

import pytest

from pluralis.engine.kernels import fused_experts, routed_experts_checks
from pluralis.engine.kernels.binding import KernelMismatchError

REFUSED: Final = "can be replaced by another user|is not this user's alone|can't be read whole"
PRIVATE, SHARED, STICKY, GROUP_WRITABLE = 0o700, 0o777, 0o1777, 0o775
LIBRARY: Final = "fused_experts.so"


def nothing(_folder: Path) -> None:
    """Leave the build folder as torch made it."""


def writable_library(folder: Path) -> None:
    """A built library its group can write, as an earlier build under a loose umask leaves it."""
    (folder / LIBRARY).write_bytes(b"\0")
    os.chmod(folder / LIBRARY, 0o664)  # noqa: S103  # why: the loose mode is the defect the check must refuse


def unlistable(folder: Path) -> None:
    """A build folder its owner can enter and write but not list, as another user's 0733 folder is to the stage."""
    os.chmod(folder, 0o300)


def linked_library(folder: Path) -> None:
    """A library that is a link to a file outside the folder, where its owner's checks don't reach."""
    target = folder.parent.parent / "elsewhere.so"
    target.write_bytes(b"\0")
    (folder / LIBRARY).symlink_to(target)


@pytest.fixture
def shared(tmp_path: Path) -> Iterator[Path]:
    """A folder for TORCH_EXTENSIONS_DIR to sit in, its tree made listable and private again after the test, since
    pytest lists the folders it removes."""
    folder = tmp_path / "shared"
    (folder / "extensions").mkdir(parents=True)
    yield folder
    for path in (folder, *(entry for entry in folder.rglob("*") if entry.is_dir() and not entry.is_symlink())):
        os.chmod(path, PRIVATE)


@pytest.mark.unit
@pytest.mark.assertion("LEVER-2")
@pytest.mark.parametrize(
    ("folder_mode", "parent_mode", "plant", "expectation"),
    [
        pytest.param(PRIVATE, 0o755, nothing, contextlib.nullcontext(), id="private"),
        pytest.param(PRIVATE, STICKY, nothing, contextlib.nullcontext(), id="under-a-sticky-shared-folder"),
        pytest.param(GROUP_WRITABLE, 0o755, nothing, pytest.raises(KernelMismatchError, match=REFUSED), id="group"),
        pytest.param(PRIVATE, SHARED, nothing, pytest.raises(KernelMismatchError, match=REFUSED), id="under-shared"),
        pytest.param(PRIVATE, 0o755, writable_library, pytest.raises(KernelMismatchError, match=REFUSED), id="file"),
        pytest.param(PRIVATE, 0o755, linked_library, pytest.raises(KernelMismatchError, match=REFUSED), id="link"),
        pytest.param(PRIVATE, 0o755, unlistable, pytest.raises(KernelMismatchError, match=REFUSED), id="unlistable"),
    ],
)
def test_the_extension_builds_only_in_a_folder_no_other_user_can_write(
    shared: Path,
    monkeypatch: pytest.MonkeyPatch,
    folder_mode: int,
    parent_mode: int,
    plant: Callable[[Path], None],
    expectation: contextlib.AbstractContextManager[object],
) -> None:
    """The build folder torch resolves from `TORCH_EXTENSIONS_DIR` is refused when its group can write it, a folder
    above it lets anyone replace it, a file in it is writable by its group, an entry in it is a link, or it can't be
    listed; it is taken when private or under a sticky shared folder such as /tmp. A check of torch's default cache
    alone would pass a shared override, a check of folders alone a writable library, and a walk that skips what it
    can't list an unlistable folder another user made."""
    extensions = shared / "extensions"
    os.chmod(extensions, folder_mode)
    monkeypatch.setenv("TORCH_EXTENSIONS_DIR", str(extensions))
    folder = routed_experts_checks.build_folder(fused_experts.EXTENSION)
    plant(folder)
    os.chmod(shared, parent_mode)
    with expectation:
        routed_experts_checks.check_build_folder(folder)
