"""The check that keeps each product CUDA extension's build folder one no other local user can write (`fused_experts`,
`expert_gate`, `group_quant` and the others that call `check_build_folder`), which runs before any build and without a
GPU, so the unit lane holds it.
"""

import os
import stat
from pathlib import Path
from typing import Final

from torch.utils import cpp_extension

from pluralis.engine.kernels.binding import KernelMismatchError

# why: the mode bits that let a folder's group or other users add, rename or remove its entries
SHARED_WRITE: Final = stat.S_IWGRP | stat.S_IWOTH
ROOT_USER: Final = 0


def build_folder(extension: str) -> Path:
    """The folder torch builds and loads the extension named `extension` in, as `load_inline` resolves it: under the
    process's `TORCH_EXTENSIONS_DIR` when it is set and torch's cache in the user's home otherwise, made when
    missing."""
    # why: torch resolves the folder in this private function, the one `load_inline` calls, so the check reads the
    # folder the build will use, whichever of the two places torch takes it from
    return Path(cpp_extension._get_build_directory(extension, verbose=False))


def check_build_folder(folder: Path) -> None:
    """Refuse, as `KernelMismatchError`, an extension build folder unless this process's user owns it and every folder
    and file under it, none of them writable by the group or others and none a symbolic link, the folder can be read
    whole, and every folder above it is owned by this user or root and writable by no one else unless sticky, as a
    shared temporary folder is. torch reads the sources it compiles and the library it loads from the folder, so each
    entry is one another user could otherwise replace. The folder itself is checked before it is read, and a part of
    it that can't be listed is refused, since its entries would go unchecked."""
    user = os.getuid()
    _check_entry(folder, user)
    for root, folders, files in folder.walk(on_error=_unlisted):
        for name in (*folders, *files):
            _check_entry(root / name, user)
    for above in folder.parents:
        found = above.stat()
        if found.st_uid not in {user, ROOT_USER} or (
            found.st_mode & SHARED_WRITE and not found.st_mode & stat.S_ISVTX
        ):
            detail = f"{above}, above torch's extension folder, can be replaced by another user ({oct(found.st_mode)})"
            raise KernelMismatchError(detail)


def _check_entry(entry: Path, user: int) -> None:
    """Refuse an entry of the build folder that is a link, belongs to another user or is writable by its group or
    others."""
    found = entry.lstat()
    if stat.S_ISLNK(found.st_mode) or found.st_uid != user or found.st_mode & SHARED_WRITE:
        owner, mode = found.st_uid, oct(found.st_mode)
        detail = f"{entry} in torch's extension folder is not this user's alone (owner {owner}, mode {mode})"
        raise KernelMismatchError(detail)


def _unlisted(error: OSError) -> None:
    """Refuse a folder of the build folder that can't be listed, whose entries the check would otherwise skip."""
    detail = f"torch's extension folder can't be read whole: {error}"
    raise KernelMismatchError(detail) from error
