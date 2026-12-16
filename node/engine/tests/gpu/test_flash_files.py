"""LOAD-12 at a real stage's size, in the gpu lane's checkpoint step (`tools/check gpu --checkpoint-folder DIR`, DIR
holding V4 Flash 0731's files): the files the head stage of the cut [0, 14) reads, every tensor in them taken onto the
GPU through the loader's page-locked buffers, and each file's SHA-256 recomputed from its length prefix and header on
the disk and the bytes the GPU holds for its tensors, which must give its pin.

The loader holds each file to its pin from the bytes in its host buffers; this holds the GPU's copy of those bytes to
the same pin, end to end. A chunk copied to the wrong offset or into the wrong tensor, and a copy that read a buffer
before its read ended, would each leave the GPU's bytes off the pin under a load that passed, since the loader's
digest covers the bytes its buffers held once each read ended, not where a copy put them or what it took earlier. The
head's 15 files, 51.2 GB, hold the embedding and layers 0 to 13, and the card holds them whole.
"""

import gc
import hashlib
import json
import struct
from collections.abc import Collection, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from typing import Final

import pytest
import torch
from torch import Tensor

from pluralis.engine.plugins.checkpoint import PinnedFile, load_tensors, read_weight_map
from pluralis.engine.plugins.cpus import usable_cpus
from pluralis.engine.plugins.deepseek_v4 import checkpoints
from pluralis.engine.plugins.deepseek_v4.checkpoint_weights import stage_tensors, stored_tensors
from pluralis.engine.plugins.deepseek_v4.config import FLASH_0731, FLASH_0731_ID
from pluralis.engine.plugins.deepseek_v4.weights import weight_specs
from pluralis.engine.plugins.stage_files import stage_files
from pluralis.testing.stage_memory import FLASH_0731_CUT

pytestmark = pytest.mark.checkpoint(FLASH_0731_ID)

CUDA: Final = torch.device("cuda", 0)
# why: a safetensors file opens with the header's length in bytes, a little-endian u64
LENGTH_PREFIX: Final = struct.Struct("<Q")


def gpu_digest(folder: Path, pinned: PinnedFile, tensors: Mapping[str, Tensor]) -> str:
    """The SHA-256 of `pinned`'s length prefix and header as the disk holds them, then of its data region as the GPU
    holds it: each of the file's tensors' bytes from `tensors`, in the order its header's offsets lay them out, which
    tile the data region with no gap (LOAD-2)."""
    with (folder / pinned.name).open("rb") as handle:
        prefix = handle.read(LENGTH_PREFIX.size)
        header = handle.read(LENGTH_PREFIX.unpack(prefix)[0])
    entries = {name: entry for name, entry in json.loads(header).items() if name != "__metadata__"}
    digest = hashlib.sha256(prefix + header)
    for name in sorted(entries, key=lambda name: entries[name]["data_offsets"][0]):
        digest.update(tensors[name].reshape(-1).view(torch.uint8).cpu().numpy())
    return digest.hexdigest()


def gpu_digests(folder: Path, files: Sequence[PinnedFile], names: Collection[str]) -> dict[str, str]:
    """Each file's SHA-256 from its prefix and header on the disk and its tensors' bytes on the GPU once the loader has
    read `names`, every tensor the files hold, onto it, the files hashed side by side; the GPU's memory goes back to
    the driver before this returns, so a later test's stage process finds the card free. A refusal leaves it with the
    failure's frames, as for the checkpoint step's other loads."""
    loaded = load_tensors(folder, files, names, CUDA)
    with ThreadPoolExecutor(max_workers=max(1, usable_cpus() - 1)) as pool:
        digests = dict(zip(files, pool.map(partial(gpu_digest, folder, tensors=loaded.tensors), files), strict=True))
    del loaded
    gc.collect()
    torch.cuda.empty_cache()
    return {pinned.name: digest for pinned, digest in digests.items()}


@pytest.mark.assertion("LOAD-12")
def test_the_head_stages_files_hash_to_their_pins_from_the_bytes_the_gpu_holds(checkpoint_folder: Path):
    """Each of the head stage's 15 files, read onto the GPU with every tensor it holds taken, hashes to its pin from
    its header on the disk and the bytes its tensors hold on the GPU. A copy at the wrong offset, or a copy of a buffer
    whose read hadn't ended, would leave a tensor's bytes on the GPU off its file's pin, though the loader's own
    digests passed."""
    checkpoint = checkpoints.FLASH_0731
    weight_map = read_weight_map(checkpoint_folder, checkpoint)
    names = stored_tensors(weight_specs(FLASH_0731), stage_tensors(FLASH_0731, FLASH_0731_CUT[0], drafter=False))
    files = stage_files(checkpoint, weight_map, names)
    held = {name for name, file in weight_map.items() if file in {pinned.name for pinned in files}}
    assert gpu_digests(checkpoint_folder, files, held) == {pinned.name: pinned.sha256 for pinned in files}
