"""LOAD-1 on the GPU, through the loader's page-locked buffers: a byte written into a buffer after its read never
reaches the device under a digest that matched. On a GPU the guarantee also needs each copy to have read its buffer by
the time it returns, which the unit lane can't show, since a copy into a CPU tensor is a host memcpy. A spin kernel
queued on the device's stream before the load holds back a copy that returns early, so the digest's write lands
before that copy reads its buffer."""

import hashlib
from pathlib import Path
from typing import Final

import pytest
import torch
from safetensors.torch import save_file

from pluralis.engine.plugins.checkpoint import PinnedFile, load_tensors
from pluralis.testing.written_buffers import flip_after_hashing

CUDA: Final = torch.device("cuda", 0)
NAME: Final = "model.safetensors"
# units: GPU clock cycles, tens of milliseconds on the cards the lane rents, against microseconds of host work between
# a chunk's copy and its hash. why: torch's own stream tests hold a stream back with this spin kernel; no public call
# does it
SPIN_CYCLES: Final = 10**8


@pytest.mark.assertion("LOAD-1")
def test_a_byte_written_into_a_page_locked_buffer_after_its_hash_never_reaches_the_gpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """With the device's stream held back by a spin kernel, a 1 KiB tensor read onto the GPU in four 256-byte chunks,
    through a SHA-256 that flips a bit of each page-locked buffer just after reading it, comes back as stored, and the
    write happened at each of the four chunks. A load that hashed a chunk before copying it, or whose copy returned
    before reading its buffer (a `non_blocking` copy with no wait before the hash), would hand the GPU the written
    byte, or a later chunk's bytes, under a digest that matched the pin."""
    stored = torch.arange(256, dtype=torch.uint8).repeat(4)
    save_file({"w": stored}, tmp_path / NAME)
    data = (tmp_path / NAME).read_bytes()
    pinned = PinnedFile(name=NAME, size_bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
    written = flip_after_hashing(monkeypatch)
    torch.cuda._sleep(SPIN_CYCLES)
    loaded = load_tensors(tmp_path, [pinned], ["w"], CUDA, chunk_bytes=256)
    assert (loaded.tensors["w"].cpu().tolist(), written) == (stored.tolist(), [256, 256, 256, 256])
