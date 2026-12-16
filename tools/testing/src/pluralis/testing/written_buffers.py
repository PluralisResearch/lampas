"""A SHA-256 that writes into each buffer it hashes, just after reading it, for the checkpoint loader's tests of what
its digest covers. The write stands in for a memory cell that loses its bit, or a device's copy into a page-locked
buffer given back too soon, neither of which a test can make happen on sound hardware."""

import hashlib
from collections.abc import Buffer

import pytest


def flip_after_hashing(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """From here on, each SHA-256 that `hashlib.sha256` makes flips the lowest bit of the first byte of every writable
    buffer it is handed, once it has read it, and appends the buffer's length to the list returned. The bytes a load
    hashes as `bytes` (a file's length prefix and header, an index, the weights digest's input) are read-only and
    never written, so the list holds one length per data chunk the load hashed, and stays empty if the loader stops
    hashing through `hashlib.sha256` or hashes copies of its buffers."""
    sha256 = hashlib.sha256
    written: list[int] = []

    class Digest:
        def __init__(self, data: Buffer = b"", /) -> None:
            self._digest = sha256(data)

        def update(self, data: Buffer, /) -> None:
            self._digest.update(data)
            view = memoryview(data).cast("B")
            if not view.readonly and view.nbytes:
                view[0] ^= 0x01
                written.append(view.nbytes)

        def hexdigest(self) -> str:
            return self._digest.hexdigest()

    monkeypatch.setattr(hashlib, "sha256", Digest)
    return written
