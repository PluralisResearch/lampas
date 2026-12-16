"""The file adapter of `ManifestSource` reads the epoch manifest an operator writes, from a path.

Precedent: the kubelet, which runs static pods from manifest files on disk beside the pods its API-server source sends.
Here the file adapter comes first, and a daemon-fed adapter follows once the daemon exists. The bytes are the
manifest's canonical JSON, the form the server will sign, and the contracts' decoder parses them. Left out: watching
the file for a new epoch, since a stage serves one epoch and a heal is a new manifest for a new process.
"""

from pathlib import Path

from pluralis.contracts.limits import MAX_DOCUMENT_BYTES
from pluralis.contracts.manifest import EpochManifest, decode_manifest


class FileManifestSource:
    """The manifest in the file at `path`."""

    def __init__(self, path: Path) -> None:
        self._path = path

    def read(self) -> EpochManifest:
        """Decode the file's bytes; at most one byte past the document bound is read, so an oversized file is refused
        as `manifest_invalid` without being read whole."""
        with self._path.open("rb") as file:
            data = file.read(MAX_DOCUMENT_BYTES + 1)
        return decode_manifest(data)
