"""The files a ring's stages leave in their records, and a stage process that never started: its stderr (STDERR_FILE),
which a failed start carries (`StageStartError`), the bound on its stop (STOP_TIMEOUT_S), its box's samples
(SAMPLES_FILE, `pluralis.testing.box_samples`) and the tail's served endpoint (ENDPOINT_FILE,
`pluralis.testing.serve`).
"""

from pathlib import Path
from typing import Final

ENDPOINT_FILE: Final = "endpoint.json"

# why: a stopping stage closes its two links, each close bounded at 9 s by the bridge
STOP_TIMEOUT_S: Final = 30.0

STDERR_FILE: Final = "stderr.txt"


class StageStartError(RuntimeError):
    """A stage process that exited or fell silent before its ready line."""

    def __init__(self, record_dir: Path, why: str) -> None:
        stderr = (record_dir / STDERR_FILE).read_text(encoding="utf-8", errors="replace")
        super().__init__(f"the stage process {why}; its stderr:\n{stderr}")


SAMPLES_FILE: Final = "box-samples.jsonl"
