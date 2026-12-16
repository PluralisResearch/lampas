"""The sampling a model's card recommends, which a ring serves a request that names none at: the temperature and
top-p of the revision's `generation_config.json`, the file Hugging Face's `generate` takes its defaults from, in the
profile's thousandths (`SamplingDefaults`). Each plugin reads its real models' cards here (`CARD_SAMPLING` in its
config module), since only it knows where each revision's files are; a value the file can't hold, such as V4's top-p
for agent turns, is the plugin's to give.
"""

from pathlib import Path
from typing import Final

import msgspec

from pluralis.contracts.profile import SamplingDefaults

# units: thousandths a unit, the profile's unit for a temperature and a top-p
MILLI: Final = 1000


class _Card(msgspec.Struct, frozen=True, kw_only=True):
    temperature: float
    top_p: float


def card_sampling(generation_file: Path, *, agentic_top_p: float | None = None) -> SamplingDefaults:
    """The sampling `generation_file`, a revision's `generation_config.json`, names: its temperature and its top-p,
    and for agent turns `agentic_top_p` where the card gives them their own, or else the same top-p. A file that names
    no temperature or no top-p is refused by msgspec's `ValidationError`, since the ring would otherwise serve a value
    the card never gave."""
    card = msgspec.json.decode(generation_file.read_bytes(), type=_Card)
    top_p_milli = round(card.top_p * MILLI)
    return SamplingDefaults(
        temperature_milli=round(card.temperature * MILLI),
        top_p_milli=top_p_milli,
        agentic_top_p_milli=top_p_milli if agentic_top_p is None else round(agentic_top_p * MILLI),
    )
