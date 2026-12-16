"""Whether a CPU's family has avx512_bf16, by the CPU's name: the families of `cpu_families.toml`, each with its source
in Intel's or AMD's documentation. The offer rule (`pluralis.cli.rental`) reads a vast offer's `cpu_name` against
them for a box that runs the gpu lane; `pluralis.testing.lane_cpu` says why the lane needs the flag and checks the
box's own /proc/cpuinfo once it answers ssh.
"""

import re
import tomllib
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Final, cast

FLAG: Final = "avx512_bf16"
FAMILIES_FILE: Final = Path(__file__).with_name("cpu_families.toml")
# why: what a name loses before the table reads it, as vast writes "Xeon® Gold 6342 " and a box "Intel(R) Xeon(R)"
MARKS: Final = re.compile(r"\((?:r|tm)\)|[®™]")


@dataclass(frozen=True, slots=True, kw_only=True)
class CpuFamily:
    """One family of the table: its name, the pattern of the names it covers, whether its cores have FLAG, and where
    that is documented."""

    name: str
    pattern: re.Pattern[str]
    bf16: bool
    source: str


def plain(name: str) -> str:
    """A CPU name as the table reads it: lowercase, without the registered and trade mark signs, one space apart."""
    return " ".join(MARKS.sub(" ", name.casefold()).split())


@cache
def families() -> tuple[CpuFamily, ...]:
    """The table's families in its order, the first match deciding; an entry without a text name, pattern and source
    and a boolean `bf16` is refused by its place in the file."""
    raw: object = tomllib.loads(FAMILIES_FILE.read_text(encoding="utf-8")).get("family")
    entries = cast("list[object]", raw) if isinstance(raw, list) else []
    return tuple(_family(number, entry) for number, entry in enumerate(entries, start=1))


def _family(number: int, entry: object) -> CpuFamily:
    """The table's family `number`, counted from 1, from its entry."""
    fields = cast("dict[str, object]", entry) if isinstance(entry, dict) else {}
    name, pattern, bf16, source = (fields.get(key) for key in ("name", "pattern", "bf16", "source"))
    if not (isinstance(name, str) and isinstance(pattern, str) and isinstance(bf16, bool) and isinstance(source, str)):
        message = f"{FAMILIES_FILE.name} family {number} lacks a text name, pattern and source or a boolean bf16"
        raise TypeError(message)
    return CpuFamily(name=name, pattern=re.compile(pattern), bf16=bf16, source=source)


def family_of(cpu_name: str) -> CpuFamily | None:
    """The first family of the table whose pattern `cpu_name` matches, or None for a name no family covers."""
    name = plain(cpu_name)
    return next((family for family in families() if family.pattern.search(name)), None)


def has_bf16(cpu_name: str) -> bool | None:
    """Whether the family `cpu_name` names has FLAG, by the table; None for a name no family covers."""
    family = family_of(cpu_name)
    return None if family is None else family.bf16
