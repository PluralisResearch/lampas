"""The records this release publishes, each pinned under the name a user types, kept apart from their fetch
(`published`) so the help can name one without importing a provider.
"""

from typing import Final, NamedTuple


class Pin(NamedTuple):
    """A published record's pin: the SHA-256 of its bytes and their count."""

    sha256: str
    size: int


# why: each published record by the name a user types, the model's name without organisation or date, as stored at
# `results/<sha256>` in the public store; a record stays pinned only while its labels are the ones the current label
# rule gives its run's own records (`rejudge`), since a rerun's rate is judged against its validations alone (`judge`)
PUBLISHED: Final[dict[str, Pin]] = {
    "deepseek-v4-flash": Pin("648560b7750cb65b6352c743692a5764ee45ab24137b7ced577ee1d7c99c7bd2", 221_816),
    "deepseek-v4-pro": Pin("4768de6d78743b9910a65fd70fa0d5eff7d8a6d713b70baee602f9bb58605d26", 225_022),
    "mimo-v2.6-pro-rl": Pin("0f5ffd6bb90d3a6124e5febb9fa7f073a565f99327e0efabdf87475c6679f62a", 233_803),
}
