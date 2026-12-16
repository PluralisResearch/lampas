"""The table ANS's shared tables, lane rule and stream heads on the CPU (ACODEC-6): what both ends of a hop build from
the same cut's spectrum, and what a receiver checks before it decodes.
"""

import struct
from typing import Final

import pytest
import torch

from pluralis.engine.frames.table_ans import (
    CLASSES,
    ESC,
    ESCAPES,
    HEAD_BYTES,
    MAGIC,
    PREC,
    SYMBOLS,
    K,
    Mode,
    TableAnsMismatchError,
    coding_order,
    lanes,
    spectrum_tables,
    stream_mode,
)

# units: channels, V4 Pro 0813's width (4 hyper-connection copies of 7,168)
D: Final = 28_672
TOTAL: Final = 1 << PREC


def spectrum() -> torch.Tensor:
    """A decaying spectrum at V4 Pro 0813's width, its entries out of order as a fit may store them."""
    values = 2 * (0.5 * torch.exp(-torch.arange(D, dtype=torch.float64) / (D / 8))) ** 2
    return values[torch.randperm(D, generator=torch.Generator().manual_seed(0))]


@pytest.mark.unit
@pytest.mark.assertion("ACODEC-6")
@pytest.mark.parametrize("step", [1.0, 0.15])
def test_shared_tables_are_distributions_the_coder_can_take(step):
    """Every class's 32 frequencies are at least 1, so any symbol codes, at most 2**12 - 1, which the coder's
    renormalisation can take, and sum to 2**12; the calmest class gives 0 the most. A table that drops a symbol, sums
    elsewhere or sorts the classes backwards fails it."""
    tables = spectrum_tables(spectrum(), step)
    frequencies = tables.frequencies
    assert frequencies.shape == (CLASSES, SYMBOLS)
    assert bool((frequencies >= 1).all())
    assert bool((frequencies <= TOTAL - 1).all())
    assert torch.equal(frequencies.sum(1), torch.full((CLASSES,), TOTAL, dtype=torch.int64))
    assert int(frequencies[0, K]) == int(frequencies[:, K].max())
    assert int(frequencies[0, K]) > int(frequencies[-1, K])
    assert tables.escape_frequencies.shape == (ESCAPES,)
    assert int(tables.escape_frequencies.sum()) == TOTAL
    assert int(frequencies[-1, ESC]) >= int(frequencies[0, ESC])


@pytest.mark.unit
@pytest.mark.assertion("ACODEC-6")
def test_both_ends_build_the_same_tables_and_another_step_another_digest():
    """The same spectrum and step give the same frequencies and digest twice, as a hop's two stages build them from
    one state file, and another step gives another digest, so a receiver at another step refuses the stream."""
    first, again = spectrum_tables(spectrum(), 1.0), spectrum_tables(spectrum(), 1.0)
    assert torch.equal(first.frequencies, again.frequencies)
    assert torch.equal(first.escape_frequencies, again.escape_frequencies)
    assert first.digest == again.digest
    assert spectrum_tables(spectrum(), 0.15).digest != first.digest


@pytest.mark.unit
@pytest.mark.assertion("ACODEC-6")
def test_the_coding_order_takes_the_calmest_channels_first():
    """The coding order sorts the spectrum ascending, ties in place, so class 0 holds the smallest entries."""
    values = spectrum()
    order = coding_order(values)
    assert bool((values[order][1:] >= values[order][:-1]).all())
    tied = torch.tensor([2.0, 1.0, 1.0, 0.5])
    assert coding_order(tied).tolist() == [3, 1, 2, 0]


@pytest.mark.unit
@pytest.mark.assertion("ACODEC-6")
@pytest.mark.parametrize(("rows", "expected"), [(1, 128), (6, 128), (8, 128), (32, 32), (64, 16), (128, 8), (1024, 8)])
def test_a_row_takes_1024_over_rows_lanes_within_8_and_128(rows, expected):
    """Both ends take a frame's lanes from its row count alone; a rule that read anything else would split a frame
    into lanes its receiver doesn't look for."""
    assert lanes(rows) == expected


def head(magic: int, mode: int, digest: int) -> bytes:
    return struct.pack("<HHH", magic, mode, digest)


@pytest.mark.unit
@pytest.mark.assertion("ACODEC-6")
def test_a_receiver_reads_the_mode_and_refuses_a_stream_it_cant_decode():
    """A head of the receiver's digest gives its mode; another magic, an unknown mode or other shared tables are
    refused, so a frame of another coder or step never decodes into wrong rows; a raw stream needs no tables."""
    digest = spectrum_tables(spectrum(), 1.0).digest
    assert stream_mode(head(MAGIC, Mode.SHARED, digest), digest) is Mode.SHARED
    assert stream_mode(head(MAGIC, Mode.OWN, digest), digest) is Mode.OWN
    assert stream_mode(head(MAGIC, Mode.RAW, digest ^ 1), digest) is Mode.RAW
    wrong = (
        head(MAGIC ^ 1, Mode.SHARED, digest),
        head(MAGIC, len(Mode), digest),
        head(MAGIC, Mode.OWN, digest ^ 1),
        b"\x00" * (HEAD_BYTES - 1),
    )
    for refused in wrong:
        with pytest.raises(TableAnsMismatchError, match="stream"):
            stream_mode(refused, digest)
