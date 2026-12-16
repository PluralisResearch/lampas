"""The verify frames of a session with rewinds, for the tests that hold a verify chunk's rows to the per-position loop
within the kernel gate, on the CPU's layers that route by token and on a GPU, and its kept rows to the same chunks with
other rejected drafts. A frame holds K + 1 positions from a rewind point, the sequence's tokens at the positions its
round keeps and another token at each it rejects, so a rejected write lands in state a later frame reads around."""

from typing import Final

# why: an accepted-draft count per round, so rewinds of every length cross the compression windows and, on the tiny
# model, the frames from position 60 on cross the indexer's rung at position 67
KEPT: Final = (2, 0, 1, 3, 5, 0, 4, 2, 1)
# why: the ring lane's shift for a rejected draft, which lands on another token of the tiny vocabulary
REJECTED_SHIFT: Final = 97


def rejected(token: int, vocab_size: int, shift: int = REJECTED_SHIFT) -> int:
    """Another token of the vocabulary, `shift` on from `token`, as a draft the verdict rejects."""
    return (token + shift) % vocab_size


def verify_frames(
    tokens: tuple[int, ...], draft_length: int, vocab_size: int, shift: int = REJECTED_SHIFT
) -> list[tuple[int, list[int]]]:
    """Each frame's first position and tokens, at K = `draft_length`, while a whole frame fits in `tokens`, each
    rejected draft the token `shift` on from the sequence's."""
    frames: list[tuple[int, list[int]]] = []
    start, round_number = 0, 0
    while start + draft_length + 1 <= len(tokens):
        kept = min(KEPT[round_number % len(KEPT)], draft_length) + 1
        frame = [
            tokens[p] if p < start + kept else rejected(tokens[p], vocab_size, shift)
            for p in range(start, start + draft_length + 1)
        ]
        frames.append((start, frame))
        start += kept
        round_number += 1
    return frames
