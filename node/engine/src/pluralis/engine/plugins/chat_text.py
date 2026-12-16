"""A model's tokenizer, the half of its chat text that turns a rendered prompt into token ids and token ids into text.

Precedent: the tokenizers library over the revision's `tokenizer.json`, as transformers' fast tokenizers and vLLM run
it, encoding the rendered prompt whole with no special token added, since the chat template writes its own (vLLM's V4
adapter, `vllm/tokenizers/deepseek_v4.py`, encodes with `add_special_tokens=False`). A real checkpoint's tokenizer is
read once from the checkpoint folder and held to its pin before it is parsed, so the bytes parsed are the bytes
checked, and a missing or changed file is refused by name (`CheckpointFault`) when the chat text is made, before the
node serves. A toy configuration has no tokenizer of its own, so `byte_tokenizer` builds one over its vocabulary: the
family's special tokens at the first ids, each matched whole wherever a text spells it, then the 256 bytes of GPT-2's
byte-level alphabet in byte order, byte b at `len(specials) + b`, so a prompt's ids can be worked out by hand, then
filler tokens to the vocabulary's size, so every id a toy samples decodes. A vocabulary too small for the 256 bytes
has no chat text (`NoChatTextError`). Left out: a tokenizer's own chat template in `tokenizer_config.json`, since each
plugin renders with its vendored template.
"""

import hashlib
import hmac
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Final

from tokenizers import Tokenizer

from pluralis.engine.plugins.checkpoint import Checkpoint, CheckpointError, CheckpointFault, PinnedFile

# units: tokens, one for each byte value, the least a byte-level vocabulary holds
BYTE_COUNT: Final = 256
# why: GPT-2's byte-level alphabet gives the printable bytes, 33 to 126, 161 to 172 and 174 to 255, their own
# character, and every other byte, in order, a character from 256 on, so each byte is one printable character
_PRINTABLE: Final = frozenset((*range(33, 127), *range(161, 173), *range(174, 256)))


class NoChatTextError(ValueError):
    """A model with no chat text, whose vocabulary no tokenizer fits."""

    def __init__(self, model_id: str, detail: str) -> None:
        super().__init__(f"{model_id} has no chat text: {detail}")


def byte_alphabet() -> tuple[str, ...]:
    """The character GPT-2's byte-level encoding gives each byte, indexed by the byte."""
    shifted = iter(range(BYTE_COUNT, 2 * BYTE_COUNT))
    return tuple(chr(byte) if byte in _PRINTABLE else chr(next(shifted)) for byte in range(BYTE_COUNT))


def byte_tokenizer(specials: Sequence[str], vocab_size: int) -> Tokenizer:
    """A byte-level tokenizer over `vocab_size` ids: `specials` at ids 0 on, then byte b at `len(specials) + b`, then
    fillers no text spells to the last id; `ValueError` when the specials and the bytes don't fit."""
    first_filler = len(specials) + BYTE_COUNT
    if first_filler > vocab_size:
        detail = f"{len(specials)} special tokens and {BYTE_COUNT} bytes take {first_filler} ids, past {vocab_size}"
        raise ValueError(detail)
    fillers = [f"<|filler_{token}|>" for token in range(first_filler, vocab_size)]
    added = dict(zip((*specials, *fillers), (*range(len(specials)), *range(first_filler, vocab_size)), strict=True))
    # why: tokenizers keeps an added token at its id only when the model's vocabulary holds it at that id too
    vocab = {char: len(specials) + byte for byte, char in enumerate(byte_alphabet())} | added
    document = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": [
            {
                "id": token,
                "content": content,
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": False,
                "special": True,
            }
            for content, token in added.items()
        ],
        "normalizer": None,
        "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": False},
        "post_processor": None,
        "decoder": {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": False},
        "model": {
            "type": "BPE",
            "dropout": None,
            "unk_token": None,
            "continuing_subword_prefix": None,
            "end_of_word_suffix": None,
            "fuse_unk": False,
            "byte_fallback": False,
            "ignore_merges": False,
            "vocab": vocab,
            "merges": [],
        },
    }
    return Tokenizer.from_str(json.dumps(document))


def pinned_tokenizer(folder: Path | None, checkpoint: Checkpoint) -> Tokenizer:
    """The checkpoint's tokenizer from `folder`, once its size and SHA-256 are its pin's; a checkpoint that pins none,
    no folder, and a missing or changed file are each refused by name."""
    pinned = checkpoint.tokenizer
    if pinned is None:
        detail = f"{checkpoint.repo} at {checkpoint.revision} pins no tokenizer"
        raise CheckpointError(CheckpointFault.FILE_UNPINNED, detail)
    if folder is None:
        raise CheckpointError(CheckpointFault.FOLDER_NOT_GIVEN, f"{pinned.name} is read from the checkpoint's folder")
    return Tokenizer.from_buffer(read_pinned(folder, pinned))


def read_pinned(folder: Path, pinned: PinnedFile) -> bytes:
    """The bytes of the pinned file in `folder`, read once; refused by name when the file is missing or its size or
    SHA-256 isn't the pin's. The comparison of digests takes the same time wherever they differ."""
    path = folder / pinned.name
    if not path.is_file():
        raise CheckpointError(CheckpointFault.FILE_MISSING, f"{pinned.name} is not in {folder}")
    data = path.read_bytes()
    if len(data) != pinned.size_bytes:
        detail = f"{pinned.name} is {len(data)} bytes, and the pinned revision's is {pinned.size_bytes}"
        raise CheckpointError(CheckpointFault.FILE_SIZE_MISMATCH, detail)
    digest = hashlib.sha256(data).hexdigest()
    if not hmac.compare_digest(digest, pinned.sha256):
        detail = f"{pinned.name} has SHA-256 {digest}, and the pinned revision's is {pinned.sha256}"
        raise CheckpointError(CheckpointFault.DIGEST_MISMATCH, detail)
    return data


def _token_id(tokenizer: Tokenizer, token: str) -> int:
    """The id of `token`; `ValueError` when the tokenizer holds none."""
    found = tokenizer.token_to_id(token)
    if found is None:
        detail = f"the tokenizer holds no {token!r} token"
        raise ValueError(detail)
    return found


class TokenizerText:
    """The token half of a chat text over one tokenizer: a rendered prompt's ids, a run of ids' text with special
    tokens kept, and the ids of the tokens that open and end the reasoning; `reasoning_start` is None when the prompt
    opens the reasoning, so the model writes no opener."""

    def __init__(self, tokenizer: Tokenizer, reasoning_end: str, *, reasoning_start: str | None) -> None:
        self._tokenizer = tokenizer
        self._reasoning_end_id = _token_id(tokenizer, reasoning_end)
        self._reasoning_start_id = None if reasoning_start is None else _token_id(tokenizer, reasoning_start)

    @property
    def reasoning_start_id(self) -> int | None:
        """The id of the token the model writes first to open its reasoning, None when the prompt opens it."""
        return self._reasoning_start_id

    @property
    def reasoning_end_id(self) -> int:
        """The id of the token that ends the reasoning, `</think>` in every family."""
        return self._reasoning_end_id

    def ids(self, text: str) -> tuple[int, ...]:
        """The ids of a rendered prompt, with no special token added, since the template wrote its own."""
        return tuple(self._tokenizer.encode(text, add_special_tokens=False).ids)

    def text(self, token_ids: list[int]) -> str:
        """The text of `token_ids`, special tokens kept."""
        return self._tokenizer.decode(token_ids, skip_special_tokens=False)
