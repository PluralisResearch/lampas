"""A real model's chat text reads its tokenizer from the checkpoint folder, held to its pin, and refuses by name a
tokenizer it can't trust or a model it has none for (TOKENIZER-1).

The pinned file stands in for V4 Flash's: a tokenizer.json of a byte-level tokenizer whose special tokens are the toy's
in reverse order, which V4 Flash 0731's record pins here by its own size and SHA-256 in place of the real file's, so
the ids a request gets show the file was read and used: the toy's own tokenizer gives the specials other ids. No 6 MB
tokenizer is read, and nothing of ours is faked: the plugin, its pin check and its encoding run as the endpoint runs
them.
"""

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import pytest

from pluralis.contracts.chat import decode_chat_request
from pluralis.engine.plugins.chat_text import NoChatTextError, byte_tokenizer
from pluralis.engine.plugins.checkpoint import CheckpointError, PinnedFile
from pluralis.engine.plugins.deepseek_v4 import chat
from pluralis.engine.plugins.deepseek_v4.checkpoints import FLASH_0731, TOKENIZER_NAME
from pluralis.engine.plugins.deepseek_v4.config import FLASH_0731_ID, TINY
from pluralis.engine.plugins.deepseek_v4.plugin import DeepSeekV4Plugin

HI = decode_chat_request(
    json.dumps({"model": FLASH_0731_ID, "messages": [{"role": "user", "content": "hi"}]}).encode()
)


@pytest.fixture
def folder(tmp_path: Path) -> tuple[Path, PinnedFile]:
    """A checkpoint folder holding the toy's tokenizer.json, and the pin of its bytes."""
    data = byte_tokenizer(chat.TOY_SPECIALS[::-1], TINY.vocab_size).to_str().encode()
    (tmp_path / TOKENIZER_NAME).write_bytes(data)
    return tmp_path, PinnedFile(name=TOKENIZER_NAME, size_bytes=len(data), sha256=hashlib.sha256(data).hexdigest())


def plugin(folder: Path | None, pinned: PinnedFile) -> DeepSeekV4Plugin:
    """The V4 plugin whose V4 Flash record pins `pinned` as its tokenizer, reading from `folder`."""
    return DeepSeekV4Plugin(folder, {FLASH_0731_ID: replace(FLASH_0731, tokenizer=pinned)})


@pytest.mark.unit
@pytest.mark.assertion("TOKENIZER-1")
def test_a_real_models_chat_text_tokenizes_with_the_pinned_file_in_its_folder(folder):
    """The pinned file is the one read and used: "hi" gets its ids, BOS at 6, User at 4, h and i at 7 + byte,
    Assistant at 3 and <think> at 2, where the toy's tokenizer gives 0, 2, 111, 112, 3, 4. A chat text that checked the
    file but tokenized with a toy tokenizer, or read another file, would give other ids."""
    path, pinned = folder
    assert plugin(path, pinned).chat_text(FLASH_0731_ID).prompt_ids(HI) == (6, 4, 111, 112, 3, 2)


def flipped(path: Path) -> None:
    data = bytearray((path / TOKENIZER_NAME).read_bytes())
    data[len(data) // 2] ^= 0x01
    (path / TOKENIZER_NAME).write_bytes(bytes(data))


def grown(path: Path) -> None:
    (path / TOKENIZER_NAME).write_bytes((path / TOKENIZER_NAME).read_bytes() + b" ")


def removed(path: Path) -> None:
    (path / TOKENIZER_NAME).unlink()


@pytest.mark.unit
@pytest.mark.assertion("TOKENIZER-1")
@pytest.mark.parametrize(
    ("change", "refusal"),
    [
        (flipped, r"^checkpoint_digest_mismatch: tokenizer\.json has SHA-256 "),
        (grown, r"^checkpoint_file_size_mismatch: tokenizer\.json is \d+ bytes"),
        (removed, r"^checkpoint_file_missing: tokenizer\.json is not in "),
    ],
    ids=["one-byte-changed", "one-byte-added", "the-file-missing"],
)
def test_a_tokenizer_other_than_the_pinned_one_is_refused_by_name(folder, change, refusal):
    """A tokenizer whose bytes or size aren't the pin's, or that isn't there, is refused when the chat text is made,
    before the node serves a request; an endpoint that read it anyway would serve another tokenizer's ids."""
    path, pinned = folder
    change(path)
    with pytest.raises(CheckpointError, match=refusal):
        plugin(path, pinned).chat_text(FLASH_0731_ID)


@pytest.mark.unit
@pytest.mark.assertion("TOKENIZER-1")
def test_a_real_model_with_no_folder_has_no_chat_text(folder):
    """With no checkpoint folder the tokenizer can't be read, and the refusal names the folder, not a missing file."""
    _, pinned = folder
    with pytest.raises(CheckpointError, match=r"^checkpoint_folder_not_given: tokenizer\.json is read from "):
        plugin(None, pinned).chat_text(FLASH_0731_ID)


@pytest.mark.unit
@pytest.mark.assertion("TOKENIZER-1")
def test_a_toy_whose_vocabulary_cant_hold_the_bytes_has_no_chat_text():
    """The eight-token toy can't hold 256 bytes, so no prompt could be tokenized for it; a chat text built anyway would
    hand the ring ids outside its vocabulary."""
    with pytest.raises(NoChatTextError, match=r"^deepseek-v4-tiny-vocab-8 has no chat text: its 8 ids can't hold "):
        DeepSeekV4Plugin().chat_text("deepseek-v4-tiny-vocab-8")
