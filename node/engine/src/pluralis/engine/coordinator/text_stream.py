"""The text of a session's committed tokens, written as they commit: the reasoning until `</think>`, then the answer.

Precedent: vLLM's incremental detokenizer (`detokenize_incrementally` in `vllm/transformers_utils/
detokenizer_utils.py`), which decodes a window from a prefix offset to the newest token and writes the text past the
prefix's own, holding back a window whose text ends in U+FFFD, a character still cut between tokens. Here the window
is decoded by the model's own tokenizer (`ChatTextPort.text`), special tokens kept, and what a part still holds is
flushed when the part ends, so a session cut by its token limit inside a character still writes what it has, as the
decoder gives it. The parts follow the chat text's reasoning tokens, as SGLang's reasoning parser follows a model's
detector (`BaseReasoningFormatDetector` in `sglang/srt/parser/reasoning_parser.py`). A stream starts in the reasoning
when the prompt opens it, as V4's and Qwen's prompts do (the detector's `force_reasoning`). When the model writes the
opener itself, as MiMo-V2 writes `<think>`, the stream's first token is that opener, written to neither part, and any
other first token starts the answer. The reasoning-end token ends the reasoning, goes to neither part, and starts the
answer, each part decoded by its own window. The stop token ends the session and is never written. Left out: SGLang's
opener found past the first token, since the template puts it first, so a later one is text; tool calls, which stay
the model's markup in the answer; and logprobs.
"""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Final

from pluralis.engine.ports import ChatTextPort

# why: the replacement character a tokenizer writes for bytes that don't yet form a character
_CUT: Final = "\ufffd"


@dataclass(frozen=True, slots=True, kw_only=True)
class Delta:
    """The text a delivery adds: its reasoning and its answer, each empty when it adds none."""

    reasoning: str
    content: str


class _Part:
    """One part of a stream, the reasoning or the answer, decoded from its own ids by a window from `prefix`; the text
    of the ids before `read` has been written."""

    def __init__(self) -> None:
        self.ids: list[int] = []
        self.prefix = 0
        self.read = 0

    def push(self, token: int, decode: ChatTextPort) -> str:
        """Add `token`; the text it completes, empty while the window ends inside a character."""
        self.ids.append(token)
        before = decode.text(self.ids[self.prefix : self.read])
        after = decode.text(self.ids[self.prefix :])
        if len(after) <= len(before) or after.endswith(_CUT):
            return ""
        self.prefix, self.read = self.read, len(self.ids)
        return after[len(before) :]

    def flush(self, decode: ChatTextPort) -> str:
        """The text the part still holds, as the tokenizer decodes it, a cut character included."""
        before = decode.text(self.ids[self.prefix : self.read])
        after = decode.text(self.ids[self.prefix :])
        self.prefix = self.read = len(self.ids)
        return after[len(before) :]


class TextStream:
    """One session's committed tokens turned into text deltas, the reasoning first."""

    def __init__(self, chat: ChatTextPort, *, stop_token_ids: Sequence[int]) -> None:
        self._chat = chat
        self._reasoning_start_id = chat.reasoning_start_id
        self._reasoning_end_id = chat.reasoning_end_id
        self._stop_token_ids = frozenset(stop_token_ids)
        # why: a stream whose model writes its own opener waits for its first token before either part starts
        self._opening = self._reasoning_start_id is not None
        self._reasoning = _Part()
        self._answer: _Part | None = None

    def push(self, token_ids: Iterable[int]) -> Delta:
        """The text one delivery's tokens add; a stop token, the model's opener and the reasoning-end token are
        written to neither part."""
        reasoning: list[str] = []
        content: list[str] = []
        for token in token_ids:
            if token in self._stop_token_ids:
                continue
            if self._opening:
                self._opening = False
                if token == self._reasoning_start_id:
                    continue
                self._answer = _Part()
            if self._answer is not None:
                content.append(self._answer.push(token, self._chat))
            elif token == self._reasoning_end_id:
                reasoning.append(self._reasoning.flush(self._chat))
                self._answer = _Part()
            else:
                reasoning.append(self._reasoning.push(token, self._chat))
        return Delta(reasoning="".join(reasoning), content="".join(content))

    def finish(self) -> Delta:
        """The text the stream still holds at the session's end."""
        if self._answer is None:
            return Delta(reasoning=self._reasoning.flush(self._chat), content="")
        return Delta(reasoning="", content=self._answer.flush(self._chat))
