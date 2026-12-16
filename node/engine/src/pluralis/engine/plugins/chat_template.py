"""A chat text over a revision's vendored Jinja chat template: the template rendered as transformers renders it, then
the revision's tokenizer.

Precedent: transformers 5.10.1's `apply_chat_template` (`utils/chat_template_utils.py`, `_compile_jinja_template` and
`render_jinja_template`): jinja2's `ImmutableSandboxedEnvironment` with `trim_blocks`, `lstrip_blocks` and loop
controls, `tojson` as `json.dumps` with no ASCII or HTML escapes, and `raise_exception` raising the template's own
refusal. The template is a revision's own file, vendored byte for byte beside its configuration (VENDOR-1), which the
engine build names with its sources (`config.ENGINE_BUILD`), so a model renders with its own revision's template and no
other; the bytes compiled are held to the SHA-256 the build hashed at import (`config.read_vendored`), so a template
changed since is refused by name. A request renders with `add_generation_prompt` and no other variable, so each
template's own defaults hold. A tool call's arguments, which a request carries as JSON text, are decoded to the object
the template iterates. The template's refusal is `PromptRefusedError` with the template's fixed message. Left out:
transformers' `{% generation %}` tag and `strftime_now`, which no vendored template uses.
"""

import json
from pathlib import Path
from typing import cast

import jinja2
import jinja2.ext
import msgspec
from jinja2.sandbox import ImmutableSandboxedEnvironment

from pluralis.contracts.chat import AssistantMessage, ChatRequest, decode_arguments
from pluralis.engine.config import read_vendored
from pluralis.engine.plugins.chat_text import TokenizerText
from pluralis.engine.ports import PromptRefusedError


def _raise(message: str) -> None:
    """The template's own refusal, with its fixed message."""
    raise jinja2.TemplateError(message)


def _tojson(
    value: object,
    ensure_ascii: bool = False,
    indent: int | None = None,
    separators: tuple[str, str] | None = None,
    sort_keys: bool = False,
) -> str:
    """transformers' `tojson`: `json.dumps`, with no ASCII escapes and none of Jinja's HTML escapes."""
    return json.dumps(value, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)


def compile_template(source: str) -> jinja2.Template:
    """`source` compiled as transformers compiles a chat template."""
    environment = ImmutableSandboxedEnvironment(
        trim_blocks=True, lstrip_blocks=True, extensions=[jinja2.ext.loopcontrols]
    )
    environment.filters["tojson"] = _tojson
    environment.globals["raise_exception"] = _raise
    return environment.from_string(source)


class TemplateChatText:
    """A revision's chat text: the chat template vendored at `template` over one configuration's tokenizer."""

    def __init__(self, tokens: TokenizerText, template: Path) -> None:
        self._tokens = tokens
        self._template = compile_template(read_vendored(template).decode())

    @property
    def reasoning_start_id(self) -> int | None:
        """The id of the token the model writes first to open its reasoning, None when the prompt opens it."""
        return self._tokens.reasoning_start_id

    @property
    def reasoning_end_id(self) -> int:
        """The id of the token that ends the reasoning."""
        return self._tokens.reasoning_end_id

    def render(self, request: ChatRequest) -> str:
        """The prompt's text: the request rendered by the template with its generation prompt; `PromptRefusedError`
        when the template refuses it."""
        tools = [msgspec.to_builtins(tool) for tool in request.tools] or None
        try:  # boundary: the template's raise_exception is its refusal of the conversation, with a fixed message
            return self._template.render(messages=_messages(request), tools=tools, add_generation_prompt=True)
        except jinja2.TemplateError as error:
            raise PromptRefusedError(str(error)) from error

    def prompt_ids(self, request: ChatRequest) -> tuple[int, ...]:
        """The prompt's text, tokenized with no special token added."""
        return self._tokens.ids(self.render(request))

    def text(self, token_ids: list[int]) -> str:
        """The text of `token_ids`, special tokens kept."""
        return self._tokens.text(token_ids)


def _messages(request: ChatRequest) -> list[dict[str, object]]:
    """The request's messages as the template reads them, each tool call's arguments decoded to their object."""
    messages: list[dict[str, object]] = []
    for message in request.messages:
        built = cast("dict[str, object]", msgspec.to_builtins(message))
        if isinstance(message, AssistantMessage) and message.tool_calls:
            built["tool_calls"] = [
                {
                    "id": call.id,
                    "type": call.type,
                    "function": {"name": call.function.name, "arguments": decode_arguments(call.function.arguments)},
                }
                for call in message.tool_calls
            ]
        messages.append(built)
    return messages
