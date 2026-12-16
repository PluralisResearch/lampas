"""The contracts that cross a process or a language, by name, and their JSON Schemas generated from the types.

The schemas under `contracts/schemas/` are generated from these types and never edited by hand; the contracts lane
regenerates them and fails on any difference, so a type change without its regenerated schema and goldens is refused.
`pytest --run-contracts --update-goldens` rewrites them with the goldens. `CONTRACTS` are the canonical documents,
with goldens and a Rust decoder; `PROTOCOLS` are a third party's wire formats, the OpenAI chat request a client sends
and the completion, chunk and error the endpoint writes, whose schemas are generated and checked the same way but which
have no canonical form, no goldens and no Rust decoder. `EXTENSIONS` are the structs this repository adds to a
protocol, whose field names are glossary terms as a contract's are.
"""

import json
from collections.abc import Mapping
from typing import Final

import msgspec

from pluralis.contracts.chat import ChatExtension, ChatRequest
from pluralis.contracts.chat_response import (
    ChatCompletion,
    ChatCompletionChunk,
    ChunkExtension,
    CompletionExtension,
    ErrorBody,
)
from pluralis.contracts.frame import FrameHeader
from pluralis.contracts.manifest import EpochManifest
from pluralis.contracts.probe_report import ProbeReport
from pluralis.contracts.round_record import RoundRecord

CONTRACTS: Final[Mapping[str, type[msgspec.Struct]]] = {
    "epoch-manifest": EpochManifest,
    "frame-header": FrameHeader,
    "round-record": RoundRecord,
    "probe-report": ProbeReport,
}
PROTOCOLS: Final[Mapping[str, type[msgspec.Struct]]] = {
    "chat-request": ChatRequest,
    "chat-completion": ChatCompletion,
    "chat-completion-chunk": ChatCompletionChunk,
    "chat-error": ErrorBody,
}
EXTENSIONS: Final[tuple[type[msgspec.Struct], ...]] = (ChatExtension, CompletionExtension, ChunkExtension)


def schema_text(name: str) -> str:
    """The JSON Schema of the named contract or protocol, rendered with sorted keys and a trailing newline."""
    kind = CONTRACTS[name] if name in CONTRACTS else PROTOCOLS[name]
    return json.dumps(msgspec.json.schema(kind), indent=2, sort_keys=True) + "\n"
