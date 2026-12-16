"""The activation codec's fitted state for one stage of a ring, from the operator's private store to the stage's box:
`sign` makes, on the operator's machine, a links file of signed GET links to the stage's state files, and `fetch`
brings those files into the box's checkpoint folder, where the stage reads them.

Usage:

    python -m pluralis.testing.codec_state sign MODEL_ID --layers START END --out FILE [--life-s S]
    python -m pluralis.testing.codec_state fetch MODEL_ID FOLDER --layers START END --links FILE --record-dir DIR
        [--deadline-s S]

A stage's state is what its codec reads (`frames.activation`): the file of the cut it decodes at, the layer before its
first, the file of the cut it encodes at, its last layer, and the embedding table every cut's anchor reads, unless the
stage loads the checkpoint tensor that table equals (`CodecCuts.shared_embedding`) and reads that in its place. The
engine pins each file's size and SHA-256 (`registry.CODEC_STATES`), and the codec store keeps it under the state's
folder (`STATE_FOLDERS`) and its name.

`sign` reads the codec store's place from CODEC_STORE_ENDPOINT, CODEC_STORE_BUCKET and CODEC_STORE_PREFIX, the key
prefix of the store's root in the bucket, and a key that reads it from CODEC_STORE_READ_KEY_ID and
CODEC_STORE_READ_SECRET (`links.store_from`, `links.credential_from`), each refused by its name, never its value. It
signs one GET link for each of the stage's files, valid for `--life-s` seconds, and writes them to FILE with mode 0600,
never over an existing file (`links.write_links`), so a box holds links to its own stage's files and no key. The
operator sends FILE to the box outside the records folder a teardown brings home, since each URL carries its
signature.

`fetch` reads FILE (`links.read_links`, which refuses a file other users may read and a link to any other object) and
brings each of the stage's files into FOLDER's `activation-codec` folder from its link, through the stage fetch's
ranged GETs, retries and part files (`pluralis.engine.fetch.fetch_linked`), placing a file only at its pin's SHA-256.
Each file's outcome is an event in DIR's record, and each file that didn't arrive is one line naming it, why and what
to do. A stage started without one refuses to code its frames (`codec_state_missing`).

Exit 0 when every file is signed or in place, 1 when a file didn't arrive, and 2 when refused before any request: a
model with no pinned state, layers that aren't a stage of the model, a store place or key the environment lacks, a
links file that is exposed, malformed or holds no link for one of the stage's files, an existing FILE, or a folder
another fetch holds.

Precedent: the stage fetch (`pluralis.engine.fetch`) and the publisher's signed links (`pluralis.testing.publish`).
"""

import argparse
import os
import sys
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from types import MappingProxyType
from typing import Final

from pluralis.cli.lines import say
from pluralis.engine.fetch import CONNECTIONS, FolderHeldError, fetch_linked
from pluralis.engine.fetch_http import RANGE_BYTES
from pluralis.engine.frames.activation import own_embedding, stage_cuts, state_files
from pluralis.engine.plugins.checkpoint import PinnedFile
from pluralis.engine.plugins.deepseek_v4.config import PRO_0813_ID
from pluralis.engine.plugins.registry import CODEC_STATES, PLUGINS, model_plugin
from pluralis.engine.ports import CODEC_STATE_FOLDER, CodecCuts
from pluralis.telemetry.sink import EVENTS_FILE, open_sink
from pluralis.testing.links import (
    LinkError,
    Links,
    LinksFile,
    Method,
    Wanted,
    credential_from,
    read_links,
    sign_links,
    store_from,
    write_links,
)

# why: the codec store's variables, its own so no command reads the weights' or the records' store for it
CODEC_STORE: Final = "CODEC_STORE_"
# why: each pinned state's folder in the codec store, below its root, by model id: the model's repository at the
# revision its fit ran on, then the fit, named by its corpus and the codec team's commit
STATE_FOLDERS: Final[Mapping[str, str]] = MappingProxyType(
    {
        PRO_0813_ID: (
            "activation-codec/deepseek-ai/DeepSeek-V4-Pro-0813/72e1d3230f6c080a530b0a1d46f8eb4602340597/"
            "agent-fit-b92c6ee/"
        )
    }
)
# units: seconds a stage's links stay valid by default: the ring's setup, which fetches them, starts within this
LINK_LIFE_S: Final = 6 * 3600
EXIT_DONE, EXIT_MISSED, EXIT_REFUSED = 0, 1, 2


class CodecStateError(ValueError):
    """A model or stage whose codec state this command can't sign or fetch, refused before any request."""


@dataclass(frozen=True, slots=True, kw_only=True)
class StageState:
    """The codec state one stage reads: the state's folder in the codec store, below its root, and each of the
    stage's files, pinned."""

    folder: str
    files: tuple[PinnedFile, ...]

    def key(self, name: str) -> str:
        """The store key of the state's file `name`, below the store's root."""
        return self.folder + name


def stage_state(
    cuts: CodecCuts, pins: Sequence[PinnedFile], folder: str, layers: range, layer_count: int, held: Collection[str]
) -> StageState:
    """The state the stage holding `layers` of a model of `layer_count` layers reads, whose checkpoint tensors are
    `held`: the files `frames.activation` names for its cuts, each as `pins` pins it, under `folder`."""
    receive, send = stage_cuts(layers, layer_count)
    cut_numbers = [cut for cut in (receive, send) if cut is not None]
    by_name = {pinned.name: pinned for pinned in pins}
    names = state_files(cut_numbers, embedding=own_embedding(cuts, held))
    return StageState(folder=folder, files=tuple(by_name[name] for name in names))


def pinned_state(model_id: str, layers: range) -> StageState:
    """The state the stage holding `layers` of `model_id` reads, from the engine's pins; `CodecStateError` for a
    model with no pinned state and for layers that aren't a stage of it."""
    pins, folder = CODEC_STATES.get(model_id), STATE_FOLDERS.get(model_id)
    plugin = model_plugin(model_id) if model_id in PLUGINS else None
    cuts = None if plugin is None else plugin.activation_codec(model_id)
    if plugin is None or cuts is None or pins is None or folder is None:
        reason = f"{model_id} has no pinned activation codec state; the models with one are {sorted(CODEC_STATES)}"
        raise CodecStateError(reason)
    layer_count = plugin.spec(model_id).layer_count
    if not 0 <= layers.start < layers.stop <= layer_count:
        reason = f"layers {layers.start} to {layers.stop} are not a stage of {model_id}'s {layer_count}"
        raise CodecStateError(reason)
    return stage_state(cuts, pins, folder, layers, layer_count, plugin.stored_tensors(model_id, layers))


def signed(state: StageState, environ: Mapping[str, str], *, now: datetime, life_s: int) -> LinksFile:
    """A GET link for each of the stage's files, signed with the codec store's read key from `environ`, valid for
    `life_s` seconds from `now`; `LinkError` for a store place or key the environment lacks or a life out of range."""
    store = store_from(environ, variables=CODEC_STORE)
    credential = credential_from(environ, variables=CODEC_STORE, access="READ")
    wanted = [Wanted(method=Method.GET, key=state.key(pinned.name), headers={}) for pinned in state.files]
    return sign_links(store, credential, wanted, now=now, expires_s=life_s)


def write_signed(path: Path, state: StageState, environ: Mapping[str, str], *, now: datetime, life_s: int) -> None:
    """Write the stage's links (`signed`) to `path`, readable by its owner alone; `CodecStateError` when `path` exists,
    since a links file is never written over."""
    if path.exists():
        reason = f"{path} exists, and a links file is never written over; name a new file"
        raise CodecStateError(reason)
    write_links(path, signed(state, environ, now=now, life_s=life_s))


def fetched(
    state: StageState,
    links: Links,
    folder: Path,
    record_dir: Path,
    *,
    deadline_s: float | None = None,
    connections: int = CONNECTIONS,
    range_bytes: int = RANGE_BYTES,
) -> int:
    """Bring the stage's state into the checkpoint folder `folder`'s `activation-codec` from `links`, each file's
    outcome an event in `record_dir`'s record, and say one line for the fetch or for each file that didn't arrive;
    the exit status. `LinkError` before any request when `links` holds no GET link for one of the files, and
    `FolderHeldError` when another fetch holds the folder."""
    urls = {pinned.name: links.link(Method.GET, state.key(pinned.name)).url for pinned in state.files}
    sink = open_sink(record_dir / EVENTS_FILE)
    missed = fetch_linked(
        state.files,
        urls,
        folder / CODEC_STATE_FOLDER,
        sink,
        connections_count=connections,
        range_bytes=range_bytes,
        deadline_s=deadline_s,
    )
    for name, reason in missed.items():
        action = f"put the pinned file at {state.key(name)} in the codec store, then sign and fetch again"
        say(f"failed: {name} of the activation codec's state didn't arrive ({reason}); {action}")
    if missed:
        return EXIT_MISSED
    say(f"fetched the activation codec's state: {', '.join(pinned.name for pinned in state.files)}")
    return EXIT_DONE


def parse_arguments(argv: Sequence[str]) -> argparse.Namespace:
    """The command line the module's usage gives."""
    parser = argparse.ArgumentParser(
        prog="python -m pluralis.testing.codec_state", description="sign or fetch one stage's activation codec state"
    )
    commands = parser.add_subparsers(dest="command", required=True)
    sign = commands.add_parser("sign", help="sign GET links to the stage's state files, on the operator's machine")
    fetch = commands.add_parser("fetch", help="fetch the stage's state files into its checkpoint folder, on its box")
    for command in (sign, fetch):
        command.add_argument("model_id")
    fetch.add_argument("folder", type=Path, help="the stage's checkpoint folder")
    for command in (sign, fetch):
        command.add_argument("--layers", nargs=2, type=int, required=True, metavar=("START", "END"))
    sign.add_argument("--out", type=Path, required=True, help="the links file to write, which must not exist")
    sign.add_argument("--life-s", type=int, default=LINK_LIFE_S, help="seconds the links stay valid")
    fetch.add_argument("--links", type=Path, required=True, help="the links file `sign` wrote for this stage")
    fetch.add_argument("--record-dir", type=Path, required=True)
    fetch.add_argument(
        "--deadline-s", type=float, help="the fetch's bound; the files at 10 MB/s and a minute by default"
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str]) -> int:
    """Sign or fetch the stage's state as the module's usage says; the exit status."""
    args = parse_arguments(argv)
    start, end = args.layers
    # boundary: a model, stage, store, key or links file refused before any request is one line and exit status 2
    try:
        state = pinned_state(args.model_id, range(start, end))
        if args.command == "fetch":
            return fetched(state, read_links(args.links), args.folder, args.record_dir, deadline_s=args.deadline_s)
        write_signed(args.out, state, os.environ, now=datetime.now(UTC), life_s=args.life_s)
    except (CodecStateError, LinkError, FileExistsError, FolderHeldError) as error:
        say(f"refused: {error}")
        return EXIT_REFUSED
    say(f"signed {len(state.files)} links for layers {start} to {end} into {args.out}, valid {args.life_s} s")
    return EXIT_DONE


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
