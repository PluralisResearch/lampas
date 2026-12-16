"""The CLI's model table (`pluralis.cli.models`), generated from the engine's plugins and modules, which the CLI never
imports: `python -m pluralis.testing.model_table --write` writes it, and with no option the command exits 1, naming
the command that rewrites it, when the file differs from what it would write now. The kit's test compares the bytes, so
a plugin change that moves a fact the CLI reads fails until the table is written again.

A model's stage GB is what `up` sizes each candidate's disk by: the largest stage's weights of the cut, as its plugin
declares them (`registry.stage_memory`), and the checkpoint's EDGE_SHARDS largest shards, since a stage's fetch takes
whole shards and the first and the last it takes may hold its neighbours' tensors beside its own; it's recorded for
each cut the plugin records, the only cuts a warmed model's boxes are set up for. A stage's weights aren't the sum of
its layers' (DeepSeek V4 keeps a rope table per kind of layer a stage holds), so the table records whole cuts.
"""

import argparse
import math
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Final

import msgspec

from pluralis.cli import models
from pluralis.contracts.profile import SamplingDefaults
from pluralis.engine.coordinator.delivery import FinishReason
from pluralis.engine.coordinator.records import ROUND_RECORDS_FILE
from pluralis.engine.fetch_http import (
    ATTEMPTS,
    BACKOFF_BASE_S,
    BACKOFF_CAP_S,
    DIGEST_MISMATCH,
    PUBLIC_STORE,
    RANGE_BYTES,
)
from pluralis.engine.frames.codec import HIDDEN, TAPS
from pluralis.engine.frames.payloads import PAYLOADS_DIR
from pluralis.engine.plugins.mimo_v2.state import PROMPT_CHUNK
from pluralis.engine.plugins.registry import (
    CARD_SAMPLING,
    CHECKPOINTS,
    PLUGINS,
    RING_CUTS,
    RING_DRAFT_LENGTHS,
    RING_PREFILL_CHUNKS,
    STORE_MANIFESTS,
    model_plugin,
    stage_memory,
)
from pluralis.testing.lanes import find_root, load_lanes

COMMAND: Final = "python -m pluralis.testing.model_table --write"
# units: bytes a GB, the seed's unit for a stage's files; a provider that reads it as GiB gives a little more disk
GB: Final = 10**9
# why: two shards, since a stage's fetch takes whole shards and the first and the last it takes may hold its
# neighbours' tensors beside its own
EDGE_SHARDS: Final = 2


def stage_gb(model_id: str, cut: Sequence[range], draft_length: int) -> int:
    """The GB of checkpoint files the largest stage of `cut` fetches, rounded up: its weights as the plugin declares
    them at K = `draft_length` and the checkpoint's EDGE_SHARDS largest shards."""
    # why: a stage's weights are the same at any prefill chunk, which stage_memory sizes its session's state by
    weights = max(stage_memory(model_id, layers, draft_length, 1).weight_bytes for layers in cut)
    shards = sorted((shard.size_bytes for shard in CHECKPOINTS[model_id].shards), reverse=True)
    return math.ceil((weights + sum(shards[:EDGE_SHARDS])) / GB)


def ring_settings(
    model_id: str,
    draft_lengths: Mapping[str, int],
    prefill_chunks: Mapping[str, int],
    samplings: Mapping[str, SamplingDefaults],
) -> tuple[int | None, int | None, SamplingDefaults | None]:
    """`model_id`'s K, prefill chunk and card's sampling for its rings, as `draft_lengths`, `prefill_chunks` and
    `samplings` name them (the registry's RING_DRAFT_LENGTHS, RING_PREFILL_CHUNKS and CARD_SAMPLING), None where they
    name none; ValueError for a model with ring cuts and a store manifest, one `up` serves, that they leave any unnamed
    for, since no ring lane default stands in for it (`ring_cut.prefill_chunk`, `manifests.profile`)."""
    draft_length, prefill_chunk, sampling = (
        draft_lengths.get(model_id),
        prefill_chunks.get(model_id),
        samplings.get(model_id),
    )
    named = {"draft length": draft_length, "prefill chunk": prefill_chunk, "sampling": sampling}
    served = bool(RING_CUTS.get(model_id)) and model_id in STORE_MANIFESTS
    if served and (unnamed := [setting for setting, value in named.items() if value is None]):
        settings = " or ".join(unnamed)
        detail = f"{model_id} has ring cuts and a store manifest but its plugin names no {settings} for its rings; "
        raise ValueError(detail + "name it beside the model's ring cuts")
    return draft_length, prefill_chunk, sampling


def model_of(model_id: str) -> models.Model:
    """`model_id`'s entry, from its plugin's architecture and the registry's tables; ValueError for a model `up` serves
    whose plugin names no K, prefill chunk or card's sampling for its rings (`ring_settings`)."""
    spec = model_plugin(model_id).spec(model_id)
    cuts = RING_CUTS.get(model_id, {})
    fetched = model_id in STORE_MANIFESTS
    draft_length, prefill_chunk, sampling = ring_settings(
        model_id, RING_DRAFT_LENGTHS, RING_PREFILL_CHUNKS, CARD_SAMPLING
    )
    checkpoint = CHECKPOINTS.get(model_id)
    return models.Model(
        layers=spec.layer_count,
        vocab_size=spec.vocab_size,
        max_positions=spec.max_positions,
        position_shape=spec.position_shape,
        position_dtype=spec.position_dtype,
        tap_shape=spec.tap_shape,
        draft_block_size=spec.draft_block_size,
        graph_steps=spec.graph_steps,
        prefill_chunk_tile=spec.prefill_chunk_tile,
        ring_cuts={count: tuple((held.start, held.stop) for held in cuts[count]) for count in sorted(cuts)},
        draft_length=draft_length,
        prefill_chunk=prefill_chunk,
        sampling=sampling,
        store_manifest=STORE_MANIFESTS.get(model_id),
        tokenizer=checkpoint is not None and checkpoint.tokenizer is not None,
        # why: only a model with cuts and a manifest is sized, and `ring_settings` holds its K named
        stage_gb={count: stage_gb(model_id, cuts[count], RING_DRAFT_LENGTHS[model_id]) for count in sorted(cuts)}
        if fetched
        else {},
    )


def table() -> models.Table:
    """The table as the plugins, the engine's modules and the lane table give it now; ValueError when a model the CLI
    names (`models.NAMES`) is one no plugin serves, or a model `up` serves names no K, prefill chunk or card's sampling
    (`ring_settings`)."""
    if missing := sorted(set(models.NAMES.values()) - set(PLUGINS)):
        detail = f"the CLI names {missing}, which no plugin serves; the plugins serve {sorted(PLUGINS)}"
        raise ValueError(detail)
    engine = models.Engine(
        public_store=PUBLIC_STORE,
        range_bytes=RANGE_BYTES,
        digest_mismatch=DIGEST_MISMATCH,
        fetch_attempts=ATTEMPTS,
        backoff_base_s=BACKOFF_BASE_S,
        backoff_cap_s=BACKOFF_CAP_S,
        hidden=HIDDEN,
        taps=TAPS,
        payloads_dir=PAYLOADS_DIR,
        round_records_file=ROUND_RECORDS_FILE,
        finished=(FinishReason.STOP_TOKEN.value, FinishReason.MAX_TOKENS.value),
        mimo_prompt_chunk=PROMPT_CHUNK,
    )
    lanes = load_lanes(find_root(Path(__file__).resolve().parent))
    return models.Table(
        engine=engine,
        gpu_environment=dict(sorted(lanes["gpu"].env.items())),
        models={model_id: model_of(model_id) for model_id in sorted(PLUGINS)},
    )


def encoded(built: models.Table) -> bytes:
    """The table's file: JSON two spaces an indent with a closing newline, so a change shows in a diff line by line,
    each object's keys in the order `table` builds them, sorted."""
    return msgspec.json.format(msgspec.json.encode(built), indent=2) + b"\n"


def main(argv: Sequence[str] | None = None) -> int:
    """`--write` writes the table; with no option, exit 1 when the file isn't what `--write` would write, 0 when it
    is."""
    parser = argparse.ArgumentParser(prog="python -m pluralis.testing.model_table", description=__doc__)
    parser.add_argument("--write", action="store_true", help="write the table instead of checking it")
    args = parser.parse_args(argv)
    written = encoded(table())
    if args.write:
        models.TABLE_FILE.write_bytes(written)
        return 0
    if models.TABLE_FILE.read_bytes() != written:
        sys.stderr.write(f"failed: {models.TABLE_FILE.name} isn't the plugins' table; run {COMMAND}\n")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
