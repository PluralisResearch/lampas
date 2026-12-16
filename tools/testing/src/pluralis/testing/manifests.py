"""The manifests of the test kit's rings, built from the models a ring serves and the stages it joins.

A ring's model and its partition are a `RingModel` (`pluralis.cli.ring_cut`); the tiny V4 at eight tokens takes the
tiny V4's partition.
`manifest` joins a ring's stages, each a `RingStage`, into an epoch manifest whose profile names the engine's own build
(`pluralis.engine.config.ENGINE_BUILD`), with the coordinator on the tail, and `write_manifest` writes its canonical
bytes. A test ring serves the ring lane's profile (`profile`), a greedy one `profile(test_ring_greedy=True)`, and a
named model's ring serves its card's sampling (`profile(model_id=...)`).
"""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import msgspec

from pluralis.cli import models
from pluralis.cli.ring_cut import DEEPSEEK_V4_TINY, LANE_PREFILL_CHUNK, RingModel
from pluralis.contracts.manifest import EpochManifest, IrohAddress, Stage, TcpAddress, encode_manifest
from pluralis.contracts.plan import Operation
from pluralis.contracts.profile import DraftingRule, ExecutionProfile, SamplingDefaults
from pluralis.contracts.transports import StageAddress
from pluralis.engine.config import ENGINE_BUILD
from pluralis.engine.plugins.registry import model_plugin


@dataclass(frozen=True, slots=True, kw_only=True)
class RingStage:
    """One stage of a test ring: its node id, the transport address it bound, or the manifest's address for it, and
    its layers."""

    node_id: str
    address: str | StageAddress
    layer_start: int
    layer_end: int


# why: the tiny V4 at eight tokens, whose drafts its target keeps at temperature 0, has the tiny V4's layers and taps,
# so it takes the same partition
DEEPSEEK_V4_TINY_VOCAB_8: Final = RingModel(
    model_id="deepseek-v4-tiny-vocab-8", layers=8, partition=DEEPSEEK_V4_TINY.partition
)
# why: the tiny V4 at four times its context has the tiny V4's layers and taps, so it takes the same partition
DEEPSEEK_V4_TINY_LONG: Final = RingModel(
    model_id="deepseek-v4-tiny-long", layers=8, partition=DEEPSEEK_V4_TINY.partition
)
MODEL_ID: Final = DEEPSEEK_V4_TINY.model_id
# why: the ring lane's sampling, DeepSeek V4's card, for a model whose plugin reads no card: the lane's tiny models
LANE_SAMPLING: Final = SamplingDefaults(temperature_milli=1000, top_p_milli=1000, agentic_top_p_milli=950)


def profile(
    *,
    model_id: str = MODEL_ID,
    draft_length: int = 3,
    drafting_rule: DraftingRule = DraftingRule.SAMPLED,
    # why: a pinned model's test ring serves the chunk its plugin names instead (`ring_cut.prefill_chunk`)
    prefill_chunk_positions: int = LANE_PREFILL_CHUNK,
    engine_build: str = ENGINE_BUILD.value,
    test_ring_greedy: bool = False,
    coded: frozenset[Operation] = frozenset(),
) -> ExecutionProfile:
    """The profile of a ring of `model_id`, the ring lane's tiny V4 by default: the sampling its card recommends
    (`models.Model.sampling`), or the lane's (LANE_SAMPLING) for a model whose plugin reads no card, sampled drafting,
    K = 3 and 16-position chunks, under the engine's own build unless a test names another; `test_ring_greedy` makes
    it a greedy test ring's, its flag set and its temperature 0, so a request that names no temperature decodes
    greedily. Its frames carry raw hidden rows, the codec flags' fleet default, except the operations in `coded`, whose
    frames the activation codec codes."""
    card = models.model(model_id).sampling or LANE_SAMPLING
    return ExecutionProfile(
        sampling=msgspec.structs.replace(card, temperature_milli=0) if test_ring_greedy else card,
        drafting_rule=drafting_rule,
        draft_length=draft_length,
        prefill_chunk_positions=prefill_chunk_positions,
        engine_build=engine_build,
        test_ring_greedy=test_ring_greedy,
        code_prefill_frames=Operation.PREFILL in coded,
        code_decode_frames=Operation.DECODE in coded,
    )


def stage_address(address: str | StageAddress) -> StageAddress:
    """The manifest's address for a transport address is `<endpoint id>@<ip:port>[,...]` for QUIC, or `host:port`
    for TCP; a manifest's address is its own, so a TLS endpoint's `<public key>@<ip:port>`, which reads as QUIC's,
    reaches the manifest as the `TlsAddress` its caller read (`pluralis.contracts.transports.manifest_address`)."""
    if not isinstance(address, str):
        return address
    endpoint_id, at, direct = address.partition("@")
    if at:
        return IrohAddress(endpoint_id=endpoint_id, direct_addresses=tuple(direct.split(",")))
    host, _, port = address.rpartition(":")
    return TcpAddress(host=host.strip("[]"), port=int(port))


def manifest(
    stages: Sequence[RingStage],
    *,
    ring_epoch: int = 1,
    execution: ExecutionProfile | None = None,
    model: RingModel = DEEPSEEK_V4_TINY,
) -> EpochManifest:
    """The epoch manifest of a ring of `model` over `stages`, in ring order, the coordinator on the tail."""
    return EpochManifest(
        version=1,
        ring_id="ring-1",
        ring_epoch=ring_epoch,
        model_id=model.model_id,
        model_layer_count=model.layers,
        stages=tuple(
            Stage(
                node_id=stage.node_id,
                layer_start=stage.layer_start,
                layer_end=stage.layer_end,
                address=stage_address(stage.address),
            )
            for stage in stages
        ),
        coordinator_stage=len(stages) - 1,
        profile=profile() if execution is None else execution,
    )


def ring_graph_bound(ring: EpochManifest) -> int:
    """The bound of a capturing backend every stage of `ring` shares, as a test runs a ring on one GPU: the sum of the
    graphs the ring's plugin counts for each stage (`ModelPlugin.graph_count`)."""
    plugin = model_plugin(ring.model_id)
    return sum(plugin.graph_count(ring, index) for index in range(len(ring.stages)))


def write_manifest(ring: EpochManifest, path: Path) -> Path:
    """Write the manifest's canonical bytes to `path` and return it."""
    path.write_bytes(encode_manifest(ring))
    return path
