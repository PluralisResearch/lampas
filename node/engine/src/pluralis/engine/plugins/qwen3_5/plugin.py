"""The Qwen3.5 plugin implements the `ModelPlugin` port for the configurations in `config.CONFIGS` and the MTP drafter.

Precedent: the DeepSeek V4 plugin, which checks a ring's partition before any layer is built and puts the drafter on
the tail. The MTP layer reads the target's last normalised rows and its output head, so the coordinator, which drafts
and verifies, is the tail. The prompt's chunks are computed by the chunk form in tiles of 64 positions from the chunk's
start, so a profile whose prefill chunk is not a multiple of 64 is refused, because the chunks' boundaries would then
split tiles. The MTP drafts one token per step, each over the one before it, so it drafts any K the profile allows, the
contract's 32 at most. The frames carry each position's hidden row, [hidden] in bf16. The refusals are
`plugins.partition`'s. On a CUDA device the stage's vendored kernels, the row-invariant GEMM and vLLM's delta rule
kernels, load when the stage starts (`bind_kernels`). A configuration with a pinned checkpoint (`checkpoints`) loads a
stage's weights from the checkpoint's folder, given when the plugin is made, and each load is reported to the sink the
plugin is given, as one `engine.weights.loaded` event, as the DeepSeek V4 plugin does; the others draw seeded weights.
The tail reads its own and its drafter's tensors in one load, and the drafter takes them from it, so the embedding and
the output head the two share are read and held once. The chat text, which the coordinator's endpoint renders and
tokenizes with, is the revision's chat template over the checkpoint's pinned tokenizer, or a toy's byte-level one
(`chat`). Left out: the capabilities, which no part reads yet.
"""

from collections.abc import Mapping
from pathlib import Path
from typing import Final

import torch

from pluralis.contracts.frame import Dtype
from pluralis.contracts.limits import MAX_DRAFT_LENGTH
from pluralis.contracts.manifest import EpochManifest
from pluralis.engine import kernels
from pluralis.engine.kernels.binding import KernelBinding
from pluralis.engine.plugins.chat_template import TemplateChatText
from pluralis.engine.plugins.chat_text import (
    BYTE_COUNT,
    NoChatTextError,
    TokenizerText,
    byte_tokenizer,
    pinned_tokenizer,
)
from pluralis.engine.plugins.checkpoint import Checkpoint, CheckpointError, CheckpointFault, LoadReport
from pluralis.engine.plugins.partition import PartitionError, PartitionFault
from pluralis.engine.plugins.qwen3_5.chat import REASONING_END, REASONING_START, TEMPLATE_FILE, TOY_SPECIALS
from pluralis.engine.plugins.qwen3_5.checkpoint_weights import (
    CheckpointWeights,
    NotLoadedError,
    load_stage_weights,
    stage_tensors,
)
from pluralis.engine.plugins.qwen3_5.checkpoints import CHECKPOINTS
from pluralis.engine.plugins.qwen3_5.config import CHUNK_TILE, CONFIGS, VENDOR, Qwen35Config
from pluralis.engine.plugins.qwen3_5.model import StageModel
from pluralis.engine.plugins.qwen3_5.mtp import MtpDrafter
from pluralis.engine.plugins.qwen3_5.weights import SeededWeights, WeightSource
from pluralis.engine.ports import (
    ArchitectureSpec,
    ChatTextPort,
    CodecCuts,
    DrafterPort,
    ExecutionBackendPort,
    StageModelPort,
)
from pluralis.telemetry.catalog import DIGEST_HEX, EventName
from pluralis.telemetry.sink import Sink

# why: the residual stream stays in bf16, the dtype of the weights that produce it, and a frame carries it as is
POSITION_DTYPE: Final = Dtype.BF16
# units: nanoseconds per millisecond, since the load report's times are in nanoseconds and the event's in milliseconds
_NS_PER_MS: Final = 1_000_000


class Qwen35Plugin:
    """The Qwen3.5 layer code at each configuration it holds, with seeded weights or with the weights of the
    configuration's pinned checkpoint in `checkpoints`, read from `checkpoint_folder`, each load reported to `sink`."""

    def __init__(
        self,
        checkpoint_folder: Path | None = None,
        checkpoints: Mapping[str, Checkpoint] = CHECKPOINTS,
        *,
        sink: Sink | None = None,
    ) -> None:
        self._folder = checkpoint_folder
        self._checkpoints = checkpoints
        self._sink = sink
        # invariant: a process serves one stage, so the plugin keeps the one stage's checkpoint weights it loaded last,
        # which the tail's drafter takes too
        self._loaded: tuple[tuple[str, int, int], CheckpointWeights] | None = None

    def spec(self, model_id: str) -> ArchitectureSpec:
        """The architecture of `model_id`: its layers, vocabulary and context, one hidden row per position in a frame,
        the most drafts a round may carry, and the recurrent state of its Gated DeltaNet layers."""
        config = self._config(model_id)
        return ArchitectureSpec(
            layer_count=config.num_hidden_layers,
            vocab_size=config.vocab_size,
            max_positions=config.max_positions,
            position_shape=(config.hidden_size,),
            position_dtype=POSITION_DTYPE,
            tap_shape=None,
            draft_block_size=MAX_DRAFT_LENGTH,
            recurrent_state=True,
            eos_token_ids=config.eos_token_ids,
            graph_steps=False,
            prefill_chunk_tile=CHUNK_TILE,
        )

    def check_partition(self, manifest: EpochManifest) -> None:
        """Refuse another model or layer count, a coordinator off the tail and a prefill chunk that is not a multiple
        of the chunk form's tile; the manifest's decoder has already checked that the stages cover the layers once, in
        order."""
        config = self._config(manifest.model_id)
        if manifest.model_layer_count != config.num_hidden_layers:
            detail = (
                f"{manifest.model_id} has {config.num_hidden_layers} layers, "
                f"the manifest names {manifest.model_layer_count}"
            )
            raise PartitionError(PartitionFault.LAYER_COUNT_MISMATCH, detail)
        tail = len(manifest.stages) - 1
        if manifest.coordinator_stage != tail:
            detail = f"the coordinator is stage {manifest.coordinator_stage}, the tail is stage {tail}"
            raise PartitionError(PartitionFault.COORDINATOR_NOT_TAIL, detail)
        chunk = manifest.profile.prefill_chunk_positions
        if chunk % CHUNK_TILE:
            detail = f"the prefill chunk is {chunk} positions, not a multiple of the chunk form's {CHUNK_TILE}"
            raise PartitionError(PartitionFault.PREFILL_CHUNK_UNALIGNED, detail)

    def stored_tensors(self, model_id: str, layers: range) -> frozenset[str]:
        """The checkpoint's names of the tensors the stage holding `layers` reads, the last stage with the MTP
        layer's, which the checkpoint stores as the plugin takes them."""
        config = self._config(model_id)
        return stage_tensors(config, layers, drafter=layers.stop == config.num_hidden_layers)

    def bind_kernels(self, model_id: str, device: torch.device) -> tuple[KernelBinding, ...]:
        """The vendored kernels the layers run on `device`, loaded now and each named with its configuration, which
        are the row-invariant GEMM behind every matrix product and vLLM's kernels behind the delta rule, the same for
        each of the plugin's models; none on the CPU."""
        del model_id
        return (*kernels.bind_row_invariant_gemm(device), *kernels.bind_gated_delta_rule(device))

    def load_stage(self, manifest: EpochManifest, stage_index: int, backend: ExecutionBackendPort) -> StageModelPort:
        """The layers of `manifest.stages[stage_index]`, with the head's embedding or the tail's final norm and output
        head, after the partition check."""
        self.check_partition(manifest)
        config = self._config(manifest.model_id)
        stage = manifest.stages[stage_index]
        weights = self._weights(manifest, stage_index, backend.device_group()[0])
        return StageModel(config, stage.layer_start, stage.layer_end, weights, backend)

    def load_drafter(self, manifest: EpochManifest, backend: ExecutionBackendPort) -> DrafterPort:
        """The MTP drafter, for the coordinator's stage, the tail, after the partition check."""
        self.check_partition(manifest)
        config = self._config(manifest.model_id)
        weights = self._weights(manifest, manifest.coordinator_stage, backend.device_group()[0])
        return MtpDrafter(config, weights, backend)

    def graph_count(self, manifest: EpochManifest, stage_index: int) -> int:
        """None: a Qwen3.5 stage captures no graphs (`ArchitectureSpec.graph_steps`)."""
        return 0

    def activation_codec(self, model_id: str) -> CodecCuts | None:
        """None: no model here has a fitted activation codec."""
        return None

    def stage_tensor(self, name: str) -> torch.Tensor:
        """The tensor called `name` that the stage last loaded from its checkpoint holds, the same one the stage
        computes with; `NotLoadedError` when no checkpoint stage was loaded or it holds no such tensor."""
        if self._loaded is None:
            raise NotLoadedError(name)
        return self._loaded[1].tensor(name)

    def chat_text(self, model_id: str) -> ChatTextPort:
        """The chat text of `model_id`, its revision's own chat template (`Qwen35Config.revision`) over a tokenizer. A
        configuration with a pinned checkpoint tokenizes with the checkpoint's tokenizer, read from the folder the
        plugin was given and held to its pin, and a toy one with the byte-level tokenizer over its vocabulary; a
        vocabulary that can't hold the 256 bytes has no chat text."""
        config = self._config(model_id)
        checkpoint = self._checkpoints.get(model_id)
        if checkpoint is not None:
            tokenizer = pinned_tokenizer(self._folder, checkpoint)
        elif len(TOY_SPECIALS) + BYTE_COUNT > config.vocab_size:
            raise NoChatTextError(model_id, f"its {config.vocab_size} ids can't hold {BYTE_COUNT} bytes")
        else:
            tokenizer = byte_tokenizer(TOY_SPECIALS, config.vocab_size)
        tokens = TokenizerText(tokenizer, REASONING_END, reasoning_start=REASONING_START)
        return TemplateChatText(tokens, VENDOR / config.revision / TEMPLATE_FILE)

    def _weights(self, manifest: EpochManifest, stage_index: int, device: torch.device) -> WeightSource:
        """The weights of stage `stage_index` on `device`, seeded for a configuration without a checkpoint and read
        from the checkpoint's folder otherwise, once for the tail and its drafter, the load reported to the sink. A
        configuration with a checkpoint is refused by name when the plugin was given no folder."""
        config = self._config(manifest.model_id)
        checkpoint = self._checkpoints.get(manifest.model_id)
        if checkpoint is None:
            return SeededWeights(config, device=device)
        if self._folder is None:
            detail = f"{manifest.model_id} loads its weights from its checkpoint, and the plugin was given no folder"
            raise CheckpointError(CheckpointFault.FOLDER_NOT_GIVEN, detail)
        stage = manifest.stages[stage_index]
        key = (manifest.model_id, stage.layer_start, stage.layer_end)
        if self._loaded is None or self._loaded[0] != key:
            drafter = stage_index == manifest.coordinator_stage
            layers = range(stage.layer_start, stage.layer_end)
            weights = load_stage_weights(config, checkpoint, self._folder, layers, drafter=drafter, device=device)
            self._loaded = (key, weights)
            self._report_load(weights.report)
        return self._loaded[1]

    def _report_load(self, report: LoadReport) -> None:
        """One `engine.weights.loaded` event for a checkpoint load, its times in whole milliseconds, the files it
        read at once and the CPUs it found, and its weights digest by its first hex digits, after one
        `engine.pinning.refused` when the host would not pin every file's buffers the load planned, written when the
        plugin was given a sink."""
        if self._sink is None:
            return
        if report.files_at_once < report.planned_files_at_once:
            self._sink.emit(
                EventName.ENGINE_PINNING_REFUSED,
                planned_files_at_once=report.planned_files_at_once,
                files_at_once=report.files_at_once,
            )
        self._sink.emit(
            EventName.ENGINE_WEIGHTS_LOADED,
            file_count=report.file_count,
            byte_count=report.byte_count,
            load_ms=report.load_ns // _NS_PER_MS,
            read_ms=report.read_ns // _NS_PER_MS,
            hash_ms=report.hash_ns // _NS_PER_MS,
            read_wait_ms=report.read_wait_ns // _NS_PER_MS,
            copy_ms=report.copy_ns // _NS_PER_MS,
            files_at_once=report.files_at_once,
            usable_cpus=report.usable_cpus,
            weights_digest=report.weights_digest[:DIGEST_HEX],
        )

    @staticmethod
    def _config(model_id: str) -> Qwen35Config:
        config = CONFIGS.get(model_id)
        if config is None:
            detail = f"{model_id!r} is not one of {sorted(CONFIGS)}"
            raise PartitionError(PartitionFault.UNKNOWN_MODEL, detail)
        return config
