"""The MiMo-V2 plugin implements the `ModelPlugin` port for the configurations in `config.CONFIGS`.

Precedent: the Qwen3.5 and DeepSeek V4 plugins, which check a ring's partition before any layer is built, load a
pinned checkpoint's stage from the folder the plugin is given and report each load as one `engine.weights.loaded`
event. The tail holds the drafter. DFlash drafts through the target's output head on
the tail, so the coordinator, which drafts and verifies, is the tail. A window layer's ring is sized for the widest
frame before any profile is read, a prompt chunk of `state.PROMPT_CHUNK` positions, and a stage refuses a wider frame,
so a profile whose prefill chunk is wider is refused before any layer is built; a chunk may end anywhere
(`prefill_chunk_tile` 1). A round carries at most DFlash's block less its anchor, 7 drafts, and a profile that drafts
more is refused the same way, on every stage. The frames carry two tensors in bf16: the hidden rows [positions, hidden]
and the running sum of DFlash's fused taps [tapped positions, hidden], for the positions a draft reads (`model.py`).
The refusals are `plugins.partition`'s. A configuration
with a pinned checkpoint (`checkpoints`) loads a stage's weights from the checkpoint's folder, given when the plugin is
made, once for the tail and its drafter, which read the same output head and embedding; the others draw seeded
weights for the stage. On a CUDA device the layers run our norm and router kernels and DeepSeek's FP8 GEMM
(`kernels.mimo_layer`), which the plugin names before a stage's layers are built, the Triton kernels loaded there and
the GEMM built in the stage's warm-up, and each mixture of experts binds the fused routed-experts kernel as it is built
(`moe.py`); the CPU binds none. A stage runs each frame as a graph step of its width (`variants.py`),
so a CUDA backend is asked for graphs, and a stage whose kernels bind captures every width of its first slot as it
loads. The tail's drafter is DFlash (`drafter.py`), in eager torch on the backend's device. The chat text, which the
coordinator's endpoint renders and tokenizes with, is the revision's chat template over the checkpoint's pinned
tokenizer, or a toy's byte-level one (`chat`). Left out: the capabilities, which no part reads yet.
"""

from collections.abc import Mapping
from pathlib import Path
from typing import Final

import torch

from pluralis.contracts.frame import Dtype
from pluralis.contracts.manifest import EpochManifest
from pluralis.engine.config import MAX_SESSIONS
from pluralis.engine.kernels import mimo_attention, mimo_layer
from pluralis.engine.kernels.binding import KernelBinding
from pluralis.engine.plugins.chat_template import TemplateChatText
from pluralis.engine.plugins.chat_text import TokenizerText, byte_tokenizer, pinned_tokenizer
from pluralis.engine.plugins.checkpoint import Checkpoint, CheckpointError, CheckpointFault, LoadReport
from pluralis.engine.plugins.mimo_v2.attention import heads_of
from pluralis.engine.plugins.mimo_v2.chat import REASONING_END, REASONING_START, TEMPLATE_FILE, TOY_SPECIALS
from pluralis.engine.plugins.mimo_v2.checkpoint_weights import NotLoadedError, load_stage_weights
from pluralis.engine.plugins.mimo_v2.checkpoints import CHECKPOINTS
from pluralis.engine.plugins.mimo_v2.config import CONFIGS, VENDOR, MiMoConfig
from pluralis.engine.plugins.mimo_v2.drafter import DFlashDrafter
from pluralis.engine.plugins.mimo_v2.model import StageModel
from pluralis.engine.plugins.mimo_v2.state import PROMPT_CHUNK
from pluralis.engine.plugins.mimo_v2.variants import widths
from pluralis.engine.plugins.mimo_v2.weights import SeededWeights, WeightSource, stage_specs
from pluralis.engine.plugins.partition import PartitionError, PartitionFault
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
# units: positions. why: every layer runs a frame of any width up to `PROMPT_CHUNK`, so a chunk may end at any position
PREFILL_CHUNK_TILE: Final = 1
# units: nanoseconds per millisecond, since the load report's times are in nanoseconds and the event's in milliseconds
_NS_PER_MS: Final = 1_000_000


class MiMoV2Plugin:
    """The MiMo-V2 layer code at each configuration it holds, with seeded weights or with the weights of the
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
        self._loaded: tuple[tuple[str, int, int, torch.device], WeightSource] | None = None

    def spec(self, model_id: str) -> ArchitectureSpec:
        """The architecture of `model_id`: its layers, vocabulary and context, a frame's hidden row and running sum of
        the fused taps a position, each [hidden], the most drafts a round may carry, DFlash's block less its
        anchor, and its frames run as graph steps."""
        config = self._config(model_id)
        return ArchitectureSpec(
            layer_count=config.num_hidden_layers,
            vocab_size=config.vocab_size,
            max_positions=config.max_positions,
            position_shape=(config.hidden_size,),
            position_dtype=POSITION_DTYPE,
            tap_shape=(config.hidden_size,),
            draft_block_size=config.drafter.block_size - 1,
            recurrent_state=False,
            eos_token_ids=config.eos_token_ids,
            graph_steps=True,
            prefill_chunk_tile=PREFILL_CHUNK_TILE,
        )

    def check_partition(self, manifest: EpochManifest) -> None:
        """Refuse another model or layer count, a coordinator off the tail, a profile that drafts more than DFlash's
        block holds after its anchor and a prefill chunk wider than the window rings are sized for; the manifest's
        decoder has already checked that the stages cover the layers once, in order."""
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
        drafts, block = manifest.profile.draft_length, self.spec(manifest.model_id).draft_block_size
        if drafts > block:
            detail = f"the profile drafts {drafts} a round, DFlash's block holds {block} after its anchor"
            raise PartitionError(PartitionFault.DRAFT_LENGTH_ABOVE_BLOCK, detail)
        chunk = manifest.profile.prefill_chunk_positions
        if chunk > PROMPT_CHUNK:
            detail = f"the prefill chunk is {chunk} positions, above the {PROMPT_CHUNK} the window rings are sized for"
            raise PartitionError(PartitionFault.PREFILL_CHUNK_ABOVE_RING, detail)

    def stored_tensors(self, model_id: str, layers: range) -> frozenset[str]:
        """The checkpoint's names of the tensors the stage holding `layers` reads, the last stage with DFlash's, which
        the per-layer variant stores under the names the stage reads them by."""
        return frozenset(stage_specs(self._config(model_id), layers))

    def bind_kernels(self, model_id: str, device: torch.device) -> tuple[KernelBinding, ...]:
        """The kernels the layers run on `device`: the norm's and the router's Triton kernels, loaded, and DeepSeek's
        FP8 GEMM, which builds in the stage's warm-up (`mimo_layer.bindings`), and the attention's Triton kernels
        (`mimo_attention.bindings`), on a CUDA device; none on the CPU."""
        return _bind(self._config(model_id), device)

    def load_stage(self, manifest: EpochManifest, stage_index: int, backend: ExecutionBackendPort) -> StageModelPort:
        """The layers of `manifest.stages[stage_index]`, with the head's embedding or the tail's final norm and output
        head, after the partition check, so a ring the plugin refuses reads no checkpoint file. On a device whose
        kernels bind, the stage runs a frame of each width a session at the profile's K takes on its first slot before
        it's returned, which captures each width's graph on a backend with graphs (`StageModel.warm`)."""
        self.check_partition(manifest)
        config = self._config(manifest.model_id)
        stage = manifest.stages[stage_index]
        device = backend.device_group()[0]
        weights = self._weights(manifest, stage_index, device)
        # why: the kernels load and a stage they can't serve is refused before any layer is built, and every kernel
        # builds at the warm-up, so no build lands on a request
        bound = _bind(config, device)
        model = StageModel(config, stage.layer_start, stage.layer_end, weights, backend)
        if bound:
            model.warm(manifest.profile.draft_length)
        return model

    def graph_count(self, manifest: EpochManifest, stage_index: int) -> int:
        """The graphs the stage's backend may hold, after the partition check: a step for each frame width a session
        at the profile's K runs (`variants.widths`), for each of MAX_SESSIONS slots, and none for DFlash, which runs
        eagerly (`drafter.py`)."""
        del stage_index
        self.check_partition(manifest)
        return MAX_SESSIONS.value * len(widths(manifest.profile.draft_length))

    def load_drafter(self, manifest: EpochManifest, backend: ExecutionBackendPort) -> DrafterPort:
        """DFlash, for the coordinator's stage, the tail, after the partition check, which refuses a profile that
        drafts more than its block holds after its anchor; it reads the tail's weights, the ones its stage loaded."""
        self.check_partition(manifest)
        config = self._config(manifest.model_id)
        weights = self._weights(manifest, manifest.coordinator_stage, backend.device_group()[0])
        return DFlashDrafter(config, weights, backend)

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
        """The chat text of `model_id`, its revision's own chat template (`MiMoConfig.revision`) over a tokenizer. A
        configuration with a pinned checkpoint tokenizes with the checkpoint's tokenizer, read from the folder the
        plugin was given and held to its pin, and a toy one with the byte-level tokenizer over its vocabulary."""
        config = self._config(model_id)
        checkpoint = self._checkpoints.get(model_id)
        if checkpoint is None:
            tokenizer = byte_tokenizer(TOY_SPECIALS, config.vocab_size)
        else:
            tokenizer = pinned_tokenizer(self._folder, checkpoint)
        tokens = TokenizerText(tokenizer, REASONING_END, reasoning_start=REASONING_START)
        return TemplateChatText(tokens, VENDOR / config.revision / TEMPLATE_FILE)

    def _weights(self, manifest: EpochManifest, stage_index: int, device: torch.device) -> WeightSource:
        """The weights of stage `stage_index` on `device`, seeded for a configuration without a checkpoint and read
        from the checkpoint's folder otherwise, once for the tail and its drafter, the load reported to the sink. A
        configuration with a checkpoint is refused by name when the plugin was given no folder."""
        config = self._config(manifest.model_id)
        checkpoint = self._checkpoints.get(manifest.model_id)
        stage = manifest.stages[stage_index]
        layers = range(stage.layer_start, stage.layer_end)
        if checkpoint is None:
            return SeededWeights(config, device=device, layers=layers)
        if self._folder is None:
            detail = f"{manifest.model_id} loads its weights from its checkpoint, and the plugin was given no folder"
            raise CheckpointError(CheckpointFault.FOLDER_NOT_GIVEN, detail)
        key = (manifest.model_id, stage.layer_start, stage.layer_end, device)
        if self._loaded is None or self._loaded[0] != key:
            weights = load_stage_weights(config, checkpoint, self._folder, layers, device=device)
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
    def _config(model_id: str) -> MiMoConfig:
        config = CONFIGS.get(model_id)
        if config is None:
            detail = f"{model_id!r} is not one of {sorted(CONFIGS)}"
            raise PartitionError(PartitionFault.UNKNOWN_MODEL, detail)
        return config


def _bind(config: MiMoConfig, device: torch.device) -> tuple[KernelBinding, ...]:
    """`mimo_layer.bindings` for `config` on `device`, then `mimo_attention.bindings`."""
    return (
        *mimo_layer.bindings(device),
        *mimo_attention.bindings(heads_of(config), device),
    )
