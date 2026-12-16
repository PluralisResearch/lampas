"""DeepSeek's reference model cut at one stage's layers, the oracle the gpu lane's checkpoint step records a real
stage against (`pluralis.testing.reference.deepseek_v4` loads DeepSeek's model and its kernels).

A real checkpoint's model does not fit one GPU (V4 Flash 0731 is 167 GB), so `ReferenceStage` cuts the reference at
one stage's layers: DeepSeek's `Block`s for the
layers, the embedding on the head, and on the tail the final norm, the output head and the stream collapse's
parameters, under the names DeepSeek's model gives them. Those are the lines of `Transformer.__init__` and
`Transformer.forward` for the stage's part, written here again, and a Transformer of no layers built on the meta
device first runs the constructor's lines that set model.py's module globals, which every `Linear` reads when it is
built. The cut loads the checkpoint itself, one file at a time: each file goes alone through DeepSeek's own
`convert.py`, and its output is read with safetensors' own reader into the cut by `load_state_dict`, which casts each
tensor into its parameter as DeepSeek's `load_model` does. Host memory then holds one file, and the oracle never
reads the plugin's tensors, so a conversion error in the plugin's loader cannot pass. Left out of the cut: DSpark,
whose rows are MODEL-3's.

`ReferenceStage.frames` runs verify frames on one state, rejected drafts included: a frame that keeps fewer positions
than it runs is rewound by putting every cache back as it was before the frame and running its kept positions again,
since DeepSeek's caches keep no room for a rewind. A cut computes one sequence after another the same way: each
sequence after the first starts from every cache put back as it was before the first, so a stage of a real checkpoint
loads once for many sequences.
"""

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any, Final, cast

import torch
from safetensors.torch import load_file  # pyright: ignore[reportUnknownVariableType]  # why: safetensors annotates its path as a PathLike without the type argument
from torch import Tensor

from pluralis.engine.plugins.deepseek_v4.config import V4Config
from pluralis.testing.reference.deepseek_v4 import CPU, IEEE, convert_checkpoint, load_reference, model_args

# why: the index of a sharded Hugging Face checkpoint, which names each tensor's file
INDEX: Final = "model.safetensors.index.json"


class StageLoadError(ValueError):
    """A checkpoint that does not give a stage reference exactly its parameters."""

    def __init__(self, detail: str) -> None:
        super().__init__(f"the stage reference cannot load its checkpoint: {detail}")


def _weight_map(path: Path) -> dict[str, str]:
    """The index's weight_map, each tensor's name to its file's name; an index that is not an object holding one, with
    every name and file a string, is refused by name."""
    index: object = json.loads(path.read_text(encoding="utf-8"))
    found = cast("dict[str, object]", index).get("weight_map") if isinstance(index, dict) else None
    entries = cast("dict[object, object]", found) if isinstance(found, dict) else {}
    if not entries or not all(isinstance(name, str) and isinstance(file, str) for name, file in entries.items()):
        detail = f"{path.name} holds no weight_map of tensor names to file names"
        raise StageLoadError(detail)
    return cast("dict[str, str]", entries)


@dataclass(frozen=True, slots=True, kw_only=True)
class VerifyFrame:
    """A verify frame a stage runs on one state: its first position, its tokens, and how many of them it keeps. The
    positions after the kept ones hold rejected drafts, and the next frame starts at `start + kept`."""

    start: int
    tokens: tuple[int, ...]
    kept: int


class StageInputError(ValueError):
    """A stage reference asked for rows it cannot compute: a stage that does not embed run without the previous
    stage's streams."""


class _Cut(torch.nn.Module):
    """DeepSeek's modules for one stage under the names DeepSeek's model gives them: the stage's `Block`s, the
    embedding on the head, and on the tail the final norm, the output head and the stream collapse's parameters, as
    `Transformer.__init__` in model.py (MIT) builds them."""

    def __init__(self, reference: ModuleType, args: Any, layers: range, *, embeds: bool, ends: bool) -> None:
        super().__init__()
        self.layers = torch.nn.ModuleDict({str(layer): reference.Block(layer, args) for layer in layers})
        self.embeds, self.ends = embeds, ends
        if embeds:
            self.embed = reference.ParallelEmbedding(args.vocab_size, args.dim)
        if ends:
            self.norm = reference.RMSNorm(args.dim, args.norm_eps)
            self.head = reference.ParallelHead(args.vocab_size, args.dim, args.norm_eps, args.hc_eps)
            with reference.set_dtype(torch.float32):
                self.hc_head_fn = torch.nn.Parameter(torch.empty(args.hc_mult, args.hc_mult * args.dim))
                self.hc_head_base = torch.nn.Parameter(torch.empty(args.hc_mult))
                self.hc_head_scale = torch.nn.Parameter(torch.empty(1))


class ReferenceStage:
    """DeepSeek's reference cut at the layers of one stage, built on `device` and loaded from a checkpoint's files.

    `load` reads each file the checkpoint's index names for one of the cut's parameters, through DeepSeek's own
    `convert.py`, one file at a time. `rows` then feeds one sequence one token at a time from position 0, as DeepSeek's
    decode loop does: the head embeds each token into the four streams, every stage runs its blocks, and the tail
    collapses the streams and computes the position's logits. `frames` feeds verify frames the same way, rejected
    drafts included: a frame that keeps fewer positions than it runs is rewound by putting back every cache as it was
    before the frame and running its kept positions again, since DeepSeek's caches keep no room for a rewind. Each
    call computes one sequence from position 0, and every call after the first starts from every cache put back as it
    was before the first call ran.
    """

    def __init__(self, config: V4Config, layers: range, *, device: torch.device = CPU) -> None:
        self._config = config
        self._device = device
        self._initial: dict[str, Tensor] | None = None
        torch.set_num_threads(1)
        if device.type == "cuda":
            torch.backends.cuda.matmul.fp32_precision = IEEE
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
        reference = load_reference(device.type)
        args = reference.ModelArgs(**model_args(config))
        # why: Transformer.__init__ sets model.py's module globals from ModelArgs, and every Linear reads them when it
        # is built; one of no layers and no drafter on the meta device runs those lines and allocates nothing
        with torch.device("meta"):
            reference.Transformer(reference.ModelArgs(**{**model_args(config), "n_layers": 0, "dspark_block_size": 0}))
        reference.precompute_freqs_cis.cache_clear()
        # why: under deterministic algorithms torch fills each new tensor, and it has no fill for fp4, the dtype the
        # reference gives a routed expert's weight; `load` overwrites every parameter before any is read
        torch.use_deterministic_algorithms(False)
        try:
            with torch.device(device), reference.set_dtype(torch.bfloat16):
                cut = _Cut(reference, args, layers, embeds=layers.start == 0, ends=layers.stop == config.n_layers)
        finally:
            torch.use_deterministic_algorithms(True)
        self._cut = cut.eval()

    def load(self, folder: Path, scratch: Path) -> None:
        """The cut's parameters from the checkpoint in `folder`. Each file its index names for one of them is linked
        alone into a folder under `scratch`, run through DeepSeek's `convert.py` there and read back with safetensors'
        reader, and the converted file is removed before the next. An index without a weight_map of tensor names to
        file names, a parameter no file gives, and a file that holds a tensor the cut lacks, are refused by name."""
        weight_map = _weight_map(folder / INDEX)
        wanted = {name for name, _ in self._cut.named_parameters()}
        unplaced = sorted(wanted - weight_map.keys())
        if unplaced:
            detail = f"{INDEX} places no file for {len(unplaced)} of its parameters, first {unplaced[0]!r}"
            raise StageLoadError(detail)
        loaded = set[str]()
        for file in sorted({weight_map[name] for name in wanted}):
            loaded |= self._load_file(folder / file, scratch, wanted)
        missing = sorted(wanted - loaded)
        if missing:
            detail = f"no converted file gives {len(missing)} of its parameters, first {missing[0]!r}"
            raise StageLoadError(detail)

    def _load_file(self, path: Path, scratch: Path, wanted: set[str]) -> set[str]:
        """The names of the tensors one checkpoint file gives the cut, once convert.py's output for that file alone is
        in the cut's parameters; a converted tensor outside `wanted`, the cut's parameter names, is refused."""
        source = scratch / "source"
        source.mkdir(parents=True, exist_ok=True)
        link = source / path.name
        link.symlink_to(path.resolve())
        converted = convert_checkpoint(source, scratch / "converted", self._config)
        state = load_file(converted)
        link.unlink()
        converted.unlink()
        unexpected = sorted(state.keys() - wanted)
        if unexpected:
            detail = f"{path.name} holds {len(unexpected)} tensors the stage lacks, first {unexpected[0]!r}"
            raise StageLoadError(detail)
        self._cut.load_state_dict(state, strict=False)
        return set(state)

    def rows(self, token_ids: Sequence[int], hidden: Tensor | None = None) -> Tensor:
        """Every position's output on the CPU: the streams [n, hc, dim] in bf16 the next stage takes, or on the tail
        the logits [n, vocab] in fp32, for one sequence from position 0. A stage that does not embed takes the previous
        stage's streams `hidden` [n, hc, dim]."""
        self._begin(embedded=hidden is None)
        reference = load_reference(self._device.type)
        with torch.device(self._device), reference.set_dtype(torch.bfloat16), torch.inference_mode():
            outputs = [
                self._position(position, token, None if hidden is None else hidden[position])
                for position, token in enumerate(token_ids)
            ]
        return torch.cat(outputs).cpu()

    def frames(self, frames: Sequence[VerifyFrame], hidden: Sequence[Tensor] | None = None) -> list[Tensor]:
        """Each frame's outputs on the CPU, every position it runs, as `rows` gives them, the frames run in order on
        one state from position 0, each starting where the one before stopped keeping. A stage that does not embed
        takes the previous stage's outputs of each frame, `hidden`. A frame that keeps fewer positions than it runs is
        rewound: every cache is put back as it was before the frame and the kept positions run again, so the next
        frame starts from the caches of the kept sequence alone."""
        self._begin(embedded=hidden is None)
        reference = load_reference(self._device.type)
        outputs: list[Tensor] = []
        with torch.device(self._device), reference.set_dtype(torch.bfloat16), torch.inference_mode():
            for index, frame in enumerate(frames):
                rows = None if hidden is None else hidden[index]
                before = self._caches() if frame.kept < len(frame.tokens) else None
                run = [
                    self._position(frame.start + offset, token, None if rows is None else rows[offset])
                    for offset, token in enumerate(frame.tokens)
                ]
                outputs.append(torch.cat(run).cpu())
                if before is not None:
                    self._restore(before)
                    for offset in range(frame.kept):
                        self._position(
                            frame.start + offset, frame.tokens[offset], None if rows is None else rows[offset]
                        )
        return outputs

    def _begin(self, *, embedded: bool) -> None:
        """Start a sequence at position 0: refuse a stage that does not embed without the previous stage's streams,
        keep every cache as it is before the first sequence, and put them back so before each later one."""
        if embedded and not self._cut.embeds:
            reason = "the stage needs the streams"
            raise StageInputError(reason)
        if self._initial is None:
            self._initial = self._caches()
        else:
            self._restore(self._initial)

    def _caches(self) -> dict[str, Tensor]:
        """A copy of every buffer of the cut, its caches and its compressors' open windows among them."""
        return {name: buffer.clone() for name, buffer in self._cut.named_buffers()}

    def _restore(self, caches: dict[str, Tensor]) -> None:
        """Every buffer of the cut put back as `caches` holds it."""
        for name, buffer in self._cut.named_buffers():
            buffer.copy_(caches[name])

    def _position(self, position: int, token: int, streams_in: Tensor | None) -> Tensor:
        """One position through the cut, as `Transformer.forward` in model.py (MIT) runs it for these layers, on the
        previous stage's streams for this position, `streams_in` [hc, dim], or on the token's embedding on the head."""
        cut, hc, dim = self._cut, self._config.hc_mult, self._config.dim
        ids = torch.tensor([[token]])
        if streams_in is None:
            streams = cut.embed(ids).unsqueeze(2).repeat(1, 1, hc, 1)
        else:
            streams = streams_in.reshape(1, 1, hc, dim).to(self._device)
        # why: DeepSeek's Block is untyped, and its hc_head is a method torch's Module type does not know
        blocks: list[Any] = list(cut.layers.values())
        for block in blocks:
            streams = block(streams, position, ids)
        if not cut.ends:
            return streams.reshape(1, hc, dim)
        collapsed = blocks[-1].hc_head(streams, cut.hc_head_fn, cut.hc_head_scale, cut.hc_head_base)
        return cut.head(cut.norm(collapsed))
