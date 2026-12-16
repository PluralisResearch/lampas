"""The activation codec's plan: which cuts a stage codes its frames at, at which steps, from which state, and the
rings it refuses before any weight loads (`codec_plan`). A *cut* is the layer whose output a frame carries: a stage
decodes at the layer before its first and encodes at its last (`stage_cuts`). Its state is each of those cuts' file
and the embedding table's (`state_files`), unless the stage loads the checkpoint tensor the table equals, which it then
reads in its place; the stage fetch takes the same files (`pluralis.testing.codec_state`). The codec itself runs on a
CUDA device (`frames.activation_cuda`), whose symbols travel as `PLANES` byte planes coded by nvCOMP's ANS, or as int16
symbols coded by the table ANS (`frames.table_ans`), the model's choice (`CodecCuts.coder`); a coded frame's tensor
names the decoded symbols' bytes the same way under either.
"""

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Final

from pluralis.contracts.manifest import EpochManifest
from pluralis.contracts.plan import Operation
from pluralis.engine.ports import ActivationCoder, CodecCuts

FAMILY: Final = "activation_codec"
# units: rows; a frame's rows are padded up to the next, and a wider frame runs in blocks of the last
WIDTHS: Final = (8, 16, 32, 64, 128)
EMBEDDING_FILE: Final = "dsv4_embed.pt"
# why: an int16 symbol travels as a low and a high byte plane
PLANES: Final = 2


def widths(rows: int) -> tuple[int, ...]:
    """The graph widths a frame of up to `rows` rows meets: `WIDTHS` up to the first that holds them, whose width is
    the block a wider frame runs in."""
    last = next((index for index, width in enumerate(WIDTHS) if width >= rows), len(WIDTHS) - 1)
    return WIDTHS[: last + 1]


def graph_count(sides: int, max_rows: Mapping[Operation, int]) -> int:
    """The graphs a stage's codec holds: one for each of its `sides`, each operation it codes and each width that
    operation's frames meet."""
    return sides * sum(len(widths(rows)) for rows in max_rows.values())


def cut_file(cut: int) -> str:
    """The name of cut `cut`'s state file, as the codec team's fit writes it."""
    return f"b{cut}.pt"


class CodecFault(StrEnum):
    """Why a stage refuses to code its frames."""

    STATE_MISSING = "codec_state_missing"
    MEMORY_SHORT = "codec_memory_short"


class CodecRefusedError(ValueError):
    """A ring whose frames this stage can't code, refused by `fault` at start."""

    def __init__(self, fault: CodecFault, detail: str) -> None:
        self.fault = fault
        super().__init__(f"{fault.value}: {detail}")


class Side(StrEnum):
    """Which half of the codec a graph runs: the sender's or the receiver's."""

    ENCODE = "encode"
    DECODE = "decode"


def stage_cuts(layers: range, layer_count: int) -> tuple[int | None, int | None]:
    """The cut the stage holding `layers` of a model of `layer_count` layers decodes at, the layer before its first,
    and the cut it encodes at, its last layer; None for the head's decode and the tail's encode."""
    receive = None if layers.start == 0 else layers.start - 1
    send = None if layers.stop == layer_count else layers.stop - 1
    return receive, send


def own_embedding(cuts: CodecCuts, held: Collection[str]) -> str | None:
    """The checkpoint tensor a stage whose checkpoint tensors are `held` reads as the codec's embedding table, the one
    the state's table equals, or None when the stage reads the state's own file."""
    return cuts.shared_embedding if cuts.shared_embedding in held else None


def state_files(cuts: Sequence[int], *, embedding: str | None) -> list[str]:
    """The state files a stage coding at `cuts` reads: each cut's, and the embedding table's unless the stage reads
    its own checkpoint tensor `embedding` in its place."""
    return [*(cut_file(cut) for cut in cuts), *([] if embedding else [EMBEDDING_FILE])]


@dataclass(frozen=True, slots=True, kw_only=True)
class CodecPlan:
    """What a stage's activation codec loads: the state's folder, the cut it decodes at and the cut it encodes at
    (None on the head and on the tail), the checkpoint tensor it reads as the embedding table in place of the state's
    file (None to read the file), each side's step for each operation the profile codes, the most rows a frame of
    each operation holds, and the entropy coder of the symbols, the model's (`CodecCuts.coder`)."""

    folder: Path
    receive: int | None
    send: int | None
    embedding: str | None
    steps: dict[tuple[Side, Operation], float]
    max_rows: dict[Operation, int]
    coder: ActivationCoder = ActivationCoder.NVCOMP

    def files(self) -> list[str]:
        """The state files this codec reads from its folder."""
        cuts = [cut for cut in (self.receive, self.send) if cut is not None]
        return state_files(cuts, embedding=self.embedding)

    def graph_count(self) -> int:
        return graph_count((self.receive is not None) + (self.send is not None), self.max_rows)


def codec_plan(
    cuts: CodecCuts | None,
    manifest: EpochManifest,
    index: int,
    held: Collection[str] = frozenset(),
    *,
    coder: ActivationCoder | None = None,
) -> CodecPlan | None:
    """The codec stage `index` loads when the profile codes prefill or decode frames, None when it codes neither, its
    embedding table the stage's own where the checkpoint tensors it loads, `held`, hold the one the state's equals, its
    symbols coded with `coder` where the stage was started with one and with the model's own coder otherwise; a model
    without a fitted state, a cut without a step and a state file that isn't there are refused by name."""
    profile = manifest.profile
    operations = [
        operation
        for operation, coded in (
            (Operation.PREFILL, profile.code_prefill_frames),
            (Operation.DECODE, profile.code_decode_frames),
        )
        if coded
    ]
    if not operations:
        return None
    if cuts is None:
        detail = f"{manifest.model_id} has no fitted activation codec, so its frames can't be coded"
        raise CodecRefusedError(CodecFault.STATE_MISSING, detail)
    if cuts.state_folder is None:
        detail = "the stage has no checkpoint folder to read the activation codec's state from; start it with one"
        raise CodecRefusedError(CodecFault.STATE_MISSING, detail)
    stage = manifest.stages[index]
    receive, send = stage_cuts(range(stage.layer_start, stage.layer_end), manifest.stages[-1].layer_end)
    steps: dict[tuple[Side, Operation], float] = {}
    sides = [(side, cut) for side, cut in ((Side.DECODE, receive), (Side.ENCODE, send)) if cut is not None]
    for side, cut in sides:
        for operation in operations:
            step = codec_step(cuts, operation, cut, with_decode=Operation.DECODE in operations)
            if step is None:
                detail = f"the activation codec has no {operation.value} step at layer {cut}"
                raise CodecRefusedError(CodecFault.STATE_MISSING, detail)
            steps[side, operation] = step
    max_rows = {
        Operation.PREFILL: profile.prefill_chunk_positions,
        Operation.DECODE: profile.draft_length + 1,
    }
    plan = CodecPlan(
        folder=cuts.state_folder,
        receive=receive,
        send=send,
        embedding=own_embedding(cuts, held),
        steps=steps,
        max_rows={operation: max_rows[operation] for operation in operations},
        coder=cuts.coder if coder is None else coder,
    )
    missing = [name for name in plan.files() if not (plan.folder / name).is_file()]
    if missing:
        lacking = ", ".join(missing)
        detail = f"the activation codec's state in {plan.folder} lacks {lacking}; fetch the stage's state there"
        raise CodecRefusedError(CodecFault.STATE_MISSING, detail)
    return plan


def codec_step(cuts: CodecCuts, operation: Operation, cut: int, *, with_decode: bool = False) -> float | None:
    """The step of `operation`'s rows at `cut`: a prompt row's in a prefill frame, a generated row's in a decode
    frame. `with_decode` says the ring codes decode frames too, where a prompt row takes the step chosen beside the
    generated rows' (`CodecCuts.prompt_steps_with_decode`) when the model has such a table."""
    if operation is Operation.DECODE:
        return cuts.generated_steps.get(cut)
    paired = cuts.prompt_steps_with_decode if with_decode else None
    return (cuts.prompt_steps if paired is None else paired).get(cut)
