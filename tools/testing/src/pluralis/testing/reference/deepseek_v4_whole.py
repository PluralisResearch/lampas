"""DeepSeek's own V4 code over every GPU of one box, the teacher-forcing reference: it decodes each prompt's 512-token
continuation in batches as DeepSeek's `generate.py` does and writes the row of every continuation position through
the tail's own writer, so its rows pair with a test ring's.

Usage, from the checkout on the box, every GPU of it one rank of model parallelism:

    python -m pluralis.testing.reference.deepseek_v4_whole convert CHECKPOINT CONVERTED --ranks N [--model-id ID]
    python -m torch.distributed.run --nproc-per-node N -m pluralis.testing.reference.deepseek_v4_whole generate
        CONVERTED --workload FILE --out DIR [--temperature T] [--seed S] [--length L] [--max-batch B]
        [--prefill-tokens P] [--spread S] [--model-id ID]
    python -m torch.distributed.run --nproc-per-node N -m pluralis.testing.reference.deepseek_v4_whole force
        CONVERTED --continuations FILE --out DIR [--max-batch B] [--prefill-tokens P] [--spread S] [--model-id ID]

`convert` runs DeepSeek's own `convert.py` over the pinned checkpoint for N ranks, as DeepSeek's README runs it
(`deepseek_v4.convert_checkpoint`). `generate` reads a workload (`pluralis.cli.workload`) and decodes each prompt's
continuation of L tokens, 512 by default, greedily at temperature 0 or sampled at T = 1.0 with generate.py's
Gumbel-max draw and seed (33377335 unless `--seed` names another), every rank drawing the same numbers. `force` reads
the continuations an earlier `generate` wrote and feeds them, so a second hardware run (the held-out check) computes
its rows on the reference's own tokens. Each writes into `--out`, a new folder: `teacher-rows.bin`, the rows file the
tail writes (`pluralis.engine.stage.teacher_rows`), `continuations.jsonl`, one line a prompt with its ids, its
continuation and how it was drawn, and `run.json`, the box's GPUs, CPU, ranks, torch and each batch's prompts and
seconds.

The model is DeepSeek's `model.py` and `kernel.py` as the stage oracle loads them (`deepseek_v4.load_reference`: the
MoE gate's and the indexer's top-k in one total order, the indexer reading the plugin's widths at decode, and on a GPU
whose shared memory DeepSeek's sparse attention kernel outgrows the kit's plain-torch transcription of it), built for B
sequences under the oracle's settings (`deepseek_v4.empty_model`: deterministic algorithms, float32 products in IEEE
float32), and each rank loads its converted file with safetensors' `load_model`, as generate.py does, refusing a
parameter the file lacks or a tensor the model lacks. So the whole reference and the stage oracle share every
operator and differ in how they shard the model and batch its sequences, which TEACHER-3 holds to a margin. The loop is
generate.py's `generate` (MIT): prompts of a batch sit in one token tensor from position 0, the first forward prefills
the shortest prompt's length for all of them, and each later forward decodes one position, a position inside a
prompt or a forced continuation taking its given token over the model's. Changed from it: every continuation runs its
L tokens whatever it draws, an end-of-sequence token included, as a forced continuation names no stop token
(`coordinator.endpoint`), and the logits of each position from m - 1 to m + L - 2 are kept, m being the prompt's
length: the head's fp32 logits, the device's argmax and the teacher token's fp64 log-probability
(`stage.verifier.teacher_scores`), the teacher token being the continuation's next one. A batch takes prompts in order
of length, at most `--max-batch` of them, whose first forward holds at most `--prefill-tokens` positions and whose
lengths differ by at most `--spread`, since every position past the shortest prompt is one decode step for the whole
batch. Rank 0 keeps a batch's rows in host memory, B x L x vocab x 4 bytes, and writes each prompt's once its
continuation is whole, since its digest names every row; every rank computes, since each forward gathers the ranks.
The rows carry the verify path's code: each is one decode step's row, which is the verify path at K = 0. One model
decodes every batch, and each batch starts from every buffer put back as it was after the load (`Whole`), as
`ReferenceStage` starts each sequence, since a prefill shorter than a compressor's ratio leaves the previous batch's
open window in place. Every prompt and continuation token must be in the vocabulary, since the loop reads -1 as a
position to draw, and the temperature finite and at least 0.

The precedent is DeepSeek's `inference/generate.py` of V4 Flash 0731 (revision 7872f01b1d1f, MIT) for the loop, the
ranks and the seed, and llama.cpp's KL-divergence tool, whose base run saves every position's logits for the compared
run, for the rows. Left out: generate.py's tokenizer and chat encoding, since a workload holds its rendered ids, and
its interactive mode.
"""

import argparse
import json
import math
import os
import platform
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, cast

import msgspec
import torch
import torch.distributed as dist
from safetensors.torch import load_model  # pyright: ignore[reportUnknownVariableType]  # why: safetensors annotates its path as a PathLike without the type argument
from torch import Tensor

from pluralis.cli.lines import say
from pluralis.cli.models import gpu_environment
from pluralis.cli.workload import read_workload
from pluralis.engine.backends.system_clock import SystemClock
from pluralis.engine.executor import ForcedContinuation, TeacherPath
from pluralis.engine.plugins.deepseek_v4.config import CONFIGS, FLASH_0731_ID, V4Config
from pluralis.engine.stage.teacher_rows import TEACHER_ROWS_FILE, TeacherRows
from pluralis.engine.stage.verifier import teacher_scores
from pluralis.testing.reference.deepseek_v4 import convert_checkpoint, converted_file, empty_model, load_reference
from pluralis.testing.teacher import CONTINUATIONS_FILE, Continuation, read_continuations

RUN_FILE: Final = "run.json"
# why: the teacher-forced check's continuation, the reference's 512 tokens of each prompt
LENGTH: Final = 512
# why: generate.py's `torch.manual_seed(33377335)`, so a sampled continuation draws as DeepSeek's own run draws
GENERATE_SEED: Final = 33377335
# why: B x L x vocab x 4 bytes of host memory for a batch's rows, 4.2 GB at 16 x 512 x 129,280
MAX_BATCH: Final = 16
# units: positions. why: the first forward's activations grow with the batch's prompt positions; 32,768 keeps a V4
# Flash rank's prefill inside a 96 GB card beside its quarter of the weights
PREFILL_TOKENS: Final = 32_768
# units: positions. why: each position between a batch's shortest and longest prompt is one decode step of the whole
# batch, so lengths within 128 waste at most a quarter of a 512-token continuation's steps
SPREAD: Final = 128
# why: the path code a reference row carries; each is one decode step, the verify path at K = 0
REFERENCE_PATH: Final = TeacherPath.VERIFY
# why: generate.py's allocator setting, which keeps a long run's growing caches from fragmenting the card
EXPANDABLE: Final = "expandable_segments:True"


@dataclass(frozen=True, slots=True, kw_only=True)
class Asked:
    """One prompt a run decodes: its workload line's identity, its ids, and the continuation a force run feeds, None
    for a generate run."""

    id: str
    occurrence: int
    gates_label: str
    prompt_ids: tuple[int, ...]
    forced: tuple[int, ...] | None


class LoadError(ValueError):
    """A converted file that doesn't give the model exactly its parameters."""

    def __init__(self, path: Path, missing: Sequence[str], unexpected: Sequence[str]) -> None:
        names = [*missing[:1], *unexpected[:1]]
        super().__init__(
            f"{path}: {len(missing)} parameters missing and {len(unexpected)} tensors the model lacks, first {names}"
        )


class RunRefusedError(ValueError):
    """A run this command can't make: a prompt and its continuation past the model's positions, or a token outside
    its vocabulary."""


@dataclass(frozen=True, slots=True, kw_only=True)
class Decoded:
    """One prompt's continuation and, when the rows were kept, the rows of positions m - 1 to m + L - 2: the logits
    [L, vocab] fp32 on the host, the device's argmax and the teacher token's fp64 log-probability."""

    continuation: tuple[int, ...]
    logits: Tensor | None
    argmax: tuple[int, ...]
    logprobs: tuple[float, ...]


def decode(
    model: Any,
    prompts: Sequence[Sequence[int]],
    length: int,
    forced: Sequence[Sequence[int]] | None,
    *,
    device: torch.device,
    keep: bool,
) -> list[Decoded]:
    """Each prompt's continuation of `length` tokens, decoded on `device` in one batch as generate.py's `generate`
    decodes: the model's own draws, or `forced`'s tokens when given. With `keep`, each continuation position's row
    too. The model computes with `device` as torch's default device and bf16 as its default dtype, as generate.py
    sets them."""
    lengths = [len(prompt) for prompt in prompts]
    total = max(lengths) + length
    held: Tensor | None = None
    argmax = [[0] * length for _ in prompts]
    logprobs = [[0.0] * length for _ in prompts]
    with torch.device(device), load_reference(device.type).set_dtype(torch.bfloat16), torch.inference_mode():
        tokens = torch.full((len(prompts), total), -1, dtype=torch.long)
        for index, prompt in enumerate(prompts):
            given = [*prompt, *(forced[index] if forced is not None else ())]
            tokens[index, : len(given)] = torch.tensor(given, dtype=torch.long)
        given_mask = tokens != -1
        previous = 0
        for current in range(min(lengths), total):
            next_token, logits, _ = model.forward(tokens[:, previous:current], previous)
            tokens[:, current] = torch.where(given_mask[:, current], tokens[:, current], next_token)
            previous = current
            # why: the row at position current - 1 is a continuation row of each prompt whose continuation holds
            # position `current`, its teacher token the one there
            recording = [index for index, m in enumerate(lengths) if m <= current < m + length]
            if not keep or not recording:
                continue
            rows = logits[recording]
            teacher = cast("list[int]", tokens[recording, current].cpu().numpy().tolist())
            firsts, scores = teacher_scores(rows, teacher)
            if held is None:
                held = torch.empty((len(prompts), length, rows.size(-1)), dtype=rows.dtype, device="cpu")
            host = rows.cpu()
            for slot, index in enumerate(recording):
                offset = current - lengths[index]
                held[index, offset] = host[slot]
                argmax[index][offset], logprobs[index][offset] = firsts[slot], scores[slot]
        found = tokens.cpu()
    return [
        Decoded(
            continuation=tuple(cast("list[int]", found[index, m : m + length].numpy().tolist())),
            logits=None if held is None else held[index],
            argmax=tuple(argmax[index]),
            logprobs=tuple(logprobs[index]),
        )
        for index, m in enumerate(lengths)
    ]


class Whole:
    """DeepSeek's model and every buffer as it was after the load, its caches and its compressors' open windows,
    which each batch starts from."""

    def __init__(self, model: Any, device: torch.device) -> None:
        self._model = model
        self._device = device
        self._initial = {name: buffer.clone() for name, buffer in model.named_buffers()}

    def decode(
        self, prompts: Sequence[Sequence[int]], length: int, forced: Sequence[Sequence[int]] | None, *, keep: bool
    ) -> list[Decoded]:
        """`decode` of one batch on the model, every buffer put back as it was after the load first."""
        with torch.inference_mode():
            for name, buffer in self._model.named_buffers():
                buffer.copy_(self._initial[name])
        return decode(self._model, prompts, length, forced, device=self._device, keep=keep)


def refusal(asked: Sequence[Asked], length: int, config: V4Config) -> str | None:
    """Why a run can't decode these prompts: one whose prompt and continuation pass the model's positions, or whose
    prompt or forced continuation holds a token outside the vocabulary; None when it can."""
    for line in asked:
        named = f"{line.id}#{line.occurrence}"
        if len(line.prompt_ids) + length > config.max_positions:
            return f"{named}: its prompt and continuation pass the {config.max_positions} positions"
        tokens = (*line.prompt_ids, *(line.forced or ()))
        if not all(0 <= token < config.vocab_size for token in tokens):
            return f"{named}: a token outside the vocabulary of {config.vocab_size}"
    return None


def batches(lengths: Sequence[int], *, max_batch: int, prefill_tokens: int, spread: int) -> list[list[int]]:
    """The prompts' indices in batches, in order of length: each batch at most `max_batch` prompts, whose shortest
    length times their count is at most `prefill_tokens` (or one prompt alone), and whose lengths differ by at most
    `spread`."""
    order = sorted(range(len(lengths)), key=lambda index: (lengths[index], index))
    found: list[list[int]] = []
    for index in order:
        batch = found[-1] if found else []
        shortest = lengths[batch[0]] if batch else lengths[index]
        fits = (
            batch
            and len(batch) < max_batch
            and shortest * (len(batch) + 1) <= prefill_tokens
            and lengths[index] - shortest <= spread
        )
        if fits:
            batch.append(index)
        else:
            found.append([index])
    return found


def load_whole(
    config: V4Config, folder: Path, *, device: torch.device, rank: int, ranks: int, batch: int, temperature: float
) -> Any:
    """DeepSeek's model for `batch` sequences on `device`, drawing at `temperature`, its parameters from rank `rank` of
    `ranks` of the converted checkpoint in `folder`, read on the host by safetensors' `load_model` as generate.py
    reads them; `LoadError` when the file and the model don't hold the same names."""
    model = empty_model(config, device=device, batch=batch, temperature=temperature)
    path = converted_file(folder, rank, ranks)
    # why: under deterministic algorithms torch fills each new tensor, and it has no fill for fp4, the dtype the file
    # gives a routed expert's weight; load_model overwrites every tensor it makes with the file's bytes. It reads the
    # file on the host, as generate.py's call does, so the card never holds the file and the model at once
    torch.use_deterministic_algorithms(False)
    try:
        missing, unexpected = load_model(model, path, strict=False)
    finally:
        torch.use_deterministic_algorithms(True)
    if missing or unexpected:
        raise LoadError(path, sorted(missing), sorted(unexpected))
    return model.eval()


def write_rows(rows: TeacherRows, prompt: Sequence[int], decoded: Decoded) -> None:
    """One prompt's continuation rows, from position m - 1, through the tail's writer and its digests."""
    if decoded.logits is None:
        return
    forced = ForcedContinuation.of(prompt, decoded.continuation, REFERENCE_PATH)
    teacher = list(decoded.continuation)
    rows.write(forced, len(prompt) - 1, decoded.logits, teacher, list(decoded.argmax), list(decoded.logprobs))


def box_facts(ranks: int) -> dict[str, object]:
    """The box the run computed on: its GPUs by name, its CPU, the ranks, Python's and torch's versions."""
    info = Path("/proc/cpuinfo")
    named = info.read_text(encoding="utf-8").splitlines() if info.exists() else []
    cpu = next(
        (line.split(":", 1)[1].strip() for line in named if line.startswith("model name")), platform.processor()
    )
    gpus = [torch.cuda.get_device_name(index) for index in range(torch.cuda.device_count())]
    return {"gpus": gpus, "cpu": cpu, "ranks": ranks, "python": platform.python_version(), "torch": torch.__version__}


def parse_arguments(argv: Sequence[str]) -> argparse.Namespace:
    """The command line of `convert`, `generate` and `force`."""
    parser = argparse.ArgumentParser(
        prog="python -m pluralis.testing.reference.deepseek_v4_whole",
        description="DeepSeek's own V4 code over one box's GPUs: the teacher-forcing reference's rows.",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    converting = commands.add_parser("convert", help="DeepSeek's convert.py for N ranks")
    converting.add_argument("checkpoint", type=Path, help="the pinned checkpoint's folder")
    converting.add_argument("converted", type=Path, help="the converted files' folder")
    converting.add_argument("--ranks", type=positive, required=True, help="ranks of model parallelism, the GPUs")
    for name, help_text in (("generate", "decode a workload's continuations"), ("force", "feed given continuations")):
        running = commands.add_parser(name, help=help_text)
        running.add_argument("converted", type=Path, help="the converted files' folder")
        running.add_argument("--out", type=Path, required=True, help="a new folder for the rows and the records")
        running.add_argument("--max-batch", type=positive, default=MAX_BATCH, help="the most prompts a batch decodes")
        running.add_argument(
            "--prefill-tokens", type=positive, default=PREFILL_TOKENS, help="the most positions a batch prefills"
        )
        running.add_argument("--spread", type=count, default=SPREAD, help="the most a batch's prompt lengths differ")
        if name == "generate":
            running.add_argument("--workload", type=Path, required=True, help="the prompts, a workload file")
            running.add_argument("--temperature", type=temperature, default=0.0, help="0 is greedy; 1.0 samples")
            running.add_argument("--seed", type=int, default=GENERATE_SEED, help="the draws' seed, generate.py's")
            running.add_argument("--length", type=positive, default=LENGTH, help="each continuation's tokens")
        else:
            running.add_argument("--continuations", type=Path, required=True, help="a generate run's continuations")
    for command in commands.choices.values():
        command.add_argument("--model-id", default=FLASH_0731_ID, choices=sorted(CONFIGS), help="the model")
    return parser.parse_args(argv)


def requested(args: argparse.Namespace) -> tuple[list[Asked], int, float, int]:
    """The prompts a run decodes, with the continuations' length, the temperature and the seed: a generate run's
    from its workload and its options, a force run's from the continuations file."""
    if args.command == "force":
        lines = read_continuations(args.continuations)
        asked = [
            Asked(
                id=line.id,
                occurrence=line.occurrence,
                gates_label=line.gates_label,
                prompt_ids=line.prompt_ids,
                forced=line.continuation,
            )
            for line in lines
        ]
        return asked, len(lines[0].continuation), lines[0].temperature, lines[0].seed
    asked = [
        Asked(
            id=line.id,
            occurrence=line.occurrence,
            gates_label=line.gates_label,
            prompt_ids=line.prompt_ids,
            forced=None,
        )
        for line in read_workload(args.workload)
    ]
    return asked, args.length, args.temperature, args.seed


def run(args: argparse.Namespace) -> int:
    """`generate` or `force`: every prompt's continuation decoded on this rank's GPU, rank 0 writing the rows, the
    continuations and the run's record into `--out`."""
    for name, value in (*gpu_environment("cuda").items(), ("PYTORCH_CUDA_ALLOC_CONF", EXPANDABLE)):
        os.environ.setdefault(name, value)
    ranks, rank = int(os.environ.get("WORLD_SIZE", "1")), int(os.environ.get("RANK", "0"))
    if ranks > 1:
        dist.init_process_group("nccl")
    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", "0")))
    torch.cuda.set_device(device)
    config: V4Config = CONFIGS[args.model_id]
    asked, length, temperature, seed = requested(args)
    refused = refusal(asked, length, config)
    if refused is not None:
        raise RunRefusedError(refused)
    torch.manual_seed(seed)  # pyright: ignore[reportUnknownMemberType]  # why: torch leaves the seed's parameter unannotated
    forcing = args.command == "force"
    loaded = load_whole(
        config,
        args.converted,
        device=device,
        rank=rank,
        ranks=ranks,
        batch=args.max_batch,
        temperature=0.0 if forcing else temperature,
    )
    whole = Whole(loaded, device)
    plan = batches(
        [len(line.prompt_ids) for line in asked],
        max_batch=args.max_batch,
        prefill_tokens=args.prefill_tokens,
        spread=args.spread,
    )
    keep = rank == 0
    if keep:
        args.out.mkdir(parents=True, exist_ok=False)
    rows = TeacherRows(args.out / TEACHER_ROWS_FILE, args.model_id, SystemClock())
    encoder = msgspec.json.Encoder()
    timings: list[dict[str, object]] = []
    started = time.monotonic()
    for number, batch in enumerate(plan):
        began = time.monotonic()
        chosen = [asked[index] for index in batch]
        forced = [line.forced or () for line in chosen] if forcing else None
        decoded = whole.decode([line.prompt_ids for line in chosen], length, forced, keep=keep)
        seconds = time.monotonic() - began
        timings.append({"prompts": [f"{line.id}#{line.occurrence}" for line in chosen], "seconds": seconds})
        if not keep:
            continue
        with (args.out / CONTINUATIONS_FILE).open("ab") as written:
            for line, result in zip(chosen, decoded, strict=True):
                write_rows(rows, line.prompt_ids, result)
                record = Continuation(
                    id=line.id,
                    occurrence=line.occurrence,
                    gates_label=line.gates_label,
                    prompt_ids=line.prompt_ids,
                    continuation=result.continuation,
                    temperature=temperature,
                    seed=seed,
                )
                written.write(encoder.encode(record) + b"\n")
        say(f"batch {number + 1} of {len(plan)}: {len(batch)} prompts in {seconds:.1f} s")
    if keep:
        record = {
            "command": args.command,
            "model_id": args.model_id,
            "length": length,
            "temperature": temperature,
            "seed": seed,
            "settings": {"max_batch": args.max_batch, "prefill_tokens": args.prefill_tokens, "spread": args.spread},
            "box": box_facts(ranks),
            "prompts": len(asked),
            "seconds": time.monotonic() - started,
            "batches": timings,
        }
        (args.out / RUN_FILE).write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    if ranks > 1:
        dist.destroy_process_group()
    return 0


def temperature(text: str) -> float:
    """A temperature, finite and at least 0; argparse turns the `ValueError` into a usage error."""
    value = float(text)
    if not math.isfinite(value) or value < 0:
        raise ValueError(text)
    return value


def count(text: str) -> int:
    """An option that counts, an integer of at least 0; argparse turns the `ValueError` into a usage error."""
    value = int(text)
    if value < 0:
        raise ValueError(text)
    return value


def positive(text: str) -> int:
    """An option of at least 1; argparse turns the `ValueError` into a usage error."""
    value = count(text)
    if value == 0:
        raise ValueError(text)
    return value


def main(argv: Sequence[str]) -> int:
    """Run one command and return its exit status, 0 once its files are written."""
    args = parse_arguments(argv)
    if args.command == "convert":
        convert_checkpoint(args.checkpoint, args.converted, CONFIGS[args.model_id], ranks=args.ranks)
        say(f"converted for {args.ranks} ranks into {args.converted}")
        return 0
    return run(args)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
