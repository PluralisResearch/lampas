"""The E2E-1 workload: its gate, its calibration prompts and its diagnostics, rendered with each model's own chat text,
tokenized offline and pinned.

    python -m pluralis.testing.e2e_workload --sources DIR --model ID=FOLDER ... --out DIR [--unpinned ID ...]

The gate is 50 prose prompts (Arena-Hard-v2's creative writing, its upstream `question.jsonl`, whose categories
DeepSpec's conversion dropped), 50 reasoning (MATH-500), 50 novel code (LiveCodeBench) and 50 agentic turns
(SWE-rebench OpenHands episodes with their real tool observations), with 20 canonical code (HumanEval) as the
diagnostic class beside them; the calibration set is 25 more of each of the four gate classes, drawn from the same
populations and kept apart from the gate's; the diagnostics are gsm8k 50, aime25 30, mbpp's 256 distinct prompts of
its 257 rows, mt-bench 80 and alpaca 50. DeepSpec's sets are its `eval_datasets` files at 005e03b (MIT), read as its
evaluator reads them, first turn only. An episode's turn is its messages cut after the deepest tool result that
leaves the prompt within the context, so the model's next turn is the agent's; its tools are the episode's. The class
is the label each line takes from its population here, before any measurement, never one inferred from acceptance.

Each population is drawn in a seeded order (SEED and the draw's position) and a prompt is kept only when its rendered
ids under every model the build names fit the benchmark context (`bench_sets.BENCHMARK_POSITIONS`, 8,192 positions,
whatever context a model is served at) with FIT_NEW_TOKENS after them, the larger of E2E-1's 256 output tokens and the
teacher-forced pass's 512-token continuations; the first kept fill the gate, the next the calibration set. A prompt
whose ids under the first model repeat one already kept, or an episode of an issue already kept, is passed over, so no
prompt is in two sets. Every model renders the same prompts, each with its own chat text over its pinned tokenizer,
read from FOLDER (`model_plugin(...).chat_text`), so a line's ids are those the endpoint renders its messages to. Each
line is in the previous harness's format (`pluralis.cli.workload`) with its `messages`, its `tools` for an agentic
turn, the model card's sampling (temperature 1.0, top-p 1.0, 0.95 on an agentic turn), 256 new tokens, thinking on, its
own seed, its source and that source's licence.

Every source is checked against its SHA-256 before it is read (`SourceDigestError`). Each model's folder in DIR holds
`e2e-1.jsonl` (the gate's 200 and the 20 canonical), `calibration.jsonl` and `diagnostics.jsonl`, and `manifest.json`
with each file's SHA-256 and the licences it draws from, every source's pin and the build's constants, so two builds
from the same sources give the same digests. Left out: mt-bench's second turns, whose prompt holds the model's own
answer to the first and so has no offline rendering.

The same build writes the long-output set (`long.jsonl`) and the time-to-first-token (TTFT) set (`ttft.jsonl`) for the
first launch's benchmark sessions, each prompt chosen or cut as `bench_sets` says: a long line is its calibration line
with its own cap, a TTFT line one user message of its slice of the SWE-rebench episodes' tool results, joined by
newlines in file order, with its slice's characters (`source_chars`). Each written file is held to its SHA-256 in
BUILT, by model folder and name, and one that differs, or has none while `--unpinned` doesn't name its model (a build
deriving that model's missing pins), is refused before anything is written (`BuiltDigestError`); a manifest names the
models built together, so none is pinned. The pinned build is V4 Flash 0731 (V4 Pro 0813 reads the same files, as the
two share one tokenizer) beside Qwen3.8-27B, whose fit decided E2E-1's agentic draws, and MiMo-V2.6-Pro-RL, whose
renderings fit every prompt and episode cut the other two keep, so it changes none of their files:

    python -m pluralis.testing.e2e_workload --sources SOURCES --out OUT \\
        --model deepseek-ai/DeepSeek-V4-Flash-0731=V4_TOKENIZER_DIR --model qwen3.8-27b=QWEN_TOKENIZER_DIR \\
        --model mimo-v2.6-pro-rl=MIMO_TOKENIZER_DIR
"""

import argparse
import hashlib
import json
import random
import sys
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Final, cast

import msgspec

from pluralis.cli.gate_classes import GATE, Draw
from pluralis.contracts.chat import ChatRequest
from pluralis.contracts.limits import MAX_DRAFT_LENGTH
from pluralis.engine.plugins.registry import model_plugin
from pluralis.engine.ports import ChatTextPort
from pluralis.testing.bench_sets import (
    BENCHMARK_POSITIONS,
    MAX_SHIFTS,
    Cut,
    LongSet,
    TtftSet,
    check_lengths,
    long_selection,
    ttft_cuts,
)
from pluralis.testing.workload_pins import BUILT

# units: tokens. The most a prompt is followed by: E2E-1's 256 output tokens, X4's 512 teacher-forced ones
FIT_NEW_TOKENS: Final = 512
MAX_NEW_TOKENS: Final = 256
# why: the model card's sampling profile for the rate, and its top-p for agentic turns
TEMPERATURE, TOP_P, AGENTIC_TOP_P = 1.0, 1.0, 0.95
SEED: Final = 20261104
GATE_FILE, CALIBRATION_FILE, DIAGNOSTICS_FILE = "e2e-1.jsonl", "calibration.jsonl", "diagnostics.jsonl"
LONG_FILE, TTFT_FILE, MANIFEST_FILE = "long.jsonl", "ttft.jsonl", "manifest.json"
DEEPSPEC: Final = "https://raw.githubusercontent.com/deepseek-ai/DeepSpec/005e03b81cec38b7da6399833d609ee89a2587f2"
ARENA: Final = (
    "https://huggingface.co/datasets/lmarena-ai/arena-hard-auto/resolve/15f3746e21432264ce9b453999bde4f3c946d2e6"
)
EPISODES: Final = (
    "the first row group of nebius/SWE-rebench-openhands-trajectories at 35455389, by our extract_swe_rebench.py"
)


@dataclass(frozen=True, slots=True, kw_only=True)
class Source:
    """One source file: its path in the sources folder, its SHA-256, where it comes from and its licence."""

    path: str
    sha256: str
    origin: str
    licence: str


SOURCES: Final[Mapping[str, Source]] = {
    "arena-hard-v2": Source(
        path="arena-hard-auto/question.jsonl",
        sha256="6cfe75abb0e09cd39e7f9b0b18ea96d41be2d4d9ddf76dc1d07d78b6accb2039",
        origin=f"{ARENA}/data/arena-hard-v2.0/question.jsonl",
        licence="Apache-2.0",
    ),
    "math500": Source(
        path="deepspec/math500.jsonl",
        sha256="4f530d9d3126dca41c12a96e78ec0dd460b7202052ba86101c4da159cea33aac",
        origin=f"{DEEPSPEC}/eval_datasets/math500.jsonl",
        licence="MIT (MATH; DeepSpec's conversion MIT)",
    ),
    "livecodebench": Source(
        path="deepspec/livecodebench.jsonl",
        sha256="40ed536492f331ac27b3b68506072366ca1d3a304b92c31d822574e778c87318",
        origin=f"{DEEPSPEC}/eval_datasets/livecodebench.jsonl",
        licence="CC (livecodebench/code_generation_lite's card); DeepSpec's conversion MIT",
    ),
    "swe-rebench": Source(
        path="swe-rebench/episodes.jsonl",
        sha256="fbaa5a10e967aa00cc2e50cd691e1b937dfc7413f430f5f231851e20f236db85",
        origin=EPISODES,
        licence="CC-BY-4.0",
    ),
    "swe-rebench-tools": Source(
        path="swe-rebench/tools.json",
        sha256="814b5c1d5da6e05a23d40f388ad732f4a858f27074818b77a7a0d68a520d9738",
        origin=EPISODES,
        licence="CC-BY-4.0",
    ),
    "humaneval": Source(
        path="deepspec/humaneval.jsonl",
        sha256="7aaed6a3987007ecee4851ee4572fde214aa2a36ae83fa21be9c5f443aa71675",
        origin=f"{DEEPSPEC}/eval_datasets/humaneval.jsonl",
        licence="MIT",
    ),
    "gsm8k": Source(
        path="deepspec/gsm8k.jsonl",
        sha256="63330a20a17f416fdfca978ebcd5124f8da5546affb3a079b65a6e8daf42b41f",
        origin=f"{DEEPSPEC}/eval_datasets/gsm8k.jsonl",
        licence="MIT",
    ),
    "aime25": Source(
        path="deepspec/aime25.jsonl",
        sha256="b8835996839caa1d982c5bb9ecaeca636424f0b8ed9f33a40b084feb1c1766d0",
        origin=f"{DEEPSPEC}/eval_datasets/aime25.jsonl",
        licence="CC-BY-NC-SA-4.0",
    ),
    "mbpp": Source(
        path="deepspec/mbpp.jsonl",
        sha256="019b981f7122e39ce58866cf93f4206511c72532cb537bbaf298753a0f128ba7",
        origin=f"{DEEPSPEC}/eval_datasets/mbpp.jsonl",
        licence="CC-BY-4.0",
    ),
    "mt-bench": Source(
        path="deepspec/mt-bench.jsonl",
        sha256="df05defbcea350dff39f7d2996a7cba8a029e6e06069dfcdab11ceb998d743b0",
        origin=f"{DEEPSPEC}/eval_datasets/mt-bench.jsonl",
        licence="Apache-2.0",
    ),
    "alpaca": Source(
        path="deepspec/alpaca.jsonl",
        sha256="c1f1623ac08e4c4f024604bb2689a024963eb7eb9dbbc29e57dda5a11d87e07b",
        origin=f"{DEEPSPEC}/eval_datasets/alpaca.jsonl",
        licence="CC-BY-NC-4.0",
    ),
}


DIAGNOSTICS: Final = (
    Draw(source="gsm8k", label="reasoning", count=50),
    Draw(source="aime25", label="reasoning", count=30),
    # why: mbpp's 257 rows hold 256 distinct prompts, rows 22 and 80 the same text
    Draw(source="mbpp", label="novel code", count=256),
    Draw(source="mt-bench", label="prose", count=80),
    Draw(source="alpaca", label="prose", count=50),
)


@dataclass(frozen=True, slots=True, kw_only=True)
class Candidate:
    """A prompt of a population: its row there, its messages, its tools, and the issue it comes from, if any."""

    row: int
    messages: tuple[dict[str, object], ...]
    tools: tuple[dict[str, object], ...] = ()
    issue: str | None = None


class SourceDigestError(ValueError):
    """A source file that is missing or whose SHA-256 is not its pin's."""

    def __init__(self, path: Path, found: str | None, pinned: str) -> None:
        super().__init__(f"{path}: SHA-256 {found or 'of no file'}, pinned {pinned}; nothing is built")


class ShortPopulationError(ValueError):
    """A population that holds fewer prompts fitting the context than its draw asks for."""

    def __init__(self, draw: Draw, kept: int) -> None:
        super().__init__(f"{draw.source}: {kept} prompts fit, {draw.count + draw.calibration} asked")


class BuiltDigestError(ValueError):
    """A built file whose SHA-256 isn't its pin's, or that has no pin while its model isn't unpinned, so a run's
    files would no longer be the ones the build gives."""

    def __init__(self, path: str, found: str, pinned: str | None, model: str) -> None:
        action = "" if pinned else f", unless --unpinned {model} derives its pins"
        super().__init__(f"{path}: SHA-256 {found}, pinned {pinned or 'none'}; nothing is written{action}")


def checked(sources: Path, source: Source) -> bytes:
    """The source's bytes once their SHA-256 is its pin's."""
    path = sources / source.path
    data = path.read_bytes() if path.is_file() else None
    found = hashlib.sha256(data).hexdigest() if data is not None else None
    if data is None or found != source.sha256:
        raise SourceDigestError(path, found, source.sha256)
    return data


def _lines(data: bytes) -> list[dict[str, object]]:
    """A JSONL file's objects, as DeepSpec's loader reads them: newlines only, blank lines skipped."""
    return [json.loads(line) for line in data.decode("utf-8").split("\n") if line.strip()]


def _user(text: object) -> tuple[dict[str, object], ...]:
    return ({"role": "user", "content": str(text)},)


def population(name: str, sources: Path, pins: Mapping[str, Source]) -> list[Candidate]:
    """The candidates of population `name`, in their source's order."""
    rows = _lines(checked(sources, pins[name]))
    if name == "arena-hard-v2":
        return [
            Candidate(row=i, messages=_user(r["prompt"]))
            for i, r in enumerate(rows)
            if r["category"] == "creative_writing"
        ]
    if name == "swe-rebench":
        tools = tuple(cast("list[dict[str, object]]", json.loads(checked(sources, pins["swe-rebench-tools"]))))
        return [
            Candidate(
                row=i,
                messages=tuple(cast("list[dict[str, object]]", r["messages"])),
                tools=tools,
                issue=str(r["instance_id"]),
            )
            for i, r in enumerate(rows)
        ]
    return [Candidate(row=i, messages=_user(cast("list[str]", r["turns"])[0])) for i, r in enumerate(rows)]


def _ids(text: ChatTextPort, model_id: str, messages: Sequence[dict[str, object]], tools: Sequence[object]) -> int:
    request = msgspec.convert({"model": model_id, "messages": messages, "tools": tools}, ChatRequest)
    return len(text.prompt_ids(request))


@dataclass(frozen=True, slots=True, kw_only=True)
class Model:
    """A model the build renders for: its chat text and its served positions."""

    text: ChatTextPort
    positions: int


def fitted(candidate: Candidate, models: Mapping[str, Model], new_tokens: int) -> Candidate | None:
    """The candidate cut to fit every model's served positions with `new_tokens` after it, or None when no cut does: a
    single turn fits whole or not at all, and an episode is cut after its deepest tool result that fits, its rendered
    length growing with its turns."""

    def fits(messages: Sequence[dict[str, object]]) -> bool:
        return all(
            _ids(m.text, model, messages, candidate.tools) <= m.positions - new_tokens for model, m in models.items()
        )

    if not candidate.tools:
        return candidate if fits(candidate.messages) else None
    cuts = [k for k in range(1, len(candidate.messages) + 1) if candidate.messages[k - 1]["role"] == "tool"]
    best = None
    for k in cuts:
        if not fits(candidate.messages[:k]):
            break
        best = k
    return (
        None
        if best is None
        else Candidate(
            row=candidate.row, messages=candidate.messages[:best], tools=candidate.tools, issue=candidate.issue
        )
    )


def drawn(
    draw: Draw, position: int, candidates: Sequence[Candidate], models: Mapping[str, Model], new_tokens: int
) -> list[Candidate]:
    """The draw's prompts in its seeded order, the gate's (or the diagnostics') first and the calibration's after,
    each leaving `new_tokens` of every model's positions; `ShortPopulationError` when too few fit."""
    order = list(candidates)
    random.Random(SEED + position).shuffle(order)  # noqa: S311  # why: a reproducible draw, not a secret
    first = next(iter(models))
    kept: list[Candidate] = []
    seen: set[str] = set()
    for candidate in order:
        cut = fitted(candidate, models, new_tokens)
        if cut is None:
            continue
        key = cut.issue or _digest(_render(models[first].text, first, cut))
        if key in seen:
            continue
        seen.add(key)
        kept.append(cut)
        if len(kept) == draw.count + draw.calibration:
            return kept
    raise ShortPopulationError(draw, len(kept))


def _render(text: ChatTextPort, model_id: str, candidate: Candidate) -> tuple[int, ...]:
    request = msgspec.convert(
        {"model": model_id, "messages": candidate.messages, "tools": candidate.tools}, ChatRequest
    )
    return text.prompt_ids(request)


def _digest(ids: Sequence[int]) -> str:
    return hashlib.sha256(",".join(map(str, ids)).encode()).hexdigest()


def _seed(identity: str) -> int:
    """A line's seed, from the build's seed and the line's id, so the same prompt gets the same seed in every build."""
    return int.from_bytes(hashlib.sha256(f"{SEED}:{identity}".encode()).digest()[:6], "big")


def line(
    draw: Draw,
    candidate: Candidate,
    kind: str,
    model_id: str,
    text: ChatTextPort,
    licence: str,
    max_new: int = MAX_NEW_TOKENS,
) -> dict[str, object]:
    """One workload line of `candidate` for `model_id`, of set `kind`, asking for up to `max_new` new tokens."""
    identity = f"{draw.source}-{candidate.row:04d}"
    single = None if candidate.tools else candidate.messages[0]["content"]
    return {
        "id": identity,
        "occurrence": 0,
        "dataset": draw.source,
        "gates_label": draw.label,
        "set": kind,
        "prompt_ids": list(_render(text, model_id, candidate)),
        "prompt_text": single,
        "messages": list(candidate.messages),
        "tools": list(candidate.tools),
        "issue": candidate.issue,
        "seed": _seed(identity),
        "max_new": max_new,
        "temp": TEMPERATURE,
        "top_p": AGENTIC_TOP_P if candidate.tools else TOP_P,
        "thinking": True,
        "panel": False,
        "licence": licence,
    }


def tool_text(sources: Path, pins: Mapping[str, Source], name: str) -> str:
    """The tool results of every episode of population `name`, in file order, joined by newlines."""
    episodes = population(name, sources, pins)
    return "\n".join(str(m["content"]) for episode in episodes for m in episode.messages if m["role"] == "tool")


def ttft_lines(ttft: TtftSet, text: str, model_id: str, chat: ChatTextPort, licence: str) -> list[dict[str, object]]:
    """The TTFT set's lines for `model_id`, in `bench_sets.ttft_cuts`' order, each one user message of its slice of
    `text`, cut for `chat`'s rendering."""

    def rendered(content: str) -> tuple[int, ...]:
        return _render(chat, model_id, Candidate(row=0, messages=_user(content)))

    def one(cut: Cut) -> dict[str, object]:
        content = text[cut.start : cut.end]
        return {
            "id": cut.identity,
            "occurrence": 0,
            "dataset": ttft.source,
            "gates_label": cut.label,
            "set": "ttft",
            "prompt_ids": list(rendered(content)),
            "prompt_text": content,
            "messages": list(_user(content)),
            "tools": [],
            "issue": None,
            "source_chars": [cut.start, cut.end],
            "seed": _seed(cut.identity),
            "max_new": ttft.new_tokens,
            "temp": TEMPERATURE,
            "top_p": TOP_P,
            "thinking": True,
            "panel": False,
            "licence": licence,
        }

    return [one(cut) for cut in ttft_cuts(ttft, text, lambda content: len(rendered(content)))]


@dataclass(frozen=True, slots=True, kw_only=True)
class Recipe:
    """What a build draws: the sources' pins, the gate's and the diagnostics' draws, the tokens each of their prompts
    leaves room for, the long and TTFT sets, the SHA-256 each built file is held to, by model folder and name, and the
    models whose files with no pin are written, to derive their pins."""

    pins: Mapping[str, Source] = field(default_factory=lambda: SOURCES)
    gate: Sequence[Draw] = GATE
    diagnostics: Sequence[Draw] = DIAGNOSTICS
    new_tokens: int = FIT_NEW_TOKENS
    long: LongSet = field(default_factory=LongSet)
    ttft: TtftSet = field(default_factory=TtftSet)
    built: Mapping[str, Mapping[str, str]] = field(default_factory=lambda: BUILT)
    unpinned: frozenset[str] = frozenset()


RECIPE: Final = Recipe()


def build(
    sources: Path,
    folders: Mapping[str, Path | None],
    out: Path,
    recipe: Recipe = RECIPE,
    positions: Mapping[str, int] | None = None,
) -> dict[str, str]:
    """Write each model's five files and its manifest under `out/<model slug>`, each prompt fitting the benchmark
    context, BENCHMARK_POSITIONS, or each model's positions that `positions` names, with its set's new tokens after
    it; each file's
    SHA-256 by its path relative to `out`. Nothing is written when a file isn't its pin's, or has none and its model
    isn't in `recipe.unpinned` (`BuiltDigestError`), or a set can't be drawn or cut."""
    plugins = {model: model_plugin(model, folder) for model, folder in folders.items()}
    served = dict.fromkeys(plugins, BENCHMARK_POSITIONS) | dict(positions or {})
    models = {model: Model(text=plugin.chat_text(model), positions=served[model]) for model, plugin in plugins.items()}
    check_lengths(recipe.ttft, {model: rendering.positions for model, rendering in models.items()})
    draws = list(_draws(sources, recipe, models))
    calibration: dict[str, list[tuple[Draw, Candidate]]] = {}
    for draw, kept in draws:
        calibration.setdefault(draw.label, []).extend((draw, c) for c in kept[draw.count :])
    long = long_selection(recipe.long, calibration, lambda prompt, room: fitted(prompt[1], models, room) is not None)
    text = tool_text(sources, recipe.pins, recipe.ttft.source)
    built = {model: _files(recipe, model, rendering.text, draws, long, text) for model, rendering in models.items()}
    encoded = {model: {name: _encode(lines) for name, lines in files.items()} for model, files in built.items()}
    for model, files in encoded.items():
        pinned = recipe.built.get(_slug(model), {})
        for name, data in files.items():
            found, expected = hashlib.sha256(data).hexdigest(), pinned.get(name)
            if found != expected and (expected is not None or model not in recipe.unpinned):
                raise BuiltDigestError(f"{_slug(model)}/{name}", found, expected, model)
    digests: dict[str, str] = {}
    for model, files in encoded.items():
        folder = out / _slug(model)
        folder.mkdir(parents=True, exist_ok=False)
        manifest = _manifest(recipe, model, built[model], files, models)
        for name, data in [*files.items(), (MANIFEST_FILE, manifest)]:
            (folder / name).write_bytes(data)
            digests[f"{folder.name}/{name}"] = hashlib.sha256(data).hexdigest()
    return digests


def _slug(model: str) -> str:
    """A model's folder name: its id with each slash as two hyphens."""
    return model.replace("/", "--")


def _encode(lines: Sequence[dict[str, object]]) -> bytes:
    return "".join(json.dumps(item, sort_keys=True, ensure_ascii=False) + "\n" for item in lines).encode()


def _files(
    recipe: Recipe,
    model: str,
    chat: ChatTextPort,
    draws: Sequence[tuple[Draw, list[Candidate]]],
    long: Sequence[tuple[Draw, Candidate]],
    text: str,
) -> dict[str, list[dict[str, object]]]:
    """The lines of each of `model`'s five files, by name."""
    pins = recipe.pins
    files: dict[str, list[dict[str, object]]] = {GATE_FILE: [], CALIBRATION_FILE: [], DIAGNOSTICS_FILE: []}
    for draw, kept in draws:
        licence = pins[draw.source].licence
        name, kind = (GATE_FILE, "gate") if draw in recipe.gate else (DIAGNOSTICS_FILE, "diagnostic")
        files[name] += [line(draw, c, kind, model, chat, licence) for c in kept[: draw.count]]
        files[CALIBRATION_FILE] += [line(draw, c, "calibration", model, chat, licence) for c in kept[draw.count :]]
    files[LONG_FILE] = [
        line(draw, c, "long", model, chat, pins[draw.source].licence, recipe.long.new_tokens) for draw, c in long
    ]
    files[TTFT_FILE] = ttft_lines(recipe.ttft, text, model, chat, pins[recipe.ttft.source].licence)
    return files


def _manifest(
    recipe: Recipe,
    model: str,
    files: Mapping[str, Sequence[dict[str, object]]],
    encoded: Mapping[str, bytes],
    models: Mapping[str, Model],
) -> bytes:
    """The manifest of `model`'s files: its id, the served positions of every model it was fitted with, each file's
    SHA-256, line count and licences, every source's pin and the build's constants."""
    long, ttft = recipe.long, recipe.ttft
    manifest = {
        "model_id": model,
        "models_fitted": {name: m.positions for name, m in models.items()},
        "files": {
            name: {
                "sha256": hashlib.sha256(encoded[name]).hexdigest(),
                "lines": len(lines),
                "licences": sorted({str(item["licence"]) for item in lines}),
            }
            for name, lines in files.items()
        },
        "sources": {
            key: {"path": s.path, "sha256": s.sha256, "origin": s.origin, "licence": s.licence}
            for key, s in recipe.pins.items()
        },
        "constants": {
            "fit_new_tokens": recipe.new_tokens,
            "max_new_tokens": MAX_NEW_TOKENS,
            "seed": SEED,
            "max_draft_length": MAX_DRAFT_LENGTH,
            "long": asdict(long),
            "ttft": asdict(ttft) | {"max_shifts": MAX_SHIFTS},
        },
    }
    return (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode()


def _draws(sources: Path, recipe: Recipe, models: Mapping[str, Model]) -> Iterator[tuple[Draw, list[Candidate]]]:
    for position, draw in enumerate([*recipe.gate, *recipe.diagnostics]):
        candidates = population(draw.source, sources, recipe.pins)
        yield draw, drawn(draw, position, candidates, models, recipe.new_tokens)


def model_folder(text: str) -> tuple[str, Path]:
    """`ID=FOLDER` as argparse's type; argparse turns the `ValueError` into a usage error."""
    model, sep, folder = text.partition("=")
    if not sep or not model or not folder:
        raise ValueError(text)
    return model, Path(folder)


def main(argv: Sequence[str]) -> int:
    """Build the workload and print each file's SHA-256."""
    parser = argparse.ArgumentParser(
        prog="python -m pluralis.testing.e2e_workload", description="Build the E2E-1 workload."
    )
    parser.add_argument("--sources", type=Path, required=True, help="the folder holding every source at its path")
    parser.add_argument(
        "--model", type=model_folder, action="append", required=True, help="ID=FOLDER, the folder its tokenizer is in"
    )
    parser.add_argument("--out", type=Path, required=True, help="a new folder for each model's files")
    parser.add_argument("--unpinned", action="append", default=[], help="ID, a --model whose missing pins to derive")
    args = parser.parse_args(argv)
    if stray := sorted(set(args.unpinned) - {model for model, _ in args.model}):
        parser.error(f"--unpinned {', '.join(stray)} names no --model; give a model id as --model has it")
    digests = build(args.sources, dict(args.model), args.out, replace(RECIPE, unpinned=frozenset(args.unpinned)))
    sys.stdout.write("".join(f"{digest}  {path}\n" for path, digest in digests.items()))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
