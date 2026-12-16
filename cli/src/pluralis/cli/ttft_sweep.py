"""A time-to-first-token sweep on a kept ring (`tools/ttft-sweep`): every ring link shaped to one rate and one-way
delay (`ring_links`), each hop then measured against the shape, and one session part a prefill chunk width and arm,
each serving the workload through the coordinator's endpoint, so each request's time to first token is its first
content event (`bench_client`'s `ttft_s`). An arm is `table_ans`, prefill frames coded by the activation codec with the
table ANS (each frame with the cut's shared tables or its own, whichever is smaller), `nvcomp`, the same frames coded
with nvCOMP's ANS, or `raw`, the rows uncoded. An arm named twice at a width runs twice, numbered in order, so a raw
part before the coded ones and one after them bracket them and a drift over the session shows.

The terms come from a TOML file, tools/ttft-sweep.toml by default and tools/ttft-sweep-ablation.toml for the
ablation: the link's rate in Mbit/s of frames and its one-way delay, so a round trip adds twice it; the parts' label,
which names them; the chunk widths; the arms in order; each request's token limit, the workload's own when left out;
whether the stages pad their decode connections (`--decode-keep-warm`); and whether the sweep sets the ring up first
and takes the shape off last. The commands are `ring_session`'s, run in order from the repository root under `op run`
as `tools/ring-run` is, and the sweep stops at the first that fails.

Once a part's records come home, its time to first token goes in the sweep's table, RUN/ttft-sweep.tsv, by class (a
workload's `gates_label`, one a prompt length), its warm-ups (a class from `warmup`) left out: the requests, those that
gave no first token, the median and the 95th percentile by linear interpolation (`metrics.quantile`) and the slowest.
The report, RUN/ttft-sweep-LABEL.md, written at the sweep's end and by `--report` from the records already home,
compares each coded arm with raw at each width and class: the prompts paired by id, a prompt's raw time the mean of its
raw parts; the coded median over the raw median less one, with its one-sided 95% bounds from paired resamples
(`metrics.paired_comparison`, from `metrics.BOOTSTRAP_SEED`), coded faster where the upper bound is under zero and
slower where the lower bound is over it; the one-sided sign test of how many prompts coded served faster, held across
a width's classes by Holm's rule at 0.05; the table ANS against nvCOMP's ANS head to head; and the noise floor, the
first raw part against the last. A request with no first token counts as its part's slowest for that class.
`--dry-run` prints the commands and runs none.

    tools/ttft-sweep --place-dir PLACE --run-dir RUN --workload FILE [--config FILE] [--dry-run | --report]
"""

import argparse
import json
import math
import shlex
import subprocess
import sys
import tarfile
import tomllib
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from pluralis.cli import metrics
from pluralis.cli.lines import tell
from pluralis.cli.link_shape import MOST_DELAY_MS, MOST_MBIT_S

CONFIG: Final = Path("tools/ttft-sweep.toml")
SESSION: Final = ("-m", "pluralis.cli.ring_session")
# why: each arm's options on its part; a coded arm names its coder, so the arm holds whatever the model's default is
ARMS: Final = {
    "table_ans": ("--code-frames", "prefill", "--activation-coder", "table_ans"),
    "nvcomp": ("--code-frames", "prefill", "--activation-coder", "nvcomp"),
    "raw": (),
}
CONTROL: Final = "raw"
# why: the two coders compared head to head, the first the control
HEAD_TO_HEAD: Final = ("nvcomp", "table_ans")
TABLE: Final = "ttft-sweep.tsv"
# why: one report a label, so a session's two phases keep both
REPORT: Final = "ttft-sweep-{label}.md"
# why: where `ring_part.brought_home` leaves a part's records, its `bench run` folder inside as NAME/main
RECORDS: Final = "records/records.tar.gz"
REQUESTS: Final = "main/requests.jsonl"
WARMUP: Final = "warmup"
TAIL_QUANTILE: Final = 0.95
FAMILY_ALPHA: Final = 0.05


@dataclass(frozen=True, slots=True, kw_only=True)
class Sweep:
    """A sweep's terms: the shape's rate (Mbit/s of frames) and one-way delay (ms), the parts' label, the prefill
    chunk widths and arms in the order the parts run, each request's token limit (None for the workload's own),
    whether the stages pad their decode connections, and whether the sweep sets the ring up and unshapes it."""

    mbit_s: float
    delay_ms: float
    label: str
    prefill_chunks: tuple[int, ...]
    arms: tuple[str, ...]
    max_new_tokens: int | None
    decode_keep_warm: bool
    setup: bool
    unshape: bool


@dataclass(frozen=True, slots=True, kw_only=True)
class Part:
    """One part of the sweep: its name, arm, run of that arm at its width (from 1) and chunk width."""

    name: str
    arm: str
    run: int
    chunk: int


def read_sweep(path: Path) -> Sweep:
    """The sweep in the TOML file `path`, refused as `ValueError` with the term at fault: a rate or delay the shape
    refuses, a chunk width under 1, an arm other than `ARMS`'s, a label that isn't a plain word, or a token limit
    under 1."""
    terms = tomllib.loads(path.read_text(encoding="utf-8"))
    link, parts = terms["link"], terms["parts"]
    rate, delay = float(link["mbit_s"]), float(link["delay_ms"])
    if not 0 < rate <= MOST_MBIT_S or not 0 <= delay <= MOST_DELAY_MS:
        bounds = f"above 0 to {MOST_MBIT_S:g} Mbit/s and 0 to {MOST_DELAY_MS:g} ms"
        detail = f"{path}: a shape runs {bounds}, not {rate:g} Mbit/s and {delay:g} ms"
        raise ValueError(detail)
    chunks = tuple(int(chunk) for chunk in parts["prefill_chunks"])
    arms = tuple(str(arm) for arm in parts["arms"])
    if not chunks or min(chunks) < 1:
        detail = f"{path}: the prefill chunks {list(chunks)} must be widths of at least 1"
        raise ValueError(detail)
    unknown = [arm for arm in arms if arm not in ARMS]
    if not arms or unknown:
        detail = f"{path}: the arms {list(arms)} must be among {list(ARMS)}"
        raise ValueError(detail)
    label = str(parts.get("label", "ttft"))
    if not label.replace("-", "").isalnum():
        detail = f"{path}: the label {label!r} must be letters, digits and hyphens"
        raise ValueError(detail)
    tokens = parts.get("max_new_tokens")
    if tokens is not None and int(tokens) < 1:
        detail = f"{path}: max_new_tokens is {tokens}, at least 1 or left out for the workload's own"
        raise ValueError(detail)
    return Sweep(
        mbit_s=rate,
        delay_ms=delay,
        label=label,
        prefill_chunks=chunks,
        arms=arms,
        max_new_tokens=None if tokens is None else int(tokens),
        decode_keep_warm=bool(parts.get("decode_keep_warm", False)),
        setup=bool(parts.get("setup", True)),
        unshape=bool(parts.get("unshape", True)),
    )


def plan_parts(sweep: Sweep) -> list[Part]:
    """The sweep's parts in the order they run: each width's arms in turn, an arm named more than once at a width
    numbered by its runs, and named alone otherwise."""
    parts: list[Part] = []
    named = Counter(sweep.arms)
    for chunk in sweep.prefill_chunks:
        runs: Counter[str] = Counter()
        for arm in sweep.arms:
            runs[arm] += 1
            suffix = f"-{runs[arm]}" if named[arm] > 1 else ""
            name = f"{sweep.label}-{arm}{suffix}-c{chunk}"
            parts.append(Part(name=name, arm=arm, run=runs[arm], chunk=chunk))
    return parts


def commands(sweep: Sweep, place_dir: Path, run_dir: Path, workload: Path) -> list[tuple[Part | None, list[str]]]:
    """The sweep's `ring_session` command lines in order, each with the part it runs or None: the setup when asked,
    the shape, the links' measure, each part, the links' measure again, and the unshape when asked."""
    where = ["--place-dir", str(place_dir), "--run-dir", str(run_dir)]
    lines: list[tuple[Part | None, list[str]]] = []
    if sweep.setup:
        lines.append((None, ["setup", *where]))
    lines.append((None, ["shape", *where, "--mbit-s", f"{sweep.mbit_s:g}", "--delay-ms", f"{sweep.delay_ms:g}"]))
    lines.append((None, ["links", *where]))
    for part in plan_parts(sweep):
        line = ["part", *where, "--name", part.name, "--workload", str(workload), "--prefill-chunk", str(part.chunk)]
        if sweep.max_new_tokens is not None:
            line += ["--max-new-tokens", str(sweep.max_new_tokens)]
        line += ["--endpoint", *(["--decode-keep-warm"] if sweep.decode_keep_warm else []), *ARMS[part.arm]]
        lines.append((part, line))
    lines.append((None, ["links", *where]))
    if sweep.unshape:
        lines.append((None, ["unshape", *where]))
    return lines


def requests_of(run_dir: Path, name: str) -> list[dict[str, object]] | None:
    """The part `name`'s request records, read from its records archive without unpacking it; None when none came
    home."""
    archive = run_dir / "parts" / name / RECORDS
    if not archive.is_file():
        return None
    with tarfile.open(archive, "r:gz") as records:
        member = records.getmember(f"{name}/{REQUESTS}")
        handle = records.extractfile(member) if member.isfile() else None
        lines = [] if handle is None else handle.read().decode("utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def first_tokens(records: Sequence[Mapping[str, object]]) -> dict[str, dict[str, float]]:
    """Each measured class's time to first token in seconds, its warm-ups left out: the requests' ids mapped to their
    times, a request with no first token at its class's slowest; empty for a class none of whose requests gave one."""
    times: dict[str, dict[str, float | None]] = defaultdict(dict)
    for record in records:
        label = str(record["gates_label"])
        if not label.startswith(WARMUP):
            value = record.get("ttft_s")
            times[label][str(record["id"])] = None if value is None else float(str(value))
    out: dict[str, dict[str, float]] = {}
    for label, by_id in times.items():
        given = [value for value in by_id.values() if value is not None]
        slowest = max(given) if given else math.nan
        out[label] = {key: slowest if value is None else value for key, value in by_id.items()}
    return out


def class_rows(records: Sequence[Mapping[str, object]]) -> list[tuple[str, int, int, float, float, float]]:
    """Each measured class's row: its label, requests, requests with no first token, median, 95th percentile and
    slowest time to first token in seconds."""
    failed = Counter(
        str(record["gates_label"])
        for record in records
        if record.get("ttft_s") is None and not str(record["gates_label"]).startswith(WARMUP)
    )
    rows: list[tuple[str, int, int, float, float, float]] = []
    for label, by_id in sorted(first_tokens(records).items()):
        values = sorted(by_id.values())
        median = metrics.quantile(values, 0.5)
        tail = metrics.quantile(values, TAIL_QUANTILE)
        rows.append((label, len(values), failed[label], median or math.nan, tail or math.nan, values[-1]))
    return rows


def sign_test(faster: int, pairs: int) -> float:
    """The one-sided sign test's p-value: the chance of at least `faster` of `pairs` prompts serving faster when
    either arm is as likely to."""
    return sum(math.comb(pairs, count) for count in range(faster, pairs + 1)) / 2**pairs


def holm(p_values: Sequence[float], alpha: float = FAMILY_ALPHA) -> list[bool]:
    """Which of a family's hypotheses Holm's step-down rule rejects at `alpha` together."""
    order = sorted(range(len(p_values)), key=lambda index: p_values[index])
    rejected = [False] * len(p_values)
    for step, index in enumerate(order):
        if p_values[index] > alpha / (len(p_values) - step):
            break
        rejected[index] = True
    return rejected


def compare(control: Mapping[str, float], treatment: Mapping[str, float]) -> tuple[metrics.Paired, int, int]:
    """Treatment against control on the prompts both timed: the paired comparison, the prompts paired and how many
    served faster in the treatment."""
    keys = sorted(set(control) & set(treatment))
    pairs = [(control[key], treatment[key]) for key in keys]
    paired = metrics.paired_comparison([pairs], seed=metrics.BOOTSTRAP_SEED)
    return paired, len(pairs), sum(1 for low, high in pairs if high < low)


def said(paired: metrics.Paired) -> str:
    """The rule's reading of a comparison's bounds, for time to first token, where lower is better."""
    if paired.upper_bound is None or paired.lower_bound is None:
        return "no pairs"
    if paired.upper_bound < 0:
        return "faster"
    if paired.lower_bound > 0:
        return "slower"
    return "no difference shown"


def report(sweep: Sweep, run_dir: Path) -> str:
    """The sweep's report from the records home in `run_dir`: each part's classes, then each coded arm against raw
    and the noise floor at each width."""
    lines = [f"# Time to first token: {sweep.label}", ""]
    lines.append(f"Links shaped to {sweep.mbit_s:g} Mbit/s and {sweep.delay_ms:g} ms each way.")
    lines += ["", "| part | class | requests | no first token | p50 s | p95 s | slowest s |"]
    lines += ["|---|---|---|---|---|---|---|"]
    timed: dict[str, dict[str, dict[str, float]]] = {}
    for part in plan_parts(sweep):
        records = requests_of(run_dir, part.name)
        if records is None:
            lines.append(f"| {part.name} | not home | | | | | |")
            continue
        timed[part.name] = first_tokens(records)
        for label, count, failed, median, tail, slowest in class_rows(records):
            lines.append(f"| {part.name} | {label} | {count} | {failed} | {median:.3f} | {tail:.3f} | {slowest:.3f} |")
    for chunk in sweep.prefill_chunks:
        at = [part for part in plan_parts(sweep) if part.chunk == chunk and part.name in timed]
        lines += _width_lines(chunk, at, timed)
    return "\n".join(lines) + "\n"


def _width_lines(chunk: int, at: list[Part], timed: Mapping[str, Mapping[str, Mapping[str, float]]]) -> list[str]:
    """The report's lines at one width, from the parts `at` it whose records came home: each coded arm against raw,
    the table ANS against nvCOMP, and the noise floor; none without a raw part."""
    raws = [timed[part.name] for part in at if part.arm == CONTROL]
    if not raws:
        return []
    labels = sorted({label for raw in raws for label in raw})
    control: dict[str, dict[str, float]] = {}
    for label in labels:
        held = [set(raw.get(label, {})) for raw in raws]
        control[label] = {key: sum(raw[label][key] for raw in raws) / len(raws) for key in held[0].intersection(*held)}
    lines = ["", f"## Chunk {chunk}: each coded arm against raw", ""]
    lines += [
        "| arm | class | pairs | raw p50 s | arm p50 s | change | 95% bounds | reading | faster | sign p | Holm |"
    ]
    lines += ["|---|---|---|---|---|---|---|---|---|---|---|"]
    for arm in dict.fromkeys(part.arm for part in at if part.arm != CONTROL):
        runs = [timed[part.name] for part in at if part.arm == arm]
        lines += _arm_lines(arm, labels, control, runs[0])
    coded = {part.arm: timed[part.name] for part in at if part.arm in HEAD_TO_HEAD}
    if len(coded) == len(HEAD_TO_HEAD):
        control_arm, treatment_arm = HEAD_TO_HEAD
        lines += ["", f"{treatment_arm} against {control_arm}, the same prompts:", ""]
        for label in labels:
            paired, pairs, faster = compare(coded[control_arm].get(label, {}), coded[treatment_arm].get(label, {}))
            if pairs:
                bounds = f"{paired.lower_bound:+.1%} to {paired.upper_bound:+.1%}"
                lines.append(
                    f"- {label}: {paired.ratio:+.1%} ({bounds}), {said(paired)}; {faster}/{pairs} faster, "
                    f"sign p {sign_test(faster, pairs):.4f}"
                )
    if len(raws) > 1:
        lines += ["", "Noise floor, the last raw part against the first (its bounds must hold zero):", ""]
        for label in labels:
            paired, pairs, _ = compare(raws[0].get(label, {}), raws[-1].get(label, {}))
            if pairs:
                bounds = f"{paired.lower_bound:+.1%} to {paired.upper_bound:+.1%}"
                lines.append(f"- {label}: {paired.ratio:+.1%} ({bounds}), {said(paired)}")
    return lines


def _arm_lines(
    arm: str,
    labels: list[str],
    control: Mapping[str, Mapping[str, float]],
    run: Mapping[str, Mapping[str, float]],
) -> list[str]:
    """One coded arm's rows against raw at one width, a class a row, its sign tests held by Holm's rule across the
    width's classes."""
    results = [(label, *compare(control[label], run.get(label, {}))) for label in labels]
    held = holm([sign_test(faster, pairs) if pairs else 1.0 for _, _, pairs, faster in results])
    return [
        f"| {arm} | {label} | {pairs} | {paired.control_median:.3f} | {paired.treatment_median:.3f} | "
        f"{paired.ratio:+.1%} | {paired.lower_bound:+.1%} to {paired.upper_bound:+.1%} | {said(paired)} | "
        f"{faster}/{pairs} | {sign_test(faster, pairs):.4f} | {'yes' if rejected else 'no'} |"
        for (label, paired, pairs, faster), rejected in zip(results, held, strict=True)
        if pairs
    ]


def tabulate(run_dir: Path, part: Part) -> list[str]:
    """The table's lines of a part whose records came home, one a class."""
    records = requests_of(run_dir, part.name)
    if records is None:
        return [f"{part.name}\t{part.arm}\t{part.chunk}\t-\t0\t0\t-\t-\t-"]
    return [
        f"{part.name}\t{part.arm}\t{part.chunk}\t{label}\t{count}\t{failed}\t{median:.3f}\t{tail:.3f}\t{slowest:.3f}"
        for label, count, failed, median, tail, slowest in class_rows(records)
    ]


def main(argv: Sequence[str] | None = None) -> int:
    """Run the sweep, print it with --dry-run, or write its report from the records home with --report; the first
    failing command's status, else 0."""
    parser = argparse.ArgumentParser(prog="tools/ttft-sweep", description="Sweep a kept ring's time to first token.")
    parser.add_argument("--place-dir", type=Path, required=True, help="the placement run's folder")
    parser.add_argument("--run-dir", type=Path, required=True, help="the session's folder, new or empty for setup")
    parser.add_argument("--workload", type=Path, required=True, help="the prompts every part serves")
    parser.add_argument("--config", type=Path, default=CONFIG, help=f"the sweep's terms; {CONFIG} by default")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="print the commands and run none")
    mode.add_argument("--report", action="store_true", help="write the report from the records already home")
    args = parser.parse_args(argv)
    sweep = read_sweep(args.config)
    lines = commands(sweep, args.place_dir, args.run_dir, args.workload)
    if args.dry_run:
        for _, line in lines:
            tell(shlex.join(["tools/ring-run", *line]))
        return 0
    if not args.report:
        table = args.run_dir / TABLE
        for part, line in lines:
            tell(f"== {shlex.join(['tools/ring-run', *line])}")
            command = [sys.executable, *SESSION, *line]
            status = subprocess.run(command, check=False).returncode  # noqa: S603  # why: our own module, argv built here
            if status:
                tell(f"stopped: the command above exited {status}")
                return status
            if part is not None:
                if not table.exists():
                    table.write_text("part\tarm\tchunk\tclass\trequests\tno_first_token\tp50_s\tp95_s\tslowest_s\n")
                rows = tabulate(args.run_dir, part)
                with table.open("a", encoding="utf-8") as out:
                    out.write("".join(f"{row}\n" for row in rows))
                for row in rows:
                    tell(row)
    text = report(sweep, args.run_dir)
    (args.run_dir / REPORT.format(label=sweep.label)).write_text(text, encoding="utf-8")
    for line in text.splitlines():
        tell(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
