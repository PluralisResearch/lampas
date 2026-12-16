"""The report `python -m pluralis.testing.teacher compare` writes beside its JSON when a cell fails the validation
rule, so a person judges the failure before a session goes on (Erfan, 4 November: "I personally need to look at the
diff to make the judgment myself if it failed"). One Markdown file, written once: the check, both files, the cell's
KL median, KL p99 and mean |dNLL| against their bounds, then every decisive disagreement, with its prompt's workload
id and position, the text before it (the last CONTEXT_TOKENS tokens of the prompt and the forced continuation,
decoded), the teacher token, and each row's first REPORT_TOP tokens with their logits, fp64 probabilities and
top-two gap. The text comes from the reference run's continuations, matched to a row by its prompt's and
continuation's digests, and the model's own tokenizer, so the report shows what the model read."""

import math
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Final

import numpy as np
import torch

from pluralis.engine.executor import token_digest

if TYPE_CHECKING:
    from pluralis.testing.teacher import Comparison, Continuation, Rows

# units: tokens. why: about a paragraph of the text before a flip, enough to judge which token fits
CONTEXT_TOKENS: Final = 200
# units: tokens per row, the candidates a reader compares
REPORT_TOP: Final = 5

type Decode = Callable[[list[int]], str]


def write_report(
    out: Path,
    reference: "Rows",
    judged: "Rows",
    flips: Sequence[tuple[str, int, int]],
    comparison: "Comparison",
    lines: Sequence["Continuation"],
    text: Decode,
) -> str:
    """Write the failure's report to `out`, a file that must not exist yet (`FileExistsError`), and return its text:
    `flips` are the rows to show, each its kind (a decisive flip, a non-finite row) and the reference's and the judged
    file's row indices, `lines` the reference run's continuations and `text` the model's decoder; `ReportError` names
    a row whose prompt and continuation `lines` doesn't hold, before anything is written."""
    statistics, verdict = comparison.statistics, comparison.verdict
    bounds = {"kl_median": verdict.kl_median, "kl_p99": verdict.kl_p99}
    bounds["nll_mean_absolute_difference"] = verdict.nll_mean_absolute_difference
    parts = [
        f"# The {verdict.check} check failed: {', '.join(verdict.failures)}\n",
        f"Reference `{reference.path}`, judged `{judged.path}`, {statistics.prompts} prompts.\n",
        "| statistic | cell | bound |\n|---|---|---|",
        *(f"| {name} | {getattr(statistics, name):.4g} | {_bound(bound)} |" for name, bound in bounds.items()),
        f"| decisive disagreements | {statistics.decisive_disagreements} | 0 |",
        f"| rows with a non-finite logit the other side lacks | {statistics.non_finite_rows} | 0 |",
        f"| top-1 agreement | {statistics.top1_agreement:.4%} | reported |\n",
    ]
    by_digest = {(token_digest(line.prompt_ids), token_digest(line.continuation)): line for line in lines}
    for number, (kind, reference_row, judged_row) in enumerate(flips, start=1):
        row = judged.table[judged_row]
        line = by_digest.get((bytes(row["prompt"]), bytes(row["continuation"])))
        if line is None:
            raise ReportError(bytes(row["prompt"]).hex(), int(row["position"]))
        parts.append(_flip(f"{number}. {kind}", reference.table[reference_row], row, line, text))
    written = "\n".join(parts)
    with out.open("x", encoding="utf-8") as handle:
        handle.write(written)
    return written


def _bound(bound: float | None) -> str:
    """A bound as the report shows it, none in an identity check."""
    return "none" if bound is None else f"{bound:.4g}"


class ReportError(ValueError):
    """A row to report whose prompt and continuation the continuations file doesn't hold, so its text can't be shown:
    the file of another run, or of other prompts."""

    def __init__(self, prompt: str, position: int) -> None:
        super().__init__(f"the continuations hold no line of prompt {prompt} for its row at position {position}")


def _flip(title: str, reference: np.void, judged: np.void, line: "Continuation", text: Decode) -> str:
    """One decisive disagreement's section: its prompt and position, the text before it, the teacher token, and each
    row's first tokens."""
    position = int(judged["position"])
    sequence = [*line.prompt_ids, *line.continuation]
    before = sequence[max(position + 1 - CONTEXT_TOKENS, 0) : position + 1]
    rows = [_top(reference["logits"]), _top(judged["logits"])]
    table = ["| rank | reference: token, logit, probability | judged: token, logit, probability |", "|---|---|---|"]
    for rank in range(len(rows[0][0])):
        cells = [
            f"{_token(text, ids[rank])} {values[rank]:.3f}, {shares[rank]:.4f}" for ids, values, shares, _ in rows
        ]
        table.append(f"| {rank + 1} | {cells[0]} | {cells[1]} |")
    return "\n".join(
        [
            f"## {title}: {line.id}#{line.occurrence} ({line.gates_label}), position {position}\n",
            f"The last {len(before)} tokens before it:\n",
            "~~~~text",
            text(before),
            "~~~~\n",
            (
                f"Teacher token {_token(text, int(judged['teacher']))}; top-two gap {rows[0][3]:.3f} logits on the "
                f"reference, {rows[1][3]:.3f} judged.\n"
            ),
            *table,
            "",
        ]
    )


def _token(text: Decode, token: int) -> str:
    """A token as the report shows it: its decoded text quoted, and its id, since a byte fragment of a character
    decodes to the same replacement character as another."""
    return f"`{text([token])!r}` (id {token})"


def _top(logits: np.ndarray) -> tuple[list[int], list[float], list[float], float]:
    """A row's first REPORT_TOP token ids, their logits, their fp64 probabilities, and its top-two gap."""
    row = torch.as_tensor(np.array(logits, dtype=np.float64))
    values, ids = row.topk(min(REPORT_TOP, row.numel()))
    probabilities = (values - torch.logsumexp(row, dim=-1)).exp()
    gap = float(values[0] - values[1]) if values.numel() > 1 else math.inf
    return [int(i) for i in ids], [float(v) for v in values], [float(v) for v in probabilities], gap
