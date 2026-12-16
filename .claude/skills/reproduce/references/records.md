# Reading a run's records

The run folder is `~/.local/share/lampas/runs/<run>/`. The CLI keeps the published record it fetched by its pin at
`~/.local/share/lampas/published/<sha256>`, and the `record` line gives that SHA-256's first 12 characters. Both
folders sit under `$XDG_DATA_HOME/lampas/` when `XDG_DATA_HOME` is set.

| File in the run folder | What it holds |
| --- | --- |
| `record.json` | The run's record. |
| `lines.log` | Every line the run showed. |
| `place/choice.json` | The chosen ring. |
| `ring/parts/<part>/hops.json` | The gate's round trips, its bar and each stage's cluster, checked just before the part starts. |
| `ring/parts/<part>/main/requests.jsonl` | One line per prompt. For a part that resumed, read `ring/parts/<part>/resumed/requests.jsonl` beside it. |

Use the run's name in place of `<run>` and the `record` line's 12 characters in place of `<sha12>`, then run
`python3 summary.py ~/.local/share/lampas/runs/<run> ~/.local/share/lampas/published/<sha12>*` with this script saved
as `summary.py`:

```python
import json
import statistics
import sys
from pathlib import Path

MAIN = ("prose", "reasoning", "novel code", "agentic turn")
TTFT = ("ttft-1k", "ttft-2k", "ttft-4k", "ttft-8k")
run = Path(sys.argv[1]).expanduser()
ours = json.loads(Path(sys.argv[2]).read_text())
record = json.loads((run / "record.json").read_text())
choice = json.loads((run / "place" / "choice.json").read_text())


def said(summary):
    acceptance = summary["acceptance"]
    return (
        f"{summary['median_tok_s']:.1f} tok/s, E[C] {acceptance['expected_committed']:.2f}, "
        f"{acceptance['share_accepted']:.0%} of drafts accepted"
    )


order = choice["order"]
edges = {(edge["src"], edge["dst"]): edge for edge in choice["edges"]}
hops = [edges[pair] for pair in zip(order, order[1:] + order[:1])]
rtts = [hop["rtt_ms"] for hop in hops]
rates = ", ".join(f"{hop['stream_mbit_s']:.0f}" if hop.get("stream_mbit_s") else "none" for hop in hops)
networks = {choice["networks"].get(name, name) for name in order}
spent = record["attempts"][-1].get("spent_usd")
print(
    f"ring: {len(order)} stages on {len(networks)} networks, mean hop {statistics.mean(rtts):.2f} ms and "
    f"largest {max(rtts):.2f} ms at the choice; each hop's rate in Mbit/s: {rates}"
)
print(f"this run spent {spent:.2f} USD" if spent is not None else "this run's spend isn't recorded")

for name, part in record["parts"].items():
    report = part.get("report") or {}
    reasons = "; ".join(report.get("label_reasons", []))
    print(
        f"\n{name}: {part['recorded']} of {part['planned']} prompts, {report.get('label')}"
        + (f": {reasons}" if reasons else "")
    )
    for served in part.get("served", []):
        gate = [hop["median_ms"] for hop in served["hops"]]
        print(f"  gate: mean hop {statistics.mean(gate):.2f} ms, largest {max(gate):.2f} ms")
    gate_file = run / "ring" / "parts" / name / "hops.json"
    clusters = json.loads(gate_file.read_text()).get("clusters") if gate_file.is_file() else None
    if clusters:
        print(f"  clusters: {len(set(clusters.values()))} for {len(clusters)} stages")
    published = ((ours["parts"].get(name) or {}).get("report") or {}).get("classes", {})
    for label in MAIN:
        if label in report.get("classes", {}):
            theirs = (published.get(label) or {}).get("summary")
            print(f"  {label}: {said(report['classes'][label]['summary'])}; ours {said(theirs) if theirs else 'none'}")
    files = [run / "ring" / "parts" / name / kept / "requests.jsonl" for kept in ("main", "resumed")]
    rows = [json.loads(line) for path in files if path.is_file() for line in path.open()]
    rated = sorted(row["rate_tok_s"] for row in rows if row["gates_label"] in MAIN and row["rate_tok_s"] is not None)
    if len(rated) == 120:
        print(
            f"  120 main prompts: median {statistics.median(rated):.1f} tok/s, "
            f"95% interval {rated[48]:.1f} to {rated[71]:.1f}"
        )
    for label in TTFT:
        firsts = sorted(row["ttft_s"] for row in rows if row["gates_label"] == label and row["ttft_s"] is not None)
        if len(firsts) > 1:
            p95 = statistics.quantiles(firsts, n=20, method="inclusive")[18]
            print(
                f"  {label}: median {statistics.median(firsts):.2f} s, p95 {p95:.2f} s, "
                f"slowest of {len(firsts)} {firsts[-1]:.2f} s"
            )
```

The summary gives the median tok/s per sequence across the 120 main prompts, 30 each for prose, reasoning, novel code
and an agentic turn. The median's 95% interval runs from the 49th to the 72nd of the 120 sorted rates. For time to
first token, p95 is interpolated between order statistics.

The record's `label_reasons` say why a part is a working check. The hop rates are the single-stream rates the choice
priced each hop at, with `none` where no reading exists.

The published record holds no per-prompt rates, so you can't compute our median over the 120 prompts from it. Ours for
Flash was 76.4 tok/s per sequence, with a 95% interval of 68.8 to 83.3.
