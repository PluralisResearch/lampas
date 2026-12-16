"""Print the head of the last complete review of one axis, or the MUSTs its chain leaves open, from the record the
runner keeps in its output folder.

Usage: last_review.py <folder> <axis> <schema.json>
       last_review.py --open <folder> <axis> <schema.json> <repository>

The runner appends a line to `accepted.tsv` in the output folder for each result it accepts: the result's file name,
then the axis, the mode, the base and the head it ran and the number of files its diff held, tab-separated. It never
writes a line for a result it refuses, so the list, not the results beside it, says what was reviewed, and a folder
without one, such as one written before the runner kept it, holds no complete review; nor does a line without the
file count, as the runner wrote before it kept one. The last line of the axis for a `--base` or a `--since` review
whose result still conforms to the findings schema and is complete against that line's snapshot and file count is the
last complete review, and its head goes to stdout, exit 0. A `--commit` or an `--uncommitted` review never counts,
since neither covers the commits between the last complete review and its head. Exit 1, with the reason on stderr,
when there is none.

With `--open` it prints each MUST of a blocking class that the chain of complete reviews of the axis leaves open, one
a line, tab-separated: the result's file name, the finding's index in its `findings` (from 0), its path and line, its
class, its trigger (`none` when it has none) and its statement. The chain is the last complete branch review and every
complete `--since` review recorded after it, since the runner continues only the last complete review. A `--since`
review closes an earlier MUST by its own verdict on it; else by the verdict `verdicts.tsv` beside the record gives it
for that review, a line of the fix-only result's file name, the MUST's result file name, the finding's index, `closed`
or `open` and a one-line reason, tab-separated, which a reviewer run writes, never the implementer; else, when the
review was written before verdicts existed, when its diff in `<repository>` changed the MUST's file. tools/land closes
a MUST the same way (`land_checks._blocking`). Exit 1, with the reason on stderr, when there is no complete review, a
`verdicts.tsv` line isn't one, or git can't list an older review's diff.
"""

import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

from validate_findings import completeness, validate

ACCEPTED = "accepted.tsv"
FIELDS = ("name", "axis", "mode", "base", "head", "files")
# why: a branch review covers the merge-base diff and a since review every commit after the head it continued from, so
# either reaches its head from a complete review; a commit or uncommitted review reaches it from nothing reviewed
CONTINUED = frozenset({"branch", "since"})
# why: the runner writes the file count as `grep -c` prints it, decimal digits only
COUNT = re.compile(r"[0-9]+")
VERDICTS = "verdicts.tsv"
VERDICT_FIELDS = 5
CLOSED = "closed"
# why: the classes whose MUST never blocks a merge, tools/land's NON_BLOCKING, so a MUST of either needs no verdict
NON_BLOCKING = frozenset({"none", "security"})
type Must = tuple[str, int, dict[str, Any]]
type Verdicts = dict[tuple[str, int], str]
type Filed = dict[tuple[str, str, int], str]


def accepted(folder: Path, line: str, axis: str, schema: dict[str, Any]) -> tuple[list[str], dict[str, Any]] | None:
    """The fields of one line of the record and its result, when the line is a `--base` or `--since` review of `axis`
    whose result file in `folder` conforms and is complete against the line's snapshot and the diff's file count; else
    None."""
    fields = line.split("\t")
    if (
        len(fields) != len(FIELDS)
        or fields[1] != axis
        or fields[2] not in CONTINUED
        or Path(fields[0]).name != fields[0]
        or not COUNT.fullmatch(fields[5])
    ):
        return None
    name, _, mode, base, head, files = fields
    try:  # boundary: a result file is the reviewer's output; one that can't be read or parsed is no complete review
        result = json.loads((folder / name).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if validate(result, schema, schema) or completeness(result, axis, base, head, mode, int(files)):
        return None
    return fields, result


def _complete(folder: Path, axis: str, schema: dict[str, Any]) -> list[tuple[list[str], dict[str, Any]]]:
    """Every complete `axis` review the runner recorded in `folder`, in the record's order."""
    record = folder / ACCEPTED
    lines = record.read_text(encoding="utf-8").splitlines() if record.is_file() else []
    return [found for line in lines if (found := accepted(folder, line, axis, schema))]


def last_complete_head(folder: Path, axis: str, schema: dict[str, Any]) -> str | None:
    """The head of the last complete `axis` review the runner recorded in `folder`, or None."""
    complete = _complete(folder, axis, schema)
    return complete[-1][0][4] if complete else None


def _filed(folder: Path, schema: dict[str, Any]) -> Filed | str:
    """The verdicts `verdicts.tsv` in `folder` gives, by fix-only result, result and finding index, each one of the
    schema's; or why a line can't be read, since a line read as best it could be might close a MUST its reviewer
    kept."""
    path = folder / VERDICTS
    if not path.is_file():
        return {}
    verdict = schema["properties"].get("verdicts", {}).get("items", {}).get("properties", {}).get("verdict", {})
    known = verdict.get("enum", [])
    filed: Filed = {}
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        fields = line.split("\t")
        if len(fields) != VERDICT_FIELDS or not fields[2].isdecimal() or fields[3] not in known or not fields[4]:
            why = "isn't a fix-only result file, a result file, a finding index, a verdict and a reason"
            return f"{VERDICTS} line {number} {why}"
        filed[fields[0], fields[1], int(fields[2])] = fields[3]
    return filed


def _musts(name: str, result: dict[str, Any]) -> list[Must]:
    """The MUSTs of a blocking class in the result `name`, each with its index."""
    blocking = [(index, found) for index, found in enumerate(result["findings"]) if found["class"] not in NON_BLOCKING]
    return [(name, index, found) for index, found in blocking if found["severity"] == "MUST"]


def _closes(must: Must, hop: str, own: Verdicts | None, filed: Filed, touched: set[str]) -> bool:
    """Whether the `--since` review `hop` closes `must`: by its own verdict on it, else by the one `filed` gives it for
    that review, else, for a review written before verdicts existed (`own` None), when its diff changed the MUST's
    file."""
    name, index, finding = must
    if own is not None and (name, index) in own:
        return own[name, index] == CLOSED
    if (hop, name, index) in filed:
        return filed[hop, name, index] == CLOSED
    return own is None and finding["path"] in touched


def open_musts(folder: Path, axis: str, schema: dict[str, Any], repository: Path) -> list[Must] | str:
    """The MUSTs of a blocking class the chain of complete `axis` reviews in `folder` leaves open; or why they can't be
    told."""
    complete = _complete(folder, axis, schema)
    branches = [number for number, (fields, _) in enumerate(complete) if fields[2] == "branch"]
    if not branches:
        return f"{folder} records no complete {axis} branch review in {ACCEPTED}"
    filed = _filed(folder, schema)
    if isinstance(filed, str):
        return filed
    (first, result), *later = complete[branches[-1] :]
    opened = _musts(first[0], result)
    for (hop, _, _, base, head, _), result in later:
        own, touched = None, set[str]()
        if "verdicts" in result:
            own = {(item["result"], item["finding"]): item["verdict"] for item in result["verdicts"]}
        else:
            command = ["git", "-C", str(repository), "diff", "--name-only", "--no-renames", "-z", base, head]
            listed = subprocess.run(
                command, capture_output=True, encoding="utf-8", errors="surrogateescape", check=False
            )
            if listed.returncode != 0:
                return f"git can't list the diff of {hop}, {base[:12]}..{head[:12]}: {listed.stderr.strip()}"
            touched = set(listed.stdout.split("\0"))
        opened = [must for must in opened if not _closes(must, hop, own, filed, touched)] + _musts(hop, result)
    return opened


def main(argv: list[str]) -> int:
    """Print the head of the last complete review of the axis named on the command line, or with `--open` the MUSTs
    its chain leaves open."""
    listing = argv[1:2] == ["--open"]
    args = argv[2:] if listing else argv[1:]
    folder, axis, schema = Path(args[0]), args[1], json.loads(Path(args[2]).read_text(encoding="utf-8"))
    if listing:
        found = open_musts(folder, axis, schema, Path(args[3]))
        if isinstance(found, str):
            print(found, file=sys.stderr)
            return 1
        for name, index, must in found:
            where = f"{must['path']}:{must['line']}"
            statement = " ".join(must["statement"].split())
            print(name, index, where, must["class"], must.get("trigger", "none"), statement, sep="\t")
        return 0
    head = last_complete_head(folder, axis, schema) if folder.is_dir() else None
    if head is None:
        print(f"{folder} records no complete {axis} review in {ACCEPTED}", file=sys.stderr)
        return 1
    print(head)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
