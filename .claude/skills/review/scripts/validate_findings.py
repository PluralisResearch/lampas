"""Validate one review result against `findings.schema.json`, with the standard library only.

Usage: validate_findings.py <result.json> <schema.json> <axis> <base> <head> <mode> <files> [--open <open.tsv>]
       validate_findings.py --new-schema <schema.json>

Exit 0 when the result conforms and is complete; 1 with the reasons otherwise. The schema requires a `class` on every
finding and every low-confidence finding, one of the eight in the class table, so a result without them is refused.
It takes a finding's `trigger` and the result's `verdicts` when given and doesn't require them, so a result written
before either field existed still reads complete; `--new-schema` prints the schema the runner holds a new result to,
the same with `trigger` required on every finding and low-confidence finding and `verdicts` on the result
(`new_result_schema`). `--open` names the runner's list of the MUSTs a new result gives its verdicts on, as
`last_review.py --open` prints it, and the result's verdicts must name each of them once, with a reason, and nothing
else (`verdict_errors`).
Complete means the result's target is the reviewed snapshot (the mode the runner ran, its base and its head), its
coverage is of the runner's diff (`coverage.files_in_diff` and `coverage.files_inspected` both `<files>`, the number of
files that diff holds, and `coverage.complete` true), `checks_run` is not empty, and the standards axis carries one
score entry, scored or not applicable, for each of checks 16 to 28. The counts are the contract: the prose in
`surveyed_not_inspected` isn't parsed. The validator covers the schema keywords the findings schema uses: `$ref` to a
local definition, `type`, `enum`, `minimum`, `maximum`, `required`, `additionalProperties: false`, `properties`,
`minItems` and `items`.
"""

import copy
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

SCORED = range(16, 29)
TYPES: dict[str, tuple[type, ...]] = {
    "object": (dict,),
    "array": (list,),
    "string": (str,),
    "integer": (int,),
    "number": (int, float),
    "boolean": (bool,),
    "null": (type(None),),
}


def _resolve(schema: dict[str, Any], root: dict[str, Any]) -> dict[str, Any]:
    reference = schema.get("$ref")
    if reference is None:
        return schema
    target: Any = root
    for part in reference.split("/")[1:]:
        target = target[part]
    return target


def _type_matches(value: object, kind: str) -> bool:
    if isinstance(value, bool) and kind != "boolean":
        return False
    return isinstance(value, TYPES[kind])


def _scalar_errors(value: object, schema: dict[str, Any], path: str) -> list[str]:
    errors: list[str] = []
    if "enum" in schema and value not in schema["enum"]:
        errors.append(f"{path}: {value!r} not in {schema['enum']}")
    if isinstance(value, int | float) and not isinstance(value, bool):
        if "minimum" in schema and value < schema["minimum"]:
            errors.append(f"{path}: {value} below {schema['minimum']}")
        if "maximum" in schema and value > schema["maximum"]:
            errors.append(f"{path}: {value} above {schema['maximum']}")
    return errors


def _object_errors(value: dict[str, Any], schema: dict[str, Any], root: dict[str, Any], path: str) -> list[str]:
    errors = [f"{path}: missing {key}" for key in schema.get("required", []) if key not in value]
    properties: dict[str, Any] = schema.get("properties", {})
    if schema.get("additionalProperties") is False:
        errors += [f"{path}: unexpected key {key}" for key in value if key not in properties]
    for key, sub in properties.items():
        if key in value:
            errors += validate(value[key], sub, root, f"{path}.{key}")
    return errors


def _array_errors(value: list[Any], schema: dict[str, Any], root: dict[str, Any], path: str) -> list[str]:
    errors = [f"{path}: fewer than {schema['minItems']} items"] if len(value) < schema.get("minItems", 0) else []
    if "items" in schema:
        for index, item in enumerate(value):
            errors += validate(item, schema["items"], root, f"{path}[{index}]")
    return errors


def validate(value: object, schema: dict[str, Any], root: dict[str, Any], path: str = "$") -> list[str]:
    """Every way `value` departs from `schema`, as `path: reason` strings."""
    schema = _resolve(schema, root)
    kinds = schema.get("type")
    if kinds is not None:
        allowed = kinds if isinstance(kinds, list) else [kinds]
        if not any(_type_matches(value, kind) for kind in allowed):
            return [f"{path}: expected {allowed}, got {type(value).__name__}"]
    errors = _scalar_errors(value, schema, path)
    if isinstance(value, dict):
        errors += _object_errors(value, schema, root, path)
    if isinstance(value, list):
        errors += _array_errors(value, schema, root, path)
    return errors


def new_result_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """`schema` with `trigger` required on every finding and low-confidence finding, and `verdicts` on the result: the
    schema a new result is held to, since tools/land counts a MUST with no trigger as blocking and closes an earlier
    MUST only by a later review's verdict on it, which only a result written before either field may leave out."""
    new = copy.deepcopy(schema)
    finding = new["$defs"]["finding"]
    finding["required"] = [*finding["required"], "trigger"]
    new["required"] = [*new["required"], "verdicts"]
    return new


def listed_open(path: Path) -> list[tuple[str, int]]:
    """The MUSTs the runner's list names, by result file and finding index, the first two fields of each line."""
    rows = (line.split("\t") for line in path.read_text(encoding="utf-8").splitlines())
    return [(row[0], int(row[1])) for row in rows]


def verdict_errors(result: dict[str, Any], listed: list[tuple[str, int]]) -> list[str]:
    """The reasons a new result's verdicts don't give each MUST the runner listed open one verdict with a reason, and
    none else: tools/land keeps an earlier MUST open until a later review's verdict closes it, so one left out stays
    open, and one named that wasn't listed means the reviewer misread the references."""
    if "verdicts" not in result:
        return ["no verdicts: a new result gives one on each MUST the prompt lists open"]
    named = Counter((verdict["result"], verdict["finding"]) for verdict in result["verdicts"])
    errors = [f"no verdict on {name} finding {index}, listed open" for name, index in set(listed) - set(named)]
    errors += [f"a verdict on {name} finding {index}, not listed open" for name, index in set(named) - set(listed)]
    errors += [f"{count} verdicts on {name} finding {index}" for (name, index), count in named.items() if count > 1]
    blank = [number for number, verdict in enumerate(result["verdicts"]) if not verdict["reason"].strip()]
    return sorted(errors) + [f"verdicts[{number}] gives no reason" for number in blank]


def completeness(result: dict[str, Any], axis: str, base: str, head: str, mode: str, files: int) -> list[str]:
    """The reasons a schema-valid result still is not a complete review of the requested snapshot, whose diff holds
    `files` files: the counts the reviewer reports are checked against that number, never against each other."""
    errors: list[str] = []
    if result["axis"] != axis:
        errors.append(f"axis {result['axis']!r} is not the requested {axis!r}")
    if result["target"] != {"mode": mode, "base": base, "head": head}:
        errors.append("target mode/base/head differ from the reviewed snapshot")
    coverage = result["coverage"]
    if (coverage["files_in_diff"], coverage["files_inspected"]) != (files, files):
        errors.append(
            f"coverage counts {coverage['files_in_diff']} files in the diff and {coverage['files_inspected']}"
            f" inspected: the diff holds {files}, and a complete review inspects each one"
        )
    if not coverage["complete"]:
        errors.append("coverage.complete is false: the review did not inspect every file")
    if not result["checks_run"]:
        errors.append("checks_run is empty: no count in the report is evidenced")
    if axis == "standards":
        missing = sorted(set(SCORED) - {score["check"] for score in result["scores"]})
        if missing:
            errors.append(f"scores missing for checks {missing} (score them or mark not_applicable)")
    return errors


def counted(findings: list[dict[str, Any]], noun: str) -> str:
    """`findings` counted for the summary line, with the count of each class in name order: `3 findings (gate 1,
    none 2)`."""
    counts = Counter(finding["class"] for finding in findings)
    classes = ", ".join(f"{name} {count}" for name, count in sorted(counts.items()))
    return f"{len(findings)} {noun}" + (f" ({classes})" if classes else "")


def main(argv: list[str]) -> int:
    """Validate the result file named on the command line against the runner's diff and print the outcome, or print
    the schema a new result is held to."""
    if argv[1] == "--new-schema":
        print(json.dumps(new_result_schema(json.loads(Path(argv[2]).read_text(encoding="utf-8"))), indent=1))
        return 0
    result_path, schema_path, axis, base, head, mode, files = argv[1:8]
    listed = listed_open(Path(argv[9])) if argv[8:9] == ["--open"] else None
    schema = json.loads(Path(schema_path).read_text(encoding="utf-8"))
    try:  # boundary: the result file is external input; an unreadable one is an incomplete review, not a crash
        result = json.loads(Path(result_path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        print(f"INCOMPLETE: cannot read {result_path}: {error}")
        return 1
    errors = validate(result, schema, schema) or completeness(result, axis, base, head, mode, int(files))
    if not errors and listed is not None:
        errors = verdict_errors(result, listed)
    if errors:
        print("INCOMPLETE:", *errors, sep="\n  ")
        return 1
    print(
        f"OK: {counted(result['findings'], 'findings')}, {counted(result['low_confidence'], 'low confidence')}, "
        f"{len(result['checks_run'])} checks run, coverage complete"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
