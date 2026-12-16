"""The generated schemas' patterns mean the same in Python and in ECMA-262, JSON Schema's regular expression dialect.

msgspec checks a pattern with Python's `re.search`; a JSON Schema validator, and the TypeScript server later, read the
same pattern as ECMA-262, with the `u` flag or without it. Each pattern is compiled by the locked Node in both modes
and run in both engines on every value of the valid goldens that it accepts, on each value with a trailing newline and
on each value with a suffix outside every pattern's characters.
"""

import json
import re
from collections.abc import Iterator
from pathlib import Path

import msgspec
import pytest
from nodejs_wheel.executable import call_node

from pluralis.contracts.schemas import CONTRACTS
from pluralis.testing.corpus import cases
from pluralis.testing.lanes import find_root

ROOT = find_root(Path(__file__).resolve().parent)

# why: one Node process answers for every probe of a pattern in both modes, so a pattern Node cannot compile in one
# mode is reported as that mode's answer to each probe, not raised
NODE_PROGRAM = """
const {pattern, probes} = JSON.parse(require("fs").readFileSync(0, "utf8"));
const engines = {};
for (const [mode, flags] of [["u", "u"], ["none", ""]]) {
  try { engines[mode] = new RegExp(pattern, flags); } catch (error) { engines[mode] = String(error); }
}
const answer = (engine, probe) => (typeof engine === "string" ? engine : engine.test(probe));
const answers = probes.map((probe) => [probe, {u: answer(engines.u, probe), none: answer(engines.none, probe)}]);
process.stdout.write(JSON.stringify(Object.fromEntries(answers)));
"""
# why: the Z of the counterexample `ring-flash-1Z!`, where ECMA-262 without the u flag read Python's \Z as a
# literal Z, then a space, which no pattern's characters include (an interface name takes `!`), so every pattern must
# refuse a value with this suffix
SUFFIX = "Z "


def _patterns(node: object, where: str) -> Iterator[tuple[str, str]]:
    if isinstance(node, dict):
        for key, value in sorted(node.items()):
            if key == "pattern" and isinstance(value, str):
                yield where, value
            else:
                yield from _patterns(value, f"{where}-{key}")
    elif isinstance(node, list):
        for index, item in enumerate(node):
            yield from _patterns(item, f"{where}-{index}")


def _strings(node: object) -> Iterator[str]:
    if isinstance(node, str):
        yield node
    elif isinstance(node, dict):
        for value in node.values():
            yield from _strings(value)
    elif isinstance(node, list | tuple):
        for item in node:
            yield from _strings(item)


SCHEMA_PATTERNS = sorted(
    {
        pattern: where
        for name in CONTRACTS
        for where, pattern in _patterns(
            json.loads((ROOT / "contracts" / "schemas" / f"{name}.schema.json").read_text(encoding="utf-8")), name
        )
    }.items()
)
GOLDEN_STRINGS = sorted(
    {text for case in cases() if case.value is not None for text in _strings(msgspec.to_builtins(case.value))}
)


@pytest.mark.assertion("SCHEMA-1")
@pytest.mark.parametrize(
    "pattern",
    [pattern for pattern, _ in SCHEMA_PATTERNS],
    ids=[re.sub(r"[^a-z0-9]+", "-", w.lower()) for _, w in SCHEMA_PATTERNS],
)
def test_a_schema_pattern_accepts_and_refuses_the_same_strings_in_python_and_ecma262(pattern):
    """A pattern that Node cannot compile in either mode, or that one engine reads differently on a committed value,
    on that value with a trailing newline or on it with a suffix, makes a JSON Schema or TypeScript validator refuse a
    document the Python decoder accepts, or accept an identifier it refuses. Under Python's \\Z anchors, Node with
    the u flag refused to compile the pattern, and Node without it refused `ring-flash-1` and accepted
    `ring-flash-1Z!`."""
    values = [text for text in GOLDEN_STRINGS if re.search(pattern, text)]
    assert values, f"no valid golden holds a string that {pattern!r} accepts, so the pattern goes unchecked"
    expected = (
        dict.fromkeys(values, True)
        | dict.fromkeys((value + "\n" for value in values), False)
        | dict.fromkeys((value + SUFFIX for value in values), False)
    )
    completed = call_node(
        "-e",
        NODE_PROGRAM,
        return_completed_process=True,
        input=json.dumps({"pattern": pattern, "probes": list(expected)}),
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(completed.stdout) == {
        probe: {"u": accepts, "none": accepts} for probe, accepts in expected.items()
    }
    assert {probe: re.search(pattern, probe) is not None for probe in expected} == expected
