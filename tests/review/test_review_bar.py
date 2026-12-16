"""The review skill's scripts: the review bar the runner reads, its lookup of the strict paths, the last complete
review a re-review continues from, and the validator's refusal of a finding without its class and of coverage that
departs from the runner's diff."""

import importlib.util
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from pluralis.testing.land_checks import NON_BLOCKING

REPO = Path(__file__).resolve().parents[2]
SKILL = REPO / ".claude" / "skills" / "review"
BAR = REPO / "tools" / "review-bar.toml"
SCHEMA_FILE = SKILL / "references" / "findings.schema.json"
SCHEMA = json.loads(SCHEMA_FILE.read_text(encoding="utf-8"))
HEAD, OTHER, THIRD, OUTSIDE = "a" * 40, "b" * 40, "c" * 40, "d" * 40


def _script(name: str) -> ModuleType:
    """One of the skill's scripts, loaded from its file, since the scripts folder is not a package. It is registered
    under its own name, as the scripts import one another by name when they run side by side."""
    spec = importlib.util.spec_from_file_location(name, SKILL / "scripts" / f"{name}.py")
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


validate_findings = _script("validate_findings")
review_bar = _script("review_bar")
last_review = _script("last_review")
GROUPS = review_bar.load(BAR.read_text(encoding="utf-8"))


def _finding(finding_class: str | None) -> dict[str, Any]:
    finding: dict[str, Any] = {
        "check": 3,
        "path": "cli/src/pluralis/cli/box.py",
        "line": 1,
        "severity": "MUST",
        "confidence": 90,
        "statement": "a wait on the box without the rental's deadline",
        "hostile_input": "a box that never answers",
        "evidence_demanded": "a test with a box that never answers",
        "evidence_exists": False,
        "design_line": "",
    }
    if finding_class is not None:
        finding["class"] = finding_class
    return finding


def _result(
    axis: str,
    head: str,
    *,
    coverage: tuple[int, int, bool] = (1, 1, True),
    surveyed: tuple[str, ...] = (),
    finding_class: str | None = "money",
    low_class: str | None = "none",
    mode: str = "branch",
) -> dict[str, Any]:
    """A result of `axis` for the snapshot ending at `head`, with one finding and one low-confidence finding, each
    with the class given, or none for None, and the coverage given as the files in the diff, the files inspected and
    the completeness flag, beside what it only surveyed."""
    scores = [
        {"check": check, "score": 9, "not_applicable": False, "evidence": "read", "to_ten": "nothing"}
        for check in range(16, 29)
    ]
    files_in_diff, files_inspected, complete = coverage
    return {
        "axis": axis,
        "target": {"mode": mode, "base": OTHER, "head": head},
        "findings": [_finding(finding_class)],
        "low_confidence": [_finding(low_class)],
        "scores": scores if axis == "standards" else [],
        "checks_run": [{"command": "git diff --stat", "result": "1 file changed"}],
        "surveyed_not_inspected": list(surveyed),
        "decisions_consulted": [],
        "coverage": {"files_in_diff": files_in_diff, "files_inspected": files_inspected, "complete": complete},
    }


@pytest.mark.assertion("REVIEWBAR-1")
@pytest.mark.model  # why: it reads git's whole file list and matches every glob to every path, past a unit's 0.1 s
def test_every_strict_glob_names_a_tracked_path_unless_it_is_marked_future():
    """A glob that names no tracked path, such as a misspelled folder, lands the path it meant without its review; a
    glob marked future that already names one is stale and belongs in `paths`."""
    listed = subprocess.run(["git", "ls-files", "-z"], cwd=REPO, capture_output=True, check=True).stdout
    tracked = os.fsdecode(listed).split("\0")
    # why: most globs are a tracked path itself, found by one lookup instead of a match against every tracked path
    exact = frozenset(tracked)
    unmatched = [
        (group.name, glob)
        for group in GROUPS
        for glob in group.paths
        if glob not in exact and not any(review_bar.matches(glob, path) for path in tracked)
    ]
    stale = [
        (group.name, glob)
        for group in GROUPS
        for glob in group.future
        if any(review_bar.matches(glob, path) for path in tracked)
    ]
    assert (unmatched, stale) == ([], [])


@pytest.mark.assertion("REVIEWBAR-2")
@pytest.mark.unit
@pytest.mark.parametrize(
    ("path", "groups"),
    [
        pytest.param("cli/src/pluralis/cli/vast.py", ["boxes"], id="the-vast-provider"),
        pytest.param("cli/src/pluralis/cli/dispatch.py", ["boxes"], id="the-command-that-runs-the-rental-groups"),
        pytest.param("tools/land", ["boxes"], id="the-landing-command-that-rents-the-gpu-lane"),
        pytest.param("tools/testing/src/pluralis/testing/land_repo.py", ["boxes"], id="the-landing-bounds-and-kills"),
        pytest.param("cli/src/pluralis/cli/placement/release.py", ["boxes"], id="the-ring-release"),
        pytest.param("cli/src/pluralis/cli/box.py", ["boxes"], id="the-ssh-the-guard-is-armed-over"),
        pytest.param("tools/testing/src/pluralis/testing/links.py", [], id="the-signed-links-land-on-their-checks"),
        pytest.param("contracts/src/pluralis/contracts/frame.py", [], id="the-frame-decoder-lands-on-its-checks"),
        pytest.param("cli/src/pluralis/cli/launcher.py", ["boxes"], id="the-launcher-of-the-tails-stages"),
        pytest.param(".github/workflows/ci.yml", ["ci"], id="a-workflow"),
        pytest.param(".github/actions/setup/action.yml", ["ci"], id="a-local-action-a-workflow-runs"),
        pytest.param(".github/dependabot.yml", ["ci"], id="dependabots-settings"),
        pytest.param(".github/SECURITY.md", [], id="a-policy-file-beside-the-workflows"),
        pytest.param("node/engine/src/pluralis/engine/engine.py", [], id="the-engine"),
        pytest.param("node/engine/src/pluralis/engine/kernels/routed_experts.py", [], id="a-kernel"),
        pytest.param("contracts/assertions.toml", [], id="the-registry"),
        pytest.param("tools/testing/src/pluralis/testing/golden.py", [], id="the-golden-helper"),
        pytest.param(".claude/skills/review/scripts/last_review.py", [], id="a-review-script"),
        pytest.param("tools/review-bar.toml", [], id="this-bar"),
        pytest.param("AGENTS.md", [], id="the-agents-rules"),
        pytest.param("pyproject.toml", [], id="the-root-pyproject"),
        pytest.param("cli/tests/test_vast.py", [], id="a-test-of-a-strict-module"),
        pytest.param("tools/lands", [], id="a-name-that-only-starts-like-the-landing-command"),
        pytest.param("docs/README.md", [], id="the-docs"),
        pytest.param(".github/workflows/a\n.yml", ["ci"], id="a-name-with-a-newline"),
    ],
)
def test_the_runner_holds_strict_exactly_the_paths_the_bar_names(path, groups):
    """The landing script owes a review exactly for the paths the class names; a lookup that dropped a group would land
    rental or CI code on its checks alone, and one that matched a prefix would hold other code for a review."""
    assert review_bar.strict_groups(GROUPS, path) == groups


@pytest.mark.assertion("REVIEWBAR-2")
@pytest.mark.unit
@pytest.mark.parametrize(
    ("glob", "path", "named"),
    [
        pytest.param("docs/*.md", "docs/README.md", True, id="a-star-within-a-segment"),
        pytest.param("docs/*.md", "docs/plans/README.md", False, id="a-star-never-crosses-a-slash"),
        pytest.param("docs/?.md", "docs/a.md", True, id="a-question-mark-is-one-character"),
        pytest.param("docs/?.md", "docs/ab.md", False, id="a-question-mark-is-not-two"),
        pytest.param("node/**", "node", False, id="a-trailing-double-star-needs-a-segment"),
        pytest.param("tools/**/plugin.py", "tools/plugin.py", True, id="an-inner-double-star-may-be-empty"),
    ],
)
def test_a_glob_names_a_path_by_whole_segments(glob, path, named):
    """A glob the bar may hold tomorrow behaves as its comment says, though today's bar uses no `*` or `?`."""
    assert review_bar.matches(glob, path) is named


@pytest.mark.assertion("REVIEWBAR-2")
@pytest.mark.unit
def test_a_strict_path_prints_on_one_line_however_it_is_named():
    """The prompt lists one strict path per line, so a newline or a tab in a name would split it or its groups."""
    assert review_bar.shown("node/a\nb\t.py") == "node/a\\x0ab\\x09.py"


@pytest.mark.assertion("REVIEWBAR-2")
@pytest.mark.unit
def test_distinct_names_print_distinctly():
    """Two strict paths that print alike would give the reviewer one path for two: a newline and its escape written
    out, and two names that differ in a byte that isn't UTF-8, as git lists them."""
    names = ["node/a\nb.py", "node/a\\x0ab.py", *review_bar.changed(b"node/\x80\0node/\x81\0")]
    assert [review_bar.shown(name) for name in names] == [
        "node/a\\x0ab.py",
        "node/a\\\\x0ab.py",
        "node/\\x80",
        "node/\\x81",
    ]


@pytest.mark.assertion("REVIEWBAR-2")
@pytest.mark.unit
def test_a_glob_of_many_stars_settles_inside_the_unit_budget():
    """A bar is the change's own file, so a glob a backtracking matcher takes exponential time over would stall the
    review before it starts; this one took a regular expression past two seconds."""
    assert review_bar.matches("docs/" + "*a" * 20 + "Z", "docs/" + "a" * 80) is False


@pytest.mark.assertion("REVIEWBAR-2")
@pytest.mark.unit
def test_a_future_glob_holds_its_path_strict_already():
    """A path the bar marks future is strict the day it first appears in a diff, before its entry moves to paths."""
    groups = review_bar.load('[strict.gates]\nsummary = "s"\npaths = ["tools/check"]\nfuture = ["tools/select/**"]\n')
    assert review_bar.strict_groups(groups, "tools/select/lanes.py") == ["gates"]


@pytest.mark.assertion("REVIEWBAR-3")
@pytest.mark.unit
@pytest.mark.parametrize(
    ("text", "reason"),
    [
        pytest.param('[strict.gates]\nsummary = "s"\npath = ["tools/check"]\n', "holds only", id="a-misspelled-key"),
        pytest.param('[strict.gates]\nsummary = "s"\npaths = []\n', "at least one glob", id="a-group-without-globs"),
        pytest.param('[strict.gates]\nsummary = "s"\npaths = ["/tools/check"]\n', "relative", id="an-absolute-glob"),
        pytest.param('[strict.gates]\nsummary = "s"\npaths = ["tools/../x"]\n', "relative", id="a-glob-that-climbs"),
        pytest.param('[strict.gates]\nsummary = "s"\npaths = [1]\n', "list of globs", id="a-glob-that-isnt-text"),
        pytest.param("[strict]\n[other]\nkey = 1\n", "one table", id="a-table-beside-strict"),
        pytest.param(
            '[strict."gates\\nnode/fake.py\\tproduct"]\nsummary = "s"\npaths = ["node/**"]\n',
            "name",
            id="a-group-name-with-a-newline",
        ),
        pytest.param(
            '[strict."gates\\n"]\nsummary = "s"\npaths = ["node/**"]\n', "name", id="a-group-name-ending-in-a-newline"
        ),
    ],
)
def test_the_reader_refuses_a_bar_it_cant_hold(text, reason):
    """A malformed bar read as best it could be would land the paths it meant without their review; the runner stops
    the review on this refusal instead."""
    with pytest.raises(review_bar.BarError, match=reason):
        review_bar.load(text)


@pytest.mark.assertion("REVIEWBAR-5")
@pytest.mark.unit
def test_a_finding_that_fits_a_class_that_blocks_takes_it_over_every_class_the_landing_lets_through():
    """tools/land lets a MUST of a class in NON_BLOCKING through, so a tie-break that names fewer of them, or a prompt
    that lost its tie-break, leaves a consequence that fits one of the others and a class that blocks, a destroy
    steered at a box that isn't ours filed as security among them, free to be filed where it lands without its
    review."""
    text = " ".join((SKILL / "SKILL.md").read_text(encoding="utf-8").split())
    rules = re.findall(r"fits a blocking class and ([`\w ]+?),? (?:it )?takes the blocking class", text)
    named = [set(re.findall(r"\w+", rule)) - {"or"} for rule in rules]
    assert (len(named), all(classes == NON_BLOCKING for classes in named)) == (3, True), named


@pytest.mark.assertion("SINCE-1")
@pytest.mark.unit
def test_a_re_review_continues_from_the_last_review_the_runner_recorded(tmp_path):
    """`--since` refuses any head but this one, so a lookup that took a line whose result is missing, refused or for
    another snapshot, a review of one commit, the other axis's review, a result outside the folder, a result whose
    coverage leaves a file of the line's diff uninspected or counts another diff, a line without the diff's file count,
    as the runner wrote before it kept one, or an older line would let a re-review skip changes no accepted review
    read."""
    folder = tmp_path / "out"
    folder.mkdir()
    (tmp_path / "outside.json").write_text(json.dumps(_result("standards", OUTSIDE)), encoding="utf-8")
    results = {
        "older.json": _result("standards", THIRD),
        "last.json": _result("standards", HEAD),
        "spec.json": _result("spec", OTHER),
        "commit.json": _result("standards", OTHER, mode="commit"),
        "other-head.json": _result("standards", OTHER),
        "cosmetic.json": _result("standards", OTHER, finding_class="cosmetic"),
        "partial.json": _result("standards", OTHER, coverage=(2, 1, True), surveyed=("node/unread.py",)),
        "short.json": _result("standards", OTHER),
        "uncounted.json": _result("standards", OTHER),
    }
    for name, result in results.items():
        (folder / name).write_text(json.dumps(result), encoding="utf-8")
    lines = [
        f"older.json\tstandards\tbranch\t{OTHER}\t{THIRD}\t1",
        f"last.json\tstandards\tbranch\t{OTHER}\t{HEAD}\t1",
        f"spec.json\tspec\tbranch\t{OTHER}\t{OTHER}\t1",
        f"commit.json\tstandards\tcommit\t{OTHER}\t{OTHER}\t1",
        f"other-head.json\tstandards\tbranch\t{OTHER}\t{THIRD}\t1",
        f"cosmetic.json\tstandards\tbranch\t{OTHER}\t{OTHER}\t1",
        f"partial.json\tstandards\tbranch\t{OTHER}\t{OTHER}\t2",
        f"short.json\tstandards\tbranch\t{OTHER}\t{OTHER}\t2",
        f"uncounted.json\tstandards\tbranch\t{OTHER}\t{OTHER}",
        f"gone.json\tstandards\tbranch\t{OTHER}\t{OTHER}\t1",
        "a line that is not one",
        f"../outside.json\tstandards\tbranch\t{OTHER}\t{OUTSIDE}\t1",
    ]
    (folder / "accepted.tsv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    heads = [last_review.last_complete_head(folder, axis, SCHEMA) for axis in ("standards", "spec")]
    assert heads == [HEAD, OTHER]


@pytest.mark.assertion("SINCE-1")
@pytest.mark.unit
def test_a_folder_without_the_runners_record_holds_no_complete_review(tmp_path):
    """A result with no line, as one left by an interrupted run or by the runner before the record, can't be told
    accepted, however complete it reads; continuing from one could skip commits no accepted review read."""
    (tmp_path / "20261101T100000Z-standards-aaaaaaaaaaaa.json").write_text(
        json.dumps(_result("standards", HEAD)), encoding="utf-8"
    )
    assert last_review.last_complete_head(tmp_path, "standards", SCHEMA) is None


@pytest.mark.assertion("FINDINGS-2")
@pytest.mark.unit
@pytest.mark.parametrize(
    ("target", "refused"),
    [
        pytest.param({"mode": "branch", "base": OTHER, "head": HEAD}, False, id="the-snapshot-the-runner-ran"),
        pytest.param({"mode": "commit", "base": OTHER, "head": HEAD}, True, id="another-mode"),
        pytest.param({"mode": "branch", "base": HEAD, "head": HEAD}, True, id="another-base"),
        pytest.param({"mode": "branch", "base": OTHER, "head": OTHER}, True, id="another-head"),
    ],
)
def test_the_validator_refuses_a_result_for_another_snapshot(target, refused):
    """A review of one commit that reports itself a branch review would read as covering the whole branch."""
    result = _result("standards", HEAD)
    result["target"] = target
    assert bool(validate_findings.completeness(result, "standards", OTHER, HEAD, "branch", 1)) is refused


@pytest.mark.assertion("FINDINGS-3")
@pytest.mark.unit
@pytest.mark.parametrize(
    ("coverage", "surveyed", "refused"),
    [
        pytest.param(
            (2, 2, True), ("tools/other.py, outside the diff, was searched",), False, id="both-files-inspected"
        ),
        pytest.param((2, 1, True), ("node/unread.py",), True, id="the-batch-reviews-partial-result"),
        pytest.param((2, 1, True), (), True, id="one-of-two-inspected-and-complete-all-the-same"),
        pytest.param((1, 1, True), (), True, id="a-diff-counted-one-file-short"),
        pytest.param((3, 3, True), (), True, id="a-diff-counted-one-file-long"),
        pytest.param((1, 2, True), (), True, id="a-diff-counted-short-though-both-inspected"),
        pytest.param((2, 2, False), (), True, id="marked-incomplete"),
    ],
)
def test_the_validator_refuses_coverage_that_departs_from_the_runners_diff(tmp_path, coverage, surveyed, refused):
    """The runner's diff holds two files. A result that left one of them uninspected, by either count against the
    runner's two or by its flag, would let `--since` skip the file once recorded, so the validator refuses it. The
    result that inspected both passes, whatever it surveyed beside them."""
    result_file = tmp_path / "result.json"
    result = _result("standards", HEAD, coverage=coverage, surveyed=surveyed)
    result_file.write_text(json.dumps(result), encoding="utf-8")
    argv = ["validate_findings.py", str(result_file), str(SCHEMA_FILE), "standards", OTHER, HEAD, "branch", "2"]
    assert (validate_findings.main(argv) == 1) is refused


@pytest.mark.assertion("FINDINGS-1")
@pytest.mark.unit
@pytest.mark.parametrize(
    ("finding_class", "where", "refused"),
    [
        pytest.param("money", "findings", False, id="a-class-from-the-table"),
        pytest.param("broken_command", "findings", False, id="a-documented-command-that-cant-do-its-job"),
        pytest.param(None, "findings", True, id="a-finding-without-a-class"),
        pytest.param(None, "low_confidence", True, id="a-low-confidence-finding-without-a-class"),
        pytest.param("cosmetic", "findings", True, id="a-class-outside-the-table"),
    ],
)
def test_the_validator_refuses_a_finding_without_one_of_the_tables_classes(finding_class, where, refused):
    """A finding without its class can't be told blocking from batched, so the result is no complete review; a result
    the schema refused for a class of the table would lose its review."""
    result = _result("standards", HEAD)
    result[where] = [_finding(finding_class)]
    errors = validate_findings.validate(result, SCHEMA, SCHEMA)
    assert (bool(errors), all("class" in error for error in errors)) == (refused, True)
