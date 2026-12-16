"""The workflow gates run over planted workflows. actionlint, from PATH as the lint lane runs it, checks structure and
expressions, and zizmor checks security."""

import sys
from pathlib import Path

import pytest

BIN = Path(sys.executable).parent
CLEAN = """\
name: clean
on: push
permissions: {}
jobs:
  build:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@11bd71901bbe5b1630ceea73d27597364c9af683 # v4.2.2
        with:
          persist-credentials: false
      - run: echo build
"""
MISSING_NEED = """\
name: missing-need
on: push
permissions: {}
jobs:
  test:
    runs-on: ubuntu-latest
    needs: [build]
    steps:
      - run: echo test
"""
INJECTION = """\
name: injection
on:
  issues:
    types: [opened]
permissions: {}
jobs:
  echo:
    runs-on: ubuntu-latest
    steps:
      - run: echo "${{ github.event.issue.title }}"
"""
TAG_PINNED = """\
name: tag-pinned
on: push
permissions: {}
jobs:
  build:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
        with:
          persist-credentials: false
"""


@pytest.mark.assertion("WORKFLOWS-1")
@pytest.mark.parametrize(
    ("workflow", "finding"),
    [
        pytest.param(MISSING_NEED, "[job-needs]", id="needs-a-job-no-one-defines"),
        pytest.param(CLEAN, None, id="clean"),
    ],
)
def test_actionlint_fails_a_job_that_needs_a_missing_job(scratch, workflow, finding):
    """A job that needs a job no one defines never runs; actionlint names the rule, and a clean workflow passes."""
    path = scratch.write(".github/workflows/planted.yml", workflow)
    result = scratch.run("actionlint", "-shellcheck=", "-pyflakes=", path)
    flagged = finding is not None and finding in result.stdout
    assert (result.returncode, flagged) == ((1, True) if finding else (0, False))


@pytest.mark.assertion("WORKFLOWS-2")
@pytest.mark.parametrize(
    ("workflow", "finding"),
    [
        pytest.param(INJECTION, "template-injection", id="issue-title-in-a-shell-step"),
        pytest.param(TAG_PINNED, "unpinned-uses", id="action-pinned-by-tag"),
        pytest.param(CLEAN, None, id="clean"),
    ],
)
def test_zizmor_fails_injection_and_tag_pinned_actions(scratch, workflow, finding):
    """An attacker-controlled issue title pasted into a shell step runs as code, and a tag can be moved under us;
    zizmor fails both offline, and a commit-pinned workflow with no permissions passes."""
    path = scratch.write(".github/workflows/planted.yml", workflow)
    result = scratch.run(str(BIN / "zizmor"), "--offline", path)
    flagged = finding is not None and finding in result.stdout + result.stderr
    assert (result.returncode != 0, flagged) == ((True, True) if finding else (False, False))
