"""The commit-message check refuses any AI attribution and requires a Conventional Commits subject."""

import pytest

ROBOT = "\N{ROBOT FACE}"


def check_message(scratch, message: str):
    """Write the message where the commit-msg hook would find it and run the check on it."""
    scratch.write("COMMIT_EDITMSG", message)
    return scratch.check("commit_message", "COMMIT_EDITMSG")


@pytest.mark.assertion("ATTRIB-1")
@pytest.mark.parametrize(
    ("trailer", "line"),
    [
        pytest.param("Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>", 3, id="claude-co-author"),
        pytest.param("Co-authored-by: Someone <bot@anthropic.com>", 3, id="anthropic-co-author"),
        pytest.param("Generated with an assistant", 3, id="generated-with"),
        pytest.param(f"{ROBOT} made by a bot", 3, id="robot-emoji"),
        pytest.param("See https://claude.com/claude-code", 3, id="claude-com-link"),
        pytest.param("Notes at https://claude.ai/artifact/abc", 3, id="claude-ai-link"),
    ],
)
def test_ai_attribution_is_refused(scratch, trailer, line):
    """Nothing in the history credits an AI, a model or Anthropic; each attribution form fails at its line."""
    result = check_message(scratch, f"feat(frame): decode the prefix\n\n{trailer}\n")
    assert result.returncode == 1
    assert result.stdout.splitlines()[0].startswith(f"COMMIT_EDITMSG:{line}: ai-attribution:")


@pytest.mark.assertion("ATTRIB-1")
def test_comments_and_the_scissors_section_are_not_part_of_the_message(scratch):
    """Git strips comment lines and everything after the scissors line before the commit exists, so text there is
    not history and must not fail the hook."""
    message = (
        "fix(runner): exit 3 when cargo is missing\n\n"
        "# Generated with this template\n"
        "# ------------------------ >8 ------------------------\n"
        "Co-Authored-By: Claude <noreply@anthropic.com>\n"
    )
    assert check_message(scratch, message).returncode == 0


@pytest.mark.assertion("ATTRIB-2")
@pytest.mark.parametrize(
    ("subject", "accepted"),
    [
        pytest.param("feat(frame): decode the binary prefix", True, id="feat-with-scope"),
        pytest.param("fix: refuse a stale epoch", True, id="fix-without-scope"),
        pytest.param("refactor(engine)!: split the stage", True, id="breaking-change"),
        pytest.param("Merge branch 'feat/frame'", True, id="git-merge"),
        pytest.param('Revert "feat: decode the prefix"', True, id="git-revert"),
        pytest.param("fixup! feat: decode the prefix", True, id="fixup"),
        pytest.param("Add the frame codec", False, id="no-type"),
        pytest.param("feature: add the frame codec", False, id="unknown-type"),
        pytest.param("feat:add the frame codec", False, id="no-space-after-colon"),
    ],
)
def test_the_subject_follows_conventional_commits(scratch, subject, accepted):
    """A subject outside Conventional Commits fails, since the history and the release notes are read by type; the
    subjects git writes itself pass."""
    result = check_message(scratch, f"{subject}\n")
    assert (result.returncode == 0) is accepted, result.stdout


@pytest.mark.assertion("ATTRIB-2")
def test_a_pull_request_title_is_held_to_the_same_rule(scratch):
    """The PR-title job passes the title with --subject; one rule serves commits and titles."""
    result = scratch.check("commit_message", "--subject", "Add the frame codec")
    assert result.returncode == 1
    assert result.stdout.startswith("pull-request-title:1: conventional-commits:")
