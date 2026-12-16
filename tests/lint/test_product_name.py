"""The product-name rule over a scratch repository whose README names a stand-in product, Widget."""

import pytest


@pytest.fixture
def named(scratch):
    """A repository whose README title defines the product name."""
    scratch.write("README.md", "# Widget\n\nWidget runs things.\n")
    return scratch


@pytest.mark.assertion("NAME-1")
@pytest.mark.parametrize(
    ("path", "text", "expected"),
    [
        pytest.param("src/widget_tools.py", "VALUE = 1\n", ["src/widget_tools.py:1: name-in-path"], id="file-name"),
        pytest.param("widget/module.py", "VALUE = 1\n", ["widget/module.py:1: name-in-path"], id="folder-name"),
        pytest.param("config.toml", 'name = "Widget"\n', ["config.toml:1: name-in-code"], id="toml-value"),
        pytest.param(
            "module.py", '"""Talks to the widget."""\n', ["module.py:1: name-in-code"], id="python-docstring"
        ),
        pytest.param("lib.rs", "//! The widget crate.\n", ["lib.rs:1: name-in-code"], id="rust-doc"),
        pytest.param(
            ".importlinter", "[importlinter]\nroot_packages = widget\n", [".importlinter:2: name-in-code"], id="ini"
        ),
        pytest.param(
            "bin/run", "#!/usr/bin/env python3\nimport widget\n", ["bin/run:2: name-in-code"], id="python-script"
        ),
        pytest.param("docs/notes.md", "Widget is the product.\n", [], id="markdown-prose"),
        pytest.param(
            "results/model-pro/record.json",
            '{"folder": "/home/u/.local/share/widget/runs/r1"}\n',
            [],
            id="a-published-run-record",
        ),
        pytest.param(
            "results/model-pro/settings.json",
            '{"name": "widget"}\n',
            ["results/model-pro/settings.json:1: name-in-code"],
            id="other-configuration-beside-a-record",
        ),
        pytest.param(
            "cli/pyproject.toml",
            '[project]\nname = "tools"\n\n[project.scripts]\nwidget = "tools.cli:main"\n',
            [],
            id="the-console-script-that-defines-the-command",
        ),
        pytest.param(
            "cli/pyproject.toml",
            '[project.scripts]\nrun = "widget.cli:main"\n',
            ["cli/pyproject.toml:2: name-in-code"],
            id="a-console-script-that-only-points-into-the-name",
        ),
        pytest.param(
            "cli/pyproject.toml",
            '[project.scripts]\nrun = "tools.cli:main"\n\n[tool.other]\nwidget = "tools.cli:main"\n',
            ["cli/pyproject.toml:5: name-in-code"],
            id="the-key-outside-the-console-scripts",
        ),
        pytest.param(
            "cli/pyproject.toml",
            '[project.scripts]\nwidget = "widget.cli:main"\n',
            ["cli/pyproject.toml:2: name-in-code"],
            id="the-command-whose-target-names-the-product",
        ),
        pytest.param(
            "cli/pyproject.toml",
            '[tool.other]\ntext = """\n[project.scripts]\n"""\nwidget = "tools.cli:main"\n',
            ["cli/pyproject.toml:5: name-in-code"],
            id="a-table-header-inside-a-string",
        ),
        pytest.param(
            "cli/settings.toml",
            '[project.scripts]\nwidget = "tools.cli:main"\n',
            ["cli/settings.toml:2: name-in-code"],
            id="console-scripts-outside-a-pyproject",
        ),
    ],
)
def test_the_product_name_stays_out_of_paths_code_and_configuration(named, path, text, expected):
    """Code and configuration take plain names, so a rename of the product touches the root folder and the prose
    only; each row plants one file and the check reads the name from the README, never from its own source."""
    named.write(path, text)
    result = named.check("product_name", path)
    found = [line.rsplit(": ", 1)[0] for line in result.stdout.splitlines()]
    assert (result.returncode, found) == (1 if expected else 0, expected)


@pytest.mark.assertion("NAME-1")
@pytest.mark.parametrize(
    ("checked", "expected"),
    [
        pytest.param(
            [],
            ["cli/pyproject.toml:2: duplicate-command", "tools/pyproject.toml:2: duplicate-command"],
            id="the-whole-tree",
        ),
        pytest.param(
            ["tools/pyproject.toml"],
            ["tools/pyproject.toml:2: duplicate-command"],
            id="the-staged-manifest-alone",
        ),
    ],
)
def test_the_command_is_defined_by_one_console_script(named, checked, expected):
    """A second package defining the command would give the product name a second home in configuration, so every
    definition the check reads fails while there are two, also when the commit hook passes only the manifest a commit
    stages and the other definition sits in a file it never reads."""
    script = '[project.scripts]\nwidget = "tools.cli:main"\n'
    named.write("cli/pyproject.toml", script)
    named.write("tools/pyproject.toml", script)
    result = named.check("product_name", *checked)
    found = [line.rsplit(": ", 1)[0] for line in result.stdout.splitlines()]
    assert (result.returncode, found) == (1, expected)


@pytest.mark.assertion("NAME-1")
def test_without_a_readme_title_the_check_cannot_run(scratch):
    """With no title there is no name to look for, so the check says so and exits 2 instead of passing a tree it never
    checked."""
    scratch.write("module.py", "VALUE = 1\n")
    result = scratch.check("product_name", "module.py")
    assert result.returncode == 2
    assert "README.md has no" in result.stderr
