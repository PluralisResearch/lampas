"""The gpu lane's summary of what its records name: each line a test adds through `lane_summary` is printed under one
heading at the end of the pytest run's output, after every test ran, beside the failures, so what a record names is
read with the outcome and not only from the JUnit file. Lines come in the order the tests ran, which pytest-randomly
shuffles, so each line names its record. The lane runs its tests in one process (`-n 0`), whose terminal prints it."""

import pytest

_LINES = pytest.StashKey[list[str]]()


@pytest.fixture
def lane_summary(request: pytest.FixtureRequest) -> list[str]:
    """The lines the lane's summary prints, in the order the tests add them."""
    return request.config.stash.setdefault(_LINES, [])


def pytest_terminal_summary(terminalreporter: pytest.TerminalReporter, config: pytest.Config) -> None:
    """Print the lines the tests added, under one heading, once any test added one."""
    lines = config.stash.get(_LINES, [])
    if lines:
        terminalreporter.section("what the records name")
        for line in lines:
            terminalreporter.write_line(line)
