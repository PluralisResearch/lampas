"""The five sentinels run over planted files. They check engine environment reads, patching our own code,
get_event_loop, the test ring's stage option outside the engine, and the CLI's pools and sleeps the operator's stop
can't end."""

import pytest

ENGINE_MODULE = "node/engine/src/pluralis/engine/stage/planted.py"
GETENV = 'import os\n\nLEVEL = os.getenv("LEVEL")\n'
TEST_FILE = "tests/test_planted.py"


def findings(scratch, path: str, source: str) -> list[str]:
    """Plant `source` at `path`, run the sentinels on it, and return the findings as `path:line: rule`."""
    scratch.write(path, source)
    result = scratch.check("sentinels", path)
    found = [line.rsplit(": ", 1)[0] for line in result.stdout.splitlines()]
    assert result.returncode == (1 if found else 0), result.stdout + result.stderr
    return found


@pytest.mark.assertion("SENTINEL-1")
@pytest.mark.parametrize(
    ("path", "source", "lines"),
    [
        pytest.param(ENGINE_MODULE, 'import os\n\nLEVEL = os.environ["LEVEL"]\n', [3], id="environ-subscript"),
        pytest.param(ENGINE_MODULE, GETENV, [3], id="getenv"),
        pytest.param(ENGINE_MODULE, "from os import environ\n", [1], id="imported-environ"),
        pytest.param(ENGINE_MODULE, "import dotenv\n", [1], id="dotenv"),
        pytest.param(ENGINE_MODULE, "from pydantic_settings import BaseSettings\n", [1], id="settings-model"),
        pytest.param("tools/planted.py", GETENV, [], id="a-tool-reads-its-environment"),
    ],
)
def test_an_environment_read_fails_only_under_the_engine(scratch, path, source, lines):
    """The engine's levers come through the manifest, the profile and its ports; an environment variable is a lever
    nobody reviews, so each read form fails at its line there, while a tool may read its environment."""
    assert findings(scratch, path, source) == [f"{path}:{line}: env-read" for line in lines]


@pytest.mark.assertion("SENTINEL-2")
@pytest.mark.parametrize(
    ("source", "lines"),
    [
        pytest.param(
            'def test_x(monkeypatch):\n    monkeypatch.setattr("pluralis.engine.x.y", 1)\n',
            [2],
            id="setattr-by-string",
        ),
        pytest.param(
            "from pluralis.testing import clock\n\n"
            "def test_x(monkeypatch):\n    monkeypatch.setattr(clock, 'FakeClock', None)\n",
            [4],
            id="setattr-on-an-imported-module",
        ),
        pytest.param(
            'from unittest import mock\n\nPATCH = mock.patch("pluralis.engine.ports")\n', [3], id="mock-patch"
        ),
        pytest.param(
            'from unittest.mock import patch\n\nPATCH = patch("pluralis.engine.ports")\n', [3], id="bare-patch"
        ),
        pytest.param(
            'def test_x(monkeypatch, tail):\n    monkeypatch.setattr(tail, "_head", None)\n',
            [2],
            id="a-private-attribute-through-a-variable",
        ),
        pytest.param(
            'def test_x(ring):\n    setattr(ring.stages[-1], "_head", None)\n',
            [2],
            id="the-setattr-builtin-through-an-index",
        ),
        pytest.param(
            "from unittest import mock\n\n"
            'def test_x(make_tail):\n    with mock.patch.object(make_tail(), "_head"):\n        pass\n',
            [4],
            id="patch-object-through-a-call",
        ),
        pytest.param(
            'def test_x(monkeypatch):\n    monkeypatch.setattr("os.getcwd", str)\n    monkeypatch.setenv("CI", "1")\n',
            [],
            id="a-third-party-name-and-the-environment",
        ),
        pytest.param(
            "import subprocess\n\ndef test_x(monkeypatch, module):\n"
            '    monkeypatch.setattr(subprocess.Popen, "_execute_child", None)\n'
            '    monkeypatch.setattr(module, "fsync", None)\n'
            '    monkeypatch.setattr("tempfile.template", "_scratch")\n',
            [],
            id="another-packages-private-attribute-and-public-names",
        ),
    ],
)
def test_only_patching_our_own_code_fails(scratch, source, lines):
    """Only ports are faked; a test that patches our own module has found a wrong boundary, so each form fails, and so
    does setting a private attribute through a variable, an index or a call, any of which can hold our object. Patching
    a third-party name, another package's private attribute through its import, or the environment is not a fake of
    our own code."""
    assert findings(scratch, TEST_FILE, source) == [f"{TEST_FILE}:{line}: patched-own-module" for line in lines]


@pytest.mark.assertion("SENTINEL-3")
@pytest.mark.parametrize(
    ("source", "line"),
    [
        pytest.param("import asyncio\n\nLOOP = asyncio.get_event_loop()\n", 3, id="call"),
        pytest.param("from asyncio import get_event_loop\n", 1, id="import"),
    ],
)
def test_get_event_loop_fails_even_in_the_sink(scratch, source, line):
    """The sink's per-file ruff exemption lifts all of TID251 there, so this sentinel holds the get_event_loop ban in
    the one file ruff no longer guards."""
    sink = "node/telemetry/src/pluralis/telemetry/sink.py"
    assert findings(scratch, sink, source) == [f"{sink}:{line}: get-event-loop"]


# why: a stage's command line as a launcher writes it, in Python and in Rust, the option on its second line
PYTHON_COMMAND = 'COMMAND = ["python", "-m", "pluralis.engine", "--node-id", "node-1",\n    "--test-ring"]\n'
RUST_COMMAND = 'let command = ["--node-id", "node-1",\n    "--test-ring"];\n'


@pytest.mark.assertion("SENTINEL-4")
@pytest.mark.parametrize(
    ("path", "source", "lines"),
    [
        pytest.param("node/nodelet/src/pluralis/nodelet/stages.py", PYTHON_COMMAND, [2], id="the-daemon-in-python"),
        pytest.param("node/nodelet/src/stages.rs", RUST_COMMAND, [2], id="the-daemon-in-rust"),
        pytest.param("node/transport/crates/launch/src/main.rs", RUST_COMMAND, [2], id="another-node-package"),
        pytest.param("node/engine/src/pluralis/engine/__main__.py", PYTHON_COMMAND, [], id="the-engine-defines-it"),
        pytest.param("tools/testing/src/pluralis/testing/ring.py", PYTHON_COMMAND, [], id="the-test-kits-launcher"),
    ],
)
def test_the_test_ring_option_fails_under_node_outside_the_engine(scratch, path, source, lines):
    """A daemon or another node package that starts a stage with --test-ring lets a manifest alone make a ring decode
    greedily, so the option fails at its line under node/ outside the engine, whatever the file's language, while the
    engine that defines it and the test kit's launcher, which starts test rings, may name it."""
    assert findings(scratch, path, source) == [f"{path}:{line}: test-ring-option" for line in lines]


# why: a pool and a sleep as a CLI module writes them, the sleep on its third line and the pool's import on its first
POOL = "from concurrent.futures import ThreadPoolExecutor\n"
SLEEP = "import time\n\ntime.sleep(1)\n"


@pytest.mark.assertion("SENTINEL-5")
@pytest.mark.parametrize(
    ("path", "source", "lines"),
    [
        pytest.param("cli/src/pluralis/cli/planted.py", POOL, [1], id="a-bare-pool-in-the-cli"),
        pytest.param("cli/src/pluralis/cli/placement/planted.py", SLEEP, [3], id="a-sleep-in-the-cli"),
        pytest.param(
            "cli/src/pluralis/cli/planted.py", "import time as clock\n\nclock.sleep(1)\n", [3], id="a-renamed-sleep"
        ),
        pytest.param(
            "cli/src/pluralis/cli/planted.py",
            "from concurrent.futures.thread import ThreadPoolExecutor\n",
            [1],
            id="a-pool-from-its-own-module",
        ),
        pytest.param("cli/src/pluralis/cli/planted.py", "from concurrent.futures import *\n", [1], id="a-star-pool"),
        pytest.param("cli/src/pluralis/cli/planted.py", "from time import *\n\nsleep(1)\n", [1], id="a-star-sleep"),
        pytest.param("cli/src/pluralis/cli/stops.py", POOL + SLEEP, [], id="stops-defines-their-replacements"),
        pytest.param("cli/src/pluralis/cli/placement/probe.py", SLEEP, [], id="a-script-the-box-runs"),
        pytest.param("cli/src/pluralis/cli/placement/route.py", SLEEP, [], id="the-route-script-the-box-runs"),
        pytest.param("tools/testing/src/pluralis/testing/planted.py", POOL, [], id="outside-the-cli"),
    ],
)
def test_a_pool_or_a_sleep_the_operators_stop_cant_end_fails_in_the_cli(scratch, path, source, lines):
    """A bare thread pool or sleep in the CLI's code fails at its line, since the operator's stop raises in the main
    thread alone and only `stops.Threads` and `stops.pause` carry it to a worker: a bare pool's block would wait on its
    workers' calls to their own bounds with every box billing. `stops.py`, which defines both, the scripts a box runs
    on its own and code outside the CLI pass."""
    assert findings(scratch, path, source) == [f"{path}:{line}: unstoppable-wait" for line in lines]
