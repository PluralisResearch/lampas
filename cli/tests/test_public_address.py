"""The operator's public address (`pluralis.cli.public_address`), which the box group's GCP rule and ring
placement's groups and rules admit, read from a trace that can't be reached (GPURUN-7), and the start of a box command,
which reads that address without loading ring placement's modules (GPURUN-6). Every expected value is written by hand.
"""

import re
import subprocess
import sys

import pytest

from pluralis.cli.public_address import operator_address
from pluralis.cli.rental import PreconditionError

# why: prints which of its arguments name a module loaded once the CLI has handed a box command to the box group's
# parser, as every box command's process does before its first step; the help that parser prints is dropped
LOADED_AT_START = """import contextlib, io, sys
from pluralis.cli.dispatch import main
with contextlib.redirect_stdout(io.StringIO()), contextlib.suppress(SystemExit):
    main(["box", "-h"])
print(*sorted(set(sys.argv[1:]) & sys.modules.keys()))
"""


@pytest.mark.model
@pytest.mark.assertion("GPURUN-6")
def test_a_gpu_run_command_starts_without_torch_numpy_or_scipy():
    """A box command's process loads none of torch, numpy and scipy before its first step. The GCP renter
    took the trace's URL and the operator's address from ring placement's command line and cloud modules, which load
    all three, so every command took about 1 s longer to start, 3 s from a cold disk, and the tests that start two
    commands one after the other ran past their 2 s budget."""
    command = (sys.executable, "-c", LOADED_AT_START, "torch", "numpy", "scipy")

    loaded = subprocess.run(command, capture_output=True, text=True, check=True).stdout

    assert loaded.split() == []


@pytest.mark.model
@pytest.mark.assertion("GPURUN-7")
def test_a_trace_that_cannot_be_reached_is_refused_with_its_url_and_error(unused_port):
    """An operator whose trace can't be reached, as from a network that blocks it, is refused by a line that names the
    trace's URL and the refused connection. Without the check, the address the trace never named would reach the rule
    that admits the operator, or the command would end in a traceback."""
    trace_url = f"http://127.0.0.1:{unused_port()}/cdn-cgi/trace"
    refusal = f"the trace at {re.escape(trace_url)} names no IPv4 address for this machine .*Connection refused"

    with pytest.raises(PreconditionError, match=refusal):
        operator_address(trace_url)
