"""Every pytest session in this repository loads the test kit's plugin from here (`pluralis.testing.plugin`).

pytest imports a plugin named by `-p` while it parses the command line, before any `pytest_load_initial_conftests`
hook runs, and pytest-cov starts measuring in that hook. A plugin loaded with `-p` therefore runs its module-level
lines (its imports, constants and `def` and `class` statements) before coverage starts, and they read as never run.
pytest imports this root conftest after that hook, so under `--cov` the plugin and the test-kit modules it imports
are measured from their first line. Under xdist, each worker imports the plugin before its own coverage starts, and
the controller's measurement of the import is what records those lines.
"""

import signal

# why: a test that sends SIGINT needs it delivered, and a run launched in the background inherits it ignored.
if signal.getsignal(signal.SIGINT) is signal.SIG_IGN:
    signal.signal(signal.SIGINT, signal.default_int_handler)

pytest_plugins = ("pluralis.testing.plugin",)
