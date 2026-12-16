"""The Hypothesis profiles every lane shares, registered when the test kit's plugin loads.

Locally a run uses Hypothesis's default profile without its deadline. Under CI, Hypothesis loads its built-in `ci`
profile itself: derandomised, no deadline, no example database, the failure blob printed. `debug` prints every example;
`nightly` searches long and keeps its examples (`pytest --hypothesis-profile=nightly --hypothesis-show-statistics`). No
profile has a deadline: the unit lane holds every test to its size budget, timing it again alone when a loaded run
goes over, so a deadline on each example would only fail a test that load slowed. A test never carries its own
`@settings`, except `suppress_health_check` with a reason, because an inline setting silently overrides the nightly
profile. No nightly job runs the Hypothesis tests, so no shared example database exists; one arrives with such a job.
"""

from hypothesis import Verbosity, settings
from hypothesis.database import DirectoryBasedExampleDatabase

DEFAULT = "default"
NIGHTLY = "nightly"
DEBUG = "debug"

# why: Hypothesis applies a new registration of the active profile at once, so a local run, on `default`, loses the
# 200 ms deadline, and a CI run keeps `ci`, which has none
settings.register_profile(DEFAULT, settings.get_profile(DEFAULT), deadline=None)
settings.register_profile(
    NIGHTLY,
    max_examples=5_000,
    deadline=None,
    print_blob=True,
    database=DirectoryBasedExampleDatabase(".hypothesis/examples"),
)
settings.register_profile(DEBUG, max_examples=20, deadline=None, verbosity=Verbosity.verbose, print_blob=True)
