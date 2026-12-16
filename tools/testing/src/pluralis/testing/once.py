"""A value computed once per key for a pytest module's tests, its failure kept and raised again for every later key's
caller, so a long setup that failed never starts over within the run.

A failure is anything the computation raised, `BaseException`s among them, since pytest-timeout ends a test that ran
past its bound with one (`pytest.fail`'s `Failed`); the computation's own exception is raised again, unchanged. Used by
the checkpoint step's stage runs (`node/engine/tests/gpu/test_v4_stages.py`), whose setup takes hours.
"""

import sys
from collections.abc import Callable


class Once[K, V]:
    """`compute`'s value for each key, computed at the first call for that key and kept; a key whose computation
    raised raises the same exception at every later call, without computing again."""

    def __init__(self, compute: Callable[[K], V]) -> None:
        self._compute = compute
        self._values: dict[K, V] = {}
        self._failures: dict[K, BaseException] = {}

    def __call__(self, key: K) -> V:
        if key in self._failures:
            raise self._failures[key]
        if key not in self._values:
            try:
                self._values[key] = self._compute(key)
            finally:
                # why: a computation that raised leaves no value, and its exception, still propagating, is kept for
                # every later caller
                failure = sys.exception()
                if failure is not None and key not in self._values:
                    self._failures[key] = failure
        return self._values[key]
