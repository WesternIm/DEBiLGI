"""What was learnt or read under one set of switches is not kept for a test with another.

Lessons and readings are kept by their arguments and not by the switches (a live bot never flips
them), so a test that had some of them off would leave its half-learnt lessons to the next ones.
"""

import os
import sys

import pytest

_kept_under = None
_ENVIRON = os.environ  # (the real one: a test may put another in its place)


def _switches():
    return {name: value for name, value in _ENVIRON.items() if name.startswith("DEBILGI_")}


def _forget_all():
    for name, module in list(sys.modules.items()):
        if not name.startswith("debilgi"):
            continue
        for one in list(vars(module).values()):
            if callable(clear := getattr(one, "cache_clear", None)) and getattr(
                    one, "__module__", None) == name:
                clear()


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_call(item):
    global _kept_under
    if (now := _switches()) != _kept_under:
        if _kept_under is not None:
            _forget_all()
        _kept_under = now
    yield
    if _switches() != now:
        _kept_under = {}
