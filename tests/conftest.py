"""What was learnt or read under one set of switches is not kept for a test with another.

Lessons and readings are kept by their arguments and not by the switches (a live bot never flips
them), so a test that had some of them off would leave its half-learnt lessons to the next ones.
"""

import gc
import os

import pytest

_kept_under = None


def _switches():
    return {name: value for name, value in os.environ.items() if name.startswith("DEBILGI_")}


def _forget_all():
    for one in gc.get_objects():
        if callable(clear := getattr(type(one), "cache_clear", None)) and str(
                getattr(one, "__module__", "")).startswith("debilgi"):
            clear(one)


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
