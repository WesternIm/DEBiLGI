"""«Если», «или», «не» drawn at random: nothing wrong is concluded."""

import importlib.util
from pathlib import Path

import pytest

from debilgi.config import THOUGHT_FLAGS

_PATH = Path(__file__).resolve().parents[2] / "scripts" / "offline" / "propositions_bench.py"
_SPEC = importlib.util.spec_from_file_location("propositions_bench", _PATH)
bench = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(bench)


@pytest.fixture(autouse=True)
def flags(monkeypatch):
    for flag in THOUGHT_FLAGS:
        monkeypatch.setenv(f"DEBILGI_THOUGHT_{flag}", "1")


def test_what_follows_is_concluded_and_nothing_else():
    wrong, missed = [], []
    for at in range(60):
        told, asked, right = bench.problem(7, at)
        got = bench.answer(told, asked)
        if got in {bench.YES, bench.NO} and got != right:
            wrong.append((*told, asked, right, got))
        elif got != right:
            missed.append((*told, asked, right, got))
    assert not wrong
    assert len(missed) <= 3


@pytest.mark.parametrize("told,asked,right", [
    # what follows is told and not what it follows from
    (["Если Захар поёт, то Марат спит.", "Марат спит."], "Захар поёт?", bench.UNKNOWN),
    (["Если Захар поёт, то Марат спит.", "Захар не поёт."], "Марат спит?", bench.UNKNOWN),
    (["Если Захар поёт, то Марат спит.", "Марат не спит."], "Захар поёт?", bench.NO),
    # one of the two being so leaves the other open
    (["Захар не поёт или Марат спит.", "Марат спит."], "Захар поёт?", bench.UNKNOWN),
    (["Захар не поёт или Марат спит.", "Захар поёт."], "Марат спит?", bench.YES),
])
def test_the_well_known_slips(told, asked, right):
    assert bench.answer(told, asked) == right
