"""Two lines nobody parted with a full stop are read as two."""

import pytest

from debilgi.language import stops
from debilgi.language.semantic_graph import read_thoughts


@pytest.fixture(autouse=True)
def _on(monkeypatch):
    from debilgi import config

    monkeypatch.setenv("DEBILGI_THOUGHT", "all")
    for name in config.THOUGHT_FLAGS:
        monkeypatch.setenv(f"DEBILGI_THOUGHT_{name}", "1")


def _doings(line):
    return {t.predicate.lemma for t in read_thoughts(line)}


@pytest.mark.parametrize("line", [
    "Петя купил новый дом в большом городе.", "Маша сказала, что Петя купил дом."])
def test_one_line_stays_one(line):
    assert stops.parted(line, read_thoughts(line), read_thoughts) is None


def test_two_run_together_are_both_read():
    line = ("наш завод построил новый мост через широкую реку "
            "старая фабрика выпускает детские игрушки для магазинов")
    assert {"построить", "выпускать"} <= _doings(line)
