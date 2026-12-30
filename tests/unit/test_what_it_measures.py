"""«Какова масса?» asks as «Какая масса?» does, and what a thing is equal to is told in order."""

import pytest

from debilgi import config
from debilgi.language.semantic_graph import read_thoughts


@pytest.fixture(autouse=True)
def _thinks(monkeypatch):
    for flag in config.THOUGHT_FLAGS:
        monkeypatch.setenv(f"DEBILGI_THOUGHT_{flag}", "1")


@pytest.mark.parametrize(("one", "other"), [
    ("Какова масса Земли?", "Какая масса Земли?"),
    ("Каковы причины войны?", "Какие причины войны?"),
    ("Каково население Омска?", "Какое население Омска?")])
def test_the_short_form_asks_the_same(one, other):
    def said(line):
        return [(t.clause_kind, t.focus_role, [(d.role, d.argument.head.lemma)
                                               for d in t.dependencies])
                for t in read_thoughts(line)]

    assert said(one) == said(other) != []


def test_a_short_form_stands_before_what_it_asks_for():
    from debilgi.language.productive_nlg import _render_argument

    equal = read_thoughts("Масса Земли равна 6 секстиллионам тонн.")[0].dependencies[1].argument
    assert _render_argument(equal, case="dative") == "равна 6 секстиллионам тонн"
