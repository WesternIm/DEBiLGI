"""Plain lines of every day that were not read: what one wants to be, how it is somewhere."""

from __future__ import annotations

import pytest

from debilgi.config import THOUGHT_FLAGS
from debilgi.language.productive_nlg import realize_thought
from debilgi.language.semantic_graph import read_thoughts
from debilgi.language.surface_coherence import evaluate_surface


@pytest.fixture(autouse=True)
def all_on(monkeypatch):
    for flag in THOUGHT_FLAGS:
        monkeypatch.setenv(f"DEBILGI_THOUGHT_{flag}", "1")


def places(line):
    (thought,) = read_thoughts(line, perspective="user")
    return {d.role: d.argument.head.surface for d in thought.dependencies}


@pytest.mark.parametrize("line, held", [
    ("Глеб хочет стать поваром.", {"action_complement": "стать", "direct_object": "поваром"}),
    ("Глеб раньше жил в Томске.", {"manner": "раньше", "location": "томске"}),
    ("Бабушка раньше работала поваром.", {"manner": "раньше", "direct_object": "поваром"}),
    ("В саду тихо.", {"predicate_complement": "тихо", "location": "саду"}),
    ("Глеб учит немецкий.", {"direct_object": "немецкий"}),
    ("Мы с Глебом соседи.", {"predicate_complement": "соседи", "topic": "глебом"}),
    ("Глеб рубит топором.", {"instrumental": "топором"}),
])
def test_it_is_read_whole(line, held):
    found = {role: word.casefold() for role, word in places(line).items()}
    assert held.items() <= found.items()


def test_with_what_is_not_what_is_done_to():
    assert places("Чем рубит Глеб?").keys() == {"subject", "instrumental"}
    assert places("Чем дышит рыба?").keys() == {"subject", "direct_object"}


@pytest.mark.parametrize("line", ["Глеб учит немецкий.", "Глеб хочет стать поваром.",
                                  "Глеб работал поваром раньше."])
def test_it_may_be_said_back(line):
    assert not evaluate_surface(line).hard_issues
    assert realize_thought(read_thoughts(line, perspective="user")[0], limit=1)[0].text == line
