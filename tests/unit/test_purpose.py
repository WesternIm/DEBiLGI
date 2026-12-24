"""«Тимур поехал в Омск, чтобы учиться.»: what a thing is done for stays with it."""

from __future__ import annotations

import pytest

from debilgi.config import THOUGHT_FLAGS
from debilgi.language.productive_nlg import realize_thought
from debilgi.language.semantic_graph import moves_on_records, read_thoughts


@pytest.fixture(autouse=True)
def all_on(monkeypatch):
    for flag in THOUGHT_FLAGS:
        monkeypatch.setenv(f"DEBILGI_THOUGHT_{flag}", "1")


def what_for(line):
    return [d.argument.head.surface for t in read_thoughts(line, perspective="user")
            for d in t.dependencies if d.role == "purpose"]


@pytest.mark.parametrize("line, purpose, said", [
    ("Глеб уехал в Томск, чтобы работать.", "чтобы работать",
     "Глеб уехал в Томск, чтобы работать."),
    ("Чтобы не замёрзнуть, Оля надела шубу.", "чтобы не замёрзнуть",
     "Оля надела шубу, чтобы не замёрзнуть."),
    ("Я купил краску, чтобы покрасить мой забор.", "чтобы покрасить твой забор",
     "Ты купил краску, чтобы покрасить твой забор."),
])
def test_it_is_kept_and_said_back(line, purpose, said):
    assert what_for(line) == [purpose]
    assert realize_thought(read_thoughts(line, perspective="user")[0], limit=1)[0].text == said


@pytest.mark.parametrize("line", [
    "Глеб хочет, чтобы Оля пришла.", "Оля сказала, чтобы он ушёл.",
    "Глеб слишком устал, чтобы бегать.", "Вместо того, чтобы работать, Глеб спал.",
    "Чтоб ты знал, Глеб дома."])
def test_a_wish_is_no_purpose(line):
    assert not what_for(line)


@pytest.mark.parametrize("asked, answer", [
    ("Зачем Глеб уехал в Томск?", "Глеб уехал в Томск, чтобы работать."),
    ("Почему Глеб уехал в Томск?", "Глеб уехал в Томск, чтобы работать."),
    ("Для чего Глеб уехал в Томск?", "Глеб уехал в Томск, чтобы работать."),
    ("Куда уехал Глеб?", "Глеб уехал в Томск."),  # it was not asked for
])
def test_a_question_is_answered_by_it(asked, answer):
    told = read_thoughts("Глеб уехал в Томск, чтобы работать.", perspective="user")
    (kind, thought), *_ = moves_on_records(read_thoughts(asked, perspective="user")[0], told)
    assert (kind, realize_thought(thought, limit=1)[0].text) == ("answer", answer)
