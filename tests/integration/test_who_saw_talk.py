"""What another one has in mind is what they saw and were told, not what the agent knows."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from debilgi.config import THOUGHT_FLAGS
from debilgi.language import who_saw

HARNESS = Path(__file__).resolve().parents[2] / "scripts" / "offline" / "seed_harness.py"
MOVED = ["Рома положил нож в ящик.", "Рома ушёл.", "Лена переложила нож в раковину."]


@pytest.fixture(autouse=True)
def all_on(monkeypatch, tmp_path):
    for flag in THOUGHT_FLAGS:
        monkeypatch.setenv(f"DEBILGI_THOUGHT_{flag}", "1")
    monkeypatch.delenv("DEBILGI_DISTRIBUTIONAL_DIR", raising=False)
    monkeypatch.chdir(tmp_path)


async def _talk(tmp_path, said) -> str:
    spec = importlib.util.spec_from_file_location("offline_seed_harness_who_saw", HARNESS)
    harness = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(harness)
    async with harness.OfflineChat(tmp_path / "empty.sqlite3") as chat:
        for line in said:
            reply = await chat.say(line)
    return reply


@pytest.mark.parametrize("said, answer", [
    ([*MOVED, "Где Рома будет искать нож?"], "Рома будет искать нож в ящике."),
    ([*MOVED, "Где Лена будет искать нож?"], "Наверное, Лена будет искать нож в раковине."),
    ([*MOVED, "Где нож на самом деле?"], "Наверное, нож в раковине."),
    ([*MOVED, "Рома вернулся.", "Рома знает, где нож?"], "Рома не знает, где нож."),
    ([*MOVED, "Рома думает, что нож в ящике?"], "Рома думает, что нож в ящике."),
    ([*MOVED, "Рома видел, как Лена переложила нож?"],
     "Рома не видел, как Лена переложила нож."),
    # and why
    ([*MOVED, "Где Рома будет искать нож?", "Почему?"],
     "Рома не видел, как Лена переложила нож в раковину."),
    ([*MOVED, "Лена сказала Роме, что нож в шкафу.", "Где Рома будет искать нож?"],
     "Рома будет искать нож в шкафу."),
    ([*MOVED, "Лена сказала Роме, что нож в шкафу.", "Где Рома будет искать нож?", "Почему?"],
     "Лена сказала Роме, что нож в шкафу."),
])
async def test_one_knows_what_one_saw(tmp_path, said, answer):
    assert await _talk(tmp_path, said) == answer


@pytest.mark.parametrize("story, question, answer", [
    ("Гена и Рита в гостиной. Кот на диване. Гена вышел на балкон. Кот прыгнул на шкаф.",
     "Где Гена думает, что кот?", "Гена думает, что кот на диване."),
    ("Гена на работе. Рита дома. Рита положила документы в папку.",
     "Гена знает, где документы?", "Гена не знает, где документы."),
    ("Рита положила кольцо в шкатулку. Рита уснула. Гена спрятал кольцо в чайник.",
     "Где Рита будет искать кольцо?", "Рита будет искать кольцо в шкатулке."),
    # told to someone else it does not reach one
    ("Рита положила кольцо в шкатулку. Рита ушла. Гена спрятал кольцо в чайник. "
     "Гена сказал Оле, что кольцо в чайнике.",
     "Где, по мнению Риты, кольцо?", "По мнению Риты, кольцо в шкатулке."),
    ("Рита положила кольцо в шкатулку. Рита ушла. Гена спрятал кольцо в чайник. "
     "Гена не сказал Рите, что кольцо в чайнике.",
     "Где Рита будет искать кольцо?", "Рита будет искать кольцо в шкатулке."),
    # … and whichever word one was told by
    ("Рита положила кольцо в шкатулку. Рита ушла. Гена спрятал кольцо в чайник. "
     "Гена шепнул Рите, что кольцо в чайнике.",
     "Где Рита будет искать кольцо?", "Рита будет искать кольцо в чайнике."),
    ("Гена оставил лопату у сарая. Гена пошёл за водой. Рита унесла лопату в беседку.",
     "Где Гена будет искать лопату?", "Гена будет искать лопату у сарая."),
    # one did what nobody told the outcome of: whether they saw it cannot be known
    ("Рита положила кольцо в шкатулку. Рита отвернулась. Гена спрятал кольцо в чайник.",
     "Где Рита будет искать кольцо?", None),
    ("Рита положила кольцо в шкатулку. Рита отошла к окну. Гена спрятал кольцо в чайник.",
     "Где Рита будет искать кольцо?", None),
    ("Рита положила кольцо в шкатулку. Вор вытащил кольцо.", "Рита знает, где кольцо?", None),
    # who is not in the story, and what is not in it
    ("Рита положила кольцо в шкатулку.", "Где Петя будет искать кольцо?", None),
    ("Рита положила кольцо в шкатулку.", "Где Рита будет искать ключ?", None),
    ("Рита положила кольцо в шкатулку.", "Где Рита купила кольцо?", None),
])
def test_a_story_is_lived_through_for_each(story, question, answer):
    assert who_saw.answer(question, [story]) == answer


def test_the_words_are_found_from_the_lesson(tmp_path, monkeypatch):
    lesson = who_saw.learnt()
    assert {"уснуть"} <= lesson.off and {"вернуться", "проснуться"} <= lesson.on
    assert {"сказать", "увидеть"} <= lesson.tells and "видеть" in lesson.sees
    assert dict(lesson.minds)["искать"] == "picture" and dict(lesson.minds)["знать"] == "knowledge"
    monkeypatch.setenv(who_saw.ENV_LESSON, str(tmp_path / "none.txt"))
    assert who_saw.answer("Где Рома будет искать нож?", MOVED) is None  # with no lesson, nothing


async def test_what_is_told_is_not_asked_back(tmp_path):
    """«Гена видел это» is heard, whatever «это» may stand for; a request still asks."""
    assert await _talk(tmp_path, [*MOVED, "Гена видел это."]) is None
    assert await _talk(tmp_path, [*MOVED, "Гена видел это.", "Где Гена будет искать нож?"]
                       ) == "Наверное, Гена будет искать нож в раковине."
