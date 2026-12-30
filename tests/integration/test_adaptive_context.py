"""Contrasts come from this conversation, not from a vocabulary of decision criteria."""

import pytest

from debilgi import config
from debilgi.language.adaptive_context import consider, grounds, resume
from debilgi.language.semantic_graph import read_thoughts
from tests.integration.test_scene_talk import chat  # noqa: F401

CASES = "Вера любит спорт. Вера выбирает поезд. Олег любит музыку. Олег выбирает автобус."
GOAL = "Что выбирает Петя?"


@pytest.fixture(autouse=True)
def enable(monkeypatch):
    for flag in config.THOUGHT_FLAGS:
        monkeypatch.setenv(f"DEBILGI_THOUGHT_{flag}", "1")


async def test_asks_resumes_and_accounts_for_its_guess(chat):  # noqa: F811
    await chat.say(CASES)
    assert await chat.say(GOAL) == "Петя любит спорт или музыку?"
    assert await chat.say("Петя любит спорт.") == "Наверное, поезд."
    why = await chat.say("Почему?")
    assert "Петя любит спорт" in why and "Олег выбирает автобус" in why


async def test_proposed_target_is_not_assumed(chat):  # noqa: F811
    await chat.say(CASES + " Я люблю спорт.")
    assert (
        await chat.say("Что выбрать?") == "Ты хочешь выбрать между вариантами «поезд или автобус»?"
    )
    assert await chat.say("Да.") == "Наверное, поезд."


async def test_a_counterexample_invalidates_an_analogy(chat):  # noqa: F811
    assert await chat.say(CASES + " Петя любит спорт. " + GOAL) == "Наверное, поезд."
    assert (
        await chat.say("Оля любит спорт. Оля выбирает автобус. " + GOAL)
        == "Чем отличаются Вера и Оля?"
    )


def test_use_only_the_actual_question_and_relevant_reply():
    before = [CASES, GOAL]
    asked = consider(GOAL, [CASES])
    assert resume("Оля любит спорт.", before, asked.text) is None
    assert resume("Петя любит спорт.", before, "?") is None
    assert grounds(before, "Другой ответ.") is None
    broad = [CASES + " Я люблю спорт.", "Что выбрать?"]
    offered = consider(broad[-1], broad[:-1])
    assert resume("Нет.", broad, offered.text) is None
    assert consider(GOAL, [CASES, "Петя выбирает такси."]) is None


def test_negative_evidence_is_not_absence_and_modality_is_not_observation(monkeypatch):
    facts = "Вера читает. Вера бегает. Олег не читает. Олег не бегает."
    assert consider("Петя бегает?", [facts, "Петя не читает."]).text == "Наверное, нет."
    assert consider("Петя бегает?", [facts, "Петя может читать."]).text == "Петя читает?"
    monkeypatch.setenv("DEBILGI_THOUGHT_WONDER", "0")
    assert consider("Петя бегает?", [facts]) is None
    monkeypatch.setenv("DEBILGI_THOUGHT_FRAMES", "0")
    assert consider(GOAL, [CASES, "Петя любит спорт."]) is None


def test_what_was_told_of_other_things_is_not_read_again(monkeypatch):
    from debilgi.language import adaptive_context

    read = []
    monkeypatch.setattr(adaptive_context, "read_thoughts", lambda line: read.append(
        line) or read_thoughts(line))
    # (Wikipedia: an observatory, its first years)
    told = ["Обсерватория основана в 1881 году.", "Во время войны она прекратила наблюдения.",
            "Астрономы открыли спутник."]
    assert consider("Что открыли астрономы?", told) is None
    assert read == ["Что открыли астрономы?", "Астрономы открыли спутник."]
