"""One reader for any language: which marks show which role is learned from phrases, not given."""

import importlib.util
import random
import sys
from pathlib import Path

import pytest

from debilgi.language.marks import LanguageMarks, telling_in_russian
from debilgi.language.semantic_graph import moves_on_records, read_thoughts

_BENCH = Path(__file__).parents[2] / "scripts" / "offline" / "marks_bench.py"
_SIDE = {"at", "to", "from", "with", "about", "whose"}


@pytest.fixture(scope="module")
def bench():
    import os

    kept = dict(os.environ)
    spec = importlib.util.spec_from_file_location("marks_bench", _BENCH)
    module = importlib.util.module_from_spec(spec)
    sys.modules["marks_bench"] = module
    spec.loader.exec_module(module)
    for name in set(os.environ) - set(kept):
        del os.environ[name]
    return module


@pytest.fixture(scope="module")
def taught(bench):
    return {language: LanguageMarks.learn(bench.lesson(language)) for language in bench.LANGUAGES}


def _side(bench, marks, language):
    """How many of the roles a word's place cannot tell (where, to whom…) are right."""
    right = whole = 0
    for name, line, truth in bench.rows("check.tsv")[1:]:
        if name == language:
            for (_, role, _), wanted in zip(marks.roles(line), truth.split(), strict=True):
                if set(wanted.split("|")) & _SIDE:
                    whole += 1
                    right += role in wanted.split("|")
    return right / whole


def test_russian_puts_its_cases_into_common_roles():
    telling = telling_in_russian("Петя дал книгу Маше")
    assert [role for _, role in telling.words] == ["who", "doing", "what", "to"]
    assert telling_in_russian("Мама не купила молоко").negated
    assert telling_in_russian("Где живёт Петя?").asked == "at"
    assert telling_in_russian("Кто купил машину?").asked == "who"


@pytest.mark.parametrize("language, least", [("kk", 0.88), ("tr", 0.88), ("en", 0.75)])
def test_one_code_reads_new_phrases_of_each_language(bench, taught, language, least):
    right, whole, _, _ = bench.score(taught[language], language)
    assert right / whole >= least


def test_what_is_learned_comes_from_the_meaning_not_from_the_place(bench, taught):
    lesson = bench.lesson("kk")
    told = [telling for _, telling in lesson]
    random.Random(1).shuffle(told)
    mixed = LanguageMarks.learn([(line, t) for (line, _), t in zip(lesson, told, strict=True)])
    assert _side(bench, taught["kk"], "kk") >= 0.8
    assert _side(bench, mixed, "kk") <= 0.3


def test_who_and_whom_are_not_told_by_what_the_words_are(taught):
    for line, who in (("Ит мысықты көреді", "Ит"), ("Мысық итті көреді", "Мысық")):
        assert next(w for w, role, _ in taught["kk"].roles(line) if role == "who") == who
    for line, who in (("The dog saw the cat", "dog"), ("The cat saw the dog", "cat")):
        assert next(w for w, role, _ in taught["en"].roles(line) if role == "who") == who


def test_not_and_time_are_marks_too(taught):
    assert taught["kk"].read("Марат кофені білмейді").negated
    assert not taught["kk"].read("Марат кітапты оқиды").negated
    assert taught["tr"].read("Murat kitabı okuyor").semantic_time.tense == "present"
    assert taught["tr"].read("Murat kitabı aldı").semantic_time.tense == "past"


def test_told_in_kazakh_asked_in_russian(monkeypatch, taught):
    for flag in ("LANGUAGE", "INFERENCE", "WIDE", "ANSWER"):
        monkeypatch.setenv(f"DEBILGI_THOUGHT_{flag}", "1")
    fact = taught["kk"].read("Мысық балықты жеді")
    assert fact.predicate.lemma == "есть"
    question, = read_thoughts("Что ест кошка?")
    kind, answer = moves_on_records(question, (fact,))[0]
    assert kind == "answer"
    assert {d.role: d.argument.head.lemma for d in answer.dependencies} == {
        "subject": "кошка", "direct_object": "рыба"}


def test_told_in_russian_asked_in_kazakh_and_turkish(monkeypatch, taught):
    for flag in ("LANGUAGE", "INFERENCE", "WIDE", "ANSWER"):
        monkeypatch.setenv(f"DEBILGI_THOUGHT_{flag}", "1")
    facts = read_thoughts("Марат живёт в Омске")
    question = taught["kk"].read("Марат қайда тұрады?")
    assert (question.clause_kind, question.focus_role) == ("question", "location")
    kind, answer = moves_on_records(question, facts)[0]
    assert kind == "answer"
    assert {d.role: d.argument.head.lemma for d in answer.dependencies} == {
        "subject": "марат", "location": "омск"}
    assert taught["tr"].read("Murat nerede yaşıyor?").focus_role == "location"


def test_a_doing_has_one_doer_so_the_other_word_is_told_by_what_is_left(taught):
    said = {role: word for word, role, _ in taught["kk"].roles("Машинаны кім сатып алды?")}
    assert (said["who"], said["what"]) == ("кім", "Машинаны")
    said = {role: word for word, role, _ in taught["en"].roles("What does the cat eat?")}
    assert (said["what"], said["who"], said["doing"]) == ("What", "cat", "eat")


def test_a_word_with_a_new_meaning_in_every_line_only_helps(taught):
    assert "does" in taught["en"].helpers
    assert "жұмыс" in taught["kk"].helpers  # «жұмыс істейді»
    assert taught["en"].concept("does") is None


def test_one_word_may_say_two_concepts(taught):
    assert {"видеть", "смотреть"} <= taught["kk"].senses("көреді")


def test_an_unsure_or_empty_line_is_not_read(taught):
    assert taught["kk"].read("") is None
    assert taught["kk"].read("?!") is None
    assert taught["en"].read("hmm") is None


def test_a_tiny_lesson_does_not_break():
    marks = LanguageMarks.learn([("Петя Мәскеуде тұрады", telling_in_russian(
        "Петя живёт в Москве"))])
    assert len(marks.roles("Маша Омбыда тұрады")) == 3
    assert LanguageMarks.learn([]).roles("сәлем") == []


@pytest.mark.parametrize("line, roles", [
    ("Кого видит Петя?", {"кто": "what", "петя": "who"}),
    ("Кого убил Ильтериш?", {"кто": "what", "ильтериш": "who"}),
    ("Что отправил Тоньюкук?", {"что": "what", "тоньюкук": "who"}),
    ("Что пьёт лошадь?", {"что": "what", "лошадь": "who"}),
    ("Кто варит суп?", {"кто": "who", "суп": "what"}),
    ("Каган пришёл в Отюкен", {"каган": "who", "отюкен": "to"}),
    ("Где сидит Бумын?", {"где": "at", "бумын": "who"}),
    ("Учитель дал Динаре книгу", {"учитель": "who", "динара": "to", "книга": "what"}),
    ("У кого живёт Маша?", {"кто": "at"}),
])
def test_the_russian_teacher_reads_the_whole_line(line, roles):
    told = dict(telling_in_russian(line).words)
    assert {word: told.get(word) for word in roles} == roles
