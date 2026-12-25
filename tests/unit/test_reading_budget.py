import pytest

from debilgi.language import heard_forms, reading_budget, thinking
from debilgi.language.morphology import DEFAULT_MORPHOLOGY


def test_evidence_and_ambiguity():
    prose = "Сегодня мы ходили в лес и собирали грибы. " * 55
    assert reading_budget.allowance(prose) == reading_budget.WINDOW
    assert 0 < reading_budget.allowance("abc 0 / 12 " * 4) < reading_budget.WINDOW
    assert reading_budget.allowance("abc 0 / 12 " * 40) == 0
    assert reading_budget.allowance("<@123456> 3x = 12") == reading_budget.WINDOW


def test_clock_stops_an_active_reader_and_restores_context(monkeypatch):
    now = 1.0
    monkeypatch.setattr(reading_budget, "monotonic", lambda: now)
    monkeypatch.setenv(thinking.ENV_SECONDS, "0.25")
    budget = reading_budget.Budget.start("Кто пришёл?")
    with reading_budget.reading(budget):
        reading_budget.check()
        now += 0.26
        with pytest.raises(reading_budget.Unread):
            DEFAULT_MORPHOLOGY.analyze_sentence("Вчера мальчики увидели воробья.")
    assert budget.rejected
    reading_budget.check()
    assert DEFAULT_MORPHOLOGY.analyze_sentence("Вчера мальчики увидели воробья.").readings


def test_shared_book_can_change_between_readings(monkeypatch):
    monkeypatch.setattr(heard_forms, "_current", object)
    with heard_forms.one_edition():
        first = heard_forms.ready()
        assert heard_forms.ready() is first
    assert heard_forms.ready() is not first


def test_shared_lessons_do_not_extend_a_short_budget(monkeypatch):
    now = 0
    monkeypatch.setattr(reading_budget, "monotonic", lambda: now)
    monkeypatch.delenv(thinking.ENV_SECONDS, raising=False)

    @thinking.aside
    def lesson():
        nonlocal now
        now += 6

    with reading_budget.reading(reading_budget.Budget.start("Маша вышла.")):
        lesson()
        reading_budget.check()
    monkeypatch.setenv(thinking.ENV_SECONDS, "0.2")
    with reading_budget.reading(reading_budget.Budget.start("Маша вышла.")):
        lesson()
        with pytest.raises(reading_budget.Unread):
            reading_budget.check()


def test_only_the_unread_runs_become_gaps():
    unknown = "а" * 50
    text = f"<@23>Глянь {unknown}. Что это? И {unknown}!"
    assert reading_budget.with_gaps(text) == ("<@23>Глянь …. Что это? И …!", 2)
    assert reading_budget.with_gaps(unknown) == (unknown, 0)
