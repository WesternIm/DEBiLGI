"""Late inhibition (DEBILGI_LATE_INHIBITION): only what can be said suppresses its rivals."""

from dataclasses import replace

from debilgi.language.dialogue_learning import ObservedDialogueForm, inhibiting_forms
from tests.integration.test_form_reactions import event, learned  # noqa: F401


def form(clause_kind="fragment", *, component="core", recovery_only=False):
    base = ObservedDialogueForm(
        slots=({"surface": "ого", "lemma": "ого", "part": "interjection",
                "binding": "speech_act"},),
        clause_kind=clause_kind, prompt_act="statement", response_act="statement",
        evidence_ids=("seed:1",), support=1, relevance=1.0, meaning="acknowledge")
    return replace(base, component=component, recovery_only=recovery_only)


def test_flag_off_keeps_every_computed_form_as_an_inhibitor():
    computed = (form(recovery_only=True), form("question"), form(component="suffix"))
    assert inhibiting_forms(computed, None) == computed


def test_a_reserve_mark_or_a_blocked_question_does_not_inhibit():
    reserve, question, tone = (form(recovery_only=True), form("question"),
                               form(component="suffix"))
    assert inhibiting_forms((reserve, question, tone), False) == ()
    # A question that may be asked still wins over the generic appraisal.
    assert inhibiting_forms((reserve, question, tone), True) == (question,)
    said = form()
    assert inhibiting_forms((said, question), False) == (said,)


async def test_a_cheer_after_a_negated_report_is_a_vote_not_a_veto(
        learned, monkeypatch, tmp_path):  # noqa: F811
    # (nothing learned of words yet: the ready book of signs knows «любить»)
    monkeypatch.setenv("DEBILGI_DISTRIBUTIONAL_DIR", str(tmp_path))
    _, learning, observe = learned
    for i in range(20):
        await observe(event(1 + i * 2, "я люблю зумбрак"))
        await observe(event(2 + i * 2, "Это круто!", actor=4, parent=1 + i * 2))
    # «Круто!» after «я не люблю X» flips to a negative reading of «любить»: one such pair
    # used to veto twenty positive ones.
    await observe(event(50, "я не люблю фыркун"))
    await observe(event(51, "Круто!", actor=4, parent=50))
    await observe(event(52, "как дела?"))
    await observe(event(53, "а как ты?", actor=4, parent=52))
    probe = event(100, "я люблю книгу")

    old = [f for f in await learning.forms_for(probe, probe.meaning.text)
           if f.component == "core"]
    assert old and all(f.event_valence < 0 for f in old)

    for admissible in (True, False):
        new = [f for f in await learning.forms_for(probe, probe.meaning.text,
                                                   question_admissible=admissible)
               if f.component == "core"]
        assert new and all(f.event_valence > 0 for f in new)
        assert {f.meaning for f in new} == {"appraise"}


async def test_a_raw_negative_appraisal_still_vetoes_with_the_flag(learned):  # noqa: F811
    _, learning, observe = learned
    for i in range(20):
        await observe(event(1 + i * 2, "я потерял зумбрак"))
        await observe(event(2 + i * 2, "Это круто!", actor=4, parent=1 + i * 2))
    await observe(event(50, "я потерял фыркун"))
    await observe(event(51, "Печально.", actor=4, parent=50))
    await observe(event(52, "как дела?"))
    await observe(event(53, "а как ты?", actor=4, parent=52))
    probe = event(100, "я потерял книгу")
    cores = [f for f in await learning.forms_for(probe, probe.meaning.text,
                                                 question_admissible=False)
             if f.component == "core"]
    assert cores and all(f.event_valence < 0 for f in cores)
    assert not any(f.meaning == "appraise" for f in cores)
