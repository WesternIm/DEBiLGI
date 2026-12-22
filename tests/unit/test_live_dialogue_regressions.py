import pytest

from debilgi.language.content import content_lemmas
from debilgi.language.dialogue_obligations import resolve_dialogue_exchange
from debilgi.language.morphology import RussianMorphology
from debilgi.language.productive_nlg import realize_thought
from debilgi.language.recovery import is_clarification_request
from debilgi.language.tokenizer import tokenize


@pytest.mark.parametrize("prompt", ["Всмысле?", "В смысле?", "а всмысле??"])
def test_clarification_is_not_spelling_corrected_to_fiction(prompt):
    assert is_clarification_request(prompt)
    assert "вымысел" not in content_lemmas(prompt)
    assert "всмысле" not in tokenize(prompt)


def test_definition_reply_binds_previous_word_and_preserves_purpose():
    bound = resolve_dialogue_exchange(
        "Это бумага такая для гигиены", ("Что ты подразумеваешь под «салфетка»?",))
    text = realize_thought(bound.bound_proposition, limit=1)[0].text
    assert "Салфетка" in text and "бумагой" in text and "для гигиены" in text
    assert text.endswith("?")


@pytest.mark.parametrize("prompt,context", [
    ("Это не бумага", ("Что ты подразумеваешь под «салфетка»?",)),
    ("Это бумага или ткань", ("Что ты подразумеваешь под «салфетка»?",)),
    ("Это бумага", ("Что ты подразумеваешь под «салфетка»?", "Поговорим о другом")),
    ("Это бумага", ()),
])
def test_definition_binding_does_not_invent_missing_or_qualified_reference(prompt, context):
    exchange = resolve_dialogue_exchange(prompt, context)
    assert exchange is None or exchange.bound_proposition is None


def test_pronoun_is_not_a_word_meaning_gap():
    assert "этот" not in content_lemmas("Это бумага такая для гигиены")


def test_repeated_sentence_does_not_rescore_all_tokens(monkeypatch):
    morphology = RussianMorphology()
    first = morphology.analyze_sentence("Это бумага такая для гигиены")

    def fail(*args, **kwargs):
        raise AssertionError("identical sentence was recomputed")

    monkeypatch.setattr(morphology, "_contextual_readings", fail)
    assert morphology.analyze_sentence(first.text) is first
