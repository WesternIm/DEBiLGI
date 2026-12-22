from debilgi.language.lexicon import ConfidenceProfile, UnknownKind, WordAnalysis
from debilgi.language.recovery import (
    is_identity_question,
    is_social_routine,
    lexical_lookup_target,
)


def analysis(
    surface: str,
    *,
    part: str | None = None,
    unknown: UnknownKind | None = None,
    lemma: str | None = None,
    meaning: str | None = None,
    meanings: tuple[str, ...] = (),
) -> WordAnalysis:
    dictionary_meanings = meanings or ((meaning,) if meaning else ())
    return WordAnalysis(
        surface_form=surface,
        normalized_form=surface,
        lemma=None if unknown else (lemma or surface),
        part_of_speech=part,
        grammatical_features={},
        dictionary_meanings=dictionary_meanings,
        style_labels=(),
        source="unknown" if unknown else "opencorpora",
        confidence=ConfidenceProfile(0.1, 0.0, 0.0, 0.0, 0.0),
        unknown_kind=unknown,
        selected_meaning=meaning,
    )


def test_emotional_clarification_with_emoticon_is_a_social_routine() -> None:
    assert is_social_routine("чего??))")


def test_extracts_single_word_from_explicit_lexical_lookup() -> None:
    assert lexical_lookup_target("Узнай что такое отдыхать, дурень") == "отдыхать"
    assert lexical_lookup_target("Что значит слово «кринж»?") == "кринж"
    assert lexical_lookup_target("Что такое слово фырбуль?") == "фырбуль"
    assert lexical_lookup_target("Что значит API?") == "api"
    assert lexical_lookup_target("Что значит т.е.?") == "те"
    assert lexical_lookup_target("поговорим об отдыхе") is None


def test_identity_detection_remains_routing_only() -> None:
    assert is_identity_question("Как тебя зовут?")
    assert is_identity_question("кто ты")
    assert not is_identity_question("кто твоя мама")
