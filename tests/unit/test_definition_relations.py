import pytest

from debilgi.knowledge.service import _title_matches_query
from debilgi.language.definition_relations import definition_relations


@pytest.mark.parametrize(
    "subject,definition,expected",
    [
        (
            "ручка",
            "Ру́чка — письменный инструмент для письма.",
            {("is_a", "письменный инструмент"), ("used_for", "письмо")},
        ),
        ("крыло", "Крыло — часть самолёта.", {("part_of", "самолёт")}),
        ("бронза", "Бронза состоит из металлов.", {("consists_of", "металл")}),
        (
            "ручка",
            "инструмент, предназначенный для письма",
            {("is_a", "инструмент"), ("used_for", "письмо")},
        ),
    ],
)
def test_explicit_relation_keeps_its_definition_evidence(subject, definition, expected):
    edges = definition_relations(subject, definition)
    assert {(edge.predicate, edge.target) for edge in edges} == expected
    assert all(edge.evidence == definition and edge.sense_key for edge in edges)


@pytest.mark.parametrize(
    "definition",
    [
        "Ручка — не инструмент.",
        "Ручка может быть инструментом.",
        "Ручка — инструмент или часть двери.",
        "Ручка — инструмент без чернил.",
        "Ручка, Надежда Александровна — певица.",
        "Стол — предмет мебели. Ручка — инструмент.",
    ],
)
def test_qualified_or_unrelated_prose_is_not_promoted_to_a_fact(definition):
    assert not definition_relations("ручка", definition, require_subject=True)


@pytest.mark.parametrize(
    "word,title",
    [
        ("ручка", "Ручка, Надежда Александровна"),
        ("считать", "Считать погибшей"),
        ("ножницы", "Ножницы (Windows)"),
    ],
)
def test_partial_titles_cannot_define_a_common_word(word, title):
    assert not _title_matches_query(word, title)
    assert _title_matches_query(word, word.capitalize())
    assert _title_matches_query("гта 5", "Grand Theft Auto V")
