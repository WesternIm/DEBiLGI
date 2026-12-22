import pytest

from debilgi.language.reference_answers import (
    definition_requested,
    unrequested_definition,
)


@pytest.mark.parametrize(("prompt", "title", "expected"), [
    ("Как это понимать?", "понимать", False),
    ("Я это не спрашивал", "понимать", False),
    ("Почему вода кипит?", "вода", False),
    ("Найди, почему вода кипит", "вода", False),
    ("Что значит понимать?", "понимать", True),
    ("Объясни значение слова понимать", "понимать", True),
    ("Расскажи о драконе", "дракон", True),
    ("Изучи дракона", "дракон", True),
    ("Найди значение слова понимать", "понимать", True),
    ("Изучи что такое небо и скажи своё мнение", "небо", True),
    ("Что такое небо?", "мнение", False),
    ("Что это значит?", "понимать", False),
])
def test_definition_requires_requested_topic(prompt, title, expected):
    assert definition_requested(prompt, title) is expected


def test_reference_provenance_does_not_depend_on_dictionary_labels():
    definitions = (("понимать", "Постигать смысл высказывания."),)
    assert unrequested_definition("постигать смысл высказывания", "Как это понимать?", definitions)
    assert not unrequested_definition(
        "Постигать смысл высказывания.", "Что значит понимать?", definitions
    )
