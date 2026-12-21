"""Ears by experience (``DEBILGI_THOUGHT_EARS``): «Что V N?» read the way the server uses V."""

import pytest

from debilgi.language.dialogue_learning import WordIslands
from debilgi.language.semantic_graph import HEARD_ISLANDS, read_thoughts

# how people of a server were heard to fill two verbs: «темнота пугает меня, кошку…»,
# «дочь любит маму, сын любит футбол…» (counts of different words per place)
HEARD = WordIslands({
    ("пугать", None, "nominative singular", False): 4,
    ("пугать", None, "accusative", True): 5,
    ("любить", None, "nominative singular", True): 6,
    ("любить", None, "accusative", False): 4,
    ("любить", None, "accusative", True): 2,
}, {})


@pytest.fixture(params=["0", "1"], ids=["reading_off", "reading_on"])
def ears(request, monkeypatch):
    for name in ("DEBILGI_THOUGHT_LANGUAGE", "DEBILGI_THOUGHT_INFERENCE",
                 "DEBILGI_THOUGHT_ROLES", "DEBILGI_THOUGHT_EARS"):
        monkeypatch.setenv(name, "1")
    monkeypatch.setenv("DEBILGI_THOUGHT_READING", request.param)
    token = HEARD_ISLANDS.set(HEARD)
    yield
    HEARD_ISLANDS.reset(token)


def roles(line):
    (thought,) = read_thoughts(line)
    return {d.role: d.argument.head.lemma for d in thought.dependencies}


def test_what_frightens_the_daughter(ears):
    assert roles("Что пугает дочь?") == {"subject": "что", "direct_object": "дочь"}


def test_what_the_daughter_loves(ears):
    assert roles("Что любит дочь?") == {"subject": "дочь", "direct_object": "что"}


def test_a_verb_no_one_was_heard_with_is_read_as_before(ears, monkeypatch):
    before = roles("Что видит мать?")
    monkeypatch.delenv("DEBILGI_THOUGHT_EARS")
    assert roles("Что видит мать?") == before


def test_a_form_that_settles_it_is_not_overruled(ears):
    assert roles("Что пугает маму?") == {"subject": "что", "direct_object": "мама"}


def test_people_pronouns_count_as_living_objects(ears):
    from debilgi.language.dialogue_learning import heard_slots

    assert ("пугать", None, "accusative", True, "я") in heard_slots("Меня пугает темнота.", True)
