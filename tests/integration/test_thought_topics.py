"""A take about each thing said (``DEBILGI_THOUGHT_TOPICS``): where a learned reaction names
a thing the prompt could fill with any of several («я люблю чай и кофе»), the agent has a take
about each («почему чай?», «почему кофе?») instead of none. A word that only agrees with the
thing («какую?») cannot say which, and gives none. Off: as before."""

from types import SimpleNamespace

from debilgi.language.communication import _with_topics

_NAMES = {"binding": "prompt", "source_role": "direct_object", "part": "noun", "features": {},
          "lemma": "осень", "agreement_role": None}
_AGREES = {"binding": "grammar", "agreement_role": "topic", "part": "adjective",
           "features": {}, "lemma": "какой"}


def _takes(slot, line):
    parts = (SimpleNamespace(slots=[slot]),)
    return [pick for _parts, pick in _with_topics([parts], line)]


def test_a_take_about_each_thing_named(monkeypatch):
    monkeypatch.setenv("DEBILGI_THOUGHT_TOPICS", "1")
    assert _takes(_NAMES, "я люблю чай и кофе") == [None, 0, 1]
    assert _takes(_NAMES, "я люблю чай") == [None]


def test_a_word_that_only_agrees_gives_no_take(monkeypatch):
    monkeypatch.setenv("DEBILGI_THOUGHT_TOPICS", "1")
    assert _takes(_AGREES, "я люблю чай и кофе") == [None]


def test_off_as_before(monkeypatch):
    monkeypatch.delenv("DEBILGI_THOUGHT_TOPICS", raising=False)
    assert _takes(_NAMES, "я люблю чай и кофе") == [None]
