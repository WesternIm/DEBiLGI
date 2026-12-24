"""Reading by form and place (``DEBILGI_THOUGHT_READING``) where the dictionary has no answer:
an unknown word takes the form its verb needs, a word that may say how a doing goes is read so
right before a verb, and an asked place is filled only by a thing in the case it is asked in.
No word is named; grammar alone. Off: as before."""

import pytest

from debilgi.language import dialogue_learning, structured_utterance
from debilgi.language import held_thoughts as ht
from debilgi.language.morphology import DEFAULT_MORPHOLOGY
from debilgi.language.semantic_graph import moves_on_records, parse_proposition, read_thoughts

_FLAGS = ("LANGUAGE", "INFERENCE", "WIDE", "ANSWER", "RULES", "ROLES", "KNOWLEDGE", "BELIEFS")


@pytest.fixture(autouse=True)
def fresh_reading():
    def clear():
        parse_proposition.cache_clear()
        dialogue_learning.turn_features.cache_clear()
        DEFAULT_MORPHOLOGY.analyze_sentence.cache_clear()
        for name in dir(structured_utterance):
            cached = getattr(getattr(structured_utterance, name), "cache_clear", None)
            if cached is not None:
                cached()
    clear()
    yield
    clear()


@pytest.fixture
def base(monkeypatch):
    for flag in _FLAGS:
        monkeypatch.setenv(f"DEBILGI_THOUGHT_{flag}", "1")
    for flag in ("READING", "WHOLE_LINE"):
        monkeypatch.delenv(f"DEBILGI_THOUGHT_{flag}", raising=False)
    return monkeypatch


@pytest.fixture
def flags(base):
    base.setenv("DEBILGI_THOUGHT_READING", "1")
    return base


def read(*lines):
    return tuple(t for line in lines for t in read_thoughts(line, perspective="other"))


def roles(thought):
    return {d.role: d.argument.head.lemma for d in thought.dependencies}


def answer(question, *lines):
    moves = moves_on_records(read(question)[0], read(*lines))
    return moves[0][0] if moves else None


def test_an_unknown_word_is_the_subject_its_verb_agrees_with(flags):
    (glow,) = read("Зурбы светятся")
    assert roles(glow) in ({"subject": "зурба"}, {"subject": "зурб"})  # («зурбы» is of either)
    (eat,) = read("Глимы едят камни")
    assert roles(eat) == {"subject": "глим", "direct_object": "камень"}
    assert answer("кто светится?", "Зурбы светятся") == "answer"


def test_off_the_unknown_word_is_not_read(base, monkeypatch):
    monkeypatch.setenv("DEBILGI_THOUGHT_LOOSE", "0")
    assert read("Зурбы светятся") == ()


def test_a_word_right_before_a_verb_says_how_it_goes(flags):
    holding, content = read("Вася больше не думает, что Тимур врёт")
    assert holding.predicate.lemma == "думать" and holding.negated
    assert content.clause_kind == "content"
    # a comparison with a noun after it stays a comparison
    (bigger,) = read("Дом больше сарая")
    assert roles(bigger).get("comparison") == "сарай"


def test_no_longer_thinking_ends_the_thought_with_revision(flags):
    flags.setenv("DEBILGI_THOUGHT_REVISION", "1")
    told = read("Вася думает, что Тимур врёт", "Вася больше не думает, что Тимур врёт")
    view = ht.own_view(read("Тимур врёт")[0], told)
    assert not view.held_for
    assert ht.what_holds(read("что думает Вася?")[0], told) == ()


def test_an_asked_place_is_filled_only_in_its_case(flags):
    assert answer("кем работает Тимур?", "Тимур работает пилотом") == "answer"
    assert answer("что работает Тимур?", "Тимур работает пилотом") == "unknown"
    assert answer("кого любит Маша?", "Маша любит Петю") == "answer"
    assert answer("что любит Маша?", "Маша любит чай") == "answer"


def test_off_any_case_fills_the_asked_place(base):
    assert answer("что работает Тимур?", "Тимур работает пилотом") == "answer"
