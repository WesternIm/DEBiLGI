import json

import pytest

from debilgi.language.dialogue_obligations import thought_from_data
from debilgi.language.productive_nlg import identity_graph, realize_thought
from debilgi.language.semantic_graph import proposition_key, read_thought


@pytest.fixture
def language(monkeypatch):
    monkeypatch.setenv("DEBILGI_THOUGHT_LANGUAGE", "1")


def _shape(thought):
    return thought.clause_kind, thought.focus_role, sorted(
        (d.role, d.argument.head.lemma, d.argument.preposition) for d in thought.dependencies)


def test_flag_off_reads_nothing(monkeypatch):
    monkeypatch.delenv("DEBILGI_THOUGHT_LANGUAGE", raising=False)
    assert read_thought("Где ты живёшь?") is None


@pytest.mark.parametrize(("text", "shape"), [
    ("Ты работаешь?", ("question", None, [("subject", "я", None)])),
    ("Где ты живёшь?", ("question", "location", [("location", "где", None),
                                                 ("subject", "я", None)])),
    ("Что ты читаешь?", ("question", "direct_object", [("direct_object", "что", None),
                                                       ("subject", "я", None)])),
    ("О чём ты думаешь?", ("question", "topic", [("subject", "я", None),
                                                 ("topic", "что", "о")])),
    ("Почему ты грустишь?", ("question", "cause", [("cause", "почему", None),
                                                   ("subject", "я", None)])),
    ("Какая у тебя машина?", ("question", "predicate_complement", [
        ("predicate_complement", "какой", None), ("subject", "машина", None),
        ("topic", "я", "у")])),
    ("Я учусь", ("statement", None, [("subject", "ты", None)])),
])
def test_a_question_stays_a_question_with_what_it_asks(language, text, shape):
    assert _shape(read_thought(text)) == shape


@pytest.mark.parametrize("text", ["Как раз ищу свою любовь", "Рыженькая, как солнышко"])
def test_a_likeness_is_no_question(language, text):
    thought = read_thought(text)
    assert thought is None or thought.clause_kind == "statement"


@pytest.mark.parametrize("text", ["Где ты живёшь?", "Ты работаешь?", "Я люблю кошек"])
def test_the_record_carries_the_thought_without_words(language, text):
    thought = read_thought(text)
    record = json.dumps(identity_graph(thought), ensure_ascii=False)
    received = thought_from_data(json.loads(record))
    assert (proposition_key(received), received.clause_kind, received.focus_role) == (
        proposition_key(thought), thought.clause_kind, thought.focus_role)


@pytest.mark.parametrize(("text", "said"), [
    ("Где ты живёшь?", "Где я живу?"),
    ("Я люблю кошек", "Ты любишь кошек."),
    ("О чём ты думаешь?", "О чём я думаю?"),
])
def test_said_in_words_and_read_back_it_is_the_same_thought(language, text, said):
    thought = read_thought(text)
    (surface, *_) = realize_thought(thought, limit=1)
    assert surface.text == said
    heard = read_thought(surface.text, perspective="agent")
    assert (proposition_key(heard), heard.clause_kind, heard.focus_role) == (
        proposition_key(thought), thought.clause_kind, thought.focus_role)
