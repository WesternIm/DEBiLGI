import json

import pytest

from debilgi.language.dialogue_obligations import thought_from_data
from debilgi.language.productive_nlg import identity_graph, realize_thought
from debilgi.language.semantic_graph import proposition_key, read_thought, read_thoughts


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


def _said(thought):
    surfaces = realize_thought(thought, limit=1)
    return surfaces[0].text if surfaces else None


def test_flag_off_reads_no_thoughts(monkeypatch):
    monkeypatch.delenv("DEBILGI_THOUGHT_LANGUAGE", raising=False)
    assert read_thoughts("Привет! Как дела?") == ()


@pytest.mark.parametrize(("text", "said"), [
    ("Я студент", ["Ты студент."]),
    ("люблю рисовать", ["Ты любишь рисовать."]),
    ("работаю учителем", ["Ты работаешь учителем."]),
    ("Кем ты работаешь?", ["Кем я работаю?"]),
    ("На кого учишься?", ["На кого я учусь?"]),
    ("Любишь театр?", ["Я люблю театр?"]),
    ("Как дела?", ["Как дела?"]),
    ("Как твои дела?", ["Как мои дела?"]),
    ("Привет! Как дела?", ["Как дела?"]),
    ("А я социальный педагог, работаю в школе",
     ["Ты социальный педагог.", "Ты работаешь в школе."]),
    ("Я Катя, как тебя зовут?", ["Ты Катя."]),
])
def test_a_line_gives_each_thought_it_carries(language, text, said):
    assert [_said(t) for t in read_thoughts(text)] == said


@pytest.mark.parametrize("text", ["Привет", "А вы?", "Ага"])
def test_an_act_with_no_proposition_gives_no_thought(language, text):
    assert read_thoughts(text) == ()


@pytest.mark.parametrize(("heard", "said"), [
    ("Чем занимаетесь?", "Чем мы занимаемся?"),
    ("На кого учишься?", "На кого я учусь?"),
    ("Любишь театр?", "Я люблю театр?"),
])
def test_the_person_of_the_verb_is_the_same_subject_a_pronoun_gives(language, heard, said):
    first, = read_thoughts(heard)
    second, = read_thoughts(said, perspective="agent")
    assert (proposition_key(first), first.focus_role) == (
        proposition_key(second), second.focus_role)


def test_an_instrumental_object_is_no_anomaly_only_with_the_flag(monkeypatch):
    from debilgi.language.valency import assess_predicate_valency

    roles = frozenset({"subject", "direct_object"})
    monkeypatch.delenv("DEBILGI_THOUGHT_LANGUAGE", raising=False)
    off = assess_predicate_valency("работать", present_roles=roles, object_case="instrumental")
    monkeypatch.setenv("DEBILGI_THOUGHT_LANGUAGE", "1")
    on = assess_predicate_valency("работать", present_roles=roles, object_case="instrumental")
    accusative = assess_predicate_valency("работать", present_roles=roles,
                                          object_case="accusative")
    assert off.unexpected_roles == ("direct_object",)
    assert on.unexpected_roles == ()
    assert accusative.unexpected_roles == ("direct_object",)


# Я3: ellipsis on records, new thoughts made from parts, thinking moves on records


@pytest.mark.parametrize(("text", "heard", "said"), [
    ("Я студент, а ты?", "", ["Ты студент.", "Я студент?"]),
    ("Учителем, а ты?", "Кем ты работаешь?", ["Ты работаешь учителем.", "Кем я работаю?"]),
])
def test_an_elliptic_part_is_read_against_what_was_heard(language, text, heard, said):
    from debilgi.language.semantic_graph import read_thoughts as read

    known = read(heard, perspective="agent") if heard else ()
    assert [_said(t) for t in read(text, heard=known)] == said


def test_a_noun_subject_must_agree_with_the_verb(language):
    assert [_said(t) for t in read_thoughts("Меня зовут Влад")] != ["Влад зовёт тебя."]
    assert len(read_thoughts("у тебя есть друзья?")) == 1


def test_turning_swaps_who_is_who(language):
    from debilgi.language.semantic_graph import turned_thought

    thought, = read_thoughts("Я люблю твой город", perspective="agent")
    assert _said(turned_thought(thought)) == "Ты любишь мой город."


def test_new_thoughts_are_made_from_parts_and_ranked_by_experience(language):
    from debilgi.language.semantic_graph import (
        asked_roles,
        derive_thoughts,
        learn_operations,
        ranked_thoughts,
    )

    asked = asked_roles(read_thoughts("Где ты живёшь?"))
    question, = read_thoughts("Где ты живёшь?")
    made = dict(derive_thoughts(question, asked))
    assert {"return", "answer"} <= set(made)
    assert all("derived:" + op in t.evidence for op, t in made.items())
    assert all(t.confidence < question.confidence for t in made.values())
    statement, = read_thoughts("Я живу в Москве", perspective="agent")
    learned = learn_operations([((question,), (statement,))], asked)
    first_op, _, _ = ranked_thoughts(question, asked, learned)[0]
    assert first_op == "answer"


def test_thinking_restates_on_records_only_with_the_flag(monkeypatch):
    from debilgi.language.dialogue_learning import restate_on_records

    turns = ("agent: Кем ты работаешь?",)
    monkeypatch.setenv("DEBILGI_THOUGHT_LANGUAGE", "1")
    assert restate_on_records("Учителем, а ты?", turns) == "Кем ты работаешь?"
    assert restate_on_records("Я студент, а ты?", ()) == "Ты студент?"
    assert restate_on_records("Привет", ()) is None


@pytest.mark.parametrize(("draft", "turn", "issues"), [
    ("Ты студент.", "я студент", ("echo",)),
    ("Я тоже студент.", "я студент", ()),
    ("А ты?", "ты кто?", ("question_for_question",)),
])
def test_the_self_check_compares_thoughts_not_words(language, draft, turn, issues):
    from debilgi.language.dialogue_learning import thought_issues

    assert thought_issues(draft, turn) == issues
