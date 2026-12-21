import json

import pytest

from debilgi.language.dialogue_obligations import thought_from_data
from debilgi.language.productive_nlg import identity_graph, realize_thought
from debilgi.language.semantic_graph import proposition_key, read_thought, read_thoughts


@pytest.fixture
def language(monkeypatch):
    monkeypatch.setenv("DEBILGI_THOUGHT_LANGUAGE", "1")
    # the base reader; what ``DEBILGI_THOUGHT_WIDE`` adds is in test_thought_wide
    monkeypatch.delenv("DEBILGI_THOUGHT_WIDE", raising=False)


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


# Я4: a reply made on records, with no text on the way


def _agent(text):
    return read_thoughts(text, perspective="agent")


def test_a_question_about_the_replier_is_answered_from_its_own_thoughts(language):
    from debilgi.language.semantic_graph import respond_on_records

    own = _agent("Я работаю учителем") + _agent("Я люблю кошек")
    heard = read_thoughts("Кем ты работаешь?")
    (kind, thought), *_ = respond_on_records(heard, own)
    assert (kind, _said(thought)) == ("answer", "Я работаю учителем.")


def test_what_the_replier_does_not_hold_stays_open(language):
    from debilgi.language.semantic_graph import respond_on_records

    heard = read_thoughts("Где ты живёшь?")
    (kind, thought), *_ = respond_on_records(heard, _agent("Я люблю кошек"))
    assert kind == "unknown" and "unknown:own" in thought.evidence
    assert thought.clause_kind == "question"


def test_an_answer_shape_comes_from_experience(language):
    from debilgi.language.semantic_graph import answer_frames, own_answer

    question, = read_thoughts("Кем ты работаешь?")
    own = _agent("Я менеджер в крупной компании")
    assert own_answer(question, own) is None
    pairs = [(read_thoughts("Кем ты работаешь?"), _agent(said))
             for said in ("Я учитель", "Я врач", "Я работаю учителем")]
    assert _said(own_answer(question, own, answer_frames(pairs))) == (
        "Я менеджер в крупной компании.")


def test_a_reply_shares_its_own_on_the_same_verb_and_asks_back(language):
    from debilgi.language.semantic_graph import opening_questions, respond_on_records

    openings = opening_questions(read_thoughts("Чем ты любишь заниматься?"))
    assert [_said(t) for t, _ in openings] == ["Чем ты любишь заниматься?"]
    moves = respond_on_records(read_thoughts("Я люблю театр"), _agent("Я люблю кошек"),
                               openings=openings)
    assert [(kind, _said(t)) for kind, t in moves] == [
        ("share", "Я люблю кошек."), ("opening", "Чем ты любишь заниматься?")]
    again = respond_on_records(read_thoughts("Я люблю театр"), _agent("Я люблю кошек"),
                               openings=openings, said=tuple(t for _, t in moves))
    assert again == ()


def test_a_question_about_my_own_things_is_not_put_back(language):
    from debilgi.language.semantic_graph import respond_on_records

    moves = respond_on_records(read_thoughts("Почему ты любишь кошек?"), ())
    assert [kind for kind, _ in moves] == ["unknown"]


def test_no_reply_on_records_without_the_flag(monkeypatch):
    from debilgi.language.semantic_graph import respond_on_records

    monkeypatch.delenv("DEBILGI_THOUGHT_LANGUAGE", raising=False)
    assert respond_on_records((), ()) == ()


# Я5: graphs lined up with no shared register of ids


def test_a_graph_is_the_agents_own_edges(language):
    from debilgi.language.semantic_graph import thought_graph

    graph = thought_graph(read_thoughts("Я люблю чёрных кошек"))
    assert graph[("любить", "direct_object", "кошка")] == 1
    assert graph[("кошка", "modifier", "чёрный")] == 1


def test_nodes_are_lined_up_by_what_stands_around_them(language):
    from collections import Counter

    from debilgi.language.semantic_graph import align_graphs

    def graph(name):
        edges = Counter()
        for verb in ("любить", "кормить", "гладить"):
            edges[verb, "direct_object", name] += 2
            edges[verb, "subject", "я"] += 1
        edges["любить", "direct_object", "чай"] += 1
        return edges

    theirs = Counter({(f"a.{h}", r, f"a.{d}"): c for (h, r, d), c in graph("кошка").items()})
    mine = Counter({(f"b.{h}", r, f"b.{d}"): c for (h, r, d), c in graph("кошка").items()})
    anchors = {f"a.{w}": f"b.{w}" for w in ("любить", "кормить", "гладить", "я")}
    matched = align_graphs(theirs, mine, anchors)
    assert matched["a.кошка"][0] == "b.кошка"
    # «чай» stands in one place only: it could be anything that is loved, so it stays a hole
    assert "a.чай" not in matched


def test_no_alignment_without_the_flag(monkeypatch):
    from collections import Counter

    from debilgi.language.semantic_graph import align_graphs

    monkeypatch.delenv("DEBILGI_THOUGHT_LANGUAGE", raising=False)
    assert align_graphs(Counter(), Counter(), {"a": "b"}) == {}


# Я6: the circle with people


@pytest.mark.parametrize(("text", "said"), [
    ("Что такое квас?", "Что такое квас?"),
    ("Кто такая Маша?", "Кто такая Маша?"),
    ("Что такое сосиски?", "Что такое сосиски?"),
    ("А ты кто?", "Кто ты?"),
])
def test_a_question_what_something_is_is_read(language, text, said):
    from debilgi.language.semantic_graph import turned_thought

    (thought,) = read_thoughts(text)
    assert thought.clause_kind == "question"
    assert thought.focus_role == "predicate_complement"
    assert realize_thought(turned_thought(thought))[0].text == said


@pytest.mark.parametrize("text", [
    "Вот в чём дело", "У кого утро, а у кого уж обед.", "Кто ты по профессии?",
    "Чем увлекаешься?", "Отдыхаю, а ты что?",
])
def test_only_a_bare_what_is_question_takes_that_reading(language, text):
    assert not any("nominal_inquiry" in t.evidence for t in read_thoughts(text))


def test_the_definition_marker_is_not_an_attribute(language):
    (thought,) = read_thoughts("Квас — это напиток.")
    complement = next(d.argument for d in thought.dependencies
                      if d.role == "predicate_complement")
    assert complement.head.lemma == "напиток" and complement.modifiers == ()


def _known():
    from debilgi.language.semantic_graph import graph_nodes, thought_graph

    return graph_nodes(thought_graph(
        (*read_thoughts("Я пью чай."), *read_thoughts("Я люблю напиток."))))


def test_one_unknown_word_is_asked_about_rarely(language):
    from debilgi.language.semantic_graph import clarifying_question

    nodes = _known()
    heard = read_thoughts("Я пью квас.")
    question = clarifying_question(heard, nodes)
    assert realize_thought(question)[0].text == "Что такое квас?"
    assert clarifying_question(heard, nodes, last_was_ask=True) is None
    assert clarifying_question(heard, nodes, asked=frozenset({"квас"})) is None
    assert clarifying_question(heard, nodes, asks=1, turns=4, people_share=0.2) is None
    assert clarifying_question(read_thoughts("Я пью чай."), nodes) is None
    assert clarifying_question(read_thoughts("Я пью квас и морс."), nodes) is None


def test_a_name_is_not_a_gap(language):
    from debilgi.language.semantic_graph import clarifying_question

    assert clarifying_question(read_thoughts("Иванова её фамилия"), _known()) is None


def test_the_answer_places_the_word_as_one_voice(language):
    from debilgi.language.semantic_graph import Hearsay, answer_edges

    nodes = _known()
    edges = answer_edges("квас", (*read_thoughts("Квас — это напиток."),
                                  *read_thoughts("Квас этот холодный.")))
    assert ("квас", "is", "напиток") in edges
    assert ("квас", "modifier", "этот") not in edges
    hearsay = Hearsay()
    hearsay.hear("one", edges)
    assert hearsay.placed("квас", nodes)
    assert hearsay.confirmed() == frozenset()
    hearsay.hear("one", edges)
    assert hearsay.confirmed() == frozenset()
    hearsay.hear("two", edges)
    assert ("квас", "is", "напиток") in hearsay.confirmed()


def test_no_question_back_without_the_flag(monkeypatch):
    from debilgi.language.semantic_graph import ConceptLexeme, clarifying_question

    monkeypatch.delenv("DEBILGI_THOUGHT_LANGUAGE", raising=False)
    assert clarifying_question((), frozenset()) is None
    assert ConceptLexeme
