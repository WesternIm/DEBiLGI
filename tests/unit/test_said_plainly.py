"""What two reports from real books, stelae and talks found misread: a name no dictionary has,
whose brother it is, since when, what a thing is, and answers that are not to the point."""

import pytest

from debilgi.config import THOUGHT_FLAGS
from debilgi.language.productive_nlg import realize_thought


@pytest.fixture(autouse=True)
def flags(monkeypatch):
    for flag in THOUGHT_FLAGS:
        monkeypatch.setenv(f"DEBILGI_THOUGHT_{flag}", "1")


def shape(thoughts):
    return [(t.predicate.lemma, {
        d.role: " ".join([d.argument.head.lemma, *(
            m.surface.casefold() for m in d.argument.postmodifiers)])
        for d in t.dependencies}) for t in thoughts]


def read(line):
    from debilgi.language.semantic_graph import read_thoughts

    return read_thoughts(line, perspective="other")


def answers(told, asked):
    from debilgi.language.semantic_graph import hedged, moves_on_records

    facts = tuple(t for line in told for t in read(line))
    said = []
    for question in read(asked):
        for kind, thought in moves_on_records(question, facts, single=frozenset()):
            if kind == "guess":
                thought = hedged(thought, (("наверное", 3),))
            if kind in {"answer", "guess"} and (surfaces := realize_thought(thought)):
                said.append(surfaces[0].text)
    return said


@pytest.mark.parametrize("line, expected", [
    ("А с начала прошлого века появилась и минутная стрелка.",
     [("появиться", {"subject": "стрелка", "time": "с начала прошлого века"})]),
    ("Гость уехал в середине июня.",
     [("уехать", {"subject": "гость", "time": "в середине июня"})]),
    # a street has an end too, and it is a place
    ("Кот сидит в конце коридора.",
     [("сидеть", {"subject": "кот", "location": "конец коридора"})]),
    ("Лена читает написанную им книгу.",
     [("читать", {"subject": "лена", "direct_object": "книга"})]),
    # two may have done it, so it is no «and so did»
    ("Меня смутила похожесть профиля и изменяемая стреловидность.",
     [("смутить", {"subject": "похожесть профиля", "direct_object": "я"})]),
    # one man with two names no dictionary has did it, not one to the other: what found no place
    # is kept beside what did
    ("Вуди Гатри очень сильно повлиял на Боба Дилана.", [("повлиять", {
        "location": "боб дилана", "subject": "гатри", "unread": "вуди очень сильно"})]),
    ("Больной неделю не спал.", []),
])
def test_read_whole(line, expected):
    assert shape(read(line)) == expected


def test_what_is_made_of_them_is_one_of_the_list():
    said = shape(read("Химия изучает атомы и образованные из них молекулы."))
    assert {roles["direct_object"].split()[0] for _, roles in said} == {"атом", "молекула"}


@pytest.mark.parametrize("told, asked, answer", [
    (["Биология — это наука о жизни.", "Биология тесно связана с химией."],
     "Что такое биология?", ["Биология это наука о жизни."]),
    (["Рексовски — это попугай.", "Попугаи летают."], "Рексовски летает?",
     ["Наверное, Рексовски летает."]),
    (["Чем больше давление, тем больше температура.", "Давление стало больше."],
     "Стала ли температура больше?", ["Наверное, температура стала больше."]),
    (["Инна живёт в Самаре, а её сестра живёт в Перми."], "Где живёт сестра Инны?",
     ["Сестра Инны живёт в Перми."]),
    (["Вася живёт в Омске. Петя живёт в Туле."], "Где живёт Петя?", ["Петя живёт в Туле."]),
    (["Музей работает с начала марта."], "С какого времени работает музей?",
     ["Музей работает с начала марта."]),
    (["Лёва родился в 1987 году."], "В каком году родился Лёва?", ["Лёва родился в 1987 году."]),
    # another kind of time, or a time the other way, is no answer
    (["Оля приехала во вторник."], "В каком месяце приехала Оля?", []),
    (["Дима курит с мая."], "До какого времени курит Дима?", []),
])
def test_answers(told, asked, answer):
    assert answers(told, asked) == answer


def test_higher_is_more_once_it_was_told():
    rule, fact = "Если температура выше 100 градусов, вода кипит.", "Температура 120 градусов."
    assert answers([rule, fact], "Вода кипит?") != ["Вода кипит."]
    assert answers(["Выше — это больше.", rule, fact], "Вода кипит?") == ["Вода кипит."]


def test_two_owners_leave_it_open():
    """Either of two women may be meant: nobody is picked."""
    told = ["Инна спорит с Верой, а её сестра спит."]
    assert answers(told, "Спит сестра Инны?") == [] == answers(told, "Спит сестра Веры?")


def test_only_claims_to_the_point():
    from types import SimpleNamespace

    from debilgi.language.canonical_claims import to_the_point

    claims = tuple(SimpleNamespace(thought=t) for t in read("Лиза живёт в Туле."))
    query = SimpleNamespace(arguments=())
    assert to_the_point("Кто живёт в Омске?", query, claims) == ()
    assert to_the_point("Кто живёт в Туле?", query, claims) == claims
    # asked yes or no, the other place is the answer
    query = SimpleNamespace(arguments=(("subject", "concept:лиза"),))
    assert to_the_point("Лиза живёт в Омске?", query, claims) in (None, claims)


def test_a_name_no_dictionary_has_is_not_judged_by_a_guess():
    from debilgi.language.surface_coherence import evaluate_surface

    assert not [i for i in evaluate_surface("Наверное, Рексовски летает.").hard_issues
                if i.startswith("subject_verb")]


def test_what_is_told_of_someones_kin_is_kept():
    from debilgi.language.semantic_graph import extract_meanings

    told = [t for r in extract_meanings("Глеб продал гараж. Его сестра купила лодку.", "m")
            for t in r.conclusions]
    assert ("купить", {"subject": "сестра глеба", "direct_object": "лодка"}) in shape(told)
