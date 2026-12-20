"""(``DEBILGI_THOUGHT_ROLES``) the agent asks itself who, did what, to whom, where, when."""

from debilgi.language.dialogue_acts import analyze_turn_form
from debilgi.language.dialogue_learning import (
    AskedWords,
    exchange_analysis,
    reactive_act,
    role_answers,
    same_line_forms,
)


def _roles(text, asked=None):
    return dict(role_answers(exchange_analysis(text)[0], asked))


def test_roles_are_the_agent_s_own_labels():
    roles = _roles("мама подарила Оле кота в Москве")
    assert roles["agent"] == ("мама",) and roles["recipient"] == ("оле",)
    assert roles["patient"] == ("кота",) and roles["place"] == ("москве",)
    assert _roles("я поеду в Москву")["goal"] == ("москву",)
    assert _roles("я из Казани")["origin"] == ("казани",)


def test_a_clause_told_as_the_time_of_another_answers_when():
    assert _roles("пока ты спал, я поел")["time"] == ("пока ты спал",)


def test_people_s_answers_teach_which_question_a_word_answers():
    exchanges = [(f"Когда ты {verb}?", "недавно", who)
                 for who, verb in enumerate(["приехал", "уехал", "проснулся"])]
    asked = AskedWords.heard(exchanges, ())
    assert _roles("недавно переехал", asked)["time"] == ("недавно",)
    assert "time" not in _roles("недавно переехал", AskedWords.heard(exchanges[:2], ()))


def test_the_addressee_doing_something_is_not_an_opinion_of_them(monkeypatch):
    monkeypatch.setenv("DEBILGI_THOUGHT_ROLES", "1")
    reactive_act.cache_clear()
    assert reactive_act("пока ты спал") == "fragment"
    assert reactive_act("ты меня бесишь") != "fragment"
    assert analyze_turn_form("ты зумбрастый").kind == "evaluation"
    monkeypatch.delenv("DEBILGI_THOUGHT_ROLES")
    reactive_act.cache_clear()
    assert reactive_act("пока ты спал") != "fragment"


def test_an_echo_comes_only_from_lines_in_the_same_place():
    rows = [{"prompt": "Пока", "answer": "Пока", "answer_actor_id": who,
             "prompt_event_id": f"p{who}", "answer_event_id": f"a{who}"} for who in (1, 2)]
    rows += [{"prompt": "Ну я пошёл", "answer": "Пока", "answer_actor_id": 9,
              "prompt_event_id": "q", "answer_event_id": "p1"}]
    assert same_line_forms("пока", rows, "fragment", after_question=False)
    assert same_line_forms("пока", rows, "fragment", after_question=True) == ()
