"""(``DEBILGI_THOUGHT_SAME_LINE``) a short line is answered as people answered that very line."""

from debilgi.language.dialogue_learning import same_line_forms


def _rows(pairs):
    return [{"prompt": prompt, "answer": answer, "answer_actor_id": actor,
             "prompt_event_id": f"p{i}", "answer_event_id": f"a{i}"}
            for i, (prompt, answer, actor) in enumerate(pairs)]


def test_two_people_echoing_a_line_make_an_echo():
    forms = same_line_forms("пока", _rows([("Пока", "Пока", 1), ("пока)", "Пока)", 2)]),
                            "fragment")
    assert [(f.meaning, [s["lemma"] for s in f.slots]) for f in forms] == [
        ("mirror_line", ["пока"])]


def test_one_person_is_one_voice():
    rows = _rows([("Пока", "Пока", 1), ("пока)", "Пока)", 1)])
    assert same_line_forms("пока", rows, "fragment") == ()


def test_the_last_sentence_stands_in_only_when_nobody_answered_the_whole_line():
    rows = _rows([("Пока", "Пока", 1), ("Пока", "Пока", 2)])
    assert same_line_forms("Ясно. Пока!", rows, "fragment")
    assert same_line_forms("я тоже пока не знаю", rows, "fragment") == ()
