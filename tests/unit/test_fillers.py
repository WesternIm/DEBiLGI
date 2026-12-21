"""Talk words the agent takes up from people (``DEBILGI_THOUGHT_FILLERS``)."""

from debilgi.language.fillers import learn_openers, opener, with_opener


def test_a_talk_word_opens_a_line_but_claim_words_greetings_and_feelings_do_not():
    assert opener("Ну, короче я пошёл") == ("ну", True, True)
    assert opener("кстати Петя приходил") == ("кстати", False, False)
    assert opener("типо да он") == ("типо", False, False)
    # these change what is said, open a talk, or tell a feeling
    for line in ("не знаю я", "только он пришёл", "наверное он пришёл", "привет как ты",
                 "ого какая собака", "блин опять он"):
        assert opener(line) is None
    assert opener("Короче") is None  # nothing follows it
    assert opener("Петя пришёл") is None


def test_learned_per_kind_of_line():
    learned = learn_openers([("ну он пришёл", "answer"), ("да", "answer"),
                             ("кстати а ты?", "question"), ("просто так", "statement")])
    assert learned["answer"].lines == 2 and learned["answer"].words == {"ну": 1}
    assert learned["question"].words == {"кстати": 1}
    assert not learned["statement"].words


def _people(rate: int, kind="answer"):
    lines = [("ну он пришёл", kind)] * rate + [("он пришёл", kind)] * (10 - rate)
    return learn_openers(lines)


def test_as_often_as_people_and_the_same_turn_said_the_same_way():
    keys = [f"event-{i}" for i in range(400)]
    opened = [with_opener("Маша живёт в Лондоне.", "answer", _people(3), k) for k in keys]
    share = sum(t.startswith("ну ") for t in opened) / len(keys)
    assert 0.22 < share < 0.38
    assert all(t in {"Маша живёт в Лондоне.", "ну Маша живёт в Лондоне."} for t in opened)
    assert opened == [with_opener("Маша живёт в Лондоне.", "answer", _people(3), k) for k in keys]


def test_never_where_people_never_do_and_never_twice():
    keys = [f"event-{i}" for i in range(100)]
    assert all(with_opener("Ты живёшь в Омске.", "answer", _people(0), k)
               == "Ты живёшь в Омске." for k in keys)
    # people open answers, not questions: a question stays as it is
    assert all(with_opener("Где ты живёшь?", "question", _people(10), k)
               == "Где ты живёшь?" for k in keys)
    assert with_opener("Ну, Маша тут.", "answer", _people(10), "e") == "Ну, Маша тут."


def test_comma_capital_and_the_next_word_as_people_write_them():
    learned = learn_openers([("Ну, он пришёл", "answer")] * 3 + [("ну он пришёл", "answer")])
    assert with_opener("Ты живёшь в Омске.", "answer", learned, "e") == "Ну, ты живёшь в Омске."
    plain = _people(10)
    assert with_opener("Ты живёшь в Омске.", "answer", plain, "e") == "ну ты живёшь в Омске."
    assert with_opener("Маша живёт в Лондоне.", "answer", plain, "e") == (
        "ну Маша живёт в Лондоне.")


def test_one_persons_habit_is_not_taken_up():
    lines = [("кстати он тут", "answer", "a")] * 5
    keys = [f"e{i}" for i in range(50)]
    learned = learn_openers(lines)
    assert all(with_opener("Ты тут.", "answer", learned, k) == "Ты тут." for k in keys)
    learned = learn_openers(lines + [("кстати она тут", "answer", "b")])
    assert any(with_opener("Ты тут.", "answer", learned, k) != "Ты тут." for k in keys)


def test_a_feeling_word_only_with_the_agents_own_feeling_and_as_likely_as_unexpected():
    from collections import Counter

    from debilgi.language.fillers import feeling_opener, with_feeling

    assert feeling_opener("Ого, какая собака")[:2] == ("ого", "surprise_or_admiration")
    assert opener("ого какая собака") is None  # a feeling word is no talk word
    lines = [("ого ты тут", "statement", "a"), ("Ого, она тут", "answer", "b"),
             ("блин опять он", "statement", "a"), ("блин снова", "statement", "c"),
             ("ооо пришёл", "statement", "a")]
    learned = learn_openers(lines)
    keys = [f"e{i}" for i in range(400)]

    def said(bits):
        return Counter(with_feeling("Ты не играешь в доту?", "surprise", bits, learned, k)
                       for k in keys)

    assert said(0.0) == {"Ты не играешь в доту?": 400}  # nothing felt, nothing said
    sure, weak = said(2.32), said(0.32)
    # only a surprise word two people use («ооо» is one person's, «блин» is annoyance)
    assert set(sure) == {"Ты не играешь в доту?", "ого ты не играешь в доту?"}
    assert sure["ого ты не играешь в доту?"] > 3 * weak["ого ты не играешь в доту?"]
    assert 0.7 < sure["ого ты не играешь в доту?"] / 400 < 0.85  # 1 - 2^-2.32 = 0.8
