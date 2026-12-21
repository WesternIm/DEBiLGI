"""Talk words the agent takes up from people (``DEBILGI_THOUGHT_FILLERS``)."""

import pytest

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


def _said(kind="statement", confidence=0.9, evidence=()):
    from types import SimpleNamespace

    return SimpleNamespace(clause_kind=kind, confidence=confidence, evidence=evidence,
                           predicate=SimpleNamespace(lemma="жить"))


def test_own_feeling_at_the_answer_to_its_own_last_turn():
    import math

    from debilgi.language.fillers import own_feeling

    # its plain word put right: annoyance, as strong as it was sure
    feeling, bits = own_feeling(_said(confidence=0.9), "нет, я живу в Томске", corrected=True)
    assert feeling == "annoyance" and bits == pytest.approx(-math.log2(0.1))
    assert own_feeling(_said(confidence=0.9), "нет")[0] == "annoyance"
    # its guess held: joy, as strong as it was unsure
    guess = _said(confidence=0.6, evidence=("guess", "hedge:наверное"))
    assert own_feeling(guess, "да") == ("joy", pytest.approx(-math.log2(0.6)))
    assert own_feeling(_said("question", 0.7), "ага") == ("joy", pytest.approx(-math.log2(0.7)))
    # its guess did not hold: regret
    assert own_feeling(guess, "нет")[0] == "regret"
    # a plain word agreed with, a long answer, no turn of its own: nothing
    assert own_feeling(_said(), "да") is None
    assert own_feeling(guess, "да я вообще-то не знаю что тебе сказать") is None
    assert own_feeling(None, "да") is None


def test_verdict_and_the_record_make_it_careful_or_bold():
    from debilgi.language.fillers import verdict, with_record
    from debilgi.language.productive_nlg import (
        ClauseThought,
        ConceptArgument,
        ConceptLexeme,
        SemanticDependency,
    )

    plain = ClauseThought(  # «Ты живёшь в Омске.»
        ConceptLexeme("жить", "живёшь", "verb"),
        (SemanticDependency("subject", ConceptArgument(ConceptLexeme("ты", "ты", "pronoun"))),
         SemanticDependency("location", ConceptArgument(
             ConceptLexeme("омск", "Омске", "noun"), preposition="в"))),
        confidence=0.9)
    assert verdict(plain, "да") == "held"
    assert verdict(plain, "нет, я живу в Томске", corrected=True) == "put_right"
    assert verdict(plain, "я вообще-то про другое хотел спросить") is None
    # a longer no about another doing is no answer to its word
    assert verdict(plain, "нет, я работаю в Москве", corrected=True) is None

    # put right more often than it held: said carefully, with the people's hedge word
    careful = with_record(plain, {plain.predicate.lemma: (0, 1)}, "наверное")
    assert "guess" in careful.evidence and "hedge:наверное" in careful.evidence
    # no record, an even record, or no hedge word: as it was
    assert with_record(plain, {}, "наверное") is plain
    assert with_record(plain, {plain.predicate.lemma: (1, 1)}, "наверное") is plain
    assert with_record(plain, {plain.predicate.lemma: (0, 1)}, None) is plain
    # its guesses held more often than not: the guess is said plainly
    bold = with_record(careful, {plain.predicate.lemma: (1, 0)}, "наверное")
    assert "guess" not in bold.evidence and not any(e.startswith("hedge:") for e in bold.evidence)


def test_a_new_verb_is_said_as_its_way_of_thinking_fared(monkeypatch):
    from dataclasses import replace

    from debilgi.language.fillers import with_record
    from debilgi.language.productive_nlg import (
        ClauseThought,
        ConceptArgument,
        ConceptLexeme,
        SemanticDependency,
    )

    plain = ClauseThought(  # «Ты пьёшь кофе.», a verb the agent has no record of
        ConceptLexeme("пить", "пьёшь", "verb"),
        (SemanticDependency("subject", ConceptArgument(ConceptLexeme("ты", "ты", "pronoun"))),
         SemanticDependency("direct_object", ConceptArgument(ConceptLexeme("кофе", "кофе",
                                                                           "noun")))),
        confidence=0.9)
    guess = replace(plain, evidence=("guess", "hedge:наверное"))
    record = {"жить": (0, 2), ("kind", "known"): (0, 2), ("kind", "guess"): (3, 0)}
    monkeypatch.delenv("DEBILGI_THOUGHT_GROUNDS", raising=False)
    assert with_record(plain, record, "наверное") is plain
    assert with_record(guess, record, "наверное") is guess
    for name in ("DEBILGI_THOUGHT_LANGUAGE", "DEBILGI_THOUGHT_RECORD", "DEBILGI_THOUGHT_GROUNDS"):
        monkeypatch.setenv(name, "1")
    # its plain words were put right: a plain word of a new verb is said carefully
    assert "guess" in with_record(plain, record, "наверное").evidence
    # its guesses held: a guess of a new verb is said plainly
    assert "guess" not in with_record(guess, record, "наверное").evidence
