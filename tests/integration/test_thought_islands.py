"""Word islands (``DEBILGI_THOUGHT_ISLANDS``): a verb of the person goes into an asked slot of a
learned reply only as people of the server were heard to use that verb (or the person just
did). The slots are read by the reader from human lines; nothing is listed by hand."""

from debilgi.language.dialogue_learning import heard_slots, unattested_slots, verb_slots


def heard(*lines):
    return {slot for line in lines for slot in heard_slots(line)}


def test_slots_people_use_with_a_verb():
    assert ("жить", "в", "prepositional", False) in verb_slots("Я живу в Москве")
    assert ("работать", None, "instrumental", True) in verb_slots("Я работаю врачом")
    assert ("жить", None, "instrumental", False) in verb_slots("Чем живешь?")
    assert ("жить", None, "asked", "где") in verb_slots("где живёшь?")
    # «с мамой»: the preposition the reader left out of the link is read off the words
    assert ("жить", "с", "instrumental", True) in verb_slots("Нет,я живу с мамой,а ты?")
    # a word after another verb is that verb's, not this one's
    assert not any(s[0] == "жить" and s[2] == "instrumental"
                   for s in verb_slots("Я Алексей, я живу в городе Работаю пекарем)"))


def test_a_verb_goes_only_where_people_put_it():
    islands = heard("Я живу в Москве", "Чем живешь?", "где живёшь?", "Я работаю врачом",
                    "Учусь на программиста")
    verbs = {"жить", "работать", "учиться", "болеть"}
    for asked in ("кем живёшь?", "на кого живёшь?", "куда уже болел вчера?", "чем учишься?"):
        assert unattested_slots(asked, islands, verbs), asked
    for asked in ("где живёшь?", "чем живёшь?", "кем работаешь?", "на кого учишься?"):
        assert not unattested_slots(asked, islands, verbs), asked


def test_only_the_verbs_taken_from_the_person():
    # a reply learned whole from people is not checked: its verb was not put there
    assert not unattested_slots("кем живёшь?", set(), set())


def test_who_does_the_verb():
    # «кто не любит?» asks who does it, as people say «я люблю»
    islands = heard("я люблю кошек", "Привет, меня зовут Женя", "Как зовут твоего кота?",
                    "На работе парни всегда звали меня буржуем")
    verbs = {"любить", "звать"}
    assert not unattested_slots("да, конечно, кто не любит?)", islands, verbs)
    # «меня зовут Женя»: Женя does not agree with «зовут», so it is not who does it,
    # and no one does «зовут» as «кто» does it
    assert ("звать", None, "nominative unagreed", True) not in islands
    assert unattested_slots("да, конечно, кто не зовут?)", islands, verbs)


def test_words_after_an_infinitive_are_the_infinitive_s():
    assert verb_slots("На кого будешь поступать ?") == (("поступать", "на", "accusative", True),)
    assert ("работать", None, "instrumental", True) in verb_slots("хочу работать врачом")


def test_a_slot_is_as_firm_as_the_words_people_put_in_it():
    from debilgi.language.dialogue_learning import WordIslands

    islands = WordIslands.heard((
        "Я работаю врачом", "Работаю учителем", "работаю продавцом", "Я живу с мамой"))
    # three different words make it firmer than one
    assert islands.strength(("работать", None, "instrumental", True)) == 0.75
    assert islands.strength(("жить", "с", "instrumental", True)) == 0.5
    assert islands.strength(("жить", None, "instrumental", True)) == 0.0


def test_a_like_verb_lends_its_slot_as_a_weaker_guess():
    from debilgi.language.dialogue_learning import WordIslands

    islands = WordIslands.heard((
        "я болел в детстве", "Я переболел в детстве", "переболел корью", "переболел ангиной",
        "он сидел в кресле"))
    borrowed = ("болеть", None, "instrumental", False)
    assert borrowed not in islands  # no one said «болел чем»
    assert 0.0 < islands.strength(borrowed) < islands.strength(
        ("переболеть", None, "instrumental", False))
    # a verb filled with nothing alike lends nothing
    assert islands.strength(("сидеть", None, "instrumental", False)) == 0.0


def test_a_bare_question_after_a_guess_reads_as_not_understood(monkeypatch):
    from types import SimpleNamespace

    from debilgi.experience.meaning_intents import _asks_back_bare

    monkeypatch.setenv("DEBILGI_THOUGHT_ISLANDS", "1")
    monkeypatch.delenv("DEBILGI_THOUGHT_DISPUTE", raising=False)
    said = lambda text: SimpleNamespace(payload={"content": text})  # noqa: E731
    assert _asks_back_bare(said("чё?"), islands=True)
    assert not _asks_back_bare(said("гриппом, весь день лежал"), islands=True)
    assert not _asks_back_bare(said("чё?"))  # the dispute reading keeps its own flag


def test_words_people_put_into_sentences():
    from debilgi.language.dialogue_learning import WordIslands

    islands = WordIslands.heard(("я люблю собак", "у меня болят ноги", "ладно сорян", "норм"))
    assert {"собак", "ноги"} <= islands.words
    # said alone, a word is not something people put into a sentence
    assert not {"сорян", "норм"} & islands.words
