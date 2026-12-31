"""(``DEBILGI_THOUGHT_PARTS``) A thought is held against the whole clause it was read from. What a
word's form cannot be, a word that no place was found for, a thing that may as well be what is
done to: each is a sign that the line says something else, and such a thought is not kept. Better
silent than wrong: what is not understood is not remembered."""

from __future__ import annotations

import re
from dataclasses import replace

from debilgi.language.applied import _EVERY
from debilgi.language.joined import TOLD_TOGETHER
from debilgi.language.morphology import DEFAULT_MORPHOLOGY
from debilgi.language.time_spans import _CALENDAR

_NOMINAL = frozenset({"noun", "pronoun", "number", "adjective", "participle"})
_NAMES = frozenset({"Name", "Surn", "Patr", "Geox"})
_HEARD = frozenset({"unread", "time", "condition", "content"})  # said word for word
_TALKERS = frozenset({"я", "ты", "мы", "вы", "мой", "твой", "наш", "ваш", "себя", "свой"})
# the cases each place can be filled in when nothing stands before it
_FORMS = {"subject": {"nominative"}, "direct_object": {"accusative", "genitive"},
          "indirect_object": {"dative"},
          "predicate_complement": {"nominative", "instrumental"}}
_BEING = frozenset({"быть"})
_ASKED = frozenset({"кто", "что"})
_OPENING = frozenset({"что", "чтобы", "если", "когда", "пока", "хотя"})
_BREAKS = frozenset({",", ";", ":", "-", "–", "—", "(", ")"})
_SO_MANY = frozenset({"несколько", "много", "мало", "немало", "немного", "столько", "сколько"})
_WORDS = re.compile(r"[^\W_]+(?:-[^\W_]+)*")


def sound(thoughts, text: str, seen_from=None) -> tuple:
    """Those thoughts of a line that nothing in it speaks against. ``seen_from`` turns a thought
    kept in the hearer's view back to the words of the line («я живу» is kept as «ты живёшь»)."""
    thoughts = tuple(_whose_or_how_many(settled(t), text) for t in thoughts)
    faced = tuple(map(seen_from, thoughts)) if seen_from is not None else thoughts
    faced = tuple(map(_with_its_pronoun, faced))
    return tuple(_none_of(t, text) for t, said in zip(thoughts, faced, strict=True)
                 # (what was put together by the ties leaves no word out, and is told as no fact)
                 if FROM_TIES in t.evidence or not any(d for d in doubts(said, text, faced) if not (
                     # («Коля, вымой посуду»: the one called stands apart by a comma, as one does)
                     CALLED in t.evidence and d in {"past_a_comma:subject", "cut_off"})))


CALLED, FROM_TIES = "called_by_name", "from_ties"


def _whose_or_how_many(thought, text: str):
    """«сообщает служба нижней палаты», «стоит несколько сложных задач»: what stands in the
    genitive right after a thing is that thing's, and after a word for how many it is so many of
    them; no doing is done to it."""
    from debilgi.config import thought_loose_enabled

    done = _roles(thought).get("direct_object")
    if done is None or thought.negated or done.preposition or done.head.part_of_speech != "noun" or (
            not thought_loose_enabled()):
        return thought
    cases = set.intersection(_cases(done.head), *(_cases(m) for m in done.modifiers if _cases(m)))
    if "accusative" in cases or "genitive" not in cases or any(
            m.part_of_speech == "number" for m in done.modifiers):
        return thought
    words = _WORDS.findall(text.casefold())
    own = {m.surface.casefold() for m in done.modifiers}
    at = words.index(w) if (w := done.head.surface.casefold()) in words else 0
    before = at - 1
    while before >= 0 and words[before] in own:
        before -= 1
    if before < 0:
        return thought
    readings = DEFAULT_MORPHOLOGY.parse_word(words[before])
    left = tuple(d for d in thought.dependencies if d.argument is not done)
    if words[before] in _SO_MANY:
        from debilgi.language.productive_nlg import ConceptLexeme, SemanticDependency

        many = replace(done, grammatical_case="nominative", modifiers=(
            ConceptLexeme(words[before], words[before], "number"), *done.modifiers))
        role = "direct_object" if "subject" in _roles(thought) else "subject"
        return replace(thought, dependencies=(SemanticDependency(role, many), *(
            d for d in left if d.argument.head.surface.casefold() != words[before])))
    if not any(r.part_of_speech == "noun" for r in readings) or not left:
        return thought
    whose = replace(done.head, part_of_speech="as_said", surface=" ".join(
        w.surface for w in (*done.modifiers, done.head, *done.postmodifiers)))
    return replace(thought, dependencies=tuple(
        replace(d, argument=replace(d.argument, postmodifiers=(
            *d.argument.postmodifiers, whose)))
        if d.argument.head.surface.casefold() == words[before] else d for d in left))


def _none_of(thought, text: str):
    """«Ни один кот не летает»: of all of them, that they do not; and no «один кот»."""
    if not thought.negated or not re.search(r"\bни (?:один|одна|одно)\b", text.casefold()):
        return thought

    def none(argument):
        one = next((m for m in argument.modifiers if m.lemma == "один" and re.search(
            rf"\bни {re.escape(m.surface.casefold())}\b", text.casefold())), None)
        return argument if one is None else replace(argument, modifiers=tuple(
            replace(m, lemma="никакой", surface=f"ни {m.surface.casefold()}") if m is one else m
            for m in argument.modifiers))
    return replace(thought, dependencies=tuple(
        replace(d, argument=none(d.argument)) for d in thought.dependencies))


def _counted_quality(argument):
    """«3 красных яблока»: so many apples, and red ones; not so many reds, of an apple."""
    after = argument.postmodifiers
    if len(after) != 1 or not any(m.part_of_speech == "number" for m in argument.modifiers):
        return None
    quality = [r for r in _readings(argument.head) if r.case == "genitive"]
    likely = {p: sum(r.score for r in quality if r.part_of_speech == p)
              for p in ("adjective", "noun")}
    thing = next((r for r in _readings(after[0]) if r.part_of_speech == "noun"
                  and r.case == "genitive"), None)
    if thing is None or likely["adjective"] <= 2 * likely["noun"]:  # («3 рабочих завода»)
        return None
    count = dict(argument.head.features).get("count")
    of = next(r for r in quality if r.part_of_speech == "adjective")
    return replace(
        argument, postmodifiers=(), head=replace(
            after[0], lemma=thing.lemma, part_of_speech="noun", features=tuple(sorted({
                **thing.features(), **({"count": count} if count else {})}.items()))),
        modifiers=(*argument.modifiers, replace(
            argument.head, lemma=of.lemma, part_of_speech="adjective",
            features=tuple(sorted(of.features().items())))))


def settled(thought):
    """«Это была змейка»: with nothing done, what stands in the form of who does is what the one
    named is said to be, never what was done to."""
    if any(_counted_quality(d.argument) for d in thought.dependencies):
        thought = replace(thought, dependencies=tuple(
            replace(d, argument=_counted_quality(d.argument) or d.argument)
            for d in thought.dependencies))
    roles = _roles(thought)
    doer = roles.get("subject")
    if doer is not None and thought.predicate.lemma != "быть":
        # «меньше снижается радиус», «раньше Петя жил в Туле»: it tells of the doing, no one is so
        how = [m for m in doer.modifiers if m.part_of_speech == "adjective" and any(
            "COMP" in r.grammemes for r in _readings(m)) and not any(
                r.case for r in _readings(m))]
        if how:
            from debilgi.language.productive_nlg import ConceptLexeme

            return settled(replace(thought, dependencies=(*(replace(
                d, argument=replace(doer, modifiers=tuple(
                    m for m in doer.modifiers if m not in how))) if d.role == "subject" else d
                for d in thought.dependencies), *(replace(
                    thought.dependencies[0], role="manner", argument=type(doer)(ConceptLexeme(
                        m.surface.casefold(), m.surface.casefold(), "adverb",
                        (("indeclinable", "true"),)))) for m in how))))
    done = roles.get("direct_object")
    if done is not None and doer is not None and not doer.head.surface and (
            thought.predicate.lemma.endswith("ся") and not done.preposition) and (
                "nominative" in _cases(done.head)) and "nominative" in set.intersection(
                    {"nominative"}, *(_cases(m) for m in done.modifiers if _cases(m))) and _agree(
                        done, thought.predicate):
        # «эти правила применялись»: what is done by itself has no one else to do it
        return settled(replace(thought, dependencies=tuple(
            replace(d, role="subject") if d.role == "direct_object" else d
            for d in thought.dependencies if d.role != "subject")))
    if thought.predicate.lemma == "быть" and "action_complement" in roles and (
            "direct_object" not in roles) and any(
            d.role == "predicate_complement" and d.argument.head.part_of_speech in {
                "noun", "pronoun"} and not d.argument.preposition
            and {"accusative", "genitive"} & _cases(d.argument.head) for d in thought.dependencies):
        # «буду писать заявление»: the being only says when, the thing is what is written
        return replace(thought, dependencies=tuple(
            replace(d, role="direct_object") if d.role == "predicate_complement" else d
            for d in thought.dependencies))
    if "subject" in roles and any(m.surface.casefold() == "это" for m in roles["subject"].modifiers
                                  ) and roles["subject"].head.part_of_speech == "noun" and not any(
            _may_agree(roles["subject"].head, m, {"nominative"})
            for m in roles["subject"].modifiers if m.surface.casefold() == "это"):
        # «это мама купила»: the word points at what is told, it describes no one
        return settled(replace(thought, dependencies=tuple(
            replace(d, argument=replace(d.argument, modifiers=tuple(
                m for m in d.argument.modifiers if m.surface.casefold() != "это")))
            if d.role == "subject" else d for d in thought.dependencies)))
    if thought.predicate.lemma != "быть" or {"predicate_complement", "action_complement"} & set(
            roles):
        return thought
    return replace(thought, dependencies=tuple(
        replace(d, role="predicate_complement") if d.role == "direct_object" and (
            not d.argument.preposition and "nominative" in _cases(d.argument.head))
        and d.argument.head.lemma not in _ASKED else d for d in thought.dependencies))


_FROM_TO = re.compile(r"(?<![\d№-])(\d+)\s*[—–-]\s*(\d+)(?![\d-])")


def _with_its_pronoun(thought):
    """The thought as the line has it: «потому что она опоздала», where who she is was found."""
    from debilgi.language.semantic_graph import STANDS_FOR

    stood = {role: (lemma, surface) for role, lemma, surface in (
        e.removeprefix(STANDS_FOR).split(":", 2) for e in thought.evidence
        if e.startswith(STANDS_FOR))}
    return replace(thought, dependencies=tuple(replace(d, argument=replace(
        d.argument, modifiers=(), postmodifiers=(), head=replace(
            d.argument.head, lemma=stood[d.role][0], surface=stood[d.role][1],
            part_of_speech="pronoun"))) if d.role in stood else d
        for d in thought.dependencies)) if stood else thought


def doubts(thought, text: str, beside=()) -> tuple[str, ...]:
    """Why a thought read from a line, with those read ``beside`` it, may not be what it says."""
    from debilgi.language.heard_forms import heard
    from debilgi.language.structured_utterance import analyze_structured_utterance
    from debilgi.language.time_spans import without_time
    from debilgi.language.unread_parts import sentences_of, without_marks

    book = heard()
    said, names = _said_words(text), _written_as_names(text)
    thought = _marked_unsaid(thought, said)
    found = [*_by_form(thought), *_by_doing(thought, names, text), *_by_who(thought, text), *_by_words(
        thought, names), *_by_spelling(thought, said, text, book)]
    if book is not None:
        found += _by_use(thought, text, book)
    numbers = {w.surface for d in thought.dependencies for w in (
        d.argument.head, *d.argument.modifiers, *d.argument.postmodifiers)}
    if any({a, b} & numbers for a, b in _FROM_TO.findall(text)):
        found.append("torn")  # «500 — 600 взмахов»: neither five hundred nor six
    sentences = sentences_of(text)
    word = thought.predicate.surface.casefold()
    # one doing may be told of in two sentences («Марина живёт … Её брат живёт …»): the one
    # that holds most of the thought's words is the one it was read from
    own = {w for x in (thought.predicate, *(d.argument.head for d in thought.dependencies))
           for w in _WORDS.findall(x.surface.casefold())}
    places = {d.argument.head.surface.casefold() for d in thought.dependencies}
    for sentence in sorted(sentences, key=lambda s: -len(
            own & {w.casefold() for w in _WORDS.findall(s)})):
        line = _without_told_apart(sentence, thought)
        plain, marks = without_marks(line)
        if any(m.text.casefold() in places for m in marks):
            plain = line  # («Программа использует DLL»: no mark of anything, a thing by itself)
        told = without_time(plain)
        structure = analyze_structured_utterance(told[0] if told else plain)
        clause = _clause_of(thought, structure, word)
        if clause is not None:
            found += _by_line(thought, structure, clause, len(sentences) > 1, beside,
                              names)
            break
    return tuple(dict.fromkeys(found))


def _readings(word):
    return DEFAULT_MORPHOLOGY.parse_word(word.surface.casefold())


def _cases(word) -> set:
    cases = {r.case for r in _readings(word) if r.part_of_speech in _NOMINAL and r.case}
    read_as = dict(getattr(word, "features", ())).get("case")
    if cases == {"nominative"} and read_as and _named(word) and (
            word.surface[-1:].casefold() not in "аеёийоуыэюя"):
        return cases | {read_as}  # «у Аружан»: a woman's name on a consonant has one form
    return cases


def _short(word) -> bool:
    """«уверен», «сделан»: a form that tells of someone and describes no thing beside it."""
    return bool({"ADJS", "PRTS"} & {g for r in _readings(word)[:1] for g in r.grammemes}) and (
        not any(r.case for r in _readings(word)))


def _fixed(word) -> bool:
    """One form for every case («метро», «меню»): it shows no place of its own."""
    return word.part_of_speech == "noun" and any("Fixd" in r.grammemes for r in _readings(word)[:1])


def _named(word) -> bool:
    return any(r.grammemes & _NAMES for r in _readings(word))


def _small_beside_a_name(line: str, name, word: str) -> bool:
    """(own word) «Вася орёл»: beside a name written as one, it is written small and is none. The
    name is one the dictionary holds: in «Сейлор мун?» any first word has a capital."""
    from debilgi.config import own_word_enabled

    return own_word_enabled() and any(
        r.is_known and r.grammemes & _NAMES for r in _readings(name)) and all(re.search(
            rf"(?<!\w){re.escape(w)}(?!\w)", line) for w in (
                name.surface.capitalize(), word.casefold()))


def _small_word(line: str, word) -> bool:
    """«красная» written small is first of all how a thing is, though a place is called so."""
    from debilgi.config import own_word_enabled

    first = _readings(word)[0]
    return own_word_enabled() and first.is_known and not first.grammemes & _NAMES and (
        re.search(rf"(?<!\w){re.escape(word.surface.casefold())}(?!\w)", line) is not None)


def _twin(argument) -> bool:
    """A thing whose form for who does is its form for what is done to."""
    both = {"nominative", "accusative"}
    if any(m.part_of_speech in {"adjective", "participle"} and _cases(m) & both
           and not both <= _cases(m) for m in argument.modifiers):
        return False  # «большую известность»: what describes it shows the form
    return argument.head.part_of_speech == "noun" and both <= _cases(
        argument.head) and (_fixed(argument.head)
                            or dict(argument.head.features).get("animacy") != "animate"
                            or not any(r.is_known for r in _readings(argument.head)))


def _one_form(argument) -> bool:
    """«мать», «дочь»: her form for who does is her form for what is done to."""
    cases = {r.case for r in _readings(argument.head) if r.lemma == argument.head.lemma
             and r.part_of_speech == "noun"}
    return not argument.preposition and not argument.modifiers and {
        "nominative", "accusative"} <= cases


def _is_now(thought) -> bool:
    return thought.predicate.lemma == "быть" and dict(thought.predicate.features).get(
        "tense", "present") == "present"


def _roles(thought) -> dict:
    return {d.role: d.argument for d in thought.dependencies}


def _by_form(thought):
    for d in thought.dependencies:
        head, argument = d.argument.head, d.argument
        if d.role in _HEARD or head.part_of_speech == "clause" or head.lemma in _ASKED:
            continue
        cases = _cases(head)
        needed = _FORMS.get(d.role)
        if d.role == "predicate_complement" and _is_now(thought):
            needed = {"nominative"}  # «закон вселенной 42»: no one is said to be «вселенной»
        guessed = _readings(head)
        if (needed or argument.preposition) and guessed and not any(
                r.is_known for r in guessed) and any(
                r.part_of_speech == "verb" and r.tense for r in guessed) and (
                head.surface.islower()):
            yield "may_be_a_doing"  # «протестили»: a new word that looks as much like a verb
        counted = "count" in dict(head.features) or any(
            m.part_of_speech == "number" for m in argument.modifiers)
        kinds = {"noun", "pronoun"} | (
            {"adjective", "participle"} if d.role == "predicate_complement" else set())
        short = d.role == "predicate_complement" and head.part_of_speech != "noun" and any(
            r.part_of_speech in {"adjective", "participle"} and not r.case and r.is_known
            for r in _readings(head))  # «рад», «прав»: a short form has no case
        if (needed and not argument.preposition and not short and head.part_of_speech in kinds
                and head.surface.isalpha() and (
                    head.lemma not in _TALKERS or head.lemma == "свой")):
            # («работает врачом»: the reader keeps what one is or does with in the same place)
            # («хочет стать врачом»: it goes with the last of the doings)
            doing = next((a.head for role, a in _roles(thought).items()
                          if role == "action_complement"), thought.predicate)
            with_it = d.role == "direct_object" and "instrumental" in cases and (
                _takes(doing) is not True or doing.lemma == "быть")
            # («брата зовут Петя»: whom they call so)
            called = d.role == "subject" and "predicate_complement" in _roles(thought) and (
                "accusative" in cases)
            if cases and not cases & needed and not counted and not (with_it or called) and not (
                    thought.negated and "genitive" in cases):
                yield f"form:{d.role}"
            if _fixed(head) and not _named(head) and d.role in {
                    "indirect_object", "predicate_complement"} and (
                        thought.predicate.lemma not in _BEING):  # «это шоссе»
                yield f"fixed:{d.role}"
        if argument.preposition and cases == {"nominative"} and head.lemma not in _TALKERS:
            yield "names_no_place"  # «ниже, а цена»: a word before a doer is no preposition
        if argument.preposition and head.part_of_speech in {"number", "adjective"} and not (
                re.fullmatch(r"\d{4}", head.surface)):
            yield "bare_describer"
        fits = cases & needed if needed and cases & needed and not argument.preposition else cases
        for word in (*argument.modifiers, *argument.postmodifiers):
            own = _cases(word)
            if word.lemma not in _TALKERS and word.part_of_speech in {
                    "adjective", "participle"} and own and fits and (
                    not own & fits) and not counted:
                yield "describer_form"
        for word in argument.modifiers:
            if word.lemma in _TALKERS:
                continue  # turned to the hearer it keeps no form of its own
            if word.part_of_speech in {"adjective", "participle"} and not counted:
                if _short(word):
                    yield "describer_form"  # «уверен деньги будут»
                if head.part_of_speech == "pronoun" and head.lemma not in {
                        "что", "кто", "это"} and word.lemma not in {"сам", "весь"}:
                    yield "describes_no_one"  # «первый и последний раз я …», «чей он был»
                elif head.part_of_speech == "noun" and head.surface.isalpha() and not (
                        _may_agree(head, word, fits)):
                    yield "describer_form"  # «Вишневский деньги», «день шестой: тёща»
        for word in argument.postmodifiers:
            if word.part_of_speech == "mark" and word.surface.islower() and (
                    "folded", "true") not in word.features and any(
                    r.is_known for r in _readings(word)):
                yield "word_for_a_mark"
            if word.part_of_speech != "noun" or not word.surface.isalpha():
                continue
            own = _cases(word)
            if own and "genitive" not in own and not _named(word) and (
                    not own & cases or {r.number for r in _readings(word)[:1]} != {
                        dict(head.features).get("number")} and dict(head.features).get("number")):
                yield "owner_form"  # «Вишневский деньги»


_VOWELS = frozenset("аеёиоуыэюяaeiouyәөұүі")
_SPANS = frozenset({"раз", "год", "лето", "минута", "час", "день", "неделя", "месяц", "секунда"})


def _by_who(thought, text: str):
    """What the one who does cannot be made of."""
    for d in thought.dependencies:
        if d.role in _FORMS and len(d.argument.head.surface) == 1 and (
                d.argument.head.surface.isalpha() and d.argument.head.lemma not in _TALKERS):
            yield "a_letter"  # «и т. д.», «=Р»
        if d.role == "unread" and any(r.part_of_speech == "preposition" for r in (
                DEFAULT_MORPHOLOGY.parse_word(d.argument.head.surface.casefold().split()[-1]))[:1]
                ) and len(d.argument.head.surface.split()) > 1:
            yield "torn"  # «в свежее к»
    subject = _roles(thought).get("subject")
    if subject is None:
        return
    if not _in_capitals(subject.head, text) and len(subject.head.surface) < 3 and any(
            "Abbr" in r.grammemes for r in _readings(subject.head)[:1]):
        yield "shortened"  # «мб лежал в подвале»
    if subject.head.lemma in _CALENDAR and any(
            m.lemma in {"каждый", "весь"} for m in subject.modifiers) and (
            dict(thought.predicate.features).get("tense") and thought.predicate.lemma != "быть"):
        yield "how_often"  # «каждое утро здоровается»
    if subject.head.lemma in _SPANS and any(
            m.part_of_speech == "number" or m.lemma in {"миллион", "тысяча"}
            for m in (*subject.modifiers, subject.head)) or (
            subject.head.lemma in {"миллион", "тысяча"} and any(
                m.lemma in _SPANS for m in subject.postmodifiers)):
        yield "how_often"  # «миллион раз уже видел»
    said = roles.get("predicate_complement") if (roles := _roles(thought)) else None
    if subject.head.lemma in {"я", "ты"} and said is not None and _is_now(thought) and (
            said.head.part_of_speech == "noun") and not any(
            r.number == "singular" for r in _readings(said.head)):
        yield "disagree"  # «я хоть комменты и не пишу»
    said_so = dict(thought.predicate.features)
    if said_so.get("number") == "singular" and (
            thought.predicate.lemma != "быть" or said_so.get("gender")) and any(
            m.part_of_speech in {"adjective", "participle"} and all(
                r.number == "plural" for r in _readings(m) if r.case)
            and any(r.case for r in _readings(m)) for m in subject.modifiers) and not any(
                m.part_of_speech == "number" for m in subject.modifiers):
        yield "disagree"  # «нужные Марченко бумаги не подпишет»
    if any(m.part_of_speech in {"number", "preposition"} or m.part_of_speech == "pronoun"
           and "nominative" not in _cases(m) and m.lemma not in {"который"}
           or m.part_of_speech == "mark" and len(m.surface.split()) > 1 and any(
               x.part_of_speech == "pronoun" or "Apro" in x.grammemes
               for x in DEFAULT_MORPHOLOGY.parse_word(m.surface.casefold().split()[-1])[:1])
           for m in subject.postmodifiers):
        yield "more_than_one_said"  # «друг до этого 3 года её»


def _strange(word) -> bool:
    """A word no dictionary knows and that is not written as a name."""
    if word.part_of_speech in {"mark", "clause", "number"} or not (
            word.surface.replace("-", "").isalpha()) or not word.surface.islower():
        return False
    return not any(r.is_known for r in _readings(word))


def _describes(word, head) -> bool:
    """«Мемная картинка»: in the form of a quality, and in the very form of the thing after it.
    Two words that agree show each other's place, though nobody knows one of them."""
    form, thing = dict(word.features), dict(head.features)
    alike = ("case", "number") if form.get("number") == "plural" else ("case", "number", "gender")
    return word.part_of_speech == "adjective" and all(
        form.get(k) and form.get(k) == thing.get(k) for k in alike)


def _written_as_names(text: str) -> frozenset[str]:
    """The words with a capital that do not open a sentence."""
    from debilgi.language.unread_parts import sentences_of

    return frozenset(w.casefold() for sentence in sentences_of(text)
                     for w in _WORDS.findall(sentence)[1:] if w[:1].isupper())


def _by_words(thought, names):
    """How far the words themselves can be trusted: a new word may be the one who does or what is
    done to in a plain line, but it does not get a place the line shows only by its form."""
    for d in thought.dependencies:
        head, argument = d.argument.head, d.argument
        if d.role in _HEARD:
            continue
        if any(w.surface.islower() and w.surface.isalpha() and not w.surface.isascii() and len(w.surface) > 1 and not (
                set(w.surface) & _VOWELS) and w.surface.casefold() not in names and not any(
                    r.is_known for r in _readings(w)) for w in (head, *argument.modifiers)):
            yield "no_word"  # «спс»
        if any(_strange(w) and w.surface.casefold() not in names
               and not (w in argument.modifiers and _describes(w, head))
               for w in (*argument.modifiers, *argument.postmodifiers)) or (
                _strange(head) and head.surface.casefold() not in names
                and not argument.preposition and d.role not in {
                    "subject", "direct_object", "predicate_complement"} and not (
                        d.role == "action_complement" and tells_of_a_doing(head))):
            yield f"strange:{d.role}"
        if d.role == "indirect_object" and not argument.preposition and (
                head.part_of_speech == "noun") and not _named(head) and not (
                # (no form of «в школе» is meant where no «в» stands)
                (first := [r for r in _readings(head) if r.case != "prepositional"][:1])
                and first[0].case == "dative"):
            yield "to_whom"  # «дружище», «фигасе»: whatever else it is, it is nobody's gain
        if argument.preposition and _readings(head)[:1] and "Anum" in _readings(
                head)[0].grammemes:
            yield "bare_describer"  # «на первое (время)»
    if thought.clause_kind == "statement" and any(
            w.lemma in {"сколько", "какой", "зачем", "почему"} or (
                w is not d.argument.head and w.lemma == "который")
            for d in thought.dependencies if d.role not in _HEARD
            for w in (d.argument.head, *d.argument.modifiers)):
        yield "asks"  # «в них белка знаешь сколько!»
    subject, told = (_roles(thought).get(x) for x in ("subject", "predicate_complement"))
    if subject is not None and thought.predicate.lemma == "быть" and dict(
            thought.predicate.features).get("tense", "present") == "present" and (
            subject.head.part_of_speech == "noun") and (
            any(r.part_of_speech == "verb" and r.is_known for r in _readings(subject.head)[:2])
            or _strange(subject.head) and told is not None
            and told.head.part_of_speech == "participle" and not (
                # («Токен просрочен»: said shortly, and in the form of the word before it)
                _short(told.head) and _agree(subject, told.head))
            or not any(r.is_known for r in _readings(subject.head)) and any(
                r.part_of_speech == "verb" and r.tense for r in _readings(subject.head))):
        yield "may_be_a_doing"  # «вали в Китай», «покекала с вашего»
    if subject is not None and told is not None and thought.predicate.lemma == "быть" and (
            subject.head.part_of_speech == "noun") and told.head.part_of_speech in {
                "adjective", "participle"} and not told.preposition and not _may_agree(
                    subject.head, told.head):
        yield "disagree"  # «и правда благодатные»
    if sum(d.role == "unread" for d in thought.dependencies) > 1:
        yield "more_unread"
    if sum(d.role == "predicate_complement" for d in thought.dependencies) > 1:
        yield "said_twice"
    for d in thought.dependencies:
        if d.role == "condition" and any(
                r.part_of_speech == "conjunction" for r in DEFAULT_MORPHOLOGY.parse_word(
                    d.argument.head.surface.casefold().split()[-1])[:1]):
            yield "torn"  # «если камень ваш или»
        if d.role == "condition" and re.search(
                r"[,:;(]|\s[-–—]\s", d.argument.head.surface.removeprefix("но ")) and not (
                    d.argument.head.surface.startswith("но ")):
            yield "more_than_a_condition"  # «если знаний нет, то это не значит»
        if d.role in {"subject", "predicate_complement"} and thought.predicate.lemma == "быть" and (
                any(m.part_of_speech == "mark" and re.fullmatch(r"\d[\d.,]*", m.surface)
                    for m in d.argument.postmodifiers)
                and d.argument.head.part_of_speech != "noun"):
            yield "a_bare_number"  # «серьёзно 1»


def _may_agree(thing, quality, cases=None) -> bool:
    """Some reading of the two is of one number and, in the singular, of one gender; with
    ``cases``, also in one of these."""
    things = [r for r in _readings(thing) if r.part_of_speech == "noun"]
    told = [r for r in _readings(quality) if r.part_of_speech != "noun" or (
        quality.part_of_speech == "noun")]  # («того» is a country's name too)
    if cases:
        return not things or any(
            q.case == t.case and t.case in cases and (q.number or t.number) == t.number and (
                t.number == "plural" or not q.gender or not t.gender or q.gender == t.gender
                or "ms-f" in t.grammemes)
            for q in told for t in things) or not any(q.case for q in told)
    if not things:
        return True
    return any((q.number or t.number) == t.number and (
        t.number == "plural" or not q.gender or not t.gender or q.gender == t.gender
        or "ms-f" in t.grammemes) or q.case == "instrumental"
        for q in told for t in things)


def _takes(word) -> bool | None:
    """Whether a doing is done to something; ``None`` where the dictionary does not say."""
    told = {g for r in _readings(word)[:1] for g in r.grammemes} & {"tran", "intr"}
    return None if not told else "tran" in told


def _borne(word, thing) -> bool:
    """«боится собак»: a doing turned on oneself still has what it is about."""
    return word.lemma.endswith(("ся", "сь")) and bool(
        {"genitive", "accusative"} & _cases(thing.head))


def _agree(argument, predicate) -> bool:
    """«дерево сломал ветер»: a doing in another gender or number is not this one's."""
    said, own = dict(predicate.features), dict(argument.head.features)
    return all(not said.get(k) or not own.get(k) or said[k] == own[k]
               for k in ("number", *(("gender",) if said.get("number") != "plural" else ())))


def _out_of_step(doer, doing) -> bool:
    """The doing is in a number, or in the past a gender, that no form of the doer has."""
    said = dict(doing.features)
    forms = [r for r in _readings(doer.head) if r.case == "nominative"]
    if ("written", "small") in doer.head.features:  # a thing, not one named so
        forms = [r for r in forms if not r.grammemes & {"Name", "Surn", "Patr"}]
    if doing.lemma == "быть" and not said.get("gender") and said.get("tense") != "past":
        return False  # «есть» is said of one and of many
    if doer.head.part_of_speech != "noun" or not forms or doer.preposition or any(
            w.part_of_speech in {"number", "noun", "mark"} or w.lemma in {"много", "мало"}
            for w in (*doer.modifiers, *doer.postmodifiers)) or "count" in dict(
                doer.head.features) or not any(r.is_known for r in forms):
        return False
    return bool(said.get("number")) and not any(
        "Fixd" in r.grammemes or r.number == said["number"] and (
            said["number"] == "plural" or said.get("tense") != "past" or not said.get("gender")
            or not r.gender or r.gender == said["gender"] or r.gender == "masculine" and (
                r.grammemes & {"anim"})) for r in forms)


def _without_told_apart(sentence: str, thought) -> str:
    """The sentence without the clauses that the thought holds as telling which thing is meant:
    «Книгу, которую нашёл в шкафу, читал» is «Книгу читал» for how its words stand."""
    for d in thought.dependencies:
        for mark in d.argument.postmodifiers:
            if mark.part_of_speech == "mark" and mark.surface.startswith(","):
                short = re.sub(rf"{re.escape(mark.surface)},?", "", sentence, count=1,
                               flags=re.IGNORECASE)
                if thought.predicate.surface.casefold() in _said_words(short) or (
                        thought.predicate.lemma == "быть"):
                    sentence = short  # («говно, которое … тем, кто живёт»: that is told in it)
    return sentence


def _unknown_doings(thought, guessed=None):
    """Where a word stands as a doing that no dictionary has and whose end does not say it is
    one. An unknown doing is a doing all the same: «заскамил» is kept, under its own name."""
    from debilgi.language.by_tail import likely_doing

    guessed = _readings(thought.predicate) if guessed is None else guessed
    if likely_doing(thought.predicate.surface) and (any(
            d.argument.preposition or d.argument.head.part_of_speech in {"pronoun", "number"}
            or not d.argument.head.surface or d.argument.head.surface[:1].isupper()
            or DEFAULT_MORPHOLOGY.knows(d.argument.head.surface.casefold())
            for d in thought.dependencies)):
        # (what it is called nobody told, and that something was done the line does tell; «фепы
        # мируют дрюки»: with no word known in it, a line tells nothing)
        pass
    elif thought.predicate.surface and guessed and not any(r.is_known for r in guessed) and (
            thought.predicate.lemma != "быть"):
        yield "predicate"
    for i, dependency in enumerate(thought.dependencies):
        if dependency.role == "action_complement" and dependency.argument is _roles(
                thought).get("action_complement") and not any(
                    r.is_known for r in _readings(dependency.argument.head)) and (
                        not likely_doing(dependency.argument.head.surface)):
            yield f"dependency:{i}"


def _is_called_so(surface: str, text: str) -> bool:
    """A new word with a capital inside a line that is not all capitals is what somebody or
    something is called («Айрин Хэндл»), whatever its end says; and one the line has not at all
    («Баффало») was put right into nothing known."""
    said = [m for m in re.finditer(r"[^\W\d_]+(?:-[^\W\d_]+)*", text)
            if m.group().casefold() == surface.casefold()]
    return not text.isupper() and all(
        m.group()[0].isupper() and re.search(r"[^\W_][^.!?\n]*$", text[:m.start()]) for m in said)


def tells_of_a_doing(word) -> bool:
    """A word no dictionary has whose end says that it tells of a doing."""
    from debilgi.language.by_tail import likely_doing

    return likely_doing(word.surface) and not any(r.is_known for r in _readings(word))


def _by_doing(thought, names=frozenset(), text=""):
    roles = _roles(thought)
    if any(d.role == "manner" and d.argument.head.lemma == "только" for d in thought.dependencies
           ) and not re.search(rf"\bтолько\s+{re.escape(thought.predicate.surface)}\b", text, re.I):
        yield "limits_another"  # «музей только по средам открывается»
    many = roles.get("direct_object")
    if many is not None and many.head.lemma != "раз" and re.search(
            rf"\b{re.escape(many.head.surface)}\s+раз\b", text, re.I) and any(
            r.part_of_speech == "number" for r in _readings(many.head)):
        yield "how_often"  # «сто раз проверила»
    if len(thought.dependencies) > 6:
        yield "piled_up"  # more is said here than one doing holds
    heads = [d.argument.head.lemma for d in thought.dependencies if d.role not in _HEARD
             and not any(m.part_of_speech == "mark" for m in d.argument.postmodifiers)
             and d.argument.head.part_of_speech == "noun"]
    if thought.predicate.lemma != "быть" and len(heads) > len(set(heads)):
        yield "says_itself"  # «время от времени»
    if any(d.role == "time" and len(said := [
            r.lemma for w in _WORDS.findall(d.argument.head.surface)
            for r in DEFAULT_MORPHOLOGY.parse_word(w.casefold())[:1]
            if r.part_of_speech == "noun"]) > len(set(said)) for d in thought.dependencies):
        yield "more_than_one_said"  # «7 лет и 10 лет»
    acted = roles.get("action_complement")
    doing = acted.head if acted is not None else thought.predicate
    takes = _takes(doing) if doing.part_of_speech == "verb" else None
    thing, doer = roles.get("direct_object"), roles.get("subject")
    owes = roles.get("predicate_complement")
    if thing is not None and not thing.preposition and "instrumental" not in _cases(
            thing.head) and thought.predicate.lemma == "быть" and acted is None and not (
            owes is not None and owes.head.lemma == "должный"):
        yield "nothing_done_to"
    guessed = _readings(thought.predicate)
    if any(_unknown_doings(thought, guessed)) or text and tells_of_a_doing(
            thought.predicate) and _is_called_so(thought.predicate.surface, text):
        yield "unknown_doing"
    if thought.clause_kind == "statement" and guessed and thought.predicate.lemma != "быть" and (
            any if doer is None or doer.head.lemma in _TALKERS else all)(
            {"impr", "excl"} <= r.grammemes for r in guessed) and not (
            doer is not None and ("elided", "true") not in doer.head.features
            and dict(thought.predicate.features).get("tense") == "past"):
        yield "asked_to_do"  # «погодите» tells of nothing done, nor does «простите»
    said_so = roles.get("predicate_complement")
    if said_so is not None and thought.predicate.lemma == "быть" and (
            thought.predicate.surface.casefold() not in _said_words(text)) and tells_of_a_doing(said_so.head):
        yield "a_doing_itself"  # «Рома заскамил»: he did it, he is no «заскамил»
    if said_so is not None and thought.predicate.lemma == "быть" and not said_so.preposition and (
            _cases(said_so.head) == {"instrumental"}) and dict(
            thought.predicate.features).get("tense", "present") == "present":
        yield "said_to_be_with"  # «с блэк джеком»: with nothing said to be, no one is so
    if doer is not None and doer.head.surface.casefold() == "что" and thought.clause_kind != (
            "question"):
        yield "joins_only"  # «…, что изменяют»: the word joins two things said
    if thing is not None and thing.head.lemma == "время" and not thing.preposition and any(
            m.lemma in {"этот", "это", "весь"} for m in thing.modifiers):
        yield "how_long"  # «заблуждался всё это время»
    if thing is not None and thing.head.lemma == "сам" and not thing.preposition and (
            "accusative" not in _cases(thing.head)):
        yield "form:direct_object"  # «сами видите»
    person = {"я": "first", "мы": "first", "ты": "second", "вы": "second"}.get(
        doer.head.lemma) if doer is not None else None
    if person and dict(thought.predicate.features).get("person") not in {None, person}:
        yield "disagree"  # «глядишь, я тебя подтяну»
    said_as = roles.get("predicate_complement")
    if said_as is not None and _is_now(thought) and said_as.head.part_of_speech in {
            "participle", "adjective"} and any(
            r.part_of_speech == "verb" and r.is_known and r.tense for r in _readings(said_as.head)):
        yield "may_be_a_doing"  # «мы ничего не формируем»
    if said_as is not None and said_as.head.lemma in {"этот", "какой-то"} and _is_now(thought):
        yield "nothing_told"  # «вы эти…»
    if said_as is not None and said_as.head.lemma == "сам" and not said_as.modifiers:
        yield "nothing_told"  # «то сама как модель»
    if said_as is not None and _is_now(thought) and said_as.head.part_of_speech != "noun" and not (
            any(r.is_known for r in _readings(said_as.head))) and any(
            r.part_of_speech == "verb" for r in _readings(said_as.head)):
        yield "may_be_a_doing"  # «они громко щебечат»
    from debilgi.language.heard_forms import heard, line_tokens
    from debilgi.language.no_doer import missing_by_someone, never_of_one

    book = heard()
    if acted is not None and book is not None and thought.predicate.lemma in book.alone:
        yield "leads_to_no_doing"  # «не зарегистрируешься … начать»: people never say it so
    if acted is not None and doer is not None and never_of_one(thought.predicate.lemma, unsaid=(
            ("elided", "true") in doer.head.features or doer.head.lemma in _TALKERS)):
        yield "nobody_does_it"  # «я не понадоблюсь класть»: it is said of no one
    if doer is not None and thought.negated and (
            ("elided", "true") in doer.head.features or doer.head.lemma in _TALKERS) and (
            missing_by_someone(line_tokens(text), thought.predicate.lemma)):
        yield "nobody_does_it"  # «врача там не окажусь»
    if doer is not None and (thought.predicate.lemma != "быть" or (
            # («мечтой были горы», «мама с папой были»: there it goes by another)
            not {"predicate_complement", "topic"} & set(roles)
            or "action_complement" in roles)) and _out_of_step(doer, thought.predicate):
        yield "disagree"  # «Вишневский деньги получил», «кошка копали»
    if doer is None or not takes:
        return
    if thing is not None and _strange(thing.head) and _twin(doer) and not _named(doer.head) and (
            dict(doer.head.features).get("animacy") != "animate") and re.search(
                rf"\b{re.escape(thing.head.surface)}\b.*\b{re.escape(thought.predicate.surface)}\b",
                text, re.I) and not thing.preposition:
        yield "which_is_which"  # «лавуазье получал водород»: an unknown word may well be someone
    if thing is not None and _fixed(thing.head) and _twin(doer) and not _named_doer(
            doer, thing, names):
        yield "which_is_which"


def _named_doer(doer, thing, names) -> bool:
    """«Дверь открыла Айгерим»: the one written as a name does it to the thing that is none."""
    return doer.head.surface.casefold() in names and thing.head.surface.casefold() not in (
        names) and dict(thing.head.features).get("animacy") == "inanimate" and dict(
            doer.head.features).get("animacy") == "animate"


def _in_capitals(word, text: str) -> bool:
    """«ЦП», «СССР»: a short name, in a line that is not all in capitals."""
    return word.surface.isupper() or not text.isupper() and any(
        w.isupper() and w.casefold() == word.surface.casefold() for w in _WORDS.findall(text))


def _said_words(text: str) -> frozenset[str]:
    from debilgi.language.tokenizer import normalize_chat_token

    said = {w.casefold().replace("ё", "е") for w in _WORDS.findall(text)}
    said |= {normalize_chat_token(w).canonical for w in said}
    return frozenset(said | {part for w in said for part in w.split("-")})


def _marked_unsaid(thought, said):
    """The one who does, where the line leaves them out and only the form of the doing tells."""
    return replace(thought, dependencies=tuple(
        replace(d, argument=replace(d.argument, head=replace(
            d.argument.head, features=(*d.argument.head.features, ("elided", "true")))))
        if d.role == "subject" and d.argument.head.lemma in _TALKERS and (
            d.argument.head.lemma not in said) else d for d in thought.dependencies))


_UNLIKELY = 0.1  # a word its neighbours in the line give less than this for the place it holds


def _by_use(thought, text: str, book):
    """What a book of real talk speaks against: a word people never use for a thing in the place
    of one, and a form that the forms around it make something else than it is taken for."""
    from debilgi.language.heard_forms import fits, form_key

    for d in thought.dependencies:
        if d.role not in _HEARD and d.role != "manner" and any(
                form_key(w.surface) in book.small and not w.surface.isupper()
                for w in (d.argument.head, *d.argument.modifiers, *d.argument.postmodifiers)):
            yield "no_thing"  # «удалила нафиг саму игру»
    words = _WORDS.findall(text)
    after_number, counts = set(), False
    for word in words:
        if counts:
            after_number.add(word.casefold())
        part = next((r.part_of_speech for r in DEFAULT_MORPHOLOGY.parse_word(word.casefold())), "")
        # («пять красных яблок»: the number asks the form of both)
        counts = word[-1:].isdigit() or part == "number" or counts and part == "adjective"
    yield from (f"neighbours:{role}" for role, share in fits(book, thought, text).items()
                # a counted thing stands in the form its number asks for
                if not (role in _roles(thought) and _roles(thought)[
                    role].head.surface.casefold() in after_number)
                # («Рома заскамил Васю»: beside a new word stands no company anybody counted)
                if share < _UNLIKELY and not (
                    role == "doing" and tells_of_a_doing(thought.predicate)))


def _by_spelling(thought, said, text: str, book):
    """Every word of a thought is a word of the line: one put right to another is not, unless
    people never write it so and it is a slip of the finger."""
    words = [w for d in thought.dependencies if d.role not in _HEARD
             and d.argument.head.part_of_speech != "clause"
             and ("elided", "true") not in d.argument.head.features
             for w in (d.argument.head, *d.argument.modifiers, *d.argument.postmodifiers)
             if w.lemma not in _TALKERS]
    if thought.predicate.lemma not in {"быть", "называться"}:  # «меня зовут …»
        words.append(thought.predicate)
    told_of_each = [thought.predicate, *(
        d.argument.head for d in thought.dependencies if d.role == "predicate_complement"
        and any(e.startswith(TOLD_TOGETHER) for e in thought.evidence))]
    for word in words:
        if word.surface.isalpha() and word.lemma not in _ASKED and (
                word.surface.casefold().replace("ё", "е") not in said) and not (
                any(word is w for w in told_of_each) and _another_form(word, text)) and not (
                book is not None and _slipped(word, text, book)):
            yield "not_said"  # «либераха» is no «либерал»


def _another_form(word, text: str) -> bool:
    """«мама и папа купили»: «купила» is told of each, and is the same doing."""
    return any(r.lemma == word.lemma and r.is_known and r.corrected_form is None
               for w in _WORDS.findall(text) for r in DEFAULT_MORPHOLOGY.parse_word(w))


def _slipped(word, text: str, book) -> bool:
    """«открввал»: written so once, in small letters, and one letter away from a word people use;
    «обоссут» is one letter away from a word no one says, so it is a word of its own."""
    from debilgi.language.heard_forms import form_key

    meant = word.surface.casefold().replace("ё", "е")
    return meant in book.common and any(w.islower() and form_key(w) not in book.odd and any(
        r.corrected_form == meant for r in DEFAULT_MORPHOLOGY.parse_word(w))
        for w in _WORDS.findall(text))


def _may_be_hers(word) -> bool:
    """«В доту»: a form in «-у» may be of a word of the other gender, new to the dictionary, when
    people do say it; «за локтю» is only the wrong form of «локоть»."""
    from debilgi.language.heard_forms import form_key, heard

    if not word.surface.endswith(("у", "ю")) or "instrumental" in _cases(word):
        return False
    book = heard()
    return book is None or not book.said or not any(r.is_known for r in _readings(word)) or (
        form_key(word.surface) in book.said)


def seldom_of_a_thing(doing: str) -> bool:
    from debilgi.language import loose_reading

    return loose_reading.seldom_of_a_thing(doing)


def _by_build(thought, tokens, every, names=frozenset()):
    """What the order of the words and the forms around a thought make of it."""
    from debilgi.language.structured_utterance import _SUBORDINATE_MARKERS

    roles, words = _roles(thought), [t.surface.casefold() for t in tokens]
    subject, thing = roles.get("subject"), roles.get("direct_object")
    told, acted = roles.get("predicate_complement"), roles.get("action_complement")
    doing = thought.predicate.surface.casefold()

    def at(word):
        places = [i for i, w in enumerate(words) if w == word.surface.casefold()]
        if len(places) > 1 and (with_it := next((
                {w.surface.casefold() for w in (*d.argument.modifiers, *d.argument.postmodifiers)}
                for d in thought.dependencies if d.argument.head is word), None)):
            # («2 тарелки супа и 3 тарелки каши»: the one that has its own words beside it)
            places.sort(key=lambda i: -len(with_it & set(words[max(i - 1, 0):i + 2])))
        return places[0] if places else None

    opens = _OPENING | set(_SUBORDINATE_MARKERS) | {"где", "куда", "откуда", "как"}
    if subject is not None and at(subject.head) is not None and (
            "elided", "true") not in subject.head.features:
        i = at(subject.head)
        own = {w.surface.casefold() for w in subject.modifiers}
        before = i - 1
        while before >= 0 and words[before] in own:
            before -= 1
        ahead = tokens[before] if before >= 0 else None
        if "чем" in words and any({"COMP"} & g.grammemes or g.lemma == "раньше"
                                  for w in subject.modifiers for g in _readings(w)[:2]):
            yield "likened"  # «раньше деньги кончатся, чем …»
        if thing is None and acted is None and _twin(subject) and doing != "" and (
                thought.predicate.lemma != "быть") and _takes(thought.predicate) and set(roles) <= {
                    "subject", "manner"} and not seldom_of_a_thing(thought.predicate.lemma):
            yield "doer_may_be_the_thing"  # «скрин закрасил», «одеяло не отнимает»
        if ahead is not None and words[i] in names and (
                ahead.part_of_speech == "noun") and any(
                d.argument.preposition and d.argument.head.surface.casefold() == words[before]
                for t in every for d in t.dependencies):
            yield "whose_it_is"  # «на планете Земля»
        if (told is not None and told.head.part_of_speech == "noun" and _is_now(thought)
                and not told.preposition and dict(told.head.features).get("number") == "singular"
                and any(words[k] == "и" and k in {i - 1, i + 1} for k in range(len(words)))):
            yield "disagree"  # «шах и мат, аметист»
        if thing is None and acted is None and subject.head.part_of_speech == "noun" and _named(
                subject.head) and {"nominative", "accusative"} <= _cases(subject.head) and (
                doing in words[:i]) and _takes(thought.predicate):
            yield "doer_may_be_the_thing"  # «догонит Лебедева»
        if thing is None and acted is None and subject.postmodifiers and doing in words and (
                (last := subject.postmodifiers[-1]).surface.casefold() in words[
                    :words.index(doing)] and not any(t.part_of_speech not in {
                        "particle", "adverb"} for t in tokens[words.index(
                            last.surface.casefold()) + 1:words.index(doing)])) and (
                last.part_of_speech == "noun" and not _named(last)) and _takes(
                    thought.predicate) and thought.predicate.lemma != "быть" and set(
                    roles) <= {"subject", "indirect_object"}:
            yield "whose_it_is"  # «оператор люлей даст»
        if thing is None and subject.postmodifiers and len({
                r.lemma for r in _readings(thought.predicate)
                if r.part_of_speech == "verb" and r.is_known}) > 1 and doing in words and words[
                    words.index(doing) - 1] == subject.postmodifiers[-1].surface.casefold():
            yield "which_doing"  # «сертификаты денег стоят»
    if told is not None and _is_now(thought) and (k := at(told.head)) is not None and k > 1 and (
            words[k - 1] in {"и", "или", "/"}) and any(
            d.role not in {"subject", "predicate_complement"} and words[k - 2] in {
                w.surface.casefold() for w in (d.argument.head, *d.argument.postmodifiers)}
            for t in every for d in t.dependencies):
        yield "joined_to_else"  # «про уровень экономики и жизни»
    if told is not None and _is_now(thought) and not told.preposition and (
            told.head.part_of_speech == "noun") and subject is not None:
        k = at(told.head)
        forms = [r for r in _readings(told.head) if r.part_of_speech == "noun"]
        if dict(subject.head.features).get("number") == "singular" and not any(
                r.case == "nominative" and r.number == "singular" for r in forms) and any(
                r.case == "genitive" and r.number == "singular" for r in forms):
            yield "whose_it_is"  # «представитель своего рода»
        if k and _fixed(told.head) and words[k - 1] == subject.head.surface.casefold():
            yield "whose_it_is"  # «воспроизведение видео»
        if k is not None and k > 1 and words[k - 2:k] == ["а", "не"]:
            yield "contrast"  # «я про чай, а не сахар»
    if acted is not None and (k := at(acted.head)) is not None and doing in words and k < (
            words.index(doing)) and set(words[k + 1:words.index(doing)]) & opens:
        yield "opens_another"  # «есть фильмы, где она засветилась»
    if thing is not None and not thing.preposition and (k := at(thing.head)) is not None:
        if words[k + 1:k + 2] == ["и"] and doing in words[k + 2:k + 4] and any(
                r.part_of_speech == "verb" and r.is_known and r.tense
                for r in _readings(thing.head)):
            yield "may_be_a_doing"  # «пашу и плачу»
        if k and any(r.part_of_speech == "preposition" for r in _readings(tokens[k - 1])) and (
                "genitive" in _cases(thing.head)):
            yield "whose_it_is"  # «сзади девушки»
        given = roles.get("indirect_object")
        if given is not None and given.head.part_of_speech == "noun" and at(
                given.head) == k - 1 - len(thing.modifiers) and not any(
                    m.part_of_speech == "number" for m in thing.modifiers) and "genitive" in _cases(
                    given.head) and "genitive" in _cases(thing.head):
            yield "whose_it_is"  # «сути Ордена Зари»
        if thing.head.lemma in {"это", "этот"} and words[k + 1:k + 2] == ["потому"]:
            yield "points"  # «это потому что они не дают»
    if thing is None and acted is None and subject is not None and len(roles) == 1 and any(
            r.part_of_speech in {"noun", "interjection"} and r.is_known
            for r in _readings(thought.predicate)[:1]) and thought.predicate.lemma != "быть":
        yield "may_be_a_thing"  # «я пас»
    for d in thought.dependencies:
        k = at(d.argument.head)
        if d.role in _HEARD or k is None:
            continue
        if any((m := at(w)) is not None and "," in words[min(k, m):max(k, m)]
               and "чем" in words[min(k, m):max(k, m)] for w in d.argument.modifiers):
            yield "more_than_one_said"  # «больше трус, чем пассивный»
        needed = DEFAULT_MORPHOLOGY.expected_cases(d.argument.preposition or "")
        if needed and _cases(d.argument.head) and not needed & _cases(d.argument.head) and not (
                "accusative" in needed and _may_be_hers(d.argument.head)):
            # («в доту»: a new word in «-у» may be of the other gender)
            yield "form:behind_preposition"  # «ввиду лист»


def _by_saying(thought, tokens, structure, start: int, names):
    """With no doing said, only the order holds a line together: what someone is said to be stands
    beside them, with nothing between that it could belong to."""
    roles, words = _roles(thought), [t.surface.casefold() for t in tokens]
    subject, told = roles.get("subject"), roles.get("predicate_complement")
    if subject is not None and told is not None and not told.preposition and (
            subject.head.surface.casefold() == told.head.surface.casefold()) and not (
            # «экзотермические реакции — это реакции с …»: one kind of them, told by what it has
            "это" in words and (subject.modifiers or subject.postmodifiers) and (
                told.modifiers or told.postmodifiers or any(
                    d.argument.preposition for d in thought.dependencies))):
        yield "says_itself"  # «и не яйца - без деда не яйца», «будет мясо так мясо»
    if told is not None and told.head.part_of_speech == "noun" and (
            w := told.head.surface.casefold()) in names and w in words[1:] and tokens[
                words.index(w) - 1].part_of_speech == "noun" and any(
            d.argument.preposition and d.argument.head.surface.casefold() == words[
                words.index(w) - 1] for d in thought.dependencies):
        yield "whose_it_is"  # «не был на станции Озёрная»
    if subject is None or not _is_now(thought) or "быть" in {t.lemma for t in tokens}:
        return
    elided = ("elided", "true") in subject.head.features
    if len(roles) == 1 and "content" not in roles and thought.clause_kind == "statement":
        yield "nothing_told"  # «т. е. гуманитарий»
    if told is None or told.preposition or told.head.surface.casefold() not in words:
        return
    k, head = words.index(told.head.surface.casefold()), subject.head.surface.casefold()
    alone = [w for w, t in zip(words, tokens, strict=True) if w[:1].isalnum() and (
        t.part_of_speech not in {"interjection", "particle"} and w != "спасибо")]
    if len(alone) == 2 and head in words and not {"-", "–", "—"} & set(words) and not elided and (
            subject.head.part_of_speech == "noun" and not _named(subject.head)
            and dict(subject.head.features).get("animacy") == "animate") and any(
            t.surface == "," for t in structure.tokens) and words.index(head) < k:
        yield "calls_out"  # «спасибо, товарищ майор»
    if sum(w in {"-", "–", "—"} for w in words) > 1:
        yield "more_than_one_said"  # «настройки - основные - статистика - заряд»
    if told.head.part_of_speech in {"adjective", "participle"} and k + 1 < len(tokens) and any(
            x.part_of_speech == "noun" and x.is_known for x in _readings(tokens[k + 1])) and (
            words[k + 1] != head and len(words[k + 1]) > 2
            and tokens[k + 1].part_of_speech not in {"pronoun", "preposition"}) and not any(
            words[k + 1] in d.argument.head.surface.casefold().split()
            for d in thought.dependencies):
        yield "torn"  # «это не полный …»: what is full is not read
    if _strange(subject.head) and told.head.part_of_speech == "noun" and re.search(
            rf"\b{re.escape(head)}\b", structure.text) and (
            not {"-", "–", "—", "это"} & set(words)):
        yield "strange:subject"  # «найс отмазка»
    readings = _readings(told.head)
    known = any(r.is_known for r in readings)
    first = next(iter(readings), None)
    # a word of the people's own that is built as a quality of just this doer («был заблочен»)
    built = first is not None and first.part_of_speech in {"adjective", "participle"} and (
        told.head.part_of_speech in {"adjective", "participle"}) and first.gender != "neuter" and (
        _may_agree(subject.head, told.head))
    if not known and not built and told.head.surface.casefold() not in names and (
            subject.head.part_of_speech == "noun") and not {"-", "–", "—", "это"} & set(words):
        yield "strange:predicate_complement"  # «патовая ситуация карочь»
    if subject.head.lemma in _TALKERS and first is not None and first.gender == "neuter" and (
            first.number == "singular" and told.head.part_of_speech == "adjective"):
        yield "disagree"  # «я на завтрак сладенькое …»
    if subject.head.part_of_speech == "pronoun" and subject.head.lemma in {
            "он", "она", "они", "я", "ты", "мы", "вы"} and first is not None and (
            first.gender == "neuter" and not first.case):
        yield "disagree"  # «он видно»
    if told.head.part_of_speech == "noun" and subject.head.part_of_speech == "noun" and abs(
            k - (words.index(head) if head in words else k)) == 1 and not subject.modifiers and (
            not told.modifiers and dict(subject.head.features).get("animacy") != "animate"
            # («Барсик кот.»: the whole of it says who someone is)
            and not (dict(told.head.features).get("animacy") == "animate" and (
                [t.surface.isalpha() for t in tokens if t.surface not in {".", "!", "?"}] == [
                    True, True]
                and structure.text.strip()[:1].isupper() and all(
                    "nominative" in _cases(a.head) for a in (subject, told))
                or _small_beside_a_name(
                    structure.text, subject.head, told.head.surface)))) and (
                thought.clause_kind != "question" or len(tokens) > 3) and not (
                # («Барсик рыжий»: like that, though «рыжий» may be someone too)
                first is not None and first.part_of_speech == "adjective" and first.score >= 0.5
                and first.case == "nominative" and first.number == "singular"
                and first.gender == dict(subject.head.features).get("gender")):
        yield "side_by_side"  # «сим карта в подарок», «понедельник пятница»
    if elided:
        if any(t.part_of_speech == "noun" and "nominative" in _cases(t) and not any(
                t.surface.casefold() in d.argument.head.surface.casefold().split()
                for d in thought.dependencies) for t in structure.tokens):
            yield "who_is"  # «молодой борщевик, вполне себе пригоден»
        return
    i = words.index(head) if head in words else None
    behind = k - 1
    own = {w.surface.casefold() for w in told.modifiers}
    if k and told.head.surface.casefold() in names and words[k - 1] in {
            w.surface.casefold() for w in subject.postmodifiers}:
        yield "whose_it_is"  # «титан класса Император»
    while behind >= 0 and words[behind] in own:
        behind -= 1
    if behind >= 0 and told.head.part_of_speech == "noun" and tokens[
            behind].part_of_speech == "noun" and words[behind] != head and any(
            d.argument.preposition and words[behind] in {
                w.surface.casefold() for w in (d.argument.head, *d.argument.postmodifiers)}
            for d in thought.dependencies) and not (own - {"не"}):
        yield "whose_it_is"  # «второе слово в аббревиатуре ИИ», «от слова сказание»
    if i is not None and told.head.surface.casefold() in names and (
            _named(subject.head) or head in names) and abs(k - i) == 1:
        yield "one_name"  # «Павел Швец»
    if i is not None and behind > 0 and words[behind] in {"и", "или"} and tokens[
            behind - 1].part_of_speech == "noun" and told.head.part_of_speech == "noun" and (
            i < behind):
        yield "joined_to_else"  # «сотня гномов и один орк»
    if thought.clause_kind == "question" and "?" not in structure.text and "какой" in {
            told.head.lemma, *(m.lemma for m in subject.modifiers)} and i is not None and not any(
                w[:1].isalnum() and tokens[j].part_of_speech not in {"interjection", "particle"}
                and w not in {m.surface.casefold() for m in subject.modifiers}
                for j, w in enumerate(words) if j not in {i, k}):
        yield "calls_out"  # «какой ужас»
    where = structure.tokens[:start + words.index(head)] if head in words else ()
    if len(where) > 1 and where[-1].surface.casefold() == "и" and where[
            -2].part_of_speech == "noun" and any(
            t.part_of_speech == "verb" for t in where) and not {"это", "-", "–", "—"} & set(words):
        yield "joined_to_else"  # «где приобретает недвижимость и активы наша элита»


def _by_order(thought, tokens):
    """What a thing is said to be, and what describes it, in the order the line has them."""
    roles, words = _roles(thought), [t.surface.casefold() for t in tokens]
    subject, told = roles.get("subject"), roles.get("predicate_complement")
    dash = next((i for i, w in enumerate(words) if w in {"-", "–", "—"}), None)

    def at(word):
        return words.index(w) if (w := word.surface.casefold()) in words else None

    if subject is not None and told is not None and None not in (
            a := at(subject.head), b := at(told.head)) and told.head.part_of_speech == "noun" and (
                "и" in words[min(a, b):max(a, b)] and not {
                    "это", "-", "–", "—"} & {*words[min(a, b):max(a, b)]}) and all(
                        t.part_of_speech in {"noun", "adjective", "participle", "conjunction"}
                        for t in tokens[min(a, b):max(a, b)]):
        yield "one_and_another"  # «будет перерыв и реклама»: neither is the other

    if dash and subject is not None and told is not None and thought.predicate.lemma == "быть":
        ends = [at(subject.head), at(told.head)]
        if None not in ends and min(ends) > dash and not any(
                w[:1] in ",.;:!?…" for w in words[dash:min(ends)]) and any(
                t.part_of_speech == "noun" and "nominative" in _cases(t)
                for t in tokens[:dash]) and not any(w in {",", ".", ";"} for w in words[:dash]):
            yield "what_is_told_of"  # «атом — наименьшая неделимая частица»: it is of the atom
    for d in thought.dependencies:
        head = at(d.argument.head)
        if head is not None and d.argument.head.part_of_speech == "noun" and (
                head + 1 < len(tokens)) and tokens[
                head + 1].part_of_speech == "noun" and tokens[head].surface.islower() and any(
                    r.part_of_speech in {"adjective", "participle"}
                    and r.case in _cases(tokens[head + 1]) and r.case and _may_agree(
                        tokens[head + 1], tokens[head], {r.case})
                    for r in _readings(tokens[head])[:4]):
            yield "bare_describer"  # «из камня и старого | кирпича»
        for m in d.argument.postmodifiers:
            k = at(m) if m.part_of_speech != "mark" else None
            if None not in (head, k) and head < k and all("и" in words[i:k] for i in (
                    i for i, w in enumerate(words[:k])
                    if w == d.argument.head.surface.casefold())):
                yield "whose_it_is"  # «из камня и старого кирпича»: no stone of brick
        for m in d.argument.modifiers:
            k = at(m)
            own = [i for i, w in enumerate(words) if w == d.argument.head.surface.casefold()]
            if k is not None and own:  # said twice, a thing is the one its quality stands by
                head = next((i for i in own if i > k), own[0])
            if None not in (head, k) and head < k and {",", "и"} & {*words[head:k]}:
                yield "past_a_comma:describer"  # «цифра, стоящая справа»
            if m.part_of_speech == "adjective" and not _cases(m) and not any(
                    r.case for r in _readings(m)) and any(
                    "COMP" in r.grammemes for r in _readings(m)):
                yield "describer_form"  # «меньше снижается радиус» tells of no small one
    if subject is not None and (k := at(subject.head)) is not None and k + 2 < len(tokens) and (
            tokens[k + 1].part_of_speech == "preposition"
            and tokens[k + 2].part_of_speech == "noun"
            and tokens[k + 2].lemma == tokens[k].lemma):
        yield "one_to_another"  # «доверие друг к другу»: no friend does anything
    held = {at(d.argument.head) for d in thought.dependencies if d.role != "unread"}
    for d in thought.dependencies:
        last = re.findall(r"[\w-]+", d.argument.head.surface.casefold())[-1:]
        if d.role == "unread" and last and last[0] in words and (
                k := words.index(last[0]) + 1) in held and tokens[k].part_of_speech == "noun" and (
                any(r.part_of_speech in {"adjective", "pronoun"} and r.case in _cases(tokens[k])
                    and r.case for r in _readings(tokens[k - 1])[:3])) and " " in (
                        d.argument.head.surface):
            yield "bare_describer"  # «у этого | соседа»: the thing went elsewhere
    thing = roles.get("direct_object")
    form = _cases(thing.head) if thing is not None else set()
    for m in thing.modifiers if thing is not None else ():
        form = form & _cases(m) if m.part_of_speech in {"adjective", "participle"} else form
    if thing is not None and not thing.preposition and not thought.negated and (
            form == {"genitive"}) and (k := at(thing.head)):
        k -= 1
        while k > 0 and tokens[k].part_of_speech in {"adjective", "participle"}:
            k -= 1
        if tokens[k].part_of_speech == "noun" and any(
                d.argument.preposition and at(d.argument.head) == k for d in thought.dependencies):
            yield "whose_it_is"  # «на ступенях иерархической лестницы»
    if subject is not None and not subject.head.surface:
        taken = {w.casefold() for d in thought.dependencies if d.role != "unread" for x in (
            d.argument.head, *d.argument.modifiers, *d.argument.postmodifiers)
            for w in _WORDS.findall(x.surface)}
        for i, t in enumerate(tokens):
            behind = i - 1
            while behind >= 0 and tokens[behind].part_of_speech in {"adjective", "participle"}:
                behind -= 1
            if t.part_of_speech == "noun" and "nominative" in _cases(t) and (
                    t.surface.casefold() not in taken) and not (
                        behind >= 0 and tokens[behind].part_of_speech in {
                            "preposition", "noun", "number"}) and any(
                                r.case == "nominative" and r.number == dict(
                                    thought.predicate.features).get("number")
                                for r in _readings(t)):
                yield "doer_unread"  # «эту песню поют и наши соседи»: someone is named after all
    if subject is not None and ("elided", "true") in subject.head.features and any(
            w == "," and i and i + 2 < len(tokens) and (
                tokens[i + 1].part_of_speech == "participle" or tokens[i + 1].lemma == "который"
                or tokens[i + 2].lemma == "который")
            for i, w in enumerate(words)) and tokens[0].part_of_speech in {
                "noun", "adjective"} and (told := [
                    t for t in tokens[:3] if t.part_of_speech == "noun"]) and not {
                    w.casefold() for d in thought.dependencies
                    for w in _WORDS.findall(d.argument.head.surface)} & {
                    t.surface.casefold() for t in told}:
        # («главы семейств, принадлежавших …, назывались …», «книгу, которую нашёл, читал»)
        yield "doer_unread" if any("nominative" in _cases(t) for t in told) else "thing_unread"


def _by_standing(thought, tokens):
    """What stands right before the one who does, and right after a comparison."""
    yield from _by_order(thought, tokens)
    roles = _roles(thought)
    subject, told = roles.get("subject"), roles.get("predicate_complement")
    if subject is not None and ("elided", "true") not in subject.head.features:
        at = next((i for i, t in enumerate(tokens)
                   if t.surface.casefold() == subject.head.surface.casefold()), 0)
        before = at - 1
        while before >= 0 and (tokens[before].lemma in {"то", "же", "тот", "этот"} or tokens[
                before].part_of_speech in {"adjective", "participle"} and not any(
                    r.part_of_speech == "noun" for r in _readings(tokens[before])) and _may_agree(
                    subject.head, tokens[before], {"nominative", "accusative"})):
            before -= 1
        if subject.head.lemma == "это" and thought.predicate.lemma == "быть" and all(
                k and any(t.part_of_speech == "noun" for t in tokens[max(0, k - 2):k]) and not any(
                    t.surface in {",", ".", ":", ";"} for t in tokens[max(0, k - 2):k])
                for k, this in enumerate(tokens) if this.surface.casefold() == "это"):
            yield "what_is_told_of"  # «скорость — это …»: it is speed that is told of
        if before >= 0 and tokens[before].part_of_speech == "preposition":
            yield "in_its_place"  # «в то же время движется»: time does nothing here
        if before > 0 and thought.predicate.lemma != "быть" and tokens[before].surface in {
                "-", "–", "—"} and tokens[before - 1].part_of_speech == "noun":
            yield "one_of_two"  # «расстояние Омск — Томск составляет 900 км»
    if told is not None and ("degree", "comparative") in told.head.features and (
            "comparison" not in roles):
        at = next((i for i, t in enumerate(tokens)
                   if t.surface.casefold() == told.head.surface.casefold()), None)
        after = tokens[at + 1:at + 3] if at is not None else ()
        if after and after[0].part_of_speech == "conjunction":
            after = after[1:] if after[-1].part_of_speech == "adjective" else ()
        if after and after[0].part_of_speech in {"noun", "pronoun", "adjective", "number"}:
            yield "than_what"  # «меньше или равен длине пути»: the other side is lost


def _by_whole(thought, structure, start: int, beside=()):
    """What the line before and around the clause makes of the one who does."""
    from debilgi.config import thought_beliefs_enabled
    from debilgi.language.structured_utterance import _SUBORDINATE_MARKERS

    roles, tokens = _roles(thought), structure.tokens
    opens = _OPENING | set(_SUBORDINATE_MARKERS) | {"как"}
    words = [t.surface.casefold() for t in tokens]
    subject, told = roles.get("subject"), roles.get("predicate_complement")
    if thought.clause_kind == "question" and "content" not in roles and start > 1 and (
            words[start - 1] == ",") and tokens[start].lemma in {
                "кто", "где", "куда", "откуда", "какой", "который", "чей", "что"} and (
            "?" not in words or tokens[start - 2].lemma in {"тот", "то", "там", "туда"}):
        yield "tells_which"  # «те, кто хорошо описываются этим словом»
    asked = {w.surface.casefold() for d in thought.dependencies if d.role != "content"
             for w in (d.argument.head, *d.argument.modifiers) if w.lemma in _ASKING | {
                 "кто", "что", "какой", "как", "когда", "сколько"}}
    if thought.clause_kind == "question" and "?" not in words and any(
            w in asked and k and (words[k - 1] in {",", "вот"})
            and any(x[:1].isalnum() for x in words[:k - 1] or words[:k])
            for k, w in enumerate(words)):
        yield "tells_which"  # «так вот почему эти люди тонут», «показать, какой он»
    if any(a in {"того", "тем"} and "как" in words[k + 1:k + 3] and k and tokens[
            k - 1].part_of_speech in {"preposition", "adverb"} and "как" in asked
            for k, a in enumerate(words)):
        yield "opens_another"  # «после того, как …»
    if thought.clause_kind == "question" and "когда" in asked and "когда" in words[2:] and words[
            words.index("когда", 2) - 1] == ",":
        yield "opens_another"  # «ты зовёшь меня так, когда я говорю …?»
    done = thought.predicate.surface.casefold()
    if done in words and ":" in words[words.index(done):] and any(
            w in words[words.index(":", words.index(done)):] and w not in words[:words.index(
                ":", words.index(done))] for d in thought.dependencies
            if d.role not in _HEARD | {"direct_object", "predicate_complement"}
            for w in (d.argument.head.surface.casefold(),)):
        yield "who_says"  # «говорят: у меня на душе тоскливо»
    if subject is not None and thought.negated and "что" in asked and any(
            a == subject.head.surface.casefold() and b == "что"
            for a, b in zip(words, words[1:], strict=False)):
        yield "calls_out"  # «ты что, не играл?»
    if thought.clause_kind == "statement" and any(
            d.argument.head.lemma == "насколько" for d in thought.dependencies):
        yield "tells_which"  # «насколько знаю»
    if subject is not None and (
            subject.head.lemma == "я" and "ты" in words and done in words
            and "я" not in words[words.index("ты"):words.index(done)]
            and words.index("ты") < words.index(done)
            and dict(thought.predicate.features).get("person") != "first") and not any(
            t.part_of_speech == "verb" for t in tokens[words.index("ты"):words.index(done)]):
        yield "who_did"  # «ты, наверное, его не смотрел»
    if thought.clause_kind == "statement" and "либо" in words:
        yield "one_of_two"  # «либо ты троллишь, либо путаешь»
    if thought.clause_kind == "statement" and "если" in words and "condition" not in roles and (
            re.search(r"\bесли\b(?!\s+(?:что|честно|чё|че|чо)\b)", structure.text, re.I)):
        yield "said_under_a_condition"  # «если новый набрал больше, то он остаётся»
    if "action_complement" in roles and (
            w := roles["action_complement"].head.surface.casefold()) in words[1:] and words[
            words.index(w) - 1] in opens and words[words.index(w) - 1] != "что":
        yield "opens_another"  # «перед тем, как начать»
    if any(a == "или" and b in {"нет", "не"} for a, b in zip(words, words[1:], strict=False)) and (
            thought.clause_kind == "statement"):
        yield "asks"  # «остановится он или нет»
    if thought_beliefs_enabled() and thought.clause_kind == "statement" and start > 1 and any(
            words[k:k + 2] in ([",", "что"], [",", "чтобы"])
            for k in (start - 1, start - 2)) and not any(
            "content" in _roles(t) for t in beside):
        yield "opens_another"  # «есть мнение, что ты прав»
    for d in thought.dependencies:
        w = d.argument.head.surface.casefold()
        if d.role not in {"direct_object", "indirect_object", "predicate_complement"} or (
                d.argument.preposition or w not in words):
            continue
        k, own = words.index(w) - 1, {m.surface.casefold() for m in d.argument.modifiers}
        while k >= 0 and words[k] in own:
            k -= 1
        if k > 0 and words[k] == "как" and w not in asked and "как" not in asked:
            yield "likened"  # «охраняю как слиток золота»
    for d in thought.dependencies:
        w = d.argument.preposition and d.argument.head.surface.casefold()
        if not w or w not in words:
            continue
        k = words.index(w)
        while k > 0 and words[k] != d.argument.preposition.casefold():
            k -= 1
        if k > 1 and words[k - 1] == "как":
            yield "likened"  # «носится с ним как с писаной торбой»
        if any(o is not d and o.role == d.role and o.argument.preposition == d.argument.preposition
               and (m := o.argument.head.surface.casefold()) in words[:k] and "а" in words[
                   words.index(m):k] for o in thought.dependencies):
            yield "contrast"  # «у мужа нет, а у меня да»
    if "action_complement" in roles and (
            w := roles["action_complement"].head.surface.casefold()) in words[1:] and (
            tokens[k := words.index(w) - 1].part_of_speech == "noun") and k and tokens[
                k - 1].part_of_speech == "preposition" and (
                thought.predicate.surface.casefold() in words[k:]):
        yield "whose_it_is"  # «после слова смотреть»
    if subject is None or ("elided", "true") in subject.head.features or (
            subject.head.surface.casefold() not in words):
        return
    i, doing = words.index(subject.head.surface.casefold()), thought.predicate.surface.casefold()
    opens = _OPENING | set(_SUBORDINATE_MARKERS)
    if i and words[i - 1] in opens and doing in words[i:]:
        done = [k for k, t in enumerate(tokens) if k > i and any(
            r.part_of_speech == "verb" and r.tense for r in _readings(t)[:1])]
        if done and words.index(doing, i) > done[0] and any(
                t.part_of_speech in {"noun", "pronoun"} and "nominative" in _cases(t)
                for t in tokens[:i - 1]):
            yield "another_did"  # «он, когда узнал, что я шил, испугался»
    if told is not None and words[i + 1:i + 3] == [":", told.head.surface.casefold()] and (
            not any(r.part_of_speech == "noun" and r.is_known for r in _readings(told.head))):
        yield "who_says"  # «Критик: зачётно»


def _by_place(thought, tokens):
    """What stands where: a preposition stands before its own thing, and a thing right after
    another one is that one's."""
    surfaces = [t.surface.casefold() for t in tokens]
    for d in thought.dependencies:
        a = d.argument
        if d.role in _HEARD or a.head.part_of_speech == "clause" or (
                "elided", "true") in a.head.features or a.head.lemma in _TALKERS:
            continue
        if a.preposition is None or a.head.surface.casefold() not in surfaces:
            continue
        own = {w.surface.casefold() for w in a.modifiers}
        at = surfaces.index(a.head.surface.casefold())
        before = at - 1
        while before >= 0 and (surfaces[before] in own or tokens[before].part_of_speech in {
                "adjective", "participle", "number", "particle", "adverb"}):
            before -= 1
        if before < 0 or tokens[before].part_of_speech != "preposition" and (
                surfaces[before] != a.preposition.casefold()):
            if surfaces.count(a.head.surface.casefold()) == 1 and (
                    before < 0 or surfaces[before] not in {"и", "или", ","}):
                yield "torn_preposition"  # «во сколько тебе обходится»
        after = surfaces[at + 1] if at + 1 < len(surfaces) else None
        if a.head.surface.casefold() in {"его", "её", "ее", "их"} and at + 1 < len(tokens) and (
                tokens[at + 1].part_of_speech in {"noun", "adjective", "participle"}):
            yield "torn"  # «по его личному приказу»
        for name in ("predicate_complement", "direct_object", "subject"):
            b = _roles(thought).get(name)
            if b is None or b.preposition or after not in {
                    w.surface.casefold() for w in (b.head, *b.modifiers)}:
                continue
            if name == "predicate_complement" and b.head.part_of_speech in {
                    "adjective", "participle"} and any(
                    x.part_of_speech == "noun" and x.is_known and x.case == "genitive"
                    for x in _readings(b.head)):
                yield "whose_it_is"  # «из Лиги Добра», «в качестве статиста»
            if after == b.head.surface.casefold() and any(
                    x.part_of_speech == "adjective" for x in _readings(a.head)[:4]) and (
                    _cases(a.head) & _cases(b.head)) and _may_agree(b.head, a.head, _cases(b.head)):
                yield "bare_describer"  # «на плохую Ивановскую концовку»


_WISHED = frozenset({"пусть", "пускай", "чтоб", "чтобы"})
_ASKING = frozenset({"где", "куда", "откуда", "который", "чей", "почему", "зачем"})


def _by_joining(thought, near):
    """Small words that turn what is told into something else than told."""
    words = [t.surface.casefold() for t in near]
    if thought.clause_kind != "question" and set(words) & _WISHED:
        yield "wished"  # «пусть другая смена подогревает»
    if thought.clause_kind == "statement" and "ли" in words and not {"content"} & set(
            _roles(thought)):
        yield "asks"  # «видите ли»
    if thought.clause_kind == "statement" and any(
            t.lemma in _ASKING for t in near[1:]):
        yield "tells_which"  # «дом там, где ты»
    if thought.predicate.lemma == "быть" and "чем" in words:
        yield "likened"  # «лучше замок, чем сарай»
    if any(a in {"что", "че", "чё", "чо"} and b == "за" for a, b in zip(
            words, words[1:], strict=False)) and not re.search(
                r"\bчто за (?:меня|тебя|него|неё|нее|нас|вас|них)\b", " ".join(words)):
        yield "what_sort"  # «что за бред вы несёте»


def _clause_of(thought, structure, word):
    tokens = structure.tokens
    roles = _roles(thought)
    told = roles.get("predicate_complement") or roles.get("subject")
    named = told.head.surface.casefold() if told is not None else None
    for clause in structure.clauses:
        said = {t.surface.casefold() for t in tokens[clause.token_start:clause.token_end]}
        if word in said or thought.predicate.lemma == "быть" and named in said:
            return clause
    return None


def _by_line(thought, structure, clause, among_others: bool, beside, names=frozenset()):
    start = clause.token_start
    if start and structure.tokens[start - 1].lemma in {"и", "или"}:
        # «пенсию МВД и армии подняли»: what «and» joins to the clause with no doing of its own
        behind = start - 1
        while behind and structure.tokens[behind - 1].surface not in _BREAKS | {".", "!", "?"}:
            behind -= 1
        if not any(t.part_of_speech == "verb" for t in structure.tokens[behind:start]):
            start = behind
    end = clause.token_end
    if start < end < len(structure.tokens) and structure.tokens[end].lemma == "и":
        # «про маму и старшую сестру»: the second of two things, cut off from the first
        after = next((i for i in range(end + 1, len(structure.tokens)) if structure.tokens[
            i].surface in _BREAKS | {".", "!", "?"}), len(structure.tokens))
        beyond = structure.tokens[end + 1:after]
        if beyond and not any(t.part_of_speech == "verb" or t.semantic_role == "predicate"
                              for t in beyond) and beyond[-1].part_of_speech == "noun" and (
                _cases(beyond[-1]) & _cases(structure.tokens[end - 1])):
            end = after
    tokens = structure.tokens[start:end]
    held = set()
    every = (thought, *beside)
    for word in (*(t.predicate for t in every), *(
            w for t in every for d in t.dependencies for w in (
            d.argument.head, *d.argument.modifiers, *d.argument.postmodifiers))):
        held |= {w.casefold() for w in _WORDS.findall(word.surface)}
        held.add(word.lemma.casefold())
    # only what stands beside its words, not past a comma from all of them
    pieces, piece = [], []
    for t in tokens:
        if t.surface in _BREAKS:
            pieces.append(piece)
            piece = []
        else:
            piece.append(t)
    pieces_of = [*pieces, piece]
    for behind, what, thing in zip(tokens, tokens[1:], tokens[2:], strict=False):
        if behind.part_of_speech == "preposition" and all(
                r.is_known and r.case and r.part_of_speech in {"adjective", "participle"}
                and "Apro" not in r.grammemes for r in _readings(what)) and all(
                r.is_known and r.part_of_speech == "noun" for r in _readings(thing)) and not (
                _may_agree(thing, what, _cases(thing))):
            yield "disagree"  # «с перебитым хребтами»
    said_here = {t.surface.casefold() for t in tokens}
    # (what stands past a comma and is kept unread speaks for itself)
    heads = [d.argument.head for d in thought.dependencies if not (
        d.role == "unread" and d.argument.head.surface.startswith(","))]
    own = {w.casefold() for w in _WORDS.findall(" ".join((thought.predicate.surface, *(
        h.surface for h in heads if h.lemma not in _TALKERS
        or thought.predicate.surface.casefold() not in said_here))))}
    near = [t for piece in (*pieces, piece) if any(t.surface.casefold() in own for t in piece)
            for t in piece]
    for t in near:
        parts = {w.casefold() for w in _WORDS.findall(t.surface)}
        if (t.surface.casefold() in held or t.lemma in held or parts and parts <= held
                or t.lemma in _TALKERS
                or t.lemma in {"быть", "это", "этот", "сам", "весь"}
                or thought.predicate.lemma == "быть" and any(
                    r.lemma == "быть" for r in _readings(t))):  # «были» is no tale here
            continue
        if t.part_of_speech in {"noun", "pronoun", "number", "adjective", "participle", "verb",
                                "gerund"} and t.semantic_role not in {
                                    "vocative", "pragmatic_marker", "function_word"}:
            yield f"left:{t.surface}"
    yield from _by_joining(thought, near)
    roles = _roles(thought)
    opening = [t for before, t in zip(near, near[1:], strict=False) if t.lemma in _OPENING
               # («так что» goes on, «потому что» tells what is so too)
               and not (t.lemma == "что" and before.surface.casefold() in {"так", "потому"})]
    if opening and not {"content", "condition"} & set(
            roles) and thought.clause_kind == "statement" and not any(
            t.surface.casefold() == "что" for t in (roles[r].head for r in roles)):
        yield "opens_another"
    yield from _by_place(thought, tokens)
    yield from _by_build(thought, tokens, every, names)
    yield from _by_whole(thought, structure, start, beside)
    yield from _by_saying(thought, tokens, structure, start, names)
    if any(d.argument.preposition == "между" for d in thought.dependencies) and any(
            t.lemma == "и" for t in structure.tokens):
        yield "one_between"
    before = None
    aside = {w.casefold() for d in thought.dependencies if d.role == "unread"
             for w in _WORDS.findall(d.argument.head.surface)}
    low = {r: roles[r].head.surface.casefold() for r in (
        "subject", "direct_object", "indirect_object")
           if r in roles and not roles[r].preposition}
    for t in tokens:
        if t.surface.casefold() in aside:
            before = None
        elif t.part_of_speech == "preposition" or DEFAULT_MORPHOLOGY.expected_cases(t.surface):
            before = t
        elif t.surface.casefold() in low.values() and before is not None:
            yield "behind_preposition"
        elif t.part_of_speech not in {"adjective", "participle", "number"}:
            before = None
    own_piece = next(((i, piece) for i, piece in enumerate(pieces_of) if piece and (
        thought.predicate.surface.casefold() or None) in {
            t.surface.casefold() for t in piece}), None)
    if own_piece is not None and "content" not in roles:
        i, piece = own_piece
        first = next((t for t in piece if t.part_of_speech != "particle"), piece[0])
        before = pieces_of[i - 1] if i else structure.tokens[:start] if (
            start and structure.tokens[start - 1].surface == ",") and not any(
                t.part_of_speech == "verb" for t in structure.tokens[:start]) else ()
        if first.surface.casefold() == "чтобы" or first.surface.casefold() == "что" and not (
                re.search(r"(?<!\bне )\bпотому,?\s+что\b", structure.text.casefold())) and any(
                t.surface[:1].isalnum() and t.part_of_speech not in {
                    "interjection", "particle", "conjunction"} for t in before):
            yield "opens_another"  # «не уверена, что …», «недовольны тем, что …»
        elif i and thought.clause_kind == "question" and "?" not in structure.text and (
                first.lemma in {"где", "когда", "кто", "какой", "который", "куда", "откуда",
                                "как", "почему", "зачем", "чей"}):
            yield "tells_which"  # «документ, где стоит ввоз»
    if thought.predicate.lemma == "быть" and thought.clause_kind == "statement" and any(
            t.surface.casefold() == "как" for t in near) and not any(
            t.lemma == "быть" for t in tokens):
        yield "likened"  # «как и Грузия с Азербайджаном» tells of something else
    thing = roles.get("direct_object")
    if thing is not None and thing.head.lemma == "это" and not thing.preposition and (
            (roles["action_complement"].head if "action_complement" in roles
             else thought.predicate).lemma.endswith("ся")):
        yield "nothing_done_to"  # «слой будет сжиматься, это как?»
    if thing is not None and "genitive" in _cases(thing.head) and not thing.preposition and (
            "count" not in dict(thing.head.features)) and not any(
            m.part_of_speech == "number" for m in thing.modifiers):
        behind = None
        for t in tokens:
            if t.surface.casefold() == thing.head.surface.casefold():
                break
            if t.part_of_speech not in {"adjective", "participle"} and t.lemma not in {
                    "этот", "это"}:
                behind = t
        if behind is not None and behind.part_of_speech == "noun" and (
                "accusative" not in _cases(thing.head) or _borne(thought.predicate, thing)
                or any(behind.surface.casefold() in d.argument.head.surface.casefold().split()
                       for d in thought.dependencies if d.role == "unread")):
            yield "whose_it_is"  # «режиссёр этих фильмов», «упоминание этого персонажа»
    yield from _by_standing(thought, structure.tokens)
    doing_said = thought.predicate.surface.casefold()
    said_whole = structure.text.casefold().replace("ё", "е")
    for role in ("subject", "direct_object", "indirect_object"):
        a = roles.get(role)
        if a is not None and a.head.part_of_speech == "noun" and a.head.surface.isalpha() and (
                ("elided", "true") not in a.head.features and a.head.surface.casefold().replace(
                    "ё", "е") not in said_whole and a.head.surface.casefold() not in {
                        w for t in every for d in t.dependencies if d.role == "unread"
                        for w in d.argument.head.surface.casefold().split()}):
            yield "not_said"  # «поняшку» is no «понюшку»
    if thought.predicate.lemma != "быть" and doing_said and not {
            w.casefold() for w in _WORDS.findall(doing_said)} <= {
                w for t in tokens for w in (t.surface.casefold(), *(
                    x.casefold() for x in _WORDS.findall(t.surface)))}:
        yield "doing_not_said"  # «помоему» is no «помоем»
    apart = {w.casefold() for d in thought.dependencies if d.role == "unread"
             for w in _WORDS.findall(d.argument.head.surface)}
    heads = {role: {t_role.head.surface.casefold() for other in every for name, t_role in (
        _roles(other).items()) if name == role} for role in ("subject", "direct_object")}
    for left, joins, right in zip(tokens, tokens[1:], tokens[2:], strict=False):
        if joins.lemma not in {"и", "или"}:
            continue
        for role, a in roles.items():
            if right.surface.casefold() != a.head.surface.casefold():
                continue
            if left.surface.casefold() in apart or left.part_of_speech == "noun" and (
                    role in heads and left.surface.casefold() not in heads[role]
                    and left.surface.casefold() not in {
                        w.surface.casefold() for w in (*a.modifiers, *a.postmodifiers)}):
                yield "joined_to_else"  # «про Флэша и Стрелу», «пенсию МВД и армии подняли»
    denied = [after for t, after in zip(tokens, tokens[1:], strict=False)
              if t.surface.casefold() in {"не", "ни"}]
    done = {thought.predicate.surface.casefold(), *(
        a.head.surface.casefold() for name, a in roles.items()
        if name in {"action_complement", "predicate_complement"})}
    from debilgi.config import own_word_enabled

    rest = [a for name, a in roles.items() if name != "subject"]
    if own_word_enabled() and thought.predicate.lemma == "быть" and len(rest) == 1 and (
            rest[0].preposition):
        done.add(rest[0].preposition.casefold())  # «Рекс не из Москвы»: all that is told of him
    if thought.negated and denied and not any(
            t.surface.casefold() in done or t.lemma in {"быть", "очень", "совсем"}
            or t.lemma == "так" and thought.predicate.lemma == "быть" for t in denied):
        yield "another_denied"  # «тем не менее поставили», «не там хожу»
    if thought.negated and any(t.surface.casefold() == "не" and after.lemma in {
            "весь", "каждый", "всякий", "всегда"} for t, after in zip(
                tokens, tokens[1:], strict=False)):
        yield "not_all"  # «не все являются» is not «все не являются»
    if any(t.lemma == "что" and after.surface == "," and "что" in {
            a.head.lemma for a in roles.values()} for t, after in zip(
                tokens, tokens[1:], strict=False)):
        yield "calls_out"  # «Че, мерещится уже?»
    subject = roles.get("subject")
    if subject is None:
        return
    from debilgi.language.tokenizer import normalize_chat_token

    if not _in_capitals(subject.head, structure.text) and (any(  # («СССР»)
            t.surface.casefold() == subject.head.surface.casefold() and normalize_chat_token(
            t.surface).kind == "elongation" for t in tokens) or any(
            subject.head.lemma == n.canonical and n.kind == "elongation"
            for n in map(normalize_chat_token, (t.surface for t in tokens)))):
        yield "a_drawn_out_sound"  # «эммм»
    if subject.head.lemma == "что" and dict(thought.predicate.features).get(
            "tense") == "past" and dict(thought.predicate.features).get(
            "gender", "neuter") != "neuter":
        yield "joins_only"  # «ну умерла и что?»
    for n, (before, after) in enumerate(zip(tokens, tokens[1:], strict=False), 2):
        for role in ("subject", "direct_object", "indirect_object"):
            a = roles.get(role)
            if a is None or a.preposition:
                continue
            if role == "subject" and before.surface.casefold() == a.head.surface.casefold() and (
                    after.part_of_speech == "adjective" and a.head.part_of_speech == "noun"
                    and thought.predicate.lemma == "быть") and any(
                    x.part_of_speech == "adjective" and x.is_known for x in _readings(a.head)[:2]) and (
                    any(t.part_of_speech == "noun" for t in tokens[n:n + 2])):
                # (in «Дорога мокрая» there is nothing for them to be of)
                yield "torn"  # «эти жаркие июльские деньки»
            if before.surface.casefold() == a.head.surface.casefold() and (
                    after.part_of_speech == "noun") and _readings(a.head)[:1] and (
                    _readings(a.head)[0].part_of_speech == "adjective"
                    and _readings(a.head)[0].is_known):
                yield "torn"  # «любой рукой»
            if role == "subject" and _strange(a.head) and (
                    after.surface.casefold() == a.head.surface.casefold()) and (
                    before.part_of_speech == "noun") and before.surface.casefold() not in {
                        m.surface.casefold() for m in a.modifiers}:
                yield "whose_it_is"  # «стая кракозябликов», not «Генри Кавендиш»
        if thing is not None and before.surface.casefold() == thing.head.surface.casefold() in {
                "их", "его", "её", "ее"} and (after.part_of_speech in {"noun", "adjective"}):
            yield "whose_it_is"  # «их полномочия отдали»
    alone = re.match(r"\s*([^\W\d_]+)\s*,", structure.text)
    if alone and ("elided", "true") in subject.head.features and any(
            roles[r].head.surface.casefold() == alone[1].casefold()
            for r in ("direct_object", "action_complement", "indirect_object") if r in roles):
        yield "said_before_it"  # «не, спать хочу», «соль, купил вчера»
    inside = own_piece[1] if own_piece is not None else None
    if inside is not None and "content" not in roles and (
            subject.head.surface.casefold() in said_here):
        spoken = {t.surface.casefold() for t in inside}
        for role in ("subject", "direct_object", "indirect_object", "predicate_complement",
                     "action_complement"):
            a = roles.get(role)
            if role == "subject" and a is not None and a.head.lemma in _TALKERS and dict(
                    thought.predicate.features).get("person"):
                continue  # «я педагог, работаю в школе»: the form of the doing tells who
            if a is not None and a.head.surface.casefold() in said_here and (
                    a.head.surface.casefold() not in spoken) and not any(
                        e.startswith(TOLD_TOGETHER) for e in thought.evidence):
                yield f"past_a_comma:{role}"  # «не соблюдались нормы, непорядок»
    told = roles.get("predicate_complement")
    if told is not None and _named(told.head) and _named(subject.head) and not (
            _small_word(structure.text, told.head)) and not any(
            m.lemma in _EVERY for m in subject.modifiers) and any(
            t.surface.casefold() == subject.head.surface.casefold()
            and after.surface.casefold() == told.head.surface.casefold()
            for t, after in zip(tokens, tokens[1:], strict=False)) and not (
                _small_beside_a_name(structure.text, subject.head, told.head.surface)):
        yield "one_name"  # «был Альберт Эйнштейн»
    if thing is None and "action_complement" in roles and _twin(subject) and _takes(
            roles["action_complement"].head):
        yield "doer_may_be_the_thing"  # «факт отрицать не стоит»
    if thing is not None and thing.head.lemma == "что" and _twin(subject) and dict(
            thought.predicate.features).get("number") == "plural" and not (
            # («Что поглощают растения?»: right after «что» stands what is done, and then who does)
            thought.clause_kind == "question" and dict(thought.predicate.features).get(
                "tense") != "past" and re.match(
                rf"\W*что\s+{re.escape(thought.predicate.surface)}\s+(?:\S+\s+){{0,3}}"
                rf"{re.escape(subject.head.surface)}\W*$", structure.text, re.IGNORECASE)):
        yield "which_is_which"  # «а что ключи уже отменили?»
    if thing is not None and thing.head.lemma in {"это", "этот"} and any(
            t.surface.casefold() == thing.head.surface.casefold()
            and after.surface.casefold() == subject.head.surface.casefold()
            for plain in [[t for t in tokens if t.part_of_speech != "particle"
                           and t.surface.casefold() not in {"лишь", "просто", "всего"}]]
            for t, after in zip(plain, plain[1:], strict=False)):
        yield "points"  # «это он пишет»
    if thought.predicate.lemma == "быть" and "predicate_complement" not in roles and any(
            t.surface.casefold() not in held | {
                d.argument.head.surface.casefold() for d in thought.dependencies} and any(
                "COMP" in r.grammemes for r in _readings(t)[:3]) for t in near):
        yield "nothing_told"  # «приоритет у них ниже»
    if "action_complement" in roles and _twin(subject):
        acted_on = roles["action_complement"].head.surface.casefold()
        after = [t.surface.casefold() for t in tokens]
        if acted_on in after and subject.head.surface.casefold() in after[
                after.index(acted_on) + 1:]:
            yield "doer_may_be_the_thing"  # «успел глянуть второй сезон»
    if thought.predicate.lemma == "быть" and dict(thought.predicate.features).get(
            "tense") == "future" and told is not None and told.head.part_of_speech == "noun" and (
            "action_complement" not in roles and (
                "instrumental" not in _cases(told.head) or "nominative" in _cases(told.head))
            and ("elided", "true") in subject.head.features):
        yield "nothing_said_of_it"  # «чай будете?»: what they will do with it is left out
    if thought.predicate.lemma == "быть" and set(roles) <= (
            {"subject", "manner"} if dict(thought.predicate.features).get("tense") == "future"
            else {"subject"}) and (
            thought.clause_kind == "statement") and (("elided", "true") in subject.head.features
            or subject.head.lemma in _TALKERS):
        yield "nothing_told"  # «не буду» leaves out what
    if thought.predicate.lemma == "быть" and "unread" in roles and not {
            "predicate_complement", "location", "time"} & set(roles):
        yield "nothing_told"  # what they are is the part not read
    if ("elided", "true") in subject.head.features and subject.head.lemma == "ты" and (
            thought.negated and thought.clause_kind == "statement"
            and dict(thought.predicate.features).get("tense") == "future"):
        yield "said_of_anyone"  # «сам себя не похвалишь»
    past = dict(thought.predicate.features).get("tense") == "past"
    if ("elided", "true") in subject.head.features and past and {
            dict(t.predicate.features).get("gender") for t in every
            if dict(t.predicate.features).get("tense") == "past" and (
                "subject" in _roles(t) and _roles(t)["subject"].head.lemma == subject.head.lemma)
            } >= {"masculine", "feminine"}:
        yield "who_did"  # «снял, но не дала»
    if subject.head.lemma in {"я", "ты"} and past and subject.head.lemma not in {
            t.surface.casefold() for t in tokens} and {
            dict(t.predicate.features).get("gender") for t in every
            if dict(t.predicate.features).get("tense") == "past" and "subject" in _roles(t)
            and _roles(t)["subject"].head.lemma == subject.head.lemma
            } >= {"masculine", "feminine"}:
        yield "who_did"  # «я спросил, а сестра не ответила»: no one is both
    if subject.head.lemma in {"я", "ты"} and thought.predicate.lemma != "быть" and any(
            d.role in {"direct_object", "indirect_object"} and not d.argument.preposition
            and d.argument.head.lemma == subject.head.lemma for d in thought.dependencies):
        yield "who_did"  # «мне кажусь странным»: to oneself is «себе»
    unnamed = ("elided", "true") in subject.head.features or subject.head.lemma in {
        "я", "ты"} and not any(t.surface.casefold() in {"я", "ты"} for t in tokens)
    if unnamed and past and (
            among_others or "unread" in roles or thought.predicate.lemma == "быть"):
        yield "who_did"  # another line may name them
    for d in thought.dependencies:
        if d.role == "unread" and not d.argument.head.surface.startswith(",") and any(
                {r.case for r in DEFAULT_MORPHOLOGY.parse_word(w.casefold())} == {"nominative"}
                for w in _WORDS.findall(d.argument.head.surface)):
            yield "doer_unread"
        if d.role == "unread" and sum(any(r.part_of_speech == "pronoun" for r in (
                DEFAULT_MORPHOLOGY.parse_word(w.casefold())[:1])) for w in _WORDS.findall(
                d.argument.head.surface)) > 1:
            yield "more_unread"
    where = {t.surface.casefold(): i for i, t in reversed(list(enumerate(tokens)))}
    doing = where.get(thought.predicate.surface.casefold())
    at = min((i for i, t in enumerate(tokens) if (
        t.surface.casefold() == subject.head.surface.casefold())),
        key=lambda i: abs(i - (doing or 0)), default=None)  # «я мужик - я стесняюсь»
    if subject.head.lemma in _TALKERS and dict(thought.predicate.features).get("person"):
        at = None
    other = doing
    if thought.predicate_class == "copular" and "predicate_complement" in roles:
        other = where.get(roles["predicate_complement"].head.surface.casefold())
    elif other is None:  # nothing is said to be done: what is told of it stands beside it
        other = next((where[w] for d in thought.dependencies if d.role != "subject" and (
            w := d.argument.head.surface.casefold()) in where), None)
    if at is not None and other is not None:
        between = [t.surface for t, after in zip(
            tokens[min(at, other):max(at, other)], tokens[min(at, other) + 1:], strict=False)
            if t.surface in {",", "-", "–", "—"} and after.part_of_speech != "conjunction"]
        if len(between) % 2 and not (
                thought.predicate_class == "copular" and "," not in between) and not any(
                e.startswith(TOLD_TOGETHER) for e in thought.evidence):
            yield "cut_off"
    thing = roles.get("direct_object")
    if thing is not None and at is not None and doing is not None and doing < at and _twin(
            subject) and _twin(thing) and not thing.preposition and _agree(
            thing, thought.predicate) and not _named_doer(subject, thing, names):
        yield "which_is_which"
    from debilgi.config import thought_loose_enabled

    if thing is not None and None not in {at, doing} and at < doing and thought_loose_enabled() and (
            _one_form(subject) and _one_form(thing)) and _agree(
            thing, thought.predicate) and not _named_doer(subject, thing, names) and (
            thing.head.surface.casefold() in {t.surface.casefold() for t in tokens
                                              if t.index < doing}):
        yield "which_is_which"  # «мать дочь любит»: either may be the one
    features = dict(thought.predicate.features)
    acted = roles.get("action_complement")
    if (thing is not None and thing.head.lemma not in _ASKED and not thing.preposition
            and "instrumental" not in _cases(thing.head)
            and _takes(acted.head if acted is not None else thought.predicate) is False
            and not _borne(acted.head if acted is not None else thought.predicate, thing)
            # («едет 60 километров»: how much of the doing there was)
            and not any(m.part_of_speech == "number" for m in thing.modifiers)
            # («стоит 5000 тенге»: its form tells no case, and it is so many of them)
            and not {"count", "indeclinable"} <= set(dict(thing.head.features))
            and any(thing.head.surface.casefold() in {t.surface.casefold() for t in piece} and (
                (acted.head if acted is not None else thought.predicate).surface.casefold() in {
                    t.surface.casefold() for t in piece}) for piece in (*pieces, piece))):
        yield "nothing_done_to"  # «живёт Оли»; past a comma it is another thing said
    complement = roles.get("predicate_complement")
    if complement is not None and complement.head.surface.casefold() not in where and (
            complement.head.part_of_speech != "thought" and not among_others):
        yield "cut_off"
    if (thing is None and (thought.predicate.lemma != "быть") and _twin(subject) and _takes(
            acted.head if acted is not None else thought.predicate) and at is not None and (
            doing is not None and doing < at or features.get("number") == "plural"
            and not (features.get("tense") != "past" and seldom_of_a_thing(
                thought.predicate.lemma)))):
        yield "doer_may_be_the_thing"  # «книги читали», «не понял смысл», «использовать порох»
