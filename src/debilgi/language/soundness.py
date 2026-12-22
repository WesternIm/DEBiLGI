"""(``DEBILGI_THOUGHT_PARTS``) A thought is held against the whole clause it was read from. What a
word's form cannot be, a word that no place was found for, a thing that may as well be what is
done to: each is a sign that the line says something else, and such a thought is not kept. Better
silent than wrong: what is not understood is not remembered."""

from __future__ import annotations

import re
from dataclasses import replace

from debilgi.language.morphology import DEFAULT_MORPHOLOGY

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
_WORDS = re.compile(r"[^\W_]+(?:-[^\W_]+)*")


def sound(thoughts, text: str) -> tuple:
    """Those thoughts of a line that nothing in it speaks against."""
    thoughts = tuple(settled(t) for t in thoughts)
    return tuple(t for t in thoughts if not doubts(t, text, thoughts))


def settled(thought):
    """«Это была змейка»: with nothing done, what stands in the form of who does is what the one
    named is said to be, never what was done to."""
    if thought.predicate.lemma != "быть" or "predicate_complement" in _roles(thought):
        return thought
    return replace(thought, dependencies=tuple(
        replace(d, role="predicate_complement") if d.role == "direct_object" and (
            not d.argument.preposition and "nominative" in _cases(d.argument.head))
        and d.argument.head.lemma not in _ASKED else d for d in thought.dependencies))


def doubts(thought, text: str, beside=()) -> tuple[str, ...]:
    """Why a thought read from a line, with those read ``beside`` it, may not be what it says."""
    from debilgi.language.structured_utterance import analyze_structured_utterance
    from debilgi.language.time_spans import without_time
    from debilgi.language.unread_parts import sentences_of, without_marks

    found = [*_by_form(thought), *_by_doing(thought), *_by_who(thought), *_by_words(
        thought, _written_as_names(text))]
    sentences = sentences_of(text)
    word = thought.predicate.surface.casefold()
    for sentence in sentences:
        plain = without_marks(sentence)[0]
        told = without_time(plain)
        structure = analyze_structured_utterance(told[0] if told else plain)
        clause = _clause_of(thought, structure, word)
        if clause is not None:
            found += _by_line(thought, structure, clause, len(sentences) > 1, beside)
            break
    return tuple(dict.fromkeys(found))


def _readings(word):
    return DEFAULT_MORPHOLOGY.parse_word(word.surface.casefold())


def _cases(word) -> set:
    return {r.case for r in _readings(word) if r.part_of_speech in _NOMINAL and r.case}


def _fixed(word) -> bool:
    """One form for every case («метро», «меню»): it shows no place of its own."""
    return word.part_of_speech == "noun" and any("Fixd" in r.grammemes for r in _readings(word)[:1])


def _named(word) -> bool:
    return any(r.grammemes & _NAMES for r in _readings(word))


def _twin(argument) -> bool:
    """A thing whose form for who does is its form for what is done to."""
    return argument.head.part_of_speech == "noun" and {"nominative", "accusative"} <= _cases(
        argument.head) and dict(argument.head.features).get("animacy") != "animate"


def _roles(thought) -> dict:
    return {d.role: d.argument for d in thought.dependencies}


def _by_form(thought):
    for d in thought.dependencies:
        head, argument = d.argument.head, d.argument
        if d.role in _HEARD or head.part_of_speech == "clause" or head.lemma in _ASKED:
            continue
        cases = _cases(head)
        needed = _FORMS.get(d.role)
        guessed = _readings(head)
        if needed and guessed and not any(r.is_known for r in guessed) and any(
                r.part_of_speech == "verb" and r.tense for r in guessed) and (
                head.surface.islower()):
            yield "may_be_a_doing"  # «протестили»: a new word that looks as much like a verb
        counted = "count" in dict(head.features) or any(
            m.part_of_speech == "number" for m in argument.modifiers)
        kinds = {"noun", "pronoun"} | (
            {"adjective", "participle"} if d.role == "predicate_complement" else set())
        short = d.role == "predicate_complement" and any(
            r.part_of_speech in {"adjective", "participle"} and not r.case and r.is_known
            for r in _readings(head))  # «рад», «прав»: a short form has no case
        if (needed and not argument.preposition and not short and head.part_of_speech in kinds
                and head.surface.isalpha() and (
                    head.lemma not in _TALKERS or head.lemma == "свой")):
            # («работает врачом»: the reader keeps what one is or does with in the same place)
            with_it = d.role == "direct_object" and "instrumental" in cases and (
                _takes(thought.predicate) is not True or thought.predicate.lemma == "быть")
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
            if word.part_of_speech in {"adjective", "participle"} and own and fits and (
                    not own & fits) and not counted:
                yield "describer_form"
        for word in argument.modifiers:
            if word.part_of_speech in {"adjective", "participle"} and not counted:
                if head.lemma in {"я", "ты", "мы", "вы"} and word.lemma not in {"сам", "весь"}:
                    yield "describes_no_one"  # «первый и последний раз я …»
                elif head.part_of_speech == "noun" and head.surface.isalpha() and not (
                        _may_agree(head, word)):
                    yield "describer_form"  # «Коломойский деньги»
        for word in argument.postmodifiers:
            if word.part_of_speech == "mark" and word.surface.islower() and any(
                    r.is_known for r in _readings(word)):
                yield "word_for_a_mark"
            if word.part_of_speech != "noun" or not word.surface.isalpha():
                continue
            own = _cases(word)
            if own and "genitive" not in own and not own & cases and not _named(word):
                yield "owner_form"


_SPANS = frozenset({"раз", "год", "лето", "минута", "час", "день", "неделя", "месяц", "секунда"})


def _by_who(thought):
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
    if not subject.head.surface.isupper() and len(subject.head.surface) < 3 and any(
            "Abbr" in r.grammemes for r in _readings(subject.head)[:1]):
        yield "shortened"  # «мб лежал в подвале»
    if subject.head.lemma in _SPANS and any(
            m.part_of_speech == "number" or m.lemma in {"миллион", "тысяча"}
            for m in (*subject.modifiers, subject.head)) or (
            subject.head.lemma in {"миллион", "тысяча"} and any(
                m.lemma in _SPANS for m in subject.postmodifiers)):
        yield "how_often"  # «миллион раз уже видел»
    if any(m.part_of_speech in {"number", "preposition"} or m.part_of_speech == "pronoun"
           and "nominative" not in _cases(m) and m.lemma not in {"который"}
           or m.part_of_speech == "mark" and len(m.surface.split()) > 1 and any(
               x.part_of_speech == "pronoun" or "Apro" in x.grammemes
               for x in DEFAULT_MORPHOLOGY.parse_word(m.surface.casefold().split()[-1])[:1])
           for m in subject.postmodifiers):
        yield "more_than_one_said"  # «друг до этого 3 года её»


def _strange(word) -> bool:
    """A word no dictionary knows and that is not written as a name."""
    if word.part_of_speech in {"mark", "clause", "number"} or not word.surface.isalpha() or (
            not word.surface.islower()):
        return False
    return not any(r.is_known for r in _readings(word))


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
        if any(_strange(w) and w.surface.casefold() not in names
               for w in (*argument.modifiers, *argument.postmodifiers)) or (
                _strange(head) and head.surface.casefold() not in names
                and not argument.preposition and d.role not in {
                    "subject", "direct_object", "predicate_complement"}):
            yield f"strange:{d.role}"
        if d.role == "indirect_object" and not argument.preposition and (
                head.part_of_speech == "noun") and not _named(head) and not (
                (first := _readings(head)[:1]) and first[0].case == "dative"):
            yield "to_whom"  # «дружище», «фигасе»: whatever else it is, it is nobody's gain
        if argument.preposition and _readings(head)[:1] and "Anum" in _readings(
                head)[0].grammemes:
            yield "bare_describer"  # «на первое (время)»
    if thought.clause_kind == "statement" and any(
            d.argument.head.lemma in {"сколько", "какой", "зачем", "почему"}
            for d in thought.dependencies if d.role not in _HEARD):
        yield "asks"  # «в них белка знаешь сколько!»
    subject, told = (_roles(thought).get(x) for x in ("subject", "predicate_complement"))
    if subject is not None and thought.predicate.lemma == "быть" and dict(
            thought.predicate.features).get("tense", "present") == "present" and (
            subject.head.part_of_speech == "noun") and (
            any(r.part_of_speech == "verb" and r.is_known for r in _readings(subject.head)[:2])
            or _strange(subject.head) and told is not None
            and told.head.part_of_speech == "participle"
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


def _may_agree(thing, quality) -> bool:
    """Some reading of the two is of one number and, in the singular, of one gender."""
    things = [r for r in _readings(thing) if r.part_of_speech == "noun"]
    if not things:
        return True
    return any((q.number or t.number) == t.number and (
        t.number == "plural" or not q.gender or not t.gender or q.gender == t.gender
        or "ms-f" in t.grammemes) or q.case == "instrumental"
        for q in _readings(quality) for t in things)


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


def _by_doing(thought):
    roles = _roles(thought)
    acted = roles.get("action_complement")
    doing = acted.head if acted is not None else thought.predicate
    takes = _takes(doing) if doing.part_of_speech == "verb" else None
    thing, doer = roles.get("direct_object"), roles.get("subject")
    if thing is not None and not thing.preposition and "instrumental" not in _cases(
            thing.head) and thought.predicate.lemma == "быть" and acted is None:
        yield "nothing_done_to"
    guessed = _readings(thought.predicate)
    if thought.predicate.surface and guessed and not any(r.is_known for r in guessed) and (
            thought.predicate.lemma != "быть"):
        yield "unknown_doing"
    if acted is not None and not any(r.is_known for r in _readings(acted.head)):
        yield "unknown_doing"
    if thought.clause_kind == "statement" and guessed and thought.predicate.lemma != "быть" and all(
            "impr" in r.grammemes for r in guessed):
        yield "asked_to_do"  # «погодите» tells of nothing done
    said_so = roles.get("predicate_complement")
    if said_so is not None and thought.predicate.lemma == "быть" and not said_so.preposition and (
            _cases(said_so.head) == {"instrumental"}) and dict(
            thought.predicate.features).get("tense", "present") == "present":
        yield "said_to_be_with"  # «с блэк джеком»: with nothing said to be, no one is so
    if doer is not None and doer.head.surface.casefold() == "что" and thought.clause_kind != (
            "question"):
        yield "joins_only"  # «…, что изменяют»: the word joins two things said
    if doer is None or not takes:
        return
    if thing is not None and _fixed(thing.head) and _twin(doer):
        yield "which_is_which"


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


def _by_line(thought, structure, clause, among_others: bool, beside):
    start = clause.token_start
    if start and structure.tokens[start - 1].lemma in {"и", "или"}:
        # «пенсию МВД и армии подняли»: what «and» joins to the clause with no doing of its own
        behind = start - 1
        while behind and structure.tokens[behind - 1].surface not in _BREAKS | {".", "!", "?"}:
            behind -= 1
        if not any(t.part_of_speech == "verb" for t in structure.tokens[behind:start]):
            start = behind
    tokens = structure.tokens[start:clause.token_end]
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
    said_here = {t.surface.casefold() for t in tokens}
    own = {w.casefold() for w in _WORDS.findall(" ".join((thought.predicate.surface, *(
        d.argument.head.surface for d in thought.dependencies if d.argument.head.lemma not in (
            _TALKERS) or thought.predicate.surface.casefold() not in said_here))))}
    near = [t for piece in (*pieces, piece) if any(t.surface.casefold() in own for t in piece)
            for t in piece]
    for t in near:
        parts = {w.casefold() for w in _WORDS.findall(t.surface)}
        if (t.surface.casefold() in held or t.lemma in held or parts and parts <= held
                or t.lemma in _TALKERS
                or t.lemma in {"быть", "это", "этот", "сам", "весь"}):
            continue
        if t.part_of_speech in {"noun", "pronoun", "number", "adjective", "participle", "verb",
                                "gerund"} and t.semantic_role not in {
                                    "vocative", "pragmatic_marker", "function_word"}:
            yield f"left:{t.surface}"
    roles = _roles(thought)
    opening = [t for before, t in zip(near, near[1:], strict=False) if t.lemma in _OPENING
               and (before.surface.casefold(), t.lemma) != ("так", "что")]  # «так что» goes on
    if opening and not {"content", "condition"} & set(
            roles) and thought.clause_kind == "statement" and not any(
            t.surface.casefold() == "что" for t in (roles[r].head for r in roles)):
        yield "opens_another"
    if any(d.argument.preposition == "между" for d in thought.dependencies) and any(
            t.lemma == "и" for t in tokens):
        yield "one_between"
    before = None
    low = {r: roles[r].head.surface.casefold() for r in ("subject", "direct_object")
           if r in roles and not roles[r].preposition}
    for t in tokens:
        if t.part_of_speech == "preposition":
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
        if first.surface.casefold() == "чтобы" or first.surface.casefold() == "что" and any(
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
    if thought.negated and denied and not any(
            t.surface.casefold() in done or t.lemma in {"быть", "очень", "совсем", "так"}
            for t in denied):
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

    if not subject.head.surface.isupper() and any(
            t.surface.casefold() == subject.head.surface.casefold() and normalize_chat_token(
            t.surface).kind == "elongation" for t in tokens) or any(
            subject.head.lemma == n.canonical and n.kind == "elongation"
            for n in map(normalize_chat_token, (t.surface for t in tokens))) and not (
                subject.head.surface.isupper()):
        yield "a_drawn_out_sound"  # «эммм»
    if subject.head.lemma == "что" and dict(thought.predicate.features).get(
            "tense") == "past" and dict(thought.predicate.features).get(
            "gender", "neuter") != "neuter":
        yield "joins_only"  # «ну умерла и что?»
    for before, after in zip(tokens, tokens[1:], strict=False):
        for role in ("subject", "direct_object", "indirect_object"):
            a = roles.get(role)
            if a is None or a.preposition:
                continue
            if before.surface.casefold() == a.head.surface.casefold() and (
                    after.part_of_speech == "noun") and _readings(a.head)[:1] and (
                    _readings(a.head)[0].part_of_speech == "adjective"
                    and _readings(a.head)[0].is_known):
                yield "torn"  # «любой рукой»
            if role == "subject" and _strange(a.head) and (
                    after.surface.casefold() == a.head.surface.casefold()) and (
                    before.part_of_speech == "noun"):
                yield "whose_it_is"  # «банда распиздяев»
        if thing is not None and before.surface.casefold() == thing.head.surface.casefold() in {
                "их", "его", "её", "ее"} and (after.part_of_speech in {"noun", "adjective"}):
            yield "whose_it_is"  # «их полномочия отдали»
    inside = own_piece[1] if own_piece is not None else None
    if inside is not None and "content" not in roles and (
            subject.head.surface.casefold() in said_here):
        spoken = {t.surface.casefold() for t in inside}
        for role in ("subject", "direct_object", "indirect_object", "predicate_complement"):
            a = roles.get(role)
            if a is not None and a.head.surface.casefold() in said_here and (
                    a.head.surface.casefold() not in spoken):
                yield f"past_a_comma:{role}"  # «не соблюдались нормы, непорядок»
    told = roles.get("predicate_complement")
    if told is not None and _named(told.head) and _named(subject.head) and any(
            t.surface.casefold() == subject.head.surface.casefold()
            and after.surface.casefold() == told.head.surface.casefold()
            for t, after in zip(tokens, tokens[1:], strict=False)):
        yield "one_name"  # «был Альберт Эйнштейн»
    if thing is None and "action_complement" in roles and _twin(subject) and _takes(
            roles["action_complement"].head) and thought.clause_kind != "question":
        yield "doer_may_be_the_thing"  # «факт отрицать не стоит»
    if thing is not None and thing.head.lemma == "что" and _twin(subject) and dict(
            thought.predicate.features).get("number") == "plural":
        yield "which_is_which"  # «а что ключи уже отменили?»
    if thing is not None and thing.head.lemma in {"это", "этот"} and any(
            t.surface.casefold() == thing.head.surface.casefold()
            and after.surface.casefold() == subject.head.surface.casefold()
            for t, after in zip(tokens, tokens[1:], strict=False)):
        yield "points"  # «это он пишет»
    if thought.predicate.lemma == "быть" and "predicate_complement" not in roles and any(
            "COMP" in t.grammemes and t.surface.casefold() not in held for t in near):
        yield "nothing_told"  # «приоритет у них ниже»
    if "action_complement" in roles and _twin(subject):
        acted_on = roles["action_complement"].head.surface.casefold()
        after = [t.surface.casefold() for t in tokens]
        if acted_on in after and subject.head.surface.casefold() in after[
                after.index(acted_on) + 1:]:
            yield "doer_may_be_the_thing"  # «успел глянуть второй сезон»
    if thought.predicate.lemma == "быть" and "unread" in roles and not {
            "predicate_complement", "location", "time"} & set(roles):
        yield "nothing_told"  # what they are is the part not read
    past = dict(thought.predicate.features).get("tense") == "past"
    unnamed = ("elided", "true") in subject.head.features or subject.head.lemma in {
        "я", "ты"} and not any(t.surface.casefold() in {"я", "ты"} for t in tokens)
    if unnamed and past and (
            among_others or "unread" in roles or thought.predicate.lemma == "быть"):
        yield "who_did"  # another line may name them
    for d in thought.dependencies:
        if d.role == "unread" and any(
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
        if len(between) == 1 and not (thought.predicate_class == "copular" and between != [","]):
            yield "cut_off"
    thing = roles.get("direct_object")
    if thing is not None and at is not None and doing is not None and doing < at and _twin(
            subject) and _twin(thing) and not thing.preposition and _agree(
            thing, thought.predicate):
        yield "which_is_which"
    features = dict(thought.predicate.features)
    acted = roles.get("action_complement")
    if (thing is not None and thing.head.lemma not in _ASKED and not thing.preposition
            and "instrumental" not in _cases(thing.head)
            and _takes(acted.head if acted is not None else thought.predicate) is False
            and not _borne(acted.head if acted is not None else thought.predicate, thing)
            and any(thing.head.surface.casefold() in {t.surface.casefold() for t in piece} and (
                (acted.head if acted is not None else thought.predicate).surface.casefold() in {
                    t.surface.casefold() for t in piece}) for piece in (*pieces, piece))):
        yield "nothing_done_to"  # «живёт Оли»; past a comma it is another thing said
    complement = roles.get("predicate_complement")
    if complement is not None and complement.head.surface.casefold() not in where and (
            complement.head.part_of_speech != "thought" and not among_others):
        yield "cut_off"
    if (thing is None and thought.clause_kind != "question" and (
            thought.predicate.lemma != "быть") and _twin(subject) and _takes(
            acted.head if acted is not None else thought.predicate) and at is not None and (
            doing is not None and doing < at or features.get("number") == "plural")):
        yield "doer_may_be_the_thing"  # «книги читали», «не понял смысл», «использовать порох»
