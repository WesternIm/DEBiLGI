"""The heart of a long line, and what is said of the things in it (``DEBILGI_THOUGHT_PARTS``).

«Катализатор — это вещество, которое ускоряет реакцию», «Глаза змей защищены сросшимися веками»:
what follows a thing and only tells which one it is (whose it is, what it is called, a clause with
«который» or a participle) can be long, and the reader has no place for all of it. Folded away,
it leaves a short line that is read as any other; then each piece goes back to the word it stood
after, word for word, so the answer says no more and no less than the line did.

Only the form tells what may be folded: a run in the genitive right after a noun, a name after
what it names, a clause a comma opens with a word that agrees or refers back.
"""

from __future__ import annotations

import re
from dataclasses import replace

from debilgi.language.unread_parts import _as_mark, _mark, _marked

AS_SAID = "as_said"  # a piece before a thing that is said in the very form it was heard in
FOLDED = ("folded", "true")
_DESCRIBES = frozenset({"adjective", "participle"})
_NAMES = frozenset({"Name", "Surn", "Patr", "Geox", "Orgn"})


def _readings(token):
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY

    return DEFAULT_MORPHOLOGY.parse_word(token.surface)


def _forms(token, *parts: str) -> set[tuple]:
    """(case, number) of every reading of a word as one of ``parts``."""
    return {(r.features().get("case"), r.number) for r in _readings(token)
            if r.part_of_speech in parts and r.features().get("case")}


def _named(token) -> bool:
    return token.surface[:1].isalpha() and any(r.grammemes & _NAMES for r in _readings(token))


def _called(before, token) -> bool:
    """Whether a name stands after what it names («Генри Кавендиш», «химик Петров», «в городе
    Томск»), not after another thing it does something with («в детстве Петя читал»)."""
    if not token.surface[:1].isupper() or token.part_of_speech != "noun":
        return False
    own, other = {c for c, _ in _forms(token, "noun")}, {c for c, _ in _forms(before, "noun")}
    person = any(r.grammemes & {"Name", "Surn", "Patr", "anim"} for r in _readings(token))
    if before.surface[:1].isupper() and _named(before):
        return bool(own & other)
    living = any("anim" in r.grammemes for r in _readings(before)[:1])
    return living and bool(own & other) if person else "nominative" in own


def _first_name(before, token) -> bool:
    """«Генри Кавендиш»: a name with one form for everything before one that shows its form."""
    return before.surface[:1].isupper() and token.surface[:1].isupper() and (
        token.part_of_speech == "noun") and any(
            r.grammemes & {"Name", "Surn"} and "Fixd" in r.grammemes for r in _readings(before)
        ) and not any("Fixd" in r.grammemes for r in _readings(token)[:1])


def _governed(tokens, at: int) -> bool:
    """Whether a preposition stands before a thing and what describes it."""
    at -= 1
    while at >= 0 and tokens[at].part_of_speech in _DESCRIBES:
        at -= 1
    return at >= 0 and tokens[at].part_of_speech == "preposition"


def _whose(tokens, at: int) -> tuple[int, bool] | None:
    """Where the genitive phrases that begin at ``at`` end («полового процесса», «радиуса атома
    водорода»), and whether their form leaves no doubt. ``None`` when none begins there."""
    end, sure, i = at, True, at
    while i < len(tokens):
        first = i
        while i < len(tokens) and (tokens[i].part_of_speech in _DESCRIBES or (
                i == first and tokens[i].part_of_speech == "number"
                and tokens[i].surface.isalpha())):  # «слияние двух хромосом»
            i += 1
        if i == len(tokens) or tokens[i].part_of_speech != "noun":
            break
        phrase = tokens[first:i + 1]
        shared = set.intersection(
            *(_forms(t, "adjective", "participle", "pronoun") for t in phrase[:-1]
              if t.part_of_speech != "number"),
            _forms(phrase[-1], "noun"))
        if not any(case == "genitive" for case, _ in shared):
            break
        sure = sure and not any(case in {"nominative", "accusative"} for case, _ in shared)
        i += 1
        end = i
        if i + 1 < len(tokens) and tokens[i].lemma in {"и", "или"} and (
                beside := _whose(tokens, i + 1)) is not None:
            return beside[0], sure and beside[1]  # «скорости роста и размножения»
        if sure and i + 1 < len(tokens) and tokens[i].surface == "," and (
                beside := _whose(tokens, i + 1)) is not None and beside[1] and any(
                    t.lemma == "и" for t in tokens[i + 1:beside[0]]):
            return beside  # «района альпинизма, горного спорта и туризма»
    return None if end == at else (end, sure)


def _clause_end(tokens, comma: int, relative: bool) -> int:
    """Where the clause a comma opens ends: at the line's end when what it breaks into was said
    already, else at the comma after which the line goes on."""
    def doing(t):
        return t.part_of_speech == "verb" and "INFN" not in t.grammemes or bool(
            {"PRTS", "ADJS"} & set(t.grammemes))

    last = len(tokens)
    while last and not tokens[last - 1].surface[:1].isalnum():
        last -= 1
    if any(doing(t) or t.surface in {"—", "–", "-"} for t in tokens[:comma]):
        return last
    seen = not relative
    for i in range(comma + 1, last):
        seen = seen or doing(tokens[i])
        if seen and tokens[i].surface == "," and any(doing(t) or t.surface in {"—", "–", "-"}
                                                     for t in tokens[i + 1:]):
            return i
    return last


def _of_one_of(which, before) -> bool:
    """«Который» is of a thing said before it in its number and gender («деньгу, которые»: none)."""
    def kinds(token, *parts):
        return {(r.number, r.gender if r.number == "singular" else None) for r in _readings(token)
                if r.part_of_speech in parts and r.number}

    said = kinds(which, "adjective", "pronoun")
    things = [t for t in before if t.part_of_speech == "noun"]
    return not said or any(
        {(n, g) for n, g in said if (n, g) in own or (n, None) in own} for t in things
        if (own := kinds(t, "noun"))) or "plural" in {n for n, _ in said} and len(things) > 1


def _spans(tokens, sure_only: bool):
    """What may be folded: (first token, last + 1), in order, none inside another."""
    i, found = 1, []
    while i < len(tokens):
        token, before = tokens[i], tokens[i - 1]
        end = None
        if token.surface == "," and i + 1 < len(tokens) and before.surface[:1].isalnum():
            after = tokens[i + 1:i + 3]
            refers = after[0].lemma == "который" or len(after) > 1 and (
                after[0].part_of_speech == "preposition" and after[1].lemma == "который")
            describes = any(r.part_of_speech == "participle" and r.features().get("case")
                            for r in _readings(after[0])[:1])
            thing = next((t for t in reversed(tokens[:i]) if t.part_of_speech == "noun"), None)
            refers = refers and _of_one_of(next(t for t in after if t.lemma == "который"),
                                           tokens[:i])
            if thing is not None and (refers or describes and {
                    c for c, _ in _forms(after[0], "participle")} & {
                    c for t in tokens[:i] for c, _ in _forms(t, "noun")}):
                end = _clause_end(tokens, i, refers)
        elif before.part_of_speech == "noun" and "INFN" in token.grammemes and any(
                t.part_of_speech == "verb" and "tran" in t.grammemes and "INFN" not in t.grammemes
                for t in tokens[:i]) and not _governed(tokens, i - 1) and not any(
                    "anim" in r.grammemes for r in _readings(before)[:1]):
            end = next((k for k in range(i, len(tokens)) if tokens[k].surface in ",.;:!?—–"),
                       len(tokens))  # «получила возможность оторваться от погони»
        elif before.part_of_speech == "noun" or found and found[-1][1] == i:
            if whose := _whose(tokens, i):
                # («дал сестре книги»: what is given is not hers yet)
                given = {c for c, _ in _forms(before, "noun")} <= {"dative"}
                if whose[1] or not sure_only and not given:
                    end = whose[0]
            elif _called(before, token) and not _first_name(before, token):
                end = i + 1
        if end is None:
            i += 1
            continue
        found.append((i, end))
        i = end
    return found


def _described(tokens) -> list[tuple[int, int, int]]:
    """What stands before a thing and says which one («перенесённая клетка», «его кислотность»,
    «в трёх состояниях») where the reader has no place for it: (first, last + 1, the thing)."""
    found, i = [], 0
    while i < len(tokens):
        first, own = i, tokens[i].surface.casefold() in {"его", "её", "ее", "их"}
        if tokens[i].part_of_speech == "adverb" and i + 2 < len(tokens) and tokens[
                i + 1].part_of_speech in _DESCRIBES and tokens[i + 2].part_of_speech == "noun" and (
                _forms(tokens[i + 1], *_DESCRIBES) & _forms(tokens[i + 2], "noun")) and i and (
                    tokens[i - 1].part_of_speech in _DESCRIBES):
            found.append((i, i + 2, i + 2))  # «наименьшая химически неделимая частица»
            i += 3
            continue
        if i + 1 < len(tokens) and _first_name(tokens[i], tokens[i + 1]):
            found.append((i, i + 1, i + 1))
            i += 2
            continue
        k = i + 1
        while k < len(tokens) and tokens[k].part_of_speech == "adjective":
            k += 1
        if tokens[i].part_of_speech == "number" and i + 1 < k < len(tokens) and tokens[
                k].part_of_speech == "noun" and (tokens[i].surface.isdigit() or any(
                    r.case == "nominative" for r in _readings(tokens[i]))):
            found.append((i + 1, k, k))  # «два больших торта»: how many of them is read
            i = k + 1
            continue
        counted = tokens[i].part_of_speech == "number" and i > 0 and tokens[
            i].surface.isalpha() and (
            tokens[i - 1].part_of_speech == "preposition" or i + 1 < len(tokens)
            and tokens[i + 1].part_of_speech == "adjective" and not any(  # «двух больных котят»
                r.case == "nominative" for r in _readings(tokens[i])))
        while i < len(tokens) and (tokens[i].part_of_speech == "participle" and _forms(
                tokens[i], "participle") or i > first and tokens[i].lemma == "и" and (
                    i + 1 < len(tokens) and tokens[i + 1].part_of_speech == "participle")):
            i += 1
        rests = i + 3 < len(tokens) and tokens[i].part_of_speech == "adjective" and tokens[
            i + 1].part_of_speech == "preposition" and tokens[i + 2].part_of_speech == "pronoun"
        i += rests  # («образованные из них»: the dictionary has it for a mere quality)
        if i == first:
            if not own and not counted:
                i += 1
                continue
            i += 1
        if not own and not counted and i + 2 < len(tokens) and (
                tokens[i].part_of_speech == "preposition" and tokens[
                    i + 1].part_of_speech == "pronoun"):
            i += 2  # «образованные из них вещества»: what the describing word rests on goes along
        elif not own and not counted and i + 1 < len(tokens) and (
                tokens[i].part_of_speech == "pronoun" and any(
                    x.case == "instrumental" for x in _readings(tokens[i]))):
            i += 1  # «вызванные ими болезни»
        end = i
        while i < len(tokens) and tokens[i].part_of_speech == "adjective":
            i += 1
        if i == len(tokens) or tokens[i].part_of_speech != "noun":
            continue
        cases = {c for c, _ in _forms(tokens[i], "noun")}
        agree = all(_forms(t, "participle", "adjective") & _forms(tokens[i], "noun")
                    for t in tokens[first:end] if t.part_of_speech == "participle" or (
                        rests and t is tokens[first]))
        if agree if not own else cases - {"instrumental", "dative"}:
            found.append((first, end, i))
    return found


def folded(text: str, structure, sure_only: bool = True):
    """The line with what only tells which things are meant folded away, each piece with the word
    it stood after, and each with the word it stood before. ``None`` when nothing can be folded."""
    from debilgi.language.semantic_graph import _token_starts

    tokens, starts = structure.tokens, _token_starts(structure)
    if not starts:
        return None
    written = [replace(t, surface=text[starts[t.index]:starts[t.index] + len(t.surface)])
               for t in tokens]
    joined: list[list] = []  # first, last + 1, the thing it stands before, a comma opened it
    for first, last in _spans(written, sure_only):
        if joined and joined[-1][1] == first:
            joined[-1][1] = last
            joined[-1][3] = joined[-1][3] or tokens[first].surface == ","
        else:
            joined.append([first, last, None, tokens[first].surface == ","])
    inside = {i for first, last, *_ in joined for i in range(first, last)}
    joined += [[first, last, thing, False] for first, last, thing in _described(written)
               if not inside & {*range(first, last), thing}]
    if not joined:
        return None
    kept, marks, before, at = "", [], [], 0
    for first, last, thing, comma in sorted(joined, key=lambda j: j[:2]):
        begin, end = starts[first], starts[last - 1] + len(tokens[last - 1].surface)
        if text[begin:end].count("(") > text[begin:end].count(")") and ")" in text[end:]:
            end = text.index(")", end) + 1
        kept += text[at:begin]
        at = end
        if thing is not None:
            word = tokens[thing].surface
            before.append(_mark(text[:starts[thing] + len(word)], word, text[begin:end]))
            at += len(text[end:]) - len(text[end:].lstrip())
            continue
        kept = kept.rstrip()
        marks.append(_as_mark(kept, text[begin:end]))
        if comma and text[end:end + 1] == ",":
            at += 1  # the comma that closed the clause goes with it
    short = kept + text[at:]
    short = short[:1].upper() + short[1:]
    if not all(marks):
        return None
    from debilgi.language.reading_budget import current_board

    if (board := current_board()) is not None and board.rebuilding:
        board.register_derived(text, short)
    return short, tuple(marks), tuple(before)


def _told_apart(thought, texts):
    """The pieces known by their form to tell which thing is meant, marked as such."""
    return replace(thought, dependencies=tuple(replace(d, argument=replace(
        d.argument, postmodifiers=tuple(replace(m, features=(FOLDED,)) if (
            m.part_of_speech == "mark" and m.surface in texts) else m
            for m in d.argument.postmodifiers))) for d in thought.dependencies))


def _said_before(thoughts, before, structure):
    """Each piece that stood before a thing put back there."""
    from debilgi.language.productive_nlg import ConceptLexeme
    from debilgi.language.semantic_graph import named

    placed = set()

    def joined(d):
        head, more = d.argument.head, []
        for mark in before:
            if mark not in placed and mark.word in {head.surface.casefold(), head.lemma}:
                placed.add(mark)
                said = mark.text if named(mark.text.casefold()) else mark.text.casefold()
                more.append(ConceptLexeme(said, said, AS_SAID))
        own = d.argument.modifiers
        many = tuple(m for m in own if m.part_of_speech == "number")  # «два больших торта»
        return replace(d, argument=replace(d.argument, modifiers=(
            *many, *more, *(m for m in own if m not in many))))

    return tuple(replace(t, dependencies=tuple(joined(d) for d in t.dependencies))
                 for t in thoughts), placed


def _may_be_done_to(thought, pieces) -> bool:
    """Whether a piece folded away after the doer may be what the doing is done to: «соседи
    [котят] любят», «воры [денег] лишают» name nothing else it is done to."""
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY

    roles = {d.role: d.argument for d in thought.dependencies}
    doer = roles.get("subject")
    if doer is None or "direct_object" in roles or thought.clause_kind == "question" and (
            thought.focus_role == "direct_object"):
        return False
    takes = any("tran" in r.grammemes for r in DEFAULT_MORPHOLOGY.parse_word(
        thought.predicate.surface)[:1])
    return takes and any(p.word == doer.head.surface.casefold() and not p.text.startswith(",")
                         for p in pieces)


def read_core(text: str, read, analyze, say_back, perspective: str) -> tuple:
    """The thoughts of the heart of a line, each piece folded away back at its word."""
    def back_said(said: str) -> str | None:
        """A piece said back, with its capitals where nothing in it was turned."""
        back = say_back(said, perspective)
        return said if back is not None and back.casefold() == said.casefold() else back

    tried = set()
    for sure_only in (True, False):
        found = folded(text, analyze(text), sure_only)
        if found is None or found[0] in tried:
            continue
        tried.add(found[0])
        short, *pieces = found
        marks, before = ([replace(m, text=back) for m in some if (
            back := back_said(m.text)) is not None] for some in pieces)
        if len(marks) != len(pieces[0]) or len(before) != len(pieces[1]):
            continue
        for line in (short, _of_one(short, pieces[0], analyze)):
            thoughts = read(line) if line else ()
            if not thoughts:
                continue
            if any(_may_be_done_to(t, pieces[0]) for t in thoughts):
                continue
            thoughts, placed = _marked(thoughts, marks, analyze(line))
            thoughts = tuple(_told_apart(t, {m.text for m in marks}) for t in thoughts)
            thoughts, stood = _said_before(thoughts, before, analyze(line))
            if placed == set(marks) and stood == set(before):
                return thoughts
    return ()


# Names no dictionary holds, that keep one form («Лавуазье»), are read as names it does hold.
_KNOWN_NAMES = ("Гюго", "Гёте", "Верди")
_ONE_FORM = re.compile(r"[А-ЯЁ][а-яё]+(?:ье|ьё|[оуюэиы]|а)$")


def unknown_names(text: str, structure) -> dict[str, str]:
    """The names in a line that no dictionary holds and whose guessed reading is that of a thing
    («Лавуазье» as a «-ье» of something), each with a known name that stands in for it."""
    found: list[str] = []
    for token in structure.tokens:
        at = re.search(rf"(?<!\w){re.escape(token.surface)}(?!\w)", text, re.IGNORECASE)
        word = at.group() if at else ""
        if word in found:
            continue
        reads = _readings(token)
        if re.fullmatch(r"[А-ЯЁ][а-яё]+", word) and (
                _left_to_do_it(reads, structure.tokens, token)
                or _left_to_be_it(reads, structure.tokens, token)):
            found.append(word)
            continue
        if not _ONE_FORM.match(word):
            continue
        if not reads or any(r.is_known or r.corrected_form for r in reads):
            continue
        # a word that opens a sentence has a capital anyway: only a form no other word has tells
        opens = not re.search(r"\w[^.!?…\n]*$", text[:at.start()])
        if word.endswith(("ье", "ьё")) or (not opens and not word.endswith("а")) or (
                opens and not re.match(r"\s+[А-ЯЁ]", text[at.end():])  # «Вуди Гатри» is one
                and _many_for_one(reads, structure.tokens, token)):
            found.append(word)
    return dict(zip(_KNOWN_NAMES, found, strict=False)) if 0 < len(found) <= len(
        _KNOWN_NAMES) and not any(n in text for n in _KNOWN_NAMES) else {}


def _left_to_do_it(reads, tokens, word) -> bool:
    """«Бильге живёт в Омске», «Где живёт Бумын?»: no dictionary holds the name, as it is guessed
    it could not do what is said, and nothing else in the line could: so it is the doer."""
    if not reads or _said_by_people(reads):
        return False
    one_form = all("Fixd" in r.grammemes for r in reads)  # («Дарси»: any case may be meant)
    if not one_form and any(r.case == "nominative" and r.number == "singular" for r in reads):
        return False
    # («Лок»: like no word there is)
    unlike_any = one_form or not any(r.part_of_speech for r in reads)
    others = [t for t in tokens if t.index != word.index and t.surface.isalpha()]
    said = [t for t in others if t.part_of_speech == "verb" and "INFN" not in t.grammemes]
    if len(said) != 1 or any(t.index == word.index - 1 and t.part_of_speech == "preposition"
                             for t in others):
        return False
    if all(r.is_known and r.case == "genitive" for r in reads) and any(
            t.index == said[0].index - 1 and t.surface.casefold() == "не" for t in others):
        return False  # («Денег не хватает»: of what there is not enough, and no one's name)
    how = dict(said[0].grammatical_features)
    # (of what was, «я» may be left out: «Сабаке купил корм», «Вчера звонил Бильге»)
    past = how.get("tense") == "past" and unlike_any and not _small_talk(word.surface) and (
        # («Вчера купил Дарси хлеб»: for whom it was, maybe)
        not one_form or word.index < said[0].index) and (
        how.get("gender") in {"masculine", "feminine"})
    return how.get("number") == "singular" and (past or how.get("tense") != "past" and (
        how.get("person") == "third")) and not said[0].lemma.endswith("ся") and not any(
        r.case == "nominative" and not (past and r.number != how["number"])
        for t in others if t.part_of_speech in {"noun", "pronoun"} and not (
            # («за локоть», «открыл файл»: it stands behind another word, or is what is opened)
            past and (_governed(tokens, t.index) or t.index > said[0].index and any(
                o.case == "accusative" and o.lemma == t.lemma for o in _readings(t))))
        for r in _readings(t))


def _left_to_be_it(reads, tokens, word) -> bool:
    """«Акела волк», «Кто Акела?», «Акела серый?»: no doing is told, and beside a word no
    dictionary holds, which as it is guessed could be no one here, stands only what one is or is
    like: so it is the name of the one it is said of."""
    said = _said_by_people(reads)
    if _small_talk(word.surface) or said and any(
            # («Шарик собака»: a thing is not told to be someone, so it is no thing here)
            r.part_of_speech != "noun" or "anim" in r.grammemes for r in reads):
        return False
    others = [t for t in tokens if t.index != word.index and t.surface.isalpha()
              and t.surface.casefold() not in {"это", "не", "тоже", "а", "и", "ведь", "очень"}]
    if len(others) != 1 or any(t.part_of_speech == "number" for t in tokens):
        return False
    if others[0].surface.casefold() in {"кто", "какой", "какая"}:
        return word.index > others[0].index and not _could_be_one(reads)
    what = [r for r in _readings(others[0]) if r.is_known and not r.corrected_form
            and r.number == "singular" and (r.case == "nominative" and r.part_of_speech in {
                "noun", "adjective"} or "ADJS" in r.grammemes)]
    if not what or word.index > others[0].index:
        return False
    if (said or any(r.is_known and r.case == "nominative" and r.part_of_speech == "noun"
                    for r in reads)) and any(r.case == "genitive" for r in _readings(others[0])):
        return False  # («Рота солдат»: of whom it is, seldom as people say the word)
    # («Шерхан тигр»: a thing would not be told to be someone; «Делу время», «Балу медведь»)
    someone = what[0].part_of_speech == "noun" and "anim" in what[0].grammemes
    return not said and not _could_be_one(reads) or someone and not any(
        "anim" in r.grammemes for r in reads)


def _said_by_people(reads) -> bool:
    """Whether a word is one people here were ever heard to say, and not only one a dictionary
    holds («Акел», the town of «Шерхан»)."""
    from debilgi.language.heard_forms import heard

    book, known = heard(), [r for r in reads if r.is_known and not r.corrected_form]
    return bool(known) and (book is None or not book.said or any(
        book.said.get(r.lemma) for r in known))


def _could_be_one(reads) -> bool:
    return any(r.case == "nominative" and r.number == "singular" for r in reads)


def _small_talk(word: str) -> bool:
    """What people say in passing («кароч»), and no name."""
    from debilgi.language.heard_forms import form_key, heard

    book = heard()
    return book is not None and form_key(word) in book.small | book.asides | book.odd


def _many_for_one(reads, tokens, word) -> bool:
    """«Ковальски летает», «Ковальски — это пингвин»: as a thing it would be many, and what is
    said is said of one, so it is a name with one form."""
    doers = [r for r in reads if r.case == "nominative" and r.part_of_speech == "noun"]
    if not doers or any(r.number != "plural" for r in doers):
        return False
    after = [t for t in tokens if t.index > word.index]
    said = next((t for t in after if t.part_of_speech == "verb" and "INFN" not in t.grammemes
                 or t.part_of_speech == "noun" and any(
                     r.case == "nominative" for r in _readings(t))), None)
    if said is not None and said.part_of_speech == "noun" and "anim" not in said.grammemes:
        return False  # «Сюрикены — это оружие»: many of them are one kind of thing
    # nothing but «это» and a dash may stand between
    return said is not None and dict(said.grammatical_features).get("number") == "singular" and all(
        not t.surface.isalpha() or t.surface.casefold() in {"это", "не"}
        for t in after if t.index < said.index)


def with_names(text: str, names: dict[str, str]) -> str:
    for known, own in names.items():
        text = re.sub(rf"(?<!\w){re.escape(own)}(?!\w)", known, text)
    return text


def named_again(thought, names: dict[str, str]):
    """The thought with each name that stood in given back its own."""
    told = _gender_told(thought)  # («Карлуша белая»)
    gender = told.pop() if len(told) == 1 else "masculine"

    def own(word):
        for known, name in names.items():
            if word.lemma == known.casefold():
                return replace(word, lemma=name.casefold(), surface=name, features=(
                    *((k, v) for k, v in word.features if k not in {"indeclinable", "gender"}),
                    ("gender", gender), ("indeclinable", "true")))
            if re.search(rf"(?<!\w){known}(?!\w)", word.surface):
                said = with_names(word.surface, {name: known})
                return replace(word, surface=said, lemma=said.casefold())
        return word

    return replace(thought, dependencies=tuple(replace(d, argument=replace(
        d.argument, head=own(d.argument.head), modifiers=tuple(map(own, d.argument.modifiers)),
        postmodifiers=tuple(map(own, d.argument.postmodifiers)))) for d in thought.dependencies))


WRITTEN_SMALL = ("written", "small")
WRITTEN_AS_NAME = ("written", "name")


def _that_is(thought, line: str):
    """«Дружба это чувство»: between the two it says that one is the other, and it is no «это
    чувство» here, though the forms agree."""
    said = {d.role: d.argument for d in thought.dependencies}
    one, what = said.get("subject"), said.get("predicate_complement")
    if thought.predicate.lemma != "быть" or one is None or what is None or (
            [m.surface.casefold() for m in what.modifiers[:1]] != ["это"]) or not re.search(
            rf"(?<!\w){re.escape(one.head.surface)}\s+(?:[—–-]\s+)?это\s", line, re.IGNORECASE):
        return thought
    return replace(thought, dependencies=tuple(replace(d, argument=replace(
        what, modifiers=what.modifiers[1:])) if d.role == "predicate_complement" else d
        for d in thought.dependencies))


def things_not_names(thought, line: str):
    """«открыла радий», «написал роман»: a word that is a thing as well as a name, written small
    by one who uses capitals, is the thing. In a line with no capital at all it is what it is more
    often, and who does something may still be someone."""
    thought = _that_is(thought, line)
    capitals = any(c.isupper() for c in line)
    # («что такое любовь?»: «кто» is asked of someone)
    a_thing = any(d.role == "predicate_complement" and d.argument.head.lemma == "что"
                  for d in thought.dependencies)

    def told(word, role: str):
        return thing(the_usual(word), role)

    def thing(word, role: str):
        if word.part_of_speech != "noun" or word.participant_ref or word.entity_kind or (
                WRITTEN_SMALL in word.features):
            return word
        said = word.surface.casefold()
        written = re.findall(rf"(?<!\w){re.escape(said)}(?!\w)", line, re.IGNORECASE)
        reads = [r for r in _readings(word) if r.part_of_speech == "noun" and r.is_known
                 and not r.corrected_form]
        things = [r for r in reads if not r.grammemes & _NAMES]
        names = [r for r in reads if r.grammemes & _NAMES]
        other = not names and any(r.is_known and r.lemma == word.lemma and r.grammemes & _NAMES
                                  for r in _readings(replace(word, surface=word.lemma)))
        if not written or not things or not (names or other) or any(
                w[:1].isupper() for w in written):
            return word
        if not capitals and not a_thing and (role == "subject" or max(r.score for r in things) < max(
                (r.score for r in names), default=0.0)):
            return word
        case = dict(word.features).get("case")
        thing = next((r for r in things if r.lemma == word.lemma and r.case == case), None) or (
            next((r for r in things if r.case == case), None))
        if thing is None:
            return word
        own = {**dict(word.features), "number": thing.number, "gender": thing.gender,
               "animacy": "animate" if "anim" in thing.grammemes else "inanimate"}
        return replace(word, lemma=thing.lemma, features=(
            *((k, v) for k, v in own.items() if v), WRITTEN_SMALL))

    return replace(thought, dependencies=tuple(replace(d, argument=replace(
        d.argument, head=told(d.argument.head, d.role), postmodifiers=tuple(
            told(m, "") for m in d.argument.postmodifiers))) for d in thought.dependencies))


def the_usual(word):
    """«В парке»: a form of several words alike likely is of the one people say (``HeardForms``:
    «парк», and not «парка»)."""
    from debilgi.language.heard_forms import heard

    book = heard()
    if book is None or not book.said or word.part_of_speech != "noun" or word.participant_ref or (
            word.entity_kind):
        return word
    own = dict(word.features)
    reads = [r for r in _readings(word) if r.part_of_speech == "noun" and r.is_known
             and not r.corrected_form and not r.grammemes & _NAMES]
    mine = next((r for r in reads if r.lemma == word.lemma), None)
    if mine is None:
        return word
    alike = [r for r in reads if r.lemma != word.lemma and r.score >= mine.score
             and r.case == own.get("case", r.case) and r.number == own.get("number", r.number)
             and book.said.get(r.lemma, 0) >= 3 * max(1, book.said.get(word.lemma, 0))]
    if not alike:
        return word
    best = max(alike, key=lambda r: book.said.get(r.lemma, 0))
    return replace(word, lemma=best.lemma, features=tuple(sorted({
        **own, **({"gender": best.gender} if best.gender and "gender" in own else {})}.items())))


def _gender_told(thought, thing=None) -> set[str]:
    """The gender of what agrees in the line with the one it is said of."""
    is_ = next((d.argument.head for d in thought.dependencies
                if d.role == "predicate_complement"), None)
    said = [thought.predicate, *(() if thing is None else (
        m for m in thing.modifiers if m.part_of_speech != "noun"))]
    if is_ is not None and (is_.part_of_speech != "noun" or (
            # («врач» is said of anyone, «кошка» of a she)
            dict(is_.features).get("gender") == "feminine")):
        said.append(is_)
    return {g for w in said if (g := dict(w.features).get("gender"))}


def of_its_gender(thought):
    """«Мурка серая», «Мурка кошка», «Мурка уснула»: of a word nobody knows the form alone may tell
    a he as well as a she, and what agrees with it in the line tells which."""
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY

    at = next((i for i, d in enumerate(thought.dependencies) if d.role == "subject"), None)
    if at is None:
        return thought
    thing = thought.dependencies[at].argument
    own = dict(thing.head.features)
    if thing.head.part_of_speech != "noun" or own.get("number") == "plural":
        return thought
    reads = _readings(thing.head)
    if DEFAULT_MORPHOLOGY.knows(thing.head.surface):  # (one a person taught it still may be a she)
        return thought
    told = _gender_told(thought, thing)
    if len(told) != 1 or own.get("gender") in told or not any(
            r.gender in told and r.case == "nominative" for r in reads):
        return thought
    head = replace(thing.head, features=tuple(sorted({**own, "gender": told.pop()}.items())))
    return replace(thought, dependencies=tuple(
        replace(d, argument=replace(thing, head=head)) if i == at else d
        for i, d in enumerate(thought.dependencies)))


def _many(text: str, analyze) -> bool:
    return any(("genitive", "plural") in _forms(t, "noun") for t in analyze(text).tokens)


def _of_one(text: str, pieces, analyze) -> str | None:
    """«Большинство [людей] любят чай»: with those counted folded away, one thing does it."""
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY

    tokens = analyze(text).tokens
    doing = [t for t in tokens if t.part_of_speech == "verb" and "INFN" not in t.grammemes]
    if len(doing) != 1 or dict(doing[0].grammatical_features).get("number") != "plural" or any(
            ("nominative", "plural") in _forms(t, "noun", "pronoun") for t in tokens):
        return None
    who = next((t for t in tokens if ("nominative", "singular") in _forms(t, "noun")), None)
    if who is None or not any(p.word == who.surface.casefold() and _many(p.text, analyze)
                              for p in pieces):
        return None  # «скажут рука соседа»: one neighbour is not many who say it
    asked = {"number": "singular"}
    if dict(doing[0].grammatical_features).get("tense") == "past":
        asked["gender"] = dict(who.grammatical_features).get("gender") or "neuter"
    one = DEFAULT_MORPHOLOGY.inflect(doing[0].surface, **asked)
    return re.sub(rf"(?<!\w){re.escape(doing[0].surface)}(?!\w)", one, text, count=1) if (
        one) else None
