"""What a line leaves out because the words beside it say it (``DEBILGI_THOUGHT_PARTS``).

A comma between two clauses is often not written («Света сказала что Игорь уволился»), and the
second of two like clauses says only what is new in it («Дима не купил телефон, а Рома купил»,
«…, а Рома нет», «Петя любит чай, а Оля кофе», «Белый хлеб свежий, а чёрный чёрствый»). All are
put back from the line itself before a thought of it is kept.
"""

from __future__ import annotations

import re
from dataclasses import replace

from debilgi.language.productive_nlg import ConceptLexeme

SAID_THROUGH = "said_through"
_TURNS = {"нет": False, "да": True, "тоже": None, "также": None}
# before these words a subordinate one is part of them, or begins the line's own question
_HOLDS_ON = frozenset({"а", "и", "но", "или", "ну", "не", "ни", "то", "тем", "так", "потому", "да",
                       "лишь", "только", "даже", "как", "вот", "кое", "за", "на", "по", "с", "о",
                       "об", "в", "к", "от", "до", "из", "у", "для", "про", "без", "через", "со"})


def with_commas(text: str) -> str:
    """The line with a comma before a subordinate word that stands between two doings, each with
    a form of its own, and has none."""
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY
    from debilgi.language.structured_utterance import _SUBORDINATE_MARKERS

    text = re.sub(r"(?i)^\s*то есть,?\s+(?=\S)", "", text)  # it only leads the line in
    if not re.search(r"\sи\s", text):
        text = re.sub(r"(?i),?\s+а также\s+(?=\w)", " и ", text)  # «хлеб, а также сыр»
    text = re.sub(r"(?i)(?<![\s,]а)(?<![\s,]и)(?<![\s,]но)(?<=\w)\s+также\s+(?=\w)", " ", text)
    words = list(re.finditer(r"[^\W_]+(?:-[^\W_]+)*", text))
    low = [w.group().casefold() for w in words]
    if len(words) < 4 or not set(low[1:]) & set(_SUBORDINATE_MARKERS):
        return text

    def does(i: int) -> bool:
        first = next(iter(DEFAULT_MORPHOLOGY.parse_word(low[i])), None)
        return first is not None and first.part_of_speech == "verb" and bool(
            first.tense) and first.is_known

    def is_so(i: int) -> bool:
        """«Аня права»: a quality told of someone is as good as a doing."""
        return low[i - 1] not in _HOLDS_ON and any(
            "ADJS" in r.grammemes or "PRTS" in r.grammemes for r in
            DEFAULT_MORPHOLOGY.parse_word(low[i])) and any(
            r.case == "nominative" and r.part_of_speech in {"noun", "pronoun"}
            for r in DEFAULT_MORPHOLOGY.parse_word(low[i - 1]))

    def apart(i: int) -> bool:
        return bool(re.search(r"[,.;:!?()«»\"—–]", text[words[i - 1].end():words[i].start()]))

    put = []
    for i in range(1, len(words) - 1):
        if low[i] not in _SUBORDINATE_MARKERS or apart(i) or low[i - 1] in _HOLDS_ON or (
                low[i] in {"пока", "раз", "хоть", "будто", "словно"}):
            continue
        start = next((k for k in range(i - 1, 0, -1) if apart(k)), 0)
        end = next((k for k in range(i + 1, len(words)) if apart(k)), len(words))
        # the doing before stands close: «сказала что», «знаю что», «ушёл когда»
        if any(does(k) for k in range(max(start, i - 3), i)) and any(
                does(k) or k > i + 1 and is_so(k) for k in range(i + 1, end)):
            put.append(words[i - 1].end())
    for at in reversed(put):
        text = f"{text[:at]},{text[at:]}"
    return text


def with_things(text: str) -> str:
    """«Старый кот спит, а молодой играет»: a quality that stands alone where a thing would is
    that of the thing the clause before gave another quality, and the thing is put back by it."""
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY

    words = list(re.finditer(r"[^\W_]+(?:-[^\W_]+)*", text))
    if len(words) < 4 or not re.search(r"[,;]|\w\s+(?:а|но|и)\s", text) or "?" in text:
        return text
    reads = [DEFAULT_MORPHOLOGY.parse_word(w.group().casefold()) for w in words]

    def described(i: int) -> list:
        return [r for r in reads[i] if "ADJF" in r.grammemes and "Apro" not in r.grammemes]

    def quality(i: int) -> list:
        return described(i) if i < len(words) and reads[i] and (
            reads[i][0].part_of_speech == "adjective") else []

    def does(i: int, *parts: str) -> bool:
        return bool(reads[i]) and any(
            p in reads[i][0].grammemes for p in ("VERB", "ADJS", "PRTS", *parts))

    def between(i: int) -> str:
        return text[words[i - 1].end():words[i].start()]

    # where each clause begins: after a mark, or with «а», «но»
    begins = [0, *(i for i in range(1, len(words)) if re.search(r"[,.;:!?—–]", between(i)) or
                   words[i].group().casefold() in {"а", "но", "зато"})]
    put = []
    for i in range(len(words) - 4):
        # «чёрный и красный фосфор нетоксичны»: one thing with two qualities is two things
        pair = quality(i), quality(i + 2)
        if all(pair) and words[i + 1].group().casefold() == "и" and not i and any(
                n.part_of_speech == "noun" and n.number == "singular" and all(any(
                    a.case == n.case == "nominative" and a.gender == n.gender
                    and a.number == n.number for a in p) for p in pair)
                for n in reads[i + 3][:3]) and any(
                    does(k) and reads[k][0].number == "plural" for k in range(i + 4, len(words))):
            put.append((words[i].end(), words[i].end(), " " + words[i + 3].group()))
    for start in begins[1:]:
        end = next((b for b in begins if b > start), len(words))
        first = start + (words[start].group().casefold() in {"а", "но", "зато", "и"})
        alone = [i for i in range(first, end) if quality(i) and not any(
            r.part_of_speech == "noun" for k in range(i + 1, end) if k == i + 1 or quality(i + 1)
            for r in reads[k][:1])]
        opens = [i for i in alone if i == first or i == first + 2 and first in alone
                 and words[i - 1].group().casefold() == "и"]
        rest = range(opens[-1] + 1, end) if opens else ()
        if opens and any(does(k, "ADJF", "COMP") for k in rest):
            found, case = opens, "nominative"
        else:  # «…, а Петя любит чёрный»
            found, case = [i for i in alone if i > first and i + 1 == end and any(
                "tran" in r.grammemes and "VERB" in r.grammemes for r in reads[i - 1][:1])
                ], "accusative"
        before = max((b for b in begins if b < start), default=0)
        things = [(k, n, a) for k in range(before + 1, start) for n in reads[k][:4]
                  for a in described(k - 1) if n.part_of_speech == "noun"
                  and n.case == a.case == case and n.number == a.number and (
                      n.number == "plural" or n.gender == a.gender)]
        if len({k for k, *_ in things}) != 1 or not any(does(k, "ADJF") for k in range(
                before, start) if k != things[0][0] - 1):
            continue
        k, thing, had = things[0]
        for i in found:
            if any(r.case == case and r.number == thing.number and r.lemma != had.lemma and (
                    r.number == "plural" or r.gender == thing.gender) for r in quality(i)):
                put.append((words[i].end(), words[i].end(), " " + words[k].group()))
                if len(opens) > 1 and i == first and between(i).strip() == ",":
                    # «…, чёрный и красный нетоксичны»: what is told of two is a line of its own
                    put += [(words[i - 1].end(), words[i].start() + 1, ". " + words[
                        i].group()[:1].upper())]
    for at, past, said in sorted(put, reverse=True):
        text = text[:at] + said + text[past:]
    return text


_CASES = ("nominative", "genitive", "dative", "accusative", "instrumental", "prepositional")
_PERSONS = {"я": ("first", "singular"), "ты": ("second", "singular"), "мы": ("first", "plural"),
            "вы": ("second", "plural")}


def _pieces_of(clause: str) -> list | None:
    """(words, kind, preposition, cases, the reading it goes by) of each piece of a clause, or
    ``None`` when a word of it has no plain place there."""
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY

    pieces, now, prep = [], [], None
    for word in clause.split():
        low = word.casefold()
        reads = [r for r in DEFAULT_MORPHOLOGY.parse_word(low)][:6]
        first = reads[0] if reads else None
        nouns = [r for r in reads if r.part_of_speech in {"noun", "pronoun"} and r.case in _CASES]
        if low.isdigit() or first is not None and "NUMR" in first.grammemes:
            if len(now) != bool(prep):
                return None
            pieces.append(([*now, word], "number", prep, frozenset(), None))  # «за 3000»
            now, prep = [], None
        elif first is None or not re.fullmatch(r"[^\W\d_]+(?:-[^\W\d_]+)*", word) or low in {
                "не", "ни", "это", "нет", "да", "так", "вот"}:
            return None
        elif first.part_of_speech == "preposition":
            if now or prep:
                return None
            now, prep = [word], low
        elif "VERB" in first.grammemes and not now:
            pieces.append(([word], "verb", None, frozenset(), first))
        elif nouns and nouns[0].score >= 0.05 and first.part_of_speech in {"noun", "pronoun"}:
            cases = frozenset(r.case for r in nouns if not prep or r.case != "nominative")
            behind = pieces[-1] if pieces and not now else None
            if behind and behind[1] == "number" and "genitive" in cases:
                behind[0].append(word)  # «25 лет»
            elif behind and behind[1] == "thing" and cases == {"genitive"}:
                behind[0].append(word)  # «брат Оли»
            else:
                pieces.append(([*now, word], "thing", prep, cases, nouns[0]))
            now, prep = [], None
        elif first.part_of_speech == "adjective" and "ADJF" in first.grammemes:
            now.append(word)
        elif first.part_of_speech == "adverb" and not now and "Prdx" not in first.grammemes:
            pieces.append(([word], "how", None, frozenset(), None))
        else:
            return None
    return None if now else pieces


def with_doing(text: str) -> str:
    """«Петя любит чай, а Оля кофе», «Мне 25 лет, а брату 19»: what the second says anew stands in
    the place of what the first said there, and the rest of the first is said of it too."""
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY

    said = r"[^,.;:!?()«»\"—–]+"
    whole = re.fullmatch(rf"\s*({said}(?:,\s*а\s+{said})+)[.!]?\s*", text)
    if whole is None:
        return text
    told, *others = re.split(r",\s*а\s+", whole[1])
    first = _pieces_of(told)
    if first is None:
        return text
    doing = [i for i, p in enumerate(first) if p[1] == "verb"]
    if len(doing) > 1 or not doing and not any(p[1] == "number" for p in first):
        return text
    said = [told]
    for other in others:
        anew = _pieces_of(other)
        if anew is None or len(anew) < 2 or any(p[1] in {"verb", "how"} for p in anew):
            return text

        def places(k: int, start: int, anew=anew) -> list[tuple[int, ...]]:
            if k == len(anew):
                return [()]
            return [(i, *rest) for i in range(start, len(first)) if anew[k][1] == first[i][1]
                    and (anew[k][2] == first[i][2] or {
                        anew[k][2], first[i][2]} == {"в", "на"}) and (
                        # (only the one who does stands in the nominative alone)
                        anew[k][1] == "number" or (anew[k][3] & first[i][3]) - (
                            {"nominative"} if any("nominative" in p[3] for p in first[:i])
                            else set()))
                    for rest in places(k + 1, i + 1)]

        found = places(0, 0)
        if len(found) != 1:
            return text  # it is not said the same way, or can stand in two places
        put = [list(p[0]) if p[1] != "how" else [p[0][0].casefold()] for p in first]
        for piece, i in zip(anew, found[0], strict=True):
            alone = 1 + bool(piece[2])
            put[i] = piece[0] if piece[1] != "number" or len(piece[0]) > alone else [
                *piece[0], *put[i][alone:]]
        who = next((k for k, i in enumerate(found[0]) if anew[k][1] == "thing" and not (
            anew[k][2]) and "nominative" in anew[k][3] & first[i][3]), None)
        if doing:
            if who is None:
                return text
            verb, one = first[doing[0]][4], next(r for r in DEFAULT_MORPHOLOGY.parse_word(
                anew[who][0][-1].casefold()) if r.case == "nominative" and r.part_of_speech in {
                    "noun", "pronoun"})
            person, number = _PERSONS.get(one.lemma, ("third", one.number or "singular"))
            form = {"number": number, "gender": one.gender} if verb.tense == "past" else {
                "number": number, "person": person}
            if form.get("number") == "plural" or not form.get("gender"):
                form.pop("gender", None)
            does = DEFAULT_MORPHOLOGY.inflect(verb.lemma, tense=verb.tense, **form)
            if not does or verb.tense == "past" and number == "singular" and "gender" not in form:
                return text
            put[doing[0]] = [does]
        said.append(" ".join(" ".join(p) for p in put))
    return ", а ".join(said) + "."


def said_through(line: str, thoughts, read) -> tuple:
    """The thoughts of a line with what its second clause leaves to the first put back."""
    from debilgi.language.semantic_graph import proposition_key

    thoughts = tuple(thoughts)
    if len(thoughts) == 2:
        one, other = thoughts
        held = {d.role: d for d in one.dependencies}
        own = {d.role: d.argument for d in other.dependencies}
        if (one.clause_kind == other.clause_kind == "statement"
                and one.predicate.lemma == other.predicate.lemma != "быть"
                and set(own) == {"subject"} and "subject" in held and len(held) > 1
                and held["subject"].argument.head.lemma != own["subject"].head.lemma
                and not {"content", "condition", "unread"} & set(held)):
            return one, replace(
                other, evidence=(*other.evidence, SAID_THROUGH), dependencies=(
                    *other.dependencies, *(d for d in one.dependencies if d.role != "subject")))
        return thoughts
    if len(thoughts) != 1 or thoughts[0].clause_kind != "statement" or (
            thoughts[0].predicate_class != "lexical"):
        return thoughts
    told = thoughts[0]
    tail = re.search(r"(?i)[,.;]?\s+(а|и|но|зато)\s+([^,.;:!?]+?)\s+(нет|да|тоже|также)"
                     r"\s*[.!)]*\s*$",
                     line)
    if tail is None:
        return thoughts
    # who it is said of now, read where nothing but them is said
    found = [d.argument for form in ("спит", "спят") for t in read(f"{tail[2]} {form}")
             for d in t.dependencies if len(t.dependencies) == 1 and d.role == "subject"]
    if not found:
        return thoughts
    who = found[0]
    living = dict(who.head.features).get("animacy")
    places = [d for d in told.dependencies if d.role in {"subject", "direct_object"}
              and not d.argument.preposition
              and (d.argument.head.part_of_speech == "pronoun"
                   or dict(d.argument.head.features).get("animacy") == living)]
    if len(places) != 1 or places[0].argument.head.lemma == who.head.lemma:
        return thoughts  # «Петя любит Олю, а Вася нет»: either may be meant
    says = _TURNS[tail[3].casefold()]
    if says is not None and says != told.negated:
        return thoughts  # «купил, а Рома да» sets nothing against what was told
    new = replace(told, negated=told.negated if says is None else not says, evidence=(
        *told.evidence, SAID_THROUGH), dependencies=tuple(
        replace(d, argument=replace(who, grammatical_case=d.argument.grammatical_case))
        if d is places[0] else d for d in told.dependencies))
    return (told, new) if proposition_key(new) != proposition_key(told) else thoughts


_JOINS = re.compile(r"(?i)\s*,\s*(?:(?:а|и|но|да|зато)\s+)?|\s+(?:и|но)\s+")
SAME_DOER = "same_doer"


def _as_many_more(piece: str, who) -> str:
    """«вышли 6 человек, а вошли 4»: four of those counted before."""
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY
    from debilgi.language.scales import _counted_as

    said = re.fullmatch(r"(?:а\s+|и\s+|потом\s+)*(\w+)\s+(\d+)", piece.strip().casefold())
    if said is None or not any(m.part_of_speech == "number" for m in who.modifiers):
        return ""
    case, number = min(_counted_as(said[2]))
    thing = DEFAULT_MORPHOLOGY.inflect(who.head.lemma, case=case, number=number)
    return f"{said[1].capitalize()} {said[2]} {thing}." if thing else ""


def by_the_same(line: str, thoughts, read, has) -> tuple:
    """«Петя отдал Оле ключ, а потом нашёл хлеб»: the thoughts of a line and, where a doing in it
    names no one who does it, that doing by whoever did the one before. ``has`` reads a clause of
    what someone has."""
    from debilgi.language.structured_utterance import (
        _SUBORDINATE_MARKERS,
        analyze_structured_utterance,
    )

    thoughts = tuple(thoughts)
    said = line.strip().rstrip(" .!…)")
    pieces = _JOINS.split(said)
    if not thoughts or len(pieces) < 2 or re.search(
            r"[?:;—–«»\"(]|[.!]\s", re.sub(r"\b[^\W\d_]\.(?=\s)", "", said)) or any(
            t.clause_kind != "statement" for t in thoughts):
        return thoughts
    who, found = None, list(thoughts)
    for piece in pieces:
        tokens = analyze_structured_utterance(piece).tokens
        if any(t.lemma in _SUBORDINATE_MARKERS for t in tokens):
            return thoughts  # whose doing it is may be told inside another
        doing = [t for t in tokens if t.part_of_speech == "verb" and "INFN" not in t.grammemes
                 ] or [t for t in tokens if t.surface.casefold() == "было"]
        if len(doing) != 1 or "impr" in doing[0].grammemes:
            if doing:
                who = None
            continue
        form = dict(doing[0].grammatical_features)
        own = [t for t in found if t.predicate.surface.casefold() == doing[0].surface.casefold()]
        doers = [d.argument for t in own for d in t.dependencies if d.role == "subject"
                 and d.argument.head.surface.casefold() in piece.casefold().split()]
        if doers:
            who = doers[0] if len(own) == 1 else None
            if who is not None and form.get("tense") == "past" and form.get("gender"):
                # («Саша нашла»: the doing tells who is meant by a name that is his and hers)
                who = replace(who, head=replace(who.head, features=tuple(sorted({
                    **dict(who.head.features), "gender": form["gender"]}.items()))))
            continue
        if not own and who is not None and (many := _as_many_more(piece, who)) and len(
                more := has(many)) == 1:
            found.append(more[0])
            continue
        if not own and doing[0].lemma in {"быть", "было"} and re.match(
                r"(?i)(?:\w+\s)?у\s", piece) and len(alone := has(piece)) == 1 and (
                alone[0].clause_kind == "statement"):
            found.append(alone[0])  # («…, а у бабушки было 20 пирожков»: a clause of its own)
            who = None
            continue
        others = [t for t in tokens if _may_do(t, form)] or [
            # «…, и выделяется много энергии»: so much of a thing does it as well
            b for a, b in zip(tokens, tokens[1:], strict=False)
            if (a.part_of_speech == "number" or a.lemma in {"много", "мало", "несколько"})
            and b.part_of_speech in {"noun", "adjective"} and "tran" not in doing[0].grammemes]
        if len(others) == 1 and "tran" in doing[0].grammemes and _done_to(others[0]) and (
                others[0].index > doing[0].index) and dict(
                    who.head.features if who else ()).get("animacy") != "inanimate":
            others = []  # («…, а потом нашёл хлеб»: it is the bread that was found)
        if who is None or doing[0].lemma == "быть" or not _does_as(who, form) or others:
            who = None
            continue
        name = " ".join(w.surface for w in (*who.modifiers, who.head, *who.postmodifiers))
        at = line.casefold().find(name.casefold())
        name = line[at:at + len(name)] if at >= 0 else name  # (a name keeps its capital)
        told = read(f"{name} {piece}.")
        if not told and len(own) == 1 and any(d.role == "subject" for d in own[0].dependencies):
            told = (replace(own[0], dependencies=tuple(  # (it was read, only the one was not told)
                replace(d, argument=who) if d.role == "subject" else d
                for d in own[0].dependencies)),)
        if len(told) != 1 or told[0].clause_kind != "statement" or not any(
                d.role == "subject" and d.argument.head.lemma == who.head.lemma
                for d in told[0].dependencies):
            continue
        found = [t for t in found if t not in own]  # (it had been taken for the speaker's)
        found.append(replace(told[0], evidence=(*told[0].evidence, SAME_DOER)))
    return tuple(found)


def as_told(line: str, thoughts) -> tuple:
    """The thoughts of a line in the order they are told in."""
    low = line.casefold()
    return tuple(sorted(thoughts, key=lambda t: low.find(t.predicate.surface.casefold())))


def each_clause(line: str, read) -> tuple:
    """The thoughts of a line of clauses set beside one another, when each is read by itself."""
    from debilgi.language.structured_utterance import (
        _SUBORDINATE_MARKERS,
        analyze_structured_utterance,
    )

    said = line.strip().rstrip(" .!…)")
    pieces = re.split(r"(?i)\s*,\s*(?:(?:а|и|но|зато)\s+)?", said)
    if len(pieces) < 2 or re.search(r"[?:;—–«»\"(]|[.!]\s", said):
        return ()
    found = []
    for piece in pieces:
        tokens = analyze_structured_utterance(piece).tokens
        if any(t.lemma in _SUBORDINATE_MARKERS for t in tokens) or not any(
                t.part_of_speech == "verb" for t in tokens):
            return ()
        alone = read(f"{piece[:1].upper()}{piece[1:]}.")
        if not alone or any(t.clause_kind != "statement" for t in alone):
            return ()
        found += alone
    return tuple(found)


def _does_as(who, form) -> bool:
    """The doing stands in the form that this one would do it in."""
    of = dict(who.head.features)
    if who.preposition or who.head.part_of_speech not in {"noun", "pronoun"} or (
            form.get("number") and of.get("number") and form["number"] != of["number"]):
        return False
    if form.get("tense") == "past":
        return form.get("number") == "plural" or form.get("gender") == of.get("gender") or (
            who.head.lemma in {"я", "ты"})
    return form.get("person") in {None, _PERSONS.get(who.head.lemma, ("third",))[0]}


def _done_to(token) -> bool:
    """A thing, no one living, whose form says as well what the doing is done to."""
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY

    named = [r for r in DEFAULT_MORPHOLOGY.parse_word(token.surface.casefold())
             if r.part_of_speech == "noun" and r.case in {"nominative", "accusative"}]
    return any(r.case == "accusative" for r in named) and not any(
        "anim" in r.grammemes for r in named)


def _may_do(token, form) -> bool:
    """A word that may itself be who does it («…, а потом пришла мама»)."""
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY

    return any(r.case == "nominative" and r.part_of_speech in {"noun", "pronoun"} and r.is_known
               and r.score >= 0.05 and r.number in {None, form.get("number")} and (
                   form.get("tense") != "past" or form.get("number") == "plural"
                   or r.gender in {None, form.get("gender")})
               for r in DEFAULT_MORPHOLOGY.parse_word(token.surface.casefold())
               if token.part_of_speech in {"noun", "pronoun"})


def in_degree(line: str, read) -> tuple:
    """«Петя самый умный»: the word that says how far a quality goes is put beside the quality,
    once the line is read without it."""
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY

    words = list(re.finditer(r"[^\W\d_]+", line))
    for word, after in zip(words, words[1:], strict=False):
        first = next(iter(DEFAULT_MORPHOLOGY.parse_word(word.group().casefold())), None)
        quality = next(iter(DEFAULT_MORPHOLOGY.parse_word(after.group().casefold())), None)
        if first is None or quality is None or first.lemma != "самый" or (
                quality.part_of_speech not in {"adjective", "participle"}):
            continue
        thoughts = read(line[:word.start()] + line[after.start():])
        said = after.group().casefold()
        if len(thoughts) == 1 and any(
                d.role == "predicate_complement" and d.argument.head.surface.casefold() == said
                for d in thoughts[0].dependencies):
            degree = ConceptLexeme(first.lemma, word.group().casefold(), first.part_of_speech, (
                ("case", first.case), ("gender", first.gender), ("number", first.number)))
            return (replace(thoughts[0], dependencies=tuple(
                replace(d, argument=replace(d.argument, modifiers=(degree, *d.argument.modifiers)))
                if d.role == "predicate_complement" else d for d in thoughts[0].dependencies)),)
    return ()


_WHOSE = {"его": ("singular", {"masculine", "neuter"}), "её": ("singular", {"feminine"}),
          "ее": ("singular", {"feminine"}), "их": ("plural", None)}


WHO_BEFORE = re.compile(r"(?i)\b(он|она|они|него|неё|нее|ему|ей|них|им)\b")
_WHO = {"он": ("singular", "masculine"), "она": ("singular", "feminine"), "они": ("plural", None)}


# where a thing is spoken of, and not only where or how something was («в итоге»)
_SPOKEN_OF = frozenset({"subject", "direct_object", "indirect_object", "topic"})


def who_it_was(line: str, thoughts) -> tuple:
    """«Петя дома. Потом он ушёл.»: who «он» is was named before, in the same message. It is put in
    where one alone can be meant; where two can, it stays open."""
    from debilgi.language.why_so import meant as by_cause

    thoughts, told = tuple(thoughts), []
    if len(thoughts) < 2 or not WHO_BEFORE.search(line):
        return thoughts
    for thought in thoughts:
        roles = {d.role for d in thought.dependencies}
        own = {d.argument.head.lemma for d in thought.dependencies}
        places = []
        for d in thought.dependencies:
            head = d.argument.head
            if head.part_of_speech != "pronoun" or head.lemma not in _WHO or (
                    d.role not in {"subject", "indirect_object", "topic"}) or (
                    d.argument.modifiers or d.argument.postmodifiers):
                places.append(d)
                continue
            number, gender = _WHO[head.lemma]
            meant = {}
            for role, one in ((a.role, a.argument) for t in told for a in t.dependencies):
                features = dict(one.head.features)
                # (what one is said to be is no other one: «Вы хитрец»)
                if (role != "predicate_complement"
                        and one.head.part_of_speech == "noun" and one.head.lemma not in own
                        and features.get("number", "singular") == number
                        and (gender is None or features.get("gender") == gender)
                        # what does something to a thing, or has it, is someone
                        and ("direct_object" not in roles and d.role == "subject"
                             or features.get("animacy") == "animate")):
                    meant[one.head.lemma] = one if role in _SPOKEN_OF else None
            # («Маша пошла в школу, потом она уехала»: who does things is no school)
            someone = [k for k, one in meant.items() if one is not None and dict(
                one.head.features).get("animacy") == "animate"]
            if d.role == "subject" and thought.predicate.lemma != "быть" and len(someone) == 1 and (
                    all(one is None for k, one in meant.items() if k not in someone)):
                meant = {someone[0]: meant[someone[0]]}
            if len(meant) > 1 and d.role == "subject" and (one := by_cause(told[-1], thought, [
                    a.argument for a in told[-1].dependencies
                    if a.argument.head.lemma in meant])) is not None:
                meant = {one.head.lemma: one}  # («… не влез в шкаф, потому что он большой»)
            if len(meant) != 1 or None in meant.values():
                places.append(d)
                continue
            (one,) = meant.values()
            places.append(replace(d, argument=_in_case(one, d.argument)))
        told.append(thought if tuple(places) == thought.dependencies else replace(
            thought, dependencies=tuple(places), evidence=(*thought.evidence, SAID_THROUGH)))
    return tuple(told)


def _in_case(one, place):
    """The one meant, in the form of the pronoun it stands for."""
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY

    case = place.grammatical_case or dict(place.head.features).get("case") or "nominative"
    number = dict(one.head.features).get("number") or "singular"
    said = DEFAULT_MORPHOLOGY.inflect(one.head.lemma, case=case, number=number)
    return replace(one, preposition=place.preposition, grammatical_case=place.grammatical_case,
                   head=replace(one.head, surface=said or one.head.surface, features=tuple(sorted({
                       **dict(one.head.features), "case": case}.items()))))


def whose_it_was(line: str, thoughts) -> tuple:
    """«Марина живёт в Омске, а её брат живёт в Туле»: whose brother he is stands in the clause
    before.  It is put in where one thing there alone can be meant; where two can, it stays open.
    """
    from debilgi.language.semantic_graph import _as_possessor

    thoughts, told = tuple(thoughts), []
    if len(thoughts) < 2 or not re.search(r"(?i)\b(его|её|ее|их)\b", line):
        return thoughts
    words = [w.casefold() for w in re.findall(r"[\w-]+", line)]

    def at(surface: str) -> int:
        first = surface.casefold().split()[0]
        return words.index(first) if words.count(first) == 1 else len(words)

    for thought in thoughts:
        places = []
        for d in thought.dependencies:
            thing = d.argument
            who = next((m for m in thing.modifiers if m.surface.casefold() in _WHOSE), None)
            if who is None or thing.postmodifiers:
                places.append(d)
                continue
            number, genders = _WHOSE[who.surface.casefold()]
            living = dict(thing.head.features).get("animacy") == "animate"
            meant = {}
            for one in (a.argument for t in told for a in t.dependencies):
                features = dict(one.head.features)
                if (one.head.part_of_speech == "noun" and not one.head.lemma.isdigit()
                        and features.get("number", "singular") == number
                        and (genders is None or features.get("gender") in genders)
                        # someone's brother or wife is no house's
                        and (not living or features.get("animacy") == "animate")
                        and at(one.head.surface) < at(who.surface)):
                    meant[one.head.lemma] = one
            if len(meant) != 1:
                places.append(d)
                continue
            (one,) = meant.values()
            places.append(replace(d, argument=replace(
                thing, modifiers=tuple(m for m in thing.modifiers if m is not who),
                postmodifiers=_as_possessor(replace(one, preposition=None)))))
        told.append(thought if tuple(places) == thought.dependencies else replace(
            thought, dependencies=tuple(places), evidence=(*thought.evidence, SAID_THROUGH)))
    return tuple(told)
