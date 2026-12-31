"""A line is not lost because of one piece of it (``DEBILGI_THOUGHT_PARTS``).

What the reader has no place for is neither thrown away nor passed over in silence: it stays with
the thought word for word. A mark that no word is («№ 42-П», «от 12.03.2026», «Омега» in quotes)
belongs to the thing it stands after and is said with it. A piece of words («в течение 15 дней»)
is held as an ``unread`` part of the thought, so an answer repeats it and nobody takes the rest for
the whole. A piece that may turn the meaning over (a denial, a condition, «только») is never set
aside: such a line stays unread, and so does a question, since what is asked would change.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, replace

from debilgi.language.joined import TOLD_AS, TOLD_TOGETHER, together
from debilgi.language.left_out import in_degree
from debilgi.language.time_spans import TIME

UNREAD = "unread"
_MOST_PIECES = 2
# where a line stands in a list, which says nothing of what it tells
_ORDER = re.compile(r"^\s*(?:\d+(?:\.\d+)*[.)]|[-–—•*])\s+")
_QUOTED = r"[«\"“][^«»\"“”]{1,60}[»\"”]"
_CODE = r"(?=[\w./-]*\d)[\w./-]*\w%?"
_MARK = re.compile(
    rf"(?:\s+от\s+\d[\d./-]*\d(?:\s*г\.)?|\s*\([^()]{{1,60}}\)|\s+№\s*[\w./-]*\w|\s+{_QUOTED}"
    rf"|\s+(?:[А-ЯЁA-Z]\.\s?){{1,2}}(?=\W|$)|\s+\d+(?:[./-]\w+)+(?=\s|$)"
    rf"|\s+(?:[A-Z][A-Za-z\d]{{0,5}}|[a-z])(?:[+\u2013\u2014-]+(?!\w))?(?=\s*(?:[\s,.;:!?)]|$))"
    rf"|\s+{_CODE}(?!\s*,\s*\d)(?=\s*(?:[,.;:!?)]|$)))")
_THOUSANDS = re.compile(r"(?<![\d.,])\d{1,3}(?:[ \u00a0]\d{3})+(?!\d)")
_SHORTENED = re.compile(r"\b[^\W\d_]*[А-ЯЁA-Z]{2}[^\W\d_]*\b")
# «ООО»: three letters alike are a drawn-out sound to the reader, so a short name of the same
# kind that is none stands in for it while the line is read
_DRAWN = re.compile(r"(?<!\w)(?:О{3}|O{3})(?!\w)")
_STANDS_IN = "ТОО"
_DATE = re.compile(r"\d{1,2}[.]\d{1,2}[.]\d{4}")
_NUMBER = re.compile(r"\d[\d.,]*%?")
_NAMES = frozenset({"Name", "Surn", "Patr", "Geox"})
# A sentence ends at «!» and «?», and at a full stop after a word or a number inside the line:
# «А.С.» and the «3.» that opens a point of a list end none.
_SENTENCE = re.compile(
    r"(?:(?<=[!?…])|(?<=[^\W\d_]{2}[.])|(?<=[^\W_]\s\d[.])|(?<=[^\W_]\s\d\d[.])"
    r"|(?<=[^\W_]\s\d{4}[.]))\s+(?!(?<=\d[.]\s)\d)"  # «5. 45» is one number
    r"|(?:(?<=\d\sг[.])|(?<=\dг[.]))\s+(?=[А-ЯЁA-Z])"  # «… 2026 г. Оплата …»
    r"|(?:(?<=[)»”\"][.])|(?<=г[.][.]))\s+(?=[«А-ЯЁA-Z])")  # «… (1288). Регион …»
_TO_NUMBER = re.compile(r"(?<!\d)\s\(?[^\W\d_]{1,5}\.$")  # (no «24 см.»)
_ITS_NUMBER = re.compile(r"\d+(?!\.\s+[A-ZА-ЯЁ])\b")  # (no «4. Счёт …», the next of a list)
_WORD_BEFORE = re.compile(r"[^\W\d_][\w-]*$")
_BOUND = frozenset({"verb", "conjunction", "particle", "predicate", "interjection", "gerund",
                    "participle", "adverb"})


def _none_open(text: str) -> list[str]:
    """The text at its full stops, but for one within brackets, or between a short word and its
    number («как видно (рис. 3), …», «в табл. 2 дано …»)."""
    found, start = [], 0
    for end in _SENTENCE.finditer(text):
        said = text[start:end.start()]
        if (said.count("(") > said.count(")") and ")" in text[end.end():end.end() + 60]
                or _TO_NUMBER.search(said) and _ITS_NUMBER.match(text, end.end())):
            continue
        found.append(said)
        start = end.end()
    return [*found, text[start:]]


# «композитора . В монографии», «ушёл.Потом»: a stop is by its word, and the next line apart
_AWAY = re.compile(r"(?<=[^\W_]|[)»”\"])[ \t\xa0]+(?=[.,;!?](?:\s|$))")
_GLUED = re.compile(r"(?<=[а-яё]{3})\s?([.!?…])(?=[А-ЯЁ][а-яё])")


def set_right(text: str) -> str:
    """The text as its lines are told apart in it: whole pages, whole words, stops in place."""
    from debilgi.language.pages import unbroken
    from debilgi.language.torn import mended

    return _GLUED.sub(r"\1 ", _AWAY.sub("", mended(unbroken(text.strip()))))


def sentences_of(text: str) -> tuple[str, ...]:
    """The sentences of a text, each without its number in a list; «А.С.» ends none."""
    from debilgi.language.pages import entries

    return tuple(_ORDER.sub("", s) for one in entries(set_right(text)) for s in _none_open(one))


def kept_whole(thought) -> bool:
    """The thought holds a piece, a mark, a time or an amount kept as it was said."""
    return any(d.role in {UNREAD, TIME} or d.argument.head.part_of_speech == "number"
               or "count" in dict(d.argument.head.features) or any(
        m.part_of_speech == "mark" for m in d.argument.postmodifiers)
               for d in thought.dependencies)


@dataclass(frozen=True)
class Mark:
    word: str   # the word it stood right after
    count: int  # which of the same words of the line that is
    text: str


def without_marks(text: str) -> tuple[str, tuple[Mark, ...]]:
    """The line with no marks in it, and each mark with the word it stood after."""
    text = _ORDER.sub("", text)
    kept, marks, end = "", [], 0
    for found in _MARK.finditer(text):
        kept += text[end:found.start()]
        end = found.end()
        word = _WORD_BEFORE.search(kept)
        if word is None:
            kept += found.group()
            continue
        marks.append((len(kept), _mark(kept, word.group(), found.group().strip())))
    joined: list[tuple[int, Mark]] = []
    for at, mark in marks:
        if joined and joined[-1][0] == at:
            joined[-1] = (at, replace(joined[-1][1], text=f"{joined[-1][1].text} {mark.text}"))
        else:
            joined.append((at, mark))
    return kept + text[end:], tuple(mark for _, mark in joined)


def _as_mark(before: str, text: str) -> Mark | None:
    """``text`` as what is said of the last word of ``before``."""
    word = _WORD_BEFORE.search(before)
    return None if word is None else _mark(before, word.group(), text)


def _mark(before: str, word: str, text: str) -> Mark:
    said = [w.casefold() for w in re.findall(r"[^\W\d_][\w-]*", before)]
    return Mark(word.casefold(), said.count(word.casefold()), text)


def read_in_parts(text: str, read, analyze, say_back, perspective: str) -> tuple:
    """The thoughts of a line the reader gave nothing for, sentence by sentence. ``read`` reads a
    line, ``analyze`` gives its structure, ``say_back`` turns a piece to the one it is said to."""
    from debilgi.language.line_core import read_core

    sentences = sentences_of(text)

    def told(sentence: str) -> tuple:
        return (len(sentences) > 1 and read(sentence)) or read_core(
            sentence, whole, analyze, say_back, perspective) or _read_sentence(
            sentence, read, analyze, say_back, perspective)

    def whole(sentence: str) -> tuple:
        return read(sentence) or _read_sentence(sentence, read, analyze, say_back, perspective)

    def fully(sentence: str) -> tuple:
        return read(sentence) or read_core(
            sentence, whole, analyze, say_back, perspective) or _read_sentence(
            sentence, read, analyze, say_back, perspective)

    return tuple(dict.fromkeys(
        thought for sentence in sentences if sentence.strip()
        for thought in told(sentence) or _each_of_several(sentence, fully, analyze) or owed(
            sentence, fully, analyze) or in_degree(sentence, fully)))


def read_heart(text: str, read, analyze, say_back, perspective: str) -> tuple:
    """The thoughts of the hearts of the sentences of a line (``line_core``)."""
    from debilgi.language.line_core import read_core

    def whole(sentence: str) -> tuple:
        return read(sentence) or _read_sentence(sentence, read, analyze, say_back, perspective)

    return tuple(dict.fromkeys(
        thought for sentence in sentences_of(text) if sentence.strip()
        for thought in read_core(sentence, whole, analyze, say_back, perspective)
        or _read_sentence(sentence, read, analyze, say_back, perspective)))


def _span(tokens, at: int, step: int):
    """The thing beside «and» with what describes and counts it: (first, last + 1, the thing)."""
    from debilgi.language.line_core import _forms

    def of_it(i: int) -> bool:
        """So many of a thing, and of what it is: «3 тарелки каши»."""
        return i > 0 and tokens[i - 1].part_of_speech == "number" and i + 1 < len(tokens) and (
            tokens[i + 1].part_of_speech == "noun") and any(
                case == "genitive" for case, _ in _forms(tokens[i + 1], "noun"))

    i, thing = at, None
    while step < 0 < i and not re.search("[а-яё]", tokens[i].surface.casefold()) and (
            tokens[i].surface not in {",", ".", ";", "—", "–"}):
        i -= 1  # «из водорода H+ и остатка»
    while 0 <= i < len(tokens):
        part = tokens[i].part_of_speech
        if step > 0 and part == "noun" and i + 1 < len(tokens) and tokens[
                i + 1].part_of_speech == "noun" and (
                    _forms(tokens[i], "adjective") & _forms(tokens[i + 1], "noun")):
            part = "adjective"  # «и старого кирпича»
        if part == "noun" and thing is None:
            thing = i
            if step > 0:
                return at, i + 1 + of_it(i), i
        elif part == "noun" and step < 0 and i > 0 and thing == i + 1 and of_it(i):
            thing = i  # «2 тарелки супа и …»
        elif step > 0 and part == "preposition" and i > at and i + 2 < len(tokens) and tokens[
                i + 1].part_of_speech == "pronoun" and tokens[
                    i - 1].part_of_speech in {"adjective", "participle"}:
            i += 1  # «образованные из них вещества»
        elif step > 0 and part == "pronoun" and i > at and i + 1 < len(tokens) and tokens[
                i - 1].part_of_speech == "participle":
            pass  # «вызванные ими болезни»
        elif part not in {"adjective", "participle", "number"}:
            break
        i += step
    return None if thing is None else (i + 1, at + 1, thing)


def _each_of_several(text: str, read, analyze) -> tuple:
    """«Мама и папа купили торт», «разводит кур, собак и свиней»: what is told of things joined by
    «and» is told of each. The line is read with one of them at a time, and is believed only when
    all hold the same place in the same thought."""
    from debilgi.language.semantic_graph import _token_starts

    structure = analyze(text)
    tokens, starts = structure.tokens, _token_starts(structure)
    joins = [t.index for t in tokens if t.surface.casefold() == "и"]
    if len(joins) != 1 or not starts:
        return ()
    at = joins[0]
    left, right = _span(tokens, at - 1, -1), _span(tokens, at + 1, 1)
    if left is None or right is None:
        return ()
    spans = [left, right]
    while spans[0][0] > 1 and tokens[spans[0][0] - 1].surface == "," and (
            before := _span(tokens, spans[0][0] - 2, -1)) is not None and _alike(
                tokens[before[2]], tokens[right[2]]):
        spans.insert(0, before)

    def end(i: int) -> int:
        return starts[i] + len(tokens[i].surface)

    past = right[1]  # what stands after the last of them is its own: «остатка A—»
    while past < len(tokens) and re.fullmatch(r"[a-z\d]+|[+—–-]", tokens[past].surface) and (
            past > right[1] or tokens[past].surface.isalnum()):
        past += 1
    opens, rest = text[:starts[spans[0][0]]], text[end(past - 1):]
    stops = [*(s[0] - 1 for s in spans[1:]), past]  # the mark or the word after each
    lines = [opens + text[starts[span[0]]:end(stop - 1)] + rest
             for span, stop in zip(spans, stops, strict=True)]
    doing = [t for t in tokens if t.part_of_speech == "verb" and "INFN" not in t.grammemes] or [
        t for t in tokens if {"ADJS", "PRTS"} & set(t.grammemes)]  # «Петя и Оля правы»
    many = len(doing) == 1 and dict(doing[0].grammatical_features).get("number") == "plural"
    # before the doing they are those who do it; after it they may be, or what it is done to
    ways = (True,) if many and doing[0].index > at else (False, True) if many and (
        # («нашли 100 ящиков и 5 плиток»: things found no one)
        "tran" not in doing[0].grammemes or dict(tokens[right[2]].grammatical_features).get(
            "animacy") == "animate") else (False,)
    return next(filter(None, (_told_of_each(
        text, read, lines, [tokens[s[2]] for s in spans], doing[0] if one else None)
        for one in ways)), ())


def _alike(one, other) -> bool:
    """Two things may stand in one place: some form of each is of one case."""
    from debilgi.language.line_core import _forms

    return bool({c for c, _ in _forms(one, "noun")} & {c for c, _ in _forms(other, "noun")})


def _may_follow(preposition: str, thing) -> bool:
    from debilgi.language.line_core import _forms
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY

    asked = DEFAULT_MORPHOLOGY.expected_cases(preposition)
    known = {case for case, _ in _forms(thing, "noun")}
    return not asked or not known or bool(asked & known)


def of_several(text: str, thoughts, read, analyze) -> tuple:
    """The thoughts of a line with one of a list in them told of each on the list."""
    joined = all(any(e.startswith(TOLD_TOGETHER) for e in t.evidence) for t in thoughts)
    if not thoughts or len(thoughts) > 1 and not joined or not re.search(
            r",[^,.;:!?]+\sи\s", text):
        return ()
    each = _each_of_several(text, read, analyze)
    more = len(each) > max(2, len(thoughts)) or each and each[0].clause_kind == "question"
    return each if more and thoughts[0].predicate.lemma == each[0].predicate.lemma else ()


def _told_of_each(text: str, read, lines, things, doing) -> tuple:
    """The thoughts of the line with one thing at a time, ``doing`` put in the form it has when
    one does it."""
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY

    found = []
    for line, thing in zip(lines, things, strict=True):
        if doing is not None:
            line = _said_of_one(line, doing, thing)
        thoughts = read(line) if line else ()
        if len(thoughts) != 1:
            return ()
        if doing is not None and thoughts[0].predicate.lemma != doing.lemma and any(
                r.lemma == doing.lemma for r in DEFAULT_MORPHOLOGY.parse_word(
                    thoughts[0].predicate.surface)):  # («стоит» of «стоять», as «стоят» was)
            thoughts = (replace(thoughts[0], predicate=replace(
                thoughts[0].predicate, lemma=doing.lemma)),)
        found.append((thoughts[0], [
            d.role for d in thoughts[0].dependencies
            if d.argument.head.surface.casefold() == thing.surface.casefold()]))
    (one, here), *others = found

    def rest(thought, role):
        return thought.predicate.lemma, thought.negated, {
            (d.role, d.argument.head.lemma) for d in thought.dependencies if d.role != role}

    if len(here) != 1 or any(there != here or rest(other, there[0]) != rest(one, here[0])
                             for other, there in others) or (
            doing is not None and here != ["subject"]):
        return ()
    each = tuple(t for t, _ in found)
    if any(d.argument.preposition and not _may_follow(d.argument.preposition, thing)
           for t, thing in zip(each, things, strict=True) for d in t.dependencies
           if d.role == here[0]):
        return ()  # «поездка на дачу и новая лодка»: no one goes «на новая лодка»
    if doing is not None and doing.lemma.endswith(("ся", "сь")) and not any(
            dict(d.argument.head.features).get("case") == "instrumental"
            and not d.argument.preposition for d in one.dependencies):
        # «Петя и Оля поженились» is told of the two together, «являются газами» of each; things
        # that no one is hardly do it to one another («собор и ратуша возводились»)
        from debilgi.config import thought_loose_enabled

        if not thought_loose_enabled() or any(dict(
                t.grammatical_features).get("animacy") != "inanimate" for t in things):
            return ()
        each = tuple(replace(t, evidence=(*t.evidence, "guess")) for t in each)
    if one.clause_kind == "question":
        asked = together(each, here[0]) if all(
            t.clause_kind == "question" and t.focus_role == one.focus_role != here[0]
            for t in each) else None
        return () if asked is None else (asked,)
    mark = TOLD_TOGETHER + hashlib.sha1(text.casefold().encode()).hexdigest()[:10]
    return tuple(replace(t, evidence=(*t.evidence, mark, f"{TOLD_AS}{i}"))
                 for i, t in enumerate(each))


def _said_of_one(line: str, doing, who) -> str:
    """The line with its doing in the form it has when one of the two does it."""
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY

    features, own = dict(doing.grammatical_features), dict(who.grammatical_features)
    if own.get("number") == "plural":
        return line
    asked = {"number": "singular"}
    if own.get("gender") and (features.get("tense") == "past" or (
            {"ADJS", "PRTS"} & set(doing.grammemes))):  # «Оля права»
        asked["gender"] = own["gender"]
    told = {"tense": "past"} if features.get("tense") == "past" else {}
    one = told and DEFAULT_MORPHOLOGY.inflect(doing.lemma, **told, **asked) or (
        DEFAULT_MORPHOLOGY.inflect(doing.surface, **asked))
    return re.sub(rf"(?<!\w){re.escape(doing.surface)}(?!\w)", one, line, count=1) if one else ""


def owed(text: str, read, analyze) -> tuple:
    """«Артём должен Кире 700 рублей»: a quality that is had toward someone. To whom and what are
    found as they are where the one named gives them, and stay with the quality."""
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY

    tokens = analyze(text).tokens
    short = [t for t in tokens if {"ADJS", "PRTS"} & set(t.grammemes)]
    if len(short) != 1 or any(t.part_of_speech == "verb" for t in tokens):
        return ()
    quality, features = short[0], dict(short[0].grammatical_features)
    gave = DEFAULT_MORPHOLOGY.inflect("отдал", number="plural") if (
        features.get("number") == "plural") else DEFAULT_MORPHOLOGY.inflect(
            "отдал", number="singular", gender=features.get("gender", "masculine"))
    given = read(re.sub(rf"(?<!\w){re.escape(quality.surface)}(?!\w)", gave or "", text, count=1))
    if len(given) != 1 or given[0].clause_kind not in {"statement", "question"}:
        return ()
    who = next((d for d in given[0].dependencies if d.role == "subject"), None)
    toward = [d for d in given[0].dependencies if d.role != "subject"]
    if who is None or not any(d.role == "indirect_object" for d in toward) or any(
            d.role == "direct_object" for d in toward) and quality.lemma != "должный":
        return ()
    said = who.argument.head.surface
    bare = read(f"{said} {'не ' if given[0].negated else ''}{quality.surface}.")
    if len(bare) != 1 or {d.role for d in bare[0].dependencies} != {
            "subject", "predicate_complement"}:
        return ()
    held = next(d for d in bare[0].dependencies if d.role == "predicate_complement")
    return (replace(bare[0], clause_kind=given[0].clause_kind, focus_role=given[0].focus_role,
                    dependencies=(who, held, *toward)),)


def _read_sentence(text: str, read, analyze, say_back, perspective: str) -> tuple:
    as_written: dict[str, str] = {}  # what is said back as it was written
    given = text

    def whole(found) -> str:
        said = found.group()
        as_written[re.sub(r"\s", "", said)] = said
        return re.sub(r"\s", "", said)

    text = _THOUSANDS.sub(whole, text)
    drawn = _DRAWN.search(text)
    if drawn and any(c.islower() for c in text) and _STANDS_IN not in text:
        text = _DRAWN.sub(_STANDS_IN, text)
        as_written[_STANDS_IN.casefold()] = drawn.group()
    for word in _SHORTENED.findall(text):
        as_written.setdefault(word.casefold(), word)
    plain, marks = without_marks(text)
    for line, pieces, more in (*_with_less(plain, analyze), *_opened_by_a_mark(plain, marks)):
        if line == given:
            continue  # tried already
        thoughts = read(line)
        whole_line = f"{pieces[0]}, {line}" if pieces and marks and marks[0].text.startswith(
            "№") and plain.casefold().startswith(pieces[0]) else plain
        if not thoughts or (pieces or more) and not _reads_alike(
                thoughts, analyze(whole_line)):
            continue
        if pieces and (len(thoughts) != 1 or thoughts[0].clause_kind not in {
                "statement", "content"}):
            return ()
        held = [say_back(piece, perspective) for piece in pieces]
        if None in held:
            return ()
        more = tuple(replace(m, text=_with_marks(m.text, marks)) for m in more)
        inside = {m for m in marks if any(m.word in o.text.casefold().split() for o in more)}
        every = (*marks, *more)
        thoughts, placed = _marked(thoughts, every, analyze(line))
        placed |= inside
        held = [_with_marks(piece, marks) for piece in held]
        placed |= {m for m in marks if any(
            m.word in piece.casefold().split() for piece in pieces)}
        placed |= {m for m in every if any(m.word in d.argument.head.surface.casefold().split()
                                           for t in thoughts for d in t.dependencies
                                           if d.role == "condition")}
        amounts = [m for m in every if m not in placed and _NUMBER.fullmatch(m.text)]
        if len(amounts) == 1 and len(thoughts) == 1 and (
                told := _amount(thoughts[0], amounts[0])) is not None:
            thoughts, held = (told[0],), [*held, *told[1]]
            placed |= {*amounts}
        if placed != set(every):
            return ()  # a mark whose thing was not read has nothing to stay with
        if held:
            thoughts = tuple(holding(t, held) for t in thoughts)
        return tuple(_as_written(t, as_written) for t in thoughts) if as_written else thoughts
    return ()


def nothing_lost(thoughts, text: str, say_back, perspective: str) -> tuple:
    """A piece that a comma sets apart («По договору № 42-П, Смирнова …») and that no thought of
    the line holds is kept with the thought said next to it, as what was not read."""
    from debilgi.language.structured_utterance import analyze_structured_utterance
    from debilgi.language.time_spans import without_time

    told = [t for t in thoughts if t.clause_kind in {"statement", "content"}]
    if not told or len(told) != len(thoughts) or "?" in text or "," not in text:
        return thoughts
    held = {w.casefold() for t in thoughts for d in t.dependencies for x in (
        d.argument.head, *d.argument.modifiers, *d.argument.postmodifiers)
            for w in re.findall(r"[\w-]+", f"{x.surface} {x.lemma}")}
    at = {id(t): text.casefold().find(t.predicate.surface.casefold()) for t in told}
    lost: dict[int, list[str]] = {}
    for found in re.finditer(r"[^,;:.!?…()]+", without_marks_kept(text)):
        piece = found.group().strip()
        tokens = analyze_structured_utterance(without_marks(
            piece.replace("\u2024", "."))[0]).tokens if piece else ()
        if len(tokens) < 2 or tokens[0].part_of_speech != "preposition" or (
                _phrase_end(tokens, 1) != len(tokens)) or any(
                t.part_of_speech in _BOUND - {"participle", "adverb"} for t in tokens) or not any(
                t.part_of_speech == "noun" for t in tokens) or any(
                t.surface.casefold() in held for t in tokens[1:] if t.part_of_speech in {
                    "noun", "pronoun", "adjective", "number"}) or without_time(piece):
            continue
        piece = piece[:1].lower() + piece[1:].replace("\u2024", ".")
        said = say_back(piece, perspective)
        if said is None:
            return ()
        if said.casefold() == piece.casefold():
            said = piece  # a mark keeps its letters as they were written
        lost.setdefault(id(min(told, key=lambda t: abs(at[id(t)] - found.start()))), []).append(
            said)
    # one piece not read stays with a thought; two leave too little of it read
    return tuple(holding(t, lost[id(t)]) if id(t) in lost else t for t in thoughts
                 if id(t) not in lost or len(lost[id(t)]) == 1 and not any(
                     d.role == UNREAD for d in t.dependencies))


def without_marks_kept(text: str) -> str:
    """The text with the stops inside its marks («12.03.2026», «А.С.») out of the way."""
    return re.sub(r"(?<=\w)[.](?=\w)", "\u2024", text)


def _opened_by_a_mark(plain: str, marks):
    """«По накладной № 9 склад отправил товар»: a number names the word before it and ends what
    the line opens with, so what follows begins anew."""
    if marks and marks[0].text.startswith("№") and marks[0].count == 1:
        head = re.match(rf"(?i)[^,]*?(?<!\w){re.escape(marks[0].word)}(?=\s+\w)", plain)
        if head:
            opened = head.group()[:1].lower() + head.group()[1:]
            yield plain[head.end():].strip(), (opened,), ()


def _reads_alike(thoughts, whole) -> bool:
    """Who does and what is done to in what is left of a line are so in the whole line too:
    «без подписи директора» set aside in part would make «директора» someone who does."""
    cases: dict[str, set] = {}
    for token in whole.tokens:
        cases.setdefault(token.surface.casefold(), set()).add(
            dict(token.grammatical_features).get("case"))
    for d in (d for t in thoughts for d in t.dependencies):
        seen = cases.get(d.argument.head.surface.casefold(), {None})
        if d.role == "subject" and not seen & {None, "nominative"} or (
                d.role == "direct_object" and seen == {"nominative"}):
            return False
    return True


def _as_written(thought, as_written):
    def said(word):
        text = word.surface
        for short, full in as_written.items():
            text = re.sub(rf"(?<!\w){re.escape(short)}(?!\w)", full, text)
        lemma = as_written[_STANDS_IN.casefold()].casefold() if (
            word.lemma.casefold() == _STANDS_IN.casefold() in as_written) else word.lemma
        return word if text == word.surface else replace(word, surface=text, lemma=lemma)

    return replace(thought, dependencies=tuple(replace(d, argument=replace(
        d.argument, head=said(d.argument.head),
        modifiers=tuple(said(m) for m in d.argument.modifiers),
        postmodifiers=tuple(said(m) for m in d.argument.postmodifiers)))
        for d in thought.dependencies))


def _with_less(text: str, analyze):
    """The line itself, then the line with one piece set aside, then with two: (line, pieces kept
    apart, pieces that stay as marks of the word they stood after)."""
    seen, layer = {text}, [(text, (), ())]
    yield text, (), ()
    asks = text.rstrip().endswith("?")
    for _ in range(_MOST_PIECES):
        following = []
        for line, pieces, more in layer:
            for start, end, owned, named in _pieces(line, analyze(line)):
                less = re.sub(r"\s+", " ", f"{line[:start]} {line[end:]}").strip()
                less = re.sub(r"\s+([,.;:!?])", r"\1", less)
                if less in seen or asks and not owned:  # without a piece it asks another thing
                    continue
                seen.add(less)
                piece = line[start:end]
                if owned:
                    word = _WORD_BEFORE.search(line[:start].rstrip())
                    if word is None:
                        continue
                    entry = (less, pieces, (*more, _mark(line[:start], word.group(), piece)))
                else:
                    if not start and not named:  # what opened the line opens it no more
                        piece = piece[:1].lower() + piece[1:]
                    entry = (less, (*pieces, piece), more)
                following.append(entry)
                yield entry
        layer = following


def _pieces(text: str, structure):
    """What of a line may be set aside: a preposition with what it brings along, or a noun the
    reader found no place for whose form says it neither does nor is done to. The longest come
    first, so nothing is torn in two.
    What stands between a thing and the doing is said of that thing (``owned``)."""
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY
    from debilgi.language.semantic_graph import _token_starts

    starts, tokens = _token_starts(structure), structure.tokens
    doings = [t for t in tokens if t.part_of_speech == "verb" and "INFN" not in t.grammemes]
    if not doings and sum("INFN" in t.grammemes for t in tokens) == 1:
        doings = [t for t in tokens if t.part_of_speech == "predicate"]  # «хлеб можно купить»
    # «дверь закрыта ключом», «понятие было введено Петровым»: what was done is the doing
    undergone = [t for t in tokens if "PRTS" in t.grammemes] if not any(
        t.lemma != "быть" for t in doings) else []
    if not starts or len(undergone or doings) != 1:
        return  # of two doings nothing tells which one a piece belongs to
    # «этот газ называют водородом»: with something else done to, it is what it is called
    done_to = any(t.part_of_speech == "noun" and t.semantic_role == "unassigned_content" and dict(
        t.grammatical_features).get("case") == "accusative" for t in tokens)
    doing = next((t.index for t in tokens if t.part_of_speech == "verb"), len(tokens))
    found = []
    for i, token in enumerate(tokens):
        after = i > 0 and tokens[i - 1].part_of_speech == "noun"
        if token.part_of_speech == "preposition":
            end = _phrase_end(tokens, i + 1)
            if end is not None:
                found.append((i, end, after and i < doing))
        elif token.part_of_speech == "noun" and after and text[starts[i]].isupper() and dict(
                token.grammatical_features).get("case") == "nominative":
            found.append((i, i + 1, True))  # «компания Вектор»: what the thing is called
        elif token.lemma == "себя" and token.semantic_role == "unassigned_content":
            found.append((i, i + 1, False))  # «представляет собой»
        elif token.part_of_speech in {"noun", "adjective"} and (
                token.semantic_role == "unassigned_content" or (undergone or done_to) and dict(
                    token.grammatical_features).get("case") == "instrumental"):
            first = i
            while first and tokens[first - 1].part_of_speech == "adjective":
                first -= 1
            before = tokens[first - 1] if first else None
            beside = {t.part_of_speech for t in (before, *tokens[i + 1:i + 2]) if t is not None}
            if beside & {"preposition", "number", "conjunction"} or (
                    token.part_of_speech == "adjective" and "noun" in beside):
                continue  # a part of something longer is not torn off it
            after = after and first == i and token.part_of_speech == "noun"
            case = dict(token.grammatical_features).get("case")
            if token.part_of_speech == "adjective" and before is not None and (
                    before.part_of_speech == "verb") and any(
                    r.features().get("case") == "instrumental"
                    for r in DEFAULT_MORPHOLOGY.parse_word(token.surface)):
                case = "instrumental"  # «такую кислоту называют слабой»
            # who does and what is done to are the heart of a thought and never set aside
            # (a thing in the genitive with no owner or count may well be what is done to)
            if after and case == "genitive" or case in {"instrumental", "dative"}:
                found.append((first, i + 1, after and case == "genitive"))
    for first, last, owned in sorted(found, key=lambda span: span[0] - span[1]):
        if first and tokens[first - 1].part_of_speech in {"particle", "conjunction"}:
            continue  # «не в этом», «лишь на словах», «и в школе»: the word before it bears on it
        yield (starts[first], starts[last - 1] + len(tokens[last - 1].surface), owned,
               bool(_NAMES & set(tokens[first].grammemes)))


def _phrase_end(tokens, at: int) -> int | None:
    """Where the phrase a preposition opens ends: past what describes its thing, the thing, whose
    it is, and what «and» joins to it."""
    end, form = None, None
    for i in range(at, len(tokens)):
        token = tokens[i]
        case = dict(token.grammatical_features).get("case")
        nominal = token.part_of_speech in {"noun", "pronoun", "number"}
        if (token.part_of_speech == "conjunction" or token.surface == ",") and end == i:
            joined = next((t for t in tokens[i + 1:] if t.part_of_speech != "adjective"), None)
            if joined is None or joined.part_of_speech not in {"noun", "pronoun"} or dict(
                    joined.grammatical_features).get("case") != form:
                break
            end = joined.index + 1
            continue
        if token.lemma == "же" and i > at and tokens[i - 1].part_of_speech == "adjective":
            continue  # «в то же время»
        if not token.surface[:1].isalnum() or (
                token.part_of_speech in _BOUND - {"participle"}):
            break
        if end is not None and i >= end and (token.part_of_speech == "preposition" or (
                nominal and case != "genitive" and token.part_of_speech != "number"
                # «при его 22 годах»: a pronoun that says whose has its thing still to come
                and not (tokens[end - 1].part_of_speech == "number" or dict(
                    tokens[end - 1].grammatical_features).get("person") == "third"
                    and case != "nominative"))):
            break
        if nominal:
            end, form = i + 1, form or case
    if end is None:  # «перед барабанным»: what is described was named before
        while at < len(tokens) and tokens[at].part_of_speech == "adjective":
            at, end = at + 1, at + 1
    return end


def _marked(thoughts, marks, structure):
    """Each mark joined to the thing it stood after, and the marks that found their thing."""
    from debilgi.language.productive_nlg import ConceptLexeme

    placed = set()
    standing = {d.argument.head.surface.casefold() for t in thoughts for d in t.dependencies}

    def fits(mark, word, role) -> bool:
        if mark.word not in {word.surface.casefold(), word.lemma} or (
                mark.word != word.surface.casefold() in standing and mark.word in standing):
            return False  # («технология … проще технологии»: each piece at its own form)
        said = [t for t in structure.tokens if t.surface.casefold() == mark.word]
        if len(said) < 2:
            return True
        # the word is said more than once: its place in the line tells which one it is
        return mark.count <= len(said) and said[mark.count - 1].semantic_role == role

    def with_marks(clause):
        """The words of ``clause`` with each mark that stands in there put after its word."""
        said = clause.surface
        at, put = structure.text.casefold().find(said.casefold()), []
        for mark in marks if at >= 0 else ():
            word = re.compile(rf"(?<![\w-]){re.escape(mark.word)}(?![\w-])", re.I)
            nth = mark.count - 1 - len(word.findall(structure.text[:at]))
            inside = [m.end() for m in word.finditer(said)]
            if 0 <= nth < len(inside):
                put.append((inside[nth], mark))
        for end, mark in sorted(put, key=lambda one: -one[0]):  # (from the end: places hold)
            placed.add(mark)
            said = f"{said[:end]} {mark.text}{said[end:]}"
        return replace(clause, surface=said, lemma=said.casefold())

    clauses = {head: with_marks(head) for head in {
        d.argument.head for t in thoughts for d in t.dependencies}
        if head.part_of_speech == "clause"}
    inner = set(placed)

    def joined(d):
        if d.argument.head in clauses:
            return replace(d, argument=replace(d.argument, head=clauses[d.argument.head]))
        after = []
        described = d.argument.head.part_of_speech in {
            "adjective", "participle", "verb", "pronoun"}
        for word in (d.argument.head, *d.argument.postmodifiers):
            if word is not d.argument.head:
                after.append(word)
            for mark in marks:
                if mark not in inner and fits(mark, word, d.role) and not (
                        # («должна 300»: no name of what she is)
                        described and _NUMBER.fullmatch(mark.text)):
                    placed.add(mark)
                    after.append(ConceptLexeme(mark.text.casefold(), mark.text, "mark"))
        return replace(d, argument=replace(d.argument, postmodifiers=tuple(after)))

    made = tuple(replace(t, dependencies=tuple(joined(d) for d in t.dependencies))
                 for t in thoughts)
    return made, placed


def _amount(thought, mark):
    """«Вася заплатил 5000.»: a bare number after a doing is what was done to; after a doing that
    takes nothing it stays as it was said. The thought and the pieces to keep with it."""
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY
    from debilgi.language.productive_nlg import (
        ConceptArgument,
        ConceptLexeme,
        SemanticDependency,
    )

    said = {thought.predicate, *(d.argument.head for d in thought.dependencies
                                 if d.role in {"predicate_complement", "action_complement"})}
    if not any(mark.word in {w.surface.casefold(), w.lemma} for w in said):
        return None
    if _DATE.fullmatch(mark.text):
        return replace(thought, dependencies=(*thought.dependencies, SemanticDependency(
            TIME, ConceptArgument(ConceptLexeme(mark.text, mark.text, "clause"))))), []
    takes = any("tran" in r.grammemes for r in DEFAULT_MORPHOLOGY.parse_word(mark.word)[:1])
    # (a short number may as well be a day or a note: «прабабушка узнала 21»)
    short = len(re.sub(r"\D", "", mark.text)) < 3
    if not takes or thought.negated or short or any(
            d.role == "direct_object" for d in thought.dependencies):
        return thought, [mark.text]
    return replace(thought, dependencies=(*thought.dependencies, SemanticDependency(
        "direct_object", ConceptArgument(ConceptLexeme(
            mark.text, mark.text, "number"), grammatical_case="accusative")))), []


def _with_marks(piece: str, marks) -> str:
    for mark in marks:
        piece = re.sub(rf"(?i)\b({re.escape(mark.word)})\b",
                       lambda m, mark=mark: f"{m[0]} {mark.text}", piece, count=1)
    return piece


_LINKED = re.compile(r"(?:\s*,\s*(?:а также\s+)?|\s+(?:и|или|либо)\s+)([^\W\d_]+(?:-[^\W\d_]+)*)")


def of_a_kind(thought, line: str = ""):
    """«Газы называются тяжёлыми», «поля делятся на слабые и сильные»: a quality with no thing
    named after it is what is told of the doer, and is understood; so are those in a row with it."""
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY
    from debilgi.language.productive_nlg import ConceptArgument, ConceptLexeme

    roles = {d.role for d in thought.dependencies}
    if "subject" not in roles or "predicate_complement" in roles or UNREAD not in roles:
        return thought

    def cases(word):
        return {r.case for r in DEFAULT_MORPHOLOGY.parse_word(word.casefold()) if r.case
                and r.part_of_speech in {"adjective", "participle"}}

    def told(one):
        said = one.argument.head.surface if one.role == UNREAD else ""
        if "direct_object" in roles and "indirect_object" not in roles and said.isalpha() and (
                re.search(rf"(?i)\b{re.escape(thought.predicate.surface)}\s+{said}\b", line)) and (
                    who := next((r for r in DEFAULT_MORPHOLOGY.parse_word(said.casefold())
                                 if r.part_of_speech == "noun" and r.case == "dative"
                                 and r.animacy == "animate"), None)):
            # («отдала матери хлеб»: the form is that of another case as well)
            return replace(one, role="indirect_object", argument=ConceptArgument(
                ConceptLexeme(who.lemma, said, "noun", (
                    ("animacy", "animate"), ("case", "dative"), ("gender", who.gender),
                    ("number", who.number))), grammatical_case="dative"))
        first, _, after = said.partition(" ")
        best = DEFAULT_MORPHOLOGY.best(first) if after and first.isalpha() else None
        ruled = best is not None and best.part_of_speech == "preposition"
        case = "accusative" if ruled else "instrumental"
        start = line.find(said) if said else -1
        if start < 0:
            return one
        begin = start + (len(first) + 1 if ruled else 0)
        word = re.match(r"[^\W\d_]+(?:-[^\W\d_]+)*", line[begin:])
        if word is None or case not in cases(word[0]):
            return one
        end = begin + word.end()
        while (more := _LINKED.match(line, end)) and case in cases(more[1]):
            end = more.end()
        if end < start + len(said) or re.match(r"\s+[^\W\d_]", line[end:]):
            return one  # («тяжёлыми газами …»: a thing is named after it)
        whole = line[start:end]
        return replace(one, role="topic" if ruled else "predicate_complement",
                       argument=replace(one.argument, head=replace(
                           one.argument.head, lemma=whole.casefold(), surface=whole)))

    return replace(thought, dependencies=tuple(told(one) for one in thought.dependencies))


def holding(thought, pieces):
    from debilgi.language.productive_nlg import (
        ConceptArgument,
        ConceptLexeme,
        SemanticDependency,
    )

    said = " ".join(pieces)
    return replace(thought, confidence=round(thought.confidence * 0.8, 3), dependencies=(
        *thought.dependencies, SemanticDependency(UNREAD, ConceptArgument(ConceptLexeme(
            said.casefold(), said, "clause")))))
